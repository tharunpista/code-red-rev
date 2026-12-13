"""Validate a G1+Inspire sort3 dataset against DATA_CONTRACT.md. CPU only, reads only.

PY=python    # any interpreter with numpy, scipy and pandas (e.g. $GROOT_PYTHON); ffprobe/ffmpeg on PATH
$PY validate_dataset.py TRAIN_DIR [--test TEST_DIR]
$PY validate_dataset.py --self-test
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FPS, HORIZON, DIM = 20, 16, 42
SLICES = {"left_wrist_eef_9d": (0, 9), "right_wrist_eef_9d": (9, 18), "hands": (18, 42)}
VIDEO_KEY = "observation.images.ego_view"


def pack42(a38):
    """(T,38) sim layout [L pos, L quat xyzw, R pos, R quat xyzw, 24 hand] -> (T,42) dataset layout."""
    a = np.atleast_2d(np.asarray(a38, dtype=np.float64))
    wrists = [np.hstack([a[:, i:i + 3], Rotation.from_quat(a[:, i + 3:i + 7]).as_matrix()[:, :2].reshape(len(a), 6)])
              for i in (0, 7)]
    return np.hstack(wrists + [a[:, 14:]]).astype(np.float32)


def unpack42(a42):
    """Inverse of pack42; rot6d is Gram-Schmidt'ed because model output is not exactly orthonormal."""
    a = np.atleast_2d(np.asarray(a42, dtype=np.float64))
    out = []
    for i in (0, 9):
        r1, r2 = a[:, i + 3:i + 6], a[:, i + 6:i + 9]
        r1 = r1 / np.linalg.norm(r1, axis=1, keepdims=True)
        r2 = r2 - (r1 * r2).sum(1, keepdims=True) * r1
        r2 = r2 / np.linalg.norm(r2, axis=1, keepdims=True)
        m = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
        out += [a[:, i:i + 3], Rotation.from_matrix(m).as_quat()]
    return np.hstack(out + [a[:, 18:]]).astype(np.float32)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def check_episode(root, info, ep, tasks, errors):
    import pandas as pd  # not in isaac62, which imports pack42 from this file

    i, n = ep["episode_index"], ep["length"]
    where = f"{root.name} ep {i}:"
    fmt = dict(episode_chunk=i // info["chunks_size"], episode_index=i, video_key=VIDEO_KEY)
    parquet = root / info["data_path"].format(**fmt)
    df = pd.read_parquet(parquet)
    need = {"observation.state", "action", "timestamp", "frame_index", "episode_index", "task_index"}
    if need - set(df.columns):
        errors.append(f"{where} missing columns {sorted(need - set(df.columns))}")
        return
    if len(df) != n:
        errors.append(f"{where} {len(df)} rows but episodes.jsonl length {n}")
    if len(df) < HORIZON:
        errors.append(f"{where} shorter than action horizon {HORIZON}")
        return
    if not np.array_equal(df["frame_index"], np.arange(len(df))) or not (df["episode_index"] == i).all():
        errors.append(f"{where} frame_index/episode_index wrong")
    if not df["task_index"].isin(list(tasks)).all():
        errors.append(f"{where} task_index not in tasks.jsonl")
    t = df["timestamp"].to_numpy(dtype=np.float64)
    if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        errors.append(f"{where} timestamps not finite and strictly increasing")
    elif not np.allclose(np.diff(t), 1 / FPS, atol=1e-3):
        errors.append(f"{where} timestamp spacing is not 1/{FPS} s")

    for col in ("observation.state", "action"):
        # the GR00T loader silently skips slicing unless cells are ndarrays
        if not all(isinstance(x, np.ndarray) and x.shape == (DIM,) for x in df[col]):
            errors.append(f"{where} {col} cells must be {DIM}-D arrays")
            continue
        a = np.stack(df[col].to_list()).astype(np.float64)
        if not np.isfinite(a).all():
            errors.append(f"{where} {col} has NaN/Inf")
            continue
        for k in (3, 12):
            rows = a[:, k:k + 6].reshape(-1, 2, 3)
            if not np.allclose(rows @ rows.transpose(0, 2, 1), np.eye(2), atol=1e-3):
                errors.append(f"{where} {col} rot6d at {k}:{k + 6} is not orthonormal")

    stats = root / "meta" / "stats.json"
    rel = root / "meta" / "relative_stats.json"
    for s in (stats, rel):
        if s.exists() and s.stat().st_mtime < parquet.stat().st_mtime:
            errors.append(f"{where} {s.name} is older than the data; delete it (GR00T will not recompute it)")

    video = root / info["video_path"].format(**fmt)
    if not video.is_file():
        errors.append(f"{where} missing video")
        return
    v = probe(video)
    shape = info["features"][VIDEO_KEY]["shape"]
    num, den = map(int, v["avg_frame_rate"].split("/"))
    if int(v["nb_read_frames"]) != len(df):
        errors.append(f"{where} {v['nb_read_frames']} video frames vs {len(df)} rows")
    if v["codec_name"] != "h264" or v["pix_fmt"] != "yuv420p":
        errors.append(f"{where} video must be h264 yuv420p, got {v['codec_name']} {v['pix_fmt']}")
    if [v["height"], v["width"]] != shape[:2] or abs(num / den - FPS) > 0.01:
        errors.append(f"{where} video size/fps {v['height']}x{v['width']}@{num / den} disagrees with contract")


def check_dataset(root, errors):
    """Append problems to errors; return the list of episode seeds."""
    root = Path(root)
    meta = root / "meta"
    missing = [f for f in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json") if not (meta / f).is_file()]
    if missing:
        errors.append(f"{root.name}: missing meta files {missing}")
        return []
    info = json.loads((meta / "info.json").read_text())
    modality = json.loads((meta / "modality.json").read_text())
    tasks = {t["task_index"] for t in jsonl(meta / "tasks.jsonl")}
    episodes = jsonl(meta / "episodes.jsonl")

    if info.get("fps") != FPS:
        errors.append(f"{root.name}: info.json fps must be {FPS}")
    for col in ("observation.state", "action"):
        f = info["features"].get(col, {})
        if "float" not in f.get("dtype", "") or f.get("shape") != [DIM]:
            errors.append(f"{root.name}: info.json {col} must be float with shape [{DIM}]")
    for part in ("state", "action"):
        got = {k: (v["start"], v["end"]) for k, v in modality.get(part, {}).items()}
        if got != SLICES:
            errors.append(f"{root.name}: modality.json {part} slices {got} != {SLICES}")
    if modality.get("video", {}).get("ego_view", {}).get("original_key") != VIDEO_KEY:
        errors.append(f"{root.name}: modality.json video.ego_view must map to {VIDEO_KEY}")
    if modality.get("annotation", {}).get("human.task_description", {}).get("original_key") != "task_index":
        errors.append(f"{root.name}: modality.json annotation.human.task_description must map to task_index")

    if not episodes or [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        errors.append(f"{root.name}: episode_index must be 0..N-1 in order")
    seeds = [e.get("seed") for e in episodes]
    if not all(type(s) is int for s in seeds) or len(set(seeds)) != len(seeds):
        errors.append(f"{root.name}: every episode needs a unique integer seed")
    for ep in episodes:
        try:
            check_episode(root, info, ep, tasks, errors)
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
            errors.append(f"{root.name} ep {ep.get('episode_index')}: unreadable ({type(exc).__name__}: {exc})")
    return [s for s in seeds if type(s) is int]


def validate(train, test=None):
    errors = []
    train_seeds = check_dataset(train, errors)
    if test is not None:
        overlap = set(train_seeds) & set(check_dataset(test, errors))
        if overlap:
            errors.append(f"train/test seeds overlap: {sorted(overlap)}")
    return errors


def write_synthetic(root, seeds, n=24, size=64):
    """Tiny valid dataset, used by the self-test."""
    import pandas as pd  # not in isaac62, which imports pack42 from this file

    root = Path(root)
    (root / "meta").mkdir(parents=True)
    feature = {"dtype": "float32", "shape": [DIM]}
    info = {
        "codebase_version": "v2.1", "fps": FPS, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {"observation.state": feature, "action": feature,
                     VIDEO_KEY: {"dtype": "video", "shape": [size, size, 3]}},
    }
    slices = {k: {"start": a, "end": b} for k, (a, b) in SLICES.items()}
    modality = {"state": slices, "action": slices, "video": {"ego_view": {"original_key": VIDEO_KEY}},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/modality.json").write_text(json.dumps(modality))
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "sort the cubes"}) + "\n")
    (root / "meta/episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": i, "tasks": ["sort the cubes"], "length": n, "seed": s}) + "\n"
        for i, s in enumerate(seeds)))
    rng = np.random.default_rng(seeds[0])
    for i in range(len(seeds)):
        def sim():
            quat = Rotation.random(2 * n, random_state=rng).as_quat()
            return np.hstack([rng.normal(size=(n, 3)), quat[:n], rng.normal(size=(n, 3)), quat[n:],
                              rng.uniform(size=(n, 24))])
        fmt = dict(episode_chunk=0, episode_index=i, video_key=VIDEO_KEY)
        parquet, video = root / info["data_path"].format(**fmt), root / info["video_path"].format(**fmt)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        video.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"observation.state": list(pack42(sim())), "action": list(pack42(sim())),
                      "timestamp": np.arange(n) / FPS, "frame_index": np.arange(n), "episode_index": i,
                      "task_index": 0}).to_parquet(parquet)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}x{size}:rate={FPS}",
                        "-frames:v", str(n), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)], check=True)


def self_test():
    import pandas as pd  # not in isaac62, which imports pack42 from this file

    quat = Rotation.random(10, random_state=0).as_quat()
    a38 = np.hstack([np.ones((5, 3)), quat[:5], -np.ones((5, 3)), quat[5:], np.zeros((5, 24))])
    back = unpack42(pack42(a38))
    for i in (3, 10):  # q and -q are the same rotation
        assert np.allclose(np.abs((back[:, i:i + 4] * a38[:, i:i + 4]).sum(1)), 1, atol=1e-5)
    assert np.allclose(np.delete(back, np.r_[3:7, 10:14], 1), np.delete(a38, np.r_[3:7, 10:14], 1))
    identity = np.r_[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, np.zeros(24)]
    assert np.allclose(pack42(identity)[0, 3:9], [1, 0, 0, 0, 1, 0])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_synthetic(tmp / "good", [1, 2])
        write_synthetic(tmp / "test", [3])
        assert validate(tmp / "good", tmp / "test") == [], validate(tmp / "good", tmp / "test")
        write_synthetic(tmp / "leak", [2])
        assert any("overlap" in e for e in validate(tmp / "good", tmp / "leak"))

        def broken(name, expect, mutate):
            root = tmp / name
            write_synthetic(root, [7])
            path = root / "data/chunk-000/episode_000000.parquet"
            df = pd.read_parquet(path)
            df = mutate(df, root)
            df.to_parquet(path)
            errors = validate(root)
            assert any(expect in e for e in errors), (name, errors)

        def cell(col, index, value):
            def mutate(df, _):
                a = df[col].iloc[3].copy()
                a[index] = value
                df.at[3, col] = a
                return df
            return mutate

        def times(df, _):
            df.loc[3, "timestamp"] = df.loc[2, "timestamp"]
            return df

        def short_cell(df, _):
            df.at[3, "action"] = df["action"].iloc[3][:38]
            return df

        def stale(df, root):
            (root / "meta/stats.json").write_text("{}")
            import os
            os.utime(root / "meta/stats.json", (0, 0))
            return df

        def bad_slices(df, root):
            p = root / "meta/modality.json"
            p.write_text(p.read_text().replace('"end": 9', '"end": 7'))
            return df

        broken("time", "strictly increasing", times)
        broken("nan", "NaN/Inf", cell("observation.state", 20, np.nan))
        broken("dim", "42-D", short_cell)
        broken("rot", "orthonormal", cell("action", 3, 5.0))
        broken("align", "video frames", lambda df, _: df.iloc[:-1])
        broken("short", "action horizon", lambda df, _: df.iloc[:10])
        broken("stale", "older than the data", stale)
        broken("slices", "slices", bad_slices)
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", nargs="?")
    ap.add_argument("--test")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.train:
        problems = validate(args.train, args.test)
        print("\n".join(problems) or "OK")
        sys.exit(bool(problems))
    else:
        ap.error("give a dataset directory or --self-test")
