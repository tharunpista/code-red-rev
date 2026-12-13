"""Convert raw episodes (RAW/{train,test}/episode_XXXX.npz) to the DATA_CONTRACT.md layout (OUT/{train,test}).

python to_lerobot.py RAW_DIR OUT_DIR
python to_lerobot.py --self-test
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from validate_dataset import DIM, FPS, HORIZON, SLICES, VIDEO_KEY, pack42, unpack42, validate

SIZE, CHUNK = 256, 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def load_episode(path):
    with np.load(path, allow_pickle=False) as z:
        state, action, frames = z["state"], z["action"], z["frames"]
        seed, task = int(z["seed"]), str(z["instruction"]).strip()
        augmentation = json.loads(str(z["augmentation"])) if "augmentation" in z.files else None  # metadata only
    n = len(state)
    if state.shape != (n, 38) or action.shape != (n, 38) or frames.shape != (n, SIZE, SIZE, 3):
        raise ValueError(f"{path}: bad shapes {state.shape} {action.shape} {frames.shape}")
    if frames.dtype != np.uint8 or n < HORIZON or not task:
        raise ValueError(f"{path}: need uint8 frames, T >= {HORIZON} and an instruction")
    for name, a in (("state", state), ("action", action)):
        if not np.isfinite(a).all():
            raise ValueError(f"{path}: {name} has NaN/Inf")
        # scipy would silently renormalise, hiding a wrong layout
        for i in (3, 10):
            if not np.allclose(np.linalg.norm(a[:, i:i + 4], axis=1), 1, atol=1e-2):
                raise ValueError(f"{path}: {name}[:, {i}:{i + 4}] is not a unit quaternion")
    if augmentation is not None and not isinstance(augmentation, dict):
        raise ValueError(f"{path}: augmentation must be a JSON object")
    return state, action, frames, seed, task, augmentation


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-framerate",
         str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path)],
        input=frames.tobytes(), check=True)


def write_json(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def convert_split(raw, out):
    files = sorted(Path(raw).glob("episode_*.npz"))
    if not files:
        raise ValueError(f"no episode_*.npz in {raw}")
    out = Path(out)
    (out / "meta").mkdir(parents=True)  # fails if it exists: GR00T never recomputes stale stats
    tasks, episodes, total = {}, [], 0
    for i, path in enumerate(files):
        state, action, frames, seed, task, augmentation = load_episode(path)
        n = len(state)
        fmt = dict(episode_chunk=i // CHUNK, episode_index=i, video_key=VIDEO_KEY)
        parquet = out / DATA_PATH.format(**fmt)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "observation.state": list(pack42(state)), "action": list(pack42(action)),
            "timestamp": (np.arange(n) / FPS).astype(np.float32), "frame_index": np.arange(n),
            "episode_index": i, "task_index": tasks.setdefault(task, len(tasks)),
        }).to_parquet(parquet)
        write_video(out / VIDEO_PATH.format(**fmt), frames)
        episodes.append({"episode_index": i, "tasks": [task], "length": n, "seed": seed,
                         **({"augmentation": augmentation} if augmentation is not None else {})})
        total += n

    def feature(dtype, shape):
        return {"dtype": dtype, "shape": shape}

    info = {
        "codebase_version": "v2.0", "source": "Isaac Sim simulation", "total_episodes": len(episodes), "total_frames": total,
        "total_tasks": len(tasks), "total_videos": len(episodes), "total_chunks": (len(episodes) - 1) // CHUNK + 1,
        "splits": {"train": f"0:{len(episodes)}"}, "robot_type": "g1_inspire", "fps": FPS, "chunks_size": CHUNK,
        "data_path": DATA_PATH, "video_path": VIDEO_PATH,
        "features": {
            "observation.state": feature("float32", [DIM]), "action": feature("float32", [DIM]),
            VIDEO_KEY: {**feature("video", [SIZE, SIZE, 3]), "names": ["height", "width", "channel"]},
            "timestamp": feature("float32", [1]), "frame_index": feature("int64", [1]),
            "episode_index": feature("int64", [1]), "task_index": feature("int64", [1]),
        },
    }
    slices = {k: {"start": a, "end": b} for k, (a, b) in SLICES.items()}
    modality = {"state": slices, "action": slices, "video": {"ego_view": {"original_key": VIDEO_KEY}},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "meta/modality.json").write_text(json.dumps(modality, indent=2))
    write_json(out / "meta/tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks.items()])
    write_json(out / "meta/episodes.jsonl", episodes)


def convert(raw, out):
    raw, out = Path(raw), Path(out)
    for split in ("train", "test"):
        convert_split(raw / split, out / split)
    return validate(out / "train", out / "test")


def self_test():
    n = 20
    rng = np.random.default_rng(0)

    def sim():
        a = rng.uniform(-1, 1, (n, 38))
        for i in (3, 10):
            a[:, i:i + 4] /= np.linalg.norm(a[:, i:i + 4], axis=1, keepdims=True)
        a[:, 14] = np.arange(n)  # per-step marker in hand slot 0
        return a.astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        frames = np.zeros((n, SIZE, SIZE, 3), np.uint8)
        frames[..., 0] = (np.arange(n) * 10)[:, None, None]  # red only, brightness follows t
        raws = {}
        for split, idx, seed, task in (("train", 0, 1, "sort a"), ("train", 1, 2, "sort b"), ("test", 0, 3, "sort a")):
            (tmp / "raw" / split).mkdir(parents=True, exist_ok=True)
            raws[split, idx] = dict(state=sim(), action=sim(), frames=frames, seed=seed, instruction=task)
            if (split, idx) == ("train", 0):  # optional provenance, must reach meta only
                raws[split, idx]["augmentation"] = json.dumps({"color_jitter": {"brightness": 0.2}})
            np.savez(tmp / "raw" / split / f"episode_{idx:04d}.npz", **raws[split, idx])
        assert convert(tmp / "raw", tmp / "out") == []
        info = json.loads((tmp / "out/train/meta/info.json").read_text())
        assert info["source"] == "Isaac Sim simulation"
        eps = [json.loads(x) for x in (tmp / "out/train/meta/episodes.jsonl").read_text().splitlines()]
        assert eps[0]["augmentation"] == {"color_jitter": {"brightness": 0.2}} and "augmentation" not in eps[1]

        for (split, idx), raw in raws.items():
            fmt = dict(episode_chunk=0, episode_index=idx, video_key=VIDEO_KEY)
            df = pd.read_parquet(tmp / "out" / split / DATA_PATH.format(**fmt))
            for col, key in (("observation.state", "state"), ("action", "action")):
                back, want = unpack42(np.stack(df[col].to_list())), raw[key]
                for i in (3, 10):  # q and -q are the same rotation
                    assert np.allclose(np.abs((back[:, i:i + 4] * want[:, i:i + 4]).sum(1)), 1, atol=1e-5)
                assert np.allclose(np.delete(back, np.r_[3:7, 10:14], 1), np.delete(want, np.r_[3:7, 10:14], 1))
            rgb = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(tmp / "out" / split / VIDEO_PATH.format(**fmt)),
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            mean = np.frombuffer(rgb, np.uint8).reshape(n, SIZE, SIZE, 3).mean((1, 2))
            assert np.abs(mean - frames.mean((1, 2))).max() < 4, "video frame/row offset or channel swap"

        for name, change in (("quat", {"state": np.zeros((n, 38), np.float32)}), ("short", {"state": sim()[:8]})):
            np.savez(tmp / f"{name}.npz", **{**raws["train", 0], **change})
            try:
                load_episode(tmp / f"{name}.npz")
            except ValueError:
                continue
            raise AssertionError(f"accepted bad episode: {name}")
        try:
            convert(tmp / "raw", tmp / "out")
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote an existing dataset")
        assert validate(tmp / "out/train", tmp / "out/test") == []
    print("self-test OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 3:
        problems = convert(*sys.argv[1:])
        print("\n".join(problems) or "OK")
        sys.exit(bool(problems))
    else:
        sys.exit(__doc__)
