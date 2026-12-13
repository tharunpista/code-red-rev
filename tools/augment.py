"""Seeded sim-to-real style augmentation of SIMULATED episodes. The outputs are synthetic data, not real recordings.

  python tools/augment.py IN_DIR OUT_DIR [--seed 0] [--preview before_after.png]
  python tools/augment.py IN_DIR --preview before_after.png
  python tools/augment.py --self-test

IN_DIR holds episode_*.npz (searched recursively). OUT_DIR must not exist; relative paths are kept (a failed run leaves only .OUT_DIR.partial-*). Each output copies
state, action, seed and instruction unchanged and adds synthetic=True, augmented=True and augmentation (a JSON string).
to_lerobot.py does not carry those three keys into a LeRobot dataset, so keep the dataset's origin recorded yourself.
Augmented copies keep the episode seed: do not put them in one dataset with the originals (the validator rejects it).
"""
import argparse
import json
import struct
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
# range of each draw; everything is fixed per episode, only the noise changes per frame
RANGES = {"exposure": (0.85, 1.15), "wb_red": (0.92, 1.08), "wb_blue": (0.92, 1.08), "noise_sigma": (1.0, 5.0),
          "blur_sigma": (0.0, 0.7), "motion_angle_deg": (0.0, 180.0)}
MOTION_PX = (1, 3, 5)  # 1 = none
JPEG_QUALITY = (60, 95)
MAX_CROP_PX = 8
ORDER = "crop+resize, gaussian blur, motion blur, exposure*white balance, sensor noise, jpeg"


def draw(rng):
    p = {k: float(rng.uniform(*v)) for k, v in RANGES.items()}
    p["motion_px"] = int(rng.choice(MOTION_PX))
    p["jpeg_quality"] = int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1))
    crop = int(rng.integers(0, MAX_CROP_PX + 1))  # total pixels removed per axis
    p["crop_size"] = SIZE - crop
    p["crop_x"], p["crop_y"] = (int(v) for v in rng.integers(0, crop + 1, 2))
    return p


def motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    c = length // 2
    dx, dy = np.cos(np.radians(angle)) * c, np.sin(np.radians(angle)) * c
    cv2.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0)
    return k / k.sum()


def apply(frames, p, rng):
    """(T,256,256,3) uint8 RGB -> same shape and dtype."""
    gain = np.array([p["wb_red"], 1.0, p["wb_blue"]], np.float32) * p["exposure"]
    kernel = motion_kernel(p["motion_px"], p["motion_angle_deg"])
    x, y, c = p["crop_x"], p["crop_y"], p["crop_size"]
    out = np.empty_like(frames)
    for t, frame in enumerate(frames):
        f = frame[y:y + c, x:x + c].astype(np.float32)
        f = cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        if p["blur_sigma"] > 0.05:
            f = cv2.GaussianBlur(f, (5, 5), p["blur_sigma"])
        f = cv2.filter2D(f, -1, kernel) * gain + rng.normal(0, p["noise_sigma"], f.shape)
        bgr = np.clip(f + 0.5, 0, 255).astype(np.uint8)[..., ::-1]
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
        assert ok
        out[t] = cv2.imdecode(jpg, cv2.IMREAD_COLOR)[..., ::-1]
    return out


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if "augmented" in z.files:
            raise ValueError(f"{path}: already augmented")
        ep = {k: z[k] for k in ("frames", "state", "action", "seed", "instruction")}
    f, n = ep["frames"], len(ep["state"])
    if n == 0 or f.shape != (n, SIZE, SIZE, 3) or f.dtype != np.uint8 or len(ep["action"]) != n:
        raise ValueError(f"{path}: need uint8 frames (T,{SIZE},{SIZE},3) matching state and action, T > 0")
    return ep


def augment_episode(path, seed):
    """Returns (original frames, output dict). Depends only on seed, parent folder name, file name and content."""
    ep = load(path)
    key = f"{path.parent.name}/{path.name}"  # not the episode seed: sort and stack share those
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    p = draw(rng)
    meta = {"synthetic": True, "augmented": True, "source": key, "augment_seed": seed, "params": p,
            "ranges": {**RANGES, "motion_px": MOTION_PX, "jpeg_quality": JPEG_QUALITY, "max_crop_px": MAX_CROP_PX},
            "order": ORDER, "numpy": np.__version__, "opencv": cv2.__version__}
    out = {**ep, "frames": apply(ep["frames"], p, rng), "synthetic": np.bool_(True), "augmented": np.bool_(True),
           "augmentation": np.array(json.dumps(meta))}
    return ep["frames"], out


def write_preview(path, before, after, meta):
    t = len(before) // 2
    img = np.concatenate([before[t], after[t]], axis=1)  # left: original, right: augmented
    ok, png = cv2.imencode(".png", img[..., ::-1])
    assert ok
    body = b"tEXtaugmentation\0" + meta.encode("latin-1")
    chunk = struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
    data = png.tobytes()
    with open(path, "xb") as f:  # never overwrite
        f.write(data[:-12] + chunk + data[-12:])  # before IEND


def run(src, dst=None, seed=0, preview=None):
    src = Path(src).resolve()
    files = sorted(src.rglob("episode_*.npz"))
    if not files:
        raise ValueError(f"no episode_*.npz under {src}")
    if preview and Path(preview).exists():
        raise FileExistsError(preview)
    if dst:
        dst = Path(dst).resolve()
        if dst == src or src in dst.parents:
            raise ValueError("OUT_DIR must be outside IN_DIR")
        if dst.exists():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # renamed only when complete, so a failed run never looks like a finished dataset
        part = Path(tempfile.mkdtemp(prefix=f".{dst.name}.partial-", dir=dst.parent))
    for i, path in enumerate(files if dst else files[:1]):
        before, out = augment_episode(path, seed)
        if dst:
            target = part / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as f:
                np.savez_compressed(f, **out)
        if i == 0 and preview:
            write_preview(preview, before, out["frames"], str(out["augmentation"]))
    if dst:
        part.chmod(0o755)  # mkdtemp makes it private
        part.rename(dst)
        print(f"wrote {len(files)} synthetic augmented episodes to {dst}")


def colour_check():
    """Cube-sized patches of the scene colours must keep their hue at every extreme of the colour, blur and JPEG ranges."""
    scene = {"red": (0.85, 0.05, 0.05), "blue": (0.05, 0.2, 0.85), "yellow": (0.95, 0.8, 0.05)}  # sim/scene.py RGB
    hues = {"red": lambda h: h <= 10 or h >= 170, "blue": lambda h: 100 <= h <= 130, "yellow": lambda h: 20 <= h <= 35}
    worst_sat = 255
    # linear and sRGB-encoded, lit and half-shaded: stand-ins, not measured from renders
    for encode in (lambda v: v, lambda v: np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)):
        for shade in (1.0, 0.5):
            frame = np.full((1, SIZE, SIZE, 3), 110, np.uint8)
            for i, rgb in enumerate(scene.values()):
                frame[0, 120:136, 40 + 80 * i:56 + 80 * i] = np.round(encode(np.array(rgb)) * 255 * shade)
            for bits in range(32):
                p = {k: RANGES[k][bits >> i & 1] for i, k in enumerate(("exposure", "wb_red", "wb_blue"))}
                p.update(noise_sigma=RANGES["noise_sigma"][1], blur_sigma=RANGES["blur_sigma"][1],
                         motion_px=max(MOTION_PX), motion_angle_deg=90.0 * (bits >> 3 & 1),
                         jpeg_quality=JPEG_QUALITY[bits >> 4 & 1], crop_size=SIZE, crop_x=0, crop_y=0)
                out = apply(frame, p, np.random.default_rng(bits))[0]
                for i, name in enumerate(scene):
                    patch = out[124:132, 44 + 80 * i:52 + 80 * i]
                    rgb = np.median(patch, (0, 1)).astype(np.uint8).reshape(1, 1, 3)  # hue wraps: no median of hues
                    h, s, v = (int(c) for c in cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0])
                    assert hues[name](h) and s >= 120 and v >= 40, (name, shade, p, h, s, v)
                    worst_sat = min(worst_sat, s)
    return worst_sat


def self_test():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        rng = np.random.default_rng(1)
        frame = rng.integers(40, 200, (8, 8, 3), np.uint8).repeat(32, 0).repeat(32, 1)
        ep = dict(frames=np.stack([frame] * 4), state=rng.normal(size=(4, 38)).astype(np.float32),
                  action=rng.normal(size=(4, 38)).astype(np.float32), seed=1000, instruction="sort the cubes")
        for split in ("train", "test"):
            (root / "in" / split).mkdir(parents=True)
            np.savez(root / "in" / split / "episode_000000.npz", **ep)
        source = (root / "in/train/episode_000000.npz").read_bytes()
        run(root / "in", root / "a", seed=5, preview=root / "p.png")
        run(root / "in", root / "b", seed=5)
        metas = []
        for split in ("train", "test"):
            name = f"{split}/episode_000000.npz"
            with np.load(root / "a" / name, allow_pickle=False) as a, np.load(root / "b" / name, allow_pickle=False) as b:
                assert all(np.array_equal(a[k], b[k]) for k in a.files), "not reproducible"
                assert all(np.array_equal(a[k], ep[k]) and a[k].dtype == np.asarray(ep[k]).dtype
                           for k in ("state", "action", "seed", "instruction"))
                assert bool(a["synthetic"]) and bool(a["augmented"])
                out = a["frames"]
                assert out.shape == ep["frames"].shape and out.dtype == np.uint8
                assert not np.array_equal(out[0], out[1]), "noise must differ per frame"
                assert np.ptp(out.mean((1, 2)), axis=0).max() < 0.5, "parameters must be fixed per episode"
                metas.append(json.loads(str(a["augmentation"])))
        assert metas[0]["params"] != metas[1]["params"]
        assert (root / "in/train/episode_000000.npz").read_bytes() == source
        png = (root / "p.png").read_bytes()
        assert b"tEXtaugmentation\0" in png and b'"synthetic": true' in png
        assert cv2.imread(str(root / "p.png")).shape == (SIZE, 2 * SIZE, 3)
        before = (root / "a/train/episode_000000.npz").read_bytes()
        for args in ((root / "in", root / "a"), (root / "in", root / "in"), (root / "in", root / "in/x"),
                     (root / "in", None, 0, root / "p.png"), (root / "a", root / "c")):
            try:
                run(*args)
            except (ValueError, FileExistsError):
                continue
            raise AssertionError(f"accepted {args}")
        assert not (root / "c").exists(), "failed run left an output directory"
        assert (root / "a/train/episode_000000.npz").read_bytes() == before and (root / "p.png").read_bytes() == png
    print(f"augment self-test OK (lowest patch saturation at the extremes: {colour_check():.0f}/255)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--seed", type=int, default=0, help="augmentation seed, >= 0")
    ap.add_argument("--preview", help="new PNG: original | augmented, middle frame of the first episode")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.src and (args.dst or args.preview):
        run(args.src, args.dst, args.seed, args.preview)
    else:
        ap.error("need IN_DIR and OUT_DIR and/or --preview")
