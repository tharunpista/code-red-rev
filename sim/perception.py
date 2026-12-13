"""Camera-based colour identification: where is each colour's cube and bin, from one RGB frame.

    cam = look_at((0.0, 0.1, 1.8), (0.0, 0.32, 0.98))   # expert.py's camera, env frame
    detect(rgb, cam)  ->  {"red": {"cube": (x, y) | "not visible", "bin": (x, y) | "not visible"}, ...}

Each colour blob is compared with the silhouette a 5 cm cube or a bin RESTING ON THE TABLE would project to;
anything that does not match (occluded, cut off by the frame, merged beyond splitting) is "not visible".

shortcut: one view cannot tell height from distance, so a cube lifted or stacked 1-10 cm can still be reported,
up to ~6 cm too far from the camera. Trust positions only for resting objects; add depth or a 2nd view otherwise.
Needs only numpy and OpenCV.  Self-test:  python perception.py [--debug DIR] [--real scene.png]
"""
import json
from pathlib import Path

import cv2
import numpy as np

_WEB = json.loads((Path(__file__).parent / "layouts.json").read_text())
TOP = 0.98  # same as scene.py, which cannot be imported without Isaac
CUBE, _B = _WEB["cube"], _WEB["bin"]
BIN_OUTER, BIN_H = 2 * (_B["inner"] + _B["wall"]), _B["height"]
SIZES = {"cube": (CUBE, CUBE, CUBE), "bin": (BIN_OUTER, BIN_OUTER, BIN_H)}
YAWS = {"cube": range(0, 90, 10), "bin": (0,)}  # cubes can land rotated; bins are kinematic and axis aligned
HUES = {"red": ((0, 8), (170, 180)), "yellow": ((18, 36),), "blue": ((98, 130),)}  # OpenCV hue, 0..179
MIN_SAT, MIN_VAL = 90, 40  # rejects the white robot and the beige table
MIN_IOU, AREA_BAND = 0.78, (0.80, 1.22)  # below the band: occluded; above: merged or lifted
NOT_VISIBLE = "not visible"


def look_at(eye, target, width=256, height=256, focal=18.0, aperture=20.955):
    """Camera matching Isaac Lab's set_world_poses_from_view + PinholeCameraCfg (square pixels, Z up)."""
    eye = np.asarray(eye, float)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)  # shortcut: no straight-down view, add Isaac Lab's fallback if one is needed
    f = width * focal / aperture
    return {"eye": eye, "R": np.stack([right, np.cross(back, right), back]), "f": f,
            "c": (width / 2, height / 2), "size": (width, height)}


def project(cam, pts):
    """Env-frame points (N, 3) to pixel coordinates (N, 2); pixel i spans [i, i+1)."""
    p = (np.asarray(pts, float) - cam["eye"]) @ cam["R"].T  # OpenGL camera: x right, y up, -z forward
    return np.stack([cam["c"][0] + cam["f"] * p[:, 0] / -p[:, 2], cam["c"][1] - cam["f"] * p[:, 1] / -p[:, 2]], 1)


def backproject(cam, uv, z):
    """(x, y) where the ray through pixel coordinate uv meets the horizontal plane at height z."""
    d = np.array([(uv[0] - cam["c"][0]) / cam["f"], -(uv[1] - cam["c"][1]) / cam["f"], -1.0]) @ cam["R"]
    return (cam["eye"] + d * (z - cam["eye"][2]) / d[2])[:2]


def corners(centre, size, yaw=0.0):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    local = np.array([(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * np.asarray(size) / 2
    return local @ np.array([(c, s, 0), (-s, c, 0), (0, 0, 1)]) + centre


def colour_mask(rgb, colour):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    hue = np.any([(h >= lo) & (h < hi) for lo, hi in HUES[colour]], axis=0)
    return (hue & (s >= MIN_SAT) & (v >= MIN_VAL)).astype(np.uint8)


def _silhouette(cam, xy, kind, yaw, origin, shape):
    """Predicted mask of the object inside the window at `origin`, anti-aliased then cut at half coverage."""
    size = SIZES[kind]
    uv = project(cam, corners((*xy, TOP + size[2] / 2), size, yaw)) - origin
    big = np.zeros((shape[0] * 4, shape[1] * 4), np.uint8)
    cv2.fillConvexPoly(big, cv2.convexHull(np.round((uv * 4 - 0.5) * 16).astype(np.int32)), 255, cv2.LINE_8, 4)
    return cv2.resize(big, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) >= 128


def _fit(cam, blob, x0, y0, kind):
    """Best (iou, area_ratio, xy) of a `kind` explaining the blob whose window starts at pixel (x0, y0)."""
    z = TOP + SIZES[kind][2] / 2
    ys, xs = np.nonzero(blob)
    seen = np.array([xs.mean() + x0 + 0.5, ys.mean() + y0 + 0.5])
    # window padded so a predicted silhouette larger than the blob is not clipped
    pad = int(cam["f"] * 0.12 / np.linalg.norm(cam["eye"] - (*backproject(cam, seen, z), z))) + 2
    blob = np.pad(blob, pad)
    origin = np.array([x0 - pad, y0 - pad])
    best = (0.0, 0.0, None)
    for yaw in YAWS[kind]:
        xy = backproject(cam, seen, z)
        for _ in range(4):  # move the model until its silhouette centroid lands on the observed one
            pred = _silhouette(cam, xy, kind, yaw, origin, blob.shape)
            py, px = np.nonzero(pred)
            if not len(px):
                break
            xy = xy + backproject(cam, seen, z) - backproject(cam, (px.mean(), py.mean()) + origin + 0.5, z)
        pred = _silhouette(cam, xy, kind, yaw, origin, blob.shape)
        iou = (pred & blob).sum() / max((pred | blob).sum(), 1)
        if iou > best[0]:
            best = (iou, blob.sum() / pred.sum(), (float(xy[0]), float(xy[1])))
    return best


def _passes(iou, ratio):
    return iou >= MIN_IOU and AREA_BAND[0] <= ratio <= AREA_BAND[1]


def _split(cam, blob, x0, y0):
    """A cube touching its own colour's bin from the front or behind: cut at the pixel row where both halves fit."""
    best = (0.0, {})
    for r in range(5, blob.shape[0] - 5):
        halves = [(blob[:r], y0), (blob[r:], y0 + r)]
        for order in (("bin", "cube"), ("cube", "bin")):
            fits = {}
            for kind, (part, top) in zip(order, halves):
                iou, ratio, xy = _fit(cam, part, x0, top, kind)
                if not _passes(iou, ratio):
                    break
                fits[kind] = (iou, xy)
            if len(fits) == 2 and min(i for i, _ in fits.values()) > best[0]:
                best = (min(i for i, _ in fits.values()), {k: xy for k, (_, xy) in fits.items()})
    return best[1]


def detect(rgb, cam):
    """rgb is (H, W, 3) uint8 in RGB order, the size the camera was built for. Positions are env frame, metres."""
    if rgb.shape != (cam["size"][1], cam["size"][0], 3) or rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB of size {cam['size']}, got {rgb.dtype} {rgb.shape}")
    out = {}
    for colour in HUES:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(colour_mask(rgb, colour), connectivity=8)
        found = {"cube": [], "bin": []}
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 30 * (cam["f"] / 220) ** 2 or x == 0 or y == 0 or x + w == cam["size"][0] or y + h == cam["size"][1]:
                continue  # specks, and objects cut off by the frame
            blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            outline, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blob = cv2.drawContours(blob, outline, -1, 1, cv2.FILLED) > 0  # a bin holding another colour's cube is whole
            fits = {kind: _fit(cam, blob, x, y, kind) for kind in found}
            hits = {kind: xy for kind, (iou, ratio, xy) in fits.items() if _passes(iou, ratio)}
            if not hits and fits["bin"][1] > 1.1:  # bigger than a bin and matching neither: maybe two objects
                hits = _split(cam, blob, x, y)
            for kind, xy in hits.items():
                found[kind].append(xy)
        # one cube and one bin per colour: two candidates means we cannot tell, so do not guess
        out[colour] = {kind: xys[0] if len(xys) == 1 else NOT_VISIBLE for kind, xys in found.items()}
    return out


# ---------------------------------------------------------------- self-test

_LINEAR = {"red": (0.85, 0.05, 0.05), "blue": (0.05, 0.2, 0.85), "yellow": (0.95, 0.8, 0.05), "table": (0.70, 0.63, 0.52)}  # table as it renders in sort3/scene.png


def _render(cam, objects, occluders=(), ss=4):
    """Painter's-algorithm render of (colour, [(centre, size, yaw), ...]) objects, shaded and anti-aliased."""
    def srgb(c, k):
        return [int(255 * (1.055 * (v * k) ** (1 / 2.4) - 0.055)) for v in c]

    w, h = cam["size"]
    img = np.full((h * ss, w * ss, 3), 90, np.uint8)

    def poly(pts, colour):
        cv2.fillConvexPoly(img, np.round((pts * ss - 0.5) * 16).astype(np.int32), colour, cv2.LINE_8, 4)

    def dist(p):
        return np.linalg.norm(cam["eye"] - p)

    table = ("table", [((0.0, 0.35, TOP - 0.025), (0.84, 0.54, 0.05), 0)])
    for colour, parts in [table] + sorted(objects, key=lambda o: -dist(np.mean([p[0] for p in o[1]], 0))):
        faces = []
        for centre, size, yaw in parts:
            k = corners(centre, size, yaw)
            for idx, shade in (((0, 1, 3, 2), .6), ((4, 5, 7, 6), .6), ((0, 1, 5, 4), .75), ((2, 3, 7, 6), .75), ((1, 3, 7, 5), 1.0)):
                face = k[list(idx)]
                mid = face.mean(0)
                if np.dot(mid - centre, cam["eye"] - mid) > 0:
                    faces.append((dist(mid), face, shade))
        for _, face, shade in sorted(faces, key=lambda f: -f[0]):
            poly(project(cam, face), srgb(_LINEAR[colour], shade))
    for pts in occluders:  # pixel-space polygons standing in for the white hand
        poly(np.asarray(pts, float), (225, 225, 228))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _cube(colour, x, y, yaw=0, z=TOP + CUBE / 2):
    return colour, [((x, y, z), SIZES["cube"], yaw)]


def _bin(colour, x, y):
    half, wall, floor = _B["inner"], _B["wall"], _B["floor"]
    parts = [((x, y, TOP + floor / 2), (BIN_OUTER, BIN_OUTER, floor), 0)]
    for dx, dy, sx, sy in [(-1, 0, wall, BIN_OUTER), (1, 0, wall, BIN_OUTER), (0, -1, BIN_OUTER, wall), (0, 1, BIN_OUTER, wall)]:
        parts.append(((x + dx * (half + wall / 2), y + dy * (half + wall / 2), TOP + BIN_H / 2), (sx, sy, BIN_H), 0))
    return colour, parts


def _cover(cam, obj, part):
    """Occluder polygon hiding the lower `part` (0..1) of an object's image bounding box."""
    uv = project(cam, np.concatenate([corners(*p) for p in obj[1]]))
    (u0, v0), (u1, v1) = uv.min(0) - 2, uv.max(0) + 2
    v = v1 - (v1 - v0) * part
    return [(u0, v), (u1, v), (u1, v1), (u0, v1)]


def _selftest(debug=None):
    cam = look_at((0.0, 0.1, 1.8), (0.0, 0.32, 0.98))
    assert np.allclose(project(cam, [(0, 0.32, 0.98)]), 128)
    a, x, y = project(cam, [(0, 0.32, 0.98), (0.1, 0.32, 0.98), (0, 0.42, 0.98)])
    assert x[0] > a[0] and y[1] < a[1]
    assert np.allclose(backproject(cam, project(cam, [(0.1, 0.2, 1.0)])[0], 1.0), (0.1, 0.2))

    def check(name, objects, expect, occluders=()):
        """expect maps (colour, kind) to the true (x, y), or None for 'must be not visible'."""
        img = _render(cam, objects, occluders)
        got = detect(img, cam)
        if debug:
            cv2.imwrite(str(Path(debug) / f"{name}.png"), img[..., ::-1])
        for (colour, kind), truth in expect.items():
            g = got[colour][kind]
            if truth is None:
                assert g == NOT_VISIBLE, f"{name}: {colour} {kind} guessed {g}"
            else:
                assert g != NOT_VISIBLE, f"{name}: {colour} {kind} missed"
                errors.append(np.hypot(g[0] - truth[0], g[1] - truth[1]))
                assert errors[-1] < 0.012, f"{name}: {colour} {kind} error {errors[-1]:.4f} m"
        return got

    # every dumped layout: including the ones where a cube and its bin merge into one blob
    errors, missed, total = [], [], 0
    for seed, lay in _WEB["layouts"].items():
        truth = {(c, k): (-x, y) for k, key in (("cube", "cubes"), ("bin", "bins")) for c, x, y in lay[key]}
        got = detect(_render(cam, [(_cube if k == "cube" else _bin)(c, *p) for (c, k), p in truth.items()]), cam)
        for (c, k), p in truth.items():
            total += 1
            if got[c][k] == NOT_VISIBLE:
                missed.append((seed, c, k))
                continue
            errors.append(np.hypot(got[c][k][0] - p[0], got[c][k][1] - p[1]))
            assert errors[-1] < 0.012, f"seed {seed}: {c} {k} error {errors[-1]:.4f} m"
    print(f"layouts: {total - len(missed)}/{total} located, {len(missed)} not visible; "
          f"error mean {1000 * np.mean(errors):.1f} mm, max {1000 * max(errors):.1f} mm")
    assert not missed, f"not visible in clear view: {missed}"

    cube, box = _cube("red", -0.1, 0.22), _bin("blue", 0.05, 0.37)
    both = [cube, box]
    where = {("red", "cube"): (-0.1, 0.22), ("blue", "bin"): (0.05, 0.37)}
    check("clear", both, {**where, ("red", "bin"): None, ("blue", "cube"): None, ("yellow", "cube"): None})
    for part in (0.4, 0.6, 1.0):
        check(f"cube_hidden_{part}", both, {**where, ("red", "cube"): None}, [_cover(cam, cube, part)])
        check(f"bin_hidden_{part}", both, {**where, ("blue", "bin"): None, ("blue", "cube"): None}, [_cover(cam, box, part)])
    for yaw in (20, 45, 70):
        check(f"yaw_{yaw}", [_cube("yellow", 0.1, 0.2, yaw)], {("yellow", "cube"): (0.1, 0.2)})
    check("cube_in_own_bin", [_bin("red", 0, 0.37), _cube("red", 0, 0.37, z=TOP + _B["floor"] + CUBE / 2)],
          {("red", "cube"): None})
    check("held_high", [_cube("red", 0, 0.25, z=TOP + 0.17)], {("red", "cube"): None})
    check("off_frame", [_cube("red", 0.45, 0.25)], {("red", "cube"): None})
    check("cube_in_own_bin_keeps_bin", [_bin("red", 0, 0.37), _cube("red", 0, 0.37, z=TOP + _B["floor"] + CUBE / 2)],
          {("red", "bin"): (0, 0.37)})
    got = check("mis_sorted", [_bin("blue", 0, 0.37), _cube("red", 0, 0.37, z=TOP + _B["floor"] + CUBE / 2)],
                {("blue", "bin"): (0, 0.37)})["red"]["cube"]
    assert got == NOT_VISIBLE or np.hypot(got[0], got[1] - 0.37) < 0.012, f"mis_sorted: red cube at {got}"

    # random white bars over real layouts: whatever is still reported must be close to the truth
    rng, layouts, worst = np.random.default_rng(0), list(_WEB["layouts"].values()), 0.0
    for lay in layouts[:150]:
        truth = {(c, k): (-x, y) for k, key in (("cube", "cubes"), ("bin", "bins")) for c, x, y in lay[key]}
        objs = [(_cube if k == "cube" else _bin)(c, *p) for (c, k), p in truth.items()]
        bars = []
        for _ in range(rng.integers(1, 5)):
            mid = project(cam, [objs[rng.integers(len(objs))][1][0][0]])[0] + rng.uniform(-18, 18, 2)
            a, hw, hh = rng.uniform(0, np.pi), rng.uniform(3, 25), rng.uniform(2, 10)
            turn = np.array([(np.cos(a), np.sin(a)), (-np.sin(a), np.cos(a))])
            bars.append(mid + np.array([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]) @ turn)
        got = detect(_render(cam, objs, bars), cam)
        for (c, k), p in truth.items():
            if got[c][k] != NOT_VISIBLE:
                worst = max(worst, np.hypot(got[c][k][0] - p[0], got[c][k][1] - p[1]))
    print(f"random occluders: worst reported error {1000 * worst:.1f} mm")
    assert worst < 0.02
    print("self-test passed")


def _real(path):
    """Segmentation only, for a render whose camera is unknown: print the blobs found per colour."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"cannot read {path}")
    for colour in HUES:
        n, _, stats, mid = cv2.connectedComponentsWithStats(colour_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), colour))
        print(colour, [(tuple(map(int, mid[i])), int(stats[i, 4])) for i in range(1, n) if stats[i, 4] >= 100])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--debug", help="directory for rendered test images")
    p.add_argument("--real", help="also run colour segmentation on this image")
    args = p.parse_args()
    _selftest(args.debug)
    if args.real:
        _real(args.real)
