"""CODE RED's table, bins and cubes in Isaac. Web frame (x left+, z forward) maps to Isaac (-x, y)."""
import json
from pathlib import Path

from common import *

WEB = json.loads((Path(__file__).parent / "layouts.json").read_text())
TOP = 0.98  # web table top 0.75 plus the 0.23 the Isaac robot stands higher (pelvis at 1.0)
RGB = {"red": (0.85, 0.05, 0.05), "blue": (0.05, 0.2, 0.85), "yellow": (0.95, 0.8, 0.05)}


def scene_cfg(seed, num_envs=1):
    lay, t, b, size = WEB["layouts"][str(seed)], WEB["table"], WEB["bin"], WEB["cube"]
    items = {"table": box("Table", (0.0, (t["minZ"] + t["maxZ"]) / 2, TOP - 0.025),
                          (t["maxX"] - t["minX"], t["maxZ"] - t["minZ"], 0.05), (0.45, 0.35, 0.25))}
    half, wall, height = b["inner"], b["wall"], b["height"]
    outer = 2 * (half + wall)
    for colour, x, z in lay["bins"]:
        x = -x
        items[f"bin_{colour}"] = box(f"Bin_{colour}", (x, z, TOP + b["floor"] / 2), (outer, outer, b["floor"]), RGB[colour])
        for k, (dx, dy, sx, sy) in enumerate([(-1, 0, wall, outer), (1, 0, wall, outer), (0, -1, outer, wall), (0, 1, outer, wall)]):
            items[f"bin_{colour}_{k}"] = box(f"Bin_{colour}_{k}", (x + dx * (half + wall / 2), z + dy * (half + wall / 2), TOP + height / 2),
                                             (sx, sy, height), RGB[colour])
    for colour, x, z in lay["cubes"]:
        items[f"cube_{colour}"] = cube(f"Cube_{colour}", (-x, z, TOP + size / 2), size, RGB[colour])

    @configclass
    class SceneCfg(BaseSceneCfg):
        pass

    cfg = SceneCfg(num_envs=num_envs, env_spacing=2.5)
    for name, item in items.items():
        setattr(cfg, name, item)
    return cfg
