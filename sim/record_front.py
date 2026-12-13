"""Front-view videos of expert.py: a snapshot of it with video always on and no dataset. PREVIEW=<dir> saves stills there instead."""
import argparse
import itertools
import queue
import sys
import threading
import json
import os
import subprocess
import time
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", choices=["sort", "stack"], default="sort")
p.add_argument("--seeds", type=int, nargs=2, default=[9000, 9015])
p.add_argument("--record", help="directory for dataset episodes with 256x256 camera frames (successes only)")
p.add_argument("--dump", help="directory for state/action episodes, no cameras (first-try successes only)")
p.add_argument("--video", action="store_true")
p.add_argument("--disturb", action="store_true")
p.add_argument("--policy", help="bc.py checkpoint that replaces the scripted expert")
p.add_argument("--live", action="store_true")
p.add_argument("--play", action="store_true", help="one robot; type a colour to move that cube while it works")
p.add_argument("--tag", default=time.strftime("%m%d_%H%M%S"), help="suffix of the result JSON")
args = p.parse_args()
args.live = args.live or args.play
args.video = not args.play
PREVIEW = os.environ.get("PREVIEW")
TITLE = f"CODE RED G1 cube {args.task}ing"
app = AppLauncher({"enable_cameras": bool(args.record or args.video),
                   **({"headless": False, "visualizer": ["kit"]} if args.live else {})}).app

import numpy as np
import torch

from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

from recorder import ENV, Recorder
from scene import *

ORDER = ("red", "blue", "yellow")
SIZE, B = WEB["cube"], WEB["bin"]
OFF = (0.042, 0.145, -0.02)  # cube minus wrist at a good grasp, before rotation (x mirrored for the right hand)
YAW, PITCH = 0.0, 0.0  # degrees: fingers turned inward / tipped down, so they stay clear of the bin walls
MAX_STEPS = 3200
seeds = list(range(args.seeds[0], args.seeds[1] + 1))
n = 1 if args.play else min(len(seeds), 16) if args.live else len(seeds)
half, wall = B["inner"], B["wall"]
outer = 2 * (half + wall)
# (name suffix, offset from bin centre, size)
PARTS = [("floor", (0, 0, B["floor"] / 2), (outer, outer, B["floor"]))] + [
    (f"w{k}", (dx * (half + wall / 2), dy * (half + wall / 2), B["height"] / 2), (sx, sy, B["height"]))
    for k, (dx, dy, sx, sy) in enumerate([(-1, 0, wall, outer), (1, 0, wall, outer), (0, -1, outer, wall), (0, 1, outer, wall)])]
NAMES = [f"cube_{c}" for c in ORDER] + ([f"extra_{c}" for c in ORDER] if args.disturb and args.task == "sort" else [])
M = len(NAMES)
COLOUR = [k % 3 for k in range(M)]
PARK = [(-0.2 + 0.2 * (k % 3), -0.5, 0.1) for k in range(M)]  # extras wait on a shelf under the robot


@configclass
class SceneCfg(BaseSceneCfg):
    pass


cfg = SceneCfg(num_envs=n, env_spacing=2.5)
cfg.table = box("Table", (0.0, 0.35, TOP - 0.025), (0.84, 0.54, 0.05), (0.45, 0.35, 0.25))
for k, name in enumerate(NAMES):
    c = ORDER[COLOUR[k]]
    setattr(cfg, name, cube(name.title(), (0.2 * (COLOUR[k] - 1), 0.5 + 0.1 * (k // 3), TOP + SIZE / 2), SIZE, RGB[c]))
if M > 3:
    cfg.shelf = box("Shelf", (0.0, -0.5, 0.05), (0.6, 0.12, 0.05), (0.2, 0.2, 0.2))
for i, c in enumerate(ORDER):  # kinematic so each env can have its own bin colour order
    for part, _, size in PARTS:
        setattr(cfg, f"bin_{c}_{part}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Bin_{c}_{part}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.2 * (i - 1), 0.37, TOP + 0.3)),
            spawn=sim_utils.CuboidCfg(size=size, rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                                      collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RGB[c]))))
if args.record:  # dataset camera: above and in front of the head, so the head hides nothing
    cfg.camera = CameraCfg(prim_path="{ENV_REGEX_NS}/Cam", update_period=0.0, height=256, width=256, data_types=["rgb"],
                           spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 5.0)))
if args.video:
    cfg.view = CameraCfg(prim_path="{ENV_REGEX_NS}/View", update_period=0.0, height=720, width=1280, data_types=["rgb"],
                         spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.05, 8.0)))

viewer = None
if args.live:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    side_m = 2.5 * int(np.ceil(np.sqrt(n)))
    viewer = KitVisualizerCfg(eye=(0.0, 0.75 * side_m, 0.65 * side_m), lookat=(0.0, 0.0, 0.8))
    if args.play:
        viewer = KitVisualizerCfg(eye=(0.0, 1.5, 1.85), lookat=(0.0, 0.25, 1.05))
env = make_env(cfg, viewer)
if args.live:
    import carb

    carb.settings.get_settings().set("/app/window/title", TITLE)
    print(TITLE, "- close the Isaac window to stop", flush=True)
dev, origin = env.device, env.scene.env_origins
org = origin.cpu()
robot = env.scene["robot"]
wi = [list(robot.body_names).index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
T = lambda v: torch.tensor(v, dtype=torch.float32)  # planning runs on the CPU
closed = [hand_pose(env, 0.8, L_HAND).cpu(), hand_pose(env, 0.8, R_HAND).cpu()]
idle = T((IDLE_L, IDLE_R))
idle[0, 0], idle[1, 0] = -0.30, 0.30  # rest the hands outside the bins
idle[:, 1], idle[:, 2] = 0.10, 1.16
QW = T(QUAT)

cams = {name: env.scene.sensors[name] for name in ("camera", "view") if name in env.scene.sensors}
if args.record:
    cams["camera"].set_world_poses_from_view(origin + torch.tensor((0.0, 0.1, 1.8), device=dev), origin + torch.tensor((0.0, 0.32, 0.98), device=dev))
if args.video:
    eye, look = [torch.tensor(v, device=dev).repeat(n, 1) for v in ((0.0, 1.35, 1.95), (0.0, 0.2, 1.16))]
    cams["view"].set_world_poses_from_view(origin + eye, origin + look)


def rgb(name):
    return cams[name].data.output["rgb"].torch[..., :3].cpu().numpy().astype(np.uint8)


def place(name, local, env_ids=None):
    """Teleport one asset. local is (len(env_ids), 3) in env frame."""
    ids = torch.arange(n) if env_ids is None else torch.tensor(env_ids)
    pose = torch.cat([local + org[ids], T((0, 0, 0, 1)).expand(len(ids), 4)], 1).to(dev)
    obj = env.scene[name]
    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids.to(dev))
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids.to(dev))


def cube_positions():
    return torch.stack([env.scene[name].data.root_pos_w.torch for name in NAMES], 1).cpu() - org[:, None]


def wrists():
    return robot.data.body_pos_w.torch[:, wi].cpu() - org[:, None]


def correct(e, pos, present, bins):
    """Per object: is it where it belongs?"""
    out = []
    for k in range(M):
        q, c = pos[e, k], COLOUR[k]
        if not present[e, k]:
            out.append(False)
        elif args.task == "sort":
            count = int(sum(present[e, j] for j in range(M) if COLOUR[j] == c))
            out.append(bool(((q[:2] - bins[e, c]).abs() < half).all() and TOP + 0.02 < q[2] < TOP + B["floor"] + SIZE * count))
        else:  # red stays on the table, each next colour sits on the previous one
            on_level = abs(float(q[2]) - (TOP + SIZE * (k + 0.5))) < 0.012
            out.append(on_level and (k == 0 or (out[k - 1] and bool((q[:2] - pos[e, k - 1, :2]).norm() < 0.03))))
    return out


# (phase, steps). A miss or a change on the table jumps ahead to "open" or "up".
PHASES = [("over", 40), ("side", 30), ("reach", 30), ("close", 30), ("lift", 30), ("carry", 50), ("servo1", 25),
          ("servo2", 20), ("place", 25), ("open", 25), ("slide", 15), ("up", 30), ("home", 30)]
ID = {name: i for i, (name, _) in enumerate(PHASES)}


class Planner:
    """One pick-and-place state machine per env."""

    def __init__(self, bins):
        self.bins = bins
        self.phase, self.t = [None] * n, [0] * n
        self.r0, self.r1 = idle.expand(n, 2, 3).clone(), idle.expand(n, 2, 3).clone()
        self.q0, self.q1 = QW.expand(n, 2, 4).clone(), QW.expand(n, 2, 4).clone()
        self.h0, self.h1 = torch.zeros(n, 24), torch.zeros(n, 24)
        self.ref, self.quat, self.h = self.r0.clone(), self.q0.clone(), self.h0.clone()
        self.attempts, self.tries = [0] * n, [[0] * M for _ in range(n)]
        self.job = [None] * n

    def start(self, e, phase, wrist=None, hands=None, turned=None):
        """Begin a segment from the current reference. wrist is the active hand's target (None = both idle)."""
        self.phase[e], self.t[e] = ID[phase] if isinstance(phase, str) else phase, 0
        self.r0[e], self.q0[e], self.h0[e] = self.ref[e], self.quat[e], self.h[e]
        self.r1[e] = idle
        self.q1[e] = QW
        if wrist is not None:
            hand = self.job[e]["hand"]
            self.r1[e, hand] = wrist
            self.q1[e, hand] = self.job[e]["quat"] if turned is None else turned
        self.h1[e] = 0 if hands is None else hands

    def choose(self, e, pos, present):
        """Pick the next cube that is not in place; None if there is nothing (left) to do."""
        ok = correct(e, pos, present, self.bins)
        todo = [k for k in range(M) if present[e, k] and not ok[k] and TOP - 0.02 < pos[e, k, 2] < TOP + 0.2
                and abs(float(pos[e, k, 0])) < 0.33 and 0.08 < pos[e, k, 1] < 0.45]
        if args.task == "stack":
            todo = [k for k in todo if k > 0 and ok[k - 1]][:1]
        total = int(present[e].sum())
        if not todo or self.attempts[e] >= 2 * total:
            return None
        k = min(todo, key=lambda j: (self.tries[e][j], j))
        here = pos[e, k].clone()
        right = bool(here[0] > 0)
        if self.tries[e][k] % 2 and abs(float(here[0])) < 0.06:  # retry near the midline with the other hand
            right = not right
        side = -1.0 if right else 1.0
        yaw = T(-side * YAW / 57.29578)
        heading = quat_from_euler_xyz(T(0.0), T(0.0), yaw)
        rot = quat_from_euler_xyz(T(-PITCH / 57.29578), T(0.0), yaw)
        offset = quat_apply(rot, T((side * OFF[0], OFF[1], OFF[2])))
        if args.play:
            print(f"PLAY: going for {ORDER[COLOUR[k]]} with the {'right' if right else 'left'} hand ({sum(ok)}/{total} in bins)", flush=True)
        self.attempts[e] += 1
        self.tries[e][k] += 1
        return {"k": k, "hand": int(right), "side": side, "here": here, "offset": offset, "grasp": here - offset,
                "heading": heading, "quat": quat_mul(rot, QW)}

    def shift(self, job, dx=0.0, dy=0.0, dz=0.0):
        return quat_apply(job["heading"], T((job["side"] * dx, dy, 0.0))) + T((0.0, 0.0, dz))

    def goal(self, e, k, pos, present):
        if args.task == "stack":
            return torch.cat([pos[e, k - 1, :2], T((TOP + SIZE * (k + 0.5) + 0.004,))])
        c = COLOUR[k]
        already = sum(1 for j, good in enumerate(correct(e, pos, present, self.bins)) if good and COLOUR[j] == c and j != k)
        return torch.cat([self.bins[e, c], T((TOP + B["height"] + SIZE / 2 + 0.012 + SIZE * already,))])

    def advance(self, e, pos, present, wr):
        """Called when env e finishes a segment (or must replan): set up the next one. Returns False when done."""
        job, phase = self.job[e], self.phase[e]
        name = None if phase is None else PHASES[phase][0]
        if name in (None, "home"):
            self.job[e] = job = self.choose(e, pos, present)
            if job is None:
                self.start(e, "home")
                return False
            self.start(e, "over", job["grasp"] + self.shift(job, -0.04, -0.02, 0.14))
            return True
        k, hand, grasp = job["k"], job["hand"], job["grasp"]
        cube_now, wrist = pos[e, k], wr[e, hand]
        shut = closed[hand]
        name = PHASES[phase + 1][0]
        if name == "carry" and cube_now[2] < TOP + 0.09 + (job["here"][2] - TOP - SIZE / 2):
            name = "open"  # missed: let go and try again
        if name in ("carry", "servo1", "servo2", "place"):
            job["goal"] = self.goal(e, k, pos, present)
        if name == "side":
            self.start(e, name, grasp + self.shift(job, -0.035, 0.0, 0.01))
        elif name == "reach":
            self.start(e, name, grasp)
        elif name == "close":
            self.start(e, name, grasp, shut)
        elif name == "lift":
            self.start(e, name, grasp + T((0, 0, 0.17)), shut)
        elif name == "carry":
            self.start(e, name, job["goal"] - job["offset"] + T((0, 0, 0.09)), shut)
        elif name in ("servo1", "servo2"):  # servo on where the cube really is in the hand
            self.start(e, name, wrist + job["goal"] - cube_now + T((0, 0, 0.02)), shut)
        elif name == "place":
            self.start(e, name, wrist + job["goal"] - cube_now, shut)
        elif name == "open":
            job["low"] = wrist.clone()
            self.start(e, name, job["low"])
        elif name == "slide":
            self.start(e, name, job["low"] + self.shift(job, -0.035))
        elif name == "up":
            self.start(e, name, job["low"] + self.shift(job, -0.035, 0.0, 0.12))
        else:
            self.start(e, "home")
        return True

    def replan_if_changed(self, e, pos, wr):
        job = self.job[e]
        if job is None:
            return
        name, cube_now = PHASES[self.phase[e]][0], pos[e, job["k"]]
        if name in ("over", "side", "reach") and (cube_now - job["here"])[:2].norm() > (0.05 if name == "reach" else 0.025):  # the target was moved
            job["low"] = wr[e, job["hand"]].clone()
            self.start(e, "up", job["low"] + T((0, 0, 0.1)))
        elif name in ("carry", "servo1") and (cube_now - wr[e, job["hand"]]).norm() > 0.25:  # dropped on the way
            job["low"] = wr[e, job["hand"]].clone()
            self.start(e, "open", job["low"])

    def step(self):
        done = [False] * n
        for e in range(n):
            s = (self.t[e] + 1) / PHASES[self.phase[e]][1]
            s = min(s, 1.0)
            smooth = s * s * (3 - 2 * s)
            self.ref[e] = self.r0[e] + smooth * (self.r1[e] - self.r0[e])
            self.quat[e] = torch.nn.functional.normalize(self.q0[e] + smooth * (self.q1[e] - self.q0[e]), dim=1)
            self.h[e] = self.h0[e] + s * (self.h1[e] - self.h0[e])
            self.t[e] += 1
            done[e] = self.t[e] >= PHASES[self.phase[e]][1]
        return done


def disturb(e, rng, pos, present, planner, wr, step):
    """Move cubes that are still on the table to free spots and (sort) add cubes. Returns a log entry."""
    ok = correct(e, pos, present, planner.bins)
    hands = [wr[e, h] for h in (0, 1)]
    hands += [wr[e, h] + quat_apply(planner.quat[e, h], quat_apply(T((0.0, 0.0, -0.7071, 0.7071)), T(((1 - 2 * h) * OFF[0], OFF[1], OFF[2])))) for h in (0, 1)]

    def clear_of_hands(q):
        return all((q[:2] - h[:2]).norm() > 0.14 for h in hands)

    taken = [pos[e, k, :2].clone() for k in range(M) if present[e, k]]

    def free_spot():
        for _ in range(200):
            q = T((rng.uniform(-0.18, 0.18), rng.uniform(0.19, 0.26), TOP + SIZE / 2 + 0.001))
            if clear_of_hands(q) and all((q[:2] - other).norm() > 0.09 for other in taken):
                taken.append(q[:2])
                return q
        return None

    events = []
    movable = [k for k in range(M) if present[e, k] and not ok[k] and pos[e, k, 2] < TOP + 0.04 and clear_of_hands(pos[e, k])
               and not (args.task == "stack" and k == 0 and ok[1])]
    for k in rng.permutation(movable)[:int(rng.integers(1, 3))] if movable else []:
        q = free_spot()
        if q is not None:
            place(NAMES[k], q[None], [e])
            events.append({"step": step, "type": "move", "cube": NAMES[k], "to": [round(float(v), 3) for v in q[:2]]})
    if M > 3:
        for k in rng.permutation([3, 4, 5])[:int(rng.integers(0, 3))]:
            q = free_spot()
            if q is not None:
                place(NAMES[k], q[None], [e])
                present[e, k] = True
                events.append({"step": step, "type": "add", "cube": NAMES[k], "to": [round(float(v), 3) for v in q[:2]]})
    return events


typed = queue.Queue()
if args.play:
    threading.Thread(target=lambda: [typed.put(line.strip().lower()) for line in sys.stdin], daemon=True).start()
    print("PLAY: type red, blue or yellow + Enter to move that cube (also works after it is in its bin)", flush=True)


def user_move(colour, pos, planner, wr, rng):
    """Move one cube to a free spot away from both hands; the planner notices from the new position."""
    if colour not in ORDER:
        print("PLAY: type red, blue or yellow", flush=True)
        return
    k = ORDER.index(colour)
    for _ in range(300):
        q = T((rng.uniform(-0.18, 0.18), rng.uniform(0.19, 0.26), TOP + SIZE / 2 + 0.001))
        if all((q[:2] - wr[0, h, :2]).norm() > 0.14 for h in (0, 1)) and all(
                (q[:2] - pos[0, j, :2]).norm() > 0.09 for j in range(3) if j != k):
            place(NAMES[k], q[None], [0])
            planner.attempts[0], planner.tries[0] = 0, [0] * M
            print(f"PLAY: moved {colour} to x={float(q[0]):.2f} y={float(q[1]):.2f}", flush=True)
            return
    print("PLAY: the hands are in the way, try again in a moment", flush=True)


def episode(batch):
    """Run one batch of n seeds from reset to the end; returns one result dict per env."""
    env.reset()
    bins = torch.zeros(n, 3, 2)
    for e, s in enumerate(batch):
        for col, x, y in WEB["layouts"][str(s)]["bins"]:
            bins[e, ORDER.index(col)] = T((-x, y))
    for i, c in enumerate(ORDER):
        x_y = T([next((-x, y) for col, x, y in WEB["layouts"][str(s)]["cubes"] if col == c) for s in batch])
        place(f"cube_{c}", torch.cat([x_y, T((TOP + SIZE / 2,)).expand(n, 1)], 1))
        for part, off, _ in PARTS:
            place(f"bin_{c}_{part}", torch.cat([bins[:, i], T((TOP,)).expand(n, 1)], 1) + T(off))
    for k in range(3, M):
        place(NAMES[k], T(PARK[k]).expand(n, 3))
    for _ in range(3 if cams else 0):
        env.sim.render()  # otherwise the first recorded frame predates the camera pose
        for cam in cams.values():
            cam.update(0.0, force_recompute=True)

    present = torch.zeros(n, M, dtype=torch.bool)
    present[:, :3] = True
    start_xy = torch.zeros(n, 3, 2)
    for e, s in enumerate(batch):
        for col, x, y in WEB["layouts"][str(s)]["cubes"]:
            start_xy[e, ORDER.index(col)] = T((-x, y))
    task_bins = bins if args.task == "sort" else torch.zeros_like(bins)

    planner = Planner(bins)
    rngs = [np.random.default_rng([s, 7]) for s in batch]
    when = [int(r.integers(60, 600)) if args.disturb else -1 for r in rngs]
    events = [[] for _ in range(n)]
    done_at = [None] * n
    fix = torch.zeros(n, 2, 3)
    log = {"state": [], "action": [], "frames": []}
    rec = Recorder() if not (PREVIEW or args.live) else None  # live must not overwrite saved videos
    pos = cube_positions()
    if args.policy:
        import bc

        horizon = bc.load(args.policy).ck["horizon"]
    else:
        for e in range(n):  # short settle with both hands idle, then plan
            planner.phase[e] = ID["home"]
            planner.start(e, "home")

    for step in itertools.count() if args.play else range(horizon if args.policy else MAX_STEPS):
        tick = time.time()
        if args.live and not app.is_running():
            raise SystemExit
        pos, wr = cube_positions(), wrists()
        while args.play and not typed.empty():
            user_move(typed.get(), pos, planner, wr, rngs[0])
            pos = cube_positions()
        for e in range(n):
            if step == when[e]:
                events[e] = disturb(e, rngs[e], pos, present, planner, wr, step)
                for ev in events[e]:
                    pos[e, NAMES.index(ev["cube"])] = T((*ev["to"], TOP + SIZE / 2))
                if events[e]:
                    done_at[e] = None
        if args.policy:
            a = bc.act(read_state(env), start_xy.to(dev), task_bins.to(dev), step)
        else:
            for e in range(n):
                planner.replan_if_changed(e, pos, wr)
                if planner.t[e] >= PHASES[planner.phase[e]][1]:
                    busy = planner.advance(e, pos, present, wr)
                    if not busy and done_at[e] is None and step > when[e]:
                        done_at[e] = step
            planner.step()
            cmd = planner.ref + fix
            a = torch.cat([cmd[:, 0], planner.quat[:, 0], cmd[:, 1], planner.quat[:, 1], planner.h], 1).to(dev)
        if args.record or args.dump:  # observation t is read before action t is applied
            log["state"].append(read_state(env).cpu().numpy())
            log["action"].append(a.cpu().numpy())
        if args.record:
            log["frames"].append(rgb("camera"))
        if PREVIEW:
            if step % 100 == 0 or step in (80, 130):
                for e in (0, 7, 15):
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                                    "-i", "-", f"{PREVIEW}/env{e}_{step}.png"], input=rgb("view")[e].tobytes(), env=ENV, check=True)
                print("PREVIEW step", step, time.time(), flush=True)
            if step == 300:
                raise SystemExit
        if rec:
            rec.add(rgb("view"))
        env.step(a)
        if not args.policy:
            fix = (fix + 0.08 * (planner.ref - wrists())).clamp(-0.08, 0.08)
        if args.live:
            if step % 100 == 0:
                pos = cube_positions()
                ok = [correct(e, pos, present, bins) for e in range(n)]
                print(f"{TITLE}: seeds {batch[0]}-{batch[-1]} step {step} | episodes done {sum(d is not None for d in done_at)}/{n}"
                      f" | cubes correct {sum(map(sum, ok))}/{int(present.sum())}"
                      f" | success {sum(all(o[k] for k in range(M) if present[e, k]) for e, o in enumerate(ok))}", flush=True)
            time.sleep(max(0.0, 0.05 - (time.time() - tick)))  # no faster than real time
        if not (args.policy or args.play) and all(d is not None and step >= d + 30 for d in done_at):
            break

    pos = cube_positions()
    results = []
    mode = ("policy_" if args.policy else "") + args.task + ("_disturbed" if args.disturb else "")
    for e, s in enumerate(batch):
        ok = correct(e, pos, present, bins)
        there = [k for k in range(M) if present[e, k]]
        results.append({"seed": s, "task": mode, "cubes_correct": sum(ok), "cubes_present": len(there),
                        "success": all(ok[k] for k in there), "per_cube": {NAMES[k].removeprefix("cube_"): ok[k] for k in there},
                        "attempts": planner.attempts[e], "events": events[e], "steps": done_at[e] or step + 1,
                        "start": [[round(float(v), 3) for v in q] for q in start_xy[e]],
                        "final": {NAMES[k]: [round(float(v), 3) for v in pos[e, k]] for k in there}})
    if rec:
        rec.finish(results)
    if args.record or args.dump:
        data = {key: np.stack(v, 1) for key, v in log.items() if v}  # (env, T, ...)
        text = {"sort": "sort each cube into the bin of its colour", "stack": "stack the red, blue and yellow cubes"}[args.task]
        for e, r in enumerate(results):
            if not r["success"]:
                continue  # only successful demonstrations are training data
            end, s = r["steps"], r["seed"]
            if args.record:
                out = Path(args.record)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"episode_{s * 2 + (args.task == 'stack'):06d}.npz", state=data["state"][e, :end],
                                    action=data["action"][e, :end], frames=data["frames"][e, :end], seed=s, instruction=text)
            # bc.py is indexed by time step, so episodes with a retry or a disturbance would not line up
            if args.dump and not events[e] and r["attempts"] == (3 if args.task == "sort" else 2):
                out = Path(args.dump)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"{args.task}_{s:05d}.npz", state=data["state"][e, :end], action=data["action"][e, :end],
                                    seed=s, task=args.task, cubes=start_xy[e].numpy(), bins=task_bins[e].numpy())
    return results


def report(results):
    print(f"EXPERT task={results[0]['task']} episodes={len(results)} full_success={sum(r['success'] for r in results)}"
          f" cubes={sum(r['cubes_correct'] for r in results)}/{sum(r['cubes_present'] for r in results)}"
          f" first_try={sum(r['success'] and r['attempts'] <= r['cubes_present'] for r in results)}", flush=True)


if args.live:
    try:
        first = 0
        while app.is_running():  # repeat: next n seeds of the range, wrapping round
            report(episode([seeds[(first + i) % len(seeds)] for i in range(n)]))
            first += n
    except SystemExit:
        pass
    except Exception as err:  # closing the window tears physics down mid-step, while is_running() is still true
        if app.is_running() and "from backend" not in str(err):
            raise
        print("PLAY: simulation closed", flush=True)
else:
    results = episode(seeds)
    report(results)
    Path(f"front_{args.task}_{seeds[0]}_{args.tag}.json").write_text(json.dumps(results, indent=1))
app.close()
