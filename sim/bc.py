"""Small behaviour-cloning MLP: (robot state, cube xy, bin xy, time step) -> 38-D action.

The policy is GIVEN cube and bin positions read from the simulator. It does not look at the camera.

  python bc.py --task sort [--data ../data/bc/train] [--out ../data/bc/sort] [--epochs 100] [--device cuda]
  python bc.py --self-test

Input files: *.npz with state (T,38), action (T,38), seed, task, cubes (3,2), bins (3,2); row t is step t, 20 Hz.
Closed loop:  import bc; bc.load(ckpt); a = bc.act(state_batch, cubes, bins, t)
  cubes and bins are the positions at t = 0 (as recorded), not the live ones; t counts env steps from reset.
"""
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = range(9000, 9030)
FREQS = 2.0 ** torch.arange(7)  # fastest time feature has a period of 1/64 of an episode
_policy = None


def features(state, cubes, bins, t, horizon):
    phase = (t.float() / horizon).clamp(0, 1)[:, None]
    angle = 2 * torch.pi * phase * FREQS.to(phase.device)
    return torch.cat([state, cubes.reshape(len(state), 6), bins.reshape(len(state), 6), phase, angle.sin(), angle.cos()], 1)


def network(n_in, width):
    return nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                         nn.Linear(width, width), nn.GELU(), nn.Linear(width, 38))


class Policy:
    def __init__(self, ck, device="cpu"):
        self.ck, self.device = ck, device
        self.net = network(len(ck["x_mean"]), ck["width"])
        self.net.load_state_dict(ck["model"])
        self.net.to(device).eval()
        self.norm = {k: ck[k].to(device) for k in ("x_mean", "x_std", "y_mean", "y_std")}

    @torch.no_grad()
    def act(self, state_batch, cubes, bins, t):
        """(B,38) state, (B,3,2) or (3,2) positions, int or (B,) step -> (B,38) action on state_batch's device."""
        state = torch.as_tensor(state_batch, dtype=torch.float32)
        home, state = state.device, state.to(self.device)
        n = len(state)
        cubes, bins = (torch.as_tensor(v, dtype=torch.float32, device=self.device).expand(n, 3, 2) for v in (cubes, bins))
        t = torch.as_tensor(t, device=self.device).expand(n)
        if state.shape != (n, 38) or not all(torch.isfinite(v).all() for v in (state, cubes, bins)):
            raise ValueError("state must be (B,38) and state, cubes, bins finite")
        m = self.norm
        x = (features(state, cubes, bins, t, self.ck["horizon"]) - m["x_mean"]) / m["x_std"]
        out = m["y_mean"] + self.net(x) * m["y_std"]  # y_std is 0 for constant dims, so those come out exact
        for i in (3, 10):
            out[:, i:i + 4] = nn.functional.normalize(out[:, i:i + 4], dim=1)
        return out.to(home)


def load(ckpt, device="cpu"):
    global _policy
    _policy = Policy(torch.load(ckpt, map_location="cpu", weights_only=True), device)
    return _policy


def act(state_batch, cubes, bins, t):
    if _policy is None:
        raise RuntimeError("call bc.load(ckpt) first")
    return _policy.act(state_batch, cubes, bins, t)


def read_episodes(data, task):
    """{seed: [(state, action, cubes, bins), ...]} for one task."""
    episodes, seen = {}, set()
    for path in sorted(Path(data).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            seen.add(str(z["task"]))
            if str(z["task"]) != task:
                continue
            seed = int(z["seed"])
            state, action, cubes, bins = (np.asarray(z[k], np.float32) for k in ("state", "action", "cubes", "bins"))
        n = len(state)
        if state.shape != (n, 38) or action.shape != (n, 38) or cubes.shape != (3, 2) or bins.shape != (3, 2) or not n:
            raise ValueError(f"{path}: bad shapes {state.shape} {action.shape} {cubes.shape} {bins.shape}")
        if not all(np.isfinite(v).all() for v in (state, action, cubes, bins)):
            raise ValueError(f"{path}: NaN/Inf")
        if seed in HELD_OUT:
            raise ValueError(f"{path}: seed {seed} is held out for evaluation")
        episodes.setdefault(seed, []).append((state, action, cubes, bins))
    if len(episodes) < 2:
        raise ValueError(f"need at least 2 seeds of task '{task}' in {data}, found {len(episodes)} (tasks seen: {sorted(seen)})")
    return episodes


def rows(episodes, seeds, horizon):
    xs, ys = [], []
    for s in seeds:
        for state, action, cubes, bins in episodes[s]:
            n = len(state)
            state, action, cubes, bins = map(torch.from_numpy, (state, action, cubes, bins))
            xs.append(features(state, cubes.expand(n, 3, 2), bins.expand(n, 3, 2), torch.arange(n), horizon))
            ys.append(action)
    return torch.cat(xs), torch.cat(ys)


def train(data, task, out, epochs=100, batch=1024, width=512, lr=1e-3, val_fraction=0.15, seed=0, device="cpu"):
    torch.manual_seed(seed)
    episodes = read_episodes(data, task)
    seeds = sorted(episodes)
    seeds = [seeds[i] for i in np.random.default_rng(seed).permutation(len(seeds))]
    n_val = max(1, round(val_fraction * len(seeds)))
    val_seeds, train_seeds = sorted(seeds[:n_val]), sorted(seeds[n_val:])
    horizon = max(len(e[0]) for v in episodes.values() for e in v)
    x, y = rows(episodes, train_seeds, horizon)
    vx, vy = rows(episodes, val_seeds, horizon)

    x_mean, x_std = x.mean(0), x.std(0).clamp(min=0.01)  # floor: do not blow tiny sim jitter up to unit size
    y_mean, y_std = y.mean(0), y.std(0)
    y_std = torch.where(y_std < 1e-4, 0.0, y_std)
    scale = torch.where(y_std == 0, 1.0, y_std)
    x, vx = ((v - x_mean) / x_std for v in (x, vx))
    y, vy_n = ((v - y_mean) / scale for v in (y, vy))
    x, y, vx, vy_n, vy, y_mean_d, y_std_d = (v.to(device) for v in (x, y, vx, vy_n, vy, y_mean, y_std))

    net = network(x.shape[1], width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    print(f"task={task} train {len(train_seeds)} seeds / {len(x)} rows, val {len(val_seeds)} seeds / {len(vx)} rows")
    with (out / "loss.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_mse_normalised", "val_mse_normalised", "val_wrist_error_mm"])
        for epoch in range(1, epochs + 1):
            net.train()
            total = 0.0
            for i in torch.randperm(len(x), device=device).split(batch):
                xb = x[i].clone()
                xb[:, :38] += 0.1 * torch.randn_like(xb[:, :38])  # noisy state, so it cannot just copy the current pose
                loss = nn.functional.mse_loss(net(xb), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(i)
            sched.step()
            net.eval()
            with torch.no_grad():
                pred = net(vx)
                val = nn.functional.mse_loss(pred, vy_n).item()
                err = (y_mean_d + pred * y_std_d - vy)[:, [0, 1, 2, 7, 8, 9]].reshape(-1, 3).norm(dim=1).mean().item()
            history.append((total / len(x), val))
            log.writerow([epoch, f"{total / len(x):.6f}", f"{val:.6f}", f"{1000 * err:.2f}"])
            f.flush()
            if val < best:
                best = val
                torch.save({"model": {k: v.cpu() for k, v in net.state_dict().items()}, "width": width, "horizon": horizon,
                            "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std, "task": task,
                            "train_seeds": train_seeds, "val_seeds": val_seeds, "epoch": epoch}, out / "policy.pt")
    if not (out / "policy.pt").exists() or best == float("inf"):
        raise RuntimeError("validation loss was never finite")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not importable: no loss plot")
    else:
        for values, name in zip(zip(*history), ("train (noisy state)", "validation")):
            plt.semilogy(range(1, epochs + 1), values, label=name)
        plt.xlabel("epoch")
        plt.ylabel("MSE, normalised action")
        plt.title(f"behaviour cloning, {task}")
        plt.legend()
        plt.savefig(out / "loss.png", dpi=120)
        plt.close()
    print(f"best val {best:.6f}; wrote {out / 'policy.pt'} and {out / 'loss.csv'}")
    return history


def self_test():
    """Synthetic data only: shows the code learns and round-trips, says nothing about the robot."""
    def episode(seed):
        rng = np.random.default_rng(seed)
        cubes, bins = rng.uniform(-0.2, 0.2, (2, 3, 2)).astype(np.float32)
        t = np.linspace(0, 1, 100, dtype=np.float32)
        action = np.zeros((100, 38), np.float32)
        action[:, 5:7] = action[:, 12:14] = 0.7071068  # constant quats, xyzw
        action[:, 0:3] = np.stack([cubes[0, 0] * (1 - t) + bins[0, 0] * t, cubes[0, 1] * (1 - t) + bins[0, 1] * t, 1 + 0.1 * t], 1)
        action[:, 14] = t
        return action + 0, action, cubes, bins

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(40):
            state, action, cubes, bins = episode(seed)
            np.savez(tmp / f"{seed}.npz", state=state, action=action, cubes=cubes, bins=bins, seed=seed, task="sort")
        history = train(tmp, "sort", tmp / "out", epochs=40, batch=256, width=128, lr=3e-3)
        assert history[-1][1] < 0.2 * history[0][1], history[-1]
        load(tmp / "out/policy.pt")
        state, action, cubes, bins = episode(1234)
        pred = act(state, cubes, bins, torch.arange(100))
        assert pred.shape == (100, 38)
        assert (pred[:, 0:3] - torch.from_numpy(action[:, 0:3])).norm(dim=1).mean() < 0.03
        assert torch.allclose(pred[:, 3:14][:, [0, 1, 2, 3, 7, 8, 9, 10]], torch.from_numpy(action[:, 3:14][:, [0, 1, 2, 3, 7, 8, 9, 10]]), atol=1e-5)
        assert torch.allclose(act(state[:1], cubes, bins, 0), pred[:1], atol=1e-5)
        assert len((tmp / "out/loss.csv").read_text().splitlines()) == 41
        np.savez(tmp / "leak.npz", state=state, action=action, cubes=cubes, bins=bins, seed=9000, task="sort")
        try:
            read_episodes(tmp, "sort")
        except ValueError as exc:
            assert "held out" in str(exc)
        else:
            raise AssertionError("accepted a held-out seed")
    print("bc self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--task", choices=["sort", "stack"])
    ap.add_argument("--data", default=ROOT / "data/bc/train")
    ap.add_argument("--out", help="default: data/bc/<task>")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.task:
        train(a.data, a.task, a.out or ROOT / "data/bc" / a.task, epochs=a.epochs, device=a.device)
    else:
        ap.error("--task or --self-test is required")
