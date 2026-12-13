"""Save a labelled video of every demonstration: videos/<task>/<success|failure>/seed_XXXX.mp4 plus videos/index.csv.

  rec = Recorder()
  rec.add(frames_batch)  # once per step: (N, H, W, 3) uint8, one row per env
  rec.finish(results)    # one dict per env, same order: seed, task, success, cubes_correct, per_cube

Frames are piped straight to one ffmpeg per env (lossless, unlabelled, in videos/.tmp-*), so memory does not grow.
The label and folder depend on the result, so finish() re-encodes each into place. After a crash the .mkv files remain.
Self-test (needs numpy):  python recorder.py
"""
import csv
import os
import subprocess
import tempfile
from pathlib import Path

FPS = 20
ROOT = Path(__file__).resolve().parents[1] / "videos"
# the simulator's library paths can break the system ffmpeg
ENV = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}
FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
X264 = ["-c:v", "libx264", "-threads", "1"]


class Recorder:
    def __init__(self, root=ROOT):
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, env=ENV)  # fail before the sim runs
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
        self.procs, self.frames = [], 0

    def add(self, frames_batch):
        if not self.procs:
            n, h, w, _ = frames_batch.shape
            self.height = h
            self.procs = [subprocess.Popen(
                [*FFMPEG, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                 "-c:v", "libx264rgb", "-threads", "1", "-preset", "ultrafast", "-qp", "0", str(self.tmp / f"{e}.mkv")],
                stdin=subprocess.PIPE, env=ENV) for e in range(n)]
        assert len(frames_batch) == len(self.procs) and frames_batch.dtype == "uint8"
        for proc, frame in zip(self.procs, frames_batch):
            try:
                proc.stdin.write(frame.tobytes())
            except OSError:  # covers BrokenPipeError, and EINVAL on Windows  # a dead encoder must not stop the run; finish() reports it
                pass
        self.frames += 1

    def finish(self, results):
        assert self.frames and len(results) == len(self.procs), "need frames, and one result per env"
        for proc in self.procs:
            try:
                proc.stdin.close()
            except OSError:  # covers BrokenPipeError, and EINVAL on Windows
                pass
        rows, failed = [], []
        for e, (proc, r) in enumerate(zip(self.procs, results)):
            raw, text, mp4 = (self.tmp / f"{e}{ext}" for ext in (".mkv", ".txt", ".mp4"))
            dest = self.root / r["task"] / ("success" if r["success"] else "failure") / f"seed_{r['seed']:04d}.mp4"
            colours = "  ".join(f"{c}:{'ok' if ok else 'MISS'}" for c, ok in r["per_cube"].items())
            text.write_text(f"seed {r['seed']}  {r['task']}  {r['cubes_correct']}/{len(r['per_cube'])} cubes  "
                            f"{'SUCCESS' if r['success'] else 'FAILURE'}\n{colours}")
            pad, font = max(34, self.height // 12), max(11, self.height // 36)
            label = (f"pad=iw:ih+{pad}:0:0:black,drawtext=font=monospace:textfile={text.name}:expansion=none:"
                     f"fontsize={font}:fontcolor=white:x=4:y=h-{pad - 4}")
            # cwd=tmp keeps the textfile path free of characters that need filtergraph escaping
            if proc.wait() or subprocess.run(
                    [*FFMPEG, "-i", raw.name, "-vf", label, *X264, "-crf", "20", "-pix_fmt", "yuv420p", mp4.name],
                    cwd=self.tmp, env=ENV).returncode:
                failed.append(r["seed"])
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(mp4, dest)
            raw.unlink()
            text.unlink()
            rows.append({**{k: r[k] for k in ("seed", "task", "success", "cubes_correct")}, **r["per_cube"],
                         "frames": self.frames, "path": dest.relative_to(self.root).as_posix()})
        if rows:
            index = self.root / "index.csv"
            new = not index.exists() or not index.stat().st_size
            with index.open("a", newline="") as f:
                out = csv.DictWriter(f, fieldnames=list(rows[0]))
                if new:
                    out.writeheader()
                out.writerows(rows)
        if failed:
            raise RuntimeError(f"ffmpeg failed for seeds {failed}; see {self.tmp}")
        self.tmp.rmdir()


def _selftest():
    import numpy as np

    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / ("a dir with, odd'chars" if os.name == "nt" else "a dir: with, odd'chars")  # NTFS bans ':'
        ok = [(True, True, True), (True, False, False), (False, False, False)]
        results = [{"seed": 7 + e, "task": "sort", "success": all(v), "cubes_correct": sum(v),
                    "per_cube": dict(zip(("red", "blue", "yellow"), v))} for e, v in enumerate(ok)]
        batch = np.stack([np.full((256, 256, 3), c, np.uint8) for c in (40, 120, 200)])
        for _ in range(2):  # second round checks overwrite and CSV append
            rec = Recorder(root)
            for _ in range(30):
                rec.add(batch)
            rec.finish(results)
        for e, r in enumerate(results):
            path = root / "sort" / ("success" if r["success"] else "failure") / f"seed_{r['seed']:04d}.mp4"
            probe = subprocess.check_output(
                ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                 "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(path)], env=ENV, text=True)
            assert probe.strip() == "256,290,20/1,30", probe
            raw = subprocess.check_output([*FFMPEG, "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                                           "-pix_fmt", "gray", "-"], env=ENV)
            img = np.frombuffer(raw, np.uint8).reshape(290, 256)
            assert abs(int(img[:256].mean()) - int(batch[e, 0, 0, 0])) <= 3, "wrong env in file"
            assert (img[256:] > 180).sum() > 100, "label did not render"
        lines = (root / "index.csv").read_text().splitlines()
        assert len(lines) == 7 and lines[0].startswith("seed,task") and sum(x.startswith("seed,") for x in lines) == 1
        assert not list(root.glob(".tmp-*"))
    print("recorder self-test OK")


if __name__ == "__main__":
    _selftest()
