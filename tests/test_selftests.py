"""Each script's own self-test, in a subprocess: exit status AND its final OK line."""
import importlib.util
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROOT = ROOT.parent / "robotics"  # same default as groot/
GROOT_PY = GROOT / "groot-n16-venv/bin/python"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def has(python, modules):
    code = f"import {','.join(modules)}"
    return subprocess.run([python, "-c", code], env=ENV, capture_output=True).returncode == 0


class SelfTests(unittest.TestCase):
    def run_script(self, script, ok, *args, modules=(), tools=(), python=sys.executable):
        for tool in tools:
            if not shutil.which(tool):
                self.skipTest(f"{tool} not on PATH")
        missing = [m for m in modules if not importlib.util.find_spec(m)]
        if missing and python == sys.executable:
            self.skipTest(f"missing in {python}: {', '.join(missing)}")
        path = ROOT / script
        r = subprocess.run([python, path.name, *args], cwd=path.parent, env=ENV, text=True,
                           capture_output=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-4000:])
        self.assertIn(ok, r.stdout)

    def converter(self, script, **kw):
        """isaac62 has no pandas; fall back to the GR00T venv, which train.sh uses for these."""
        modules = ("numpy", "pandas", "pyarrow", "scipy")
        python = sys.executable
        if not has(python, modules):
            if not (GROOT_PY.exists() and has(GROOT_PY, modules)):
                self.skipTest(f"need {', '.join(modules)}: not in {python} nor {GROOT_PY}")
            python = str(GROOT_PY)
            print(f"[{python}] ", end="", file=sys.stderr, flush=True)
        self.run_script(script, "self-test OK", "--self-test", python=python, **kw)

    def test_bc(self):
        self.run_script("sim/bc.py", "bc self-test OK", "--self-test", modules=("numpy", "torch"))

    def test_perception(self):
        self.run_script("sim/perception.py", "self-test passed", modules=("numpy", "cv2"))

    def test_recorder(self):
        self.run_script("sim/recorder.py", "recorder self-test OK", modules=("numpy",), tools=("ffmpeg",))

    def test_gallery(self):
        self.run_script("tools/gallery.py", "gallery self-test OK", "--self-test")

    def test_augment(self):
        self.run_script("tools/augment.py", "augment self-test OK", "--self-test", modules=("numpy", "cv2"))

    def test_to_lerobot(self):
        self.converter("groot/to_lerobot.py", tools=("ffmpeg",))

    def test_validate_dataset(self):
        self.converter("groot/validate_dataset.py", tools=("ffmpeg", "ffprobe"))

    def test_eval_metrics(self):
        self.run_script("groot/eval_metrics.py", "self-test OK", "--self-test")

    def test_policy_client(self):
        # msgpack/zmq are not checked: policy_client.py finds them itself when isaac62 lacks them
        for path in (GROOT_PY, GROOT / "Isaac-GR00T"):
            if not path.exists():
                self.skipTest(f"{path} not found (fake GR00T server needs it)")
        self.run_script("groot/policy_client.py", "self-test OK", "--self-test", modules=("numpy", "scipy"))
