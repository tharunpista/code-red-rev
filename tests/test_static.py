"""layouts.json, syntax, and setup.sh / run.sh behaviour. Nothing here can reach Isaac Sim or an installer."""
import ast
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = set(range(9000, 9030))
TRAIN = {"sort": set(range(1000, 1200)), "stack": set(range(1200, 1400))}  # sim/expert.py docstring
COLOURS = ["blue", "red", "yellow"]


class Layouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "sim/layouts.json").read_text())
        cls.seeds = {int(s) for s in cls.data["layouts"]}

    def test_431_seeds(self):
        self.assertEqual(len(self.data["layouts"]), 431)

    def test_eval_and_training_seeds_present_and_disjoint(self):
        self.assertLessEqual(EVAL, self.seeds)
        for task, seeds in TRAIN.items():
            self.assertLessEqual(seeds, self.seeds, task)
            self.assertFalse(seeds & EVAL, task)
        self.assertFalse(TRAIN["sort"] & TRAIN["stack"])

    def test_bc_holds_out_the_eval_seeds(self):
        line = next(x for x in (ROOT / "sim/bc.py").read_text().splitlines() if x.startswith("HELD_OUT"))
        start, stop = ast.literal_eval(line.split("range", 1)[1])
        self.assertEqual(set(range(start, stop)), EVAL)

    def test_each_layout_is_well_formed(self):
        t = self.data["table"]
        for seed, lay in self.data["layouts"].items():
            for kind in ("cubes", "bins"):
                self.assertEqual(sorted(c for c, _, _ in lay[kind]), COLOURS, (seed, kind))
                for _, x, z in lay[kind]:
                    self.assertTrue(t["minX"] <= x <= t["maxX"] and t["minZ"] <= z <= t["maxZ"], (seed, kind, x, z))


class Syntax(unittest.TestCase):
    def test_shell(self):
        for script in ("setup.sh", "run.sh", "groot/train.sh", "groot/serve.sh"):
            with self.subTest(script):
                r = subprocess.run(["bash", "-n", ROOT / script], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_python(self):
        """Also covers sim/expert.py and sim/scene.py, which cannot be imported without Isaac."""
        for path in (p for d in ("sim", "tools", "groot") for p in (ROOT / d).glob("*.py")):
            with self.subTest(path.name):
                compile(path.read_bytes(), str(path), "exec")

    @unittest.skipUnless(shutil.which("node"), "node not on PATH")
    def test_layout_js(self):
        r = subprocess.run(["node", "--check", ROOT / "sim/layout.js"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class RunSh(unittest.TestCase):
    def run_sh(self, *args, python="/bin/echo", eula="YES"):
        # /bin/echo stands in for Isaac's python: the final exec only prints its arguments
        env = {**os.environ, "CODERED_PYTHON": python, "OMNI_KIT_ACCEPT_EULA": eula}
        return subprocess.run(["bash", ROOT / "run.sh", *args], env=env, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=30)

    def assert_error(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertNotIn("expert.py", result.stdout)

    def test_missing_python(self):
        self.assert_error(self.run_sh(python="/nonexistent"), "Run ./setup.sh first")

    def test_eula_not_accepted(self):
        self.assert_error(self.run_sh(eula=""), "OMNI_KIT_ACCEPT_EULA=YES")

    def test_first_seed_without_last(self):
        self.assert_error(self.run_sh("sort", "9000"), "give a last seed too")

    def test_arguments_passed_to_expert(self):
        for args, want in (((), "--task sort --seeds 9000 9015"),
                           (("stack",), "--task stack --seeds 9000 9015"),
                           (("stack", "1200", "1215", "--record", "d"), "--task stack --seeds 1200 1215 --record d")):
            with self.subTest(args=args):
                r = self.run_sh(*args)
                self.assertEqual((r.returncode, r.stdout.strip()), (0, f"-u expert.py {want}"), r.stderr)


class SetupSh(unittest.TestCase):
    def run_setup(self, *args, gpu=True, answer=""):
        """A copy of setup.sh in a temp dir, with stub tools: git and uv always fail, so nothing can install."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copy(ROOT / "setup.sh", tmp)
            stubs = {"uname": 'case $1 in -s) echo Linux;; -m) echo x86_64;; esac', "nvidia-smi": f"exit {int(not gpu)}",
                     "df": "printf 'Avail\\n500G\\n'", "ffmpeg": "exit 0", "git": "exit 97", "uv": "exit 97"}
            for name, body in stubs.items():
                (tmp / name).write_text(f"#!/bin/sh\n{body}\n")
                (tmp / name).chmod(0o755)
            env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}"}
            env.pop("OMNI_KIT_ACCEPT_EULA", None)
            return subprocess.run(["bash", tmp / "setup.sh", *args], env=env, input=answer, capture_output=True,
                                  text=True, timeout=30)

    def test_check_passes(self):
        r = self.run_setup("--check")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "Machine checks passed."), r.stderr)

    def test_check_without_gpu(self):
        r = self.run_setup("--check", gpu=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("ERROR: needs an NVIDIA GPU", r.stderr)

    def test_licence_refused(self):
        r = self.run_setup(answer="no\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("licence not accepted", r.stderr)

    def test_licence_prompt_without_input_explains_itself(self):
        r = self.run_setup()
        self.assertEqual(r.returncode, 1)
        self.assertIn("licence not accepted", r.stderr)

    def test_unknown_argument_rejected(self):
        """A typo such as --chek must not fall through to the full install."""
        r = self.run_setup("--chek")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Isaac Sim licence", r.stdout, "went on to the installer")
