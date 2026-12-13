#!/usr/bin/env python
"""CPU-only tests: CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/isaac62/bin/python tests/run.py
Never starts Isaac Sim or installs anything."""
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ in the source folders

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
