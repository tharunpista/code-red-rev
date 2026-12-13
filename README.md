# code-red-rev: G1 cube sorting and stacking in Isaac Sim

A Unitree G1 with Inspire hands, in simulation, using CODE RED's seeded table layouts. Two tasks: **sort** three cubes into
the bins of their colour, and **stack** the red, blue and yellow cubes.

**The robot is driven by a hand-written script that reads cube and bin positions from the simulator.
GR00T N1.6 is installed but has not been trained, and it does not control the robot.**

## Live demo (one command)

Linux: `./codered.sh`   Windows: `codered.bat` (not tested on Windows; see "Windows" below)

The first run sets everything up. It then opens one G1 in Isaac Sim. Type `red`, `blue` or `yellow` and press Enter to move that cube; the robot goes and picks it up again. The robot is driven by a scripted controller that reads cube positions from the simulator, not by GR00T or a trained model. Close the Isaac window to stop.

## What is here

| path | what it is |
|---|---|
| `sim/expert.py` | scripted controller for sort and stack, with success checks and optional recording |
| `sim/scene.py`, `sim/common.py`, `sim/layouts.json` | layouts, scene parts, 38-D action and state (two wrist poses, 24 hand joints), 20 Hz |
| `sim/recorder.py` | one labelled video per episode: `videos/<task>/<success\|failure>/seed_XXXX.mp4`, plus `videos/index.csv` |
| `sim/analyse.py` | sorts the expert's failures into stages: `python analyse.py expert_sort_9000.json` |
| `sim/bc.py` | small behaviour-cloning MLP (see below) |
| `sim/perception.py` | finds cube and bin positions from one camera frame; not connected to the controller |
| `groot/` | GR00T N1.6 tooling: data contract, converter, validator, train and serve scripts, client, metrics |

## Run the scripted simulation

Use the `isaac62` Python, from `sim/`. Do not pass `-I` (the scripts import their neighbours).

```bash
cd sim
PY=~/miniconda3/envs/isaac62/bin/python
$PY expert.py --task sort  --seeds 9000 9029
$PY expert.py --task stack --seeds 9000 9029
```

Seeds run in parallel. Each run prints `EXPERT ... full_success=... cubes=...` and writes `expert_<task>_<first seed>.json`.

Videos are saved **only with `--record DIR`**, which also turns on the camera:

```bash
$PY expert.py --task sort --seeds 9000 9029 --record ../data/eval_raw
```

Videos go to `videos/`; the successful episodes are also written to `DIR` as `.npz`. Recording holds every frame in
memory until the end (by arithmetic about 7 GB for 30 seeds), so split the seed range if that is too much. Keep seeds 9000-9029 out of any
training directory. Sort and stack share seed numbers here, so their `.npz` files get different names but the same seeds.

`expert.py` has a `--live` flag (not yet tried).

## The small learned policy (`sim/bc.py`)

A three-layer MLP that imitates the script. **It is given the cube and bin positions from the simulator**, along with
the robot's state and the time step. It does not use the camera, so it is not a vision policy, and it is not GR00T.
One model per task; no action chunking.

```bash
$PY bc.py --self-test                               # synthetic data, CPU
$PY bc.py --task sort  [--device cuda]              # reads ../data/bc/train/*.npz, writes ../data/bc/sort/
$PY bc.py --task stack [--device cuda]
```

Input files need `state (T,38)`, `action (T,38)`, `seed`, `task` (`sort` or `stack`), `cubes (3,2)`, `bins (3,2)`.
The split is by seed; seeds 9000-9029 are refused. Output: `policy.pt` (best validation loss), `loss.csv`, and
`loss.png` if matplotlib imports.

For closed-loop use: `bc.load(ckpt)`, then `bc.act(state_batch, cubes, bins, t)`, where `cubes` and `bins` are the
positions at the start of the episode and `t` is the step number.

The script corrects its placement using live cube positions; this policy gets only the starting ones, plus the robot state.

**Not connected yet:** at the time of writing, `expert.py` neither writes these `data/bc` files nor has a `--policy` flag.

## Status

| item | state |
|---|---|
| scripted sort | Seeds 9000-9015, an earlier version of the script (the one in `sim/record_front.py`): 6/16 full successes, 32/48 cubes. `sim/expert.py` has changed since and has **not been run** in its current form |
| scripted sort, seeds 9000-9029 | _not measured_ |
| scripted stack, seeds 9000-9029 | _not measured_ |
| videos | 16 front-view sort videos recorded locally with `sim/record_front.py`; not stored in git |
| `bc.py` | passes its synthetic self-test only. No real data, training or closed-loop run: success _not measured_ |
| GR00T N1.6 | installed, **not trained**, never run on the GPU here, does not control the robot |
| closed-loop GR00T rollout (`sim/rollout.py`) | **not written** (dropped when training was dropped) |
| base vs fine-tuned comparison | _no numbers_ |
| `perception.py` | has a test on synthetic renders; not verified on Isaac frames here |

Seeds 9000-9015 were used while developing the script, so they are not held out for the **script**. They can still be
held out for a learned policy, as long as no training data comes from them.

## GR00T, if training is picked up again

The pieces exist but the chain has never run end to end: `expert.py --record` (about seeds 1000-1199 for sort,
1200-1399 for stack) -> `groot/to_lerobot.py RAW OUT` -> `groot/validate_dataset.py` -> `groot/train.sh`
-> `groot/serve.sh` -> `groot/policy_client.py` -> a rollout script that still has to be written.
`serve.sh` refuses to start without a fine-tuned checkpoint. See `groot/INSTALL.md` and `groot/DATA_CONTRACT.md`.

## One-command setup

Needs Linux x86_64, an NVIDIA GPU with a working driver, about 40 GB free, `git`, `ffmpeg` and `uv`.

```bash
./setup.sh                      # downloads Isaac Lab + Isaac Sim 6.2 into third_party/
export OMNI_KIT_ACCEPT_EULA=YES  # your acceptance of the NVIDIA Isaac Sim licence
./run.sh sort                   # or: ./run.sh stack 1200 1215
```

Robot and ground assets are downloaded from NVIDIA's servers on the first run. GR00T (`groot/`) is not covered by this setup.

## Windows

**Status: none of this has been run on Windows, and the simulation is not expected to work with `setup.bat` alone.**

The simulation drives the robot with Isaac Lab's Pink IK action.

| claim | status |
|---|---|
| The standard Isaac Lab install has no Pink IK on Windows (`pin`, `pin-pink`, `daqp` are Linux-only; Isaac Lab's docs say its Pink IK tasks cannot run there) | VERIFIED, from the pinned Isaac Lab source |
| No `pip` / `uv` route: PyPI has no Windows wheel in any release of `pin` or `libpinocchio` | VERIFIED, PyPI, December 2026 |
| Isaac Sim 6.2 does not fill the gap: its Linux `isaacsim-robot-motion` wheel bundles Pink and Pinocchio, the Windows wheel has no such extension | VERIFIED, wheel contents |
| Pink IK can be made to work with Isaac Sim 6.2 on Windows | **UNVERIFIED** |

### What `setup.bat` does

Double-click `setup.bat`, or run it from a terminal (`setup.bat -Check` only tests the machine). It checks the NVIDIA GPU,
free disk (40 GB, the Linux figure) and long-path support, installs missing `git`, `ffmpeg` and `uv` with `winget`, asks
you to type `YES` for the Isaac Sim licence, and installs Isaac Lab and Isaac Sim into `third_party\`. It then checks for
Pink IK and **ends with an error if it is missing**, which is expected on Windows. It warns you before the download.
Isaac Lab lists Windows 11 only; Windows 10 is unverified.

### Possible route for Pink IK (UNVERIFIED, not scripted)

conda-forge does publish Pinocchio for 64-bit Windows. In a Miniforge environment:

```bat
conda create -n codered -c conda-forge python=3.12 pinocchio-python=3.9.0
conda activate codered
pip install --no-deps pin-pink==3.3.0
pip install daqp==0.8.5 qpsolvers loop-rate-limiters typing-extensions
```

Isaac Sim 6.2 and the pinned Isaac Lab then have to be installed into that same environment (`isaaclab.bat` in
`third_party\IsaacLab` uses the active conda environment). Unknown: whether conda's Pinocchio libraries load alongside
Isaac Sim's own, and whether later installs leave these packages alone. 3.9.0 is the Pinocchio version in the Linux lock.

### Run

In a Command Prompt:

```bat
set OMNI_KIT_ACCEPT_EULA=YES
rem only for the conda route:
set CODERED_PYTHON=%CONDA_PREFIX%\python.exe
run.bat sort
run.bat stack 1200 1215
```

In PowerShell use `$env:OMNI_KIT_ACCEPT_EULA="YES"` and `.\run.bat sort`. `run.bat` stops early if Pink IK cannot be imported.

Also unverified: whether the video labels render with the Windows `ffmpeg` build. `python sim\recorder.py` (needs numpy)
tests that without the simulator.
