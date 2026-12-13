# GR00T N1.6 data contract: G1 + Inspire hands, sort 3 cubes into 3 bins (`new_embodiment`)

Code read: `~/robotics/Isaac-GR00T`, ref `origin/n1d6` @ `9b37aa1` (no local `n1d6` branch).
All `gr00t/...` citations are at that ref (`git show origin/n1d6:<path>`). IsaacLab citations are under
`~/robotics/IsaacLab/source/`. Items marked **[UNVERIFIED]** were not proven.
The checkout is `n1.6-release` @ `ead5283`, which differs: there the letterbox pad is always applied to
training images; on `origin/n1d6` it is opt-in. Train from one ref and record which. Square frames avoid the difference.

## 1. Layout

```
<train_dir>/                     # test episodes go in a SEPARATE directory, same layout
  meta/info.json
  meta/episodes.jsonl
  meta/tasks.jsonl
  meta/modality.json
  meta/stats.json                # generated, do not hand-write
  meta/relative_stats.json       # generated
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.ego_view/episode_000000.mp4
```
Evidence: `getting_started/data_preparation.md:19-37`; `gr00t/data/dataset/lerobot_episode_loader.py:141-183`.
Chunk = `episode_index // chunks_size` (loader:319-322).

## 2. Vectors: store 42-D, not the 38-D sim action

`type=EEF` accepts xyz+rot6d, xyz+rotvec or a 4x4 matrix, no quaternion (`gr00t/data/state_action/pose.py:666-685`).
rot6d is the first two **rows** of R (pose.py:443-453).

| slice | modality key | action | observation.state |
|---|---|---|---|
| 0:9 | `left_wrist_eef_9d` | commanded left wrist, xyz + rot6d | measured `left_wrist_yaw_link`, xyz + rot6d |
| 9:18 | `right_wrist_eef_9d` | commanded right wrist | measured `right_wrist_yaw_link` |
| 18:42 | `hands` | 24 hand joint targets, rad | 24 measured hand joint positions, rad, same order |

Convert with `pack42` / `unpack42` in `validate_dataset.py`: record `pack42(action38)`, at inference send `unpack42(pred)` to the sim.

Sim side:
- 38-D = left wrist 7, right wrist 7, 24 hands (`sort3/common.py:100-104`; `isaaclab_tasks/.../contrib/pick_place/pickplace_unitree_g1_inspire_hand_env_cfg.py:192-197`; frame tasks left then right at :399, :406).
- Quaternions are **xyzw** (`isaaclab/isaaclab/utils/math.py:166-179`). GR00T `pose.py:467` defaults to **wxyz**: never pass a raw quat without an explicit order.
- Wrist poses are in the **env frame** (world minus `env_origins`; `isaaclab/isaaclab/envs/mdp/actions/pink_task_space_actions.py:209-231`). State: `body_pos_w - env_origins` and the body world quat.
  Do not reuse `g1_obs.eef_in_base` (pelvis frame, written for the N1.7 bridge).
- **[UNVERIFIED]** that the pink `FrameTask` target frame coincides with the `left_wrist_yaw_link` body pose. Check once: hold a target, compare.
- Hand slot order (L at 0-4, 10-14, 20, 22 of the 24):
  `L_{index,middle,pinky,ring}_proximal, L_thumb_proximal_yaw, R_(same 5), L_{index,middle,pinky,ring}_intermediate,
  L_thumb_proximal_pitch, R_(same 5), L_thumb_intermediate, R_thumb_intermediate, L_thumb_distal, R_thumb_distal`
  (env cfg:358-384). The action term resolves names without `preserve_order` (pink_task_space_actions.py:76), so slots
  follow articulation order; the joint table in `sort3/geometry.log` (indices 29-52) matches the list. In the recorder,
  assert `term._hand_joint_names == cfg.hand_joint_names` and read state by those joint ids.
- 24 independent sim joints are not the real Inspire hand's actuator set: this contract is sim-only.

## 3. Parquet, one row per control step (20 Hz)

| column | type | note |
|---|---|---|
| `observation.state` | list<float32>[42] | must load as `np.ndarray`, else slicing is silently skipped (loader:291-294) |
| `action` | list<float32>[42] | absolute targets |
| `timestamp` | float | `frame_index / 20` |
| `frame_index`, `episode_index` | int | |
| `task_index` | int | row in tasks.jsonl (loader:328-340) |

**Alignment rule:** in row t, state and image are read **before** `env.step(action[t])`. The order to record is:
read obs, compute action, append (obs, action), step. After `reset()`, step/render until the first image is current.
No file check can prove this ordering after the fact.

LeRobot also usually carries `index` and `next.done`; the training loader reads neither.

## 4. Meta files

`meta/info.json` (loader:178-183; `fps` silently defaults to 30 if absent):
```json
{
  "codebase_version": "v2.0",
  "total_episodes": 1, "total_frames": 600, "total_tasks": 1, "total_videos": 1, "total_chunks": 1,
  "splits": {"train": "0:1"},
  "robot_type": "g1_inspire",
  "fps": 20,
  "chunks_size": 1000,
  "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
  "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
  "features": {
    "observation.state": {"dtype": "float32", "shape": [42]},
    "action": {"dtype": "float32", "shape": [42]},
    "observation.images.ego_view": {"dtype": "video", "shape": [256, 256, 3], "names": ["height", "width", "channel"]},
    "timestamp": {"dtype": "float32", "shape": [1]},
    "frame_index": {"dtype": "int64", "shape": [1]},
    "episode_index": {"dtype": "int64", "shape": [1]},
    "task_index": {"dtype": "int64", "shape": [1]}
  }
}
```
`total_*` and `splits` are LeRobot bookkeeping (fill with real counts); the GR00T loader reads none of them.
20 Hz = decimation 6 at dt 1/120 (`sort3/common.py`; `geometry.log` "step-size : 0.05").
Every feature whose dtype contains `float` must exist in the parquet, because stats are computed for it (`gr00t/data/stats.py:103-111`).

`meta/episodes.jsonl`, one line per episode, `episode_index` 0..N-1 in order:
```json
{"episode_index": 0, "tasks": ["sort the cubes into the bins of the same color"], "length": 600, "seed": 1000}
```
`length` = parquet rows = video frames (loader:555-566) and must be at least 16.
`seed` is **our** extra field. GR00T has no split support (`gr00t/data/dataset/factory.py:26-28` rejects eval;
info.json `splits` is not read), so train and test are separate directories with disjoint seeds. Closed-loop
evaluation seeds must also be outside the training seeds. The recorder must actually seed cube placement with it.

`meta/tasks.jsonl`:
```json
{"task_index": 0, "task": "sort the cubes into the bins of the same color"}
```
The processor lowercases and strips punctuation (`gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py:376-378`).

`meta/modality.json` (`data_preparation.md:115-137`):
```json
{
  "state": {
    "left_wrist_eef_9d": {"start": 0, "end": 9},
    "right_wrist_eef_9d": {"start": 9, "end": 18},
    "hands": {"start": 18, "end": 42}
  },
  "action": {
    "left_wrist_eef_9d": {"start": 0, "end": 9},
    "right_wrist_eef_9d": {"start": 9, "end": 18},
    "hands": {"start": 18, "end": 42}
  },
  "video": {"ego_view": {"original_key": "observation.images.ego_view"}},
  "annotation": {"human.task_description": {"original_key": "task_index"}}
}
```

## 5. Modality config (save as `g1_inspire_sort3_config.py`)

```python
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

KEYS = ["left_wrist_eef_9d", "right_wrist_eef_9d", "hands"]
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

g1_inspire_sort3 = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS, sin_cos_embedding_keys=["hands"]),
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=KEYS, action_configs=[ABS, ABS, ABS]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(g1_inspire_sort3, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
```
- Registration: `gr00t/configs/data/embodiment_configs.py:349-355`. Projector id 10 (processing:44).
- State keys share the action key names, so each is its own relative reference (`state_action_processor.py:343-353`); reference and action dims must match (:643-645). Stats require state `delta_indices[-1] == action delta_indices[0]` (stats.py:140-143).
- **Why absolute:** `sort3/common.py:100-104` commands a fixed wrist quaternion and a fixed idle right wrist. As absolute
  targets those dimensions are exactly constant, normalise to 0 and decode back exactly (`gr00t/data/utils.py:87-98`).
  As relative EEF targets they become `R_state^T R_cmd`, i.e. IK tracking jitter stretched to [-1, 1].
- Option for demos whose orientation really varies: give both wrist keys
  `ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF, format=ActionFormat.XYZ_ROT6D)`. Stored data is
  unchanged. State keys share the action key names, so each is its own reference (`state_action_processor.py:343-353`);
  reference and action dims must match (:643-645); stats require state `delta_indices[-1] == action delta_indices[0]`
  (stats.py:140-143).
- Representation and horizon 16 are **design choices**, not N1.6 requirements. Which trains best is **[UNVERIFIED]**.

Effective limits come from the base checkpoint `nvidia/GR00T-N1.6-3B` `processor_config.json` (snapshot `d0814e7`),
because `from_pretrained` drops most launcher overrides (processing:530-547): state and action padded to **128**,
horizon **<= 50**, `apply_sincos_state_encoding=true` (so `hands` becomes 48; state total 66), min/max (not percentile)
normalisation with clipping. `use_relative_action=True` is forced by `gr00t/experiment/launch_finetune.py:75` (it affects only keys set to RELATIVE).
The 29/29/16 in `configs/model/gr00t_n1d6.py` are not the limits.

## 6. Statistics

- `meta/stats.json`: `mean,std,min,max,q01,q99` for each float column (stats.py:67-77).
- `meta/relative_stats.json`: per RELATIVE key, the same six with shape (16, 9) (stats.py:146-233); `{}` with the default config.
- Gate for the relative option: after the first recorded episodes check `max - min` per dimension in this file. Rotation ranges around 1e-3 mean the model is learning noise.
- Training creates both (factory.py:43-48). **Existing entries are never recomputed** (stats.py:107-108, 223-229): delete both files after changing data, frame, or horizon.
- `python gr00t/data/stats.py` alone does not import your config, so it cannot see `new_embodiment` (stats.py:242-244). To run it by hand, from the repo, with the config's folder on `PYTHONPATH`:
  `python -c "import g1_inspire_sort3_config; from gr00t.data.stats import main; from gr00t.data.embodiment_tags import EmbodimentTag as T; main('<train_dir>', T.NEW_EMBODIMENT)"`
- Min/max hazard: a dimension that is nearly but not exactly constant (e.g. the measured idle right wrist) is stretched to [-1, 1], turning physics jitter into full-range input. Inspect `max - min`; if the right arm is never used, consider removing it from the *state* keys.

## 7. Video

- MP4, **h264 yuv420p**, 20 fps constant, exactly one frame per parquet row, RGB content (`data_preparation.md:39-43`; loader:380-401, 562-566).
- Default backend is `torchcodec` (`gr00t/configs/data/data_config.py:80`); frames are fetched by index (`gr00t/utils/video_utils.py:378-381`).
- Size is not fixed by the loader; recommended 256x256 square (the checkpoint resizes the shortest edge to 256, crop fraction 0.95). Other sizes work if info.json says so.
- One camera, key `ego_view`. `sort3/common.py` has **no camera yet**; the pose in `groot_bridge/sim_dryrun.py` is a start. That the cubes, bins and hands are all in view is **[UNVERIFIED]**. Use the identical camera for evaluation.

## 8. Validate, then fine-tune

```bash
PY=~/robotics/Isaac-GR00T/.venv/bin/python
CUDA_VISIBLE_DEVICES="" $PY validate_dataset.py <train_dir> --test <test_dir>
# from the Isaac-GR00T checkout of the chosen ref:
uv run python gr00t/experiment/launch_finetune.py --base-model-path nvidia/GR00T-N1.6-3B \
  --dataset-path <train_dir> --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path <path>/g1_inspire_sort3_config.py --output-dir <out>
```
Command shape: `getting_started/finetune_new_embodiment.md:77-92`.

## 9. What was and was not verified

Run on CPU, on synthetic data laid out as above (info.json, modality.json and config taken from this file), with
`origin/n1d6` code exported to a scratch directory and the missing `av` module stubbed:
`generate_stats`, `generate_rel_stats`, `LeRobotEpisodeLoader` with torchcodec video decode, `extract_step_data`,
and `StateActionProcessor` apply then unapply (`hands` became 48-D). Absolute actions were recovered (error below 1e-6)
both with the default config and with the relative-EEF option.

The interpreter was `Isaac-GR00T/.venv`, which `ENV_AUDIT.md` (same folder) identifies as N1.7-era and **not** the
N1.6 environment (that one, `groot-n16-venv`, was empty). So the run above checks data format and code paths, not
the pinned N1.6 dependency set. The validator only needs numpy, pandas, pyarrow, scipy and ffmpeg.

**[UNVERIFIED]**: `Gr00tN1d6Processor` (failed to import there: transformers has no `image_utils.VideoInput`),
any model forward pass or training, and anything in Isaac Sim. Re-run open items in the finished N1.6 environment.
`ENV_AUDIT.md` also infers that stock fine-tuning does not fit this 16 GB GPU (not re-checked here).

The validator's fixed expectations (42-D, slices, 20 fps, horizon 16) are constants at the top of the file.
