# Third-party components

This project uses the components below. Each entry names the licence and how it was checked.
`[VERIFIED]` means the licence name or text was read from a local file of that component.
`[UNVERIFIED]` means it was not checked locally and must be confirmed against the upstream source before redistribution.

This file does not grant or define any licence for the project's own code. See the project owner for that.

## NVIDIA Isaac Sim

- Use: the physics simulator that runs the G1 scene (`sim/`). Installed as the `isaacsim` 6.2.0.0 Python packages in the `isaac62` environment.
- Licence: NVIDIA Omniverse License Agreement `[VERIFIED: isaacsim/LICENSE.txt]`. Package metadata reads "NVIDIA Proprietary Software" `[VERIFIED: isaacsim*.dist-info/METADATA]`.
- Note: the licence governs use of Isaac Sim itself. The project does not redistribute it. Each user must accept the NVIDIA terms.
- Credit: NVIDIA Corporation.

## NVIDIA Isaac Lab

- Use: `isaaclab`, `isaaclab_assets` and `isaaclab_tasks` (robot configs, pick-and-place contrib environment). Imported by `sim/common.py`.
- Licence: BSD-3-Clause `[VERIFIED: IsaacLab/LICENSE, SPDX header in IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/unitree.py, and isaaclab_assets dist-info]`.
- The `isaaclab_tasks` contrib pick-and-place environment is taken from the same repository. Its licence was not checked separately `[UNVERIFIED: separate per-file header]`, so it is assumed to follow the repository licence.
- Credit: The Isaac Lab Project Developers (see CONTRIBUTORS.md upstream).

## Unitree G1 robot assets (29-DOF with Inspire hands)

- Use: the robot model. Isaac Lab's `G1_INSPIRE_FTP_CFG` loads `Robots/Unitree/G1/g1_29dof_inspire_hand.usd` from the Isaac Lab Nucleus directory `[VERIFIED: isaaclab_assets robots/unitree.py]`.
- The USD file itself is not in this repository and was not present locally `[UNVERIFIED: file contents]`.
- Candidate licences shipped with Isaac Lab's asset licence notices (`docs/licenses/assets/`):
  - `unitree-license.txt`: BSD 3-Clause, copyright HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics") `[VERIFIED: file text]`.
  - `unitree-isaac-sim-license.txt`: Mozilla Public License 2.0 `[VERIFIED: file header]`.
- Which of these covers the G1 Inspire USD is `[UNVERIFIED]`. Confirm it against the Unitree or Isaac Lab asset source before redistributing the asset.
- Credit: Unitree Robotics.

## NVIDIA Isaac-GR00T (N1.6 code)

- Use: the policy server, fine-tuning launcher and model code (`gr00t/`) that `groot/` imports or runs. Source is an `n1.6-release` checkout.
- Licence: "NVIDIA License" `[VERIFIED: Isaac-GR00T/LICENSE]`. Section 3.3 limits use to non-commercial research `[VERIFIED: same file]`.
- Per-file SPDX headers: the upstream README shows Apache-2.0 headers as an example `[VERIFIED: README.md]`. Individual source files were not checked `[UNVERIFIED]`.
- Credit: NVIDIA Corporation.

## GR00T N1.6 3B model weights

- Use: base model for fine-tuning (`groot/train.sh`, `groot/serve.sh`). Hugging Face id `nvidia/GR00T-N1.6-3B`.
- Licence: "NVIDIA License" `[VERIFIED: LICENSE file in the snapshot directory]`. The model card links to the NVIDIA one-way non-commercial licence `[VERIFIED: README.md link]`.
- The non-commercial clause in the weights LICENSE file itself was not read `[UNVERIFIED]`. Assume the same limit as the code until checked.
- Fine-tuned checkpoints derived from these weights inherit the same terms `[UNVERIFIED: legal reading, check with the licensor]`.
- Credit: NVIDIA Corporation.

## Python and system libraries

These are used by `groot/` and `sim/`. None were checked locally in this pass `[UNVERIFIED]`.

- numpy, scipy, pandas: BSD-3-Clause (expected).
- pyzmq (`zmq`) and msgpack: loaded from a vendored `GROOT_PYLIBS` directory, licence not checked. Likely BSD-3-Clause (pyzmq) and Apache-2.0 (msgpack).
- FFmpeg and libx264 (called as `ffmpeg`/`ffprobe` in `groot/to_lerobot.py` and `groot/validate_dataset.py`): LGPL or GPL depending on build options. Check the build that is installed.

## CODE RED layout logic

- Use: seeded table, cube and bin layouts (`sim/layout.js`, `sim/layouts.json`). The Isaac side reads these so it uses the same positions as the web simulation.
- Origin: this project's own code.
- Licence: not stated here. The project owner has not chosen one in this file.
