# GR00T N1.6-3B environment audit (2026-12-13)

Read-only. No GPU work, no model loading, nothing installed or changed; this file and its folder are new.
Python ran with `CUDA_VISIBLE_DEVICES=""`. Network use: anonymous Hugging Face file listing, and a HEAD request to pypi.nvidia.com.
**[V]** = verified here. **[I]** = inferred. **[U]** = unverified.

## Verdict

| Question | Answer |
|---|---|
| Can N1.6 run on this machine today? | **No.** `groot-n16-venv` has no packages [V] |
| Are the weights ready? | **Yes**, complete and checksum-verified. No gated backbone is needed [V] |
| Inference after install? | Plausible (6.6 GB of bf16 weights). Depends on flash-attn 2.7.4.post1 working on sm_120 [U] |
| Fine-tuning with the stock script? | **No.** The best CLI-only case is 16.2 GB before activations, on a 17.1 GB card [I, not run] |
| Fine-tuning with code/config edits? | Projector-only training is plausible (about 13.3 GB plus activations; 11.2 GB with a dtype edit) [I]. Training the DiT is not |

## 1. Environment

### `~/robotics/groot-n16-venv` [V]
- `pyvenv.cfg`: CPython 3.10, uv 0.13.5, prompt `gr00t`. `lib/python3.10/site-packages` is empty; total size 84 KB.
- No torch, so **its `torch.cuda.get_arch_list()` cannot be produced**.
- `code_red/n16_install.log` stops mid-download (last line `Downloading torch (991.2MiB)`, mtime 2026-12-10 18:34). No `uv` process is running. Why it stopped: [U].
- torch, flash-attn and the large CUDA libraries never finished.

### Source checkout
- `Isaac-GR00T`: detached HEAD at tag `n1.6-release`, `ead5283`. Only untracked file: `ucode.elf` [V].
- The venv installs from this checkout [I]: nothing was installed (no `direct_url.json`), but `gr00t.egg-info` was written at 18:13, one minute after the venv, and pins torch 2.7.1 / flash-attn 2.7.4.post1, matching HEAD.
- `origin/n1d6` (`9b37aa1`) is 2 commits ahead: letterbox transform made opt-in, `groot_infra` workspace member removed (that folder is absent at HEAD), tests [V].

### Pins at HEAD (`pyproject.toml`, `uv.lock`) [V]
torch 2.7.1+cu128, torchvision 0.22.1, flash-attn 2.7.4.post1, transformers 4.51.3, peft 0.17.1, deepspeed 0.17.6, torchcodec 0.4.0, av 16.1.0.

### sm_120
- torch 2.7.1+cu128: **[U]**, not on disk. It is expected to include sm_120 (my background knowledge); check after install.
- For reference only, the **other** env `Isaac-GR00T/.venv` (Python 3.12, torch 2.9.0+cu128, N1.7-era pins, wrong for N1.6): `torch._C._cuda_getArchFlags()` = `sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120` [V]. (`get_arch_list()` returns `[]` with CUDA hidden.)
- flash-attn 2.7.4.post1 on sm_120: **[U]**. It matters because `eagle_backbone.py` asserts flash attention is on. Only a partially extracted `.so` exists (`~/.cache/uv/.tmpzotxEJ`); string matches in it prove nothing.
- `P0_GATES.md` records a passing flash-attn 2.8.3 run in `~/robotics/groot-n17`. That directory no longer exists, and it was a different version anyway.

### Host [V]
RTX 5060 Ti, 16311 MiB, driver 620.73.04. 30 GiB RAM, 7 GiB swap, 537 GB disk free. `ffmpeg` 6.1.1 and `git-lfs` present.
At audit time another process (PID 20044, `isaac62` python) held 4244 MiB of the GPU (4813 MiB used in total). I did not touch it.

## 2. Weights [V]

`~/.cache/huggingface/hub/models--nvidia--GR00T-N1.6-3B`, snapshot and `refs/main` = `d0814e7ecb19202e7c8468b46098b0b7ef3a6d61`. That equals the current Hub `main`; the repo is not gated.

| File | Bytes | sha256 (computed; matches the LFS blob name) |
|---|---|---|
| `model-00001-of-00002.safetensors` | 4,991,091,456 | `9710d31d331b79cfa229fd23605ba9ad47e207cb0f4c7722fe0bacdc666c8326` |
| `model-00002-of-00002.safetensors` | 1,582,283,096 | `eb79bbd7893068897cda18c86ed91064e92e20e356dea97bc398bf9c8bf2fa35` |

- All 13 files in the Hub tree are present with matching sizes; non-LFS blobs pass `git hash-object`.
- Index and headers agree: 1106 tensors, 6,573,217,664 bytes, all BF16 (3.29 B parameters).
- **Backbone:** `nvidia/Eagle-Block2A-2B-v2` is built from config and processor files in the repo (`gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/`, `AutoModel.from_config`); its weights are inside the N1.6 checkpoint. No separate download.
- `Cosmos-Reason2-2B` is also cached (`9ce19a1`, 4.88 GB, sha256 `fa5a6e6e...ede` matches). It belongs to N1.7; N1.6 does not use it. This supersedes the "download in progress / not verified" state in `P0_GATES.md`.
- The base checkpoint has statistics only for `behavior_r1_pro`, `gr1`, `robocasa_panda_omron`. It has a `unitree_g1` ID but **no G1 statistics**.

## 3. Fine-tuning

Entry points: `gr00t/experiment/launch_finetune.py` (config `gr00t/configs/finetune_config.py`); wrapper `examples/finetune.sh`.

### G1 as a new embodiment
- Use `--embodiment-tag NEW_EMBODIMENT --modality-config-path <g1.py>` plus a LeRobot v2 dataset with `meta/modality.json`.
- A pre-registered `unitree_g1` config exists (joint-space legs/waist/arms/hands state; 30-step actions with base height and navigation). Per `P0_GROOT_COMPATIBILITY_AUDIT.md`, our Inspire hands and fixed base do not match it (not rechecked here).

### Flags that affect memory [V, from source]

| Flag | Default | Note |
|---|---|---|
| `--global-batch-size` | 64 (`finetune.sh`: 32) | Per-GPU batch = this // `num_gpus` |
| `--gradient-accumulation-steps` | 1 | Passed straight to the HF Trainer: it multiplies the effective batch and does **not** divide `global_batch_size`. Lower the batch and raise this |
| `--tune-llm` | off | Keep off. The top 4 LLM layers train anyway (below) |
| `--tune-visual` | off | Keep off |
| `--tune-diffusion-model` | **on** | 1.09 B parameters; `--no-tune-diffusion-model` is the largest saving |
| `--tune-projector` | on | About 327 M. Turning it off would likely leave the `new_embodiment` slot untrained [I] |
| `--dataloader-num-workers`, `--shard-size`, `--num-shards-per-epoch` | 2, 1024, 100000 | Host RAM, not VRAM |

Not available from the CLI:
- **`tune_top_llm_layers = 4`** comes from the checkpoint config and keeps 201 M LLM parameters trainable even with `--no-tune-llm`.
- **Gradient checkpointing** is `False` in `training_config.py`.
- **LoRA:** none exposed. The Eagle code has `use_llm_lora` / `use_backbone_lora` (both 0); there is none for the DiT.
- Optimizer is `adamw_torch`; no 8-bit option.

### Precision: backbone bf16, action head fp32 [V in source, U at runtime]
- The backbone is built by a nested `AutoModel.from_config` on the local Eagle `config.json`, which says `torch_dtype: bfloat16`; `_from_config` in transformers 4.51.3 honours it. Loading the checkpoint keeps that dtype.
- The action head (including the DiT) is created in fp32: `setup.py` calls `from_pretrained` without `torch_dtype`, and no later cast was found in `gr00t/experiment/`.
- `eagle_backbone.py:57-62` casts only the trainable backbone parameters to fp32.
- `launch_finetune.py` sets `load_bf16 = False`, but it is not passed to `from_pretrained`; the checkpoint's `load_bf16: true` applies.
- `bf16=True` is autocast only.

### Memory estimate [I]
Weights + gradients + AdamW state only (16 bytes per trainable parameter in fp32). **Excludes activations and CUDA context, so real use is higher.** Card: 17.1 GB (16311 MiB).

| Setup | Trainable | Estimate |
|---|---|---|
| Defaults | 1620 M | 29.3 GB |
| `--no-tune-diffusion-model` | 528 M | 16.2 GB |
| Same, plus `tune_top_llm_layers=0` | 327 M | **13.3 GB** |
| Same, plus frozen DiT cast to bf16 (code edit) | 327 M | 11.2 GB |

With stock CLI flags the best case is 16.2 GB, which leaves too little for activations. The plausible route is projector-only:
1. `--no-tune-diffusion-model`;
2. `tune_top_llm_layers=0`, via a code edit or a local copy of the checkpoint folder with a modified `config.json` [U];
3. small `--global-batch-size` with gradient accumulation, and the GPU otherwise empty (Isaac's current 4.2 GB would not fit beside it);
4. if still out of memory: cast the frozen DiT to bf16 (saves about 2.2 GB), then try gradient checkpointing (`TrainingConfig`; support here is [U]).

Whether projector-only training is good enough for G1 is [U]. For DiT training use a larger GPU (NVIDIA recommends 40 GB+, cited in the P0 audit).

### Inference [I]
`gr00t_policy.py:84` moves the model to bf16: about 6.6 GB of weights plus activations. Loading on the host first needs about 9.4 GB of RAM. Running next to Isaac (4.2 GB now) looks feasible but is [U].

## 4. What is missing and download size

| Item | MiB | Source of size |
|---|---|---|
| 12 packages: CUDA cu12 libraries, triton, av | 2683 | `uv.lock` (marker-filtered, compared with the uv cache) |
| torch 2.7.1+cu128 | 991 | install log |
| flash-attn 2.7.4.post1 | 395 | install log |
| tensorrt-cu13-libs 10.16.0.72 (fetched while building) | 3556 | HEAD request, 3,728,699,633 B |
| Model weights | 0 | |
| **Total** | **about 7625 MiB (8.0 GB)** | |
| **Without TensorRT libs** | **about 4069 MiB (4.3 GB)** | |

- 115 of the other locked packages are already in `~/.cache/uv`. The cached TensorRT wheel is truncated (9.7 MB, broken zip).
- TensorRT is for deployment export only. Skipping it (`uv sync --no-install-package tensorrt-cu13-libs`) should work [U].
- Sizes assume interrupted downloads restart from zero [I]. A phone hotspot was in use on 2026-12-10.
- Also missing for G1 work (not downloads): modality config, demonstration dataset.

## 5. Warnings for whoever installs
- A plain `uv sync` inside `Isaac-GR00T` targets `Isaac-GR00T/.venv`, not `groot-n16-venv`, and would overwrite it. Set `UV_PROJECT_ENVIRONMENT=~/robotics/groot-n16-venv` and use `--frozen`.
- `examples/finetune.sh` turns W&B on by default (`USE_WANDB=0` to disable).
- First checks after install: `torch.cuda.get_arch_list()` contains `sm_120`; then one small `flash_attn_func` call; then one `gr1` inference on `demo_data/gr1.PickNPlace` with the GPU free.

## Evidence commands
`git -C Isaac-GR00T status/branch -avv/log/show HEAD:pyproject.toml/diff HEAD origin/n1d6`; `ls`/`du` on the venv and caches; `sha256sum` and `git hash-object` on the blobs; safetensors header parse; `uv export --frozen --offline`; `nvidia-smi` queries (read-only).
