# GR00T N1.6 environment install (2026-12-13)

**Result: installed** in `~/robotics/groot-n16-venv` (130 packages, 8.7 GB on disk). Nothing was run on the GPU.

| Check (`CUDA_VISIBLE_DEVICES=""`) | Result |
|---|---|
| torch | 2.7.1+cu128 |
| `import gr00t`, policy and training modules | OK |
| `import flash_attn` and its compiled extension | OK, 2.7.4.post1 |
| sm_120 in torch | yes, from `torch._C._cuda_getArchFlags()` (`get_arch_list()` is `[]` with CUDA hidden) |
| sm_120 in flash-attn | the `.so` contains `sm_120` strings (85); suggests it was built for it, not proof it runs |
| `import tensorrt` | **fails, expected**: `tensorrt-cu13-libs` was skipped |

Not checked: any GPU kernel, `flash_attn_func` on the card, model loading, inference, fine-tuning.
Next, with the GPU free: one small `flash_attn_func` call, then one `gr1` inference on `demo_data/gr1.PickNPlace`.

## Notes
- Do not run a plain `uv sync` or `uv run` in `Isaac-GR00T`: they target its `.venv`. Call `~/robotics/groot-n16-venv/bin/python` directly.
- Re-syncing needs the same flags, or uv will fetch the 3.6 GB TensorRT libraries.
- `import flash_attn_2_cuda` on its own fails with `libc10.so` not found; import torch first (the normal `flash_attn` code path does).
- Attempts 1 and 2 failed on network errors; attempt 3 succeeded. Files cut off mid-way were downloaded again, so data used was probably somewhat above 4.3 GB (not measured).

## Preflight
`df -h ~`: 915G total, 533G free before; 522G free after. A `--dry-run` showed the target was `groot-n16-venv`, with 18 downloads and 130 installs.

## Install command
Run from `~/robotics/Isaac-GR00T` (`n1.6-release`), in the background:

```bash
export UV_PROJECT_ENVIRONMENT=~/robotics/groot-n16-venv UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=3 CUDA_VISIBLE_DEVICES=""
for i in 1 2 3 4 5 6 7 8; do uv sync --frozen --no-install-package tensorrt-cu13-libs && break; sleep 60; done
```

Full log: `install_sync.log` in this folder. Log without the package list:

```
=== attempt 1 Sun Dec 13 07:44:14 PM IST 2026
Downloading nvidia-cudnn-cu12 (693.2MiB)
Downloading torch (991.2MiB)
Downloading flash-attn (395.3MiB)
 Downloaded torch
Downloading nvidia-cublas-cu12 (581.4MiB)
 Downloaded flash-attn
Downloading nvidia-cusparse-cu12 (278.5MiB)
 Downloaded nvidia-cusparse-cu12
Downloading nvidia-cusolver-cu12 (248.3MiB)
 Downloaded nvidia-cublas-cu12
Downloading nvidia-nccl-cu12 (192.0MiB)
 Downloaded nvidia-cudnn-cu12
Downloading nvidia-cufft-cu12 (184.2MiB)
 Downloaded nvidia-cusolver-cu12
Downloading nvidia-cusparselt-cu12 (149.5MiB)
 Downloaded nvidia-nccl-cu12
Downloading triton (148.4MiB)
error: Failed to download `nvidia-cufft-cu12==11.3.3.41`
  cause: Request failed after 4 retries in 48.3s
  cause: Failed to fetch: https://files.pythonhosted.org/packages/ac/26/b53c493c38dccb1f1a42e1a21dc12cba2a77fbe36c652f7726d9ec4aba28/nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
  cause: error sending request for url (https://files.pythonhosted.org/packages/ac/26/b53c493c38dccb1f1a42e1a21dc12cba2a77fbe36c652f7726d9ec4aba28/nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl)
  cause: client error (Connect)
  cause: operation timed out

hint: `nvidia-cufft-cu12` (v11.3.3.41) was included because `gr00t` (v0.1.0) depends on `torch` (v2.7.1+cu128) which depends on `nvidia-cufft-cu12`
=== failed Sun Dec 13 07:49:32 PM IST 2026
=== attempt 2 Sun Dec 13 07:50:32 PM IST 2026
error: Failed to download `nvidia-cufft-cu12==11.3.3.41`
  cause: Request failed after 3 retries in 46.6s
  cause: Failed to fetch: https://files.pythonhosted.org/packages/ac/26/b53c493c38dccb1f1a42e1a21dc12cba2a77fbe36c652f7726d9ec4aba28/nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
  cause: error sending request for url (https://files.pythonhosted.org/packages/ac/26/b53c493c38dccb1f1a42e1a21dc12cba2a77fbe36c652f7726d9ec4aba28/nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl)
  cause: client error (Connect)
  cause: operation timed out

hint: `nvidia-cufft-cu12` (v11.3.3.41) was included because `gr00t` (v0.1.0) depends on `torch` (v2.7.1+cu128) which depends on `nvidia-cufft-cu12`
=== failed Sun Dec 13 07:51:19 PM IST 2026
=== attempt 3 Sun Dec 13 07:52:19 PM IST 2026
Downloading triton (148.4MiB)
Downloading nvidia-cufft-cu12 (184.2MiB)
Downloading nvidia-cusparselt-cu12 (149.5MiB)
 Downloaded triton
Downloading nvidia-cuda-nvrtc-cu12 (83.9MiB)
 Downloaded nvidia-cusparselt-cu12
Downloading nvidia-curand-cu12 (60.7MiB)
 Downloaded nvidia-curand-cu12
Downloading pyarrow (45.4MiB)
 Downloaded nvidia-cufft-cu12
 Downloaded nvidia-cuda-nvrtc-cu12
Downloading av (38.4MiB)
Downloading nvidia-nvjitlink-cu12 (37.4MiB)
 Downloaded nvidia-nvjitlink-cu12
Downloading scipy (35.9MiB)
 Downloaded pyarrow
Downloading numpy (17.4MiB)
 Downloaded numpy
Downloading onnx (16.7MiB)
 Downloaded scipy
 Downloaded av
 Downloaded onnx
Prepared 11 packages in 1m 09s
Installed 130 packages in 175ms
=== OK Sun Dec 13 07:53:29 PM IST 2026
```

## Verification
Script (run from a directory outside the repo):

```bash
export CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT=~/robotics/groot-n16-venv
PY=$UV_PROJECT_ENVIRONMENT/bin/python
run(){ echo "\$ python -c '$1'"; $PY -c "$1" 2>&1 | tail -8; echo "[exit ${PIPESTATUS[0]}]"; }
run 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
run 'import torch; print("arch_flags:", torch._C._cuda_getArchFlags()); print("get_arch_list:", torch.cuda.get_arch_list()); assert "sm_120" in torch._C._cuda_getArchFlags().split()'
run 'import gr00t; print(gr00t.__file__)'
run 'import flash_attn; print(flash_attn.__version__, flash_attn.__file__)'
run 'import torch, flash_attn_2_cuda; from flash_attn import flash_attn_func; print("compiled extension OK")'
run 'import gr00t.policy.gr00t_policy; print("policy OK")'
run 'import gr00t.experiment.experiment; print("training module OK")'
run 'import torchcodec, av; print("torchcodec", torchcodec.__version__, "av", av.__version__)'
run 'import tensorrt; print(tensorrt.__version__)'
echo '$ uv pip check'; uv pip check --python $PY 2>&1
```

Output:

```
$ python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
2.7.1+cu128 12.8 False
[exit 0]
$ python -c 'import torch; print("arch_flags:", torch._C._cuda_getArchFlags()); print("get_arch_list:", torch.cuda.get_arch_list()); assert "sm_120" in torch._C._cuda_getArchFlags().split()'
arch_flags: sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 compute_120
get_arch_list: []
[exit 0]
$ python -c 'import gr00t; print(gr00t.__file__)'
~/robotics/Isaac-GR00T/gr00t/__init__.py
[exit 0]
$ python -c 'import flash_attn; print(flash_attn.__version__, flash_attn.__file__)'
2.7.4.post1 ~/robotics/groot-n16-venv/lib/python3.10/site-packages/flash_attn/__init__.py
[exit 0]
$ python -c 'import torch, flash_attn_2_cuda; from flash_attn import flash_attn_func; print("compiled extension OK")'
compiled extension OK
[exit 0]
$ python -c 'import gr00t.policy.gr00t_policy; print("policy OK")'
policy OK
[exit 0]
$ python -c 'import gr00t.experiment.experiment; print("training module OK")'
[2026-12-13 19:54:14,089] [WARNING] [real_accelerator.py:209:get_accelerator] Setting accelerator to CPU. If you have GPU or other accelerator, we were unable to detect it.
~/robotics/groot-n16-venv/lib/python3.10/site-packages/albumentations/__init__.py:13: UserWarning: A new version of Albumentations is available: 2.0.8 (you have 1.4.18). Upgrade using: pip install -U albumentations. To disable automatic update checks, set the environment variable NO_ALBUMENTATIONS_UPDATE to 1.
  check_for_updates()
training module OK
[exit 0]
$ python -c 'import torchcodec, av; print("torchcodec", torchcodec.__version__, "av", av.__version__)'
torchcodec 0.4.0 av 16.1.0
[exit 0]
$ python -c 'import tensorrt; print(tensorrt.__version__)'
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "~/robotics/groot-n16-venv/lib/python3.10/site-packages/tensorrt/__init__.py", line 18, in <module>
    from tensorrt_bindings import *
  File "~/robotics/groot-n16-venv/lib/python3.10/site-packages/tensorrt_bindings/__init__.py", line 96, in <module>
    from .tensorrt import *
ImportError: libnvonnxparser.so.10: cannot open shared object file: No such file or directory
[exit 1]
$ uv pip check
Using Python 3.10.22 environment at: ~/robotics/groot-n16-venv
Checked 130 packages in 1ms
Found 1 incompatibility
The package `tensorrt-cu13` requires `tensorrt-cu13-libs==10.16.0.72`, but it's not installed
```

After the install, `git status --short` in the repo shows only `?? ucode.elf` (present before), the tag is still `n1.6-release`, and the `.venv` directory mtime is unchanged (2026-12-08 23:04).
