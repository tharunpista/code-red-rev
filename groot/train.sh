#!/usr/bin/env bash
# Projector-only GR00T N1.6 fine-tune for a 16 GB card. Close Isaac Sim first (it holds GPU memory).
# Usage: ./train.sh [extra launch_finetune args]
# env: DATA, OUT, BATCH, ACCUM, MAX_STEPS, GROOT_REPO (Isaac-GR00T checkout), GROOT_PYTHON (N1.6 venv python),
#      BASE_MODEL (GR00T-N1.6-3B snapshot dir; default: the Hugging Face cache entry for that model)
# Defaults: ../robotics/Isaac-GR00T and ../robotics/groot-n16-venv/bin/python, where ../ is the parent of this project.
# Re-running with the same OUT resumes from its last checkpoint.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WORKSPACE="$(dirname "$(dirname "$HERE")")/robotics"
GROOT_REPO="${GROOT_REPO:-$WORKSPACE/Isaac-GR00T}"
PY="${GROOT_PYTHON:-$WORKSPACE/groot-n16-venv/bin/python}"
BASE_MODEL="${BASE_MODEL:-$HOME/.cache/huggingface/hub/models--nvidia--GR00T-N1.6-3B/snapshots/d0814e7ecb19202e7c8468b46098b0b7ef3a6d61}"
DATA="$(realpath -m "${DATA:-$HERE/data}")"
OUT="$(realpath -m "${OUT:-$HERE/outputs/sort3}")"

die() { echo "train.sh: $*" >&2; exit 1; }
[ -d "$GROOT_REPO" ] || die "Isaac-GR00T checkout not found: $GROOT_REPO (set GROOT_REPO)"
[ -x "$PY" ] || die "GR00T python not found or not executable: $PY (set GROOT_PYTHON)"
[ -d "$BASE_MODEL" ] || die "base model not found: $BASE_MODEL (set BASE_MODEL to a GR00T-N1.6-3B snapshot)"

export PYTHONPATH="$GROOT_REPO" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# never `uv run` here: it would sync Isaac-GR00T/.venv
"$PY" "$HERE/validate_dataset.py" "$DATA/train" --test "$DATA/test"
mkdir -p "$OUT"
git -C "$GROOT_REPO" rev-parse HEAD > "$OUT/gr00t_ref.txt"

# global_batch_size is the per-step batch; accumulation multiplies it (4 x 8 = 32 effective)
exec "$PY" "$HERE/train_lowmem.py" \
  --base-model-path "$BASE_MODEL" \
  --dataset-path "$DATA/train" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$HERE/g1_sort_config.py" \
  --output-dir "$OUT" \
  --no-tune-diffusion-model \
  --global-batch-size "${BATCH:-4}" \
  --gradient-accumulation-steps "${ACCUM:-8}" \
  --learning-rate 1e-4 \
  --max-steps "${MAX_STEPS:-10000}" \
  --save-steps 1000 \
  --save-total-limit 3 \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  --dataloader-num-workers 2 \
  "$@"
