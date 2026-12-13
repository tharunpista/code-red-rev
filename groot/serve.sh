#!/usr/bin/env bash
# GR00T N1.6 policy server for a fine-tuned checkpoint (train.sh output).
# Usage: ./serve.sh [CHECKPOINT_DIR]   default: newest checkpoint-* in OUT
# env: OUT, PORT (5555), HOST (127.0.0.1; the protocol has no authentication), DEVICE (cuda),
#      GROOT_REPO (Isaac-GR00T checkout), GROOT_PYTHON (N1.6 venv python)
#      Defaults: ../robotics/Isaac-GR00T and ../robotics/groot-n16-venv/bin/python, where ../ is the parent of this project.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WORKSPACE="$(dirname "$(dirname "$HERE")")/robotics"
OUT="${OUT:-$HERE/outputs/sort3}"
CKPT="${1:-$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)}"

die() { echo "serve.sh: $*" >&2; exit 1; }
GROOT_REPO="${GROOT_REPO:-$WORKSPACE/Isaac-GR00T}"
PY="${GROOT_PYTHON:-$WORKSPACE/groot-n16-venv/bin/python}"
[ -d "$GROOT_REPO" ] || die "Isaac-GR00T checkout not found: $GROOT_REPO (set GROOT_REPO)"
[ -x "$PY" ] || die "GR00T python not found or not executable: $PY (set GROOT_PYTHON)"
[ -n "$CKPT" ] && [ -d "$CKPT" ] || die "no checkpoint directory (${CKPT:-none found in $OUT})"
CKPT="$(realpath "$CKPT")"

"$PY" - "$CKPT" <<'PY' || die "$CKPT is not a fine-tuned new_embodiment checkpoint"
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
assert (c / "config.json").is_file()
assert "new_embodiment" in json.loads((c / "processor_config.json").read_text())["processor_kwargs"]["modality_configs"]
assert "new_embodiment" in json.loads((c / "statistics.json").read_text())
PY

# image preprocessing differs between GR00T refs, so serve with the ref that trained
REF_FILE="$CKPT/gr00t_ref.txt"
[ -f "$REF_FILE" ] || REF_FILE="$CKPT/../gr00t_ref.txt"
[ -f "$REF_FILE" ] || die "no gr00t_ref.txt in or above $CKPT"
HEAD="$(git -C "$GROOT_REPO" rev-parse HEAD)"
[ "$(cat "$REF_FILE")" = "$HEAD" ] || die "trained at $(cat "$REF_FILE"), Isaac-GR00T is at $HEAD"

export PYTHONPATH="$GROOT_REPO" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

echo "serving $CKPT"
# never `uv run` here: it would sync Isaac-GR00T/.venv
exec "$PY" "$GROOT_REPO/gr00t/eval/run_gr00t_server.py" \
  --model-path "$CKPT" \
  --embodiment-tag NEW_EMBODIMENT \
  --device "${DEVICE:-cuda}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-5555}"
