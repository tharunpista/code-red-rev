#!/usr/bin/env bash
# One G1 in an Isaac Sim window. Type red / blue / yellow + Enter here to move that cube.  ./demo.sh [layout_seed]
cd "$(dirname "$(readlink -f "$0")")/sim" || exit 1
PY=${CODERED_PYTHON:-$HOME/miniconda3/envs/isaac62/bin/python}
[ -x "$PY" ] || PY=$(dirname "$PWD")/third_party/IsaacLab/.venv/bin/python
[ -x "$PY" ] || { echo "Run ./setup.sh first." >&2; exit 1; }
# Running this script means you accept NVIDIA's Isaac Sim licence, which you must have read at setup.
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-YES} DISPLAY=${DISPLAY:-:1} PYTHONUNBUFFERED=1
echo "Starting Isaac Sim, this takes a few minutes..."
seed=${1:-9002}
"$PY" -u record_front.py --play --seeds "$seed" "$seed" 2>&1 | tee ../logs/demo.log | grep --line-buffered -E '^(PLAY|CODE RED)|Traceback|Error:|^  File'
