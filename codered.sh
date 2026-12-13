#!/usr/bin/env bash
# One command: sets up on the first run, then opens the one-robot demo.  ./codered.sh [layout_seed]
cd "$(dirname "$(readlink -f "$0")")" || exit 1
[ -x "${CODERED_PYTHON:-$HOME/miniconda3/envs/isaac62/bin/python}" ] || [ -x third_party/IsaacLab/.venv/bin/python ] || ./setup.sh || exit 1
exec ./demo.sh "$@"
