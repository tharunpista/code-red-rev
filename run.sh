#!/usr/bin/env bash
# ./run.sh sort|stack [first_seed last_seed] [extra expert.py options]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PY=${CODERED_PYTHON:-$PWD/third_party/IsaacLab/.venv/bin/python}
[ -x "$PY" ] || { echo "Run ./setup.sh first." >&2; exit 1; }
[ "${OMNI_KIT_ACCEPT_EULA:-}" = "YES" ] || { echo "Set OMNI_KIT_ACCEPT_EULA=YES to accept the Isaac Sim licence." >&2; exit 1; }
task=${1:-sort}; [ $# -gt 0 ] && shift
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then seeds=("$1" "${2:?give a last seed too}"); shift 2; else seeds=(9000 9015); fi
cd sim
PYTHONUNBUFFERED=1 exec "$PY" -u expert.py --task "$task" --seeds "${seeds[@]}" "$@"
