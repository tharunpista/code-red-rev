#!/usr/bin/env bash
# One-command setup: ./setup.sh   (./setup.sh --check only tests the machine)
# Installs Isaac Lab (pinned commit) and Isaac Sim 6.2 into third_party/. Nothing system-wide.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

LAB=third_party/IsaacLab
COMMIT=0e073af84d22439a71dcbb5078d37e354673c058
fail() { echo "ERROR: $*" >&2; exit 1; }

case "$#:${1:-}" in 0:|1:--check) ;; *) fail "usage: ./setup.sh [--check]" ;; esac

[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || fail "needs Linux x86_64"
command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 || fail "needs an NVIDIA GPU with a working driver"
command -v git >/dev/null || fail "install git:    sudo apt install git"
command -v ffmpeg >/dev/null || fail "install ffmpeg: sudo apt install ffmpeg"
command -v uv >/dev/null || fail "install uv:     https://docs.astral.sh/uv/getting-started/installation/"
if [ ! -d "$LAB/.venv" ]; then
    free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
    [ "$free_gb" -ge 40 ] || fail "needs about 40 GB free, found ${free_gb} GB"
fi
[ "${1:-}" = "--check" ] && { echo "Machine checks passed."; exit 0; }

# Isaac Sim is under NVIDIA's licence: the user has to accept it, the script will not do it silently.
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]; then
    echo "Isaac Sim licence: https://docs.isaacsim.omniverse.nvidia.com/latest/common/licenses-isaac-sim.html"
    read -r -p "Type YES to accept it: " answer || answer=""
    [ "$answer" = "YES" ] || fail "licence not accepted"
fi

if [ ! -d "$LAB/.git" ]; then
    git init -q "$LAB"
    git -C "$LAB" remote add origin https://github.com/isaac-sim/IsaacLab.git
fi
if [ "$(git -C "$LAB" rev-parse -q --verify HEAD || true)" != "$COMMIT" ]; then
    git -C "$LAB" fetch -q --depth 1 origin "$COMMIT"
    git -C "$LAB" checkout -q FETCH_HEAD
fi
(cd "$LAB" && uv sync --frozen --python 3.12 --extra isaacsim)

OMNI_KIT_ACCEPT_EULA=YES "$LAB/.venv/bin/python" -c 'import isaacsim, isaaclab, pink, torch; assert torch.cuda.is_available(), "torch cannot see the GPU"'
echo "Setup finished. Run:  ./run.sh sort"
