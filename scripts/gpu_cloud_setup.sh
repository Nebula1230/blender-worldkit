#!/usr/bin/env bash
# Set up blender-worldkit on a rented Linux GPU machine (Vast.ai / RunPod / any Ubuntu + NVIDIA).
#
#   scripts/gpu_cloud_setup.sh [--with-comfyui] [--skip-apt]
#
# 1. system libraries Blender needs headless (apt, if available)
# 2. scripts/setup.sh --download-blender  (Blender 4.5 LTS, extensions, packs, clips, RIFE, ffmpeg)
# 3. GPU check: which Cycles backend (OPTIX/CUDA/HIP/ONEAPI) Blender sees
# 4. optional: ComfyUI (+ Manager) in a venv for the AI passes described in docs/gpu.md
#
# Written from documentation; not yet run end-to-end on a rented GPU with this repo.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WITH_COMFY=0; SKIP_APT=0
for a in "$@"; do
  case "$a" in
    --with-comfyui) WITH_COMFY=1;;
    --skip-apt) SKIP_APT=1;;
    -h|--help) sed -n 2,11p "$0"; exit 0;;
    *) echo "unknown option $a"; exit 2;;
  esac
done
say() { printf '\n== %s\n' "$*"; }

say "GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "nvidia-smi not found: no NVIDIA driver visible (AMD/Intel GPUs may still work via HIP/oneAPI)"
fi

if [[ $SKIP_APT == 0 ]] && command -v apt-get >/dev/null; then
  say "System libraries for headless Blender"
  SUDO=""; [[ $(id -u) -ne 0 ]] && SUDO="sudo"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq curl unzip xz-utils git python3 python3-venv \
    libxi6 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libxxf86vm1 libxfixes3 \
    libvulkan1 mesa-vulkan-drivers >/dev/null
fi

say "worldkit setup"
"$REPO/scripts/setup.sh" --download-blender --no-blenderkit

say "Cycles GPU check"
"$REPO/tools/blender/blender" -b --factory-startup --python-expr "
import sys; sys.path.insert(0, '$REPO')
from worldkit import finish
print('CYCLES_GPU =', finish.enable_gpu())
" 2>/dev/null | grep CYCLES_GPU || echo "GPU check failed: see Blender output"

if [[ $WITH_COMFY == 1 ]]; then
  say "ComfyUI (AI realism pass / foley workflows)"
  C="$REPO/tools/ComfyUI"
  [[ -d "$C" ]] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$C"
  [[ -d "$C/custom_nodes/ComfyUI-Manager" ]] || \
    git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager "$C/custom_nodes/ComfyUI-Manager"
  python3 -m venv "$C/.venv"
  "$C/.venv/bin/pip" install -q --upgrade pip
  "$C/.venv/bin/pip" install -q torch torchvision torchaudio
  "$C/.venv/bin/pip" install -q -r "$C/requirements.txt"
  cat <<EOF
ComfyUI installed in $C
Start:  $C/.venv/bin/python $C/main.py --listen 127.0.0.1 --port 8188
Reach it through an SSH tunnel (ssh -L 8188:127.0.0.1:8188 host), never on a public port.
Models are NOT downloaded automatically (tens of GB, versions move fast): follow
docs/gpu.md → "AI realism pass" and the ComfyUI Wan VACE docs, and install them with
ComfyUI-Manager into $C/models/.
EOF
fi

say "Done"
echo "Blender: $REPO/tools/blender/blender"
echo "Try:     $REPO/tools/blender/blender -b --python $REPO/worldkit/examples/yard.py -- /tmp/yard preview 1 9"
