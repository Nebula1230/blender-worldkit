#!/usr/bin/env bash
# Set up blender-worldkit on a rented Linux GPU machine (Vast.ai / RunPod / any Ubuntu + NVIDIA).
#
#   scripts/gpu_cloud_setup.sh [--all] [--with-comfyui] [--with-wan] [--with-wan-14b] [--with-wan-14b-fp8]
#                              [--with-mmaudio] [--with-musicgen] [--with-trellis] [--skip-apt]
#
#   (no flag)        system libs, Blender 4.5 LTS, extensions, MakeHuman packs, CMU clips,
#                    RIFE, ffmpeg, rclone, Cycles GPU check                        (~1 GB)
#   the --with-* / --all options below install the AI tools after the core: scripts/ai_setup.sh does that
#   (its own file, so the render image, which copies this one, does not change when an AI tool does)
#   --with-comfyui   ComfyUI + ComfyUI-Manager, own Python env (scripts/lib/pyenv.sh)  (~6 GB)
#   --with-wan       + Wan 2.1 VACE 1.3B, umt5-xxl fp8 text encoder, Wan VAE        (~10 GB)
#   --with-wan-14b   + Wan 2.1 VACE 14B fp16 (needs a 40 GB+ GPU, or offloading)   (~35 GB)
#   --with-wan-14b-fp8  + Wan 2.1 VACE 14B for 24 GB cards (L4, 4090): loaded as fp8 (UNETLoader
#                    weight_dtype fp8_e4m3fn, ~14 GB of weights); WAN14_FP8_URL=<url> fetches a
#                    pre-quantised file instead of the fp16 one                     (~35 GB / ~18 GB)
#                    post/realism.py runs the automated pass (docs/gpu.md "AI realism pass")
#   --with-mmaudio   MMAudio (video-to-audio foley, ~6 GB VRAM), own Python env
#   --with-musicgen  AI music beds for NON-COMMERCIAL videos (post/musicgen.py): Stable Audio Open 1.0
#                    (stable-audio-tools; HF model gated: accept its licence, set HF_TOKEN) and MusicGen
#                    (audiocraft, CC-BY-NC weights), own Python envs StableAudio / MusicGen  (~8 GB)
#   --with-trellis   TRELLIS.2 image-to-3D (needs >= 24 GB VRAM, conda, CUDA toolkit 12.4)
#   --all            comfyui + wan + mmaudio (+ trellis when the GPU has >= 24 GB)
#
# Python envs: a venv per tool, or a conda-forge env "wk-<tool>" where venvs are refused (WORLDKIT_ENV=conda forces
# it); the interpreter is recorded in tools/<tool>/PYTHON. Re-runnable: finished steps are skipped. The realism pass is automated (post/realism.py); the other
# AI tools are installed only: docs/gpu.md explains how to use each. Not yet run end-to-end on a rented GPU.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
# shellcheck source=lib/pyenv.sh
source "$REPO/scripts/lib/pyenv.sh"
SKIP_APT=0; AI_ARGS=()
for a in "$@"; do
  case "$a" in
    --all|--with-comfyui|--with-wan|--with-wan-14b|--with-wan-14b-fp8|--with-mmaudio|--with-musicgen|--with-trellis)
      AI_ARGS+=("$a");;                              # the AI tools: scripts/ai_setup.sh
    --skip-apt) SKIP_APT=1;;
    -h|--help) sed -n 2,26p "$0"; exit 0;;
    *) echo "unknown option $a"; exit 2;;
  esac
done
say() { printf '\n== %s\n' "$*"; }
fetch() { [[ -s "$2" ]] && { echo "have $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"; echo "get  $(basename "$2")"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }
SUDO=""; [[ $(id -u) -ne 0 ]] && command -v sudo >/dev/null && SUDO="sudo"

# ------------------------------------------------------------------ GPU
say "GPU"
VRAM_GB=0
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
else
  echo "nvidia-smi not found: no NVIDIA driver visible (AMD/Intel may still work in Cycles via HIP/oneAPI)"
fi

# ------------------------------------------------------------------ system packages
if [[ $SKIP_APT == 0 ]] && command -v apt-get >/dev/null; then
  say "System libraries for headless Blender"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq curl unzip xz-utils git python3 python3-venv python3-pip \
    libxi6 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libxxf86vm1 libxfixes3 \
    libvulkan1 mesa-vulkan-drivers libglib2.0-0 >/dev/null     # libglib2.0-0: OpenCV (mediapipe env) needs libgthread
fi
# Eevee and RIFE need the driver's graphics/Vulkan parts. In Docker-based clouds they exist
# only when the container exposes them (NVIDIA_DRIVER_CAPABILITIES=all); Cycles works anyway.
if [[ -n "${NVIDIA_DRIVER_CAPABILITIES:-}" && "$NVIDIA_DRIVER_CAPABILITIES" != *all* && "$NVIDIA_DRIVER_CAPABILITIES" != *graphics* ]]; then
  echo "WARN NVIDIA_DRIVER_CAPABILITIES=$NVIDIA_DRIVER_CAPABILITIES: Eevee/RIFE may fall back to CPU; pick a template with 'all'"
fi

# ------------------------------------------------------------------ worldkit core
say "worldkit setup"
"$REPO/scripts/setup.sh" --download-blender --no-blenderkit

say "rclone (cloud runs: scripts/cloud.py, scripts/cloud_boot.sh)"
bash "$REPO/scripts/cloud_setup.sh" --rclone-only

say "Cycles GPU check"
if [[ "${WORLDKIT_PREFETCH:-0}" == 1 ]] && ! command -v nvidia-smi >/dev/null; then
  echo "skipped: install-only machine without a GPU (WORLDKIT_PREFETCH=1)"
else
"$TOOLS/blender/blender" -b --factory-startup --python-expr "
import sys; sys.path.insert(0, '$REPO')
from worldkit import finish
print('CYCLES_GPU =', finish.enable_gpu())
" 2>/dev/null | grep CYCLES_GPU || echo "GPU check failed: see Blender output"
fi

# ------------------------------------------------------------------ AI tools (scripts/ai_setup.sh)
if [[ ${#AI_ARGS[@]} -gt 0 ]]; then
  bash "$REPO/scripts/ai_setup.sh" "${AI_ARGS[@]}"
fi

say "Done"
echo "Blender: $TOOLS/blender/blender"
echo "Next:    scripts/run_all.sh        (renders the test scene on this GPU and writes a report)"
