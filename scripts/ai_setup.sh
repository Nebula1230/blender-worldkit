#!/usr/bin/env bash
# The AI tools of blender-worldkit, each in its own Python env (scripts/lib/pyenv.sh): on a rented GPU machine, or
# in the "ai" image (docker/Dockerfile copies this script only there, so a change here never rebuilds render).
#
#   scripts/ai_setup.sh [--all] [--with-comfyui] [--with-wan] [--with-wan-14b] [--with-wan-14b-fp8]
#                       [--with-mmaudio] [--with-musicgen] [--with-trellis]
#
#   --with-comfyui   ComfyUI + ComfyUI-Manager, VideoHelperSuite, controlnet_aux                   (~6 GB)
#   --with-wan       + Wan 2.1 VACE 1.3B, umt5-xxl fp8 text encoder, Wan VAE                        (~10 GB)
#   --with-wan-14b   + Wan 2.1 VACE 14B fp16 (needs a 40 GB+ GPU, or offloading)                   (~35 GB)
#   --with-wan-14b-fp8  + Wan 2.1 VACE 14B for 24 GB cards (L4, 4090): loaded as fp8 (UNETLoader
#                    weight_dtype fp8_e4m3fn, ~14 GB of weights); WAN14_FP8_URL=<url> fetches a
#                    pre-quantised file instead of the fp16 one                                     (~35 GB / ~18 GB)
#                    post/realism.py runs the automated pass (docs/gpu.md "AI realism pass")
#   --with-mmaudio   MMAudio (video-to-audio foley, ~6 GB VRAM)
#   --with-musicgen  AI music beds for NON-COMMERCIAL videos (post/musicgen.py): Stable Audio Open 1.0
#                    (stable-audio-tools; HF model gated: accept its licence, set HF_TOKEN) and MusicGen
#                    (audiocraft, CC-BY-NC weights), own Python envs StableAudio / MusicGen          (~8 GB)
#   --with-trellis   TRELLIS.2 image-to-3D (needs >= 24 GB VRAM, conda, CUDA toolkit 12.4)
#   --all            comfyui + wan + mmaudio (+ trellis when the GPU has >= 24 GB)
#
# PyTorch: the CUDA build matching the driver; on an install-only machine without a GPU (WORLDKIT_PREFETCH=1: the
# image build, prefetch_all.sh) the cu124 build, which every host scripts/cloud.py rents runs (cuda_max_good >= 12.4)
# - never the CPU build, which would leave the GPU unused. scripts/gpu_cloud_setup.sh passes its --with-* options here.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
# shellcheck source=lib/pyenv.sh
source "$REPO/scripts/lib/pyenv.sh"
COMFY=0; WAN=0; WAN14=0; WAN14FP8=0; MMAUDIO=0; MUSICGEN=0; TRELLIS=0
for a in "$@"; do
  case "$a" in
    --all) COMFY=1; WAN=1; MMAUDIO=1; TRELLIS=auto;;
    --with-comfyui) COMFY=1;;
    --with-wan) COMFY=1; WAN=1;;
    --with-wan-14b) COMFY=1; WAN=1; WAN14=1;;
    --with-wan-14b-fp8) COMFY=1; WAN=1; WAN14FP8=1;;
    --with-mmaudio) MMAUDIO=1;;
    --with-musicgen) MUSICGEN=1;;
    --with-trellis) TRELLIS=1;;
    --skip-apt) ;;                                   # accepted for gpu_cloud_setup.sh's sake: nothing here uses apt
    -h|--help) sed -n 2,25p "$0"; exit 0;;
    *) echo "unknown option $a"; exit 2;;
  esac
done
say() { printf '\n== %s\n' "$*"; }
fetch() { [[ -s "$2" ]] && { echo "have $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"; echo "get  $(basename "$2")"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }
VRAM_GB=0
command -v nvidia-smi >/dev/null && VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
[[ "$TRELLIS" == auto ]] && { [[ $VRAM_GB -ge 24 ]] && TRELLIS=1 || { TRELLIS=0; echo "TRELLIS.2 skipped: ${VRAM_GB} GB VRAM < 24 GB"; }; }

# PyTorch wheel matching the driver: cu124 works with drivers >= 550, cu121 with >= 530. No driver: cu124 on an
# install-only machine (WORLDKIT_PREFETCH=1), the CPU build only on a machine that will never see a GPU.
torch_index() {
  local drv; drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
  if [[ -z "$drv" ]]; then
    [[ "${WORLDKIT_PREFETCH:-0}" == 1 ]] && echo "https://download.pytorch.org/whl/cu124" || echo "https://download.pytorch.org/whl/cpu"
  elif (( drv >= 550 )); then echo "https://download.pytorch.org/whl/cu124"
  else echo "https://download.pytorch.org/whl/cu121"; fi
}

# ------------------------------------------------------------------ ComfyUI + Wan VACE
if [[ $COMFY == 1 ]]; then
  say "ComfyUI"
  C="$TOOLS/ComfyUI"
  [[ -d "$C" ]] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$C"
  [[ -d "$C/custom_nodes/ComfyUI-Manager" ]] || \
    git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager "$C/custom_nodes/ComfyUI-Manager"
  [[ -d "$C/custom_nodes/ComfyUI-VideoHelperSuite" ]] || \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite "$C/custom_nodes/ComfyUI-VideoHelperSuite"
  [[ -d "$C/custom_nodes/comfyui_controlnet_aux" ]] || \
    git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux "$C/custom_nodes/comfyui_controlnet_aux"
  make_env ComfyUI 3.10-3.12 torch torchvision torchaudio --index-url "$(torch_index)"
  if [[ $WK_ENV_FRESH == 1 ]]; then
    env_pip ComfyUI -r "$C/requirements.txt"
    env_pip ComfyUI -r "$C/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt" || true
    env_done ComfyUI
  fi
  [[ -f "$C/custom_nodes/comfyui_controlnet_aux/.wk_deps" ]] || {   # DWPose for the depth_pose realism workflow
    env_pip ComfyUI -r "$C/custom_nodes/comfyui_controlnet_aux/requirements.txt" \
      && touch "$C/custom_nodes/comfyui_controlnet_aux/.wk_deps" || echo "comfyui_controlnet_aux deps failed (depth_pose only)"; }
  if [[ $WAN == 1 ]]; then
    say "Wan 2.1 VACE models (Comfy-Org repackaged, Apache-2.0)"
    HF="https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
    fetch "$HF/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors" "$C/models/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors"
    fetch "$HF/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "$C/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
    fetch "$HF/vae/wan_2.1_vae.safetensors" "$C/models/vae/wan_2.1_vae.safetensors"
    [[ $WAN14 == 1 ]] && fetch "$HF/diffusion_models/wan2.1_vace_14B_fp16.safetensors" "$C/models/diffusion_models/wan2.1_vace_14B_fp16.safetensors"
    if [[ $WAN14FP8 == 1 ]]; then             # 24 GB cards: fp8 weights (post/realism.py picks the file it finds)
      if [[ -n "${WAN14_FP8_URL:-}" ]]; then
        fetch "$WAN14_FP8_URL" "$C/models/diffusion_models/wan2.1_vace_14B_fp8_e4m3fn.safetensors"
      else                                    # cast to fp8 as ComfyUI loads it (the fp16 file passes through RAM: ~36 GB RAM or swap)
        fetch "$HF/diffusion_models/wan2.1_vace_14B_fp16.safetensors" "$C/models/diffusion_models/wan2.1_vace_14B_fp16.safetensors"
      fi
    fi
    if [[ $WAN14 == 1 || $WAN14FP8 == 1 ]]; then   # step-distilled LoRA for the 14B (lightx2v, Apache-2.0): 6 steps
      LX="lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank32_bf16.safetensors"
      fetch "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/$LX" "$C/models/loras/$LX"
    fi
  fi
  cat <<EOF
ComfyUI: $C
  start   $(env_python ComfyUI) $C/main.py --listen 127.0.0.1 --port 8188
  open    ssh -L 8188:127.0.0.1:8188 <host>   then http://127.0.0.1:8188 (never a public port)
  auto    python3 post/realism.py serve && python3 post/realism.py run OUT --spec reel.json
          (render with worldkit.passes.enable for the depth / people control passes). See docs/gpu.md.
  manual  Workflow → Browse Templates → Video → "Wan VACE" (video-to-video / control video).
EOF
fi

# ------------------------------------------------------------------ MMAudio
if [[ $MMAUDIO == 1 ]]; then
  say "MMAudio (video-to-audio foley, MIT)"
  M="$TOOLS/MMAudio"
  [[ -d "$M" ]] || git clone --depth 1 https://github.com/hkchengrex/MMAudio "$M"
  make_env MMAudio 3.10-3.12 torch torchvision torchaudio --index-url "$(torch_index)"
  if [[ $WK_ENV_FRESH == 1 ]]; then
    env_pip MMAudio -e "$M"
    env_done MMAudio
  fi
  echo "MMAudio: $M  (weights download on first run; post/foley.sh wraps it)"
fi

# ------------------------------------------------------------------ AI music beds (non-commercial only)
if [[ $MUSICGEN == 1 ]]; then
  say "AI music beds: Stable Audio Open 1.0 + MusicGen (non-commercial use; post/musicgen.py)"
  make_env StableAudio 3.10-3.11 torch torchaudio --index-url "$(torch_index)"
  if [[ $WK_ENV_FRESH == 1 ]]; then
    env_pip StableAudio stable-audio-tools einops soundfile
    env_done StableAudio
  fi
  make_env MusicGen 3.10-3.11 torch torchaudio --index-url "$(torch_index)"
  if [[ $WK_ENV_FRESH == 1 ]]; then
    env_pip MusicGen audiocraft soundfile
    env_done MusicGen
  fi
  echo "StableAudio / MusicGen envs ready (weights download on first run; Stable Audio Open needs HF_TOKEN"
  echo "after accepting https://huggingface.co/stabilityai/stable-audio-open-1.0). Run with"
  echo "WORLDKIT_ALLOW_NONCOMMERCIAL=1 python3 post/musicgen.py --spec reel.json"
fi

# ------------------------------------------------------------------ TRELLIS.2
if [[ $TRELLIS == 1 ]]; then
  say "TRELLIS.2 (image-to-3D, MIT; >= 24 GB VRAM, conda, CUDA toolkit 12.4)"
  T="$TOOLS/TRELLIS.2"
  wk_conda_init                               # existing conda, else Miniforge (conda-forge: no terms to accept)
  export PATH="$(dirname "$WK_CONDA"):$PATH"
  if ! command -v nvcc >/dev/null && [[ ! -d /usr/local/cuda-12.4 ]]; then
    echo "WARN no CUDA toolkit (nvcc) found: TRELLIS.2 compiles CUDA extensions. Use a CUDA 12.4"
    echo "     'devel' image (e.g. nvidia/cuda:12.4.1-devel-ubuntu22.04) or install the toolkit first."
  fi
  [[ -d "$T" ]] || git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git "$T"
  ( cd "$T" && set +u && eval "$("$WK_CONDA" shell.bash hook)" && \
    . ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm ) \
    || echo "WARN TRELLIS.2 setup failed: see its README (CUDA toolkit / flash-attn are the usual causes)"
  echo "TRELLIS.2: $T  (conda activate trellis2; python example.py — exports GLB)"
fi

say "AI tools done"
