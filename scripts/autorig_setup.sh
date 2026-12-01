#!/bin/bash
# One-time setup of UniRig (VAST-AI, MIT code + MIT weights, https://github.com/VAST-AI-Research/UniRig) on the GPU
# machine (>= 8 GB VRAM), in its own conda env "unirig" (conda-forge only). Then scripts/autorig.sh rigs TRELLIS models.
#   bash scripts/autorig_setup.sh            (WORLDKIT_PREFETCH=1: install on a CPU machine, no GPU needed)
# PyTorch is installed first, then UniRig's requirements without flash_attn, which pip would compile from source (it
# needs torch at build time, nvcc and an hour): a prebuilt flash_attn wheel matching torch / CUDA / Python / C++ ABI is
# fetched instead (FLASH_ATTN_VERSION, default 2.7.4.post1). UniRig has no attention fallback: its skin model imports
# flash_attn unconditionally and its skeleton model is configured for flash_attention_2, and FlashAttention-2 needs an
# Ampere-or-newer GPU (A10, L4, A100, H100; not T4). Without it scripts/autorig.sh says so and characters.cast()
# auto-rigs on the CPU instead: this step never fails because of flash_attn.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
U="$TOOLS/UniRig"
TORCH_PIN="${UNIRIG_TORCH:-torch==2.5.1 torchvision==0.20.1}"      # cu121 wheels; flash_attn and PyG have wheels for it
[ "${WORLDKIT_PREFETCH:-0}" = 1 ] || command -v nvidia-smi >/dev/null || { echo "autorig_setup: skipped (no NVIDIA GPU here; run it on the GPU machine)"; exit 0; }
# shellcheck source=lib/pyenv.sh
source "$REPO/scripts/lib/pyenv.sh"
wk_conda_init
wk_conda_create unirig 3.11                                     # bpy==4.2 (in UniRig's requirements) needs Python 3.11
conda activate unirig
[ -d "$U/.git" ] || git clone https://github.com/VAST-AI-Research/UniRig.git "$U"
cd "$U"
# shellcheck disable=SC2086
pip install $TORCH_PIN --index-url https://download.pytorch.org/whl/cu121
REQ="$(mktemp)"
grep -viE '^[[:space:]]*flash[-_]attn' requirements.txt > "$REQ"
pip install -r "$REQ"
rm -f "$REQ"
TV=$(python -c "import torch; print(torch.__version__.split('+')[0])")
pip install spconv-cu121
pip install torch_scatter torch_cluster -f "https://data.pyg.org/whl/torch-${TV}+cu121.html" --no-cache-dir
pip install numpy==1.26.4

echo "== flash_attn (prebuilt wheel)"
if python -c "import flash_attn" 2>/dev/null; then
  echo "  flash_attn $(python -c 'import flash_attn; print(flash_attn.__version__)') already installed"
else
  FA="${FLASH_ATTN_VERSION:-2.7.4.post1}"
  WHL=$(python -c "
import sys, torch
t = '.'.join(torch.__version__.split('+')[0].split('.')[:2])
cu = (torch.version.cuda or '').split('.')[0]
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
py = 'cp%d%d' % sys.version_info[:2]
print(f'flash_attn-$FA+cu{cu}torch{t}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl' if cu else '')")
  if [ -n "$WHL" ] && pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v$FA/$WHL"; then
    echo "  flash_attn: $WHL"
  else
    echo "!! flash_attn not installed (no prebuilt wheel ${WHL:-for a CPU-only torch}): UniRig cannot rig without it;"
    echo "!!   scripts/autorig.sh will skip and characters.cast() auto-rigs on the CPU. To build it on the GPU machine:"
    echo "!!   conda activate unirig && MAX_JOBS=4 pip install flash-attn --no-build-isolation   (needs nvcc, ~1 h)"
  fi
fi

echo "== system libraries the wheels expect (open3d: libusb, GL, OpenMP)"
env_fix_libs unirig open3d
conda deactivate && conda activate unirig
python -c "import torch, open3d; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'open3d', open3d.__version__)"
echo "done (weights VAST-AI/UniRig download on first use). Rig:  bash $REPO/scripts/autorig.sh [NAMES...]"
