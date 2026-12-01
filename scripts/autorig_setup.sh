#!/bin/bash
# One-time setup of UniRig (VAST-AI, MIT code + MIT weights, https://github.com/VAST-AI-Research/UniRig) on the GPU
# machine, in its own conda env "unirig" (>= 8 GB VRAM). Then scripts/autorig.sh rigs TRELLIS models.
#   bash scripts/autorig_setup.sh
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
U="$TOOLS/UniRig"
[ "${WORLDKIT_PREFETCH:-0}" = 1 ] || command -v nvidia-smi >/dev/null || { echo "autorig_setup: skipped (no NVIDIA GPU here; run it on the GPU machine)"; exit 0; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^unirig " || conda create -y -n unirig python=3.11
conda activate unirig
[ -d "$U/.git" ] || git clone https://github.com/VAST-AI-Research/UniRig.git "$U"
cd "$U"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
TV=$(python -c "import torch; print(torch.__version__.split('+')[0])")
pip install spconv-cu121
pip install torch_scatter torch_cluster -f "https://data.pyg.org/whl/torch-${TV}+cu121.html" --no-cache-dir
pip install numpy==1.26.4
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "done (weights VAST-AI/UniRig download on first use). Rig:  bash $REPO/scripts/autorig.sh [NAMES...]"
