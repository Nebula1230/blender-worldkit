#!/bin/bash
# One-time setup of open-source image-to-3D on a CUDA GPU machine (Lightning Studio, L4/T4/A100...):
#   bash scripts/gen3d_setup.sh            (~15-25 min; ~12 GB of disk)
#
# Installs Microsoft TRELLIS (MIT licence, https://github.com/microsoft/TRELLIS) in its own conda env "gen3d"
# (Python 3.10, PyTorch 2.4 + CUDA 12.1, its own nvcc), separate from Blender and from the Studio's env.
# The model weights (JeffreyXiang/TRELLIS-image-large, MIT) download on first use (~4 GB).
# Then: scripts/gen3d.sh IMAGES_DIR OUT_DIR   (see scripts/gen3d.py)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
TRELLIS="$TOOLS/TRELLIS"
TRELLIS_REV="${TRELLIS_REV:-main}"
mkdir -p "$TOOLS"
# shellcheck source=lib/pyenv.sh
source "$REPO/scripts/lib/pyenv.sh"
say() { echo -e "\n== $*"; }

if [ "${WORLDKIT_PREFETCH:-0}" = 1 ]; then
  # install on a CPU machine: compile the CUDA extensions for the usual cloud cards (T4, A10G/L4, A100, H100)
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0}"
  echo "gen3d_setup: prefetch mode (no GPU needed), CUDA archs $TORCH_CUDA_ARCH_LIST"
else
  command -v nvidia-smi >/dev/null || { echo "gen3d_setup: no NVIDIA GPU here (run it on the GPU machine, or WORLDKIT_PREFETCH=1 to install anyway)"; exit 1; }
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

# existing conda, else Miniforge; the env comes from conda-forge only (Anaconda's default channels need their terms)
wk_conda_init
say "conda env gen3d (python 3.10)"
wk_conda_create gen3d 3.10
conda activate gen3d

say "CUDA 12.1 toolkit (nvcc for TRELLIS's extensions) + PyTorch 2.4.0 cu121"
conda install -y --override-channels -c "nvidia/label/cuda-12.1.0" -c conda-forge cuda-toolkit
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1

if [ ! -d "$TRELLIS/.git" ]; then
  say "cloning TRELLIS ($TRELLIS_REV)"
  git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git "$TRELLIS"
fi
cd "$TRELLIS"
git fetch -q origin && git checkout -q "$TRELLIS_REV" && git submodule update --init --recursive -q

say "TRELLIS dependencies and CUDA extensions (this is the long part)"
# --basic: python deps; xformers attention; spconv; kaolin; nvdiffrast + diffoctreerast + mip-splatting rasterisers
. ./setup.sh --basic --xformers --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
pip install rembg onnxruntime-gpu >/dev/null 2>&1 || true      # background removal for photos with backgrounds

say "system libraries the wheels expect (open3d: libusb, GL, OpenMP), from conda-forge when the machine lacks them"
env_fix_libs gen3d open3d
conda deactivate && conda activate gen3d                        # picks up the LD_LIBRARY_PATH hook
export CUDA_HOME="$CONDA_PREFIX"

say "smoke test (imports only)"
ATTN_BACKEND=xformers SPCONV_ALGO=native python -c "
import torch, sys
sys.path.insert(0, '$TRELLIS')
import open3d
from trellis.pipelines import TrellisImageTo3DPipeline
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none here (prefetch machine)'
print('torch', torch.__version__, 'open3d', open3d.__version__, 'GPU', gpu)
print('TRELLIS import OK')"

say "done. Generate:  bash $REPO/scripts/gen3d.sh IMAGES_DIR OUT_DIR"
