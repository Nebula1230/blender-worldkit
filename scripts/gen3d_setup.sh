#!/bin/bash
# One-time setup of open-source image-to-3D on a CUDA GPU machine (Lightning Studio, L4/T4/A100...):
#   bash scripts/gen3d_setup.sh            (~5-10 min, downloads only; ~8 GB of disk)
#
# Installs Microsoft TRELLIS (MIT licence, https://github.com/microsoft/TRELLIS) in its own conda env "gen3d"
# (Python 3.10, PyTorch 2.4 + CUDA 12.1), separate from Blender and from the Studio's env. Nothing is compiled: the
# recipe of TRELLIS's own Hugging Face demo (microsoft/TRELLIS Space, pinned below) - prebuilt wheels for xformers,
# spconv, and the two rasterisers it ships (mip-splatting diff_gaussian_rasterization, nvdiffrast; checksummed).
# kaolin comes as NVIDIA's prebuilt wheel; diffoctreerast is not installed (radiance-field rendering only: image/
# text -> mesh + Gaussians and the GLB export run without it, as in the demo). Licences as before: nvdiffrast and the rasteriser are non-commercial, used only by the
# textured export (scripts/gen3d.py gates it).
# The model weights (JeffreyXiang/TRELLIS-image-large, MIT) download on first use (~4 GB).
# Then: scripts/gen3d.sh IMAGES_DIR OUT_DIR   (see scripts/gen3d.py)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
TRELLIS="$TOOLS/TRELLIS"
TRELLIS_REV="${TRELLIS_REV:-193e0502b5cb3eb5997ec457d5340e95d09b158e}"   # main on 2026-10-27
# the demo's prebuilt wheels: Space microsoft/TRELLIS at a fixed commit, each checked against its SHA-256
SPACE="https://huggingface.co/spaces/microsoft/TRELLIS/resolve/e9f217fddcd570861645dcc67214d165dc73dd2c/wheels"
WHEELS=(
  "diff_gaussian_rasterization-0.0.0-cp310-cp310-linux_x86_64.whl bd33150078ce0aab90b5628df0c0b6d5792671422cefe5ee2ceb36ff003239d0"
  "nvdiffrast-0.3.3-cp310-cp310-linux_x86_64.whl 026b3031cc647d279b5beb0a3ec2bfe992666d85f66431662d8f26be2b6894f9"
)
mkdir -p "$TOOLS"
# shellcheck source=lib/pyenv.sh
source "$REPO/scripts/lib/pyenv.sh"
say() { echo -e "\n== $*"; }

if [ "${WORLDKIT_PREFETCH:-0}" = 1 ]; then
  echo "gen3d_setup: prefetch mode (no GPU needed: every CUDA part comes prebuilt)"
else
  command -v nvidia-smi >/dev/null || { echo "gen3d_setup: no NVIDIA GPU here (run it on the GPU machine, or WORLDKIT_PREFETCH=1 to install anyway)"; exit 1; }
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

# existing conda, else Miniforge; the env comes from conda-forge only (Anaconda's default channels need their terms)
wk_conda_init
say "conda env gen3d (python 3.10)"
wk_conda_create gen3d 3.10
conda activate gen3d

say "PyTorch 2.4.0 + CUDA 12.1"
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

say "TRELLIS at $TRELLIS_REV (that commit only, no history)"
mkdir -p "$TRELLIS" && cd "$TRELLIS"
[ -d .git ] || git init -q
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/microsoft/TRELLIS.git
if [ "$(git rev-parse -q --verify HEAD 2>/dev/null)" != "$TRELLIS_REV" ]; then
  git fetch -q --depth 1 origin "$TRELLIS_REV" && git checkout -q --force FETCH_HEAD
fi
git submodule update --init --depth 1 -q                         # FlexiCubes (the mesh decoder's extractor)
echo "TRELLIS $(git rev-parse --short=12 HEAD)"

say "TRELLIS dependencies (its setup.sh --basic --xformers --spconv, at the demo's pinned versions; prebuilt)"
# unpinned, pip takes today's releases: transformers then needs torch >= 2.6 and turns its PyTorch side off
pip install pillow==10.4.0 imageio==2.36.1 imageio-ffmpeg==0.5.1 tqdm==4.67.1 easydict==1.13 \
  opencv-python-headless==4.10.0.84 scipy==1.14.1 rembg==2.0.60 onnxruntime==1.20.1 trimesh==4.5.3 xatlas==0.0.9 \
  pyvista==0.44.2 pymeshfix==0.17.0 igraph==0.11.8 transformers==4.46.3 open3d==0.18.0 "numpy<2"
pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
pip install spconv-cu120==2.3.6
# FlexiCubes (the mesh extractor) imports kaolin: NVIDIA's prebuilt wheel for torch 2.4.0 / cu121 (Apache-2.0)
pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
pip install onnxruntime-gpu >/dev/null 2>&1 || true            # rembg on the GPU when the wheel fits

say "rasterisers: the demo's prebuilt wheels (SHA-256 checked)"
WD="$(mktemp -d)"
for w in "${WHEELS[@]}"; do
  f="${w%% *}"; sum="${w##* }"
  curl -fsSL --retry 5 -o "$WD/$f" "$SPACE/$f"
  echo "$sum  $WD/$f" | sha256sum -c --quiet - || { echo "gen3d_setup: $f does not match its pinned SHA-256"; exit 1; }
  pip install --no-deps "$WD/$f"
done
rm -rf "$WD"

say "system libraries the wheels expect (open3d: libusb, GL, OpenMP), from conda-forge when the machine lacks them"
env_fix_libs gen3d open3d
conda deactivate && conda activate gen3d                        # picks up the LD_LIBRARY_PATH hook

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
