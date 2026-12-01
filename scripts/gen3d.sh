#!/bin/bash
# Image -> 3D on the GPU (TRELLIS, MIT). Needs scripts/gen3d_setup.sh once.
#   bash scripts/gen3d.sh IMAGES_DIR OUT_DIR [--seed N] [--texture 2048] [--force]
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gen3d
export CUDA_HOME="$CONDA_PREFIX"
exec python "$REPO/scripts/gen3d.py" "$@"
