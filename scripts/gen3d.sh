#!/bin/bash
# Image or text -> 3D on the GPU (TRELLIS, MIT). Needs scripts/gen3d_setup.sh once (and `pip install trimesh` in the
# gen3d env, which TRELLIS already pulls in; optional `pip install fast-simplification`).
#   bash scripts/gen3d.sh IMAGES_DIR OUT_DIR [--seed N] [--force]
#   bash scripts/gen3d.sh --text PROMPTS.txt OUT_DIR                 (lines "name: prompt")
#   --export vertex-colors | textured-noncommercial   (default: textured-noncommercial when the project sets
#   WORLDKIT_ALLOW_NONCOMMERCIAL=1, else the licence-safe vertex-colors; see scripts/gen3d.py)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
command -v nvidia-smi >/dev/null || { echo "gen3d: skipped (no NVIDIA GPU here; run it on the GPU machine)"; exit 0; }
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
conda activate gen3d
export CUDA_HOME="$CONDA_PREFIX"
exec python "$REPO/scripts/gen3d.py" "$@"
