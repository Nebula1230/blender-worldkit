#!/bin/bash
# One-time setup of world-grounded video-to-motion with GVHMR (SIGGRAPH Asia 2024) on the GPU machine, conda env "gvhmr".
#   WORLDKIT_ALLOW_NONCOMMERCIAL=1 bash scripts/videomocap_setup.sh
# NON-COMMERCIAL ONLY: GVHMR's licence is "for educational, research and non-profit purposes only", and it needs the
# SMPL / SMPL-X body models (non-commercial research licences; register at smpl.is.tue.mpg.de and smpl-x.is.tue.mpg.de,
# then place SMPLX_{GENDER}.npz / SMPL_{GENDER}.pkl under tools/GVHMR/inputs/checkpoints/body_models/ as its INSTALL.md
# says). The commercial-safe path is scripts/pose_capture.py (MediaPipe, CPU). WHAM / 4D-Humans are alternatives with the
# same SMPL constraint; GVHMR is used here for its gravity-aligned world trajectories.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
G="$TOOLS/GVHMR"
[ "${WORLDKIT_PREFETCH:-0}" = 1 ] || command -v nvidia-smi >/dev/null || { echo "videomocap_setup: skipped (no NVIDIA GPU here)"; exit 0; }
[ "${WORLDKIT_ALLOW_NONCOMMERCIAL:-0}" = 1 ] || { echo "videomocap_setup: GVHMR + SMPL are non-commercial; set WORLDKIT_ALLOW_NONCOMMERCIAL=1 (personal project) or use scripts/pose_capture.py"; exit 2; }
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
[ -d "$G/.git" ] || git clone https://github.com/zju3dv/GVHMR.git "$G"
cd "$G"
wk_conda_create gvhmr 3.10
conda activate gvhmr
pip install -r requirements.txt
pip install -e .
pip install gdown
mkdir -p inputs/checkpoints outputs
# pretrained GVHMR / HMR2 / ViTPose / YOLO weights: the Google Drive folder linked in GVHMR's docs/INSTALL.md
[ -f inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt ] || gdown --folder 1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD -O inputs/checkpoints || \
  echo "!! download the checkpoints by hand from GVHMR's docs/INSTALL.md (Google Drive) into $G/inputs/checkpoints"
for f in inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl; do
  [ -f "$f" ] || echo "!! missing $G/$f (SMPL / SMPL-X: register on their sites, non-commercial licence)"
done
echo "done. Capture:  WORLDKIT_ALLOW_NONCOMMERCIAL=1 bash $REPO/scripts/videomocap.sh VIDEO.mp4 NAME [--static]"
