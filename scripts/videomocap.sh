#!/bin/bash
# Video of a person -> world-grounded motion folder $WORLDKIT_MOTIONS/<NAME>/ (motion.npy joints22, Y-up, with the
# walk's travel) via GVHMR on the GPU. NON-COMMERCIAL (GVHMR licence + SMPL): needs WORLDKIT_ALLOW_NONCOMMERCIAL=1, and
# worldkit.characters refuses the motion at load time without it. Commercial-safe alternative: scripts/pose_capture.py.
#   WORLDKIT_ALLOW_NONCOMMERCIAL=1 bash scripts/videomocap.sh VIDEO.mp4 NAME [--static]   (--static: camera did not move)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
OUTROOT="${WORLDKIT_MOTIONS:-${WORLDKIT_DATA:-$REPO/data}/motions}"
VIDEO="$(realpath "$1")"; NAME="$2"; shift 2 || { echo "usage: videomocap.sh VIDEO NAME [--static]"; exit 2; }
S=""; [ "${1:-}" = "--static" ] && S="-s"
command -v nvidia-smi >/dev/null || { echo "videomocap: skipped (no NVIDIA GPU here)"; exit 0; }
[ "${WORLDKIT_ALLOW_NONCOMMERCIAL:-0}" = 1 ] || { echo "videomocap: GVHMR + SMPL are non-commercial; set WORLDKIT_ALLOW_NONCOMMERCIAL=1 or use scripts/pose_capture.py"; exit 2; }
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
conda activate gvhmr
cd "$TOOLS/GVHMR"
T=$(mktemp -d)
python tools/demo/demo.py --video="$VIDEO" --output_root "$T" $S
RES=$(ls "$T"/*/hmr4d_results.pt | head -1)
OUT="$OUTROOT/$NAME"; mkdir -p "$OUT"
FPS=$(python -c "import cv2,sys; print(cv2.VideoCapture(sys.argv[1]).get(cv2.CAP_PROP_FPS) or 30)" "$VIDEO")
python - "$RES" "$OUT" "$FPS" "$(basename "$VIDEO")" <<'EOF'
import json, sys, numpy as np, torch
from hmr4d.utils.smplx_utils import make_smplx
res, out, fps, src = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
pred = torch.load(res)
smplx = make_smplx("supermotion")
smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt")
J_reg = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
with torch.no_grad():
    o = smplx(**{k: v for k, v in pred["smpl_params_global"].items()})
    verts = torch.stack([torch.matmul(smplx2smpl, v) for v in o.vertices])        # SMPL vertices, world (gravity Y-up)
    joints = torch.einsum("jv,tvc->tjc", J_reg, verts)[:, :22]                     # SMPL body joints = joints22 order
np.save(f"{out}/motion.npy", joints.numpy())
json.dump({"generator": "GVHMR (Shen et al., SIGGRAPH Asia 2024)", "license": "GVHMR: education/research/non-profit only; "
           "SMPL / SMPL-X: non-commercial research licence", "commercial": False, "layout": "joints22", "fps": fps,
           "up": "y", "source": src}, open(f"{out}/info.json", "w"), indent=1)
print("VIDEOMOCAP", joints.shape[0], "frames ->", out)
EOF
rm -rf "$T"
