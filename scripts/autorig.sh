#!/bin/bash
# Rig TRELLIS models with UniRig (MIT) on the GPU: $WORLDKIT_GEN3D/<name>/model.glb -> rigged.glb (skeleton + skin),
# picked up by worldkit.characters.cast("ai", dict(name=..., body="humanoid"|"quadruped")), which relabels UniRig's
# generic bone_N names to the canonical vocabulary (label_skeleton). Without rigged.glb, cast() auto-rigs on the CPU.
#   bash scripts/autorig.sh [NAME ...]      (default: every model without rigged.glb)   --force: redo
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
G="${WORLDKIT_GEN3D:-${WORLDKIT_DATA:-$REPO/data}/gen3d}"
command -v nvidia-smi >/dev/null || { echo "autorig: skipped (no NVIDIA GPU here; cast() falls back to the CPU auto-rig)"; exit 0; }
FORCE=0; NAMES=()
for a in "$@"; do [ "$a" = "--force" ] && FORCE=1 || NAMES+=("$a"); done
[ ${#NAMES[@]} -gt 0 ] || NAMES=($(ls "$G"))
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
conda activate unirig
cd "$TOOLS/UniRig"
# UniRig needs FlashAttention-2 (no fallback in its skin model), which needs compute capability >= 8.0 (not T4)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
[ -z "$CC" ] || [ "$CC" -ge 80 ] || { echo "autorig: skipped (this GPU is sm_$CC; UniRig's flash attention needs sm_80+: A10/L4/A100/H100). cast() auto-rigs on the CPU"; exit 0; }
python -c "import flash_attn" 2>/dev/null || { echo "autorig: skipped (flash_attn missing in env unirig: see scripts/autorig_setup.sh). cast() auto-rigs on the CPU"; exit 0; }
for n in "${NAMES[@]}"; do
  d="$G/$n"; [ -f "$d/model.glb" ] || continue
  [ -f "$d/rigged.glb" ] && [ $FORCE = 0 ] && { echo "AUTORIG $n: exists"; continue; }
  t=$(mktemp -d); s=$(date +%s)
  if bash launch/inference/generate_skeleton.sh --input "$d/model.glb" --output "$t/skeleton.fbx" --seed 42 \
     && bash launch/inference/generate_skin.sh --input "$t/skeleton.fbx" --output "$t/skin.fbx" \
     && bash launch/inference/merge.sh --source "$t/skin.fbx" --target "$d/model.glb" --output "$d/rigged.glb"; then
    python - "$d/info.json" <<'EOF'
import json, os, sys
p = sys.argv[1]
inf = json.load(open(p)) if os.path.exists(p) else {}
inf["rig"] = "UniRig (VAST-AI, MIT code and weights)"
json.dump(inf, open(p, "w"), indent=1)
EOF
    echo "AUTORIG $n: $(( $(date +%s) - s )) s -> $d/rigged.glb"
  else
    echo "AUTORIG $n: FAILED (cast() will auto-rig model.glb on the CPU instead)"
  fi
  rm -rf "$t"
done
