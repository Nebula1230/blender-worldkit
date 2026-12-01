#!/bin/bash
# Text -> motion on the GPU, written as a worldkit motion folder $WORLDKIT_MOTIONS/<NAME>/ (motion.bvh | motion.npy +
# info.json with generator, licence and "commercial"), played by worldkit.characters.animate(ch, "<NAME>") on any
# humanoid character, exactly like a CMU clip.
#   bash scripts/motiongen.sh "PROMPT" NAME [--backend kimodo|mdm|momask] [--seconds 5] [--seed 1]
# kimodo (default) is commercial-safe; mdm / momask are non-commercial and run only with WORLDKIT_ALLOW_NONCOMMERCIAL=1
# (see scripts/motiongen_setup.sh). Non-commercial motions are also refused at load time without the switch.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
OUTROOT="${WORLDKIT_MOTIONS:-${WORLDKIT_DATA:-$REPO/data}/motions}"
PROMPT="$1"; NAME="$2"; shift 2 || { echo "usage: motiongen.sh PROMPT NAME [--backend B] [--seconds S] [--seed N]"; exit 2; }
B=kimodo; SEC=5; SEED=1
while [ $# -gt 0 ]; do case "$1" in --backend) B="$2"; shift 2;; --seconds) SEC="$2"; shift 2;; --seed) SEED="$2"; shift 2;;
  *) echo "unknown option $1"; exit 2;; esac; done
command -v nvidia-smi >/dev/null || { echo "motiongen: skipped (no NVIDIA GPU here)"; exit 0; }
if [ "$B" != kimodo ] && [ "${WORLDKIT_ALLOW_NONCOMMERCIAL:-0}" != 1 ]; then
  echo "motiongen: $B is non-commercial; set WORLDKIT_ALLOW_NONCOMMERCIAL=1 (personal project) or use --backend kimodo"; exit 2
fi
OUT="$OUTROOT/$NAME"; mkdir -p "$OUT"; T=$(mktemp -d)
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
case "$B" in
kimodo)
  conda activate kimodo
  MODEL="${KIMODO_MODEL:-Kimodo-SOMA-RP-v1.1}"
  kimodo_gen "$PROMPT" --model "$MODEL" --duration "$SEC" --seed "$SEED" --output "$T/motion" --bvh --bvh_standard_tpose
  cp "$T/motion.bvh" "$OUT/motion.bvh"
  GEN="NVIDIA Kimodo ($MODEL)"; LIC="NVIDIA Open Model License (commercial use allowed); code Apache-2.0; text encoder Meta Llama 3 (Community License)"; COM=true;;
mdm)
  conda activate mdm; cd "$TOOLS/mdm"
  PT=$(ls save/*/model*.pt | tail -1)
  python -m sample.generate --model_path "$PT" --text_prompt "$PROMPT" --num_samples 1 --num_repetitions 1 \
         --motion_length "$SEC" --seed "$SEED" --output_dir "$T/mdm"
  python - "$T/mdm/results.npy" "$OUT/motion.npy" <<'EOF'
import sys, numpy as np
r = np.load(sys.argv[1], allow_pickle=True).item()
m = r["motion"][0]                                  # (22, 3, T)
n = int(r["lengths"][0]) if "lengths" in r else m.shape[-1]
np.save(sys.argv[2], np.transpose(m, (2, 0, 1))[:n])   # (T, 22, 3), Y-up, 20 fps
EOF
  GEN="MDM (Tevet et al., $(basename "$(dirname "$PT")"))"; LIC="code MIT; weights trained on HumanML3D/AMASS (non-commercial); SMPL (non-commercial)"; COM=false;;
momask)
  conda activate momask; cd "$TOOLS/momask"
  python gen_t2m.py --gpu_id 0 --ext "wk_$NAME" --text_prompt "$PROMPT" --seed "$SEED"
  J=$(ls generation/"wk_$NAME"/joints/0/*.npy | grep -v _ik | head -1)
  cp "$J" "$OUT/motion.npy"
  GEN="MoMask (Guo et al.)"; LIC="code MIT; weights trained on HumanML3D/AMASS (non-commercial)"; COM=false;;
*) echo "motiongen: unknown backend $B"; exit 2;;
esac
python3 - "$OUT/info.json" "$PROMPT" "$GEN" "$LIC" "$COM" "$B" <<'EOF'
import json, sys
p, prompt, gen, lic, com, b = sys.argv[1:7]
inf = {"prompt": prompt, "generator": gen, "license": lic, "commercial": com == "true", "backend": b}
if b != "kimodo":
    inf.update(layout="joints22", fps=20, up="y")      # HumanML3D joint order, Y-up, 20 fps
json.dump(inf, open(p, "w"), indent=1)
EOF
rm -rf "$T"
echo "MOTIONGEN $NAME ($B) -> $OUT"
