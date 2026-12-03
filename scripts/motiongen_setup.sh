#!/bin/bash
# One-time setup of text-to-motion on the GPU machine, each backend in its own conda env:
#   bash scripts/motiongen_setup.sh [kimodo|mdm|momask]        (default kimodo)
#
# kimodo  NVIDIA Kimodo (code Apache-2.0; SOMA checkpoints under the NVIDIA Open Model License: commercial use
#         allowed, keep the licence notice if you redistribute the model). Its text encoder is Meta Llama 3 8B
#         Instruct (gated, Meta Llama 3 Community License): accept it on Hugging Face and run `hf auth login` first.
#         ~17 GB VRAM, < 3 GB with TEXT_ENCODER_DEVICE=cpu. COMMERCIAL-SAFE: the default.
# mdm     Motion Diffusion Model (code MIT) - weights trained on HumanML3D (AMASS: no commercial use, no training for
#         commercial use) and the code loads SMPL (non-commercial research licence). NON-COMMERCIAL ONLY.
# momask  MoMask (code MIT) - same HumanML3D/AMASS training data. NON-COMMERCIAL ONLY.
# Non-commercial backends install only with WORLDKIT_ALLOW_NONCOMMERCIAL=1 (a personal, non-commercial project).
set -eo pipefail
B="${1:-kimodo}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
[ "${WORLDKIT_PREFETCH:-0}" = 1 ] || command -v nvidia-smi >/dev/null || { echo "motiongen_setup: skipped (no NVIDIA GPU here; run it on the GPU machine)"; exit 0; }
if [ "$B" != kimodo ] && [ "${WORLDKIT_ALLOW_NONCOMMERCIAL:-0}" != 1 ]; then
  echo "motiongen_setup: $B is non-commercial (AMASS/HumanML3D weights, SMPL); set WORLDKIT_ALLOW_NONCOMMERCIAL=1 for a"
  echo "personal / non-commercial project, or use the commercial-safe default: kimodo"; exit 2
fi
source "$REPO/scripts/lib/pyenv.sh" && wk_conda_init     # conda even when not on PATH (Miniforge from the setup)
case "$B" in
kimodo)
  wk_conda_create kimodo 3.10
  conda activate kimodo
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  # kimodo builds a native part with CMake: a real cmake binary (pip's cmake wrapper is not importable from pip's
  # isolated build env); kimodo pinned (main on 2026-10-15)
  conda install -y --override-channels -c conda-forge cmake
  pip install "git+https://github.com/nv-tlabs/kimodo.git@e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954" huggingface_hub
  LLAMA=meta-llama/Meta-Llama-3-8B-Instruct                     # gated text encoder: licence accepted + token needed
  TOK="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)}"
  if [ -z "$TOK" ]; then
    echo "!! Hugging Face login: accept https://huggingface.co/$LLAMA, then run: hf auth login"
  elif [ "$(curl -sL -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOK" "https://huggingface.co/$LLAMA/resolve/main/config.json")" != 200 ]; then
    echo "!! gated model: accept the Meta Llama 3 licence at https://huggingface.co/$LLAMA (with the account of your token)"
  fi
  command -v kimodo_gen >/dev/null && echo "kimodo_gen OK (checkpoints download on first use)";;
mdm)
  D="$TOOLS/mdm"
  [ -d "$D/.git" ] || git clone https://github.com/GuyTevet/motion-diffusion-model.git "$D"
  cd "$D"
  conda env list | grep -q "^mdm " || conda env create -f environment.yml
  conda activate mdm
  python -m spacy download en_core_web_sm
  pip install git+https://github.com/openai/CLIP.git gdown
  echo "SMPL body model: by downloading you accept the SMPL non-commercial licence (smpl.is.tue.mpg.de)"
  bash prepare/download_smpl_files.sh
  bash prepare/download_glove.sh
  mkdir -p save
  if ! ls save/*/model*.pt >/dev/null 2>&1; then          # humanml-encoder-512-50steps (README link)
    gdown 1cfadR1eZ116TIdXK7qDX1RugAerEiJXr -O save/mdm_50steps.zip && (cd save && unzip -q mdm_50steps.zip && rm mdm_50steps.zip)
  fi
  ls save/*/model*.pt;;
momask)
  D="$TOOLS/momask"
  [ -d "$D/.git" ] || git clone https://github.com/EricGuo5513/momask-codes.git "$D"
  cd "$D"
  conda env list | grep -q "^momask " || conda env create -f environment.yml
  conda activate momask
  pip install git+https://github.com/openai/CLIP.git gdown
  bash prepare/download_models.sh
  bash prepare/download_glove.sh;;
*) echo "motiongen_setup: unknown backend $B (kimodo | mdm | momask)"; exit 2;;
esac
echo "done. Generate:  bash $REPO/scripts/motiongen.sh \"a person carries a jar on the head\" carry_jar --backend $B"
