#!/usr/bin/env bash
# The check of a built image, run INSIDE it (docker/build.sh on this machine, scripts/cloud_build.sh on a rented VM):
#
#   docker run --rm [--gpus all] -v "$PWD/docker/smoke.sh:/smoke.sh:ro" IMAGE bash /smoke.sh TARGET
#
# A target checks every stage it is built on (ai checks gen3d and render too). With a GPU visible, each torch env
# must see CUDA; with none, imports only. Exit 1 when anything fails; the last lines of each failure are printed.
set -uo pipefail
T="${1:-render}"
FAIL=0
GPU=0
nvidia-smi -L >/dev/null 2>&1 && GPU=1
check() {   # label command...
  local label="$1" out
  shift
  if out="$("$@" 2>&1)"; then
    echo "  ok   $label: $(printf '%s\n' "$out" | grep -vE '^\s*$|^Blender quit' | tail -n 1)"
  else
    echo "  FAIL $label:"
    printf '%s\n' "$out" | tail -n 8 | sed 's/^/       | /'
    FAIL=1
  fi
}
# every torch env holds a CUDA build (a CPU build leaves the GPU unused: checked even with no GPU here), and sees the
# GPU when this container has one
CUDA="import torch; assert torch.version.cuda, 'CPU-only PyTorch build ' + torch.__version__; \
assert $GPU == 0 or torch.cuda.is_available(), 'torch does not see the GPU'"

echo "== smoke $T: $([[ $GPU == 1 ]] && nvidia-smi --query-gpu=name --format=csv,noheader | head -1 || echo 'no GPU here, imports only')"
source /opt/worldkit/setup/scripts/lib/pyenv.sh

render() {
  check blender bash -c 'blender --version | head -1'
  check ffmpeg bash -c 'ffmpeg -version | head -1'
  check rclone bash -c 'rclone version | head -1'
  check "blender GPU devices" blender_devices
}
blender_devices() {   # the Cycles device line only (blender prints its banner after it)
  local out rc
  out="$(blender -b --factory-startup --python-exit-code 1 --python-expr "
import bpy
p = bpy.context.preferences.addons['cycles'].preferences
p.get_devices()
print('cycles devices:', ', '.join(f'{d.type}:{d.name}' for d in p.devices) or 'cpu only')
assert $GPU == 0 or any(d.type in ('CUDA', 'OPTIX') for d in p.devices), 'Cycles sees no CUDA/OptiX device'" 2>&1)"
  rc=$?
  [[ $rc == 0 ]] && grep '^cycles devices' <<< "$out" || { echo "$out"; return 1; }
}

gen3d() {
  wk_conda_init
  check TRELLIS conda run -n gen3d env ATTN_BACKEND=xformers SPCONV_ALGO=native python -c "$CUDA
import sys; sys.path.insert(0, '$WORLDKIT_TOOLS/TRELLIS')
import open3d
from trellis.pipelines import TrellisImageTo3DPipeline
print('TRELLIS imports, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  check UniRig conda run -n unirig python -c "$CUDA
import open3d, spconv
print('UniRig env, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
}

ai() {
  local py
  # comfy.model_management picks its device on import: a CUDA build with no GPU there fails by design, so with no
  # GPU only ComfyUI's own modules load (comfy.cli_args, the node registry's imports through nodes.py are GPU-bound)
  local probe="import comfy.cli_args; print('ComfyUI (no GPU: modules only), torch', torch.__version__, 'cuda build', torch.version.cuda)"
  [[ $GPU == 1 ]] && probe="import comfy.model_management as m; print('ComfyUI, torch', torch.__version__, 'device', m.get_torch_device())"
  py="$(env_python ComfyUI)" && check ComfyUI bash -c "cd '$WORLDKIT_TOOLS/ComfyUI' && '$py' -c \"$CUDA
$probe\"" || check ComfyUI false
  py="$(env_python MMAudio)" && check MMAudio "$py" -c "$CUDA
import mmaudio
print('MMAudio, torch', torch.__version__, 'cuda build', torch.version.cuda)" || check MMAudio false
  wk_conda_init
  check kimodo conda run -n kimodo python -c "$CUDA
import kimodo
print('kimodo, torch', torch.__version__)"
}

case "$T" in
  render) render ;;
  gen3d) render; gen3d ;;
  ai) render; gen3d; ai ;;
  *) echo "smoke.sh: unknown target $T (render, gen3d, ai)"; exit 2 ;;
esac
echo "  disk: $(du -sh "$WORLDKIT_TOOLS" 2>/dev/null | cut -f1) tools"
[[ $FAIL == 0 ]] && echo "== smoke $T: ok" || echo "== smoke $T: FAILED"
exit $FAIL
