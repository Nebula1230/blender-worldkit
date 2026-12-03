#!/usr/bin/env bash
# Build (and push) the environment image. The tag is a hash of everything the target is made from (docker/tag.py), so
# an unchanged setup gives the same tag: a job names the tag it needs, a host that already pulled it starts at once.
#
#   docker/build.sh [render|gen3d|ai] [--push] [--registry REG] [--print-tag]
#     render (default)   Blender, post tools, characters            gen3d  + TRELLIS, UniRig   ai  + ComfyUI, MMAudio, motion
#     --registry REG     e.g. ghcr.io/<user> (default: $WORLDKIT_REGISTRY; without one the image stays local)
#     --push             push <REG>/worldkit-env:<target>-<hash>, and <target>-latest
#     --print-tag        print the tag and exit (what a job manifest pins)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET=render; PUSH=0; PRINT=0; REG="${WORLDKIT_REGISTRY:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    render|gen3d|ai) TARGET="$1"; shift;;
    --push) PUSH=1; shift;;
    --registry) REG="$2"; shift 2;;
    --print-tag) PRINT=1; shift;;
    -h|--help) sed -n 2,9p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
cd "$REPO"
# the tag: a hash of this target's stages and the files they copy (docker/tag.py)
TT="$(python3 "$REPO/docker/tag.py" "$TARGET")"
NAME="worldkit-env"; [[ -n "$REG" ]] && NAME="$REG/worldkit-env"
TAG="$NAME:$TT"
[[ $PRINT == 1 ]] && { echo "$TAG"; exit 0; }
[[ $PUSH == 1 && -z "$REG" ]] && { echo "--push needs --registry or WORLDKIT_REGISTRY"; exit 2; }
# Build on the published parent image when there is one (gen3d on render-<tag>, ai on gen3d-<tag>): the layers
# they share are then the registry's own, uploaded and pulled once, instead of a local rebuild of the parent stage
# with new digests.
BASE=()
read -r PSTAGE PTAG <<< "$(python3 "$REPO/docker/tag.py" "$TARGET" --parent)"
if [[ -n "${PSTAGE:-}" && -n "$REG" ]]; then
  if docker manifest inspect "$REG/worldkit-env:$PTAG" >/dev/null 2>&1; then
    BASE=(--build-context "$PSTAGE=docker-image://$REG/worldkit-env:$PTAG")
    echo "== on the published $PSTAGE: $REG/worldkit-env:$PTAG"
  elif [[ "$PSTAGE" =~ ^(render|gen3d|ai)$ ]]; then
    echo "== $PSTAGE $PTAG is not published: built here too (docker/build.sh $PSTAGE --registry $REG --push first to share it)"
  fi
fi
echo "== building $TAG"
docker buildx build --load -f docker/Dockerfile --target "$TARGET" "${BASE[@]}" -t "$TAG" -t "$NAME:$TARGET-latest" .
GPUS=()
nvidia-smi -L >/dev/null 2>&1 && GPUS=(--gpus all)
docker run --rm "${GPUS[@]}" -v "$REPO/docker/smoke.sh:/smoke.sh:ro" "$TAG" bash /smoke.sh "$TARGET"
if [[ $PUSH == 1 ]]; then
  docker push "$TAG"
  docker push "$NAME:$TARGET-latest"
fi
echo "image: $TAG"
