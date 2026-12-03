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
echo "== building $TAG"
docker build -f docker/Dockerfile --target "$TARGET" -t "$TAG" -t "$NAME:$TARGET-latest" .
docker run --rm "$TAG" bash -c 'blender --version | head -1; ls "$WORLDKIT_TOOLS"; du -sh "$WORLDKIT_TOOLS" "$WORLDKIT_DATA"'
if [[ $PUSH == 1 ]]; then
  docker push "$TAG"
  docker push "$NAME:$TARGET-latest"
fi
echo "image: $TAG"
