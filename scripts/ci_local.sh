#!/usr/bin/env bash
# Run the CI tests job here, as GitHub runs it: a clean venv from requirements-ci.txt, no Blender (BLENDER unset,
# a bare HOME so the reels' Blender is not found), the same pytest command. Run it before pushing to main.
#   scripts/ci_local.sh [pytest args]      (venv kept in ${WORLDKIT_CI_VENV:-~/.cache/worldkit/ci-venv})
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${WORLDKIT_CI_VENV:-$HOME/.cache/worldkit/ci-venv}"
PY="${WORLDKIT_CI_PYTHON:-python3.11}"
command -v "$PY" >/dev/null || PY=python3
if [ ! -x "$VENV/bin/python" ] || [ "$REPO/requirements-ci.txt" -nt "$VENV/.stamp" ]; then
  "$PY" -m venv "$VENV"
  "$VENV/bin/pip" install -q -r "$REPO/requirements-ci.txt"
  touch "$VENV/.stamp"
fi
HOME_CI="$(mktemp -d)"
trap 'rm -rf "$HOME_CI"' EXIT
cd "$REPO"
env -u BLENDER -u WORLDKIT_TOOLS HOME="$HOME_CI" PATH="$VENV/bin:/usr/bin:/bin" \
  python -m pytest -q -rfE --tb=short -p no:cacheprovider "${@:-tests}"
