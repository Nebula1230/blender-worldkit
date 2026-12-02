#!/usr/bin/env bash
# Test what is COMMITTED, as CI will: a clean checkout of HEAD in a temp folder, then pytest there. Catches files
# that were changed or created locally but left out of the commit (the tests pass in the working tree, fail in CI).
#   bash scripts/check_committed.sh [PYTHON]      # PYTHON: an interpreter like CI's (pyyaml + pytest, no numpy)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${1:-python3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git -C "$REPO" worktree add -q --detach "$TMP/wt" HEAD
trap 'git -C "$REPO" worktree remove --force "$TMP/wt" >/dev/null 2>&1; rm -rf "$TMP"' EXIT
untracked=$(git -C "$REPO" ls-files --others --exclude-standard -- '*.py' '*.sh' | head -20)
[ -n "$untracked" ] && echo "note: untracked source files (not in the commit): $untracked"
cd "$TMP/wt" && "$PY" -m pytest -q tests 2>&1 | tail -3
