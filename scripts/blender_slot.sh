#!/bin/bash
# Run a command (usually a headless Blender build) in one of N machine-wide slots, so a laptop never runs more
# than N heavy Blender processes at once. Slot 1 uses the historic lock file, so plain
#   flock ~/.cache/worldkit-blender.lock ...
# callers share slot 1 with this script.
#   scripts/blender_slot.sh <command...>            WORLDKIT_SLOTS=2 (default) WORLDKIT_SLOT_MEM=7G (systemd cap)
# Example:
#   scripts/blender_slot.sh blender -b --python-exit-code 1 --python worldkit/render.py -- build scene.py out gpu_preview
set -u
N="${WORLDKIT_SLOTS:-2}"
MEM="${WORLDKIT_SLOT_MEM:-7G}"
DIR="${XDG_CACHE_HOME:-$HOME/.cache}"
mkdir -p "$DIR"
lockfile() { [ "$1" = 1 ] && echo "$DIR/worldkit-blender.lock" || echo "$DIR/worldkit-blender.lock$1"; }
run() {
  if command -v systemd-run >/dev/null 2>&1; then
    systemd-run --user --scope -q -p MemoryMax="$MEM" "$@"
  else
    "$@"
  fi
}
while true; do
  for i in $(seq 1 "$N"); do
    exec {fd}>"$(lockfile "$i")"
    if flock -n "$fd"; then
      run "$@"
      rc=$?
      flock -u "$fd"
      exit $rc
    fi
    exec {fd}>&-
  done
  sleep 3
done
