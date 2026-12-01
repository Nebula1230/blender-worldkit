#!/usr/bin/env bash
# Run from a small "launcher" workspace on the tools and models installed in another one (Lightning: jobs submitted
# from a Studio with > 100,000 files start slowly; submit them from a new Studio that references the old one).
#
#   bash /teamspace/studios/OLD/blender-worldkit/scripts/studio_link.sh /teamspace/studios/OLD [--copy a,b] [--skip a,b]
#
# Every top-level entry of OLD (blender-worldkit, tools, conda, caches, .config/...) becomes a symlink at the same
# name in this workspace, so the absolute paths the setups recorded (/teamspace/studios/this_studio/...) resolve
# into OLD's files. Entries this workspace already has are kept; inside .config and .cache the missing sub-folders
# are linked one by one (the new workspace's own settings stay). --copy makes real copies of folders a run writes
# into (a video's project folder: builds and AI tasks write there): other workspaces may be read-only. --skip leaves
# entries out (default: out, the render outputs, which stay in this workspace; e.g. --skip out,reels to unpack a
# fresh bundle here instead). Re-runnable; `studio_link.sh --unlink` removes the links it made.
set -euo pipefail
SRC="${1:?usage: studio_link.sh /teamspace/studios/OLD [--copy a,b] [--skip a,b] | --unlink}"; shift || true
DST="${WORLDKIT_STUDIO_ROOT:-$([ -d /teamspace/studios/this_studio ] && echo /teamspace/studios/this_studio || echo "$HOME")}"
COPY=""; SKIP="out"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --copy) COPY="${2:-}"; shift 2;;
    --skip) SKIP="${2:-}"; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
[[ "$SRC" == --unlink ]] && { find "$DST" -maxdepth 2 -type l -lname '/teamspace/studios/*' -print -delete; exit 0; }
SRC="$(cd "$SRC" && pwd -P)"
[[ "$SRC" != "$(cd "$DST" && pwd -P)" ]] || { echo "studio_link: $SRC is this workspace"; exit 2; }

link_dir() {          # link each entry of $1 missing in $2
  local from="$1" to="$2" e name
  mkdir -p "$to"
  for e in "$from"/* "$from"/.[!.]*; do
    [[ -e "$e" || -L "$e" ]] || continue
    name="$(basename "$e")"
    case "$name" in .worldkit_parked|.lightning*|.ipython|.jupyter|.bash_history|.vscode*|lost+found) continue;; esac
    [[ "$from" == "$SRC" && ",$SKIP," == *",$name,"* ]] && continue
    if [[ ",$COPY," == *",$name,"* && "$from" == "$SRC" ]]; then
      if [[ -L "$to/$name" ]]; then rm "$to/$name"; fi
      echo "  copy  $name"; cp -a --no-clobber "$e" "$to/" ; continue
    fi
    if [[ -e "$to/$name" || -L "$to/$name" ]]; then
      if [[ -d "$e" && ! -L "$to/$name" && ( "$name" == .config || "$name" == .cache || "$name" == .local ) ]]; then
        link_dir "$e" "$to/$name"
      fi
      continue
    fi
    ln -s "$e" "$to/$name" && echo "  link  ${to#"$DST"}/$name"
  done
}
echo "== $DST -> $SRC"
link_dir "$SRC" "$DST"
echo "done: run as usual with /teamspace/studios/this_studio paths; outputs stay here (WORLDKIT_OUT_ROOT)."
