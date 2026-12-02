#!/usr/bin/env bash
# Keep a cloud workspace under a file-count limit (Lightning Studios: jobs start slowly, or not at all, above
# 100,000 files). The tool setups create most files: Python environments (torch alone is ~20,000 files per env)
# and download caches. Nothing here deletes a model, a tool or a result.
#
#   bash scripts/studio_files.sh report               files per folder, and the total against the limit
#   bash scripts/studio_files.sh clean                safe caches only: pip / conda package caches, __pycache__
#   bash scripts/studio_files.sh fit [--keep a,b]     clean, then park environments (least needed for rendering
#                                                     first) until the total is under the limit
#   bash scripts/studio_files.sh park NAME...         one Python environment -> one archive file (reversible)
#   bash scripts/studio_files.sh unpark NAME...|--all restore it exactly where it was (same absolute paths)
#   bash scripts/studio_files.sh parked               what is parked
#
# NAME: a tool env (tools/NAME/PYTHON, tools/NAME/.venv) or a conda env (NAME, wk-NAME). A parked env's tool fails
# with "parked: unpark NAME" instead of running. Renders need none of them; the realism pass needs ComfyUI, the
# AI 3D tasks gen3d. The conda installation outside the workspace counts too (Lightning jobs copy it:
# /home/zeus/miniconda3; WORLDKIT_COUNT_ALSO=dir1:dir2 overrides). Env: WORLDKIT_FILE_LIMIT (95000), WORLDKIT_STUDIO_ROOT (the folder the limit counts:
# /teamspace/studios/this_studio when it exists, else $HOME), WORLDKIT_PARKED (<root>/.worldkit_parked).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
ROOT="${WORLDKIT_STUDIO_ROOT:-$([ -d /teamspace/studios/this_studio ] && echo /teamspace/studios/this_studio || echo "$HOME")}"
LIMIT="${WORLDKIT_FILE_LIMIT:-95000}"
PARKED="${WORLDKIT_PARKED:-$ROOT/.worldkit_parked}"
# least needed for rendering first: video mocap, text-to-motion, AI foley, auto-rig, face capture, realism, AI 3D
ORDER=(gvhmr kimodo MMAudio unirig mediapipe ComfyUI gen3d)

count() { find "$1" -xdev -type f 2>/dev/null | wc -l; }

conda_bin() {
  local c
  for c in "${CONDA_EXE:-}" "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$TOOLS/miniforge/bin/conda" \
           "$(command -v conda 2>/dev/null)"; do
    [[ -n "$c" && -x "$c" ]] && { echo "$c"; return 0; }
  done
  return 1
}

# folders counted besides ROOT: the conda installation when it lives outside ROOT (Lightning: /home/zeus/miniconda3,
# which jobs copy with the Studio, so its envs count against the limit). WORLDKIT_COUNT_ALSO=dir1:dir2 overrides.
ALSO=()
if [[ -n "${WORLDKIT_COUNT_ALSO+x}" ]]; then
  IFS=: read -ra ALSO <<< "$WORLDKIT_COUNT_ALSO"
elif _c="$(conda_bin)"; then
  _b="$(cd "$(dirname "$(dirname "$_c")")" && pwd -P)"
  [[ "$_b" == "$(cd "$ROOT" && pwd -P)"/* ]] || ALSO=("$_b")
fi

total() { local t n r; t=$(count "$ROOT"); for r in "${ALSO[@]}"; do [[ -d "$r" ]] && t=$((t + $(count "$r"))); done; echo "$t"; }

in_roots() {          # is folder $1 inside a counted folder?
  local r real; real="$(cd "$1" 2>/dev/null && pwd -P)" || return 1
  for r in "$ROOT" "${ALSO[@]}"; do [[ -d "$r" && "$real" == "$(cd "$r" && pwd -P)"/* ]] && return 0; done
  return 1
}

# a real, parkable Python environment: a venv (pyvenv.cfg) or a conda env (conda-meta) that is not a system
# folder nor a conda base install (its envs/ would go with it)
is_env() {
  local d="$1"
  [[ -n "$d" && -d "$d" && ! -L "$d" ]] || return 1
  local real slashes
  real="$(cd "$d" && pwd -P)"
  slashes="${real//[^\/]/}"
  (( ${#slashes} >= 3 )) || return 1                                # /, /usr, /opt/conda...: never a tool's env
  case "$real" in /usr/*|/bin/*|/lib*|/etc/*|/var/*) return 1;; esac
  [[ "$real" == "$(cd "$ROOT" && pwd -P)" || "$real" == "$(cd "$HOME" && pwd -P)" ]] && return 1
  [[ -d "$d/envs" && -d "$d/pkgs" ]] && return 1                    # a conda base installation
  [[ -f "$d/pyvenv.cfg" || -d "$d/conda-meta" ]]
}

# the folder of env NAME (the prefix of its interpreter), or nothing when it is not a proper env of its own
env_dir() {
  local n="$1" p d c
  [[ -d "$TOOLS/$n/.venv" ]] && is_env "$TOOLS/$n/.venv" && { echo "$TOOLS/$n/.venv"; return 0; }
  if [[ -s "$TOOLS/$n/PYTHON" ]]; then
    p="$(head -1 "$TOOLS/$n/PYTHON")"
    if [[ "$p" == /* ]]; then
      d="$(dirname "$(dirname "$p")")"
      is_env "$d" && { echo "$d"; return 0; }
    fi
  fi
  if c="$(conda_bin)"; then
    d="$("$c" env list 2>/dev/null | awk -v a="$1" -v b="wk-$1" '($1 == a || $1 == b) && NF > 1 { print $NF; exit }')"
    is_env "$d" && { echo "$d"; return 0; }
  fi
  return 0
}

report() {
  local total d n r
  total=$(total)
  echo "== $total files counted (limit $LIMIT)"
  printf "%8d  %s\n" "$(count "$ROOT")" "$ROOT"
  for r in "${ALSO[@]}"; do [[ -d "$r" ]] && printf "%8d  %s\n" "$(count "$r")" "$r"; done
  echo "-- largest folders"
  { for d in "$ROOT"/* "$ROOT"/.[!.]* "$TOOLS"/* "$ROOT"/.cache/*; do
      [[ -d "$d" && ! -L "$d" ]] || continue
      printf "%8d  %s\n" "$(count "$d")" "${d#"$ROOT"/}"
    done; } | sort -rn | awk '!seen[$2]++' | head -25
  echo "-- Python environments"
  for n in "${ORDER[@]}"; do
    d="$(env_dir "$n")"
    if [[ -n "$d" && -d "$d" ]]; then
      printf "%8d  %-10s %s%s\n" "$(count "$d")" "$n" "$d" "$(in_roots "$d" || echo "  (not counted)")"
    elif [[ -f "$PARKED/$n.tar" || -f "$PARKED/$n.tar.zst" || -f "$PARKED/$n.tar.gz" ]]; then
      printf "%8s  %-10s parked\n" "-" "$n"
    fi
  done
  (( total <= LIMIT )) && echo "under the limit" || echo "over the limit by $((total - LIMIT)): bash scripts/studio_files.sh fit"
}

clean() {
  local before c d
  before=$(total)
  echo "== clean (caches only)"
  if c="$(conda_bin)"; then "$c" clean -a -y -q >/dev/null 2>&1 && echo "  conda package cache emptied"; fi
  command -v pip >/dev/null && pip cache purge >/dev/null 2>&1
  for d in "$ROOT/.cache/pip" "$HOME/.cache/pip" "$ROOT/.cache/uv" "$HOME/.cache/uv" "$ROOT/.npm/_cacache"; do
    [[ -d "$d" ]] && rm -rf "${d:?}" && echo "  removed ${d}"
  done
  # bytecode caches: Python rebuilds them on the next import
  find "$ROOT" -xdev -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
  for n in "${ORDER[@]}"; do
    d="$(env_dir "$n")"
    [[ -n "$d" && -d "$d" && "$d" != "$ROOT"/* ]] && find "$d" -xdev -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
  done
  echo "  $before -> $(total) files"
}

park_one() {
  local n="$1" d size free arch comp
  d="$(env_dir "$n")"
  [[ -n "$d" ]] && is_env "$d" || { echo "  $n: no environment of its own here (left alone)"; return 1; }
  mkdir -p "$PARKED"
  size=$(du -sk "$d" | cut -f1); free=$(df -Pk "$PARKED" | awk 'NR == 2 { print $4 }')
  (( free > size + 1048576 )) || { echo "  $n: not enough disk to park it (needs $((size / 1048576 + 1)) GB free)"; return 1; }
  if command -v zstd >/dev/null; then arch="$PARKED/$n.tar.zst"; comp=(-I "zstd -T0 -3");
  else arch="$PARKED/$n.tar.gz"; comp=(-z); fi
  echo "  parking $n ($(count "$d") files, $((size / 1024)) MB) ..."
  # exit 1 = "file changed as we read it": network filesystems report it for idle folders (timestamps). The archive
  # is kept only when it lists exactly the env's entries; exit 2 (a real error) never.
  local rc=0 want got
  tar "${comp[@]}" -cf "$arch.part" --warning=no-file-changed -C "$(dirname "$d")" "$(basename "$d")" || rc=$?
  if (( rc == 1 )); then
    want=$(find "$d" | wc -l); got=$(tar "${comp[@]}" -tf "$arch.part" 2>/dev/null | wc -l)
    (( want == got )) && rc=0 || echo "  $n: $got of $want entries archived"
  fi
  if (( rc == 0 )) && mv "$arch.part" "$arch"; then
    echo "$d" > "$PARKED/$n.path"
    rm -rf "${d:?}"
    echo "  $n parked -> $arch"
  else
    rm -f "$arch.part"; echo "  $n: archive failed, left in place"; return 1
  fi
}

unpark_one() {
  local n="$1" arch d comp
  arch="$(ls "$PARKED/$n".tar* 2>/dev/null | grep -v '\.part$' | head -1)"
  [[ -n "$arch" && -s "$PARKED/$n.path" ]] || { echo "  $n: not parked"; return 1; }
  d="$(cat "$PARKED/$n.path")"
  [[ -e "$d" ]] && { echo "  $n: $d already exists: left as is"; return 1; }
  case "$arch" in *.zst) comp=(-I zstd);; *) comp=(-z);; esac
  mkdir -p "$(dirname "$d")"
  tar "${comp[@]}" -xf "$arch" -C "$(dirname "$d")" && rm -f "$arch" "$PARKED/$n.path" && echo "  $n restored -> $d"
}

cmd="${1:-report}"; shift || true
case "$cmd" in
  report) report;;
  clean) clean; report;;
  park) for n in "$@"; do park_one "$n"; done; report;;
  unpark)
    if [[ "${1:-}" == --all ]]; then set -- $(ls "$PARKED" 2>/dev/null | sed -n 's/\.path$//p'); fi
    for n in "$@"; do unpark_one "$n"; done;;
  parked) ls "$PARKED" 2>/dev/null | sed -n 's/\.path$//p' | while read -r n; do echo "  $n -> $(cat "$PARKED/$n.path")"; done;;
  fit)
    KEEP=""
    [[ "${1:-}" == --keep ]] && KEEP=",${2:-},"
    clean
    for n in "${ORDER[@]}"; do
      (( $(total) <= LIMIT )) && break
      [[ "$KEEP" == *",$n,"* ]] && continue
      d="$(env_dir "$n")"
      [[ -n "$d" && -d "$d" ]] && in_roots "$d" && park_one "$n"
    done
    report
    [[ -d "$PARKED" ]] && echo "restore later with: bash scripts/studio_files.sh unpark NAME (or --all)";;
  -h|--help) sed -n 2,19p "$0";;
  *) echo "unknown command $cmd (report, clean, fit, park, unpark, parked)"; exit 2;;
esac
