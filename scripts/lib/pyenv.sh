# Python environments for the tool setups (sourced: `source "$REPO/scripts/lib/pyenv.sh"`). Works on any Linux cloud.
#
#   make_env NAME PYVER [PIP_ARGS...]   an isolated env for tools/NAME; PYVER "3.11" or a range "3.10-3.12".
#       1. a venv in tools/NAME/.venv from a matching python3 / python3.X on PATH;
#       2. if no matching Python, or venv creation is refused or broken (some clouds forbid venvs: Lightning Studios
#          allow one default env), or WORLDKIT_ENV=conda: a conda env "wk-name" from conda-forge only
#          (--override-channels: no Anaconda terms of service), Miniforge installed when no conda exists.
#       WORLDKIT_ENV=venv forbids the conda fallback. The interpreter is recorded in tools/NAME/PYTHON, PIP_ARGS are
#       pip-installed, $WK_PY is the interpreter and WK_ENV_FRESH=1 means "install the rest, then env_done NAME".
#       An env already marked done (or an old tools/NAME/.venv) is reused as is: WK_ENV_FRESH=0, nothing installed.
#   env_python NAME [LEGACY...]   the interpreter: tools/NAME/PYTHON, else tools/NAME/.venv/bin/python, else LEGACY
#                                 paths (relative to tools/). Same rule as worldkit/toolenv.py for Python runners.
#   env_pip NAME ARGS...          pip install into it;   env_done NAME   mark it complete
#   wk_conda_init                 find conda (or install Miniforge), load `conda activate`; $WK_CONDA
#   wk_conda_create ENV PYVER [CONDA_PKGS...]   named conda env from conda-forge only (kept if it exists)
#   wk_conda_prefix ENV           its prefix
#   env_fix_libs ENV MODULE       system libraries a pip wheel needs but the machine lacks (libusb for open3d, ...):
#                                 installed from conda-forge into ENV and put on LD_LIBRARY_PATH when ENV is activated
WK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WK_TOOLS="${WORLDKIT_TOOLS:-$WK_REPO/tools}"

_wk_pyver() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }

# "3.10-3.12" -> 3.12 3.11 3.10 (newest first)
_wk_versions() {
  local lo="${1%-*}" hi="${1#*-}" m
  for (( m=${hi#*.}; m>=${lo#*.}; m-- )); do echo "${hi%%.*}.$m"; done
}

# a Python on PATH inside the range: $PYTHON, python3, then python3.X newest first
_wk_find_python() {
  local vs v c p
  vs=" $(_wk_versions "$1" | tr '\n' ' ')"
  for c in ${PYTHON:-} python3 $(_wk_versions "$1" | sed 's/^/python/'); do
    p="$(command -v "$c" 2>/dev/null)" || continue
    v="$(_wk_pyver "$p")"
    [[ -n "$v" && "$vs" == *" $v "* ]] && { echo "$p"; return 0; }
  done
  return 1
}

# python -m venv, then prove the venv works (a cloud may refuse it with only a message, or lack ensurepip)
_wk_try_venv() {
  local py="$1" dir="$2" log
  log="$(mktemp)"
  if [[ -x "$dir/bin/python" ]] && "$dir/bin/python" -m pip --version >/dev/null 2>&1; then rm -f "$log"; return 0; fi
  rm -rf "$dir"; mkdir -p "$(dirname "$dir")"
  if "$py" -m venv "$dir" >"$log" 2>&1 && "$dir/bin/python" -m pip --version >/dev/null 2>&1; then rm -f "$log"; return 0; fi
  echo "  venv not possible here: $(grep -v '^\s*$' "$log" | tail -1)"
  rm -rf "$dir" "$log"
  return 1
}

wk_conda_init() {
  [[ -n "${WK_CONDA:-}" && -x "$WK_CONDA" ]] && return 0
  local b="" d
  command -v conda >/dev/null 2>&1 && b="$(conda info --base 2>/dev/null)"
  if [[ -z "$b" ]]; then
    for d in "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" "${WORLDKIT_CONDA:-}" "$HOME/miniforge3" \
             "$HOME/miniconda3" "$HOME/anaconda3" "$WK_TOOLS/miniforge" "$WK_TOOLS/miniconda"; do
      [[ -n "$d" && -x "$d/bin/conda" ]] && { b="$d"; break; }
    done
  fi
  if [[ -z "$b" ]]; then
    # Miniforge: conda with conda-forge as its channel (no Anaconda terms of service to accept)
    b="${WORLDKIT_CONDA:-$HOME/miniforge3}"
    echo "  installing Miniforge in $b (no conda found)"
    d="$(mktemp -d)"
    curl -fsSL --retry 3 -o "$d/miniforge.sh" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh" \
      && bash "$d/miniforge.sh" -b -p "$b" >/dev/null || { rm -rf "$d"; echo "  Miniforge install failed"; return 1; }
    rm -rf "$d"
  fi
  WK_CONDA="$b/bin/conda"
  local had_u=0; [[ $- == *u* ]] && had_u=1; set +u     # conda's shell functions are not `set -u` clean
  # shellcheck disable=SC1091
  source "$b/etc/profile.d/conda.sh"
  (( had_u )) && set -u
  return 0
}

wk_conda_prefix() {
  wk_conda_init || return 1
  "$WK_CONDA" env list 2>/dev/null | awk -v n="$1" '$1 == n { print $NF; f = 1 } END { exit !f }'
}

wk_conda_create() {
  local env="$1" ver="${2#*-}"; shift 2
  _wk_parked "$env" && { echo "!! $env is parked: bash scripts/studio_files.sh unpark $env (then re-run)"; return 1; }
  wk_conda_init || return 1
  wk_conda_prefix "$env" >/dev/null && return 0
  echo "  conda env $env (python $ver, conda-forge only)"
  "$WK_CONDA" create -y -q -n "$env" --override-channels -c conda-forge "python=$ver" pip "$@" >/dev/null
}

env_python() {
  local name="$1" p l; shift
  if [[ -s "$WK_TOOLS/$name/PYTHON" ]]; then
    p="$(head -1 "$WK_TOOLS/$name/PYTHON")"
    [[ -x "$p" ]] && { echo "$p"; return 0; }
  fi
  for l in "$name/.venv/bin/python" "$@"; do
    [[ "$l" == /* ]] || l="$WK_TOOLS/$l"
    [[ -x "$l" ]] && { echo "$l"; return 0; }
  done
  _wk_parked "$name" && echo "  $name is parked: bash scripts/studio_files.sh unpark $name" >&2
  return 1
}

# env NAME archived by scripts/studio_files.sh park (file-count limit): restore it, never reinstall it
_wk_parked() {
  local root; root="$([ -d /teamspace/studios/this_studio ] && echo /teamspace/studios/this_studio || echo "$HOME")"
  [[ -f "${WORLDKIT_PARKED:-${WORLDKIT_STUDIO_ROOT:-$root}/.worldkit_parked}/$1.path" ]]
}

env_pip() { local py; py="$(env_python "$1")" || { echo "env_pip: no env $1"; return 1; }; shift; "$py" -m pip install -q "$@"; }

env_done() { mkdir -p "$WK_TOOLS/$1" && touch "$WK_TOOLS/$1/.wk_env_done"; }

make_env() {
  local name="$1" ver="$2"; shift 2
  local dir="$WK_TOOLS/$name/.venv" mode="${WORLDKIT_ENV:-auto}" base cenv
  WK_PY=""; WK_ENV_FRESH=0
  _wk_parked "$name" && { echo "!! $name is parked: bash scripts/studio_files.sh unpark $name (then re-run)"; return 1; }
  if WK_PY="$(env_python "$name")" && { [[ -f "$WK_TOOLS/$name/.wk_env_done" ]] || [[ ! -s "$WK_TOOLS/$name/PYTHON" ]]; }; then
    [[ -s "$WK_TOOLS/$name/PYTHON" ]] || echo "$WK_PY" > "$WK_TOOLS/$name/PYTHON"   # an env from before PYTHON files
    echo "  env $name: $WK_PY"
    return 0
  fi
  WK_PY=""; WK_ENV_FRESH=1
  if [[ "$mode" != conda ]]; then
    if base="$(_wk_find_python "$ver")"; then
      _wk_try_venv "$base" "$dir" && WK_PY="$dir/bin/python"
    else
      echo "  no Python $ver on PATH for a venv (python3 is $(_wk_pyver python3 || echo missing))"
    fi
  fi
  if [[ -z "$WK_PY" ]]; then
    [[ "$mode" == venv ]] && { echo "make_env $name: no venv and WORLDKIT_ENV=venv forbids the conda fallback"; return 1; }
    cenv="wk-$(echo "$name" | tr '[:upper:]' '[:lower:]')"
    wk_conda_create "$cenv" "$ver" || { echo "make_env $name: conda env $cenv failed"; return 1; }
    WK_PY="$(wk_conda_prefix "$cenv")/bin/python"
  fi
  mkdir -p "$WK_TOOLS/$name"
  echo "$WK_PY" > "$WK_TOOLS/$name/PYTHON"
  echo "  env $name: $WK_PY (python $(_wk_pyver "$WK_PY"))"
  "$WK_PY" -m pip install -q --upgrade pip || return 1
  (( $# == 0 )) || "$WK_PY" -m pip install -q "$@"
}

# soname -> conda-forge package, for libraries that pip wheels expect from the system
_wk_lib_pkg() {
  case "$1" in
    libusb-1.0.so*) echo libusb;;          libgomp.so*) echo libgomp;;
    libGL.so*) echo libgl;;                libEGL.so*) echo libegl;;          libGLU.so*) echo libglu;;
    libOpenGL.so*) echo libopengl;;        libGLX.so*) echo libglx;;          libxkbcommon.so*) echo libxkbcommon;;
    libX11.so*) echo xorg-libx11;;         libXext.so*) echo xorg-libxext;;   libXrender.so*) echo xorg-libxrender;;
    libXi.so*) echo xorg-libxi;;           libXfixes.so*) echo xorg-libxfixes;; libXxf86vm.so*) echo xorg-libxxf86vm;;
    libSM.so*) echo xorg-libsm;;           libICE.so*) echo xorg-libice;;     libXrandr.so*) echo xorg-libxrandr;;
    libXcursor.so*) echo xorg-libxcursor;; libXinerama.so*) echo xorg-libxinerama;;
    *) return 1;;
  esac
}

# unresolved sonames of every shared object in MODULE's package dir (without importing it)
_wk_missing_libs() {
  local prefix="$1" mod="$2" d
  d="$("$prefix/bin/python" -c "import importlib.util as u, os, sys; s = u.find_spec(sys.argv[1]); print(os.path.dirname(s.origin) if s and s.origin else '')" "$mod" 2>/dev/null || true)"
  [[ -n "$d" ]] || return 0
  # optional framework plug-ins (open3d's *_ops.so for PyTorch / TensorFlow) load those frameworks' own libraries
  # only when used through them: not system libraries, so neither they nor their dependencies are checked
  find "$d" -name '*.so*' -type f ! -name '*_ops.so*' ! -path '*/ml/*' -print0 \
    | LD_LIBRARY_PATH="$prefix/lib/wk-runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" xargs -0 -r ldd 2>/dev/null \
    | awk '/=> not found/ { print $1 }' \
    | grep -Ev '^lib(cuda|nvidia-|nvcuvid|nvoptix)|^lib(torch|c10|tensorflow|Open3D)' | sort -u || true   # driver libs: GPU machine only
}

env_fix_libs() {
  local env="$1" mod="$2" prefix libs pkgs="" l p
  wk_conda_init || return 1
  prefix="$(wk_conda_prefix "$env")" || { echo "env_fix_libs: no conda env $env"; return 1; }
  "$prefix/bin/python" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)" "$mod" \
    || { echo "  $mod: not installed in $env"; return 0; }
  libs="$(_wk_missing_libs "$prefix" "$mod")"
  [[ -z "$libs" ]] && { echo "  $mod: no missing system libraries"; return 0; }
  for l in $libs; do p="$(_wk_lib_pkg "$l")" && [[ " $pkgs " != *" $p "* ]] && pkgs="$pkgs $p"; done
  echo "  $mod needs:" $libs "->" "conda-forge${pkgs:- (no known package)}"
  # shellcheck disable=SC2086
  [[ -n "$pkgs" ]] && "$WK_CONDA" install -y -q -n "$env" --override-channels -c conda-forge $pkgs >/dev/null
  # only the missing libraries go on LD_LIBRARY_PATH (the system's own GL / driver libraries keep priority)
  mkdir -p "$prefix/lib/wk-runtime" "$prefix/etc/conda/activate.d" "$prefix/etc/conda/deactivate.d"
  for l in $libs; do [[ -e "$prefix/lib/$l" ]] && ln -sf "../$l" "$prefix/lib/wk-runtime/$l"; done
  cat > "$prefix/etc/conda/activate.d/worldkit-runtime-libs.sh" <<'EOF'
export WK_SAVED_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/wk-runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
  cat > "$prefix/etc/conda/deactivate.d/worldkit-runtime-libs.sh" <<'EOF'
export LD_LIBRARY_PATH="${WK_SAVED_LD_LIBRARY_PATH:-}"; unset WK_SAVED_LD_LIBRARY_PATH
[ -n "$LD_LIBRARY_PATH" ] || unset LD_LIBRARY_PATH
EOF
  libs="$(_wk_missing_libs "$prefix" "$mod")"
  if [[ -n "$libs" ]]; then
    # the import is the real test: a library only an unused part of the package needs is not a problem
    if LD_LIBRARY_PATH="$prefix/lib/wk-runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$prefix/bin/python" -c "import $mod" >/dev/null 2>&1; then
      echo "  $mod: imports fine (unresolved but unused by the import:" $libs ")"; return 0
    fi
    echo "!! $mod in conda env $env still misses:" $libs "(install them as system packages)"; return 0
  fi
  echo "  $mod: libraries resolved (LD_LIBRARY_PATH set when $env is activated)"
}
