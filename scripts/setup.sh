#!/usr/bin/env bash
# blender-worldkit setup: Blender extensions, MPFB asset packs, CMU mocap clips, post tools.
#
#   scripts/setup.sh [--blender /path/to/blender] [--download-blender] [--no-blenderkit]
#                    [--no-post] [--clips "07_01 08_01 ..."]
#
# Idempotent: re-running skips what is already there. Linux x86_64. Needs curl, unzip, tar.
# Disk: ~0.5 GB (asset packs 400 MB, RIFE model 25 MB, ffmpeg 80 MB, clips ~40 MB).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${WORLDKIT_DATA:-$REPO/data}"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
DL="$TOOLS/downloads"
BLENDER="${BLENDER:-}"
WANT_BK=1; WANT_POST=1; DOWNLOAD_BLENDER=0
CLIPS="07_01 08_01 16_15 02_01 17_08 26_10 02_06 13_23 18_03 18_08 19_08 13_27 13_04 15_04"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --blender) BLENDER="$2"; shift 2;;
    --download-blender) DOWNLOAD_BLENDER=1; shift;;
    --no-blenderkit) WANT_BK=0; shift;;
    --no-post) WANT_POST=0; shift;;
    --clips) CLIPS="$2"; shift 2;;
    -h|--help) sed -n 2,9p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done

# Pinned versions (verified together on Blender 4.5.17 LTS, 2026-11-30)
BLENDER_URL="https://download.blender.org/release/Blender4.5/blender-4.5.17-linux-x64.tar.xz"
MPFB_URL="https://extensions.blender.org/download/sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip"
SHAKIFY_URL="https://extensions.blender.org/download/sha256:40bb62e0960b301fe8c7b1de11ec959b8ce6c55ce03ed720c5c3b21c0c764e36/add-on-camera-shakify-v0.5.1.zip"
OPENSCATTER_URL="https://github.com/GitMay3D/OpenScatter/releases/download/v1.0.6_4.5%2B/openscatter_1.0.6_b4.5%2B.zip"
BLENDERKIT_URL="https://github.com/BlenderKit/Blendkit/releases/download/v3.21.8.261126/blenderkit-v3.21.8.261126.zip"
MH_SYSTEM_URL="https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
MH_SKINS_URL="https://files.makehumancommunity.org/asset_packs/skins01/skins01_cc0.zip"
RIFE_URL="https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip"
FFMPEG_URL="https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
CMU_RAW="https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master"

say() { printf '\n== %s\n' "$*"; }
fetch() { # url dest
  [[ -s "$2" ]] && { echo "have $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"; echo "get  $(basename "$2")"
  curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

mkdir -p "$DL" "$DATA"

# ---------------------------------------------------------------- Blender
if [[ -z "$BLENDER" ]]; then
  if [[ $DOWNLOAD_BLENDER == 1 ]]; then
    say "Blender 4.5.17 LTS"
    fetch "$BLENDER_URL" "$DL/blender.tar.xz"
    [[ -x "$TOOLS/blender/blender" ]] || { mkdir -p "$TOOLS/blender"; tar -xJf "$DL/blender.tar.xz" -C "$TOOLS/blender" --strip-components=1; }
    BLENDER="$TOOLS/blender/blender"
  else
    BLENDER="$(command -v blender || true)"
  fi
fi
[[ -x "$BLENDER" ]] || { echo "Blender not found: pass --blender PATH or --download-blender"; exit 1; }
"$BLENDER" --version | head -1

# ---------------------------------------------------------------- extensions
say "Blender extensions (installed into the local 'user_default' repo)"
install_ext() { # name url
  local z="$DL/$1.zip"; fetch "$2" "$z"
  "$BLENDER" -b --factory-startup -c extension install-file -r user_default -e "$z" >/dev/null 2>&1 \
    && echo "ok   $1" || echo "WARN $1 install returned non-zero (often already installed)"
}
install_ext mpfb "$MPFB_URL"
install_ext openscatter "$OPENSCATTER_URL"
install_ext camera_shakify "$SHAKIFY_URL"
[[ $WANT_BK == 1 ]] && install_ext blenderkit "$BLENDERKIT_URL"

# ---------------------------------------------------------------- MPFB asset packs
say "MakeHuman asset packs (CC0) into MPFB's user data dir"
MPFB_DATA="$("$BLENDER" -b --factory-startup --python-expr \
  "import addon_utils, bpy; addon_utils.enable('bl_ext.user_default.mpfb'); print('MPFBDATA=' + bpy.utils.extension_path_user('bl_ext.user_default.mpfb', path='data', create=True))" \
  2>/dev/null | sed -n 's/^MPFBDATA=//p' | tail -1)"
[[ -n "$MPFB_DATA" ]] || { echo "could not resolve MPFB data dir (is MPFB installed?)"; exit 1; }
echo "MPFB data: $MPFB_DATA"
fetch "$MH_SYSTEM_URL" "$DL/makehuman_system_assets_cc0.zip"
fetch "$MH_SKINS_URL" "$DL/skins01_cc0.zip"
[[ -d "$MPFB_DATA/clothes" ]] || unzip -qo "$DL/makehuman_system_assets_cc0.zip" -d "$MPFB_DATA"
[[ -d "$MPFB_DATA/skins/young_african_male" ]] || unzip -qo "$DL/skins01_cc0.zip" -d "$MPFB_DATA"
ls "$MPFB_DATA"

# ---------------------------------------------------------------- CMU mocap
say "CMU mocap clips (BVH, cgspeed MotionBuilder-friendly release)"
CMU="${WORLDKIT_CMU:-$DATA/mocap/cmu}"
fetch "$CMU_RAW/cmu-mocap-index-text.txt" "$CMU/index.txt"
fetch "$CMU_RAW/READMEFIRST.txt" "$CMU/READMEFIRST.txt"
for c in $CLIPS; do
  s=$(printf "%03d" $((10#${c%_*})))
  fetch "$CMU_RAW/data/$s/$c.bvh" "$CMU/$c.bvh"
done

# ---------------------------------------------------------------- post tools
if [[ $WANT_POST == 1 ]]; then
  say "Post tools: RIFE v4.6 (ncnn-vulkan) + static ffmpeg"
  if [[ ! -x "$TOOLS/rife/rife-ncnn-vulkan" ]]; then
    fetch "$RIFE_URL" "$DL/rife.zip"
    tmp="$(mktemp -d)"
    unzip -qo "$DL/rife.zip" 'rife-ncnn-vulkan-20221029-ubuntu/rife-ncnn-vulkan' \
      'rife-ncnn-vulkan-20221029-ubuntu/rife-v4.6/*' 'rife-ncnn-vulkan-20221029-ubuntu/LICENSE' -d "$tmp"
    rm -rf "$TOOLS/rife"; mv "$tmp/rife-ncnn-vulkan-20221029-ubuntu" "$TOOLS/rife"; rm -rf "$tmp"
    chmod +x "$TOOLS/rife/rife-ncnn-vulkan"; rm -f "$DL/rife.zip"   # 411 MB zip, we keep 25 MB
  fi
  if [[ ! -x "$TOOLS/ffmpeg/ffmpeg" ]]; then
    fetch "$FFMPEG_URL" "$DL/ffmpeg.tar.xz"
    mkdir -p "$TOOLS/ffmpeg"; tar -xJf "$DL/ffmpeg.tar.xz" -C "$TOOLS/ffmpeg" --strip-components=1
    rm -f "$DL/ffmpeg.tar.xz"
  fi
  "$TOOLS/ffmpeg/ffmpeg" -version | head -1
fi

say "Done"
cat <<EOF
Blender : $BLENDER
Data    : $DATA
Tools   : $TOOLS
Next    : $BLENDER -b --python $REPO/worldkit/examples/yard.py -- /tmp/yard preview 1 9
EOF
