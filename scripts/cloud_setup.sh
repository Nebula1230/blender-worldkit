#!/usr/bin/env bash
# Tools for cloud runs (scripts/cloud.py): rclone (object storage) everywhere, the Vast.ai CLI where runs are launched.
#
#   bash scripts/cloud_setup.sh                # the launching machine (laptop): rclone + the vastai CLI env
#   bash scripts/cloud_setup.sh --rclone-only  # a GPU machine / the container image (gpu_cloud_setup.sh runs this)
#
# Pinned versions, checked against the publisher's checksums; re-running skips what is there.
# rclone -> $WORLDKIT_TOOLS/rclone/rclone; vastai -> env "vastai" (scripts/lib/pyenv.sh: tools/vastai/PYTHON).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
RCLONE_VERSION="v1.76.0"
VASTAI_PIN="vastai==1.12.0"
VAST=1
for a in "$@"; do
  case "$a" in
    --rclone-only) VAST=0;;
    -h|--help) sed -n 2,8p "$0"; exit 0;;
    *) echo "unknown option $a"; exit 2;;
  esac
done
say() { printf '\n== %s\n' "$*"; }

say "rclone $RCLONE_VERSION"
RC="$TOOLS/rclone/rclone"
if [[ -x "$RC" ]] && "$RC" version 2>/dev/null | head -1 | grep -q "rclone $RCLONE_VERSION\$"; then
  echo "have $("$RC" version | head -1)"
else
  case "$(uname -m)" in x86_64|amd64) ARCH=amd64;; aarch64|arm64) ARCH=arm64;; *) echo "unsupported CPU $(uname -m)"; exit 1;; esac
  ZIP="rclone-$RCLONE_VERSION-linux-$ARCH.zip"
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  curl -fsSL --retry 3 -o "$tmp/$ZIP" "https://downloads.rclone.org/$RCLONE_VERSION/$ZIP"
  curl -fsSL --retry 3 -o "$tmp/SHA256SUMS" "https://downloads.rclone.org/$RCLONE_VERSION/SHA256SUMS"
  want="$(grep " $ZIP\$" "$tmp/SHA256SUMS" | awk '{print $1}')"
  have="$(sha256sum "$tmp/$ZIP" | awk '{print $1}')"
  [[ -n "$want" && "$want" == "$have" ]] || { echo "rclone checksum mismatch ($ZIP)"; exit 1; }
  unzip -qo "$tmp/$ZIP" -d "$tmp"
  mkdir -p "$TOOLS/rclone"
  install -m 755 "$tmp/rclone-$RCLONE_VERSION-linux-$ARCH/rclone" "$RC"
  "$RC" version | head -1
fi

if [[ $VAST == 1 ]]; then
  say "Vast.ai CLI ($VASTAI_PIN)"
  # shellcheck source=lib/pyenv.sh
  source "$REPO/scripts/lib/pyenv.sh"
  make_env vastai 3.10-3.12 "$VASTAI_PIN"
  [[ $WK_ENV_FRESH == 1 ]] && env_done vastai
  "$(dirname "$(env_python vastai)")/vastai" --help >/dev/null && echo "vastai: $(dirname "$(env_python vastai)")/vastai"
fi
say "Done (keys: ~/.config/worldkit/r2 and ~/.config/worldkit/vast_key; check with: python3 scripts/cloud.py check)"
