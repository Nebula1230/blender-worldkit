#!/bin/bash
# One-time CPU setup for worldkit.characters (any machine, no GPU needed; ~20 MB of downloads + a Python venv):
#   bash scripts/characters_setup.sh
# - CC0 rigged characters (Quaternius via poly.pizza, list in scripts/characters_assets.json) -> $WORLDKIT_CHARACTERS/quaternius
# - MakeHuman faceunits01 (52 ARKit face units, CC0)                                         -> $WORLDKIT_CHARACTERS/packs
# - MediaPipe face / pose landmarker models (Apache-2.0)                                     -> $WORLDKIT_CHARACTERS/mediapipe
# - tools/mediapipe-venv: mediapipe + opencv (CPU) for scripts/face_capture.py and scripts/pose_capture.py
# Everything lands in the engine data dir (gitignored), never in git. Re-running skips what exists.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${WORLDKIT_DATA:-$REPO/data}"
CH="${WORLDKIT_CHARACTERS:-$DATA/characters}"
TOOLS="${WORLDKIT_TOOLS:-$REPO/tools}"
PY="${PYTHON:-python3}"
mkdir -p "$CH/quaternius" "$CH/packs" "$CH/mediapipe" "$TOOLS"
UA="worldkit/1.0"

echo "== CC0 characters"
"$PY" -I - "$REPO/scripts/characters_assets.json" "$CH" <<'EOF'
import json, os, sys, urllib.request
man, root = json.load(open(sys.argv[1])), sys.argv[2]
for e in man["quaternius"]:
    if e.get("license") != "cc0":
        print("  skip (not CC0):", e["name"]); continue
    glb = os.path.join(root, "quaternius", e["name"] + ".glb")
    if not os.path.exists(glb):
        req = urllib.request.Request(f"https://static.poly.pizza/{e['id']}.glb", headers={"User-Agent": "worldkit/1.0"})
        data = None
        for attempt in range(3):                     # transient errors: wait and retry; a refusal is respected
            try:
                data = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception as ex:
                print(f"  {e['name']}: {type(ex).__name__} {getattr(ex, 'code', '')} (attempt {attempt + 1}/3)")
                if getattr(ex, "code", None) in (401, 403):
                    break
                import time; time.sleep(3 * (attempt + 1))
        if data is None:
            print(f"  not downloaded: {e['name']} (the site refused automated download: get it by hand from {e.get('url', 'poly.pizza')} and put it in {os.path.dirname(glb)})")
            continue
        if data[:4] != b"glTF":
            print("  not a GLB, skipped:", e["name"]); continue
        open(glb + ".part", "wb").write(data); os.replace(glb + ".part", glb)
    side = os.path.splitext(glb)[0] + ".json"
    json.dump({k: e[k] for k in ("title", "url", "license")} | {"author": "Quaternius"}, open(side, "w"), indent=1)
    print("  ok", e["name"])
EOF

echo "== MakeHuman faceunits01 (CC0)"
if [ ! -d "$CH/packs/faceunits01/targets/faceunits" ]; then
  curl -fsSL -A "$UA" -o "$CH/packs/faceunits01.zip" https://files.makehumancommunity.org/functional/faceunits01.zip
  "$PY" -I - "$CH/packs/faceunits01.zip" "$CH/packs/faceunits01" <<'EOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if n.startswith("/") or ".." in n.split("/"):
        raise SystemExit(f"unsafe path in archive: {n}")
z.extractall(sys.argv[2])
EOF
fi
ls "$CH/packs/faceunits01/targets/faceunits" | wc -l | xargs echo "  face units:"

echo "== MediaPipe models (Apache-2.0)"
M=https://storage.googleapis.com/mediapipe-models
[ -s "$CH/mediapipe/face_landmarker.task" ] || curl -fsSL -o "$CH/mediapipe/face_landmarker.task" "$M/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
[ -s "$CH/mediapipe/pose_landmarker_full.task" ] || curl -fsSL -o "$CH/mediapipe/pose_landmarker_full.task" "$M/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

echo "== tools/mediapipe-venv (CPU)"
if [ ! -x "$TOOLS/mediapipe-venv/bin/python" ]; then
  "$PY" -m venv "$TOOLS/mediapipe-venv"
  "$TOOLS/mediapipe-venv/bin/pip" install -q "mediapipe==0.10.21" opencv-python-headless numpy
fi
"$TOOLS/mediapipe-venv/bin/python" -c "import mediapipe; print('  mediapipe', mediapipe.__version__)"
echo "done. Face: scripts/face_capture.py VIDEO OUT.json   Pose: scripts/pose_capture.py VIDEO MOTION_DIR"
