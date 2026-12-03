#!/usr/bin/env bash
# One command for the whole pipeline: install, render the test scene, finish it, report.
#
#   scripts/run_all.sh [--out DIR] [--seconds N] [--setup-args "--all"] [--skip-setup]
#                      [--cpu] [--depth] [--foley "prompt"] [--jobs N]
#
# 1. setup        GPU found (nvidia-smi) → scripts/gpu_cloud_setup.sh (core: Blender, assets, libs)
#                 otherwise              → scripts/setup.sh --download-blender
#                 the AI tools in --setup-args (ComfyUI/Wan, MMAudio, TRELLIS.2) install AFTER the
#                 render (step 4), so you see a result first; a failed AI install doesn't stop the run
# 2. preview      examples/yard.py preview (360x640) → OUT/preview.mp4
# 3. final        GPU: Cycles gpu_final 1080x1920 every frame   (yard.py gpu,   reelpost --step 1)
#                 CPU: Eevee final 720x1280 every 2nd frame     (yard.py after, reelpost --step 2)
#                 → OUT/final.mp4   (--depth also writes OUT/final/depth/ for the AI realism pass)
# 4. AI tools     GPU + --setup-args → gpu_cloud_setup.sh --skip-apt $SETUP_ARGS
#    foley        --foley "prompt" and MMAudio installed → OUT/final_foley.mp4
# 5. report       OUT/REPORT.md: hardware, mode, seconds per frame, timings, outputs
#
# --jobs N  parallel Blender renders sharing the GPU (each renders a slice of the frames). Cycles
#           leaves the GPU idle while the CPU prepares each frame (animation, scatter, motion
#           blur), so 2-4 jobs fill it. Default on a GPU: one job per 4 CPU threads, max 4; CPU: 1.
# Defaults: OUT=./out, 2 seconds of animation. BLENDER=/path overrides the Blender binary.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$PWD/out"; SECONDS_OF_VIDEO=2; SETUP_ARGS=""; SKIP_SETUP=0; FORCE_CPU=0; DEPTH=0; FOLEY=""; JOBS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$(realpath -m "$2")"; shift 2;;
    --seconds) SECONDS_OF_VIDEO="$2"; shift 2;;
    --setup-args) SETUP_ARGS="$2"; shift 2;;
    --skip-setup) SKIP_SETUP=1; shift;;
    --cpu) FORCE_CPU=1; shift;;
    --depth) DEPTH=1; shift;;
    --foley) FOLEY="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    -h|--help) sed -n 2,26p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
say() { printf '\n== %s\n' "$*"; }
now() { date +%s; }
T0=$(now); mkdir -p "$OUT"
HAS_NVIDIA=0; command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 && HAS_NVIDIA=1

# ------------------------------------------------------------------ 1. setup
if [[ $SKIP_SETUP == 0 ]]; then
  say "1/5 setup"
  if [[ $HAS_NVIDIA == 1 && $FORCE_CPU == 0 ]]; then
    "$REPO/scripts/gpu_cloud_setup.sh"
  elif [[ -n "${BLENDER:-}" ]]; then
    "$REPO/scripts/setup.sh" --blender "$BLENDER"
  else
    "$REPO/scripts/setup.sh" --download-blender
  fi
fi
T_SETUP=$(( $(now) - T0 ))
BL="${BLENDER:-${WORLDKIT_TOOLS:-$REPO/tools}/blender/blender}"
[[ -x "$BL" ]] || BL="$(command -v blender || true)"
[[ -x "$BL" ]] || { echo "No Blender: run without --skip-setup or set BLENDER=/path"; exit 1; }

GPU="None"
if [[ $FORCE_CPU == 0 ]]; then
  GPU="$("$BL" -b --factory-startup --python-expr "
import sys; sys.path.insert(0, '$REPO')
from worldkit import finish
print('CYCLES_GPU =', finish.enable_gpu())" 2>/dev/null | sed -n 's/^CYCLES_GPU = //p' | tail -1)"
  GPU="${GPU:-None}"
fi
if [[ "$GPU" != "None" ]]; then MODE=gpu; STEP=1; else MODE=after; STEP=2; fi
if [[ $JOBS == 0 ]]; then
  JOBS=1
  if [[ $MODE == gpu ]]; then JOBS=$(( $(nproc) / 4 )); JOBS=$(( JOBS < 1 ? 1 : (JOBS > 4 ? 4 : JOBS) )); fi
fi
echo "Render mode: $MODE  (Cycles GPU: $GPU)  parallel jobs: $JOBS"

blog() { grep --line-buffered -E "^(GET|STAGE|BUILD|FRAME|STATS)|Error|Traceback" | grep --line-buffered -v blenderkit || true; }

# ------------------------------------------------------------------ 2. preview
say "2/5 preview (360x640, a few frames)"
T=$(now)
"$BL" -b --python "$REPO/worldkit/examples/yard.py" -- "$OUT/preview" preview 1 9 2>&1 | blog
python3 "$REPO/post/reelpost.py" "$OUT/preview/frames" "$OUT/preview.mp4" --step 2 --size 540x960
T_PREVIEW=$(( $(now) - T ))

# ------------------------------------------------------------------ 3. final
END=$(( SECONDS_OF_VIDEO * 24 ))
say "3/5 final ($MODE, frames 1-$END)"
T=$(now)
mkdir -p "$OUT/final"
if [[ $JOBS -le 1 ]]; then
  WORLDKIT_DEPTH=$DEPTH "$BL" -b --python "$REPO/worldkit/examples/yard.py" -- "$OUT/final" "$MODE" 1 "$END" 2>&1 | blog
else
  # contiguous slices, each a multiple of STEP frames so the frame grid stays 1, 1+STEP, ...
  N=$(( (END + STEP - 1) / STEP )); PER=$(( (N + JOBS - 1) / JOBS )); THREADS=$(( $(nproc) / JOBS ))
  PIDS=()
  for (( j = 0; j < JOBS; j++ )); do
    S=$(( 1 + j * PER * STEP )); E=$(( S + (PER - 1) * STEP )); E=$(( E > END ? END : E ))
    if (( S > END )); then break; fi
    WORLDKIT_DEPTH=$DEPTH WORLDKIT_STATS="$OUT/final/stats_$j.json" \
      "$BL" -b -t "$THREADS" --python "$REPO/worldkit/examples/yard.py" -- "$OUT/final" "$MODE" "$S" "$E" \
      > "$OUT/final/job_$j.log" 2>&1 &
    PIDS+=($!); echo "job $j: frames $S-$E (log $OUT/final/job_$j.log)"
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
  cat "$OUT"/final/job_*.log | blog
  [[ $FAIL == 0 ]] || { echo "a render job failed: see $OUT/final/job_*.log"; exit 1; }
  python3 - "$OUT/final" <<'PY'
import glob, json, os, sys
parts = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(sys.argv[1], "stats_*.json")))]
n = sum(p["frames"] for p in parts)
merged = dict(parts[0], frames=n, avg_s=sum(p["avg_s"] * p["frames"] for p in parts) / n, jobs=len(parts))
json.dump(merged, open(os.path.join(sys.argv[1], "stats.json"), "w"))
PY
fi
T_RENDER=$(( $(now) - T ))
T=$(now)
python3 "$REPO/post/reelpost.py" "$OUT/final/frames" "$OUT/final.mp4" --step "$STEP"
T_POST=$(( $(now) - T ))

# ------------------------------------------------------------------ 4. AI tools + foley
T_AI=0
if [[ $SKIP_SETUP == 0 && $HAS_NVIDIA == 1 && $FORCE_CPU == 0 && -n "$SETUP_ARGS" ]]; then
  say "4/5 AI tools ($SETUP_ARGS) — the render is already done: $OUT/final.mp4"
  T=$(now)
  # shellcheck disable=SC2086
  "$REPO/scripts/gpu_cloud_setup.sh" --skip-apt $SETUP_ARGS || echo "WARN AI tool install failed (see above); render outputs are fine"
  T_AI=$(( $(now) - T ))
fi
T_FOLEY=0
if [[ -n "$FOLEY" ]]; then
  say "4/5 foley (MMAudio)"
  if python3 -I "$REPO/worldkit/toolenv.py" MMAudio >/dev/null; then     # venv or conda env (scripts/lib/pyenv.sh)
    T=$(now)
    python3 "$REPO/post/foley.py" "$OUT/final.mp4" "$OUT/final_foley.mp4" --prompt "$FOLEY" || echo "WARN foley failed"
    T_FOLEY=$(( $(now) - T ))
  else
    echo "skipped: MMAudio not installed (--setup-args \"--with-mmaudio\" on a GPU machine)"
  fi
else
  say "4/5 foley skipped (pass --foley \"prompt\")"
fi

# ------------------------------------------------------------------ 5. report
say "5/5 report"
stat() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"{d['avg_s']:.1f} s/frame, {d['frames']} frames, {d['res'][0]}x{d['res'][1]}, step {d['step']}\")" "$1" 2>/dev/null || echo "n/a"; }
FINAL_FRAMES=$(( END ))
AVG=$(python3 -c "import json; print(json.load(open('$OUT/final/stats.json'))['avg_s'])" 2>/dev/null || echo 0)
# throughput: with parallel jobs, frames finish JOBS at a time
PER_FINAL=$(python3 -c "print(f'{$AVG/$STEP/$JOBS:.1f}')")
MIN_RENDER=$(python3 -c "print(f'{$AVG*1440/$STEP/$JOBS/3600:.1f}')")
{
  echo "# worldkit run report"
  echo
  echo "- Date: $(date -Is)"
  echo "- Host: $(uname -srm)"
  echo "- CPU: $(lscpu 2>/dev/null | sed -n 's/^Model name:\s*//p' | head -1) ($(nproc) threads)"
  if [[ $HAS_NVIDIA == 1 ]]; then echo "- GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"; fi
  echo "- Blender: $("$BL" --version 2>/dev/null | head -1)"
  echo "- Mode: **$MODE** (Cycles GPU: $GPU), parallel render jobs: $JOBS"
  echo
  echo "| Step | Result |"
  echo "|---|---|"
  echo "| Setup | ${T_SETUP} s |"
  echo "| Preview render | $(stat "$OUT/preview/stats.json") |"
  echo "| Preview total (render + post) | ${T_PREVIEW} s |"
  echo "| Final render | $(stat "$OUT/final/stats.json") |"
  echo "| Final render wall time | ${T_RENDER} s (includes ~1-2 min scene build) |"
  echo "| Per **final** frame (throughput, all jobs) | **${PER_FINAL} s** |"
  echo "| Post (reelpost) | ${T_POST} s for ${SECONDS_OF_VIDEO} s of video |"
  echo "| AI tools install | ${T_AI} s |"
  echo "| Foley | ${T_FOLEY} s |"
  echo "| Projected 1-minute reel (render only) | **${MIN_RENDER} h** |"
  echo
  echo "Outputs:"
  for f in preview.mp4 final.mp4 final_foley.mp4; do [[ -f "$OUT/$f" ]] && echo "- \`$OUT/$f\`"; done
  [[ -d "$OUT/final/depth" ]] && echo "- \`$OUT/final/depth/\` (depth control video for the AI realism pass, docs/gpu.md)"
  echo
  echo "Total: $(( $(now) - T0 )) s"
} > "$OUT/REPORT.md"
cat "$OUT/REPORT.md"
