#!/usr/bin/env bash
# Render any worldkit scene at full GPU throughput: build once, render one frame at a time with as many workers
# as the live load allows.
#
#   scripts/render_scene.sh SCENE.py [--out DIR] [--quality gpu_final|gpu_fast|gpu_guide|gpu_max|gpu_hero|gpu_preview|final|preview]
#                           [--frames A-B] [--frame-list 12,40,41] [--every N] [--jobs N|auto] [--scale PCT]
#                           [--rebuild] [--build-only] [--cpu] [--look] [--stillcheck] [-- scene args...]
#
# 1. build     SCENE.py's build(quality, args) runs ONCE → OUT/scene.blend (+ scene.json, build.log).
#              Reused on the next run unless --rebuild (resume after a crash costs nothing). A build of the same
#              shot under another mode (out/<name>/{look,preview,final}/<shot>) with the same build key (scene
#              files, args, quality, build env: scripts/buildkey.py) is hard-linked instead of rebuilt.
# 2. plan      --jobs auto (default on a GPU): scripts/gpuplan.py reads the shot's VRAM per render (measured >
#              build estimate > manifest label) and the machine, and decides how many workers to START with,
#              each pinned to the card with the most room (WORLDKIT_GPU_SLOTS=0,1,0 forces the cards). No probe.
# 3. render    scripts/gpuplan.py --render (ShotRunner): Blender workers claim ONE frame at a time from OUT/queue/
#              (atomic claim files), so a worker can join or leave the shot between two frames. Starts are
#              staggered (one scene load at a time). Then, from live readings (GPU utilisation, VRAM per worker as
#              measured once the first worker is steady, CPU busy, free RAM), one more worker while the GPU has
#              headroom, one less (after its frame) when the CPU saturates or VRAM gets tight. Under job.py
#              (WORLDKIT_WORKER_CONTROL=1) job.py makes those decisions across all running shots.
#              Frames on disk are skipped and dead workers' claims re-queued, so a re-run resumes.
#              Out of GPU memory: the frame is re-queued and the card gets one worker less, down to one; one worker
#              still out of memory: that frame is retried with a lighter fallback (Simplify texture limit 2048,
#              1024, then 1/4 samples: degraded frames); still failing: the frame is marked failed and the shot goes
#              on (exit 75 at the end, OUT/oom.txt, REPORT.md). A worker without progress for WORLDKIT_HANG_S
#              (900 s) is killed and its frame re-queued.
# 4. report    OUT/REPORT.md: GPU, workers (start / most at once / timeline), seconds per frame (steady, first
#              frame apart) and per phase (scene sync, path tracing, compositor, save: CPU- or GPU-bound), GPU / CPU
#              / RAM over the render window, out-of-memory ladder, degraded / failed / missing frames.
#              OUT/gpu_log.csv: every 2 s, one line per card: time, GPU %, VRAM MiB, W, card, CPU busy %, RAM used
#              MiB, RAM available MiB. The measured VRAM per render goes to OUT/scene.json and
#              OUT/../vram_history.json (the next plan prefers it to the estimate).
# 5. stills    (--look / --stillcheck) post/stillcheck.py on the frames: OUT/STILLCHECK.md + stillcheck.json.
#
# --every N    render every Nth frame only (preview stills across a shot).
# --frame-list re-render only these frames (e.g. the failed frames listed in JOB_REPORT.md).
# --jobs N     exactly N workers (no growth); out-of-memory backoff still applies.
# --build-only stop after step 1 (job.py builds the next shot on the CPU while this one renders on the GPU).
# --cpu        allow a gpu_* scene on the CPU (WORLDKIT_ALLOW_CPU=1): laptop tests, with --scale 25.
# --look       a fast art-direction pass: ~360x640 (33 % of 1080x1920), 16 samples (clamped, no adaptive stop) + denoiser, no motion blur,
#              every 15th frame, then the still checks. Overrides: --every, WORLDKIT_LOOK_SCALE (% of 1080x1920),
#              WORLDKIT_LOOK_SPP. Applied at render time by each worker: the build is the normal one.
# --stillcheck run the still checks after rendering (job.py --preview does).
# --probe      measure the shot: render only 2 frames from its middle on the --every grid (job.py --probe), the first
#              finds the noise rung, the second the steady cost (scripts/costplan.py).
# BLENDER=/path overrides the Blender binary; WORLDKIT_FRAME_PATTERN overrides OUT/frames/f_####.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# -ge 1 && "$1" != -* ]] || { sed -n 2,47p "$0"; exit 2; }
SCENE="$(realpath "$1")"; shift
OUT="$PWD/out/$(basename "$SCENE" .py)"; QUALITY=gpu_final; FRAMES=""; JOBS=auto; SCALE=""; REBUILD=0; EVERY=1; BUILD_ONLY=0
LOOK=0; STILLCHECK=0; EVERY_SET=0; JOBS_SET=0; FRAME_LIST=""; PROBE=0
SCENE_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$(realpath -m "$2")"; shift 2;;
    --quality) QUALITY="$2"; shift 2;;
    --frames) FRAMES="$2"; shift 2;;
    --frame-list) FRAME_LIST="$2"; shift 2;;
    --jobs) JOBS="$2"; JOBS_SET=1; shift 2;;
    --scale) SCALE="$2"; shift 2;;
    --every) EVERY="$2"; EVERY_SET=1; shift 2;;
    --rebuild) REBUILD=1; shift;;
    --build-only) BUILD_ONLY=1; shift;;
    --cpu) export WORLDKIT_ALLOW_CPU=1; shift;;
    --look) LOOK=1; STILLCHECK=1; shift;;
    --stillcheck) STILLCHECK=1; shift;;
    --probe) PROBE=1; shift;;
    --) shift; SCENE_ARGS=("$@"); break;;
    -h|--help) sed -n 2,47p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
# --look: render-time settings, applied by each worker (worldkit/render.py look_pass)
if [[ $LOOK == 1 ]]; then
  [[ $EVERY_SET == 1 ]] || EVERY="${WORLDKIT_LOOK_EVERY:-15}"
fi
BL="${BLENDER:-${WORLDKIT_TOOLS:-$REPO/tools}/blender/blender}"
[[ -x "$BL" ]] || BL="$(command -v blender || true)"
[[ -x "$BL" ]] || { echo "No Blender: run scripts/setup.sh or set BLENDER=/path"; exit 1; }
mkdir -p "$OUT/logs"
now() { date +%s; }
say() { printf '\n== %s %s\n' "$(date +%T)" "$*"; }   # timed: a stall shows in run.log
probe_frames() {   # FS FE EVERY -> "mid,next": the middle frame of the range on the EVERY grid and the one after it
  local fs="$1" fe="$2" step="$3" n mid nxt
  (( step < 1 )) && step=1
  n=$(( (fe - fs) / step )); mid=$(( fs + step * (n / 2) )); nxt=$(( mid + step ))
  (( nxt > fe )) && nxt=$(( mid - step ))
  (( nxt < fs || nxt == mid )) && { echo "$mid"; return; }
  (( nxt < mid )) && echo "$nxt,$mid" || echo "$mid,$nxt"
}
T0=$(now)
HAS_NVIDIA=0; command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 && HAS_NVIDIA=1
GP="$REPO/scripts/gpuplan.py"
LOOKFLAG=(); [[ $LOOK == 1 ]] && LOOKFLAG=(--look)
HAS_GPU=$HAS_NVIDIA                      # WORLDKIT_HW_PROFILE (tests, what-if) plans for a described machine
[[ -n "${WORLDKIT_HW_PROFILE:-}" ]] && { (( $(python3 "$GP" --count) > 0 )) && HAS_GPU=1 || HAS_GPU=0; }

# ------------------------------------------------------------------ telemetry
TEL_PID=""
BLEND="$OUT/scene.blend"
if [[ $HAS_NVIDIA == 1 || -n "${WORLDKIT_FAKE_SMI:-}" ]]; then
  # every 2 s, one line per card: time, GPU %, VRAM, W, card, CPU busy %, RAM used, RAM available (dots, C locale)
  python3 "$GP" --telemetry "$OUT/gpu_log.csv" >/dev/null 2>&1 &
  TEL_PID=$!
fi
cleanup() { for p in $TEL_PID; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# ------------------------------------------------------------------ 1. build
REUSED=0
BUILT=0                                    # 1 when this run built a fresh scene (older frames are then stale)
if [[ $REBUILD == 0 && ! -f "$BLEND" ]]; then
  if R=$(python3 "$REPO/scripts/buildkey.py" reuse "$OUT" "$SCENE" "$QUALITY" -- "${SCENE_ARGS[@]}"); then
    say "1/4 build: reused build from ${R#REUSED }"; REUSED=1
  else
    [[ -n "$R" ]] && echo "$R"
  fi
fi
if [[ $REUSED == 0 && ( $REBUILD == 1 || ! -f "$BLEND" ) ]]; then
  rm -f "$BLEND"                           # never write through a hard link to another mode's build
  say "1/4 build $(basename "$SCENE") ($QUALITY)"
  T=$(now)
  "$BL" -b --python-exit-code 1 --python "$REPO/worldkit/render.py" -- build "$SCENE" "$OUT" "$QUALITY" "${SCENE_ARGS[@]}" \
    > "$OUT/logs/build.log" 2>&1 || { tail -40 "$OUT/logs/build.log"; echo "build failed: $OUT/logs/build.log"; exit 1; }
  grep -E "^(GPU|BUILD|STAGE|GET|VRAM|\[finish\])" "$OUT/logs/build.log" | cut -c1-400 || true
  [[ -f "$OUT/scene.json" ]] || { echo "--- build.log (last 40 lines) ---"; tail -40 "$OUT/logs/build.log";
                                  echo "build did not save the scene: see $OUT/logs/build.log"; exit 1; }
  echo "build: $(( $(now) - T )) s"
  BUILT=1
elif [[ $REUSED == 0 ]]; then
  say "1/4 build: reusing $BLEND (--rebuild to rebuild)"
fi
[[ $BUILD_ONLY == 1 ]] && { say "build only: $BLEND ready"; exit 0; }
read -r FS FE PATTERN RQ < <(python3 -c "
import json,sys; m=json.load(open(sys.argv[1])); print(m['frame_start'], m['frame_end'], m['pattern'], m.get('render_quality', '-'))" "$OUT/scene.json")
# a build reused from another quality: the jobs apply this quality's resolution/samples/bounces at render time
[[ "$RQ" != - ]] && export WORLDKIT_RENDER_QUALITY="$RQ"
export WORLDKIT_QUALITY="$QUALITY"         # the workers' noise ladder: its highest rung per quality (finish.NOISE_MAX_RUNG)
if [[ -n "$FRAMES" ]]; then FS="${FRAMES%-*}"; FE="${FRAMES#*-}"; fi
if [[ $PROBE == 1 && -z "$FRAME_LIST" ]]; then
  FRAME_LIST="$(probe_frames "$FS" "$FE" "$EVERY")"
fi
FRAME_DIR="$(dirname "$PATTERN")"; mkdir -p "$FRAME_DIR"
# frames (and their control passes) older than a freshly built scene come from another version of it: never resume
# them (2026-12-03: day-old scenes had rendered a preview; a resume would have kept their frames)
if [[ $BUILT == 1 ]]; then
  STALE=$( { find "$FRAME_DIR" "$OUT/passes" -type f \( -name '*.png' -o -name '*.exr' -o -name '*.jpg' \) \
          ! -newer "$OUT/scene.json" 2>/dev/null || true; } | wc -l)          # passes/ may not exist (pipefail)
  if (( STALE > 0 )); then
    find "$FRAME_DIR" "$OUT/passes" -type f \( -name '*.png' -o -name '*.exr' -o -name '*.jpg' \) \
         ! -newer "$OUT/scene.json" -delete 2>/dev/null || true
    echo "removed $STALE frame/pass image(s) rendered from an older build of this scene"
  fi
fi

# ------------------------------------------------------------------ 2. plan (workers to start with; no probe)
PLAN_WHY=""; SLOTS=""; CPUFLAG=()
if [[ $HAS_GPU == 0 || "${WORLDKIT_ALLOW_CPU:-0}" == 1 ]]; then
  [[ "$JOBS" == auto ]] && JOBS=1
  START=1; CPUFLAG=(--cpu); say "2/4 plan: CPU run → $JOBS worker(s)"
else
  eval "$(python3 "$GP" --shot "$OUT" $([[ "$JOBS" != auto ]] && echo --jobs "$JOBS") "${LOOKFLAG[@]}")"
  START=$PLAN_JOBS; SLOTS=$PLAN_SLOTS
  say "2/4 plan: $PLAN_WHY; cards ${PLAN_SLOTS:-none}"
  echo "$(date '+%F %T') plan: $PLAN_WHY; cards ${PLAN_SLOTS:-none}" >> "$OUT/tune.txt"
fi

# ------------------------------------------------------------------ 3. render
T_RENDER0=$(now)
say "3/4 render frames ${FRAME_LIST:-$FS-$FE (every $EVERY)}: $([[ "$JOBS" == auto ]] && echo "start $START worker(s), then by the live load" || echo "$JOBS worker(s)")$([[ $LOOK == 1 ]] && echo ', look pass') → $FRAME_DIR"
RANGE=(--frames-range "$FS-$FE" --every "$EVERY"); [[ -n "$FRAME_LIST" ]] && RANGE=(--frame-list "$FRAME_LIST")
RC=0
python3 "$GP" --render "$OUT" "${RANGE[@]}" --jobs "$JOBS" --start "$START" --slots "$SLOTS" --blender "$BL" \
  ${SCALE:+--scale "$SCALE"} "${LOOKFLAG[@]}" "${CPUFLAG[@]}" || RC=$?
T_RENDER=$(( $(now) - T_RENDER0 ))
# a probe with WORLDKIT_PROBE_VARIANTS: the same frames once per render-time variant, timed (scripts/variants.py:
# OUT/VARIANTS.md, where the frame's GPU time goes)
if [[ $PROBE == 1 && -n "${WORLDKIT_PROBE_VARIANTS:-}" && $RC == 0 ]]; then
  say "3b/4 cost breakdown: ${WORLDKIT_PROBE_VARIANTS} on frames $FRAME_LIST"
  python3 "$REPO/scripts/variants.py" "$OUT" --frames "$FRAME_LIST" --variants "$WORLDKIT_PROBE_VARIANTS" \
    --blender "$BL" || echo "cost breakdown incomplete (not fatal): $OUT/VARIANTS.md"
fi

# ------------------------------------------------------------------ 4. report
say "4/4 report"
if [[ $HAS_NVIDIA == 1 ]]; then
  WORLDKIT_HW_PROFILE= python3 "$GP" --record "$OUT" --t0 "$T_RENDER0" --slots "$SLOTS" "${LOOKFLAG[@]}" || true
fi
python3 "$GP" --report "$OUT" --fs "$FS" --fe "$FE" --every "$EVERY" --t0 "$T_RENDER0" --t-render "$T_RENDER" \
  --quality "$QUALITY" --total "$(( $(now) - T0 ))" --scale "$SCALE" --why "$PLAN_WHY" \
  ${FRAME_LIST:+--frame-list "$FRAME_LIST"} || echo "report failed (not fatal)"
# ------------------------------------------------------------------ 5. still checks (CPU, a few seconds)
if [[ $STILLCHECK == 1 ]]; then
  say "5/5 still checks"
  PY=python3
  python3 -c "import numpy" 2>/dev/null || PY="$(ls "$(dirname "$(realpath "$BL")")"/*/python/bin/python3* 2>/dev/null | head -1 || true)"
  if [[ -n "$PY" ]]; then
    if [[ "$FRAME_DIR" == "$OUT/frames" ]]; then
      "$PY" "$REPO/post/stillcheck.py" "$OUT" || echo "still checks failed (not fatal)"
    else
      "$PY" "$REPO/post/stillcheck.py" "$FRAME_DIR" --tracks "$OUT/tracks.json" --out "$OUT/stillcheck" || echo "still checks failed (not fatal)"
    fi
  else
    echo "still checks skipped: no Python with numpy"
  fi
fi
[[ $RC != 75 ]] || { echo "frames out of GPU memory even with 1 render and every fallback: see $OUT/oom.txt and REPORT.md"; exit 75; }
[[ $RC == 0 ]] || { echo "frames missing after worker failures: see $OUT/logs/job_*.log and REPORT.md"; exit 1; }
