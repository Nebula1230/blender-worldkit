#!/usr/bin/env bash
# Render any worldkit scene at full GPU throughput: build once, render with N self-balancing jobs.
#
#   scripts/render_scene.sh SCENE.py [--out DIR] [--quality gpu_final|gpu_fast|gpu_max|gpu_hero|gpu_preview|final|preview]
#                           [--frames A-B] [--every N] [--jobs N|auto] [--scale PCT] [--rebuild] [--build-only] [--cpu]
#                           [--look] [--stillcheck] [-- scene args...]
#
# 1. build     SCENE.py's build(quality, args) runs ONCE → OUT/scene.blend (+ scene.json, build.log).
#              Reused on the next run unless --rebuild (resume after a crash costs nothing).
# 2. tune      --jobs auto (default on a GPU): renders 3 probe frames per job with 1, 2, 3, 4 parallel
#              jobs, keeps the job count with the best frames/minute that stays under 90 % VRAM.
# 3. render    N Blender processes open scene.blend and render the whole range; each frame is claimed
#              with a placeholder file, so jobs balance themselves and nothing renders twice.
#              Empty placeholders left by a crash are removed first, so a re-run resumes.
# 4. report    OUT/REPORT.md: GPU, jobs, seconds per frame (per job and throughput), GPU utilisation,
#              VRAM peak, missing frames. OUT/gpu_log.csv: nvidia-smi every 2 s.
# 5. stills    (--look / --stillcheck) post/stillcheck.py on the frames: OUT/STILLCHECK.md + stillcheck.json.
#
# --every N    render every Nth frame only (preview stills across a shot).
# --build-only stop after step 1 (job.py builds the next shot on the CPU while this one renders on the GPU).
# --cpu        allow a gpu_* scene on the CPU (WORLDKIT_ALLOW_CPU=1): laptop tests, with --scale 25.
# --look       a fast art-direction pass: ~360x640 (33 % of 1080x1920), 8 samples + denoiser, no motion blur,
#              every 15th frame, 1 job (no tuning probe), then the still checks. Overrides: --every, --jobs,
#              WORLDKIT_LOOK_SCALE (% of 1080x1920), WORLDKIT_LOOK_SPP. Applied at render time: the build is
#              the normal one (same scene.blend as a preview of the same quality).
# --stillcheck run the still checks after rendering (job.py --preview does).
# BLENDER=/path overrides the Blender binary; WORLDKIT_FRAME_PATTERN overrides OUT/frames/f_####.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# -ge 1 && "$1" != -* ]] || { sed -n 2,29p "$0"; exit 2; }
SCENE="$(realpath "$1")"; shift
OUT="$PWD/out/$(basename "$SCENE" .py)"; QUALITY=gpu_final; FRAMES=""; JOBS=auto; SCALE=""; REBUILD=0; EVERY=1; BUILD_ONLY=0
LOOK=0; STILLCHECK=0; EVERY_SET=0; JOBS_SET=0
SCENE_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$(realpath -m "$2")"; shift 2;;
    --quality) QUALITY="$2"; shift 2;;
    --frames) FRAMES="$2"; shift 2;;
    --jobs) JOBS="$2"; JOBS_SET=1; shift 2;;
    --scale) SCALE="$2"; shift 2;;
    --every) EVERY="$2"; EVERY_SET=1; shift 2;;
    --rebuild) REBUILD=1; shift;;
    --build-only) BUILD_ONLY=1; shift;;
    --cpu) export WORLDKIT_ALLOW_CPU=1; shift;;
    --look) LOOK=1; STILLCHECK=1; shift;;
    --stillcheck) STILLCHECK=1; shift;;
    --) shift; SCENE_ARGS=("$@"); break;;
    -h|--help) sed -n 2,29p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
# --look: render-time settings, run in each render job after render.py's device step (before -a renders)
LOOK_ARGS=()
if [[ $LOOK == 1 ]]; then
  [[ $EVERY_SET == 1 ]] || EVERY="${WORLDKIT_LOOK_EVERY:-15}"
  [[ $JOBS_SET == 1 ]] || JOBS=1
  LOOK_ARGS=(--python-expr 'import bpy, os
sc = bpy.context.scene; r = sc.render
pct = float(os.environ.get("WORLDKIT_LOOK_SCALE", "33"))          # of a 1080x1920 frame
r.resolution_percentage = max(5, min(100, round(pct * 1920 / max(r.resolution_x, r.resolution_y))))
r.use_motion_blur = False
spp = int(os.environ.get("WORLDKIT_LOOK_SPP", "8"))
if r.engine == "CYCLES":
    c = sc.cycles
    c.samples = spp
    c.use_denoising = True
    if hasattr(c, "denoiser"):
        c.denoiser = "OPENIMAGEDENOISE"
elif hasattr(sc, "eevee"):
    sc.eevee.taa_render_samples = spp
print("LOOK", f"{r.resolution_x * r.resolution_percentage // 100}x{r.resolution_y * r.resolution_percentage // 100}",
      f"{spp} spp, denoised, no motion blur", flush=True)')
fi
BL="${BLENDER:-$REPO/tools/blender/blender}"
[[ -x "$BL" ]] || BL="$(command -v blender || true)"
[[ -x "$BL" ]] || { echo "No Blender: run scripts/setup.sh or set BLENDER=/path"; exit 1; }
mkdir -p "$OUT/logs"
now() { date +%s; }
say() { printf '\n== %s\n' "$*"; }
T0=$(now)
HAS_NVIDIA=0; command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 && HAS_NVIDIA=1
VRAM_TOTAL=0
[[ $HAS_NVIDIA == 1 ]] && VRAM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')

# ------------------------------------------------------------------ telemetry
TEL_PID=""
if [[ $HAS_NVIDIA == 1 ]]; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 2 \
    >> "$OUT/gpu_log.csv" 2>/dev/null &
  TEL_PID=$!
fi
cleanup() { [[ -n "$TEL_PID" ]] && kill "$TEL_PID" 2>/dev/null || true; }
trap cleanup EXIT

# ------------------------------------------------------------------ 1. build
BLEND="$OUT/scene.blend"
if [[ $REBUILD == 1 || ! -f "$BLEND" ]]; then
  say "1/4 build $(basename "$SCENE") ($QUALITY)"
  T=$(now)
  "$BL" -b --python-exit-code 1 --python "$REPO/worldkit/render.py" -- build "$SCENE" "$OUT" "$QUALITY" "${SCENE_ARGS[@]}" \
    > "$OUT/logs/build.log" 2>&1 || { tail -40 "$OUT/logs/build.log"; echo "build failed: $OUT/logs/build.log"; exit 1; }
  grep -E "^(GPU|BUILD|STAGE|GET|\[finish\])" "$OUT/logs/build.log" || true
  [[ -f "$OUT/scene.json" ]] || { echo "--- build.log (last 40 lines) ---"; tail -40 "$OUT/logs/build.log";
                                  echo "build did not save the scene: see $OUT/logs/build.log"; exit 1; }
  echo "build: $(( $(now) - T )) s"
else
  say "1/4 build: reusing $BLEND (--rebuild to rebuild)"
fi
[[ $BUILD_ONLY == 1 ]] && { say "build only: $BLEND ready"; exit 0; }
read -r FS FE PATTERN < <(python3 -c "
import json,sys; m=json.load(open(sys.argv[1])); print(m['frame_start'], m['frame_end'], m['pattern'])" "$OUT/scene.json")
if [[ -n "$FRAMES" ]]; then FS="${FRAMES%-*}"; FE="${FRAMES#*-}"; fi
FRAME_DIR="$(dirname "$PATTERN")"; mkdir -p "$FRAME_DIR"
# empty placeholders = frames claimed by a job that died: free them so this run renders them
find "$FRAME_DIR" -maxdepth 1 -type f -size 0 -delete

NGPU=0; [[ $HAS_NVIDIA == 1 ]] && NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
job() {   # job LOG [extra blender args...] : one render process over the current range
  local log="$1"; shift
  # several GPUs (e.g. T4 x2): pin each job to one card, round-robin, so jobs don't share a card's VRAM
  # (WORLDKIT_PIN_GPUS=0 lets every job use every card, Blender's default)
  local pin=()
  if (( NGPU > 1 )) && [[ "${WORLDKIT_PIN_GPUS:-1}" != 0 ]]; then pin=(env CUDA_VISIBLE_DEVICES=$(( ${GPU_SLOT:-0} % NGPU ))); fi
  "${pin[@]}" "$BL" -b -y "$BLEND" --python-exit-code 1 --python "$REPO/worldkit/render.py" "${LOOK_ARGS[@]}" "$@" -- device $SCALE > "$log" 2>&1
}

# ------------------------------------------------------------------ 2. tune
if [[ "$JOBS" == auto ]]; then
  if [[ $HAS_NVIDIA == 0 || "${WORLDKIT_ALLOW_CPU:-0}" == 1 ]]; then
    JOBS=1; say "2/4 tune: CPU run → 1 job"
  else
    say "2/4 tune: probing 1..4 parallel jobs (3 frames each)"
    BEST=1; BEST_TP=0
    for J in $(seq 1 "${WORLDKIT_MAX_JOBS:-4}"); do
      P="$OUT/probe/j$J"; rm -rf "$P"; mkdir -p "$P"
      PEAK_FILE="$P/peak"; echo 0 > "$PEAK_FILE"
      echo 100 > "$P/ramfree"
      ( while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
          [[ $m -gt $(cat "$PEAK_FILE") ]] && echo "$m" > "$PEAK_FILE"
          r=$(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print int(100*a/t)}' /proc/meminfo)
          [[ $r -lt $(cat "$P/ramfree") ]] && echo "$r" > "$P/ramfree"; sleep 1; done ) &
      MON=$!
      T=$(date +%s.%N); PIDS=()
      PE=$(( FS + 3 * J - 1 )); PE=$(( PE > FE ? FE : PE ))
      for (( k = 0; k < J; k++ )); do
        GPU_SLOT=$k job "$P/job_$k.log" -o "$P/p_####" -s "$FS" -e "$PE" -a & PIDS+=($!); sleep 2
      done
      OK=1; for p in "${PIDS[@]}"; do wait "$p" || OK=0; done
      kill $MON 2>/dev/null || true
      W=$(python3 -c "import time; print(time.time() - $T)")
      N=$(find "$P" -name 'p_*.png' -size +0 | wc -l)
      PEAK=$(cat "$PEAK_FILE")
      TP=$(python3 -c "print(round(60 * $N / $W, 2))")
      RAMFREE=$(cat "$P/ramfree")
      echo "jobs $J: $N frames in ${W%.*} s → $TP frames/min, VRAM peak $PEAK / $VRAM_TOTAL MiB, RAM free min $RAMFREE %" | tee -a "$OUT/tune.txt"
      [[ $OK == 1 ]] || { echo "  (a job failed: $P/job_*.log) → stop"; break; }
      if python3 -c "import sys; sys.exit(0 if $TP > $BEST_TP * 1.08 else 1)"; then BEST=$J; BEST_TP=$TP; else break; fi
      python3 -c "import sys; sys.exit(0 if $PEAK > ${WORLDKIT_VRAM_CAP:-0.90} * $VRAM_TOTAL else 1)" && { echo "  VRAM above the cap (${WORLDKIT_VRAM_CAP:-0.90}) → stop"; break; }
      (( RAMFREE < ${WORLDKIT_RAM_FREE_MIN:-20} )) && { echo "  system RAM below 20 % free → stop (each job holds its own copy of the scene)"; break; }
      (( PE >= FE )) && break
    done
    JOBS=$BEST; echo "→ $JOBS parallel job(s)" | tee -a "$OUT/tune.txt"
  fi
fi

# ------------------------------------------------------------------ 3. render
say "3/4 render frames $FS-$FE (every $EVERY) with $JOBS job(s)$([[ $LOOK == 1 ]] && echo ', look pass') → $FRAME_DIR"
T_RENDER0=$(now); PIDS=()
for (( k = 0; k < JOBS; k++ )); do
  GPU_SLOT=$k job "$OUT/logs/job_$k.log" -s "$FS" -e "$FE" -j "$EVERY" -a & PIDS+=($!)
  sleep 3   # stagger: the jobs don't race for the same first frame
done
FAIL=0; for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
T_RENDER=$(( $(now) - T_RENDER0 ))

# ------------------------------------------------------------------ 4. report
say "4/4 report"
python3 - "$OUT" "$FS" "$FE" "$JOBS" "$T_RENDER" "$QUALITY" "$HAS_NVIDIA" "$(( $(now) - T0 ))" "$SCALE" "$EVERY" <<'PY'
import csv, glob, json, os, re, sys
out, fs, fe, jobs, t_render, quality, has_gpu, total, scale, every = sys.argv[1:]
fs, fe, jobs, t_render = int(fs), int(fe), int(jobs), int(t_render)
meta = json.load(open(os.path.join(out, "scene.json")))
frame_dir = os.path.dirname(meta["pattern"])
step = int(every) if int(every) > 1 else (meta.get("frame_step", 1) or 1)
want = list(range(fs, fe + 1, step))
pref = os.path.basename(meta["pattern"]).split("#")[0]
digits = os.path.basename(meta["pattern"]).count("#")
def ok(f):
    p = os.path.join(frame_dir, f"{pref}{f:0{digits}d}.png")
    return os.path.exists(p) and os.path.getsize(p) > 0
done = [f for f in want if ok(f)]
missing = [f for f in want if f not in done]
times, gpu_line = [], ""
for log in sorted(glob.glob(os.path.join(out, "logs", "job_*.log"))):
    txt = open(log, errors="replace").read()
    times += [int(m) * 60 + float(s) for m, s in re.findall(r"Time: (\d+):(\d+\.\d+) \(Saving", txt)]
    gpu_line = gpu_line or next((l for l in txt.splitlines() if l.startswith("GPU ")), "")
util, mem = [], []
gl = os.path.join(out, "gpu_log.csv")
if os.path.exists(gl):
    for row in csv.reader(open(gl)):
        try:
            util.append(float(row[1])); mem.append(float(row[2]))
        except (IndexError, ValueError):
            pass
rendered_now = len(times)
lines = [
    "# Render report", "",
    f"- Scene: `{meta['scene']}` ({quality}), build {meta.get('build_s', '?')} s",
    f"- Resolution: {meta['res'][0]}x{meta['res'][1]}" + (f" at {scale} %" if scale else "") +
    f", engine {meta['engine']}, samples {meta.get('samples')}",
    f"- Device: {gpu_line[4:] if gpu_line else 'see logs'}",
    f"- Parallel jobs: {jobs}" + (" (auto-tuned, see tune.txt)" if os.path.exists(os.path.join(out, 'tune.txt')) else ""),
    "",
    "| Measure | Value |", "|---|---|",
    f"| Frames wanted / done / missing | {len(want)} / {len(done)} / {len(missing)} |",
    f"| Frames rendered this run | {rendered_now} |",
    f"| Render wall time | {t_render} s |",
    f"| Per frame, one job (avg render time) | {sum(times) / len(times):.1f} s |" if times else "| Per frame, one job | n/a |",
    f"| **Throughput (all jobs)** | **{t_render / rendered_now:.1f} s per frame** |" if rendered_now else "| Throughput | n/a |",
]
if util:
    lines += [f"| GPU utilisation mean / max | {sum(util) / len(util):.0f} % / {max(util):.0f} % |",
              f"| VRAM peak | {max(mem):.0f} MiB |"]
lines += ["", f"Total wall time: {total} s"]
if missing:
    lines += ["", f"**Missing frames** ({len(missing)}): {missing[:40]}{' …' if len(missing) > 40 else ''} — re-run to resume."]
open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
# ------------------------------------------------------------------ 5. still checks (CPU, a few seconds)
if [[ $STILLCHECK == 1 ]]; then
  say "5/5 still checks"
  PY=python3
  python3 -c "import numpy" 2>/dev/null || PY="$(ls "$(dirname "$(realpath "$BL")")"/*/python/bin/python3* 2>/dev/null | head -1)"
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
[[ $FAIL == 0 ]] || { echo "a render job failed: see $OUT/logs/job_*.log"; exit 1; }
