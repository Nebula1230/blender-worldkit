#!/usr/bin/env bash
# Render any worldkit scene at full GPU throughput: build once, render with N self-balancing jobs.
#
#   scripts/render_scene.sh SCENE.py [--out DIR] [--quality gpu_final|gpu_fast|gpu_max|gpu_hero|gpu_preview|final|preview]
#                           [--frames A-B] [--every N] [--jobs N|auto] [--scale PCT] [--rebuild] [--build-only] [--cpu]
#                           [--look] [--stillcheck] [-- scene args...]
#
# 1. build     SCENE.py's build(quality, args) runs ONCE → OUT/scene.blend (+ scene.json, build.log).
#              Reused on the next run unless --rebuild (resume after a crash costs nothing). A build of the same
#              shot under another mode (out/<name>/{look,preview,final}/<shot>) with the same build key (scene
#              files, args, quality, build env: scripts/buildkey.py) is hard-linked instead of rebuilt.
# 2. plan     --jobs auto (default on a GPU): scripts/gpuplan.py reads the build's VRAM estimate (or a measured
#              peak from an earlier run) and the machine, and decides how many renders fit per card. Only when
#              more than one fits does it probe: 3 frames per job with 1..fit parallel jobs (never a count that
#              cannot fit), keeping the best frames/minute under the VRAM cap. Each job is pinned to the card
#              with the most room (WORLDKIT_GPU_SLOTS=0,1,0 forces the cards).
# 3. render    N Blender processes open scene.blend and render the whole range; each frame is claimed
#              with a placeholder file, so jobs balance themselves and nothing renders twice.
#              Empty placeholders left by a crash are removed first, so a re-run resumes.
#              Out of GPU memory (Cycles/CUDA/OptiX messages in the job logs): the frames being rendered and the
#              empty placeholders are removed, one render is dropped from that card and the missing frames are
#              rendered again; still out of memory with 1 render → exit 75 (OUT/oom.txt, REPORT.md).
# 4. report    OUT/REPORT.md: GPU, jobs, seconds per frame (per job and throughput), GPU utilisation,
#              VRAM peak, missing frames. OUT/gpu_log.csv: nvidia-smi every 2 s. The measured VRAM per render
#              goes to OUT/scene.json and OUT/../vram_history.json (the next plan prefers it to the estimate).
# 5. stills    (--look / --stillcheck) post/stillcheck.py on the frames: OUT/STILLCHECK.md + stillcheck.json.
#
# --every N    render every Nth frame only (preview stills across a shot).
# --build-only stop after step 1 (job.py builds the next shot on the CPU while this one renders on the GPU).
# --cpu        allow a gpu_* scene on the CPU (WORLDKIT_ALLOW_CPU=1): laptop tests, with --scale 25.
# --look       a fast art-direction pass: ~360x640 (33 % of 1080x1920), 16 samples (clamped, no adaptive stop) + denoiser, no motion blur,
#              every 15th frame, the planned job count (no tuning probe), then the still checks. Overrides: --every, --jobs,
#              WORLDKIT_LOOK_SCALE (% of 1080x1920), WORLDKIT_LOOK_SPP. Applied at render time: the build is
#              the normal one (same scene.blend as a preview of the same quality).
# --stillcheck run the still checks after rendering (job.py --preview does).
# BLENDER=/path overrides the Blender binary; WORLDKIT_FRAME_PATTERN overrides OUT/frames/f_####.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# -ge 1 && "$1" != -* ]] || { sed -n 2,36p "$0"; exit 2; }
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
    -h|--help) sed -n 2,36p "$0"; exit 0;;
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
spp = int(os.environ.get("WORLDKIT_LOOK_SPP", "16"))
if r.engine == "CYCLES":
    c = sc.cycles
    c.samples = spp
    c.use_adaptive_sampling = False                       # every pixel gets all its samples (no early stop)
    c.sample_clamp_indirect = 1.0                         # no fireflies (single white pixels) at low sample counts
    c.use_denoising = True
    if hasattr(c, "denoiser"):
        c.denoiser = "OPENIMAGEDENOISE"
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(c, "denoising_prefilter"):
        c.denoising_prefilter = "ACCURATE"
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
GP="$REPO/scripts/gpuplan.py"
LOOKFLAG=(); [[ $LOOK == 1 ]] && LOOKFLAG=(--look)
HAS_GPU=$HAS_NVIDIA                      # WORLDKIT_HW_PROFILE (tests, what-if) plans for a described machine
[[ -n "${WORLDKIT_HW_PROFILE:-}" ]] && { (( $(python3 "$GP" --count) > 0 )) && HAS_GPU=1 || HAS_GPU=0; }

# ------------------------------------------------------------------ telemetry
TEL_PID=""; APPS_PID=""
BLEND="$OUT/scene.blend"
if [[ $HAS_NVIDIA == 1 ]]; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,index --format=csv,noheader,nounits -l 2 \
    >> "$OUT/gpu_log.csv" 2>/dev/null &
  TEL_PID=$!
  # per-process VRAM of this scene's render jobs (empty in containers that hide host PIDs: the report then
  # falls back to the card total)
  ( while :; do
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
        while IFS=', ' read -r pid mem; do
          grep -aqs -- "$BLEND" "/proc/$pid/cmdline" 2>/dev/null && echo "$pid,$mem"
        done
      sleep 2
    done ) >> "$OUT/gpu_apps.csv" 2>/dev/null &
  APPS_PID=$!
fi
cleanup() { for p in $TEL_PID $APPS_PID; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# ------------------------------------------------------------------ 1. build
REUSED=0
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
elif [[ $REUSED == 0 ]]; then
  say "1/4 build: reusing $BLEND (--rebuild to rebuild)"
fi
[[ $BUILD_ONLY == 1 ]] && { say "build only: $BLEND ready"; exit 0; }
read -r FS FE PATTERN RQ < <(python3 -c "
import json,sys; m=json.load(open(sys.argv[1])); print(m['frame_start'], m['frame_end'], m['pattern'], m.get('render_quality', '-'))" "$OUT/scene.json")
# a build reused from another quality: the jobs apply this quality's resolution/samples/bounces at render time
[[ "$RQ" != - ]] && export WORLDKIT_RENDER_QUALITY="$RQ"
if [[ -n "$FRAMES" ]]; then FS="${FRAMES%-*}"; FE="${FRAMES#*-}"; fi
FRAME_DIR="$(dirname "$PATTERN")"; mkdir -p "$FRAME_DIR"
# empty placeholders = frames claimed by a job that died: free them so this run renders them
find "$FRAME_DIR" -maxdepth 1 -type f -size 0 -delete

NGPU=0; [[ $HAS_NVIDIA == 1 ]] && NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
[[ -n "${WORLDKIT_HW_PROFILE:-}" ]] && NGPU=$(python3 "$GP" --count)
SLOTS=()                                 # card of each render job (gpuplan: the most room first)
job() {   # job LOG [extra blender args...] : one render process over the current range
  local log="$1"; shift
  # several GPUs (e.g. T4 x2): pin each job to one card (the plan's SLOTS, else round-robin), so jobs don't
  # share a card's VRAM (WORLDKIT_PIN_GPUS=0 lets every job use every card, Blender's default)
  local pin=()
  if (( NGPU > 1 )) && [[ "${WORLDKIT_PIN_GPUS:-1}" != 0 ]]; then
    pin=(env CUDA_VISIBLE_DEVICES=${SLOTS[${GPU_SLOT:-0}]:-$(( ${GPU_SLOT:-0} % NGPU ))})
  fi
  "${pin[@]}" "$BL" -b -y "$BLEND" --python-exit-code 1 --python "$REPO/worldkit/render.py" "${LOOK_ARGS[@]}" "$@" -- device $SCALE > "$log" 2>&1
}

# ------------------------------------------------------------------ 2. tune
PLAN_WHY=""
if [[ "$JOBS" == auto ]]; then
  if [[ $HAS_GPU == 0 || "${WORLDKIT_ALLOW_CPU:-0}" == 1 ]]; then
    JOBS=1; say "2/4 tune: CPU run → 1 job"
  else
    eval "$(python3 "$GP" --shot "$OUT" "${LOOKFLAG[@]}")"
    IFS=, read -ra SLOTS <<< "$PLAN_SLOTS"
    say "2/4 plan: $PLAN_WHY"
    echo "plan: $PLAN_WHY; cards ${PLAN_SLOTS:-none}" >> "$OUT/tune.txt"
  fi
fi
if [[ "$JOBS" == auto && "${PLAN_PROBE_HI:-0}" -le 1 ]]; then
  JOBS=$PLAN_JOBS
elif [[ "$JOBS" == auto ]]; then
  if :; then
    say "2/4 tune: probing 1..$PLAN_PROBE_HI parallel jobs (3 frames each; more would not fit)"
    BEST=1; BEST_TP=0
    for J in $(seq 1 "$PLAN_PROBE_HI"); do
      P="$OUT/probe/j$J"; rm -rf "$P"; mkdir -p "$P"
      PEAK_FILE="$P/peak"; echo 0 > "$PEAK_FILE"
      echo 100 > "$P/ramfree"
      ( [[ $HAS_NVIDIA == 1 ]] || exit 0
        while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1 | tr -d ' ')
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
      python3 -c "import sys; sys.exit(0 if $VRAM_TOTAL and $PEAK > ${WORLDKIT_VRAM_CAP:-0.90} * $VRAM_TOTAL else 1)" && { echo "  VRAM above the cap (${WORLDKIT_VRAM_CAP:-0.90}) → stop"; break; }
      (( RAMFREE < ${WORLDKIT_RAM_FREE_MIN:-20} )) && { echo "  system RAM below 20 % free → stop (each job holds its own copy of the scene)"; break; }
      (( PE >= FE )) && break
    done
    JOBS=$BEST; echo "→ $JOBS parallel job(s)" | tee -a "$OUT/tune.txt"
  fi
elif [[ $HAS_GPU == 1 && "${WORLDKIT_ALLOW_CPU:-0}" != 1 ]]; then   # a fixed count: only choose the cards
  eval "$(python3 "$GP" --shot "$OUT" --jobs "$JOBS" "${LOOKFLAG[@]}")"
  IFS=, read -ra SLOTS <<< "$PLAN_SLOTS"
fi

# ------------------------------------------------------------------ 3. render
T_RENDER0=$(now); ATTEMPT=0; OOM_STOP=0; JOBS0=$JOBS
while :; do
  say "3/4 render frames $FS-$FE (every $EVERY) with $JOBS job(s)$([[ $LOOK == 1 ]] && echo ', look pass')$( (( ${#SLOTS[@]} )) && echo " on card(s) $(IFS=,; echo "${SLOTS[*]:0:$JOBS}")") → $FRAME_DIR"
  PIDS=()
  for (( k = 0; k < JOBS; k++ )); do
    GPU_SLOT=$k job "$OUT/logs/job_$k.log" -o "$PATTERN" -s "$FS" -e "$FE" -j "$EVERY" -a & PIDS+=($!)
    sleep "${WORLDKIT_STAGGER_S:-3}"   # stagger: the jobs don't race for the same first frame
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
  [[ $HAS_GPU == 1 ]] || break
  # out of GPU memory? remove the frames it hit + empty placeholders, one render fewer on that card, resume
  eval "$(python3 "$GP" --oom-scan "$OUT" --slots "$(IFS=,; echo "${SLOTS[*]:0:$JOBS}")" --archive "oom_try$ATTEMPT" "${LOOKFLAG[@]}")"
  [[ "$OOM" == 1 ]] || break
  ATTEMPT=$(( ATTEMPT + 1 ))
  if (( JOBS > 1 )); then
    echo "$(date '+%F %T') out of GPU memory with $JOBS render(s) (card(s) $OOM_CARDS, $OOM_EVENTS message(s), frames ${OOM_FRAMES:-?} removed) → $(( JOBS - 1 )) render(s), resuming the missing frames" | tee -a "$OUT/oom.txt"
    JOBS=$(( JOBS - 1 )); IFS=, read -ra SLOTS <<< "$NEW_SLOTS"
  else
    echo "$(date '+%F %T') out of GPU memory with 1 render (frames ${OOM_FRAMES:-?}): this shot does not fit this GPU as built. Lower the texture resolution (e.g. 2k), the samples or the geometry, or use a larger card." | tee -a "$OUT/oom.txt"
    OOM_STOP=1; break
  fi
done
T_RENDER=$(( $(now) - T_RENDER0 ))

# ------------------------------------------------------------------ 4. report
say "4/4 report"
if [[ $HAS_NVIDIA == 1 ]]; then
  WORLDKIT_HW_PROFILE= python3 "$GP" --record "$OUT" --t0 "$T_RENDER0" --slots "$(IFS=,; echo "${SLOTS[*]:0:$JOBS}")" "${LOOKFLAG[@]}" || true
fi
python3 - "$OUT" "$FS" "$FE" "$JOBS" "$T_RENDER" "$QUALITY" "$HAS_NVIDIA" "$(( $(now) - T0 ))" "$SCALE" "$EVERY" "$PLAN_WHY" "$JOBS0" <<'PY'
import csv, glob, json, os, re, sys
out, fs, fe, jobs, t_render, quality, has_gpu, total, scale, every, plan_why, jobs0 = sys.argv[1:]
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
est, bd = meta.get("vram_estimate_mb"), meta.get("vram_breakdown") or {}
if est:
    parts = ", ".join(f"{k[:-3]} {v}" for k, v in bd.items() if k.endswith("_mb") and v)
    lines += ["", f"- VRAM per render: estimate {est} MiB ({parts})" +
              (f", measured {meta['vram_measured_mb']} MiB ({(meta.get('vram_measured') or {}).get('source')})"
               if meta.get("vram_measured_mb") else "")]
if plan_why:
    lines += [f"- Plan: {plan_why}"]
oomf = os.path.join(out, "oom.txt")
if os.path.exists(oomf):
    ev = [l.strip() for l in open(oomf) if l.strip()]
    lines += ["", f"**Out of GPU memory** ({len(ev)} event(s) in oom.txt; started with {jobs0} render(s), "
              f"finished with {jobs}):"] + [f"- {l}" for l in ev[-5:]]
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
[[ $OOM_STOP == 0 ]] || { echo "out of GPU memory even with 1 render: see $OUT/oom.txt"; exit 75; }
[[ $FAIL == 0 ]] || { echo "a render job failed: see $OUT/logs/job_*.log"; exit 1; }
