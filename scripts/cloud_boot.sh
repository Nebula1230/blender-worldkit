#!/usr/bin/env bash
# Runs ON the rented GPU machine (scripts/cloud.py launch uploads it with the run; the container's command,
# cloud.py boot_cmd, fetches it and becomes it: PID 1, in the foreground, so the container lives as long as this
# script). Everything it needs comes from storage, everything it makes goes back there:
#
#   runs/<run>/run.json, code/*.bundle   -> the engine and project checkouts at the launched commits
#   engine-data/, projects/<job>/inputs/ -> $WORLDKIT_DATA and the project's untracked inputs (assets, caches)
#   runs/<run>/out/                      <-> outputs: pulled first (a restarted interruptible instance resumes,
#                                            job.py skips the frames on disk), pushed every WK_SYNC_EVERY seconds
#   runs/<run>/status.json, boot.log, job.log, PUSHED (the outputs are final), DONE | FAILED
# status.json is a heartbeat: rewritten every WK_HEARTBEAT seconds (60) with the phase, the frame count, when this
# machine started and (at the end) when it ended. scripts/cloud.py watch destroys a machine whose heartbeat stops,
# and bills the run from those times.
# Then the instance destroys itself (Vast sets CONTAINER_ID and CONTAINER_API_KEY in every instance; WK_KEEP=1 keeps
# it for debugging). Env from the launch: WK_RUN, WK_BUCKET, RCLONE_CONFIG_WK_* (storage), WK_MAX_HOURS.
set -uo pipefail
W="${WK_WORKDIR:-/workspace}"
R="wk:${WK_BUCKET:?}/runs/${WK_RUN:?}"
# AI model files (ComfyUI's models/, the ai image only) come from and go to this cache in the bucket: not under the
# engine data prefix, which every machine copies whole at boot. 2026-12-04: every realism machine spent 15-25 paid
# minutes downloading Wan from Hugging Face (the 14B fp16 alone is ~32 GB); from the bucket it takes minutes.
WK_MODEL_CACHE="${WK_MODEL_CACHE:-wk:$WK_BUCKET/model-cache}"
COMFY_MODELS="${WORLDKIT_TOOLS:-/opt/worldkit/tools}/ComfyUI/models"
MODEL_FILES=(--include "*.safetensors" --include "*.pth" --include "*.ckpt" --include "*.pt" --include "*.bin"
             --include "*.onnx" --include "*.gguf")
LOG="$W/boot.log"
mkdir -p "$W" && cd "$W" || exit 1
exec > >(tee -a "$LOG") 2>&1
RCLONE=(rclone --transfers 16 --checkers 32 --retries 5 --low-level-retries 20 --stats 0 -q)
EXCL=(--exclude "*.blend" --exclude "*.blend1" --exclude "**/__pycache__/**")
now() { date -u +%FT%TZ; }
log() { echo "[$(now)] $*"; }
frames() { find "$W/out" -type f \( -name '*.png' -o -name '*.exr' -o -name '*.jpg' \) 2>/dev/null | wc -l; }
[[ -f "$W/started" ]] || now > "$W/started"          # this machine's first boot (kept across restarts)
status() {   # [phase [detail]]: no argument = heartbeat (same phase and detail, fresh time)
  [[ $# -ge 1 ]] && echo "$1" > "$W/phase"
  [[ $# -ge 2 ]] && printf '%s' "${2//\"/\'}" | tr -d '\n\\' | cut -c1-200 > "$W/detail"
  printf '{"run": "%s", "phase": "%s", "detail": "%s", "frames": %s, "time": "%s", "started": "%s", "ended": "%s", "host": "%s", "budget": "%s"}\n' \
    "$WK_RUN" "$(cat "$W/phase" 2>/dev/null)" "$(cat "$W/detail" 2>/dev/null)" "$(frames)" "$(now)" \
    "$(cat "$W/started")" "$(cat "$W/ended" 2>/dev/null)" "$(hostname)" \
    "$(tr -d '\n"\\' 2>/dev/null < "$W/budget" | cut -c1-200)" > "$W/status.json"
  "${RCLONE[@]}" copyto "$W/status.json" "$R/status.json" || true
}
push_out() {   # [live]: while the job runs, files still being written (logs, a frame mid-save) change under the
  # upload and fail its checksum: skip the check and the retries then (the next push, and the final one, carry them);
  # the final push, with the job stopped, keeps every check
  local live=()
  [[ "${1:-}" == live ]] && live=(--ignore-checksum --local-no-check-updated --retries 1)
  [[ -d "$W/out" ]] && "${RCLONE[@]}" copy "$W/out" "$R/out" "${EXCL[@]}" "${live[@]}" || true
  # the logs grow while they upload, even in the final push (this script and rclone itself write to boot.log): never
  # checksum them
  local grow=(--ignore-checksum --local-no-check-updated)
  [[ -f "$W/job.log" ]] && "${RCLONE[@]}" copyto "$W/job.log" "$R/job.log" "${grow[@]}" || true
  "${RCLONE[@]}" copyto "$LOG" "$R/boot.log" "${grow[@]}" || true
}
send_mail() {   # exit code: the run-end email, from this machine (WK_MAIL set by launch; no settings = none sent)
  local code="$1" result="DONE" why gpu dur="" cost="" logf
  [[ -n "${WK_MAIL:-}" && -f "$W/mail.py" ]] || return 0
  [[ $code == 0 ]] || result="FAILED"
  case "$code" in
    0) why="the job succeeded" ;;
    124) why="stopped at the time cap (${MAX_HOURS:-?} h): cloud.py launch --resume $WK_RUN continues it" ;;
    2) why="could not fetch the run (run.json or code bundles)" ;;
    3) why="the code checkout failed" ;;
    4) why="could not fetch the engine data or project inputs" ;;
    5) why="the project folder is missing" ;;
    9|130|129) why="the boot script stopped unexpectedly" ;;
    *) why="job.py exited with $code (a failed shot or build: see the log below)" ;;
  esac
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  dur="$(python3 -c 'import sys,datetime as d; f=lambda x: d.datetime.fromisoformat(x.replace("Z","+00:00")); s=(f(sys.argv[2])-f(sys.argv[1])).total_seconds(); print(f"{int(s//3600)} h {int(s%3600//60):02d} min" + (f" (~${float(sys.argv[3])*s/3600:.2f} compute)" if sys.argv[3] else ""))' \
        "$(cat "$W/started")" "$(cat "$W/ended")" "${WK_PRICE:-}" 2>/dev/null)"
  logf="$W/job.log"; [[ -s "$logf" ]] || logf="$LOG"
  {
    echo "Run:      $WK_RUN"
    echo "Result:   $result: $why (exit $code)"
    echo "Machine:  $(hostname)${gpu:+, $gpu}${CONTAINER_ID:+, Vast instance $CONTAINER_ID}: $([[ "${WK_KEEP:-0}" == 1 ]] && echo "kept (WK_KEEP=1), destroy it yourself" || echo "destroying itself now")"
    echo "Time:     $(cat "$W/started") -> $(cat "$W/ended")${dur:+, $dur}"
    [[ -s "$W/job_started" ]] && echo "Setup:    $(python3 -c 'import sys,datetime as d; f=lambda x: d.datetime.fromisoformat(x.replace("Z","+00:00")); print(f"{(f(sys.argv[2])-f(sys.argv[1])).total_seconds()/60:.0f} min before the job started (boot, image, data, model cache)")' "$(cat "$W/started")" "$(cat "$W/job_started")" 2>/dev/null)"
    echo "Frames:   $(frames)"
    echo "Outputs:  bucket $WK_BUCKET, runs/$WK_RUN/out (logs: boot.log, job.log)"
    echo "Fetch:    python3 scripts/cloud.py fetch $WK_RUN"
    echo
    echo "---- last 40 lines of $(basename "$logf")"
    tail -n 40 "$logf" 2>/dev/null
  } | timeout 90 python3 "$W/mail.py" "[worldkit] $result $WK_RUN" || log "the run-end email was not sent"
}
self_destroy() {   # the log is uploaded once more first: nothing after the DELETE gets out
  if [[ "${WK_KEEP:-0}" == 1 ]]; then log "WK_KEEP=1: instance kept"
  elif [[ -z "${CONTAINER_ID:-}" || -z "${CONTAINER_API_KEY:-}" ]]; then log "not on Vast (no CONTAINER_ID/CONTAINER_API_KEY): nothing to destroy"
  else log "destroying instance $CONTAINER_ID"; fi
  "${RCLONE[@]}" copyto "$LOG" "$R/boot.log" || true
  [[ "${WK_KEEP:-0}" != 1 && -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]] || return 0
  curl -fsS -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" -d '{}' \
    "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" \
    || curl -fsS -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" -H "Content-Type: application/json" \
         -d '{"state": "stopped"}' "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" \
    || log "self-destroy refused: cloud.py status/fetch destroys finished runs from the laptop"
}
models_in() {    # the cached model files into ComfyUI before the job: its setup then finds them ("have ...")
  [[ -d "$COMFY_MODELS" ]] || return 0
  local want=("${MODEL_FILES[@]}")
  if [[ -n "${MODELS_PLAN:-}" ]]; then   # only the files the run's passes load (run.json "models", cloud.py model_plan)
    [[ -s "$MODELS_PLAN" ]] || { log "model cache: the run loads no model"; return 0; }
    want=()
    while read -r f; do [[ -n "$f" ]] && want+=(--include "/$f" --include "**/$f"); done < "$MODELS_PLAN"
  fi
  "${RCLONE[@]}" copy "$WK_MODEL_CACHE" "$COMFY_MODELS" "${want[@]}" \
    && log "model cache: ComfyUI models now $(du -sh "$COMFY_MODELS" 2>/dev/null | cut -f1)" \
    || log "model cache: not reachable (the setup downloads what it needs)"
  # the realism pass's measured speed per card, shared: a known card skips calibrating, launch ranks cards by it
  "${RCLONE[@]}" copyto "$WK_MODEL_CACHE/realism_bench.json" "$W/realism_bench.json" 2>/dev/null || true
  export WORLDKIT_REALISM_BENCH="$W/realism_bench.json"
}
models_out() {   # model files this machine downloaded and the cache lacks: put there for the next machine
  [[ -d "$COMFY_MODELS" ]] || return 0
  # capped (WK_MODEL_UPLOAD_S, 15 min): the outputs are already pushed, a slow upload must not keep the machine paid
  timeout "${WK_MODEL_UPLOAD_S:-900}" "${RCLONE[@]}" copy "$COMFY_MODELS" "$WK_MODEL_CACHE" --ignore-existing \
    --min-size 1M "${MODEL_FILES[@]}" || log "model cache: upload failed or cut (the next machine downloads those again)"
  [[ -s "$W/realism_bench.json" ]] || return 0
  # merged into the shared one (another machine may have added a card meanwhile): this machine's entries win
  "${RCLONE[@]}" copyto "$WK_MODEL_CACHE/realism_bench.json" "$W/realism_bench.shared.json" 2>/dev/null || true
  python3 - "$W/realism_bench.shared.json" "$W/realism_bench.json" <<'PY' || return 0
import json, sys
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}
shared, mine = load(sys.argv[1]), load(sys.argv[2])
shared.update(mine)
json.dump(shared, open(sys.argv[1], "w"), indent=1)
PY
  "${RCLONE[@]}" copyto "$W/realism_bench.shared.json" "$WK_MODEL_CACHE/realism_bench.json" \
    || log "model cache: realism_bench.json not uploaded"
}
finish() {   # exit code
  local code="$1"
  FINISHING=1
  [[ -n "${SYNC_PID:-}" ]] && kill "$SYNC_PID" 2>/dev/null
  now > "$W/ended"
  status "$([[ $code == 0 ]] && echo done || echo failed)" "exit $code; pushing the outputs"
  push_out             # the heartbeat beats on meanwhile: a long final upload is not a dead machine to the guard
  # the outputs are complete in storage from here: PUSHED lets `cloud.py fetch` import them even when the machine
  # dies before DONE (2026-12-04: a run was killed during the model-cache upload, 17 min after its job ended, and
  # its finished frames looked unfinished)
  echo "$code" > "$W/EXIT"
  "${RCLONE[@]}" copyto "$W/EXIT" "$R/PUSHED" || true
  status "$([[ $code == 0 ]] && echo done || echo failed)" "exit $code; outputs pushed, caching the models"
  models_out
  [[ -n "${BEAT_PID:-}" ]] && kill "$BEAT_PID" 2>/dev/null
  echo "$code" > "$W/EXIT"
  "${RCLONE[@]}" copyto "$W/EXIT" "$R/$([[ $code == 0 ]] && echo DONE || echo FAILED)"
  send_mail "$code"
  self_destroy
  exit "$code"
}

# Every way out ends the machine: a crash of this script (an error outside the finish calls, a signal) runs finish
# too, so the machine is not left renting with an orphaned heartbeat that keeps it looking alive. SIGTERM is the
# exception: that is the host or Vast stopping the container (an outbid interruptible, a stop from the laptop), and a
# stopped container restarts with this script and resumes: push what is done, no self-destroy.
FINISHING=0
on_exit() {
  local code=$?
  [[ $FINISHING == 1 ]] && return
  log "boot script ended unexpectedly (exit $code)"
  finish "$(( code == 0 ? 9 : code ))"
}
on_term() {
  FINISHING=1
  log "SIGTERM: the container is being stopped; outputs pushed, no self-destroy (a restart resumes the run)"
  [[ -n "${SYNC_PID:-}" ]] && kill "$SYNC_PID" 2>/dev/null
  [[ -n "${BEAT_PID:-}" ]] && kill "$BEAT_PID" 2>/dev/null
  status stopped "SIGTERM"
  push_out live
  exit 143
}
trap on_exit EXIT
trap on_term TERM
trap 'exit 130' INT HUP

"${RCLONE[@]}" copyto "$R/mail.py" "$W/mail.py" 2>/dev/null || rm -f "$W/mail.py"   # the run-end email's sender
log "boot $WK_RUN on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
rm -f "$W/ended"
# a resumed run is running again: the markers an earlier machine of it left no longer hold
"${RCLONE[@]}" deletefile "$R/PUSHED" 2>/dev/null || true
"${RCLONE[@]}" deletefile "$R/FAILED" 2>/dev/null || true
status boot "fetching the run"
( while sleep "${WK_HEARTBEAT:-60}"; do status; done ) &
BEAT_PID=$!
"${RCLONE[@]}" copyto "$R/run.json" "$W/run.json" || { log "no run.json at $R"; finish 2; }
"${RCLONE[@]}" copy "$R/code" "$W/code" || finish 2
eval "$(python3 - "$W/run.json" <<'PY'
import json, re, shlex, sys
d = json.load(open(sys.argv[1]))
v = {"ENGINE": d["engine"]["dir"], "ENGINE_BRANCH": d["engine"]["branch"], "ENGINE_SHA": d["engine"]["commit"],
     "PROJECT": d["project"]["dir"], "PROJECT_BRANCH": d["project"]["branch"], "PROJECT_SHA": d["project"]["commit"],
     "JOB_REL": d["job"], "DATA_PREFIX": d["data_prefix"], "INPUTS_PREFIX": d["inputs_prefix"],
     "INPUTS_ROOT": d["inputs_root"], "MAX_HOURS": d["max_hours"], "MODE": d.get("mode", "final"),
     "BUDGET": d.get("budget") or ""}
args = d["job_args"]
for k, flag in (("EVERY", "--every"), ("ONLY", "--only")):     # the budget check counts the frames this job wants
    v[k] = args[args.index(flag) + 1] if flag in args[:-1] else ""
v["NO_RENDER"] = "1" if "--after-only" in args else ""        # ... and none when the job only runs its after step
v["INPUTS"] = "1" if d.get("inputs", True) else ""            # what to pull (cloud.py data_plan): project inputs,
v["DATA_PLAN"] = ""                                            # and the data units (absent: the whole data folder)
if "data" in d:
    v["DATA_PLAN"] = sys.argv[1] + ".data"
    with open(v["DATA_PLAN"], "w") as fh:
        fh.write("".join(u + "\n" for u in d["data"]))
v["MODELS_PLAN"] = ""                                          # model cache files (absent: all of them)
if "models" in d:
    v["MODELS_PLAN"] = sys.argv[1] + ".models"
    with open(v["MODELS_PLAN"], "w") as fh:
        fh.write("".join(f + "\n" for f in d["models"]))
for k, x in v.items():
    print(f"{k}={shlex.quote(str(x))}")
for k, x in (d.get("env") or {}).items():                        # cloud.py launch --env K=V: for the job
    if re.match(r"^[A-Z_][A-Z0-9_]*$", k) and not k.startswith(("WK_", "RCLONE_", "CONTAINER_", "VAST_", "PATH", "HOME")):
        print(f"export {k}={shlex.quote(str(x))}")
print("JOB_ARGS=(" + " ".join(shlex.quote(a) for a in d["job_args"]) + ")")
PY
)" || finish 2
ENGINE="$W/$ENGINE"; PROJECT="$W/$PROJECT"; JOB="$PROJECT/$JOB_REL"

# ---- code: clones of the bundles at the launched commits (codecheck then sees a checkout level with its upstream)
clone() {   # side dir branch sha
  if [[ ! -d "$2/.git" ]]; then git clone -q -b "$3" "$W/code/$1.bundle" "$2" || finish 3; fi
  [[ "$(git -C "$2" rev-parse HEAD)" == "$4" ]] || { log "$1 checkout is not at $4"; finish 3; }
  log "code $1 $(git -C "$2" rev-parse --short=12 HEAD) on $3"
}
clone engine "$ENGINE" "$ENGINE_BRANCH" "$ENGINE_SHA"
clone project "$PROJECT" "$PROJECT_BRANCH" "$PROJECT_SHA"

# ---- data and inputs: only what the run reads (run.json "data" / "inputs", cloud.py data_plan). 2026-12-08: every
# run pulled the whole data folder (9.3 GB) and the inputs, an upscale of seeded frames included
status data "engine data and project inputs"
mkdir -p "${WORLDKIT_DATA:?}" "$PROJECT/$INPUTS_ROOT"
pull_data_all() { "${RCLONE[@]}" copy "wk:$WK_BUCKET/$DATA_PREFIX" "$WORLDKIT_DATA" || finish 4; }
if [[ -n "$DATA_PLAN" ]]; then
  if [[ -s "$DATA_PLAN" ]]; then           # a unit is a file or a folder: both rules, then nothing else
    { while read -r u; do [[ -n "$u" ]] && printf '+ /%s\n+ /%s/**\n' "$u" "$u"; done < "$DATA_PLAN"; echo '- **'; } \
      > "$DATA_PLAN.filter"
    "${RCLONE[@]}" copy "wk:$WK_BUCKET/$DATA_PREFIX" "$WORLDKIT_DATA" --filter-from "$DATA_PLAN.filter" || finish 4
  fi
  export WORLDKIT_DATA_PARTIAL=1 WORLDKIT_DATA_PLAN="$DATA_PLAN"   # a build outside the plan stops: DATA MISSING
  log "data: $(grep -c . "$DATA_PLAN" || true) unit(s) of the run's plan ($(du -sh "$WORLDKIT_DATA" | cut -f1))"
else
  pull_data_all
  log "data: everything ($(du -sh "$WORLDKIT_DATA" | cut -f1))"
fi
if [[ -n "$INPUTS" ]]; then
  "${RCLONE[@]}" copy "wk:$WK_BUCKET/$INPUTS_PREFIX" "$PROJECT/$INPUTS_ROOT" || finish 4
  log "inputs in $PROJECT/$INPUTS_ROOT"
else
  log "inputs: not needed (nothing is built)"
fi
models_in

# ---- resume: whatever an earlier start of this run already pushed
mkdir -p "$W/out"
if [[ -n "$(rclone lsf "$R/out" --max-depth 1 2>/dev/null | head -1)" ]]; then
  "${RCLONE[@]}" copy "$R/out" "$W/out" || log "WARN could not pull the earlier outputs: those frames render again"
fi
log "resume: $(frames) frame(s) already done"
# files that came from --seed (cloud.py seed_outputs): already on the laptop, left out of the results archive
if "${RCLONE[@]}" copyto "$R/seeded.txt" "$W/seeded.txt" 2>/dev/null; then
  export WORLDKIT_SEEDED="$W/seeded.txt"
  log "seeded: $(grep -c . "$W/seeded.txt") file(s) (not packed again)"
fi

# ---- the job, with outputs streamed out while it runs; every WK_BUDGET_EVERY s (300) the run's projected cost
# against its budget (scripts/budget.py: warns at 80 % and 100 % by email from here, never stops the run)
budget_check() {
  [[ -n "$BUDGET" && -n "${WK_PRICE:-}" ]] || return 0
  python3 "$ENGINE/scripts/budget.py" check --out-root "$W/out" --mode "$MODE" --job "$JOB" --price "$WK_PRICE" \
    --budget "$BUDGET" --state "$W/budget_state.json" --log "$W/job.log" --tick "${WK_BUDGET_EVERY:-300}" \
    ${EVERY:+--every "$EVERY"} ${ONLY:+--only "$ONLY"} ${NO_RENDER:+--no-render} ${WK_MAIL:+--mail "$W/mail.py"} \
    > "$W/budget.tmp" 2> >(while read -r l; do log "$l"; done) && mv "$W/budget.tmp" "$W/budget"
}
( last_b=0
  while sleep "${WK_SYNC_EVERY:-120}"; do
    push_out live
    if (( $(date +%s) - last_b >= ${WK_BUDGET_EVERY:-300} )); then budget_check || true; last_b=$(date +%s); fi
    status running "$(tail -n 1 "$W/job.log" 2>/dev/null)"
  done ) &
SYNC_PID=$!
status running "job.py $JOB_REL ${JOB_ARGS[*]}"
now > "$W/job_started"   # the run-end email: the setup before it (boot, image, data) is paid time with no work
cd "$PROJECT" || finish 5
run_job() {
  WORLDKIT_OUT_ROOT="$W/out" timeout --signal=INT --kill-after=300 "${MAX_HOURS}h" \
    python3 "$ENGINE/scripts/job.py" "$JOB" "${JOB_ARGS[@]}" > >(tee -a "$W/job.log") 2>&1
}
run_job
code=$?
# a build touched data outside the plan (worldkit/datadeps.py check_partial): pull everything, run again (the frames
# done stay; the build redoes with the data it needs) rather than render a scene that fell back on something
if [[ -n "${WORLDKIT_DATA_PARTIAL:-}" ]] && grep -rqs "DATA MISSING" "$W/job.log" "$W/out"; then
  log "a build needed data outside the run's plan ($(grep -rhos 'DATA MISSING.*' "$W/job.log" "$W/out" | head -1)):"\
" pulling the whole data folder and running the job again"
  status data "the whole data folder (the plan missed some)"
  pull_data_all
  unset WORLDKIT_DATA_PARTIAL WORLDKIT_DATA_PLAN
  run_job
  code=$?
fi
[[ $code == 124 ]] && log "stopped at the time cap ($MAX_HOURS h): cloud.py launch --resume $WK_RUN continues it"
finish "$code"
