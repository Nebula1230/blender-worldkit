#!/usr/bin/env bash
# Runs ON the rented GPU machine (scripts/cloud.py launch uploads it with the run; the instance's onstart command
# fetches and starts it). Everything it needs comes from storage, everything it makes goes back there:
#
#   runs/<run>/run.json, code/*.bundle   -> the engine and project checkouts at the launched commits
#   engine-data/, projects/<job>/inputs/ -> $WORLDKIT_DATA and the project's untracked inputs (assets, caches)
#   runs/<run>/out/                      <-> outputs: pulled first (a restarted interruptible instance resumes,
#                                            job.py skips the frames on disk), pushed every WK_SYNC_EVERY seconds
#   runs/<run>/status.json, boot.log, job.log, DONE | FAILED
# status.json is a heartbeat: rewritten every WK_HEARTBEAT seconds (60) with the phase, the frame count, when this
# machine started and (at the end) when it ended. scripts/cloud.py watch destroys a machine whose heartbeat stops,
# and bills the run from those times.
# Then the instance destroys itself (Vast sets CONTAINER_ID and CONTAINER_API_KEY in every instance; WK_KEEP=1 keeps
# it for debugging). Env from the launch: WK_RUN, WK_BUCKET, RCLONE_CONFIG_WK_* (storage), WK_MAX_HOURS.
set -uo pipefail
W="${WK_WORKDIR:-/workspace}"
R="wk:${WK_BUCKET:?}/runs/${WK_RUN:?}"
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
  printf '{"run": "%s", "phase": "%s", "detail": "%s", "frames": %s, "time": "%s", "started": "%s", "ended": "%s", "host": "%s"}\n' \
    "$WK_RUN" "$(cat "$W/phase" 2>/dev/null)" "$(cat "$W/detail" 2>/dev/null)" "$(frames)" "$(now)" \
    "$(cat "$W/started")" "$(cat "$W/ended" 2>/dev/null)" "$(hostname)" > "$W/status.json"
  "${RCLONE[@]}" copyto "$W/status.json" "$R/status.json" || true
}
push_out() {
  [[ -d "$W/out" ]] && "${RCLONE[@]}" copy "$W/out" "$R/out" "${EXCL[@]}" || true
  [[ -f "$W/job.log" ]] && "${RCLONE[@]}" copyto "$W/job.log" "$R/job.log" || true
  "${RCLONE[@]}" copyto "$LOG" "$R/boot.log" || true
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
finish() {   # exit code
  local code="$1"
  FINISHING=1
  [[ -n "${SYNC_PID:-}" ]] && kill "$SYNC_PID" 2>/dev/null
  now > "$W/ended"
  status "$([[ $code == 0 ]] && echo done || echo failed)" "exit $code; pushing the outputs"
  push_out             # the heartbeat beats on meanwhile: a long final upload is not a dead machine to the guard
  [[ -n "${BEAT_PID:-}" ]] && kill "$BEAT_PID" 2>/dev/null
  echo "$code" > "$W/EXIT"
  "${RCLONE[@]}" copyto "$W/EXIT" "$R/$([[ $code == 0 ]] && echo DONE || echo FAILED)"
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
  push_out
  exit 143
}
trap on_exit EXIT
trap on_term TERM
trap 'exit 130' INT HUP

log "boot $WK_RUN on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
rm -f "$W/ended"
status boot "fetching the run"
( while sleep "${WK_HEARTBEAT:-60}"; do status; done ) &
BEAT_PID=$!
"${RCLONE[@]}" copyto "$R/run.json" "$W/run.json" || { log "no run.json at $R"; finish 2; }
"${RCLONE[@]}" copy "$R/code" "$W/code" || finish 2
eval "$(python3 - "$W/run.json" <<'PY'
import json, shlex, sys
d = json.load(open(sys.argv[1]))
v = {"ENGINE": d["engine"]["dir"], "ENGINE_BRANCH": d["engine"]["branch"], "ENGINE_SHA": d["engine"]["commit"],
     "PROJECT": d["project"]["dir"], "PROJECT_BRANCH": d["project"]["branch"], "PROJECT_SHA": d["project"]["commit"],
     "JOB_REL": d["job"], "DATA_PREFIX": d["data_prefix"], "INPUTS_PREFIX": d["inputs_prefix"],
     "INPUTS_ROOT": d["inputs_root"], "MAX_HOURS": d["max_hours"]}
for k, x in v.items():
    print(f"{k}={shlex.quote(str(x))}")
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

# ---- data and inputs
status data "engine data and project inputs"
mkdir -p "${WORLDKIT_DATA:?}" "$PROJECT/$INPUTS_ROOT"
"${RCLONE[@]}" copy "wk:$WK_BUCKET/$DATA_PREFIX" "$WORLDKIT_DATA" || finish 4
"${RCLONE[@]}" copy "wk:$WK_BUCKET/$INPUTS_PREFIX" "$PROJECT/$INPUTS_ROOT" || finish 4
log "data in $WORLDKIT_DATA ($(du -sh "$WORLDKIT_DATA" | cut -f1)), inputs in $PROJECT/$INPUTS_ROOT"

# ---- resume: whatever an earlier start of this run already pushed
mkdir -p "$W/out"
if [[ -n "$(rclone lsf "$R/out" --max-depth 1 2>/dev/null | head -1)" ]]; then
  "${RCLONE[@]}" copy "$R/out" "$W/out" || log "WARN could not pull the earlier outputs: those frames render again"
fi
log "resume: $(frames) frame(s) already done"

# ---- the job, with outputs streamed out while it runs
( while sleep "${WK_SYNC_EVERY:-120}"; do push_out; status running "$(tail -n 1 "$W/job.log" 2>/dev/null)"; done ) &
SYNC_PID=$!
status running "job.py $JOB_REL ${JOB_ARGS[*]}"
cd "$PROJECT" || finish 5
WORLDKIT_OUT_ROOT="$W/out" timeout --signal=INT --kill-after=300 "${MAX_HOURS}h" \
  python3 "$ENGINE/scripts/job.py" "$JOB" "${JOB_ARGS[@]}" > >(tee -a "$W/job.log") 2>&1
code=$?
[[ $code == 124 ]] && log "stopped at the time cap ($MAX_HOURS h): cloud.py launch --resume $WK_RUN continues it"
finish "$code"
