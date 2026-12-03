#!/usr/bin/env bash
# Install every tool and download every model ONCE, on a cheap CPU machine (e.g. switch a Lightning Studio to a CPU
# machine: its disk persists), so the GPU machine never pays GPU prices for downloads. Then switch back to the GPU.
#
#   bash scripts/prefetch_all.sh              # everything below (re-runnable: finished steps are skipped)
#   bash scripts/prefetch_all.sh --list       # what would run, and the disk it needs
#   bash scripts/prefetch_all.sh --only comfyui,wan,trellis
#   bash scripts/prefetch_all.sh --personal   # a personal, non-commercial project: also the non-commercial tools (mocap)
#   bash scripts/prefetch_all.sh --strict     # exit 1 when a step fails (container builds: no half-installed image)
#
# Steps (approximate disk):
#   core      Blender 4.5, extensions, MakeHuman packs, CMU clips, RIFE, ffmpeg      gpu_cloud_setup.sh      ~1 GB
#   comfyui   ComfyUI + Manager                                                     --with-comfyui           ~6 GB
#   wan       Wan 2.1 VACE: 14B fp8 when the setup offers it (fits 24 GB cards), else 1.3B  --with-wan*      ~10-24 GB
#   mmaudio   MMAudio (AI foley)                                                    --with-mmaudio           ~6 GB
#   trellis   TRELLIS image/text-to-3D env (CUDA extensions compiled for T4..H100)  gen3d_setup.sh           ~12 GB
#   chars     MediaPipe, Quaternius CC0 packs, face units                           characters_setup.sh      ~2 GB
#   autorig   UniRig auto-rigging                                                   autorig_setup.sh         ~5 GB
#   motion    text-to-motion (Kimodo; MDM/MoMask behind the personal-use switch)    motiongen_setup.sh       ~8 GB
#   mocap     GVHMR video-to-motion (non-commercial: only with --personal; SMPL files need your free account)  ~6 GB
# Python envs: venvs, or conda-forge envs "wk-<tool>" where venvs are refused (scripts/lib/pyenv.sh; WORLDKIT_ENV=conda).
# Gated downloads (a Hugging Face token in ~/.config/worldkit/hf_token, or SMPL registration) are reported, not failed:
# every "!!" line of the steps is gathered in a final list of manual actions.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ALL=(core comfyui wan mmaudio trellis chars autorig motion mocap)
ONLY=""; LIST=0; PERSONAL=0; STRICT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="$2"; shift 2;;
    --list) LIST=1; shift;;
    --personal) PERSONAL=1; shift;;
    --strict) STRICT=1; shift;;
    -h|--help) sed -n 2,25p "$0"; exit 0;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
want() { [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]; }
export WORLDKIT_PREFETCH=1
[[ $PERSONAL == 1 ]] && export WORLDKIT_ALLOW_NONCOMMERCIAL=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0}"
[ -f "$HOME/.config/worldkit/hf_token" ] && export HF_TOKEN="$(cat "$HOME/.config/worldkit/hf_token")"
LOG="${WORLDKIT_PREFETCH_LOG:-$REPO/prefetch.log}"

# system packages: some clouds block apt while the machine is being set up (Lightning: "still setting things up"),
# or have no sudo; the libraries are usually there already: skip apt instead of failing the whole step
APT=""
if command -v apt-get >/dev/null; then
  if [[ $(id -u) -ne 0 ]] && ! sudo -n true 2>/dev/null; then APT="--skip-apt"
  elif ! { [[ $(id -u) -eq 0 ]] && apt-get update -qq >/dev/null 2>&1 || sudo -n apt-get update -qq >/dev/null 2>&1; }; then APT="--skip-apt"; fi
  [[ -n "$APT" ]] && echo "== apt unavailable right now: system packages skipped (re-run later to install them)"
fi
wan_flag="--with-wan"
grep -q -- "--with-wan-14b-fp8" "$REPO/scripts/gpu_cloud_setup.sh" && wan_flag="--with-wan-14b-fp8"

declare -A CMD=(
  [core]="bash $REPO/scripts/gpu_cloud_setup.sh $APT"
  [comfyui]="bash $REPO/scripts/gpu_cloud_setup.sh --with-comfyui $APT"
  [wan]="bash $REPO/scripts/gpu_cloud_setup.sh --with-comfyui $wan_flag $APT"
  [mmaudio]="bash $REPO/scripts/gpu_cloud_setup.sh --with-mmaudio $APT"
  [trellis]="bash $REPO/scripts/gen3d_setup.sh"
  [chars]="bash $REPO/scripts/characters_setup.sh"
  [autorig]="bash $REPO/scripts/autorig_setup.sh"
  [motion]="bash $REPO/scripts/motiongen_setup.sh"
  [mocap]="bash $REPO/scripts/videomocap_setup.sh"
)

free_gb=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
echo "== prefetch: $free_gb GB free on $(df --output=target "$REPO" | tail -1); plan ~60-80 GB for everything"
if [[ $LIST == 1 ]]; then
  for s in "${ALL[@]}"; do want "$s" && echo "  $s: ${CMD[$s]}"; done
  exit 0
fi
(( free_gb < 20 )) && { echo "not enough disk (< 20 GB free): free some space or use --only"; exit 1; }

declare -A RES
TODO="$(mktemp)"; STEPLOG="$(mktemp)"
for s in "${ALL[@]}"; do
  want "$s" || continue
  echo -e "\n######## $s  ($(date +%H:%M))" | tee -a "$LOG"
  if [[ $s == mocap && $PERSONAL == 0 ]]; then
    RES[$s]="skipped (non-commercial licence: add --personal for a personal project)"; echo "  $s: ${RES[$s]}"; continue
  fi
  script="${CMD[$s]#bash }"; script="${script%% *}"
  [[ -f "$script" ]] || { echo "  missing $script: skipped" | tee -a "$LOG"; RES[$s]="missing"; continue; }
  if ${CMD[$s]} 2>&1 | tee -a "$LOG" > "$STEPLOG"; then RES[$s]="ok"; else RES[$s]="FAILED (see $LOG)"; fi
  # strict (container builds): the log stays inside the failed layer, so show why here
  [[ $STRICT == 1 && "${RES[$s]}" == FAILED* ]] && { echo "  --- last lines of $s:"; tail -n 40 "$STEPLOG" | sed "s/^/  | /"; }
  grep -E '^[[:space:]]*!!' "$STEPLOG" | sed -E "s/^[[:space:]]*!+[[:space:]]*/[$s] /" >> "$TODO" || true
  echo "  $s: ${RES[$s]}"
done
echo -e "\n== summary"
for s in "${ALL[@]}"; do want "$s" && echo "  $s: ${RES[$s]:-skipped}"; done
# download caches only (pip, conda packages, __pycache__): cloud workspaces limit the file count (Lightning: 100,000)
bash "$REPO/scripts/studio_files.sh" clean 2>&1 | grep -E '^  [0-9]+ -> |over the limit|under the limit' | sed 's/^ */  files: /'
echo "  disk free now: $(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9) GB"
echo -e "\n== manual actions"
if [[ -s "$TODO" ]]; then awk '!seen[$0]++ { print "  " $0 }' "$TODO"; else echo "  none"; fi
rm -f "$TODO" "$STEPLOG"
echo -e "\nSwitch the machine back to a GPU to render; nothing here needs downloading again."
if [[ $STRICT == 1 ]]; then
  for s in "${ALL[@]}"; do [[ "${RES[$s]:-}" == FAILED* || "${RES[$s]:-}" == missing ]] && { echo "strict: step $s ${RES[$s]}"; exit 1; }; done
fi
exit 0
