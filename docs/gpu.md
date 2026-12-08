# GPU guide

Status: the **CPU path is measured**; the GPU path below is **written from documentation and published benchmarks, not yet run on a GPU with this repo**. The code pieces (`finish.enable_gpu`, the `gpu_*` presets, `scripts/gpu_cloud_setup.sh`) compile and follow Blender's API, but treat the timings as estimates until you benchmark (see the end of this page).

## Why a GPU changes everything

Rendering traces millions of light paths in parallel; a GPU does that 50–100× faster than a laptop CPU. That buys:

- **Cycles path tracing** at full resolution and every frame: real bounce light, soft shadows, reflections, volumes. Eevee's raster look is a large part of the "video game" impression.
- **AI models** that are impossible on a CPU: a realism pass over renders, sound effects generated from the picture, image-to-3D props.

## Options

| Option | Cost | Good for | Limits |
|---|---|---|---|
| **Rented GPU** (Vast.ai, RunPod, …) | RTX 4090 ≈ $0.13–0.50/h on marketplaces, ≈ $0.34/h RunPod community, ≈ $0.69–0.89/h secure tiers (late-2026 listings) | everything: Cycles, ComfyUI, foley, image-to-3D | needs an account and a card; data leaves your machine |
| **[SheepIt](https://www.sheepit-renderfarm.com)** | free (you earn points by rendering for others) | Cycles/Eevee final renders, Blender 4.5–5.2 | only Blender's built-in engines; queue time; no AI models |
| Own GPU (desktop/eGPU) | hardware cost | everything, offline | — |

Recommended: a rented **RTX 4090 (24 GB)**. Enough VRAM for Cycles scenes with crowds and for Wan 2.x/HunyuanVideo-Foley with offloading. Pick a host with ≥ 64 GB disk if you install ComfyUI models.

## Setup on a rented Linux GPU machine

```bash
git clone https://github.com/Nebula1230/blender-worldkit && cd blender-worldkit
scripts/run_all.sh --setup-args "--all" --depth --foley "street ambience, footsteps"
```

`run_all.sh` installs the core, detects the GPU, renders the test scene with Cycles (`gpu_final`) and finishes it, **then** installs the AI tools from `--setup-args` (so you see a render first; a failed AI install does not stop the run), runs AI foley and writes `out/REPORT.md` with real timings for your machine. To install only:

| `gpu_cloud_setup.sh` flag | Installs | Size |
|---|---|---|
| (none) | system libs, Blender 4.5 LTS, extensions, MakeHuman packs, CMU clips, RIFE, ffmpeg, GPU check | ~1 GB |
| `--with-comfyui` | ComfyUI + Manager + VideoHelperSuite, PyTorch matched to the driver | ~6 GB |
| `--with-wan` | + Wan 2.1 VACE 1.3B, umt5-xxl fp8, Wan VAE (Comfy-Org repackaged) | ~10 GB |
| `--with-wan-14b` | + Wan 2.1 VACE 14B fp16 | ~35 GB |
| `--with-mmaudio` | MMAudio (foley) | ~5 GB + weights on first run |
| `--with-trellis` | TRELLIS.2 via its own conda setup (needs ≥ 24 GB VRAM and a CUDA 12.4 toolkit image) | ~15 GB |
| `--all` | comfyui + wan 1.3B + mmaudio (+ trellis when VRAM ≥ 24 GB) | |

**Python environments** (`scripts/lib/pyenv.sh`, sourced by every setup script). `make_env NAME PYVER [pip args]` makes a venv in `tools/NAME/.venv` from a `python3` / `python3.X` on PATH inside the version range (e.g. `3.10-3.12`). When no such Python exists, when the venv is refused or broken (Lightning Studios allow only their one default env: "Venv creation is not allowed"; Debian without `python3-venv`), or with `WORLDKIT_ENV=conda`, it makes a conda env `wk-<name>` from conda-forge only (`--override-channels`: no Anaconda terms; Miniforge is installed when there is no conda). `WORLDKIT_ENV=venv` forbids the fallback. The interpreter is written to `tools/NAME/PYTHON`; runners resolve it with `worldkit/toolenv.py` (`toolenv.python("MMAudio")`, or `python3 -I worldkit/toolenv.py MMAudio` from a shell), falling back to the old `tools/NAME/.venv/bin/python`. Envs: `ComfyUI`, `MMAudio`, `mediapipe`. The GPU tools with compiled CUDA code (TRELLIS `gen3d`, UniRig `unirig`, Kimodo `kimodo`, GVHMR `gvhmr`) keep named conda-forge envs (`wk_conda_create`) and are activated by their runners. `env_fix_libs ENV MODULE` lists the shared libraries a pip wheel cannot find (`ldd`), installs them from conda-forge into the env and puts only those on `LD_LIBRARY_PATH` when the env is activated: open3d's `libusb-1.0.so.0` on machines without system packages.

**Prefetch on a CPU machine:** `scripts/prefetch_all.sh [--personal] [--only a,b]` installs every tool once (Lightning: switch the Studio to a CPU machine, its disk persists). `--personal` sets `WORLDKIT_ALLOW_NONCOMMERCIAL=1` for the non-commercial installs (GVHMR mocap); without it that step is skipped. Every `!!` line a step prints (Hugging Face login, gated models, refused downloads, SMPL files, flash_attn) is listed at the end under "manual actions".

**File-count limit (Lightning jobs: 100,000 files):** the Python envs make most of the files. `scripts/studio_files.sh report` counts them per folder; `clean` empties the download caches (the prefetch does it at the end); `fit [--keep gen3d]` also parks the envs least needed for rendering (one archive file each) until the workspace is under `WORLDKIT_FILE_LIMIT` (95,000). `unpark NAME` (or `--all`) restores an env exactly where it was; a parked tool fails with that hint instead of reinstalling. Renders need no env; the realism pass needs `ComfyUI`, the AI 3D tasks `gen3d`. Or submit jobs from a new, small workspace: `bash /teamspace/studios/OLD/blender-worldkit/scripts/studio_link.sh /teamspace/studios/OLD --skip out,reels` links the old one's tools and models at the same paths (outputs and the unpacked bundle stay local).

Pick a Docker template that exposes the full driver (`NVIDIA_DRIVER_CAPABILITIES=all`): without it Eevee and RIFE can't use the GPU (Cycles still can).

The script prints which Cycles backend it found (`OPTIX` on RTX cards). Copy your scene scripts and `data/polyhaven` cache across (`rsync -avz data/ host:blender-worldkit/data/`) to avoid re-downloading assets.

## Container image (disposable GPU machines: Vast.ai, RunPod)

On a marketplace GPU the machine is thrown away after each run. The work is split so nothing on it needs keeping:

| Layer | Where it lives | Changes |
|---|---|---|
| code (engine, projects) | git, cloned at the commits a job pins (`build_inputs.commits`, `scripts/codecheck.py`) | several times a day |
| tools (Blender, extensions, envs, compiled CUDA extensions) | the image `worldkit-env:<target>-<hash>` | when a setup script changes |
| data, weights, outputs | storage, fetched/streamed at run time | per run |
| keys | environment variables given at launch | never in the image |

```bash
docker/build.sh render                                  # local build, prints the tag
docker/build.sh gen3d --registry ghcr.io/<user> --push  # build and push
docker/build.sh ai --print-tag                          # the tag a job pins, without building
```

- **Targets** (one chain of stages, so they share layers): `render` = core + chars (~4 GB); `gen3d` = + TRELLIS, UniRig; `ai` = + ComfyUI, MMAudio, text-to-motion. Wan weights and GVHMR mocap are not baked in (size; SMPL licence).
- **Same scripts as a Studio prefetch:** each stage runs `scripts/prefetch_all.sh --strict --only <step>`. `--strict` fails the build when a step fails, so an image is never half installed. A Lightning Studio keeps using `prefetch_all.sh` on its persistent disk: same tools, other delivery.
- **Paths:** tools in `/opt/worldkit/tools` (`WORLDKIT_TOOLS`), base data in `/opt/worldkit/data`, conda in `/opt/worldkit/miniforge`; `blender`, `ffmpeg` and `ffprobe` are on `PATH` and `BLENDER` is set. Every tool lookup honours `WORLDKIT_TOOLS` (guard: `tests/test_tools_dir.py`).
- **Tag per target** (`docker/tag.py`): a hash of the target's stages and of the files they copy. Each stage copies only the setup files its own steps read, so a change to one tool's setup rebuilds that step and the later ones only: a text-to-motion change rebuilds `ai`, a TRELLIS change `gen3d` + `ai`, and `render` keeps its tag. A code commit never changes a tag; a host that already pulled it starts at once. (`gpu_cloud_setup.sh` holds both the core and the ComfyUI/Wan/MMAudio installs, so a change there still rebuilds everything.)
- **GPUs:** CUDA extensions are compiled for `7.5;8.0;8.6;8.9;9.0` (T4 … H100, incl. L4, RTX 4090, L40S). Blackwell (RTX 5090) renders fine but the `gen3d` env (CUDA 12.1) has no kernels for it.
- `NVIDIA_DRIVER_CAPABILITIES=all` is set in the image, so Eevee and RIFE see the GPU too.

## Cloud runs (`scripts/cloud.py`: rent, run, fetch, destroy)

One command rents a GPU, runs `job.py` on the launched commits, streams the results to storage and destroys the
machine; one command brings the results home.

```bash
bash scripts/cloud_setup.sh                                   # once: rclone + the Vast.ai CLI (pinned)
python3 scripts/cloud.py check --registry ghcr.io/<user>      # keys, tools, bucket, images
python3 scripts/cloud.py launch ../reels/vid/gpu/job.json --look --gpu RTX_4090 --hours 2 --registry ghcr.io/<user>
python3 scripts/cloud.py status                               # phase, frames, cost so far; after fetch: "finished and fetched" + the result (fetch cleans storage)
python3 scripts/cloud.py launch job.json --probe --env WORLDKIT_PROBE_VARIANTS=no_volumes,fast,few_bounces   # where a final frame's GPU time goes: VARIANTS.md (scripts/variants.py)
python3 scripts/cloud.py fetch                                # results.py import, destroy, clean the bucket
```

**Keys** (never in a repo, an image or a bundle):
- `~/.config/worldkit/r2`, `chmod 600`, `KEY=value` lines: `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT` (`https://<account>.r2.cloudflarestorage.com`), `R2_BUCKET`. Make the R2 token **Object Read & Write on that bucket only**: it is given to the rented machine as environment variables.
- `~/.config/worldkit/vast_key`: the Vast.ai API key. It stays on the laptop; a finished instance destroys itself with the per-instance key Vast sets (`CONTAINER_API_KEY`).

**Bucket layout:** `engine-data/` (`$WORLDKIT_DATA` minus `hf/`, the laptop's voice models), `projects/<job name>/inputs/` (the manifest's `bundle` items git does not carry: assets, caches, private Mixamo files), `runs/<run>/` (`code/*.bundle`, `run.json`, `boot.sh`, `out/`, `status.json`, `boot.log`, `job.log`, `PUSHED`, `DONE`/`FAILED`; removed by `fetch`). Uploads copy changed files only.

**What `launch` does:** refuses tracked uncommitted changes (`--allow-dirty` runs the last commit); writes git bundles of the engine and project at their commits (pushed or not; the machine needs no GitHub access); syncs data and inputs (`--no-sync` skips it); checks the image is public; lists the matching Vast offers ranked by **estimated cost of the run** (price × `--hours` + the host's bandwidth prices × GB moved + its storage price); asks before renting (`--yes`). Filters: `--gpu RTX_4090,L40S`, `--min-vram`, `--disk` (120 GB on the ai image, else 80), `--datacenter`, `--query '<vast filters>'`. `--max-hours` (12) caps the machine.

**The search follows the work (`--profile`, cloud.py `PROFILES`).** Each kind of run sets its own minimums and how
offers are compared: `review` (`--assets`: short renders each after loading and syncing a heavy set, ~65 % CPU:
16 GB VRAM, 48 GB RAM, 12 cores), `render` (preview / look / final / probe, ~85 % GPU: 16 GB, 64 GB, 16 cores),
`gen3d` (TRELLIS: 24 GB VRAM), `ai` (the realism image: the 4090 by default, ranked by $ per realism chunk). Without
`--gpu`, every card type competes: an offer's speed for the work is 1 / (gpu share / its GPU's Cycles speed + cpu
share / its CPU's per-core speed) against an RTX 4090 on a current desktop CPU (`GPU_CYCLES`, Blender Open Data
medians; `CPU_CORE`, by CPU model, since Vast's cpu_ghz is unreliable), the run's hours are `--hours` / that speed,
and offers are ranked by $ for the whole run; one too slow (under the profile's `min_speed`, or past 80 % of
`--max-hours`) is dropped. A 4090 on a 2016 Xeon wins a render and loses a review to a slower card on a current CPU.
`--gpu`, `--min-vram`, `--min-ram`, `--min-cpus` still override. The offers table shows each one's hours and CPU.

**A render measured before is costed from its measurements** (final / preview / look without `--hours`;
`costplan.measured_work`, `cloud.offer_hours`): the job's local outputs of the same mode (a probe writes into
`final/`) give each shot's seconds per frame split into GPU (path tracing + denoise) and CPU (sync, BVH, saving), its
memory per render and the card that measured it. On each offer, renders per card come from job.py's own fit
(`gpuplan.renders_alone`: VRAM budget, cores, RAM); per card the GPU part (scaled by the card's speed) is the floor
and the CPU part overlaps it once two renders share the card: hours = max(gpu, (gpu + cpu) / renders per card) /
cards. Offers whose card cannot hold one render, or that would pass 80 % of `--max-hours`, are dropped; the rest are
ranked by $ for the whole run, and launch prints `== this run: ~H h ... ~$X` before renting. Checked on the loop
room (1680 frames, 12.8 s GPU + 13 s CPU on a 4090, 8.8 GB per render): 4 x 4090 = 1.5 h (measured 1.5 h of
rendering), 1 x 4080 = 14.6 h (one render per card). A `--quality` other than the measured one is warned about.
On the machine, the review sheet then fills the card on its own: `assets.py sheet --jobs auto` adds Blender
workers on one shared queue while the measured VRAM and RAM hold one more (docs/modules.md, the asset stage),
so one worker's loading and syncing overlaps another's rendering.

**On the machine** (`scripts/cloud_boot.sh`): clones the bundles, pulls data and inputs, pulls `runs/<run>/out` (resume), runs `job.py <job> --<mode> --pack`, pushes `out/` every 2 min and at the end, writes `PUSHED` (the outputs are final), uploads new model files to the model cache (15 min cap, `WK_MODEL_UPLOAD_S`), writes `DONE`/`FAILED`, destroys itself (`--keep` keeps it for debugging). A machine that dies after `PUSHED` (killed during the model-cache upload) loses nothing: `fetch` imports a run with `PUSHED` once its machine is gone. Every way out of the script destroys it: the job's end, a failure, the time cap, and a crash of the script itself (exit trap). SIGTERM is the exception: the host stopping the container (an outbid interruptible), which restarts and resumes, so it only pushes the outputs. A machine whose boot never starts (image pull stuck, broken host) cannot destroy itself: the guard below covers that case, so it needs this computer on.

**Run-end email (optional):** `python3 scripts/cloud.py keys mail` saves an SMTP account in `~/.config/worldkit/mail` (host, port 465/587, user, app password, from, to). `launch` then hands it to the machine (base64 in `WK_MAIL`, like the storage keys) and the machine itself emails when its job succeeds or fails, just before destroying itself: result and reason, GPU, duration and compute cost, frame count, where the outputs are, the fetch command, the last 40 log lines. Nothing is sent from the laptop. A machine that never boots sends nothing (the guard destroys it). Use an app password or a dedicated sender: the password travels to the rented machine.

**Guard (`cloud.py watch`):** `launch` starts it in the background (`--no-watch` to opt out; log `out/cloud/watch-<run>.log`). Every minute it reads the run's heartbeat (`status.json`, rewritten every 60 s by the machine, until its final upload is done) and Vast's state and status message. Errors: the image pull fails (retrying, denied, no space...), the host goes offline, the machine exited or stopped before the run finished, no heartbeat `--boot-min` (15) after renting, heartbeat stopped for `--stale-min` (5). An error that lasts `--grace-min` (3) destroys the machine, so a passing hiccup is forgiven and a stuck host costs minutes, not hours; a host at fault goes to `out/cloud/bad_hosts.json` and later launches skip it (also `cloud.py stop RUN --bad-host`). Destroyed at once: past `--max-hours` + 30 min, or finished without its self-destroy. A paused interruptible machine is left alone. It needs this computer awake: after a reboot, `cloud.py watch` watches every run still open.

**Bill:** the rental records the host's prices ($/h, $/GB in and out, $/GB-month of disk); the run is billed from its real times (rented → the machine's end): compute + bandwidth + disk. `status` shows it so far, `list` per run and in total (`[reason]` when the guard or you stopped it). An estimate: Vast's invoice is the reference.

**Interruptible by default** (bid machines since 2026-12-04; `--on-demand` opts out, `--bid-margin`): 30–50 % cheaper; if the host pauses it, the boot runs again when it restarts and job.py skips the frames already pushed (the realism pass reuses its cached chunks). `launch --resume RUN` starts the same run (same commits) on a new machine.

### What a video costs, and the guards (2026-12-04)

The pyramid reel (72 s) cost ~$9–10 for ~$2.5 of useful work: a gpu_final night ($3.49) of frames the realism pass redrew, probe machines, restarts after scheduler bugs, and a Wan download from Hugging Face on every AI machine. The guards:

| Guard | Where | What it does |
|---|---|---|
| **Budget** | `launch --budget USD`, else job.json `"budget"`, else **$2** (0 = none) → run.json; `scripts/budget.py` on the machine every 5 min | projected cost = price × (active hours + hours left; render frames left per shot (the frames the run's mode renders: preview/look/final step, a probe's 2, none for --assets; `costplan.mode_step`, shared with job.py) at their measured time over the renders running at once, plus the realism pass's own chunk plan). At 80 % and 100 %: an email from the machine, a line in its log, and `budget` in status.json (`cloud.py watch` shows it). It warns only: `cloud.py stop RUN` stops (frames stay; `--resume`). Paused bid time is not counted. |
| **Guide quality before realism** | job.py, spec compile | a final whose `after` is the realism pass renders at `gpu_guide`; job.py refuses `gpu_final`/`gpu_max` there unless the manifest says `"final_without_realism": true` (a spec's render section compiles to gpu_guide). |
| **One machine per video** | `launch` without `--target` | a final whose `after` is the realism pass takes the ai image (it holds Blender: ai ← gen3d ← render), so the same machine renders then redraws; `--no-after` keeps the render image. Disk default 120 GB on the ai image (80 elsewhere). Parallel machines stay possible (`--only` + `{only}` in `after`) when time matters more than money. |
| **Model cache** | `cloud_boot.sh` (`models_in` / `models_out`) | ComfyUI's model files come from `wk:<bucket>/model-cache` before the job and the ones the bucket lacks go there after it: Hugging Face only once (~$0.6/month of storage for ~40 GB). Not under `engine-data`, which every machine copies whole. |
| **Card by $ per chunk** | `launch` on the ai image with several `--gpu` names | offers ranked by price ÷ realism speed (the shared `model-cache/realism_bench.json`, measured by each machine's calibration, else post/realism.py's table; ÷ the offload penalty on cards under 32 GB). |
| **No duplicate side tasks** | job.py, launch | no gpu_tasks under `--after-only`; `--skip-task ID`; a task whose `"creates"` outputs exist (`{"for_each": glob, "path": "...{stem}..."}` or globs) counts as done; launch passes `--skip-task` when they are in the local project. |

The run-end email shows the setup time (boot, image, data, model cache) before the job started: paid time with no work, per machine.

Expected for a 72 s reel with these: render ~1 h at gpu_guide (~$0.3 on a bid), realism ~22 chunks (~$0.7–1.2), about **$1.5–2** in all.

**Try it locally first:** `--provider docker` runs the same image and boot on this machine (`--gpus all` when there is an NVIDIA GPU); `WORLDKIT_CLOUD_STORE_DIR=/dir` uses a folder instead of R2. E.g. `WORLDKIT_CLOUD_STORE_DIR=/tmp/wk python3 scripts/cloud.py launch JOB --provider docker --image worldkit-env:render-<hash> -- --plan`.

## Rendering with Cycles on the GPU

```python
from worldkit import finish
finish.render_preset(scene, "gpu_preview")   # 540×960, noise 0.10, 1 volume bounce
finish.render_preset(scene, "gpu_final")     # 1080×1920, noise 0.03, 12 bounces, 1 volume bounce
finish.render_preset(scene, "gpu_hero")      # 2160×3840, noise 0.02, 2 volume bounces
finish.render_preset(scene, "gpu_max", displacement=True)   # 1080×1920, noise 0.01, 16 bounces,
                                                            # 2 volume bounces, true displacement
finish.adaptive_subdivision(terrain)         # micro-displacement on this object (with displacement=True)
```

- **No silent CPU fallback.** A `gpu_*` preset calls `worldkit.gpu.require_gpu()`, which raises if Cycles finds no OptiX/CUDA/HIP/oneAPI/Metal device and prints a `GPU {...}` line (backend, card, VRAM, driver). Set `WORLDKIT_ALLOW_CPU=1` (or `render_scene.sh --cpu`) to run a GPU scene on a laptop on purpose.
- Sample counts are ceilings: adaptive sampling stops each pixel at the preset's noise threshold, and OIDN (on the GPU, with albedo + normal passes) cleans the rest. Glossy filtering is on and caustics are off, so sun glints don't make fireflies.
- **Volumes** (`worldkit.volumes`: haze boxes, dust plumes, sun-shaft boxes, river mist) need ≥ 1 volume bounce, which every `gpu_*` preset has. Never use a world volume outdoors.

### Render any scene at full throughput: `scripts/render_scene.sh`

```bash
scripts/render_scene.sh my_scene.py --quality gpu_final --jobs auto [--frames 1-240] [-- scene args]
```

A scene module defines `build(quality, args)` and returns the finished scene (see `worldkit/render.py`; `examples/yard.py` is one). Then:

1. **Build once.** The scene is built a single time and saved as `OUT/scene.blend`. A re-run reuses it (`--rebuild` to rebuild), so resuming after a crash costs nothing.
2. **Plan.** `--jobs auto` decides how many render workers to *start* with from the shot's memory per render (measured > build estimate > manifest label) and the machine. No probe: the next step measures while it renders.
3. **Render, frame by frame.** Workers (Blender processes opening the same `.blend`) claim **one frame at a time** from `OUT/queue/` (atomic claim files), so a worker can join or leave a running shot between two frames, no frame renders twice and none is lost. Workers start staggered (one scene load at a time); then the controller adds a worker while the GPU has headroom and lets one exit after its frame when the CPU saturates or VRAM gets tight (see *Frame-level workers* below). Frames on disk are skipped and dead workers' claims re-queued, so a re-run resumes.
4. **Report.** `OUT/REPORT.md`: frames, throughput, steady seconds per frame (first frame = scene load apart), where a frame's time goes (frame change, scene sync, path tracing, compositor, save: CPU- or GPU-bound verdict), GPU/CPU/RAM over the render window, the workers' timeline, the out-of-memory ladder, degraded / failed / missing frames. `OUT/gpu_log.csv`: every 2 s, one line per card: time, GPU %, VRAM MiB, W, card, CPU busy %, RAM used MiB, RAM available MiB (dots whatever the locale).

Test it on a laptop: `scripts/render_scene.sh worldkit/examples/yard.py --quality gpu_preview --cpu --scale 20 --frames 1-2`.

**Keep the GPU busy.** Between frames Blender works on the CPU (animation, scatter, motion blur, saving the PNG); the first GPU run showed the GPU idle ~90 % of the time at 2.8 GB of VRAM. The presets run the compositor and OIDN on the GPU, and `render_scene.sh` adds workers while the GPU waits. Aim for > 80 % mean utilisation in `REPORT.md`; its *Per-frame timing* says whether a shot is CPU-bound (scene sync + saving longer than path tracing) or GPU-bound.

Then finish without interpolation:

```bash
python3 post/reelpost.py OUT/frames OUT/clip.mp4 --step 1
```

Scene-side, a GPU allows what the CPU path avoids: higher `max_polys` on scatter sources (2–5k), longer `cull_distance`, `subdiv=True` for mid-ground people, volumetric fog instead of mist-pass haze, real fire/smoke (Mantaflow) baked on the GPU machine's CPU cores.

## Estimated time for a 1-minute reel (1,440 frames, 1080×1920) on one RTX 4090

| Step | Estimate | Notes |
|---|---|---|
| Build scenes (crowds, scatter, assets) | 15–30 min | ~8 shots |
| Final render, Cycles | 1.5–4 h for light scenes; **measure first** | 720 frames at 10–20 s with `--step 2` holds for light scenes only: the pyramid final (4k textures, displacement, haze, `gpu_final`) measured 32–47 s a frame on its light shots and 127 s (B) and 418 s (C) on heavy ones once the noise ladder had raised their samples (2026-12-04: estimated 5 h, ran 7.9 h for 37 % of the frames). Run `--probe` first (below) |
| RIFE + upscale | 10–20 min | |
| AI foley (MMAudio) | ~5 min | |
| Voice + assembly | ~5 min | |
| **Total without the AI realism pass** | **≈ 2.5–5 h, ≈ $1–3** | |
| AI realism pass (Wan VACE) | +1–6 h | depends on model size and resolution; plan ~2× for retakes |
| One-time setup | 30–60 min | Blender + ComfyUI + 50–80 GB of models on the rented disk |

Previews in Eevee on a GPU take ~1–3 s per frame, so a whole 1-minute preview is 30–60 min: iteration gets much faster, and iteration is where most time goes.

## AI realism pass: Blender passes → Wan 2.x VACE (ComfyUI)

Idea: render the shot quickly in Blender (layout, camera move, people, light), export **depth** (and optionally normal, edges, OpenPose) passes, and let a video model repaint it photoreal while following the depth video, so the camera move and blocking stay yours.

- **Reference setups:** [blender-wan-6gb](https://github.com/arasarkan/blender-wan-6gb) (Blender's exact depth pass → Wan 2.1 VACE 1.3B; 6 GB VRAM; Wan at 16 fps + RIFE to 24 fps; warns that a badly set depth range makes Wan invent stripes and noise) and [blender-unreal-comfyui-workflows](https://github.com/mcanozkulekci/blender-unreal-comfyui-workflows) (Wan 2.2 VACE-Fun + Depth Anything 3 + DWPose for people + a Flux reference frame; 16 GB).
- **Official docs:** [ComfyUI Wan VACE video-to-video](https://docs.comfy.org/tutorials/video/wan/vace).
- **Blender side:** `finish.export_depth(scene, out_dir, near, far)` (or `WORLDKIT_DEPTH=1` / `run_all.sh --depth`) writes a 16-bit PNG depth sequence, near = white, from the mist pass with a constant range per shot. Match aspect ratio and frame rate to the workflow.
- **ComfyUI side:** start it (`python3 post/realism.py serve`, or `$(python3 -I worldkit/toolenv.py ComfyUI) tools/ComfyUI/main.py --listen 127.0.0.1`), open it through an SSH tunnel, load Workflow → Browse Templates → Video → Wan VACE, feed the depth sequence as the control video and one graded beauty frame as the reference image. This step stays manual: workflows change with every ComfyUI/Wan release.
- **Use it for** organic scenes (people, nature, streets). **Avoid it for** precise engineering mechanisms, text, diagrams and anything that must stay physically exact: details drift and flicker between chunks, and every "fact" it invents is unlabelled stylisation.

### Automated realism pass (`post/realism.py` + `worldkit.passes`)
The manual steps above as one command, per shot, guided by our 3D so layout, camera and the hero stay ours.

1. **Passes at render time:** call `passes.enable(scene)` at the end of the shot build (spec step `passes.enable`,
   stage `atmosphere`). Renders then also write `OUT/passes/{depth,normal,lineart,people}/f_####.png`:
   16-bit inverse depth with one range per shot (camera rays over the shot), camera-space normals, line art
   (Sobel of normals + depth), the people mask (object index of the agent collections). Optional Cryptomatte
   (multilayer EXR, ~20 MB/frame). Cost: a few GPU compositor nodes, ~40 MB of film memory.
2. **On the GPU machine:**
   ```
   scripts/gpu_cloud_setup.sh --with-comfyui --with-wan --with-wan-14b-fp8    # once (~45 GB download)
   python3 post/realism.py serve                                              # ComfyUI on 127.0.0.1:8188
   python3 post/realism.py run out/<video>/preview --spec reel.json [--shots A,G] [--dry-run]
   ```
   It needs finished frames, so it runs after the renders: by hand after a preview job, or as a final job's
   `after` hook (`"after": "python3 {repo}/post/realism.py serve && python3 {repo}/post/realism.py run {out}
   --spec ../reel.json"`; job.py runs `after` for finals only). Not a `gpu_tasks` entry: those start while
   the shots still render.
3. **What it does:** the model's frames on a uniform grid of the rendered ones (the whole step closest to 16 fps:
   30 fps → every 2nd frame = 15 fps; never a nearest-frame pick, which stuttered), 81-frame chunks overlapping by 8, each continuing from the previous chunk's last
   frames (kept by the VACE mask). Control = depth (or `depth_pose`: skeletons over the depth inside the people mask, our rigs' exact
   ones from `passes/pose.json` when present = workflow `depth_rigpose`, else DWPose on the render). The latent starts from our beauty frames, with denoise = the people strength. A noise mask
   (differential diffusion) gives the set `strength / people` of it. The reference image is our beauty frame
   (or an accepted library `texture/ref_*`).
4. **Caching:** per chunk in `OUT/<shot>/realism/cache/<key>` (inputs, settings, workflow and previous chunk
   hashed), so a re-run only redoes what changed.
5. **QA:** the hero track (`tracks.json`) located by template matching in every 8th AI frame. If it drifts more
   than `max_drift_px` (p90), loses contrast (`min_contrast`, the mark) or is not found, the chunk falls back to
   our 3D frames. Flicker at the joins is measured against the 3D input. `contact.png` is an A/B sheet.
6. **Output:** cross-faded overlaps, RIFE back to the shot's fps, Lanczos to the beauty size:
   `OUT/<shot>/realism/frames/f_####.png` (same numbers as `frames/`; feed them to reelpost with `--step 1`),
   `realism/REALISM.md`, `realism.json`, and an "AI-enhanced" block in `OUT/<shot>/CREDITS.md`.

**Models and cost (estimates, not measured yet):**

| `model` | VRAM | 720×1280, 81 frames, 20 steps |
|---|---|---|
| `wan21-vace-1.3b` | ~10–12 GB | ~6–10 min on an L4 (trained at 480p: try 480×832 for looks) |
| `wan21-vace-14b-fp8` | ~20–23 GB on a 24 GB card (text encoder offloaded after encoding) | ~30–45 min on an L4 |
| `wan21-vace-14b` (fp16) | 40 GB+ (A100/H100) | ~10–15 min on an A100 |

A 6 s shot is 2 chunks. Iterate looks with the 1.3B model on 1–2 shots, then run the 14B on the shots that need it.
Presets (`realism_preset/<name>`) and accepted reference frames (`texture/ref_<video>_<shot>`) live in the
asset library: `realism.py preset save|list`, `realism.py accept OUT/<shot> --spec reel.json`.

## AI sound from the picture (foley)

- **[MMAudio](https://arxiv.org/pdf/2412.15322)** (open source): synchronised sound effects from video, optional text prompt. Fast on a GPU (seconds per 8 s clip).
- **[HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley)** (open weights): stronger on several published metrics; XXL needs ~20 GB VRAM, ~12 GB with offloading.
- `post/foley.py IN.mp4 OUT.mp4 --prompt "…" [--voice narration.wav]` cuts the clip into MMAudio's 8 s windows, generates and joins the audio, mixes it under the voice (−14 dB by default) and muxes the mp4.
- Narration stays on **Kokoro** (Apache-2.0, runs on CPU).
- Mix: voice on top, foley −12 to −18 dB under it, music bed lower; `reelpost.py --audio mix.wav` muxes the final track.

## Image-to-3D props

- **[TRELLIS.2](https://microsoft.github.io/TRELLIS.2)** (Microsoft, MIT): 4B-parameter image-to-3D with PBR textures, GLB export. A free alternative to paid APIs (Meshy, Hyper3D/Rodin).
- **Hunyuan3D 2.1** (Tencent): two-stage shape + PBR texture models.
- Import the GLB with `bpy.ops.import_scene.gltf`, decimate with `polyhaven.decimate(obj, max_polys)` before scattering.

## Benchmark it yourself (≈ 15 min of GPU time, ≈ $0.10)

```bash
BL=tools/blender/blender
$BL -b --python worldkit/examples/yard.py -- /tmp/yard after 1 48      # CPU preset on the GPU box (Eevee)
$BL -b --python-expr "import sys; sys.path.insert(0,'.'); \
from worldkit.examples import yard; from worldkit import finish; import bpy; \
sc, cam = yard.build(cull=True, vertical=True); finish.render_preset(sc, 'gpu_final'); \
sc.frame_set(41); sc.render.filepath='/tmp/yard_gpu_041.png'; bpy.ops.render.render(write_still=True)"
```

Compare the `FRAME … s` lines and the stills, then update the table above with real numbers.

## Measure the final before paying for it (`--probe`)

```bash
python3 scripts/cloud.py launch JOB.json --probe --target render --max-hours 1.5 -- --every 2 --only D,E
python3 scripts/cloud.py launch JOB.json --assets             # the asset stage: models + review sheet (job.json "assets")
python3 scripts/cloud.py launch JOB.json --assets --prebuilt OUT -- --only a,b   # review the laptop's build (BUILD.json)
python3 scripts/job.py --probe --every 2                   # the same on a GPU machine you already have
python3 scripts/costplan.py JOB.json out/<name>/final [other-run/final ...] --every 2 --price 0.43
```

`--probe` renders 2 frames from the middle of each shot (on the `--every` grid) at final quality, one shot and one
render at a time, with no GPU side tasks and no `"after"` step: the first frame finds the noise rung the shot needs,
the second gives its steady cost. The frames go into the final's folder, so they count as final frames and their
memory feeds the final's plan. `OUT/final/PROBE.md` (also in `JOB_REPORT.md`) lists per shot the seconds per frame,
the noise rung, the GPU memory per render and the hours the frames still to render take; `WK_PRICE` (set by
`cloud.py launch`) turns them into dollars. `scripts/costplan.py` does the same over several runs' folders (a stopped
final and a probe add up) and is the number to quote before a final.

### Render on one image, realism on another (`--no-after`, `--seed`, `--after-only`)

```bash
# 1. the frames, on the small render image (boots in minutes); the realism pass is left for step 2
python3 scripts/cloud.py launch JOB.json --final --target render -- --every 2 --quality gpu_guide --no-after
# 2. the realism pass only, on the ai image, from the frames of earlier runs (copied inside storage, later wins)
python3 scripts/cloud.py launch JOB.json --final --target ai --seed RUN1 --seed RUN2 -- --after-only
```

`--after-only` builds and renders nothing (a fresh build drops frames older than itself): it runs the manifest's
`"after"` step on the frames already in the output (`-- --after "CMD"` replaces it for this run).
A fetched run's storage is purged: seed its local output folder instead, e.g. `--seed out/<name>/final` (a folder
inside the job's output tree; uploaded to the same place under the run's outputs, where the job finds it).
`--seed-frames A-B` uploads only those frame images of a local seed (the rest of the folder is kept): an upscale
bench needs its first window (`--seed-frames 0-120`), not the film.

### What a machine downloads (only what its run reads)

A paid machine pulls only what its run uses (2026-12-08: every run pulled the whole data folder, 9.3 GB, the
project inputs and the whole model cache, an upscale bench included). `launch` prints the plan (`pulls ...`,
`models ...`) and writes it into run.json; `cloud_boot.sh` follows it:

| Run | Engine data | Project inputs | Model cache (ai image) |
|---|---|---|---|
| `--after-only` (realism, upscale on seeded frames) | none | none | the after step's weights |
| `--assets --prebuilt` (the laptop's packed build) | none | none | none |
| look / preview / final / probe with a fresh local build record per shot | the units those builds read | yes | final: the after step's weights; else none |
| no record yet, a stale one, asset reviews without `--prebuilt` | everything (the reason is printed) | yes | as above |

- **What a build reads** (`worldkit/datadeps.py`, recorded by `render.py build` into scene.json `data_inputs`):
  files Python opens or lists under the data root (audit hook), existence probes on data paths
  (`os.path.exists`/`isdir`/`isfile`/`getsize`, wrapped during the build: a fallback when an asset is absent counts),
  and the files Blender's data points to (`bpy.data.file_path_map`). Each path widens to its unit
  (a library version `library/<kind>/<name>/v<n>`, `polyhaven/<asset>`, `<dir>/<name>`), so another quality's textures
  come with it; probing or listing a library item folder brings its versions' `item.json` only (`*/item.json`), not
  their files; a folder listed above unit level is pulled whole. Builds on the GPU machine record too, so a fetched run makes the next one
  lean.
- **Fresh** (`cloud.record_fresh`): every file the build hashed (engine and project code, the scene's data files,
  the asset lock) hashes the same in the local checkouts (a machine's record maps through its repo tops), and the
  asset versions (`WORLDKIT_ASSET_VERSIONS`) are chosen the same way. `job.py --preview --build-only` on the laptop
  makes a record before the first GPU run.
- **A gap never degrades a render:** on a machine that pulled a plan (`WORLDKIT_DATA_PARTIAL=1`), a build that touches
  data outside it stops before saving (`DATA MISSING ...`, exit 75); the boot pulls the whole data folder and runs the
  job again (frames already done are kept).
- **Seed frames stay out of the result:** `--seed` writes the seeded paths to `runs/<run>/seeded.txt`; the boot
  exports `WORLDKIT_SEEDED` and `scripts/results.py pack` leaves those files out of the archive (a bench on 1680
  seeded frames uploaded them all back, 6 GB). `--seed-frames A-B` seeds only the frames the run reads.
- **Model weights** (`cloud.model_plan`): `post/upscale.py needed_files` (the VAE and the chosen model, or every
  `WORLDKIT_UPSCALE_BENCH` model, none when the spec does not opt in) and `post/realism.py needed_files` (encoder,
  VAE, the candidate Wan models it picks from per card, the speed-up LoRA); GPU side tasks or an unknown ComfyUI
  step keep the whole cache.

## Faster finals

`scripts/job.py` takes three overrides on top of the manifest:

| Option | Effect | Cost on a phone screen |
|---|---|---|
| `--every 2` | renders every 2nd frame (half the time); fill the gaps with RIFE: `post/reelpost.py FRAMES OUT.mp4 --step 2` | slight ghosting on very fast hands only |
| `--quality gpu_fast` | 1080x1920, up to 64 samples, noise threshold 0.05, OIDN (~60 % of `gpu_final`) | practically none |
| `--jobs N` | fixed number of parallel renders per shot: skips the tuning probe (~5 min per shot) | none |
| `--quality gpu_guide` | for shots the AI realism pass redraws (`post/realism.py` works at 720x1280, 16 fps): 720x1280, 48 samples, noise threshold 0.05, clamp 2, 2k textures, dicing 2 px, preview volume steps; the noise ladder stops at despeckle. Assemble with `reelpost.py render ... --size 1080x1920` | none after the realism pass; a chunk its QA rejects shows our 720 frame scaled up (slightly softer) |

Manifests can set the same as `"final_every"` and `"jobs"`. Take N from a previous run's `tune.txt`.

**Noise ladder** (`worldkit/render.py`, every Cycles render but the look pass): a frame whose saved image has more
than 0.5 % isolated pixels (`WORLDKIT_SPECKLE_MAX`) is rendered again a rung cleaner, cheapest first: 1 the
compositor's Despeckle (~free), 2 twice the samples with no early adaptive stop, 3 four times the samples, tighter
clamps, finer volumes. Later frames of the shot start at its rung, and after 4 clean frames in a row at rung 2 or 3 the
next frame tries one rung lower (a step down that does not hold doubles the wait). `finish.NOISE_MAX_RUNG` caps it per
quality (`gpu_guide`: 1), `WORLDKIT_NOISE_MAX_RUNG` / `WORLDKIT_NOISE_LADDER=0` override. 2026-12-04: with the samples
first and no way down, one speckled frame kept shot B at 4x samples for 118 frames (127 s each) and C at 2x (418 s).

## Look passes and still checks

An art-direction iteration should cost minutes of GPU, not hours:

```bash
python3 scripts/job.py --look --only E,F          # out/<name>/look/<shot>/frames + REPORT.md + STILLCHECK.md
python3 scripts/job.py --look --rebuild           # after a code change (the build is reused otherwise)
```

`--look` renders the normal build (the manifest's preview quality) with render-time overrides: ~360x640
(33 % of 1080x1920, `WORLDKIT_LOOK_SCALE`), 8 samples + OIDN (`WORLDKIT_LOOK_SPP`), no motion blur, every
15th frame (`--every`, manifest `"look_every"`), workers by the live load like any shot (`--jobs`, `"look_jobs"`
fix the count). Each worker applies these settings at render time (`worldkit/render.py look_pass`).
After each shot `post/stillcheck.py` writes `STILLCHECK.md`: exposure, clipping, sky fraction, horizon tilt,
empty frames and the hero's place from `tracks.json`; `--preview` runs it too. Composition, light direction
and framing read fine at this size; judge noise, fine texture and motion blur on a preview or a final.
Compositor blur sizes were set for the build's resolution, so haze edges look slightly softer at look size.

## Keeping the GPU fed (`gpu.freeze_for_gpu`, run by `render.py build` for gpu_* presets)

The first pyramid preview (Tesla T4) showed the GPU sampling ~3 s of each 12-22 s frame (mean utilisation
11-34 %). The CPU work per frame was:

- **camera-culled scatter** (OpenScatter re-evaluates when the camera moves, then Cycles re-syncs every
  instance): 4-6 s. The build now evaluates each layer once with culling off and replaces it with fixed
  instances (34k stones on the harbour shot; a frame change then costs 0.05 s instead of seconds).
- **adaptive subdivision re-diced for the moving camera**: 6-7 s on a 3 x 5 km terrain. It is now turned
  off on meshes larger than 400 m (their displacement stays as bump); close-up patches keep it.

`WORLDKIT_FREEZE=0` skips both.

## No GPU idle between shots (`job.py` build pipeline)
A shot's build runs on the CPU (minutes for a big scene) while the GPU waits. `job.py` overlaps them:
while shot *i* renders, shot *i+1* is built in the background (`render_scene.sh --build-only`, log in
`OUT/<shot>/logs/prebuild.log`), so only the first build keeps the GPU idle. Shot *i+1* then starts with
"reusing scene.blend". It needs ≥ 16 GB of free RAM when it starts (`WORLDKIT_PREBUILD_MIN_GB` changes the
threshold); otherwise that shot builds the usual way. `--no-prebuild` turns it off.

## Getting results back (`scripts/results.py`)
Every run can leave one archive: `job.py ... --pack` (or `"results": {"auto_pack": true}` in job.json) writes
`out/<name>/<name>_<mode>_results.tar` with the frames, reports, tracks, still checks, credits and fingerprints of
the run (no scene.blend unless `--with-blend`), plus the folders listed in `"results": {"extra": [...]}` (e.g. AI
models generated on the GPU). Download that one file; on the laptop
`python3 scripts/results.py import <archive> --job <project>/job.json` puts every file back where it belongs
(identical files skipped, `--dry-run` to preview, `--keep` to never replace). `results.py list <archive>` shows
what is inside and the git commits it was made with. A Lightning **Job** may lose its disk when it ends: run
from the Studio terminal (nohup) or copy the archive to persistent storage before the job finishes.

## Several GPUs
On a machine with more than one GPU (e.g. Lightning's T4 x2), `render_scene.sh` pins each parallel render job to one
card (`CUDA_VISIBLE_DEVICES`), the card with the most room first (`scripts/gpuplan.py`), so `--jobs 2` on 2 cards =
one job per card, `--jobs 4` = two per card; `--jobs auto` plans up to what fits on all cards. `WORLDKIT_PIN_GPUS=0`
gives every job every card (Blender's default; the plan then counts the smallest card). A worker added while the
shot runs goes to the card with the most room.

**Tuning limits** (environment): `WORLDKIT_MAX_JOBS` caps the workers per shot, `WORLDKIT_MAX_WORKERS_PER_GPU` (8)
per card, `WORLDKIT_VRAM_CAP` (default 0.90) and `WORLDKIT_VRAM_MARGIN_MB` (1536) set the budget per card. The
start count still follows the GPU class table; growth beyond it follows the live readings.

## Several shots at once
`job.py --parallel-shots N` runs at most N shots side by side on the same GPU(s), each with `WORLDKIT_JOBS_PER_SHOT`
renders (default 1), a fixed count. Without `--parallel-shots`, job.py runs as many shots as fit and moves workers
between them frame by frame (*Frame-level workers* below). Each shot logs to
`OUT/<mode>/<shot>/logs/run.log`. A shot starts only when its memory fits next to the running ones (see the
automatic plan below), so `--parallel-shots 2` is safe on a T4 with only the manifest's weight labels. To use
several machines instead, split with `--only` (e.g. `--only A,B,C` and `--only D,E,F`) and import every results
archive on the laptop.

## Automatic GPU plan (`scripts/gpuplan.py`)
Without flags, `job.py` adapts to the machine it runs on (T4 16 GB, L4/A10G 24 GB, A100 40/80 GB, H100, several
GPUs). It prints the plan at the start and copies it into `JOB_REPORT.md`:

```
python3 scripts/gpuplan.py job.json [--mode preview|look] [--hw A100-80]   # the plan (what-if with --hw; no GPU: says so)
python3 scripts/gpuplan.py --profiles                                     # built-in profiles: T4 2xT4 L4 A10G A100-40 A100-80 H100 none
```

**Memory per render (MiB), best source first:**
1. *measured*: the peak of an earlier run of the shot (per process from `nvidia-smi --query-compute-apps`, else
   the card's rise over its baseline divided by the renders on it), kept in `OUT/scene.json` and
   `out/<name>/<mode>/vram_history.json`; scaled up if the new build's estimate grew;
2. *build estimate* x 1.15 (`WORLDKIT_VRAM_EST_FACTOR`): `render.py build` writes `scene.json`
   `"vram_estimate_mb"` and `"vram_breakdown"`: kernel/context/path states (1100 MB, `WORLDKIT_VRAM_KERNEL_MB`;
   +200 with volumes), textures actually used (sizes read from file headers: PNG, JPEG, EXR half/float, HDR, TIFF,
   WebP; 1 or 4 channels, byte/16-bit/half/float, UDIM tiles, the Simplify texture limit), unique meshes (render
   subdivision levels, 48 + 96 BVH + 24 per UV map bytes per triangle, 32 per vertex), instances (512 B each),
   curves/points, VDB volumes, film passes at the render size, OIDN on the GPU, the GPU compositor (added to the
   rest, since the presets keep persistent data). It also writes `"ram_estimate_mb"` (host RAM per render);
3. *manifest label*: `"vram_gb": 9` or `"weight": "heavy" | "medium" | "light"` (10 / 7 / 4 GB), used before any build;
4. a floor: after an out-of-memory with n renders on a card, never less than VRAM / n.

**Rules.**
- Budget per card = VRAM - max(1.5 GB `WORLDKIT_VRAM_MARGIN_MB`, 10 % `WORLDKIT_VRAM_CAP`) - memory other
  processes hold. (T4 13.5 GB, L4 20.7 GB, A100-80 72 GB.)
- Renders per card = floor(budget / need), capped by the class table (T4 3, L4/A10G/24 GB RTX 4, A100-40 4,
  A100-80/H100 6: beyond that more processes stop adding throughput). Renders per shot = the sum over pinned cards
  (the minimum with `WORLDKIT_PIN_GPUS=0`), capped by CPU cores / 2 (`WORLDKIT_CORES_PER_RENDER`), free RAM /
  RAM per render (4 GB kept, `WORLDKIT_RAM_RESERVE_GB`) and `WORLDKIT_MAX_JOBS`. At least 1, with a warning when
  even one does not fit (and the manifest's `"vram_hints"` advice for the biggest part, e.g. textures).
- `render_scene.sh --jobs auto` plans the **start** count after the build (no probe); the workers then follow the
  live load (next section). `tune.txt` keeps one line per run with the plan.
- Each render is pinned to the card with the most room (`WORLDKIT_GPU_SLOTS=0,1,0` forces it).
- Parallel shots (auto): up to max(2, GPUs) shots, or as many as the CPU allows on look passes and whenever the GPU
  stays under 30 % (CPU-bound runs). A shot starts only if its renders fit next to the running ones **both** by
  estimate (running shots' renders x their need) **and** by live free VRAM (`nvidia-smi`); otherwise a lighter shot
  further down the queue may start first (heavy pairs with light), else it waits. Unknown shots are built first
  (background prebuild) to learn their need. Each shot starts with about its alone-count / lanes workers; job.py
  then adds workers to any running shot from the live load.
- Watchdog: a card above 97 % VRAM for 20 s with several renders gets no new work until it cools down
  (`WORLDKIT_WATCHDOG_PCT`, `WORLDKIT_WATCHDOG_S`).

**Out of GPU memory: a ladder that never stops the job.**
1. A worker runs out of memory (Cycles/CUDA/OptiX/HIP messages in its own log, checked after every frame): its
   frame is removed (it may be black) and re-queued, the card gets one worker less (a cap for the rest of the
   shot), and the shot's need per worker is raised to that worker's observed peak; the other workers go on.
   Next to *other shots* (job.py, another shot's memory on the card), the shot ends there instead and job.py runs
   it again with one parallel shot less (only its missing frames).
2. Down to a single worker.
3. A single worker still out of memory on a frame: that frame is retried by a fresh worker with a lighter fallback:
   Simplify texture limit 2048, then 1024, then 1024 + a quarter of the samples (`worldkit/render.py degrade`; a
   stricter limit the scene has is kept). Two frames failing at one level move the rest of the shot to the next
   level (no worker restart per frame). These frames are listed as **degraded** in `REPORT.md` and `JOB_REPORT.md`.
4. Still out of memory at the last level: the frame is marked **failed**, the shot renders everything else, the job
   goes on with the next shots, and `JOB_REPORT.md` lists the failed frames with the exact command that re-renders
   only them (`render_scene.sh ... --frame-list 12,40`). Shot exit code 75.

Every event goes to `OUT/oom.txt` (all runs), `REPORT.md` (this run) and `JOB_REPORT.md`. A floor (VRAM / renders
that did not fit) is kept in `vram_history.json` for the next plan.

**Crashes and hangs.** A worker that dies leaves its claim behind: the controller re-queues the frame at once (the
claim's process is dead) and starts another worker (`WORLDKIT_WORKER_RETRIES`, 3 per shot). A worker with no log
output and no finished frame for `WORLDKIT_HANG_S` (900 s; Cycles prints sample progress continuously) is killed
(GPU hang, a card that disappeared) and its frame re-queued. Frames still missing are listed with the same
re-render command; the job goes on. A claim from another machine on a shared disk is taken over after
`WORLDKIT_CLAIM_TIMEOUT_S` (2 h).

**Resume.** Re-running the same command (`job.py`, `render_scene.sh`) skips every frame on disk, removes empty
placeholders, re-queues claims of dead workers and retries last run's failed frames from the normal level.

**Overrides always win:** `--jobs N`, `--parallel-shots N`, manifest `"jobs"`, `"look_jobs"`, `"parallel_shots"`,
and every environment cap above. The out-of-memory backoff still applies to explicit counts.

## Frame-level workers (`gpuplan.py` FrameQueue, Governor, ShotRunner)
The last L4 preview (1 card, 24 GB, 8 cores, 29 GB RAM) showed why a fixed count per shot is wrong: a frame took
~10 s of which ~3 s on the GPU (frame change 2.5 s, scene sync 4 s, saving 0.5 s), 6 of 11 shots ran with one
render at 15-20 s per frame and the others with two at ~5 s, while VRAM peaked at ~15 GB of 24. The render step is
now a controller per shot (`gpuplan.py --render`, run by `render_scene.sh`):

- **Queue.** `OUT/queue/frames.json` lists the frames; a worker claims one with `claim_<frame>` (`O_CREAT|O_EXCL`),
  renders it (Blender's own animation path for that single frame, so passes, File Output nodes and handlers behave
  as with `-a`), saves it, appends its timing to `frames.jsonl`, and claims the next. `stop_w<k>` asks worker *k*
  to leave after its frame. Outputs do not depend on which worker rendered a frame.
- **Measured, not guessed.** Per-process VRAM (`nvidia-smi --query-compute-apps`, else the card's rise / workers)
  gives each worker's peak (scene load) and its steady state after the first frame; those replace the estimate or
  label, which only decide the start count.
- **Decisions** (`Governor`, standalone in the shot's controller, or in `job.py` across all running shots, which
  sends `control.json` to the shot): **+1 worker** to the shot with the most frames left per worker when, over the
  last `WORLDKIT_WORKER_HOLD_S` (15 s) since the last change and the last scene load, the card's *mean* GPU
  utilisation is under `WORLDKIT_GPU_TARGET_PCT` (85 %), the card has room for the measured peak + its transient
  spike (loading workers keep the rest of their peak reserved), the CPU is under `WORLDKIT_CPU_HIGH_PCT` (92 %) and
  would stay under it with one more worker (busy x (n+1)/n), free RAM - 4 GB holds one more worker (measured RSS),
  no worker is loading, and at least `WORLDKIT_MIN_FRAMES_PER_WORKER` (2) frames are unclaimed. **-1 worker** (it
  exits after its frame, never the last one) when a card's VRAM goes above VRAM - margin/2, or when the CPU stayed
  saturated over the window (no growth back past that count for `WORLDKIT_WORKER_COOLDOWN_S`, 4 x hold). At most
  one change per `WORLDKIT_WORKER_GAP_S` (5 s); starts are staggered by `WORLDKIT_STAGGER_S` (10 s) while a scene
  loads. Without utilisation readings (no `nvidia-smi`) it never adds. `--jobs N` fixes the count.
- **Observability.** `gpu_log.csv` gains CPU busy % and RAM per sample; `REPORT.md` gains the per-phase timing
  (Blender's status lines give scene sync vs path tracing; `render_pre`/`render_post`/`render_write` handlers give
  frame change, compositor and saving), a CPU-/GPU-bound verdict, steady vs first-frame time, and the workers'
  timeline (`workers.json`); `JOB_REPORT.md` lists job.py's +1/-1 decisions.

**What to expect on an L4.** Light shots (3-6 GB measured per worker) grow to 3-5 workers until the 8 cores saturate
(each worker syncs its scene on the CPU); heavy shots (~9.5 GB) stay at 2 by VRAM (2 x 9.5 GB + spike in a 20.7 GB
budget) and RAM (each worker holds its own host copy of the scene). Throughput is then limited by the CPU work per
frame: with ~7 s of CPU and ~3 s of GPU per frame, expect roughly 3-4 s per frame on light shots and ~5 s on heavy
ones, and GPU utilisation well above the 1-9 % mean of that run (which also counted the build time). Short preview
shots (4 frames) gain little: a worker added after the first frame costs a scene load.

## Build reuse across look / preview / final (`scripts/buildkey.py`)
`render.py build` records in `scene.json` what the build depended on (`"build_inputs"`: the scene file, its args,
the quality, hashes of every engine/project module it imported and of the .json/.yaml/.csv files next to the scene,
the `WORLDKIT_*` build switches plus the manifest's `"env"` names, git commits for information) and a
`"build_key"`. Before building shot X, `render_scene.sh` looks at `out/<name>/{look,preview,final}/X/`: a build
whose inputs all still match is hard-linked ("reused build from look/X"); anything different rebuilds (the reason
is printed), and `--rebuild` always rebuilds. The quality is part of the key unless the scene module declares
`BUILD_QUALITY_INDEPENDENT = True`; then gpu_preview/gpu_fast/gpu_final share a build and the jobs apply the target
preset's resolution, samples, noise threshold and bounces at render time (`WORLDKIT_RENDER_QUALITY`); gpu_max and
gpu_hero always build apart (displacement, dicing). A scene module can add `BUILD_ENV = [...]` and
`BUILD_INPUTS = [...]` (extra files) to its key.

## GPU side tasks (idle GPU time)
Non-render GPU work fills the windows where the GPU idles (scene builds, CPU-bound crowds, look passes):

```json
"gpu_tasks": [{"id": "museum3d", "cmd": "bash scripts/gen3d.sh photos/ models/", "vram_gb": 12, "priority": 1,
               "env": {"X": "1"}, "after": "other_task_id"}]
```

Commands (and the manifest's `"after"`) may use `{repo}` (the engine root), `{project}` / `{manifest_dir}` (the
job.json folder) and `{out}` (the mode's output folder), e.g. `"cmd": "bash {repo}/scripts/gen3d.sh {project}/photos
{out}/models"`; `$VARS` work through the shell. Tasks also come from `job.py --queue "<cmd>"` (repeatable, `WORLDKIT_TASK_VRAM_GB`, default 8), or files dropped in
`<manifest dir>/queue.d/` while the job runs (`*.json` like above, or `*.sh` with `# vram_gb: N` / `# priority: N`
lines). A task starts when its card has been under 30 % for 20 s (`WORLDKIT_TASK_IDLE_PCT`, `WORLDKIT_TASK_IDLE_S`),
fits by estimate and live VRAM, **and** leaves room for the next shot's planned renders (renders always come
first). Tasks run to completion on one card, log to `OUT/<mode>/tasks/<id>.log`, are retried once after an
out-of-memory error, and are listed in `JOB_REPORT.md`; at the end of the run the waiting ones run on the free GPU,
or are reported as not run (too big, failed dependency, no GPU).

Ready-made entries: `worldkit.motionbank.variant_task(...)` (motion variants) and
`python3 post/musicgen.py task --spec reel.json --task-spec ../reel.json` (an AI music bed for a non-commercial
video, see pipeline.md "Maqam music").

**What only a GPU run confirms:** the estimate's constants (kernel/path-state size, BVH bytes, OIDN and compositor
memory) are from Cycles' storage layout, not measured here; the first runs' measured peaks (`REPORT.md`,
`vram_history.json`) calibrate each shot.
