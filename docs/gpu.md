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

Pick a Docker template that exposes the full driver (`NVIDIA_DRIVER_CAPABILITIES=all`): without it Eevee and RIFE can't use the GPU (Cycles still can).

The script prints which Cycles backend it found (`OPTIX` on RTX cards). Copy your scene scripts and `data/polyhaven` cache across (`rsync -avz data/ host:blender-worldkit/data/`) to avoid re-downloading assets.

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
2. **Tune.** `--jobs auto` renders 3 probe frames per job with 1, 2, 3, 4 parallel Blender processes and keeps the count with the best frames per minute that stays under 90 % VRAM (`OUT/tune.txt`). Parallel jobs fill the gaps while one job's CPU prepares its next frame.
3. **Render.** Every job opens the same `.blend` and walks the whole frame range; each frame is claimed with a placeholder file, so jobs balance themselves and no frame renders twice. Empty placeholders from a crashed run are deleted first, so the next run resumes.
4. **Report.** `OUT/REPORT.md` (seconds per frame per job and overall throughput, mean/max GPU utilisation, VRAM peak, missing frames) and `OUT/gpu_log.csv` (`nvidia-smi` every 2 s).

Test it on a laptop: `scripts/render_scene.sh worldkit/examples/yard.py --quality gpu_preview --cpu --scale 20 --frames 1-2`.

**Keep the GPU busy.** Between frames Blender works on the CPU (animation, scatter, motion blur, saving the PNG); the first GPU run showed the GPU idle ~90 % of the time at 2.8 GB of VRAM. The presets run the compositor and OIDN on the GPU, and `render_scene.sh` adds parallel jobs. Aim for > 80 % mean utilisation in `REPORT.md`.

Then finish without interpolation:

```bash
python3 post/reelpost.py OUT/frames OUT/clip.mp4 --step 1
```

Scene-side, a GPU allows what the CPU path avoids: higher `max_polys` on scatter sources (2–5k), longer `cull_distance`, `subdiv=True` for mid-ground people, volumetric fog instead of mist-pass haze, real fire/smoke (Mantaflow) baked on the GPU machine's CPU cores.

## Estimated time for a 1-minute reel (1,440 frames, 1080×1920) on one RTX 4090

| Step | Estimate | Notes |
|---|---|---|
| Build scenes (crowds, scatter, assets) | 15–30 min | ~8 shots |
| Final render, Cycles | 1.5–4 h | 720 frames at 10–20 s with `--step 2`; every frame doubles it; simple space shots are faster |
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
- **ComfyUI side:** start it (`tools/ComfyUI/.venv/bin/python tools/ComfyUI/main.py --listen 127.0.0.1`), open it through an SSH tunnel, load Workflow → Browse Templates → Video → Wan VACE, feed the depth sequence as the control video and one graded beauty frame as the reference image. This step stays manual: workflows change with every ComfyUI/Wan release.
- **Use it for** organic scenes (people, nature, streets). **Avoid it for** precise engineering mechanisms, text, diagrams and anything that must stay physically exact: details drift and flicker between chunks, and every "fact" it invents is unlabelled stylisation.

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

## Faster finals

`scripts/job.py` takes three overrides on top of the manifest:

| Option | Effect | Cost on a phone screen |
|---|---|---|
| `--every 2` | renders every 2nd frame (half the time); fill the gaps with RIFE: `post/reelpost.py FRAMES OUT.mp4 --step 2` | slight ghosting on very fast hands only |
| `--quality gpu_fast` | 1080x1920, up to 64 samples, noise threshold 0.05, OIDN (~60 % of `gpu_final`) | practically none |
| `--jobs N` | fixed number of parallel renders per shot: skips the tuning probe (~5 min per shot) | none |

Manifests can set the same as `"final_every"` and `"jobs"`. Take N from a previous run's `tune.txt`.

## Look passes and still checks

An art-direction iteration should cost minutes of GPU, not hours:

```bash
python3 scripts/job.py --look --only E,F          # out/<name>/look/<shot>/frames + REPORT.md + STILLCHECK.md
python3 scripts/job.py --look --rebuild           # after a code change (the build is reused otherwise)
```

`--look` renders the normal build (the manifest's preview quality) with render-time overrides: ~360x640
(33 % of 1080x1920, `WORLDKIT_LOOK_SCALE`), 8 samples + OIDN (`WORLDKIT_LOOK_SPP`), no motion blur, every
15th frame (`--every`, manifest `"look_every"`), one job without the tuning probe (`--jobs`, `"look_jobs"`).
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
card, round-robin (`CUDA_VISIBLE_DEVICES`), so `--jobs 2` on 2 cards = one job per card, `--jobs 4` = two per card;
`--jobs auto` probes up to 4. `WORLDKIT_PIN_GPUS=0` gives every job every card (Blender's default). Look passes run
2 jobs by default (`look_jobs` in the manifest).

**Tuning limits** (environment): `WORLDKIT_MAX_JOBS` (default 4) caps how many parallel renders `--jobs auto`
probes, `WORLDKIT_VRAM_CAP` (default 0.90) the share of VRAM a job count may peak at, `WORLDKIT_RAM_FREE_MIN`
(default 20 %) the system RAM that must stay free. To fill the card: `WORLDKIT_MAX_JOBS=6 WORLDKIT_VRAM_CAP=0.95`.
More VRAM in use only helps while frames/minute still rise; the probe keeps the fastest count it measured.

## Several shots at once
`job.py --parallel-shots N` runs N shots side by side on the same GPU(s), each with `WORLDKIT_JOBS_PER_SHOT`
renders (default 1) instead of the auto probe (probes would fight over VRAM). Use it when a shot's renders wait on
the CPU (heavy animated crowds): another shot keeps the GPU busy. Each shot logs to `OUT/<mode>/<shot>/logs/run.log`.
Mind VRAM: N shots x renders per shot x the heaviest shot's memory must fit (on an L4, 2 x 1 or 2 x 2 for most reels).
To use several machines instead, split with `--only` (e.g. `--only A,B,C` and `--only D,E,F`) and import every
results archive on the laptop.
