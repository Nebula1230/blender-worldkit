# blender-worldkit

Build **rich, lived-in Blender worlds from Python, headless**: crowds of distinct, dressed people animated with real motion capture, scattered vegetation and debris, real scanned props, physical skies — then render them fast on a **laptop CPU** or at full quality on a **GPU**, and finish them into vertical reels (9:16) with frame interpolation, grade and grain.

Made for short science/engineering videos (Reels, Shorts, TikTok) where shots must be full of life instead of empty and repetitive. Everything is free and open: MPFB/MakeHuman (CC0 assets), CMU motion capture, OpenScatter, Camera Shakify, Poly Haven (CC0), RIFE, ffmpeg.

```text
worldkit/          Blender-side Python package (runs inside `blender -b --python`)
  people.py        random, dressed, rigged humans (MPFB randomizer, `cmu_mb` rig)
  mocap.py         CMU BVH → MPFB retargeting, baked to keyframes, seamless loop detection
  crowd.py         many people with clips, random phase/speed, ground snapping
  scatter.py       script-driven OpenScatter layers (density, masks, keep-out, culling, wind)
  polyhaven.py     cached Poly Haven models / HDRIs / PBR materials, LOD decimation
  finish.py        CPU + GPU render presets, handheld camera, haze/bloom/lens look
  config.py        paths (env vars, defaults inside the repo)
  examples/yard.py integration test scene + before/after benchmark
post/reelpost.py   frames → finished mp4: RIFE in-betweens, upscale, grade, vignette, grain
post/foley.py      AI sound effects from the picture (MMAudio, GPU) muxed into the mp4
scripts/run_all.sh ONE COMMAND: install → preview → final render (GPU or CPU) → post → report
scripts/setup.sh   installs extensions, asset packs, mocap clips, RIFE, ffmpeg
scripts/gpu_cloud_setup.sh   same on a rented GPU box + ComfyUI/Wan VACE, MMAudio, TRELLIS.2
docs/              how it works, CPU pipeline, GPU guide, assets & licences, pitfalls
claude-skill/      SKILL.md to drop into a Claude Code project (.claude/skills/populated-worlds)
```

**Where this is going:** [docs/VISION.md](docs/VISION.md) (what a finished video should be, the studio rubric, the layers, the roadmap).

## Quick start

One command does everything (installs, renders the test scene on the GPU if there is one, otherwise on the CPU, finishes it to mp4 and writes `out/REPORT.md` with the timings):

```bash
git clone https://github.com/Nebula1230/blender-worldkit && cd blender-worldkit
scripts/run_all.sh                                   # laptop or GPU machine, core install
scripts/run_all.sh --setup-args "--all" --depth --foley "busy yard, footsteps, wind"   # GPU: + AI tools
```

Step by step:

```bash
scripts/setup.sh --download-blender          # or: --blender /path/to/blender (4.5 LTS)
BL=tools/blender/blender

# 5-frame preview of the test yard (11 people, 3 scatter layers, props, haze, handheld camera)
$BL -b --python worldkit/examples/yard.py -- /tmp/yard preview 1 9

# 2 seconds at reel quality on a CPU, then finish to 1080x1920 mp4
$BL -b --python worldkit/examples/yard.py -- /tmp/yard after 1 48
python3 post/reelpost.py /tmp/yard/frames /tmp/yard/yard.mp4 --step 2
```

Using it in your own scene script:

```python
import sys; sys.path.insert(0, "/path/to/blender-worldkit")
from worldkit import crowd, finish, polyhaven as ph, scatter

ph.world_hdri("drackenstein_quarry_puresky")
rocks = ph.model_collection(["boulder_01", "namaqualand_boulder_02"], "src_rocks", max_polys=6000)
scatter.layer("rocks", ground, rocks, density=0.05, min_distance=3, scale=(0.5, 1.4),
              avoid=path_mesh, cull_distance=200)

clips = {"walk": crowd.Clip("08_01"), "lift": crowd.Clip("26_10", root_motion=False)}
crowd.populate([(x, y, yaw_deg, "walk"), (2, 3, 160, "lift")], clips, frame_end=240, ground=ground)

finish.render_preset(scene, "final")        # CPU laptop   | "gpu_final" on a GPU
finish.handheld(camera, "INVESTIGATION", 0.45)
finish.look(scene, haze=0.35, bloom=0.3, dispersion=0.012)
```

## Rendering on a GPU

Any scene module that defines `build(quality, args)` renders with one command. The command builds the scene once, picks how many parallel jobs the card can take, renders, and writes `OUT/REPORT.md`. See [docs/gpu.md](docs/gpu.md).

```bash
scripts/render_scene.sh worldkit/examples/yard.py --quality gpu_final --jobs auto -- --crowd 300 --haze --end 48
```

The command doesn't need a terminal session and resumes where it stopped: it reuses the saved scene and skips finished frames. That makes it a good fit for a background job on a rented GPU, including cheaper interruptible machines.

### One fixed command: the job finds the video

```bash
python3 scripts/job.py              # final quality
python3 scripts/job.py --preview    # a few stills per shot, preview quality
python3 scripts/job.py --plan       # print what would run, render nothing
python3 scripts/job.py --list       # available videos
```

Each video is a manifest in `jobs/<name>.json`: its type, its shots (scene script, frames, arguments), the quality for preview and final, the output folder, and an optional finishing command. `scripts/job.py` detects which one to render, in this order:
1. a path given on the command line
2. `$WORLDKIT_JOB` (a path, or a name such as `WORLDKIT_JOB=yard_test`)
3. `./job.json`
4. `jobs/active.json` (a symlink to the manifest you want next; today `yard_test.json`)

It then renders every shot with `render_scene.sh` and writes `JOB_REPORT.md`, with one line per shot and links to each shot's `REPORT.md`. To change video, change the manifest (or `WORLDKIT_JOB`), never the job.

### A new video

```bash
python3 scripts/new_video.py alien --shots 8 --seconds 4 --dir /teamspace/studios/this_studio
cd /teamspace/studios/this_studio/alien && python3 ~/blender-worldkit/scripts/job.py --preview
```

This creates `alien/job.json` and one scene per shot (`shots/A.py` …), already wired to the GPU presets. Each shot renders a placeholder until you replace its `build_world()` and `camera()`. Keep video folders outside this public repo: the manifest points to them by path. The job finds `./job.json` when run from the video's folder, or `WORLDKIT_JOB=/path/to/alien/job.json` from anywhere.

### As a Lightning AI Job

Lightning AI **Jobs** (part of the Lightning AI platform, not the PyTorch Lightning library) run a command on a machine you choose, with no terminal kept open. Install the SDK with `pip install lightning-sdk`, then:

```python
from lightning_sdk import Job, Machine

job = Job.run(
    name="worldkit-render",
    machine=Machine.L4,          # the GPU you use; check the exact name in your SDK version
    command="cd /teamspace/studios/this_studio/blender-worldkit && "
            "WORLDKIT_OUT_ROOT=/teamspace/studios/this_studio python3 scripts/job.py",
    interruptible=True,          # cheaper; if the machine is reclaimed, run the job again: it resumes
)
job.wait()
print(job.status)
```

The command never changes: `jobs/active.json` (or a `WORLDKIT_JOB=name` prefix) decides what is rendered. `WORLDKIT_OUT_ROOT` puts the output in persistent storage.

Before you rely on it:

1. **The job must see the installed tools:** Blender in `tools/blender`, the extensions under `~/.config/blender`, the MakeHuman packs and the mocap clips. If your jobs start from the Studio environment, run `scripts/gpu_cloud_setup.sh` once in the Studio. If they start from a bare image, put `scripts/gpu_cloud_setup.sh &&` at the front of the command; that takes several minutes and ~1 GB on every run.
2. **Write `--out` to persistent storage** (your Studio folder or teamspace storage), not the job's temporary disk. Deleting a finished job can delete its artifacts.
3. **Machine names and `interruptible`** depend on your SDK version and plan. Check them in the [Lightning SDK](https://github.com/lightning-ai/sdk).
4. **Run the same command once in a Studio terminal first.** Once it works there, move it into a job.

## Measured results (test yard, Blender 4.5.17, Intel i5-1345U laptop, no dedicated GPU)

| Setting | Time per final frame | 1-minute reel (1,440 frames) |
|---|---|---|
| Before: Eevee defaults, 1280×720, every frame, full-detail scatter | 546 s | ~9 days |
| After: CPU pipeline (720×1280, every 2nd frame + RIFE, LOD + culling) | **12.8 s** busy machine / **6.8 s** quieter (+ post) | **~2.7–5 h render + ~35 min post** |
| Estimate: rented RTX 4090, Cycles 1080×1920 every frame | ~10–20 s at much higher quality | ~2.5–5 h, ≈ $1–3 |

The CPU numbers were measured while other heavy jobs shared the machine; a quiet machine should be faster. The GPU row is an estimate, see [docs/gpu.md](docs/gpu.md).

## Documentation

- [docs/modules.md](docs/modules.md): every module, its API and how it works (retargeting math, loop detection, scatter wiring)
- [docs/cpu-pipeline.md](docs/cpu-pipeline.md): rendering on a laptop: presets, post, benchmark, what to stop while rendering
- [docs/gpu.md](docs/gpu.md): GPU path: cloud GPUs and SheepIt, Cycles presets, AI realism pass (Wan VACE / ComfyUI), AI foley, image-to-3D, timings and costs
- [docs/assets-and-licenses.md](docs/assets-and-licenses.md): every external asset and tool, version, licence, what was rejected and why
- [docs/pitfalls.md](docs/pitfalls.md): bugs hit while building this and how the code avoids them

## Requirements

- Linux x86_64, Blender **4.5 LTS** (tested 4.5.17). Several alternatives (KIRI Scatter, Mixaify) need Blender 5; worldkit stays on 4.5.
- `curl`, `unzip`, `tar`, Python 3.9+ (for `post/reelpost.py`, standard library only).
- A Vulkan driver for RIFE (Intel/AMD Mesa or NVIDIA). CPU fallback works but is slower.
- ~0.5 GB for tools and packs, plus Poly Haven downloads as you use them (cached in `data/`).

## Licence

GPL-3.0-or-later (see [LICENSE](LICENSE)), because the code runs inside Blender and drives GPL add-ons (MPFB, OpenScatter, Camera Shakify). Downloaded assets keep their own licences: see [docs/assets-and-licenses.md](docs/assets-and-licenses.md).
