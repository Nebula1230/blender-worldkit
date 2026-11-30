# Rendering on a laptop CPU

Target: a laptop with no dedicated GPU (tested on an Intel i5-1345U, 2 performance + 8 efficiency cores, Iris Xe integrated graphics, 30 GB RAM). Eevee runs on the integrated GPU; Cycles GPU does not support Iris Xe, so Cycles would run on the CPU.

## The pipeline

```text
scene script ──► finish.render_preset("final")   720×1280, every 2nd frame, tuned Eevee
             ├─► finish.handheld(cam, ...)       recorded camera shake (Camera Shakify)
             ├─► finish.look(scene, ...)         mist haze (sky untouched), bloom, lens dispersion
             └─► render → OUT/frames/####.png
post/reelpost.py OUT/frames OUT/clip.mp4 --step 2
             ├─► RIFE v4.6 (Vulkan on the iGPU)  restores the skipped frames
             ├─► Lanczos + unsharp               → 1080×1920
             └─► grade, 1 px CA, vignette, temporal grain → H.264 CRF 17
```

Work in three passes per shot:

1. **Preview** (`preview`, 360×640, 8 samples): about 6 s per rendered frame on the test yard. Render a few frames or one still at the key moment and review it before anything else.
2. **Look-dev**: change one thing per pass (light *or* material *or* camera), 3–5 passes.
3. **Final** (`final`) overnight, then `reelpost.py`.

## Benchmark (examples/yard.py: 11 people, 3 scatter layers, 5 props, 2 s of animation)

| | Before | After |
|---|---|---|
| Resolution | 1280×720 | 720×1280 (same pixels) |
| Frames rendered | every frame | every 2nd (RIFE fills) |
| Scatter | full-detail scans, no culling | `max_polys` LOD + 25 m camera culling |
| Eevee | defaults | 32 samples, no ray tracing, 1 shadow ray |
| **Per rendered frame** | **546 s** | **25.6 s** |
| **Per final frame** | **546 s** | **12.8 s** (~40× faster) |
| Post | — | RIFE 24→47 frames in 49 s; whole post 35 s per second of video |

A 1-minute reel ≈ 720 rendered frames × 25.6 s ≈ **5 h**, plus ~35 min of post: one overnight run.

Second measurement (`scripts/run_all.sh --cpu`, same scene, fewer competing jobs on the machine): **13.5 s per rendered frame = 6.8 s per final frame**, projecting ~2.7 h of rendering for a 1-minute reel. The machine's load matters as much as the settings.

Where the time went: scatter was 20 of 22 s on a preview frame. 1,900 scattered stones at 5k–54k faces each was about 38 M polygons. Decimating sources to 400–1,200 faces and culling beyond 25 m took the preview from 22 s to 6 s per frame. People cost ~2.5 s per frame; scene evaluation per frame is ~0.1 s.

## Rejected on this hardware

- **Real-ESRGAN** upscaling: `x4plus` took 3 min 43 s for one 1280×720 frame on the iGPU; the fast `animevideov3` model smears realistic textures into a painted look. Lanczos + unsharp is better here.
- **AI realism pass, AI foley (MMAudio, HunyuanVideo-Foley), image-to-3D (TRELLIS.2)**: need a CUDA GPU; see [gpu.md](gpu.md).
- **Stable Audio Open Small** (sound effects on CPU): runs on CPUs but is gated on Hugging Face (needs your account and an access token) and its licence terms are reported inconsistently; check before commercial use.

## Make the machine fast before a long render

The benchmark above ran while other heavy jobs shared the laptop (load average 11.5 on 12 threads, 2 GB RAM free). Before an overnight render:

- Run **one** Blender render at a time.
- Stop containers and background services you don't need (`docker compose stop`, VMs, Wine apps).
- Exclude render and asset folders from the desktop file indexer (GNOME: Settings → Search → Search Locations, or `tracker3` config), or it will re-index every frame.
- Use the performance power profile: `powerprofilesctl set performance` (laptops on battery or "powersave" run far below their boost clocks).
- Keep the laptop plugged in and ventilated; thin laptops throttle under sustained load.

## Cheap realism that costs no render time

From the art-direction rules this toolkit was built with:

- **Light first.** A low sun (5–10°) behind the subject gives long shadows, rim light on people and lit haze. A flat overcast HDRI looks fake no matter what else you do. Prefer Blender's physical Nishita sky set to the real sun position over a hazy HDRI.
- **Depth layers.** Foreground silhouette, midground action, background shapes. In 9:16, fill the frame edge to edge (street facades, cliffs, foreground props); keep important things between y≈450 and y≈1450 of 1920 (text-safe bands).
- **Something changes in every shot**: a reveal, a crossing, light breaking through.
- **Backlit people read as silhouettes**, which hides CG skin and clothing limits.
- Camera shake at 0.3–0.6, motion blur, grain and a gentle grade remove the "video game" sheen. They don't save a weak composition.
