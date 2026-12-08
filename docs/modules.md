# Modules and how they work

All modules run **inside Blender** (`blender -b --python your_scene.py`). Add the repo root to `sys.path` first. Paths come from [`worldkit/config.py`](../worldkit/config.py) (env vars `WORLDKIT_DATA`, `WORLDKIT_CMU`, `WORLDKIT_MOCAP_CACHE`, `WORLDKIT_POLYHAVEN`, `WORLDKIT_TOOLS`, `WORLDKIT_EXT_REPO`).

## people: random dressed humans

```python
rig = people.make_person(seed=7, location=(0, 0, 0), yaw_deg=90, spec=None, collection=None, subdiv=True)
spec = people.default_spec(subdiv=False, outfits="casual,work,sport", head_chance=0)
```

- Uses MPFB's own randomizer (`characterbuilder.build_character`): phenotype, skin, eyes, hair, eyebrows, clothes, with the **`cmu_mb` rig**, whose bone names match the CMU BVH files exactly.
- Returns the armature; body, clothes and hair are its children and deform with it.
- **Clothes:** the MakeHuman system assets ship whole outfits named `*_casualsuitNN`, `*_worksuit01`, `*_elegantsuit01`, `*_sportsuit01`. MPFB's randomizer only matches them through the full-body slot (default chance 25%), so by default ~75% of people come out in shoes only. `default_spec` forces the full-body slot and filters outfit families by keyword.
- About 5 s per person. Use `subdiv=False` for anyone not close to camera.

## mocap: CMU BVH → MPFB, baked

```python
clip = mocap.load_clip(path_to_bvh, fps=None, cache_dir=config.MOCAP_CACHE)
mocap.apply_clip(rig, clip, frame_start=1, speed=1.0, loop_to=None, root_motion=True, face_forward=True)
start, end = mocap.find_cycle(clip)
```

**Sampling.** `load_clip` imports the BVH with Blender's importer, moves the armature into a throwaway scene and samples it there through that scene's depsgraph. This matters: `frame_set` on the real scene would re-evaluate every character already built (minutes per clip once a crowd exists). The capture is sampled **at its own rate** (`bvh_rate`: 120 fps for CMU, on the importer's exact key times), then **low-passed and resampled** to the scene rate (`resample_frames`: a Gaussian of `AA_SIGMA` = 0.4 frame, rotations as sign-aligned quaternion means): picking every 4th sample aliased capture jitter into the motion, and 25 fps interpolated Euler keys. Samples are pickled (`<clip>.bvh.<fps>fps.v3.pkl`). The first sampled frames are skipped: the cgspeed CMU release adds a T-pose as frame 1.

**Retargeting.** Rest poses differ (BVH: T-pose-ish; MPFB: A-pose), as do bone rolls and proportions. The transfer works on world-space deltas:

```text
target_rot(f) = source_rot(f) · source_rest_rot⁻¹ · target_calib_rot
```

`target_calib` is the MPFB rest skeleton swung bone by bone (top-down, minimal rotation) so each bone points where the BVH rest bone points. Per-bone twist differences cancel because both rest frames are related by a constant. From the desired armature-space matrices, each bone's `matrix_basis = (parent_pose · parent_rest⁻¹ · rest)⁻¹ · desired` is computed directly in Python (no depsgraph per bone), quaternions are made sign-continuous, and keys are written with `fcurve.keyframe_points.foreach_set`.

- **Facing:** a yaw `F` aligns the performer's hips (LeftUpLeg − RightUpLeg) with the target's. With `face_forward`, an extra yaw makes the performer face the rig's −Y at the clip's first frame, so **the rig object's rotation is the walking direction** (yaw 0 → −Y, yaw 90 → +X).
- **Scale:** root translation is scaled by the leg-length ratio (`LeftUpLeg+LeftLeg+LeftFoot`), so feet stay planted for any body.
- **Loops:** `find_cycle` searches the most self-similar span: 20 bones relative to the hips plus the hips' height, compared over three-frame windows (pose and velocity), away from the clip ends (numpy, milliseconds). `seamless(clip, c0, c1)` then eases the span's last `SEAM_W` = 8 frames into the frames just before its start (slerp, smoothstep, hips moved by the span's travel), so the end runs into the start with matching pose and velocity; loops replay that view and advance root motion by one span's travel per lap. Playback at a rate ≠ 1 interpolates between samples (no repeated frames). Measured 2026-12-05 (seam step ÷ the bone's usual p95 step): 81_08 haul walk 5.3 → 0.8, 17_08 5.0 → 0.85, 07_01 2.0 → 0.8.
- **Baked loops without frames before them** (a Mixamo FBX range): `crossfade_loop(action, f0, L)` blends the first 8 keys from the motion after the old end into the start, shortens the loop by 8 and adds a closing key (the rope pull: 20.7° snap → 1.4°).
- **QA:** `loop_seam(rig, action, f0, L)` → worst bone's seam step vs its p95 step and the root's; `agents.build` stores it per role (`STATS[role]["seam"]`) and warns above `agents.SEAM_RATIO_MAX` = 3; `tests/test_blender_motion.py` builds a small library and requires ≤ 1.5.
- **Fingers:** CMU finger and thumb channels are capture noise (30° a frame, 119° pops at a seam): `apply_clip(relax_fingers=True)` keeps them at rest relative to the hand; grip roles curl them afterwards.
- **Baked kilts:** `bake_skirt` closes the lap, smooths it wrap-around (`SKIRT_SMOOTH`) and, with `project=True`, alternates the push out of the legs with a narrowing smoothing (`SKIRT_PROJECT_ROUNDS` = 6): a single hard push kicked a heavy body's kilt 40–48° in one frame.
- **Foot plant:** `plant_root` passes the support from one foot to the other over `PLANT_SOFT_M` = 1.2 cm of foot-height difference (a logistic weight), not a hard switch that put a step in the hips' travel.
- **Blender 4.4+ slotted actions:** keys created through the legacy `action.fcurves` API land in a slot that is not auto-assigned; `apply_clip` assigns it (otherwise the character silently stays in rest pose).

## crowd: many people at once

```python
C = {"walk": crowd.Clip("07_01"), "lift": crowd.Clip("26_10", root_motion=False, loop=True, speed=(0.9, 1.1))}
rigs = crowd.populate([(x, y, yaw_deg, "walk"), ...], C, frame_end=240, seed=0,
                      collection_name="Crowd", subdiv=False, outfits="casual,work,sport", ground=None)
```

Preloads every clip once, builds each person with a different seed, and starts each clip at a random phase and speed so nobody moves in sync. `ground` raycasts each start height (walkers keep that height, so keep paths on gentle terrain). `crowd.Clip("07_01")` resolves to `<WORLDKIT_CMU>/07_01.bvh`; a path works too.

## scatter: OpenScatter from scripts

```python
scatter.layer(name, surface, instances, density=10.0, min_distance=0.0, seed=0, scale=(1, 1),
              random_rotation=(0, 0, 1), align_to_surface=False, slope_max=None, height_max=None,
              avoid=None, avoid_distance=1.0, cull_distance=None, collection=None, raw=None)
scatter.socket_ids()   # {"Panel/Name": "Socket_N"} for every input
```

OpenScatter's UI operators are generated code that needs a 3D View, so worldkit appends its `GN_ScatterSystem` node group from the installed extension and sets the modifier inputs directly. Many inputs share names (three "Seed"), so keys are `"Panel/Name"`. The group samples the **"Emitter"** input; "Surface Object" is only read with "Use Custom Surface" on. Everything else (noise/lines/tiles/image masks, wind, collision, proximity, attraction/repulsion between layers) is reachable through `raw={...}`. Instances still render when their source collection is hidden.

`cull_distance` enables OpenScatter's camera culling (only instances in the scene camera's view and closer than N metres).

## polyhaven: cached CC0 assets

```python
ph.search("models", categories=None)
ph.model(asset_id, res="1k", collection=None)            # glTF import, returns objects
ph.model_collection(ids, name, res="1k", hide=True, max_polys=None)   # scatter sources
ph.decimate(obj, max_polys)
ph.world_hdri(asset_id, res="2k", strength=1.0, rotation_z=0.0)
ph.material(asset_id, res="1k", scale=1.0, displacement=0.0)          # PBR from a texture set
ph.place(asset_id, location, rotation, scale=1.0, parts=None, merge=True, ground=True, height=None, expect=None)
ph.prototype(asset_id) / ph.dims(asset_id)                             # {part: (mesh, matrix)} / size in metres
```
`place` puts a copy of a scanned model in the scene **sharing its meshes** with every other copy (imported once per
build): merged into one grounded mesh (origin at the bottom centre, free to turn and to be driven), or `merge=False`
for an empty with one child per part, each keeping its own pivot (a clock's hands, a door, books of a set).
`expect=(x, y, z)` logs a model whose size is off from what the scene was designed for; an unreachable model logs
"skipped" and returns None.

Downloads go to `<WORLDKIT_POLYHAVEN>/<id>/<res>/` with the API's file manifest cached. **Always pass `max_polys` for anything scattered by the hundreds**: Poly Haven scans are 5k–100k faces each (see [pitfalls](pitfalls.md)).

## finish: render presets and look

```python
step = finish.render_preset(scene, quality="final", engine=None, vertical=True, motion_blur=True)
finish.enable_gpu()                       # → ("OPTIX", ["NVIDIA GeForce RTX 4090"]) or None
finish.handheld(cam, kind="INVESTIGATION", influence=0.5, scale=1.0, speed=1.0)
finish.look(scene, haze=0.0, haze_color=(...), haze_start=5, haze_depth=120, bloom=0.0,
            dispersion=0.0, distortion=0.0, exposure=0.0)
finish.export_depth(scene, out_dir, near=0.5, far=60.0)   # 16-bit depth PNGs for the AI pass
```

| Preset | Resolution | Frame step | Engine (default) | Samples |
|---|---|---|---|---|
| `preview` | 360×640 | 2 | Eevee | 8 |
| `final` | 720×1280 | 2 | Eevee | 32 (Cycles CPU: 24) |
| `hero` | 1080×1920 | 1 | Eevee | 64 |
| `gpu_preview` | 540×960 | 1 | Cycles GPU | 32 |
| `gpu_final` | 1080×1920 | 1 | Cycles GPU | 128 |
| `gpu_hero` | 2160×3840 | 1 | Cycles GPU | 256 |

- CPU presets turn off Eevee ray tracing, use one shadow ray, persistent data and AgX. Cycles on CPU uses adaptive sampling, OIDN, light tree, fast GI and short bounces.
- `handheld` adds a Camera Shakify shake (real recorded camera motion): `INVESTIGATION`, `THE_CLOSEUP`, `THE_WEDDING`, `WALK_TO_THE_STORE`, `HANDYCAM_RUN`, `OUT_CAR_WINDOW`. Influence 0.3–0.6 reads like a real operator.
- `look` builds the compositor in the art-direction order: **depth haze** from the mist pass that never touches the sky (transparent film, the sky comes back from the Environment pass), then bloom (Glare), then lens dispersion/distortion. Vignette, grade and grain happen in `post/reelpost.py`.

## camera: operated moves, lens character, framing checks

```python
from worldkit import camera
keys = [camera.key(t, eye, target, lens), ...]                       # hand keys (PCHIP: never overshoots)
keys = camera.path(keys, ease=["end", 64.6], settle=[(64.0, 0.012, 0.3)], breathing=0.015, streak=None)
keys = camera.path(keys, ease={4.0: sledge_velocity7})                # land on a moving subject at its speed
keys = camera.follow(hero_obj, span, eye=keys, screen=(0.5, 0.47), deadzone=(0.3, 0.25), stiffness=3)
keys = camera.follow(hero_obj, span, offset=(0, -8, 3), lens=35, stiffness=2.5, lead=0.3)    # chase camera
keys = camera.smooth(keys, span, stiffness=5, damping=0.75)            # hand keys through a rig with mass
camera.subject_at(obj, t)                                             # an object's position from its F-curves
camera.frame_check(scene, "block", window=(38.2, 41.0))               # framing numbers of a screen track
tgt, lens, ok = camera.fit(eye, points, margin=0.08)                 # aim (+ lens) so all points stay in frame
camera.subjects_check(scene, ["core*", "@focus"])                    # subjects whole in frame (hull points)
camera.plausible_dof(scene); camera.limit_motion_blur(scene, bvh=ground_bvh)   # lens physics (shot.run does both)
```

- **Lens physics** (bug class: the tilt-shift miniature look). `DOF_RULE` (far 15 m, 2 px, f/1.4): once the focus is beyond `far`, the horizon blurs at most `max_px` (`min_fstop`, thin lens, `dof_blur_px`); `plausible_dof` keys the aperture only on frames that need it. `SMEAR_RULE` (24 px at 1920, 180 deg shutter, min 0.08): a fast low move smears the near ground across the frame; `limit_motion_blur` keys `render.motion_blur_shutter` per frame (the operator's faster shutter) from the screen motion of the ground under the bottom of the frame (`near_points`, `smear_px`). `worldkit.shot` runs both at the end of every build (cfg `lens_physics: False` to opt out).
- **Subjects in frame**: `focus_on` records the focus object (`scene["worldkit_focus"]`); cfg `subjects` (names, fnmatch patterns or `"@focus"`) are logged by `finalize` (`[frame] subject ...`) and checked by `sceneqa` (`subject_cut`, `subject_occluded`). `fit(eye, points, lens=None, margin | safe)` plans keys that hold several things at once.

- **Keys stay keys.** `path`, `follow` and `smooth` return a `camera.Path` (a key list with options), so `animate`, `check` and `worldkit.shot` take them unchanged. A plain key list animates exactly as before.
- **Eased stops** (`ease`): the curve passes that key with zero velocity (or the given 7-channel velocity: camera xyz, target xyz, lens), eased in and out. **Settle** (`settle=(t, overshoot, duration)`): the camera passes the key by `overshoot` x the last leg and eases back onto it `duration` s later (on the last key, the overshoot comes first); with an ease velocity the settle happens in the subject's moving frame.
- **Operator follow** (`follow`): a second-order spring (`stiffness` 1/s, `damping` 1 = critically damped, < 1 overshoots and settles). With designed keys and `screen`/`deadzone`, the designed aim is kept and only the *correction* that keeps the subject inside the box goes through the spring, `anticipate` s early (default 2 x damping / stiffness): frames that need none keep the designed camera exactly. `aim_for(eye, p, screen, lens)` is the closed-form aim that puts a point at a screen position (roll-free Track To camera).
- **Lens breathing** (`breathing=0.015`): the focal length grows by up to 1.5 % as focus comes from `breathing_range[1]` (100 m) down to `[0]` (1 m), log scale. Applied by `finalize` once the focus target is known; screen tracks recorded before are rescaled exactly (a focal change is a zoom about the frame centre).
- **Anamorphic streak** (`streak=True` or a dict for `camera.streak`): Glare Streaks x2 at 0 deg on the highlights, tinted blue and added at `strength`; GPU compositor; off by default. Inserted just before the Composite output, so it always comes after `worldkit.atmosphere`'s haze (which inserts right after the render layer), whichever runs first. `remove_streak` takes it out.
- **Framing numbers**: `frame_check(scene, track, rule="thirds", safe=(220, 420, 60, 120), window=(t0, t1))`: share of frames with the subject's centre inside the safe zone (Reels UI bands, px at 1080x1920), median distance to the nearest thirds point (or the safe zone's centre with `rule="center"`), headroom and edge margin (px), and the frame ranges outside. `worldkit.shot` calls `camera.finalize` right after `after_camera`: lens options, then one `[frame]` log line per recorded track (over `CONFIG[seg]["frame_window"]` when set, e.g. an overlay ring's window). `check` now also reports the top acceleration (a jolt reads as a cut).
- **Screen tracks and Blender 4.4+ actions**: `track.fcurves(id)` reads the channelbag of the ID's own action slot. Keying the camera's lens after its location puts both in one slotted action, and the legacy `action.fcurves` only saw the object's slot, so tracks and fingerprints used a constant lens on zooming shots (fixed 2026-12-01: their tracks and fingerprint lens values change).
- **Look pass**: `scripts/job.py --look` (or `render_scene.sh --look`): ~360x640, 8 samples + denoiser, no motion blur, every 15th frame, one job, into `out/<name>/look/<shot>/`, then `post/stillcheck.py`. See [gpu.md](gpu.md#look-passes-and-still-checks).
- **Still checks**: `python3 post/stillcheck.py out/<name>/look[/<shot>]` (numpy; PIL, ffmpeg or a built-in PNG reader): exposure and clipping, sky fraction, horizon tilt (only on a clean straight skyline), empty frames, detail under the UI bands, and the hero from `tracks.json` (inside the safe zone, thirds distance, size, local contrast). Writes `STILLCHECK.md` + `stillcheck.json` per shot.

## post/reelpost.py: frames → mp4

```bash
python3 post/reelpost.py FRAMES_DIR OUT.mp4 [--step 2] [--fps 24] [--size 1080x1920] [--audio a.wav]
        [--grain 6] [--vignette 0.35] [--ca 1] [--contrast 1.04] [--saturation 1.06] [--no-rife] [--keep]
```

1. With `--step 2`, **RIFE v4.6** (ncnn-vulkan, runs on Intel/AMD/NVIDIA via Vulkan) rebuilds the skipped frames on
   exact half steps (`post/retime.py`: `-n 2N`, the held tail dropped). A render made without Cycles motion blur
   (`scene.json` `"motion_blur": false`, the gpu_guide/gpu_preview default) gets its **synthetic shutter** here too.
2. Lanczos upscale + light unsharp to `--size`.
3. Subtle S-curve grade, 1 px chromatic aberration, vignette, temporal grain.
4. H.264 CRF 17, yuv420p, `+faststart`; optional audio track.

For GPU renders at full frame rate use `--step 1` (no interpolation).

**Shot matching** (`reelpost.py measure ROOT --json grade.json`): each shot's exposure, white balance, contrast and
saturation are pulled toward the median (or `--ref`) and baked into its LUT. **Class-aware continuity**
(`--continuity reel.json`, the spec's `continuity` section; absent = exactly the old behaviour):
```json
"continuity": {"reference": "A", "classes": {"ground": 1.0, "monument": 0.7}, "max_gain_stops": 0.5,
               "max_sat": 0.15, "sequences": [["A","Q","B","C","D","E"], ["F"], ["G","H"], ["I","J"]],
               "fallback": null, "samples": 4, "step": 2}
```
`worldkit.continuity` measures every shot (classes pass, else bands) and solves, per sequence, gains + saturation
that bring each shot's ground and monument to the reference. In `grade.json` a matched shot gets
`continuity: {ref, gains, sat, ev, temp, tint, regions, dE_before, dE_after}`, takes its reference's `auto`
correction and pivot (`match_key`; its own is kept in `auto_own`), so the whole sequence shares one look; the gains
run first in its LUT (linear light, before the match). Each sequence keeps its own look. Locked shots are left
alone; per-frame keys of a matched shot are dropped. `reelpost.py` finds `worldkit/continuity.py` in
`$WORLDKIT_ENGINE`, the engine next to it, or its own folder.

## post/retime.py: exact frame-rate changes and a synthetic shutter

```python
import retime                                    # post/ on sys.path
retime.plan(60, mult=2, shutter=180)             # {M: 16, rife_n: 960, n_out: 119, levels: {180: 2}, ...}
retime.retime(paths, "out/", mult=2, shutter=180)            # 15 -> 30 fps, 180-degree shutter
retime.retime(paths, "out/", mult=1, shutter=[180, 90, ...]) # blur only, one angle per frame
```
- **RIFE timing:** `rife-ncnn-vulkan -n n` puts output i at input time i·N/n. Only n = M·N lands every output on an
  exact 1/M step; the last M−1 outputs hold the last frame and are dropped (unless `n_out` asks for them).
- **Shutter:** the open shutter is sampled every 1/8 of an output frame (RIFE sub-frames) and averaged with trapezoid
  weights (ffmpeg `tmix`), centred on the frame. Angles snap to the levels 0/90/180/270°, so a per-frame curve
  (`camera.limit_motion_blur` in post mode → `scene.json` `shutter_curve`) blurs less on fast moves near the ground.
- Used by `realism.to_output` (Wan frames → the shot's fps) and `reelpost.prepare_sequence` (`--step 2`, and the
  shutter of a render made without motion blur). AI-pass outputs and look stills never get a second blur.

## modeling: the asset modeling stage (before the shots)

Every object a video shows is modeled on its own, deepened, checked and reviewed BEFORE the shots use it (shots used
to build their objects inline; nothing looked at an object alone until the GPU preview).

```bash
python3 scripts/assets.py check  pyramid/blender/assets.py          # the ASSETS list: plug-ins, params, roles, sizes
python3 scripts/assets.py build  pyramid/blender/assets.py OUT      # model + deepen + QA + library (Blender, CPU)
python3 scripts/cloud.py launch  pyramid/gpu/job.json --assets      # the same + turntable views on a GPU (~$0.05)
python3 scripts/assets.py status  --job pyramid/gpu/job.json        # approved / latest / verdict
python3 scripts/assets.py approve --job pyramid/gpu/job.json hero_block,sledge   # or --all-ok
```
```python
from worldkit import modeling
ob = modeling.place("sledge", (x, y, 0), yaw=0.3, project_dir=PROJECT, assets=ASSETS)   # approved unit, else built live
modeling.apply_lod(scene)                                  # render.py runs it on gpu builds
```
- **The list** (`ASSETS` in a project module, or JSON): `plugin` (a registered builder or step), `params`, `size`
  (builders), `dims` (the real size the scale check expects), `role` (hero / set / prop / background: triangle budget
  and expected on-screen size), `screen_px`, `enhance` (overrides of `ENHANCE`), `tags`. The asset is what the
  plug-in returns plus its children; kit caches and prototypes made on the side stay out.
- **Deepening** (each step skips what it cannot improve): inside-out solids reversed; smooth shading by angle on
  faceted meshes; bevels on razor-sharp hard edges (2 segments, width from the object's size); `wk_wear` /
  `wk_cavity` point attributes read by its materials (worn edges lighter, creases darker and rougher; meshes without
  them render as before); LOD collections `AS_<name>~L25` / `~L8`.
- **QA by numbers** (`ASSETS.md`; emissive, mirror-like and glass/water materials are exempt from the flat-colour
  checks: light, reflection and refraction are their look; `lookdev.varied` gives the others a colour variation): scale vs dims, triangles vs role budget, inverted solids, open meshes (info), razor
  edges left (edges ≥ 1 % of the size), image textures reading UVs without a UV map, flat materials on > 20 % of the
  surface, missing or placeholder images, texture density (px/m) vs the asset's on-screen size, `mirror_floor`
  (≥ 3 m² of floor under roughness 0.2, read from constants or the roughness map's median: raise it or tag the
  material `wk_glossy`), `review_void` (a review camera whose view is > 10 % nothing: build what lies beyond, or
  `interiors.vista`), `neon_white` (a coloured emission whose camera strength, value or pulse (85th percentile over
its loop), displays under `neon.MIN_SAT` saturation through the scene's own view transform: error for a tagged
neon, warning for another emission such as a hot lamp), `emissive_speck` (a glowing mesh under 2 cm, instanced
prototypes included: reads as snow or stars), `glass_lead` (a stained glass over 30 % lead), `review_stand_in` (> 60 % of a review view is a stand-in: move the camera). Meshes tagged `wk_folded` (paper, sheet metal) keep their creases: no bevel, no razor
  warning. Verdict ok / warn / fail per asset.
- **Review:** a set seen from inside brings cameras tagged `wk_review_cam` (rendered 9:16); a library of ≥ 8 pieces
  gets one view per piece (≤ 48); otherwise `job.py --assets` renders 6 views per asset (4 orbits, a high one, a close-up) in a neutral studio on
  the GPU and lays out `ASSET_SHEET.png`; the run's library units come back with the results. A rendered view with a
  luminance spread under `FLAT_STD` (one colour edge to edge) is logged `FLAT VIEW` and listed in
  `views_flat.json`. The sheet runs on the GPU for real (`gpu.use_gpu(scene)` sets `scene.cycles.device`, every
  render loop calls `gpu.assert_on_gpu`) and in parallel: `assets.py sheet --jobs N|auto` writes one queue file per
  asset (`OUT/sheet_queue`, heaviest first: sets seen from inside weigh most) and Blender workers on the same GPU
  each take the next asset when free (`modeling.claim`, an atomic rename), so none idles while another finishes a
  long part; the parent merges their `views.json`. `--jobs N` starts N at once; `auto` (default on a GPU machine)
  starts one, and once every running worker has rendered it measures each worker's own VRAM peak (nvidia-smi per
  process; the card total over the workers when the container hides PIDs) and RAM (peak RSS) and adds one more
  while the card and the RAM hold one 40 % bigger than the biggest so far (`assets.may_add`, `SHEET_HEADROOM`; at
  most 6, and one per 4 CPU cores): a worker loading the file, syncing a scene or writing images keeps the CPU busy
  while another renders. A set's cameras and frames render in one worker with Cycles' persistent data on (its BVH
  and textures stay synced between views).
  **Crashes:** a worker records each finished asset at once (`views_<i>.json`); if it dies (2026-12-07: six
  workers on a 16 GB card, the Escher room hit CUDA "illegal memory access"), what it finished is kept, the asset it
  was on is retried once, **alone** on the card, after the queue is done and every other worker has exited, and no
  worker is added after a crash. A second crash of that asset: reported not rendered, the exit code fails. A worker
  that dies before taking anything is not restarted. The contact sheet is laid out from what rendered either way.
  **Resume:** the machine pushes its outputs every 2 min; `cloud.py launch --resume RUN` (same commits) or a new
  run `--seed RUN` brings them back, and the sheet keeps every asset whose images are all newer than
  `assets.blend` (rendered from this build: `assets.sheet_done`), rendering only the rest; `--fresh` renders all.
  Set views render at `modeling.SET_REVIEW` (1080 px wide, 256 samples: the delivery frame), others at `REVIEW`
  (720 px, 64). `JOB_REPORT.md` records the build and sheet seconds and the GPU's utilisation over the sheet
  (`gpu.Utilization`: mean, share of time busy, peak, memory; nvidia-smi sampled every 0.5 s).
- **Prebuilt reviews:** every build writes `BUILD.json` (`modeling.build_stamp`: engine and project commits, clean
  or not, the git tree of the tracked files as they were (`modeling.repo_state`), Blender version, assets asked / built, files the .blend still reads from disk).
  `cloud.py launch job.json --assets --prebuilt OUT -- --only a,b` uploads the laptop build (the one QA'd) into the
  run before renting, and the machine only renders it. It is refused (`assets.prebuilt_problems`, checked by
  `cloud.py` and again by `job.py`) unless it is made of the launch commits' files (same tree: a build made on
  uncommitted files that were then committed unchanged qualifies; else the same commits, clean), packed, and covers
  `--only`. Any later edit of a file the build read means a rebuild, or `--draft`: a quick look at a build the
  commits did not make (its drift printed and written to the run's DRAFT.md with the library versions shown;
  approve those as `name@v`); an unpacked or incomplete build is still refused.
- **Approval:** `<project>/assets.lock.json` pins `model/<name>@v`; `place()` uses the pinned unit, or builds the
  asset live (logged) when it is not approved yet.
- **Live deepening** (shots that build kit objects with their own parameters: boats of every length, the hero block
  with its own marked face): kit builders tag what they make (`modeling.tag(obj, "egypt_ok.boat")`), and every build
  of a job with an `"assets"` list (job.py sets `WORLDKIT_ASSET_LIST` / `WORLDKIT_ASSET_DIR`) runs
  `modeling.deepen_live`: each tagged mesh whose plug-in has an APPROVED asset gets that asset's deepening (normals,
  smoothing, bevels, wear), shared mesh data once. The lock and the list are build inputs (a new approval, a new
  build). Unapproved plug-ins stay as they are.
- First run on the pyramid (2026-12-05): the stage caught `_base.add_box` winding every box inside out (the boat's
  deck and cabin) and the sledge lashing folding at its corners (rope frames twisted where the path turned
  vertical); both fixed in the kit.

## fracture: Voronoi pieces, once, at build time

```python
from worldkit import fracture
pieces = fracture.voronoi(obj, n=60, seed=3, inside=core_mat)   # closed pieces; the original hidden
pieces = fracture.voronoi(scan, n=90, inside=core, keep_original=True)   # a scan: cut from a solid copy (auto)
fracture.burst(pieces, N, gate=loops.window(c, w, 1), crack_gate=loops.window(c, 1.6 * w, 1),
               clear=[(a, b, 0.55)], limit=lambda q, r: room.clamp(q, y=(-1.15 + r, 1.15 - r)), whole=scan)
fracture.seam_glow(core, N, f"{crack}*(1 - {gate})")             # the cracks glow, then cool as the pieces fly
```
Seeds are random points inside the mesh; each cell is the mesh cut by the bisector planes toward its 16 nearest seeds,
holes filled with the `inside` material; each piece's origin is its centre (`wk_centroid`, `wk_rest`), ready to be
animated by drivers. No add-on (Cell Fracture is an extension) and no simulation at render time.
A source that is not watertight (`closed`: a scan, open and made of overlapping shells) is cut from `solid(obj)`:
the voxels it encloses (at most `miss` of 10 rays escape), meshed through Geometry Nodes (points -> volume -> mesh),
smoothed, decimated, each face's UVs mapped through the nearest scan triangle and its material from the nearest
scan face; the copy is deleted once cut (cut straight, a scan gives hollow eggshell pieces). With `skin` (default) each piece also wears the scan's own surface cut by the same cell, over the core pulled 0.6 voxel inside it and opened by 1.5 voxel (`solid(erode=)`: erode, then grow back, so parts thinner than ~3 voxels, chains, crown points, fingers, are skin only and no voxel lump shows through them; a cell with skin but no core is a skin-only piece): the scan's detail and texture outside, the core's cut faces (`inside`) in the breaks; each core island is wound by its own volume, dust slivers dropped (`wk_volume`, `wk_skin_area` per piece). The asset QA judges `inverted` on a mesh's closed parts only (`modeling.closed_volume`). `burst` drives each
piece out from the centre and back with the loop (`gate`; `crack_gate` parts them `crack` m first), turning; at the
peak no piece is in a `clear` tube (the camera and the companion fly through the cloud: `clear_of` moves it out
the shortest way) and `limit(q, r)` keeps it in the room (`Segment.clamp(..., floors=)`: off a pedestal); `whole`
shows the intact scan until the cracks open (only `hide_render` is driven: a driven `hide_viewport` stops the
depsgraph evaluating a piece). `seam_glow` drives the inside material's emission.

## prims: meshes through the data API (mouldings, turned parts, doorways)

```python
from worldkit import prims
prims.cube / cylinder / cone / uv_sphere(...)                    # like the operators, without view-layer updates
prims.sweep(name, prims.section("cornice", 1.2), path_points, mat=oak, up=(0, 0, 1))   # profile along a path
prims.lathe(name, [(r, z), ...], mat=wood)                       # turned: balusters, posts, candles
prims.arch_portal(name, opening_w, opening_h, wall_w, wall_h, depth, mat=stone, trim=marble)
prims.pedestal(name, 0.5, 0.5, 1.1, mat=dark, trim=marble, plaque=brass)   # a gallery pedestal (ob["wk_top"])
prims.fill_holes(bm, edges=None)                                 # (bmesh.ops.holes_fill fills nothing in 4.5)
prims.column(name, 3.0, 0.22, mat=stone, flutes=20, base=True, capital=True)   # Attic base, fluted, Doric cap
prims.prism_bm(bm, [(x, z), ...], y0, y1)                        # a concave outline extruded (a flight's side)
```
`sweep` mitres corners (the section stretched across the turn), keeps arrises sharp and curves smooth, and unwraps
UVs in metres; `up=None` carries the frame along the path (vault ribs that turn vertical). Sections: `PROFILES`
(cornice, architrave, rail, rib, plinth, beam). `arch_portal`: a wall pierced by a round arch, its archivolt moulded
on both faces, keystone, imposts and plinths; local x across, y through the wall, origin at the opening's foot.
`column`: a shaft with entasis (`entasis`, 0.1 narrower at the top) and concave flutes that die out at both ends
(`flute_depth` 0: smooth), an Attic base (square plinth, torus, scotia, torus) and a Doric capital (astragal,
echinus, square abacus 2.75 top radii wide); `base=False` for a shaft rising out of a slot; ob["wk_column"].

## interiors: rooms dressed like real places

```python
from worldkit import interiors as I
room = I.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.0)       # an arc of a ring corridor (radius=None: straight)
room.place(obj, s, y, z, face="+y", front="-y"); room.place_across(portal, s); room.shell(mats); room.air()
cases = I.wall_run(room, "-y", lambda i: ph.place("wooden_bookshelf_worn"), 1.37, 0.58, between=pilaster)
books = I.fill_shelves(cases, I.book_variants(32, seed=11), seed=4)   # boards found in the shelf mesh
I.wall_band(room, "+y", 0, 2.25, mat=panel); I.gallery(room, "+y", 2.25, 1.05, mat=oak)
I.coffered_ceiling(room, mat=oak); I.cornice(room, "-y", mat=oak)
I.practical(lamp, energy=30, temperature=2100)                  # a point light inside a lamp / candle / chandelier
I.lift(books, N, window, share=0.3, out=(0.2, 0.9), ceiling=5.5)   # gravity off: out of the shelf, then up
I.flutter(pages, N, window)                                     # loose pages in an eddy
I.vista(room, "+s", colour=(0.6, 0.72, 1.0))                    # built alone: a lit stand-in beyond the doorway
I.panel_wall(room, "+y", 0.3, 4.95, panel=(1.25, 0.92), mat=plate, seam_mat=neon.material("seam", (0.2, 0.9, 1)))
I.cable_run(room, "-y", 5.1, every=1.7, sag=0.16, n=3, mat=rubber)   # catenary cables between wall hooks
I.dress(room, [{"asset": "power_box_01", "s": -1.9, "wall": "+y", "off": 0.26, "z": 1.05},
               {"asset": "boombox", "s": 4.4, "wall": "+y", "on": "crate_b"}])   # a table of scanned props
I.glow(fixture, 6.0, N, loops.flicker(seed=2), own=True)         # a scan's emissive glass lit, flickering alone
```
Corridor coordinates: s along, y across (+ outer on a ring), z up; a placed object's local +X runs along +s and its
`front` axis turns to `face`. `wall_slots` spaces units at the tighter of their back and front radii (never
overlapping on a curve); `shelf_boards` finds the boards of any shelf mesh (upward faces) and their clear height;
`fill_shelf` fills them with upright runs, leaning books, stacks and gaps (spines out, `reserve` keeps room for a
scanned set). `lift` / `flutter` drive objects by a loop window (simple expressions, periodic: loops.check); `lift`
slides each object `out` along its parent's front before it rises and caps the rise under `ceiling`.
`neighbour(room, end)` is the room continuing past an end; `vista` builds it as a closed, lit stand-in (tagged
`wk_stand_in`) so a room reviewed alone frames a space through its doorway, not the void. `shell(..., ends="+")`
closes an end. Books wear `lookdev.leather` covers (tanned blotches, pebbled grain and creases as bump).

### Vaults, windows, light through them (interiors)

```python
v = I.vault(room, spring=3.0, rise=2.45, bay=2.4, mat=plaster, rib_mat=stone)   # pointed web + transverse/diagonal/ridge ribs
I.wall_shafts(room, v["bays"][1:-1], 3.0, mat=stone)                          # responds carrying the ribs
w = I.lancet(room, "+y", s=0.0, z0=0.95, width=0.8, height=1.85, lights=2, mat=stone,
             glass_mat=lookdev.stained_glass("glass", strength=1.0))          # frame, glazing, tracery + oculus
I.shaft_light(room, "+y", 0.0, 2.1, energy=700, pitch=40, skew=22)           # the sun's beam through it (in haze)
I.floor_strip(room, 1.05, -5.9, 5.9, mat=carpet)                              # an aisle runner
I.flame("flame", (x, y, z)); loops.waver(seed)                                # a candle flame; its light's soft beat
I.glow(chandelier, 1.5, match=("bulb",), temperature=2500)                    # light a scan's plain bulbs by name
I.hang(room, chandelier, s=0.0, y=0.0, bottom=3.0, ceiling=5.3, chain_mat=iron,
       sway=(0.012, 9), N=N, start=START)                                     # by its measured bottom, a chain, a pendulum
I.hang(room, bell, -3.25, 0.0, 3.6, ceiling=5.3, sway=(0.32, 42), pivot="top",
       gate=loops.window(c, w), N=N, start=START)                             # a bell on its headstock, rung at the peak
I.candle(candlestick, energy=5, N=N, start=START, seed=j)                     # flame on its measured top, flickering light
I.practical(lantern, 14, 2100, N=N, start=START, seed=j, depth=0.12)          # any practical can flicker (loops.waver)
I.cloud_drift(sun_light, N, laps=(3, 5), depth=0.25, sweep=0.04, seed=i,
              swell="(1 + 0.6*" + loops.window(c, w) + ")")                   # clouds passing a shaft_light
I.review_cameras(room, collection=col)                                        # entry, centre, exit looking back (9:16)
I.dust_motes(room, N, count=2500, z0=0.3, z1=4.8, start=START, clear=(0, 1.6, 1.0))  # lit, periodic, none by the lens
I.steps(room, "+y", n=3, rise=0.2, tread=0.3, top=0.62, s0=-5.6, s1=3.3)      # a quay descending into the room
I.swing_open(leaf, 1.65, N, gate=loops.window(c, w), hinge="min")            # a door leaf on its measured hinge
I.spill(room, 0.7, 0, 3.1, (-3, 0, 0.35), energy=90, gate=g, rest=0.08, N=N)   # unseen light behind an opening
I.afloat(lamp, N, seed=j, drift=0.18, bob=0.008, tilt=0.06)                   # drifting, bobbing, rocking on water
room.air(z0=0.36, z1=0.95)                                                    # a slab of the room: mist on water
lookdev.starfield("sky", density=14, size=0.12, strength=5)                   # a night sky on a vault
lookdev.lunar("moon", glow=2.2)                                               # maria, rimmed craters, self-lit
lookdev.night_clouds("sky", N=N)                                              # low cloud lit by a city, drifting
ph.box_material("slate", "castle_wall_slates", 2.0, wet=(0.47, 0.08))        # soaked below a tide line
water.pool(room, 0.35, water.pool_material("lake", N, rings=[(x, y)], ring_gate=loops.window(c, w)))
I.span_cables(room, [(s_a, s_b, 4.95, 0.45)], clear=2.6)                     # lines across an alley, over the camera
I.practical(lamp, 260, 2100, material="bulb")                                # the light at a one-mesh lamp's bulb
I.pilasters(room, "+y", [-4, -2, 0, 2, 4], 4.55, mat=marble)                  # flat pilasters: base, shaft, capital
I.stanchions(room, [(0, -1.2), (2, -1.2), (2, 1.2), (0, 1.2)], closed=True, mat=brass, rope_mat=velvet)
I.track_spots(room, [(1, 0, 1.3), {"at": (3, -1.6, 1.4), "s": 2.0, "energy": 130, "size": 16}], y=1.45)
I.coffered_ceiling(room, every=0.5, along=(0,), span=(-1.15, 1.15), z=5.48, depth=0.04, width=0.03)   # glazing bars
I.floor_strip(room, 2.3, z=5.48, thickness=0.01, mat=lookdev.laylight("lay"))   # a laylight under the ceiling
room.local(p); room.clamp(p, y=(-1, 1), z=(0.2, 3.6), floors=[(s0, s1, y0, y1, top)])   # inverse frame, keep inside
```
`arch_height(x, half, rise)` is two-centred pointed when the rise reaches half the span, segmental when lower.
The vault's web faces the room and its ribs hang under it (`prims.sweep_bm` takes one `up` per path point: the
web's normals). A lancet cuts no hole: its glass is lit and `shaft_light` throws the beam. `lookdev.stained_glass`
panes are 2D Voronoi cells of an AgX-safe palette (`GLASS_PALETTE`) joined by lead cames `lead` m wide (8 mm);
the asset QA checks its palette (`m["wk_emit_palette"]`) and its share of lead (`lookdev.came_cover`, stored in
`m["wk_came_cover"]`: `glass_lead` above 30 %). `hang` measures the fixture (scans put their origin at the top or
the bottom) and swings it from a pivot empty at its chain's anchor or its own top, never from the scan's origin;
`candle` reads the wick from `top_of` (the top face of the highest mesh part).
`steps` sweeps the flight's cross-section along the wall (`prims.sweep`'s profile x runs along the room's -y).
`swing_open` hinges a leaf at its measured edge on a pivot empty under the leaf's own parent (scans put a leaf's
origin anywhere). `spill` is light waiting behind an opening: an area light unseen by camera and glossy rays
(sceneqa `mirrored_light` flags any bare area light, not tagged `wk_fixture`, straight above a `wk_glossy` mirror:
its reflection is a white card), its power rest..full with the opening's gate; place it high, out of the camera's
and the hero's path. `lookdev.lunar` is self-lit by its own albedo (maria, rimmed craters at three scales), so it
reads luminous and detailed at once. `afloat` keeps everything periodic: keep floating things `drift` m from what they must not
cross. `water.pool_material` is a dark mirror tagged `wk_glossy` (the asset QA's flat/uniform checks treat a
`wk_glossy` material as reflection, not colour) whose ripples and rings are periodic in the loop. `dust_motes` are never emissive (diffuse + translucent): they show only where a beam catches them, and
stay inside their bounds wherever they drift; `clear` keeps a tube along the camera's path free (a speck by the
lens renders as a faceted ball). Materials tagged `wk_hot` (flames, bulbs lit by `glow(match=)`) may go white.
`track_spots` hangs a rail on rods, one head per target (default `back` m before it along s: it lights the faces a
camera travelling +s sees), each a spot light unseen by camera rays at the head's mouth (the lens, `wk_hot`, glows);
lights tagged `wk_fixture` with `wk_target`. `stanchions` turns brass posts and swags a rope between them;
`pilasters` stack bevelled courses 1 cm into the wall (no gap on a curved wall). `lookdev.laylight` is frosted
glass lit from above (an emissive ceiling strip, varied by noise; tagged `wk_laylight`); light the room under it
with `spill`. sceneqa `moving_at_lens` flags a small moving mesh (debris, a lifted book, a floating lamp) within
0.3 m of the lens on a sampled frame; its ground set (`ground_objects`) leaves out render-hidden helpers.
`polyhaven.maps` reads a map under any of `MAP_KEYS` (church_bricks_02 has its colour only as `diff_png`) and raises
when a set has no colour map.

### Rooms with many gravities, rooms that breathe (interiors)

```python
room.shell((floor, wall, ceiling), omit=("floor",))                     # a slotted deck stands in for the floor
m = room.surface_matrix("-y", s, u=2.5, h=0.0)                          # a wall as a floor: local Z its up
room.place_on(ob, "ceiling", s, u=-0.9, yaw=math.pi)
tt = I.on_surface(room, objs, "+y", s, 3.0, yaw=math.pi / 2, turn=0.8, gate=loops.window(c, w), N=N)   # locks in
st = I.stair("flight", steps=7, rise=0.17, going=0.28, width=0.9, landing=0.9, rails="both", mat=stone,
             trim=marble, rail_mat=oak)                                 # st["wk_stair"] = {top, length, width}
frame, leaf = I.doorway("door", width=0.8, height=2.0, mat=stone, leaf_mat=paint, metal=brass)   # open 65 deg
sky = lookdev.sky_portal("dawn", polyhaven.hdri("qwantani_dawn_puresky"), level=0.85, clamp=2.5, yaw=-1.0)
frame, leaf = I.doorway("door", beyond=sky, beyond_light={"energy": 45}, sway=(0.1, 16, 0.0), N=N)   # onto a sky
I.clock_hands(clock, N, turns={"hour": -1, "minute": -12, "second": -36})   # a scan's hands, run backwards
deck = I.slotted_deck(room, [(s, y, 0.5, 0.5), ...], pit=0.5, mat=concrete, kerb_mat=steel, pit_mat=iron,
                      glow_mat=furnace, light={"energy": 22, "temperature": 1800, "gate": g, "N": N, "at": "corners"})
I.piston_field(room, [(s, y, "floor" | "ceiling", phase), ...], unit, N, 3.0, travel=(0.3, 2.35), laps=-8,
               wavelength=6.0, gate=g, rest=0.35)                       # columns sliding out of the slots
```
`surface_matrix` gives a point on the floor, the ceiling or a wall taken as a floor: local Z along its normal into
the room, local X along +s (u is y on the floor and ceiling, z on a wall). `on_surface` parents a set piece built at
the origin (local Z up) to a turntable on that frame; with `turn` and a `gate` it stands turned by turn * (1 - gate)
and locks as the gate opens (periodic). On a ring's outer wall (concave) it stands off the wall by the sag under
the pieces' farthest corner from the pivot (`wk_lift`): a flat 1.8 m flight sank 3 cm into it. `stair`: a closed
mass (steps, landing, sloped soffit `waist` under the pitch), proud treads with a nosing, a closed string each
side, balusters (`per_tread`), newels at the foot, the landing and its end, a moulded handrail `rail_height` over the
nosings. `doorway`: a free-standing frame with a casing on both faces and a panelled leaf (four raised panels a
face, knobs) whose origin is its hinge; `beyond` fills its opening with a shadowless pane (a door onto
somewhere else), `beyond_light` lights the room from it both ways (two unseen area lights, the sky's colour),
`sway` stirs the open leaf in a draught (periodic). `lookdev.sky_portal` shows a photographed sky through a
surface: the view direction in the object's own frame (a door on a wall or a ceiling shows a sky turned with
it) samples the HDRI, its 0..50 degree band held at `level` x its median, clamped (the sun disc); m["wk_sky_colour"]
is its mean colour (`lookdev.sky_stats`). `polyhaven.hdri(id, res)` finds a sky on disk before fetching it. `clock_hands` turns each hand a whole number of turns per loop about the
axis across the face (its thinnest axis), clockwise seen from the side the hands are on; negative runs it
backwards; a hand pivoted off the face's centre raises. `slotted_deck` cuts a floor or ceiling on a grid through
the slots' edges (cells at most `max_cell` m along a ring), lines each slot `pit` m deep over a glowing bottom and
rims it with a 6 mm proud kerb; `light` puts a point light in each pit (unseen by the camera), gated, leaking out
round what fills the slot (a glow surface held under its washing-out strength lights little); `"at": "corners"`
puts four at the slot's corners (`inset` from the liner, a quarter of the energy each) for a slot a column fills:
a centre light sits inside the column and lights nothing (sceneqa `light_buried`: a light whose rays mostly leave
through one object's back faces; volumes, rooms, glass, shadowless flames and its own lamp are looked through).
Give the floor liner the glow material too when a column fills the slot: the bottom alone hides under it. A set's review views (modeling.render_views
through its wk_review_cam cameras) render without the studio's grey slab and lights: the slab's top at z 0
z-fought the room's floor and filled its slots. `piston_field`
instances a unit (its foot at its origin, `length` up its Z) on each slot, sliding out of its surface by
travel[0] + (travel[1] - travel[0]) * a * (0.5 + 0.5 sin(2 pi (s / wavelength - laps t) + phase)), `laps` whole
waves a loop (negative: toward -s, against the camera), a = rest..1 with `gate`; ceiling units hang flipped.

## clutter: themed props set down at random where they fit

```python
from worldkit import clutter
kit = [{"asset": "wooden_crate_01", "where": "wall", "weight": 2, "scale": (0.9, 1.1)},   # back to a wall
       {"asset": "WetFloorSign_01", "max": 1},                                          # anywhere, any yaw
       {"asset": "wooden_bowl_01", "rise": 1.2},                                        # on a crate, a table, a step
       {"asset": "power_box_01", "where": "hang", "at": (0.9, 1.4)},                    # on a wall, at a height
       {"make": lambda name: my_prop(name)}]                                            # any object
clutter.scatter(room, kit, 12, seed=k, frames=(f0, f1, f2), s_range=(-5.4, 5.4), lane=(0.8, 0.5, 2.8),
                keep_out=[((s0, s1), (y0, y1), (z0, z1))], support=lambda ob: "quay" in ob.name,
                surface="floor" | "ceiling" | "-y" | "+y", collection=col, prefix=f"zone{k}")
```
Props are drawn from the kit by `weight` (at most `max` each, seeded) and set down biggest first, then hung ones,
then those that may stand on something (`rise` > 0.1: on what went down before). A spot is kept when the prop's
box clears every solid thing in and around the room by `gap` (points sampled over their triangles, instanced
units included, at each of `frames`: sliding columns, swinging doors, flying fragments), every light (its centre
and radius), the lens lane (y = 0, corridor coordinates), `keep_out`, the room's walls and the props already down;
a "free" or "wall" prop must also stand on something: a 3 x 3 grid of rays down the surface's up lands everywhere,
level within `flat`, on faces turned up, no higher than `rise` (default 0.05: the bare floor; a slot's pit is a
hole), on what `support` accepts. A wall prop slides off its wall over a skirting, a dado or a pipe (12 cm at most
when hung, 35 cm standing). On an Escher room's ceiling or walls a prop stands in that surface's gravity.
Not solid: volumes, objects tagged `wk_fx` (weather.rain, interiors.dust_motes) and their instances, render-hidden
or camera-unseen objects; the enclosure (wk_enclosure: a shell, a slotted deck) is no obstacle but a support.
Unplaced props are removed and logged (`clutter <prefix>: 11/12 set down; no room for ...`).
`interiors.book_pile(name, book_variants(...), n, rnd)`: books lying flat in a pile, biggest at the bottom, each
turned a little (an empty with the books as children): a "make" for a library's or a church's clutter. Obstacles are
sampled once for static things and at every frame for moving ones, one point per 4 cm cell (`vox`).
A kit entry's `"life"` makes the prop move in the loop (`clutter.scatter(..., N=N, start=start)`; worldkit.life):
the spot it gets also holds what its motion sweeps (`life.reach`: a rocking chair's tilt and rise, a rat's whole
run, on the floor all along), and a scurrying prop is set down along the room.

## life: signs of life, all periodic in the loop

```python
from worldkit import life
life.rock(chair, N, amp=0.08, laps=11)                   # on its rockers: about its base, rising as it tilts
life.rock(camera, N, axis="z", at="top", amp=0.6, laps=4) # a security camera panning
life.sway(sign, N, amp=0.06, laps=13, axes="y")          # about its top, along its wall
life.spin(fan, N, laps=120); life.bob(lantern, N, amp=0.03)
life.scurry(rat, room, N, run=1.4, laps=5, front="-y")   # dash, pause and turn round, dash back, facing its way
life.swarm(lamp, N, n=6, kind="moth" | "fly")            # round a lamp, outside its bounds; wings beating
life.swarm(point, N, n=36, kind="firefly", radius=(5, 1.4, 0.45), yaw=heading)   # blinking (["wk_glow"])
life.steam(point, N, height=0.5, width=0.2)              # a rising wisp (volume, two noises cross-faded)
kit = [{"asset": "Rockingchair_01", "life": {"kind": "rock", "amp": 0.08, "laps": 11}}, ...]   # through clutter
```
Every motion is a driver of the loop phase with integer laps (`loops.check` stays []). Props move about a pivot
empty (`life.pivot`: their base, top, centre or a point, from their bounds; never the scan's own origin), so a
rocking chair rolls on its rockers instead of sinking into the floor and a scurrying rat turns round in its own
surface's frame (a ceiling, an Escher wall). `life.reach(spec, lo, hi)` is the room a motion needs beyond the prop's
box at rest (`spin` only about z for a prop set down). Swarms and steam are effects (`wk_fx`): no obstacle, no
support. Insects keep `clear` m outside the lamp's bounding sphere; fireflies blink on their own rhythms (an object
attribute read by one shared material).

## vessels: turned, painted ware (amphorae, kraters, lekythoi, hydriai, jars, goblets)

```python
from worldkit import vessels
ob = vessels.vessel("amphora", height=0.72, shape="neck_amphora",         # or [(radius, z)] fractions
                    bands=[{"z": (0.035, 0.12), "pattern": "rays"}, {"z": (0.4, 0.55), "pattern": "meander"},
                           {"z": (0.62, 0.66), "pattern": "lines", "n": 3}],
                    clay=(0.62, 0.33, 0.17), glaze=(0.03, 0.025, 0.02), seed=1)   # plug-in: props.vessel
```
A silhouette (`SHAPES`, smoothed control points) turned with a real wall (up the outside, over a rounded lip, down
the inside to a floor above the foot), handles swept from inside the wall out and back in (`HANDLES`: "vertical"
neck-to-shoulder, "loop" ears below the rim), and the paint as a packed texture laid along the outer profile:
bands between heights (fractions), each motif (`PATTERNS`: meander, zigzag, wave, dots, rays, tongues, lattice,
checker, lines, solid) repeated round so its tiles stay about square, edges wobbling like a brush. Glaze shines and
stands a hair proud, the clay is matte with firing patches, rubbed-off glaze shows the clay; inside and handles
are glazed. The profile and the paint are pure numpy (tests/test_vessels.py).
A clutter "wall" prop may stand out from its wall over what lines it with `"slide"` (m): an armchair before a
bookcase.

## neon: glowing tubes, halo rings, chasing pulses

```python
from worldkit import neon
halo = neon.ring("halo0", radius=1.9, tube=0.045, colour=(1, 0, 0.42), mount=0.18, spill=10)  # tube, sleeve, channel
neon.pulse(halo.data.materials[0], N, i, base=0.45, peak=0.55, flash=(window, 5, 40, 0.9), of_fit=True)
seam = neon.material("seam", (0.0, 0.6, 1.0), strength=0.4)     # any emissive strip (whiter core, dark glass off)
neon.fit_strength((1, 0, 0.42))           # brightest camera strength still reading as the colour (OCIO, scene view)
neon.saturation((1, 0, 0.42), 2.0)        # displayed saturation at a strength
```
A ring lies in its local YZ plane (place it with `Segment.place`: local X along the corridor); its tube material is
its own (slot 0) so each ring pulses alone; `pulse_expr` chases along a row (unit i lags i*lag) and adds a fast
sequential flash while a window is up. `loops.flicker(seed, depth)` is a periodic stutter to multiply a light or
an emission by.

Colour survives the view transform only at low radiance: under AgX a magenta tube is nearly white by strength 2
(the loop room's first tunnel, 2026-12-06). So a neon material has two strengths: camera, glossy and transmission
rays see the DRIVE value (what `pulse` drives; keep it under `fit_strength`, or pulse with `of_fit=True` and
fractions), every other ray sees it times `spill`, which lights the walls and the haze in the tube's colour. A
ring wraps its tube in a glow sleeve (faces tagged `neon.SLEEVE`, `glow=` thickness): the pure colour, fading to
its silhouette and added over the tube (never covering it), seen by the camera only: the halo a lens gives real
neon. Keep the room dark and its haze thin.

## paper: printed paper and an origami crane

```python
from worldkit import paper
m = paper.material("page", text=True)                            # fibres, printed lines with margins, translucency
c = paper.crane("crane", 0.26, mat=m)                            # shape keys "sheet" (its flat square) and "flap"
paper.drive_crane(c, N, sheet="max(0, cos(p))**60", flap_laps=100)   # a page at p = 0, folded within ~2 s
paper.sheet("page", 0.15, 0.21, curl=0.015, mat=m)
```
The crane is a crease pattern (`paper._CRANE`: points of the square sheet and where each lands on the bird),
triangulated with the folds as constraints: flat facets, sharp creases (`wk_folded`), a keel of body flaps, wings
with a valley crease hinged along the back (the "flap" key turns them 40°), a thin neck, a head bent down, a
raised tail. Its UVs are the sheet's.

## loops: seamless replays (Reels / TikTok auto-loop)

```python
from worldkit import loops
rig, cam = loops.ring_camera(scene, radius=15.3, frames=1680, height=1.6, lens=24)   # one turn per loop
loops.driver(obj, "rotation_euler", 2, 1680, "0.3*sin(2*p)")   # p = loop phase 0..2pi, a plain expression
grp = loops.loop_noise(1680)                                    # shader group: noise that comes back every N frames
loops.mark(scene, 1680)                                         # frames 1..1680 rendered; 1681 == 1
loops.check(scene)                                              # [] for a true loop (sceneqa runs it: loop_break)
loops.window(centre, width, power=2, delay=0.0)                # 0..1 expression around a phase (a room's peak)
loops.ring_follower(rig, obj, radius, ahead=1.7, height=1.4, N=N, bob="0.07*sin(p*35)")   # a companion in frame
```
`check` also compares shape-key drivers (a fold, a blink).

**A camera that breathes, and looks back once:**
```python
v = loops.ring_speed(rooms=14, slow=0.45, fast=1.6)            # slow at each room's set piece, fast in its doorway
rig, cam = loops.ring_camera(scene, 22.3, 1584, start=0, speed=v,
                             looks=[{"at": 0.88, "width": 0.03, "turns": 1, "hold": 0.92}])
loops.ring_frame_at(rig, 3 / 14)                                # frame the camera reaches room 3 (sound marks)
loops.stop(at, width, depth) ; loops.ring_angles(N, v) ; loops.look_yaw(u, looks)
```
- `speed` is a speed *at a place* round the ring (u = 0..1), not at a time. The lap is keyed frame by frame (LINEAR,
  cyclic with offset), so it still closes in exactly N frames. A speed that reaches 0 or goes backwards is refused.
- `looks` turns the view a whole turn around the camera's own axis while it crosses a short stretch of ring, so the
  loop still closes. The travel slows there (`hold`), and a look across the seam is refused.
- The default (no `speed`, no `looks`) is the old two-key constant-speed rig, unchanged.
- `loops.keys(ob, "location", 2, [(start, 0), (f, 4)], N, start)`: a keyed set piece that repeats every N frames
  (Bezier, Cycles REPEAT). It refuses keys outside the loop, or a value at start + N that doesn't come back.

## previz: the film in clay

```python
from worldkit import previz
previz.clay(scene, percent=50)          # Workbench, one clay colour, studio light, cavity, shadows, outlines
previz.output(scene, "OUT/previz/f_")   # PNG frames
```
This judges layout, scale, camera and pacing before any art. It only changes render settings, so the shot's own scene
renders as clay. Workbench takes seconds per frame on a laptop iGPU.
- **Rule:** frame start + N equals frame start; render start .. start + N − 1 (a last frame copying the first shows
  that pose twice: a hitch on every replay).
- Everything that moves is periodic in N: LINEAR keys with a Cycles modifier (`ring_camera`), drivers of `p`
  written as simple expressions (run without Python, also in background renders), noise through `loop_noise` (two 4D
  noise fields cross-faded by the loop position; Blender's Ocean modifier and plain animated noise never return).
- `scene.json` carries `"loop"`; `post/retime.py retime_loop` pads the sequence with its own tail and head, so RIFE
  in-betweens and the synthetic shutter wrap across the seam (`reelpost` uses it for a loop shot).

## pixelart: the pixel-art look, built into the 3D

```python
from worldkit import pixelart
pixelart.setup(scene, pixel=3, fog=(4, 22))        # Eevee at 360x640 for a 1080x1920 frame, 1 sample, no AA
m = pixelart.toon("stone", rgb, 3, pattern="brick", scale=1.6)   # flat bands, broken along mortar lines
pixelart.glow("lantern", rgb) ; pixelart.assign(ob, m)           # unlit flat colour; per-object material slot
pixelart.upscale_filter(3)                          # ffmpeg: blow the render up with hard pixels
```
- **A filter over a photoreal render does not work.** Tried on the loop room on 2026-12-08: it gives noisy dither
  that also compresses badly. The look comes from three things:
  - toon materials: a CONSTANT ramp over the light level, with pixel patterns `brick`, `planks`, `tiles`, `noise`
    and `ripple` breaking the bands;
  - outlines from depth and normal edges in the compositor, one render pixel wide;
  - fog from the mist pass toward the world colour.
- The render size is set exactly to frame / `pixel`, so it must divide 1080×1920. That size is kept on the scene,
  so calling `setup` again does not shrink the frame again.

## post kit: one reel spec → finished reel

Everything after the frames (text layer, voice, music, edit, mix) is driven by one `reel.json`; no shot id appears in the code. Full reference (spec schema, components, steps): [pipeline.md](pipeline.md#post-production-the-reel-spec-and-the-post-kit).

| File | Does |
|---|---|
| `post/reelspec.py` | loads the spec (`--spec` or `$REEL_SPEC`, `$REEL_OUT` overrides `out_dir`), time expressions (`"nile"`, `"nile.end"`, `"land-0.35"`, `"end-2.5"`), tool lookup (env → spec `tools` → `<engine>/tools` → PATH) |
| `post/reelcut.py` | `timeline` · `voice` (Kokoro or Chatterbox, prosody, slot fitting, breaths, reverb, LUFS) · `tracks` · `edit` (cut/whip/flash/wipe/dissolve/… at exact times, BT.709) · `mix` · `final` (text layer + voice + effects + music) |
| `post/overlay/overlay.mjs` + `overlay.html` | the transparent text layer: hook, shot titles, big text, captions synced to the voice, honesty label, counter, gauge, inset (image or stylised papyrus), ring tracker, route map, end card |
| `post/music.py` | score from synthesis (pad, drone, arp, bass, ticks, hit, shimmer, riser) plus recorded CC0 `sample` layers (percussion on the beat grid, plucked notes re-pitched to the chords, drone loops), under story curves, silences and hits timed on shots; maqam layers (`ney`, `oud`, `darbuka`, `frame_drum`, `sistrum`, arghul `drone`, AI `bed`) and cinematic ones (`strings`, `choir`, `harp`, `duduk`, `taiko` on a modal `harmony`, procedural warm hall) from `post/maqam.py` (scales in cents, iqa'at, taqsim/riff generators), `post/musicinst.py` (instrument voices) and `post/musicstyles.py` (presets `ancient_egypt`, `ancient_egypt_epic`); narration-aware (ducking, fills and ornaments in the voice's gaps); `--variant` (`music_alternatives`); `demos`, `--stems`, `--library`, printed check. `post/musicgen.py`: AI bed (Stable Audio Open / MusicGen, GPU, non-commercial switch) |
| `post/sfx.py` | sound effects from the spec's `sound` section: one-shots, randomised repeats, looped beds, silences; sources from a CC0 library (`data/sfx`) filled by providers (Wikimedia Commons, CC0 GitHub repos such as VCSL, Freesound with a key) with a procedural fallback; `SOUND_CREDITS.md`; optional AI foley beds (MMAudio, labelled); `check` = EBU R128 loudness, true peak, clipping, cue timing |
| `post/sfxgen.py` | procedural sounds: thud, creak, splash, wind, water, chisel, crowd, cheer, birds, pigeons, drum, sail, oars, riser, swell, hit, resolve, breath, bustle |
| `post/pipeline.py` | GPU frames → `measure` → `render` (RIFE with `--step 2`) → `tracks` → `overlay` → `edit` → `foley` (opt-in) → `sfx` → `final` (+ `timeline`, `voice`, `music`), resumable, each step skippable |

`reelcut.py voice` has prosody controls (ellipsis pauses, emphasised words, per-line speed, breaths) and an engine switch (`kokoro` by default, Apache-2.0; `chatterbox`, MIT). `reelcut.py final` puts the voice on top, ducks the effects under it and the music under both, then limits (levels in `mix`).

```bash
cd post/overlay && npm install          # once: puppeteer-core + @fontsource/inter (uses the system Chrome)
python3 post/pipeline.py GPU_OUT --spec reel.json --step 2
```

## examples/yard.py: the test scene

```bash
blender -b --python worldkit/examples/yard.py -- OUT_DIR MODE [START END]
```

Modes: `before` (old settings, for comparison), `after` (CPU pipeline), `preview`, `gpu` (Cycles `gpu_final`). `WORLDKIT_DEPTH=1` also writes `OUT_DIR/depth/`. Writes `OUT_DIR/frames/####.png` and `OUT_DIR/stats.json` (average seconds per frame). `build()` can be imported to reuse the scene.

## crowd at GPU scale: instanced agents

```python
lib = crowd.agents({"walk": crowd.Clip("07_01"), "lift": crowd.Clip("26_10", root_motion=False)},
                   n_bodies=6, phases=4, frame_end=240, seed=1, spec=None)
crowd.instance([(x, y, yaw_deg, "walk"), ...], lib, seed=2, ground=terrain)
```

- `populate()` builds one MPFB character per person (~5 s, ~30 MB). `agents()` builds only `n_bodies` characters, then makes shallow copies (new armature, shared mesh data) for every clip × phase and bakes each one: a library of `n_bodies × clips × phases` animated agents.
- `instance()` places collection-instance empties, each showing a random agent of its clip. Cycles keeps one BVH per agent and instances are nearly free, so thousands of people cost about as much as the library. Neighbours pick different bodies and phases, so nobody moves in sync.
- The library collections are not linked to the scene: they only render through instances. Root-motion clips walk away from each instance's origin along its yaw.
- Use full `populate()` people (with `subdiv=True`) near the camera, instanced agents beyond ~20 m.

## agents: an animated people library with a costume plug-in

```python
from worldkit import agents as AG
AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume", cache=DIR, version="v1",
                 groups={"workers": [0, 1, 2]}, rope_bodies=BODIES[:3], cast={"leader": dict(body=2, roles=("walk",))},
                 mixamo=[FBX_DIR])
AG.person("walk", (x, y, 0), facing, speed=0.35)              # feet planted at any speed
AG.person("talk", loc, facing, look_at=(tx, ty, tz))          # head turned toward a target
AG.person("walk", loc, facing, cast="leader")                 # the same man in every shot
pts += AG.rope_points(hauler, along=d); ...; AG.hook_rope(rope)  # a rope held in both hands
```

- **Library:** bodies × roles × phases, baked once into `<cache>/<name>_<version>.blend` and shown as collection instances (one deformed mesh per agent, whatever the crowd size). The roles are data: a CMU recipe (`"07_01"`, `("trim", ...)`, `("layer", ...)`, `("aim", ...)`), or a Mixamo FBX (`fbx=` path, or `mixamo=` search terms matched against the downloaded file names, with the CMU `clip` as the fallback). Hand props (`props=[dict(mesh, mode, hand)]`) and the look of the era come from a **costume** plug-in: `skin`, `prepare`, `head`, `dress`, `bake`, `prop_mesh` (see `kits/egypt_ok/costume.py`).
- **Feet:** walker roles get `mocap.apply_clip(root_motion="residual")`, then `mocap.plant_root`: the hips' travel is re-derived from the rig's own planted foot, so the instance moves at the returned speed with its feet still. `person(speed=)` matches any other speed: a stride change (instance scale within ±8 %) or a time-warp (a retimed copy of the agent, ×0.6–1.6). `travel=False`: the parent carries the instance (sledge crews). `slide_stats(col)` measures the slide per step.
- **Heads:** `look=(-50, -25, 25, 50)` on a role bakes head-turn variants (a two-key neck/head action layered with NLA *combine* over the shared clip: no extra clip data). `person(look_at=)` picks the nearest one (`LOOKS`).
- **Cast:** `cast={name: dict(body, head, roles)}` makes sure the library has every role that body plays; `person(cast=name)` (or `body=`, `head=`) pins it, outside the no-twins rule, and cast bodies are kept out of every other pick.
- **Others:** `register(role, cols, yaw)` adds collections built elsewhere (`worldkit.characters`) as a role; each role draws its jitter from its own random stream (adding roles shifts nothing); `build_body(join_head=False)` keeps the face parts separate (face units). The Egypt costume takes new head styles through `HEAD_STYLES`, `kilt(length=)` / spec `kilt_length`, and `skin_material(textures=)`; its clothes are `worldkit.garments` patterns (see garments below), and `garments.costume(outfit=...)` makes a costume plug-in from data alone.
- **Ropes and hands:** `grips(col)` gives the mean grip of each hand over the cycle (measured on that body). `rope_points` + `hook_rope` hook each rope point to an empty that copies the hand bone's pose (a constraint, no simulation), so the rope stays in the hands at every frame.
- **Placement helpers:** `footprints(prefixes)` lists obstacle boxes (houses, yards, ovens) and `free_spot(loc, boxes, path=)` moves a person (and a walker's whole path) to the nearest clear point; `free(role)` is `LIB[role]` without cast bodies, for code that picks agents itself.
- **Crowds at scale:** `crowd_field(area, density, roles, camera=, lod=((40, None), (150, 8), (1e9, 2)), avoid=, unit=)` fills an area; the distance to the camera path picks how many distinct agents serve a point (each distinct agent is one deformed mesh per frame, instances are free), so the per-frame cost stays flat with the count (measured: 324 -> 3,364 people, 36 -> 35 distinct agents, 0.6 M deformed verts, frame change 0.02 -> 0.04 s). `unit=` places composites instead, e.g. `rope_team(loc, facing, n, sledge=, rope=, pool=, hook=)`: a sledge, two lines of haulers and ropes through their hands (hooked near the camera only).
- **Captures:** a role with `capture=("haul_lead",)` plays the recorded motion `motion/haul_lead` (asset library) or `$WORLDKIT_MOTIONS/haul_lead` as soon as it exists, else its CMU / Mixamo clip. A cast entry with `face=` builds that body with its face parts apart (`join_head=False`) and plays `face/<name>` (or `<data>/faces/<name>.json`, scripts/face_capture.py) on a private copy of each agent he is placed as.
- **Asset library:** `to_library(prefix)` stores the loaded library as units (`rig/`, `body/`, `head/` (hair or headcloth, eyes, brows, lashes), `garment/`, `prop/`, `motion/` per role with the baked cloth sway) and recipes (`crowd_role/<prefix>_<role>`: every agent's parts, NLA timing, props and look; `character/<prefix>_<cast>`). `assemble("crowd_role/...", register_as=role)` rebuilds the agents from the units alone (measured identical to the cache: max vertex difference 2.4e-7 m).
- **Cloth:** `mocap.bake_skirt(margin=, project=True, hang=)` keeps skirts `margin` off the leg capsules and re-projects every keyed frame; it reports `max_depth`/`p95_depth` (hem, lower panels and hem chords). `hang` (0..1) makes each panel's target fall plumb from its head instead of riding the pelvis rigidly: a bent-over hauler's kilt hangs instead of sticking out behind like a bucket (Egypt kit: `costume.HANG = 0.8`).
- **No look-alikes:** a costume may give `signature(spec, seed)` (Egypt: head silhouette, bare or headcloth or wig, and skin-tone class; kilt length and pleats vary on top); each agent is tagged `col["sig"]` and `pick()` never puts two equal signatures within `LOOK_M` (1.6 m: direct neighbours) of each other, on top of the no-same-body rule (`BODY_M`, 3 m). `signature(col)` also works on older caches (from the body specs).
- **Spacing from bodies:** `crew_spacing(role, lateral=0.0)` is the smallest distance two people of a role can stand one behind the other (torso, head, leg and upper-arm capsules over the whole cycle, any phase against any phase, + 4 cm); `rope_team` (and project crew helpers) never space haulers closer. `body_capsules(col)` gives those capsules per frame.
- **Ropes:** `sag(points)` adds a sagging midpoint to spans over 0.5 m (hand points kept, still hookable); `rope_team` uses it.
- **Crews on slopes:** `rope_team(ground=)` (and `crew_z(ground, origin, local)` for project crew helpers) stands each hauler on the ground under him (a ramp, a quarry bench) instead of the sledge's height.
- **Calm clips:** every role not tagged `gesture`/`overhead` plays `mocap.calm(clip)`: the longest span of its clip where the hands never both pass over the head (CMU 13_27 "point" and 19_08 "talk" wave both arms in part of the take). Clips that never wave are unchanged. `mocap.arms_up(clip)` gives the per-frame flags.
- **Scene solids and relief:** `crowd_field(solids="auto", ground=terrain)` keeps a crowd out of every solid of the scene (`solid_boxes()`: meshes over 0.5 m tall and under 40 m a side, not ground/people/water/vegetation) and stands it on the relief; `drop_to_ground(ground, roots=[crew roots])` puts already placed people (keyed walkers key by key) and crews back on a ground that changed after them.
- **Personal space:** `person()` moves a new person to the nearest spot at least `SPACE_M` (0.55 m) from everyone already placed under the same parent: no two bodies start inside each other (crossing walkers are crowdsim's job).
- **Obstacles:** `boxes_of(objs)` gives `free_spot` boxes for any objects (cargo, cabins, blocks) taller than 0.5 m; `clear_people(people, obstacles, within=deck)` moves anyone standing inside them to the nearest clear spot (boats: nobody inside the cargo or the cabin).
- **Hand props:** every hand mode tags its prop (`hand_tag`: `wk_hand_prop`, `wk_hand_bone`, `wk_palm`, `wk_grip`) with the grip the costume's `prop_grip(kind, length)` hook gives (z0, z1, radius along the prop's Z; else the mesh's extent), and `peopleqa` checks the palm stays on it. The `staff` mode plants the staff: its foot fixed on the ground beside the hand (`garments.staff_plan`: under the mean palm, 10 cm out, 6 cm ahead; length = the farthest palm + `STAFF_TOP`), its axis aimed at a palm target on the hand bone every frame, so the hand slides along it instead of carrying a pole through the forearm; a listed hand that gestures (lean > `STAFF_LEAN`, 25°) hands it to the calmer hand (`hand="auto"` always picks the calmer one), whose fingers close on it. Library units keep the props' parents (the staff's foot empty), constraints and tags (`to_library` / `assemble`).
- **Role tags:** `gesture=True` (cheering, waving) or `overhead=True` (maul swings) mark roles whose arms go overhead by design; rope roles are tagged `rope`. At the end of every library build `peopleqa.role_issues` logs working roles whose clip waves, T-poses or stretches the spine (`STATS["pose_issues"]`).


**Level of detail (`apply_lod`, GPU builds):** scene sync grows ~2.4 s per million deforming vertices (shot E of the
pyramid: 494 agents × 17.2k = 23.7 s a frame for 0.9 s of GPU). After the shot is built, `render.py` sizes every
agent instance on screen at `LOD_SAMPLES` = 6 frames and swaps it to `lod_collection(col, ratio)`: the same rig,
animation, props and hook targets, with the skinned meshes decimated (vertex groups kept, shared per body).
`LOD_TIERS` = full ≥ 220 px, 25 % ≥ 70 px, else 8 % (pixels of a 1920-high frame; never in frame = 8 %).
`WORLDKIT_AGENT_LOD=0` turns it off. `crowd_field`'s far pools grew to 24 / 8 distinct agents (fewer twins).

**Idle twins (`person(..., frames=(f0, f1), idle=role)`):** a walker whose path does not cover the shot (a crew
whose sledge starts after 2 s) used to walk in place. With `idle`, the same body in that role (e.g. a braced pull) is
shown before `f0` (at the path's start) and after `f1` (at its end), the walker only in between (constant
visibility keys); `hand_anchor` adds a keyed second constraint so hooked ropes stay in the hands of whoever shows.
No twin when the walk covers the whole shot.

## garments: parametric clothes for any body, baked sway, cloth materials

```python
from worldkit import garments as G
G.make("kilt", body, hem=0.38, pleats="front", material=dict(preset="linen", dye="undyed"))   # body: agents dict or MPFB mesh
G.make("tunic", body, sleeves="elbow", material=dict(preset="wool", dye="woad", weathering=0.7))
G.make("cloak", body, hem="knee", wrap=0.6)                # fitted over what the body already wears
G.bake(body, rig, action, frames, walker=True)             # every swinging part keyed into the action (build time)
AG.load_or_build(ROLES, BODIES, costume=G.costume(outfit=[("tunic", {}), ("belt", {}), ("hood", {})]), ...)
```

- **Kinds** (`G.KINDS`; aliases change defaults): `wrap_skirt` (kilt, shendyt, skirt: hem, pleats front/all/none, flare, wrap panel, rolled belt, knot, ties), `dress` (top armpit/bust with straps, or `shoulders`: a shell offset from the body with sleeves none/cap/elbow/forearm/wrist/fraction; tunic, robe), `cloak` (cape: an open arc over the shoulders, `wrap` share of the circumference, clasp cord), `headcloth`, `hood` (veil: face opening, cowl to the shoulders), `turban` (crown + tilted wraps, rigid on the head), `belt` (sash: waist / hips / height, knot, ties), `loincloth` (band + front/back flaps). Hems are landmarks (`hip, thigh, above_knee, knee, calf, ankle, floor`) or metres below the hips joint. `validate(kind, params)` fills defaults and refuses unknown keys, out-of-range values and sleeves on strap dresses.
- **Fitting:** `measure()` gives waist/hips/chest girths, waist height, shoulder span, leg/torso/arm lengths from the body vertices and rig; rings follow the body (`fit_ring`, never narrower going down: `monotone`), shells copy the body's own surface offset outward, smoothed and pushed clear (`clear_of`) of the body **and of the garments already worn** (layers: a belt over a tunic, a hood over a cloak). Skin weights come from the body (exact for shells, nearest-vertex blend otherwise).
- **Sway:** skirts, dresses below the hips, cloaks (on the chest bone, torso/arm/leg capsules) and loincloth flaps hang from their own bones baked by `mocap.bake_skirt` (`hang`, `margin`, `closed=False` for open arcs) through `G.bake`; each garment carries its settings (stiffness, damping, margin, hang, wind, gravity).
- **Materials:** `cloth_material(dict(preset, color, dye, dye_strength, tone, weathering, trim, name))`: presets linen, wool, leather, cotton, silk, sackcloth (coarse, dark tan, matte: grain sacks and bags); natural `DYES` (madder, kermes, indigo, woad, weld, saffron, walnut, green, murex, ochre, black, white); weathering 0.5 = normal (hem dirt), higher = sun-faded. `skin_material` / `skin_masks` / `skin_textures`, `hair_material`, `grey_material`, `head_shell` (styles crop, cloth, wig, hood, turban, cap; `HAIRLINES`, `SHELL_OFFSET`, `SHELL_STYLE`; the headcloth's back flap lies on the nape and upper back, each row on the body surface and skinned like it, its hem rounded: never a plate off the neck).
- **Library:** every `make` registers the pattern as `garment/<prefix or label>_<params hash>` (kind + params, CC0 procedural; idempotent; `WORLDKIT_GARMENT_LIBRARY=0` turns it off). Objects carry `wk_garment`, `wk_garment_unit`, `wk_hang` and an anchor (`wk_anchor_bone`, `wk_anchor_idx`, `wk_anchor`) for the checks.
- **Guards:** `peopleqa.run` reports `garment_clip` (share of a garment inside its wearer above `clip_share`, depth over `clip_tol`, every sampled frame), `garment_drift` (anchor moved more than `drift_m` from its bone), `garment_standoff` (a fitted garment, `fitted_kinds`, with more than `stand_share` of it over `stand_m` off the body), `rigid_garment` (an agent piece nothing deforms or carries) and `kilt_tilt` for every hanging garment; `peopleqa.garment_state(col, dg)` gives the numbers. Pure hand-prop math: `seg_dist`, `grip_gap`, `staff_plan`, `staff_hand` (`tests/test_hand_props.py`). `tests/test_garments.py` covers params, presets, measurements, fitting math, check math, library units, kit outfits and the no-live-bone-vector rule (bone `head_local` read after an edit-mode toggle is freed memory).
- **Kits are data:** `kits/egypt_ok/costume.py` (`kilt_params`, `linen_spec`) and `costume_family.py` (`dress_params`) are Egypt values for these garments (kilt, headcloth, shells identical to v8; the sheath dress straps now sit over the shoulders); `kits/common_garments.py` holds `OUTFITS` (medieval peasant / traveller / woman / child, Mamluk Cairo, Roman tunic, loincloth) with seeded `PALETTES` and `costume(name or {kind: name})`.

## crowdsim: steering baked to tracks

```python
from worldkit import crowdsim as CS
tracks = CS.simulate([dict(id="a1", pos=(0, 0), goals=[(20, 0), (20, 15)], speed=1.3, wait=2, loop=True)],
                     obstacles=[(8, -2, 12, 2), ((5, 10), 1.5)], frames=300, fps=30, seed=0)
x, y, heading, speed = tracks["a1"][120]       # heading: rad, 0 = +X; agents.person facing = CS.facing(heading)
bank = CS.lean(tracks["a1"], fps=30)           # degrees, + = into a left turn, clamped to max_deg
```

- Pure Python, no numpy: per frame, path following (visibility graph around box / circle obstacles, re-planned when pushed off), short-range separation + time-to-collision avoidance from neighbours in a uniform grid, keep-right on head-on encounters, turn rate limited to `max_turn_deg_s`, slows behind whoever blocks it, accel/decel limits, then overlaps resolved by projection (standing people are pushed less): agents keep r1 + r2 apart and stay out of obstacles.
- Agent keys: `id, pos, goals, speed, radius (0.3), loop, wait (s at each goal), start_frame` (+ `heading`, `moving`). The track speed is the forward ground speed (what the feet must match), 0 while waiting or done; agents before `start_frame` stand at `pos`.
- Measured: 300 agents x 300 frames in 1.2-2.9 s (CPython 3.11), 0 overlaps.
- **Converging traffic**: `CS.streams(goal, sources, spacing=12, lateral=2.5, bend=0.25, stop=20, avoid=f)` strings units (sledge teams, porters, caravans) along curved streams from each source to the goal, facing along their stream, never closer than `spacing / 2` where streams merge: traffic converging on a ramp or a gate, not a parade-ground grid. Returns `[(x, y, heading, stream)]`.

## behaviour: seeded state machines of clips

```python
from worldkit import behaviour as BH
segs = BH.Behaviour(BH.PRESETS["wander"], seed=3).sequence(30.0)   # [Segment(state, clip, start, end, blend_in, blend_out, loop)]
BH.validate(spec)                                                  # [] or errors (unknown states, sums != 1, empty clips)
k = BH.transition_offset(tail_contacts, clip_b_contacts, fps=30)   # enter clip b at frame k: feet do not swap
```

- Spec (YAML): `start`, `blend` (crossfade s), `states: {name: {clips, dur: [a, b], loop, blend}}`, `next: {state: {state: p}}`. Consecutive segments overlap by the blend; the first has `blend_in` 0, the last `blend_out` 0; a clip is not repeated back to back when the state has several.
- `PRESETS`: `wander`, `worker_cycle`, `haul`, `stand_chat`; their clips are `tag:` queries resolved by `motionbank.resolve_spec`.

## motionbank: several clips per role, no twins

```python
from worldkit import motionbank as MB
bank = MB.bank_from({"clips": ["motion/walk_a"], "tags": ["walk"]})        # a single "clip" = a bank of one
who = MB.assign({"p1": (0, 0), "p2": (1, 0)}, bank, seed=2, radius=3.0)   # {id: (clip_ref, phase 0..1)}
ok, why = MB.accept(motionqa.clip_stats(left, right, fps=30))             # skate <= 3 cm/s, penetration <= 2 cm
task = MB.variant_task("walk", "a person walks forward", n=6, out_dir=D)  # job.py gpu_tasks entry (motiongen.sh)
```

- `assign` is greedy over a grid: no two agents within `radius` share (clip, phase bucket) while the bank has enough pairs (else the least used one); phases sit at bucket centres (± 0.2 bucket), so `motionqa.twins(phase_tol=0.05)` holds for `phases <= 8`.
- `variant_prompts(role, base, n, seed)` adds styles (tired, energetic, elderly, heavy load, relaxed...); `variant_task` chains `scripts/motiongen.sh PROMPT <role>_vNN --backend kimodo --seconds 5 --seed N` (`repo=` defaults to `$WORLDKIT_REPO`, else this engine).
- `resolve_spec(spec, search=, fallback=)` replaces `tag:a,b` clips with the library motions carrying those tags (a query with no motion yet stays as it is, logged "skipped").

## motionqa: measured motion quality

```python
from worldkit import motionqa as QA
feet = QA.sample_feet(scene, rigs, range(1, 61))                    # Blender: foot bone tails (CMU, MPFB, Mixamo names)
st = QA.clip_stats(*feet["rig"], fps=30, ground=None)               # skate_cm_s, penetration_cm, contact_ratio_l/r
rep = QA.report(clips={"walk_a": st}, overlaps=QA.overlaps(tracks), twins=QA.twins(who, positions))
QA.check(rep)                                                       # ["clips/walk_a/skate_cm_s = 4.2 > 3", ...]
```

- Contacts need low height (< 6 cm above `ground(x, y)`) and low speed (< 15 cm/s). Skate is the mean horizontal speed of a foot near the ground whatever its speed (weighted 1 on the ground to 0 at 6 cm, landing / take-off frames trimmed), so a sliding foot is caught.
- `DEFAULT_LIMITS = {skate_cm_s: 3, penetration_cm: 2, overlaps: 0, twins: 0}`; `check(rep, limits=)` walks nested sections. Pure Python except `sample_feet`.

## peopleqa: people checks on a built scene

```python
from worldkit import peopleqa
rep = peopleqa.run(bpy.context.scene)            # {"issues": [...], "counts": {...}} (sceneqa row format)
peopleqa.role_issues(AG.LIB)                     # library-level: roles whose clip waves / T-poses / stretches
```

- Scene checks over the first, middle and last frame, on agent instances: `twins` (same body within 3 m or same look signature within 1.5 m, both seen from < 30 m), `gesture` (a working role with both wrists over the head or arms spread level for > 25 % of samples), `torso` (hips-to-neck > 1.15 × rest), `inside` (hips, chest or knees under an up-facing face of a solid within 2.5 m: sunk into a block, cabin or floor), `crowding` (torso/thigh capsules of two people interpenetrating > 4 cm), `rope_hands` (a rope role whose hands are > 12 cm from every rope), `kilt_tilt` (a skirt's belt-to-hem axis > 30° off vertical: cloth stuck to a bent pelvis), `garment_clip` / `garment_drift` / `garment_standoff` / `rigid_garment` (see garments), `hand_prop_detached` (a tagged hand prop whose grip is more than `garments.GRIP_TOL`, 6 cm, from its palm: a staff, brush or tool floating beside the hand; `hand_props(col, dg)` gives the gaps).
- No scene change; meant to run after every build next to `sceneqa`.

## volumes: path-traced atmosphere

```python
volumes.haze_box("valley", (x0, x1, y0, y1, z0, z1), density=0.003, falloff_height=25)
volumes.haze_mesh(room.air(), density=0.012)                 # any closed mesh: a curved room, a nave (no soft edge)
volumes.shaft_box("pit_air", bounds, density=0.012)      # sunlight through it draws shafts
volumes.dust_plume("runners", (x, y, 0), radius=3, height=2.5)
volumes.river_mist("dawn_mist", bounds)
volumes.set_quality(0.0)                                 # drop them for quick previews
```

Bounded boxes with a Principled Volume (density per metre, forward scattering, optional noise and height falloff), no shadows of their own. They need `cycles.volume_bounces >= 1` (all `gpu_*` presets).

Box volumes fade out at their sides and top (`edge`, default `volumes.EDGE` = 0.25 of their size, 0.5 for plumes; tagged `worldkit_soft_edge`), so no box outline shows in the haze; `dust_plume` stays a cloud (height >= `PLUME_ASPECT` x radius, optical depth across it <= `PLUME_OD`), never a flat white disc; `atmosphere.apply` thins any region whose optical depth over the camera's view (80th percentile of a 5 x 5 ray grid, rays stopped at the first solid, shot start/middle/end) exceeds `REGION_OD_MAX` 0.25 (no "glass" monument, no milky plane over a river). `sceneqa` reports any untagged box volume (`volume_edge`), one volume veiling > 20 % of the frame (`volume_veil`) and a milky view (`haze_dense`: mean optical depth > 0.35).

Prefer the **soft homogeneous ellipsoids** for anything large: `volumes.mist_layer(name, (x0, x1, y0, y1, z0), density, height, tiers=3, patches=6)`, `volumes.sun_shafts(name, bounds, sun_dir, density, texture=False)`, `volumes.soft_volume(name, center, radii, density)`. A constant density is integrated analytically by Cycles (no ray marching), and the optical depth through an ellipsoid tapers to zero at its rim, so no edge shows. Nested tiers give height falloff, scattered patches give banks of mist. The boxes above are ray-marched at 1/10 of their mean size (a 4 km haze box steps every ~270 m): keep them small (dust plumes).

## atmosphere: cinema aerial perspective, shafts, mist, heat shimmer

```python
info = atmosphere.apply(scene, preset="golden_hour", camera_far=None, quality="gpu_final", z_ref=0.0, regions=[
    dict(kind="shafts", bounds=(x0, x1, y0, y1, z0, z1)),            # sun shafts in a pit, a grove, a crowd
    dict(kind="mist", bounds=(x0, x1, y0, y1, z_water), height=3),    # low mist on water / fields
    dict(kind="dust", bounds=(x0, x1, y0, y1, z0, z1), density=0.004)])
atmosphere.haze_at("noon", 2000, z_cam=2, z_pt=0)   # the haze opacity of one ray, for planning (0.34)
atmosphere.remove(scene)                              # undo (apply() also calls it first: re-applying is safe)
```

One call per shot, **after** the sky (`sky.apply` makes a new world, which resets mist settings), the camera animation, the terrain and `finish.render_preset` (compositor sizes follow the resolution). Presets: `dawn`, `morning`, `golden_hour`, `noon`, `clear_noon`, `dusk`, `overcast` (`PRESETS`: visibility, scale height, max opacity, clear start distance, shimmer, region densities and colours); any key can be overridden as a keyword.

- **Aerial perspective (compositor, GPU).** Mist pass (linear 0..1.05 × `clip_end`, so the sky is exactly 1) gives the anti-aliased ray distance; the position pass gives each pixel's height; a driver gives the camera's height. The haze opacity is the exact optical depth of an exponential-height atmosphere between camera and surface: `max_opacity · (1 − exp(−(d − start)/L · mean e^{−(z − z_ref)/H}))`, with `L = min(visibility, camera_far)/3`. Haze grows with distance, fills valleys (below `z_ref`) and thins for steep views from altitude. Silhouettes against the sky use the geometry depth of their neighbours (min filter) and only the geometry part of the pixel is hazed, so thin ropes and fronds keep their edges.
- **Haze colour = the sky's own.** Sky pixels within ~300 px of the ground are inpainted down onto the terrain and blurred (the far ground melts into the sky right above it: a soft horizon), the frame's mean horizon-band colour (sky within ~90 px of the ground) covers the rest, and when no sky is in frame the photographed sky's measured horizon radiance (`sun_and_sky()`, elevation 1–6°, sun glare excluded) is used. Bright sun pixels are capped (3× the horizon luminance) and the colour never drops below 45 % of the horizon radiance (no dark veil). The sky itself is never hazed.
- **Heat shimmer** (`noon`, `clear_noon`, or `shimmer=0..1`): a packed, tileable 2-channel noise (horizontal streaks), two layers drifting upward at different speeds (drivers on `frame`: simple expressions, no Python at render time), displaces pixels farther than ~120–700 m and lower than `z_ref` + 2.5–8 m by ~2 px vertically, 0.7 px horizontally (at 1080 wide); the mask is blurred so the horizon line wobbles too.
- **Regions** become soft homogeneous volumes: `shafts` an ellipsoid filling the box, sheared along the sun rays (sun found in the world's HDRI or Nishita node, else the sun lamp) and never above `z1`; `mist` three tiers + 6 patches; `dust` two tiers + 3 patches. At final quality a `shafts` region smaller than 120 m gets a ray-marched dust texture (world-space noise, step 0.8 m via the material's step rate); preview keeps everything else identical.
- **Render settings it sets:** view-layer mist + position passes, `compositor_precision = "FULL"` (mist near 1.0), world mist range, `volume_bounces >= 1`, `volume_max_steps <= 256` (final) / 128 (preview), which only bounds the ray-marched dust. Old Mist-driven Mix nodes in the compositor are bypassed (`strip_mist_haze`); glare and other effects after the render layer keep their place, after the haze.
- **Cost:** ~85 compositor nodes, all full-frame GPU passes (inpaint, three fast Gaussian blurs, four reductions, one displace): tens of milliseconds. Homogeneous volumes add a little per crossing ray, no stepping. The only ray-marched part is the small textured shaft region.

## water: rivers, banks and boat wakes

```python
surf = water.river(obj_or_bounds, style="silty", flow=(0.0, 0.6), wind=(0.25, -1.0), wave_height=0.12,
                   others=[other_water, ...], skirt=0.4, cell=40.0, material=None)
water.bank_strip(surf, width=3.0, drop=0.45)          # optional wet mud on the land side
water.wake(boat_root, surface=surf, length=24, beam=7.8, frames=(f0, f1))
water.river_material(name, style, flow, wind, wave_height)   # to name/share the surface material yourself
water.motion(obj, (f0, f1))                           # [(frame, speed m/s, travelled m)] from location keys
```

- **Surface.** `river()` replaces the mesh of a flat water object (its bounding box) or builds one from `(x0, x1, y0, y1, z)`. The object keeps its name, transform, parent and children. The new mesh is a planar grid, coarse in the middle (`cell`) and graded toward the banks, with the vertex attribute `wk_bank` (metres to the nearest bank) and a skirt hung under the banks. With `others`, the parts of an edge where another surface continues the water (a canal mouth, a branch) are not banks: no shallow band, foam or skirt there.
- **Look.** Principled BSDF at IOR 1.333 (Fresnel sky reflections), base colour from the style: `silty` green-brown (a sediment-laden river such as the Nile), `muddy`, `clear`. A shallow, browner band (`shallow_width`) and a broken foam line that breathes at the bank, drifting scum patches carried by the current, ripples running into the bank.
- **Waves are shading only** (bump, height in metres, so the normals are physical): a directional wind swell travelling along `wind`, a 4D-noise chop advected by `flow`, and micro ripples that fade with view distance while the roughness rises (`fade_distance`), so far water does not shimmer. The geometry is static: nothing is re-tessellated or re-displaced per frame. The only animated value is a keyed time in each material.
- **Wake.** `wake()` parents a flat decal to the moving object, 1.5 cm above the surface. Its material is the same water plus the wake: Kelvin arms at 19.47 deg with divergent crests, transverse waves of wavelength 2 pi v^2 / g (speed capped at 6 m/s for timelapses), a churned stern band with foam, a bow wave and a contact ring around the hull. The decal fades to transparent away from the wake, so it blends into the surface beneath. Speed and distance travelled are baked from the location keys into the decal material: the wake grows when the object starts, never reaches past where it has been, and a boat at rest keeps only its contact ring. The wake is computed in the object's frame: +X forward, no roll or pitch on that object (put bob and roll on a child, as the pyramid boats do).
- **Wake limits.** The decal is clipped to its `surface` bounds (a wake never reaches past the banks onto a field), the trail is capped at `min(5 L, 120 m)`, and the white water scales with the Froude number `v / sqrt(g L)`: a rowed cargo boat (Fr < ~0.25) leaves ripples and a contact ring, not a white road; foam grows toward hull speed.
- **Cost.** One water shader on the surface; per boat, one transparent decal whose extra shading is confined to its footprint (water is shaded twice only there). Neither casts shadows.

## terrain DEM: real elevation data

```bash
python3 -m worldkit.terrain fetch --lat 29.98 --lon 31.13 --radius-km 40     # once; plain Python, no login
```
```python
from worldkit import terrain
paths = terrain.fetch_srtm(lat, lon, radius_km=60)                 # cached in <WORLDKIT_DATA>/dem/srtm_gl1
dem = terrain.DEM.from_files(paths, lat, lon, origin=(0, 0), rotation_deg=0, scale=1.0, z_offset=-60.0,
                             radius=25000, cell=30, cache="site.npz")
dem.erase(x, y, r)                    # a monument / building in the surface model, refilled from around it
dem.opening(60)                       # bare earth-ish: bumps narrower than ~2 x 60 m go (buildings, tree rows)
m = dem.islands(threshold, core=1500, min_area=250000)   # raised patches standing alone in a lowland (towns)
dem.flatten_below(threshold, level, knee=6)              # a floodplain / lake bed exactly level
dem.lowpass(30); dem.min_filter(r); dem.max_filter(r); dem.apply(lambda X, Y, Z: ...)
z = dem.height(x, y)                  # bilinear, borders clamped (~1 us); dem.heights(xs, ys) vectorised
dem.save("site.npz"); terrain.DEM.load("site.npz")
w = terrain.box_weight([(x0, x1, y0, y1), ...], inner=150, outer=1500)   # 0 near the built boxes, 1 far
T.base = terrain.blend_heights(near_fn, far_fn, w)                       # procedural near, real far
dz = terrain.curvature_drop(d, refraction=0.13, d0=4500)                 # earth curvature beyond d0
```

- **Source.** NASA SRTM GL1 (1 arc-second, ~30 m, February 2000): US-government public domain, no credit line, served without login as GeoTIFF tiles by OpenTopography's public S3 bucket (`SRTM_GL1_URL`; 1x1 degree tiles, ~10 MB each). Copernicus GLO-30 is not used: its licence asks for an attribution notice. `WORLDKIT_DEM` overrides the tile folder.
- **Readers** (numpy only, no GDAL): GeoTIFF (strips or tiles; none / Deflate / LZW; predictor 1-2; int16 to float64; nodata tag; PixelIsArea and PixelIsPoint) and SRTM `.hgt`. Tiles are mosaicked and resampled once into a square metric grid in scene coordinates (local projection with WGS84 radii at the anchor, exact enough over ~100 km): the anchor lat/lon lands at `origin`, +x is `rotation_deg` counter-clockwise from true east, `scale` scene metres per real metre, scene z = (elevation + `z_offset`) * `z_scale`. Voids are filled from their neighbours.
- **It is a surface model of 2000 CE**: buildings, monuments, trees and embankments are in it. `opening` removes what is narrower than its window; `islands` finds bigger patches (a town, a dense quarter) that do not connect to the high ground at some level, so they can be flattened with the lowland; `erase` removes known monuments. Filters work in place and return the DEM (chainable).
- **Blending.** Keep the procedural `Terrain` (keep-flat zones, landforms) where things are built and let the DEM take over beyond: `box_weight` gives 0 within `inner` m of the boxes and 1 beyond `outer` m, `blend_heights` mixes two height functions (each is evaluated only where its weight is non-zero). A compressed layout can read the DEM through a smooth warp (sample at `warp(x, y)`; keep its gradient well below 1 so it never folds) so real features meet the built ones at the seam. `curvature_drop` sinks distant ground by d^2 / 2R_eff (standard refraction): ~15 m at 15 km, which matters for horizons; `d0` keeps a built near field flat.
- **Cost.** A 50 km square at 30 m is 1669^2 floats (11 MB); a 90 km one 3001^2 (36 MB, ~1 GB peak while it is resampled and cleaned, ~30 s once). Cache the cleaned grid (`save` / `load`, compressed .npz) and ship that instead of the tiles. Per-vertex sampling is plain Python (~1 us), so the meshes stay static and nothing is evaluated at render time.

## continuity: colour continuity between shots
`worldkit/continuity.py` (pure Python: its own PNG reader, no numpy, no Blender) measures, per shot and per object
class, the colour of the rendered frames, compares consecutive shots and solves per-shot gains that make a sequence
match. `scripts/continuity.py` writes the report; `post/reelpost.py measure --continuity` applies the gains.

```python
from worldkit import continuity as C
a = C.shot_stats("OUT/preview/A", samples=4, step=2)   # frames/ + passes/classes/ (else bands)
C.compare(a, C.shot_stats("OUT/preview/B"))           # {region: {dE, lum_ratio, hue_deg, dL, dC, frac}}
md, data = C.report([a, b, c], thresholds=None, sequences=[["A", "B"], ["C"]])
C.solve({"A": a, "B": b}, {"reference": "A", "classes": {"ground": 1.0, "monument": 0.7}})
```
```
python3 scripts/continuity.py OUT/preview --order A,Q,B,C --sequences "A,Q,B;C" [--match] [--out CONTINUITY.md]
```
- **Stats:** a few evenly spaced frames per shot (`samples` 4), every `step`-th pixel. Per region: per-channel
  median (exact, from 256-bin histograms of the encoded values, then sRGB-decoded to linear), Rec.709 luminance,
  OKLab L/a/b, chroma, hue, fraction of the frame, and `lum_spread` (max/min of the per-frame luminance: flicker).
- **Regions:** the classes of the label pass (`passes.enable(classes=True)`), else three horizontal bands
  `top` (~sky), `middle`, `bottom` (~ground) for frames from older runs. Bands measure framing as well as grade
  (sand in one shot, river in the next): read band jumps on `top` first.
- **Report:** every consecutive cut, every region over 2 % of the frame in both shots: OKLab dE (0.02 ≈ just
  noticeable), luminance ratio, hue shift; flagged when dE > 0.06 (ground, monument, bottom 0.04; middle 0.05) or the
  luminance ratio is outside 0.85..1.18 (`DEFAULT_THRESHOLDS`, CLI `--dE --dE-class --lum --min-frac`). Cuts between
  two `sequences` (deliberate time jumps) are listed, not flagged. `CONTINUITY.md` + `CONTINUITY.json`.
- **Solver:** per sequence, the reference is `reference` when it belongs to it, else the sequence's first shot.
  Every other shot gets channel gains (log2-weighted over the shared weighted classes; regions under 5 % of the
  frame weigh less) and a saturation factor (OKLab chroma ratio), iterated, clamped at `max_gain_stops` (0.5) per
  channel and `max_sat` (±0.15), scaled by `strength`. Band regions are matched only with `fallback`
  (e.g. `{"bottom": 1.0}`), off by default.

## gpu and render: guard rails and the build-once pipeline

- `gpu.require_gpu()` enables the best Cycles backend or raises; `gpu.nvidia_info()` returns card, VRAM and driver.
- `render.py` is the in-Blender half of `scripts/render_scene.sh`: `build` imports a scene module and saves `scene.blend` (placeholders on, overwrite off) plus `scene.json`; `device` re-enables the GPU in each render job (device choice is a user preference, not saved in the `.blend`). See [gpu.md](gpu.md).
- `datadeps`: what a build reads from the data folder. `start()` / `stop()` around a build record opened and listed files, existence probes and Blender's file paths under `WORLDKIT_DATA`, widened to units (`unit`, `units`); `render.py build` writes them as scene.json `data_inputs`, which `cloud.py launch` turns into the machine's pull plan. `check_partial` stops a build on a partially pulled machine that touches data outside its plan (`DATA MISSING`, exit 75; the boot then pulls everything). See gpu.md, "What a machine downloads".

## World quality modules (any scene)

| Module | Use | Notes |
|---|---|---|
| `worldkit.sky` | `sky.apply(scene, sun_az, sun_el, mood="golden_hour")` | A photographed Poly Haven sky (CC0, real clouds) lights the scene. The sun is found in the photo, the sky is turned so it sits at `sun_az`, and its strength is calibrated to the shot's sun irradiance. Moods: golden_hour, dawn, morning, noon, clear_noon, dusk, overcast. The chosen sky is the one whose sun elevation is closest to `sun_el` and that keeps its mood's rules (`MOOD_RULES`: sun elevation, cloud cover, sun warmth; `score`, `mood_problems`): `analyse` measures the cloud cover (`cloud_cover`: share of the upper sky, away from the sun, less saturated than the clear sky at its elevation; clear 0-0.15, partly cloudy 0.3-0.4, cloudy 0.5+), so a cloudy sky never wins "golden_hour". `apply` records the choice and any broken rule in `scene["worldkit_sky"]` (sceneqa `sky_mood`). Timelapses: `sky.timelapse(scene, span, start=(az, el), end=(az, el), sun=lamp, sky_node=nishita)` keys an eased, monotonic sun (`arc`, `sun_colour`, `sun_energy`); `sky.strobe(elevations)` detects a strobing loop (sceneqa `light_strobe`). Analyses are cached in `data/polyhaven/_sky_sun.json`. |
| `worldkit.sceneqa` | `sceneqa.run(scene)` (render.py after every build -> `OUT/sceneqa.json`); `python3 -m worldkit.sceneqa overlap OUT_A OUT_B` | Dailies by numbers, no render: floating / sunk / **buried** (> 2 m under the surface: placed inside a solid) people and props, missing images, placeholder materials, visible emissives, camera inside a solid or a dense volume (optical depth along the view), hard-edged volumes, a milky view, a sky that breaks its mood, a strobing sun, deep-focus and motion-smear plausibility, subjects cut by the frame or hidden by people, the hero out of the safe zone, a centred horizon, readable people per frame vs cfg `min_people`; also runs `worldqa` and `hero.qa` and stores the camera per frame (`compare_cameras`: in-camera transitions must match over their overlap). |
| `worldkit.crowd` (placement guard) | `crowd.evict_buried(scene, classify)`, `inside_depth(bvh, p)`, `free_spot(bvh, p)` | People inside a closed solid (classes `monument`) are moved to the nearest free ground around it (animation shifted with them) or hidden; `worldkit.shot` runs it after `after_shot` (cfg `evict_buried: False` to opt out). |
| `worldkit.terrain` | `T = Terrain(base, seed)`; `T.keep_flat(...)`, `T.quarry`, `T.outcrops`, `T.wadi`, `T.dunes`, `T.mounds`, `T.roughness`; `T.height(x, y)`; `T.build(name, area, cell, fine, fine_cell, materials, classify)`; `blend_material(name, layers)`; `add_tracks(mat, paths, width=6)`; real elevation: `DEM`, `fetch_srtm`, `blend_heights` (see [terrain DEM](#terrain-dem-real-elevation-data)) | Landforms fade out in keep-flat zones (`falloff` m), so anything built at a fixed height stays on the ground. The mesh is static (fine grid where the cameras fly, coarse beyond, with a skirt at the seam), so nothing is re-tessellated per frame. `blend_material` samples each scan twice (rotated, shifted, blended by slow noise: no visible repeat on a 300 m cliff) and its `macro` adds 50 m patches and a 3-8 m breakup. `add_tracks` bakes haul tracks into a packed mask: compacted darker ground, no wind ripples, sledge-runner grooves, fading at the edges; each path may carry its own width (`(pts, w)` or `{pts, width}`), and calls on one material accumulate (one mask, one node chain: the paths are kept on the material). `track_mask` is the pure numpy mask (tested). Roads are painted into the ground, never laid as mesh decals (worldqa `ground_decal`). |
| `worldkit.worldqa` | `worldqa.run(scene, add=None, frames=None)` (called by `sceneqa.run`) | Build-time world checks: placeholder/debug textures, large flat untextured surfaces, fields in water, black/unreflective water, opaque or unclipped wakes, renderable proxies, uncapped tube ends, rays to the lower frame that hit nothing, wet materials brighter than dry ground, clone grids, instances on open water, flat mesh sheets laid on the ground in their own material (`ground_decal`: a road or mud patch as a decal mesh; `decal_like` is the pure rule). |
| `worldkit.biome` | `col, kinds = biome.library()`; `biome.grove(area, n, kinds, mix)`; `biome.cover(fields, {mat_index: kind}, kinds, roi)`; farmland: `biome.fields(name, area, seed, keep_out=biome.water_rects())`, `biome.clip_fields(obj, rects)`, `biome.crop_material(name, rgb, cover, rows)`, `biome.rect_minus(r, holes)` | Date palms (leaflets wide enough that crowns read at 200 m), acacias and sycamore figs (foliage as clusters of small irregular clumps, never one ball per branch), papyrus, and crop patches (green and ripe wheat, young shoots, flax; linear albedos of real leaves), each seeded so every variant differs. Bark is a Poly Haven scan. Placed with `instancing`. `fields()` lays irregular parcels (crop rows over silt, per-parcel tone and row direction, lush/thin patches, furrow bump) and bare farm earth along the paths, trimmed (not dropped) out of every `keep_out` rectangle: no parcel lies in water. |
| `worldkit.instancing` | `variants(name, objs)`, `place(name, col, pts)`, `place_cells(name, col, pts, cell)` | Geometry-nodes instances picked by index from per-point attributes (`rot`/`scl`/`idx`): hundreds of thousands of copies for almost no memory. |
| `worldkit.assets` | `search(q)`, `model(uid, height=..., max_polys=...)`, `credit(text)`, `write_credits(out)` | Human-made Sketchfab models (CC0 / CC BY only). Anything tagged or described as AI-generated is refused. Downloads need `SKETCHFAB_API_TOKEN` in the environment. Every asset is recorded, and `render.py build` writes `OUT/CREDITS.md`: the CC BY lines go in the caption. |
| `worldkit.gpu.freeze_for_gpu` | run by `render.py build` for gpu_* presets | Turns camera-culled scatter into fixed instances and switches adaptive subdivision off on meshes larger than 400 m, so no per-frame CPU work leaves the GPU idle. |
| `worldkit.museum` | `python3 -m worldkit.museum "jar" --source cleveland --culture Egypt --out photos/`, or `"id:chicago:129964,cleveland:152161"` | CC0 photos of real objects (Cleveland Museum of Art Open Access, Art Institute of Chicago public domain) with sidecar credits. No key. Backs off when rate-limited. |
| `scripts/gen3d_setup.sh` + `scripts/gen3d.sh IMAGES OUT` | on the GPU machine | Image to textured 3D with Microsoft **TRELLIS** (open source, MIT), in its own conda env. Resumable, one folder per model (`model.glb` + `info.json` carrying the photo's credit). |
| `worldkit.gen3d` | `gen3d.model(name, height=..., max_polys=...)` | Loads those models into a scene, **only when the project sets `WORLDKIT_ALLOW_AI=1`**. Each one is listed under "AI-reconstructed" in `OUT/CREDITS.md` with its source photo. |

Licence switches per project: `WORLDKIT_ALLOW_LICENSES` (`cc0` = no credit line needed, `cc0,by` = CC BY allowed with credits) and `WORLDKIT_ALLOW_AI` (`0` by default).

## hero and decal: one identity, readable marks

`worldkit.hero.Hero(name, size=)` keeps one identity per story object: `make` builds it at its size, `swap(stand_in, builder, face=, toward=, align="bottom"|"front")` puts it in a stand-in's place, parent and rotation but keeps the hero's own size (a smaller cargo cannot shrink it between shots; `align="front"` sets it flush into a wall slot), `paint(face, mark)` adds the decal, `point(p)` tracks a place, `finish(scene)` focuses, writes the screen tracks and logs the mark's contrast. Objects are tagged `wk_hero` / `wk_hero_size`; marks `wk_hero_mark`.

- `decal.contrast(material, base_albedo)`: Weber luminance contrast of a mark after opacity and wear (`decal.survival(wear)`); `decal.OCHRE` is the shared pigment.
- Hand-made marks: `decal.handmade_issues(strokes, size)` flags ruled geometry in a mark meant to be dashed off by hand (`ruled_frame`: a closed stroke spanning > 35 % of the image, a neat cartouche or border; `ruled_line`: a long ruled guide line); `decal.stroke_m(strokes, size, width_m)` is the brush width once on the object (`on_face` tags the decal `wk_decal_m`, `Hero.paint` tags `wk_stroke_m`); `decal.reveal_share(t, reveal)` the share painted at time t (`material(reveal=)` tags `wk_reveal`).
- Guards: `hero.qa(scene)` (mark contrast < `hero.MIN_CONTRAST` 0.30; `hero_mark_thin`: brush < `MIN_STROKE_M` 2.5 cm, the mark greys out at a distance; `hero_reveal_early`: more than `REVEAL_OPEN` 25 % painted when the shot opens, `hero_reveal_fast`: painted in < `MIN_REVEAL_S` 0.8 s; `hero_lookalike`: stones within 3 m of a hero set into a wall share its tint, `same_look` / `lookalikes`, a dressed casing face excepted; hero not at its identity's size, a hero set into a wall with > 15 % of its surround recessed: `socket_gap`), `hero.signature(scene)` (size, materials, albedo, mark contrast per hero, for OUT/sceneqa.json) and `hero.drift({shot: signature})` / `python3 -m worldkit.hero drift OUT_*/sceneqa.json` (one hero, another size, material, albedo or a lost mark between shots). Tests: `tests/test_hero_identity.py`.

## kits/egypt_ok: ancient Egypt, Old Kingdom

`worldkit.kits` holds era-and-place kits: ready-made, historically checked building blocks for a setting. `worldkit.kits.egypt_ok` is a 4th-dynasty work site, river and town (c. 2600-2200 BCE), so every Egypt video gets the same detailed stone, sledges, boats, props and mud-brick buildings. Procedural geometry with Poly Haven CC0 textures; real models (Poly Haven props, licence-checked Sketchfab museum scans, AI-reconstructed museum objects only with `WORLDKIT_ALLOW_AI=1`) join the prop library when they load. Every builder is seeded, so a scene built twice is identical.

```python
from worldkit.kits import egypt_ok as EK
EK.configure(polyhaven_dir="assets/polyhaven", tex_res="4k")     # optional hooks, see below
EK.block_obj("cargo", -0.7, 0.7, -0.5, 0.5, 0.0, 0.9, EK.M_tura())   # a cut stone filling those bounds
EK.sledge("s1", (0, 0, 0), facing=0.3, block_mat=EK.M_tura())        # runners, lashed bars, roped block
EK.block_piles(20, (-40, 40, 20, 60), seed=1)                         # a stone yard: rows of piles, tools in the aisles
col, K = EK.props()                                                   # the prop library, kind -> indices
pts = EK.camp_points(area, 80, rnd, avoid=path) + EK.features(area, rnd, shelters=3, heaps=2, jars_station=1)
EK.scatter_place("camp", col, pts)                                    # one instancer per 60 m cell
root = EK.boat("cargo1", (0, 0, 0), heading=0.0, L=20.0)              # hull, bipod mast, sail, oars, rowers
EK.bring_to_life(root, moving=True, frame_start=1, frame_end=240)     # once the shot's animation is known
EK.town(0, 0, rows=4, cols=5, seed=1, smoke=my_smoke); EK.galleries(-52, 22, rnd); EK.scatter_town_props("townprops")
from worldkit.kits.egypt_ok import pyramid as PY                      # the one pyramid builder (any stage)
SPEC = PY.Spec(base=230.33, apex=146.6, today=138.5, seed=2560, pins=[(123.1, 0.85)])   # once per video
PY.build("Pyramid", SPEC, PY.Stage(reached=95.0, ramp=True))          # under construction, ramp
PY.build("white_pyramid", SPEC, PY.Stage.complete())                  # dressed casing
PY.build("Pyramid", SPEC, PY.Stage.today_of(SPEC), near=[cam], near_dist=120)   # today's ruin, blocks near cam
```

| Module | Contents |
|---|---|
| `materials` | Giza core, Tura and weathered limestone with a per-instance tone and texture window (`_per_instance`), red-ochre masons' marks (`marked(m)`: levelling line and the crew's name from `marks.crew_mark`, no ruled cartouche), polished casing with course and block joints (`casing_material`), bark, worked wood, reed, tafla clay, gypsum, mud brick, plaster, roof mud, reed mats, hull planks, sewn linen sail cloth, fired clay, `M_rubble` (packed limestone chips: quarry floors and ramps), `timber` (sledge hardwood), `rope_fibre` (twisted palm-fibre rope, no UVs needed), `wet_sand(base)` (the dry sand darker and satin, never a mirror). Each returns the existing material when there is one. |
| `stone` | `_block_bm` (dressed block, chipped corners and spalls, origin at the bottom centre, front -Y), loose-block sets (`small_set`, in `yard_weathered(m)` stone: ground grime band, dust on top faces, broken tone, pitting; tagged `wk_ground_contact`, sceneqa `stone_clean` registered here), `block_obj`, `block_piles` (a stone yard from the pure `pile_plan(n, region, dims, seed)`: rows along the region's long axis, one heading, aisles, piles of 2-5 blocks end to end with real joints, a second course only over joints and never a third, log rollers, tools in the aisles; `check_piles` counts overlaps, columns, unsupported blocks, overlapping piles; `tests/test_marks_piles.py`), and `hero_block` (a block that holds at 4K: dense mesh, chisel marks) in `hero_material()` (fine Tura, the scan's veins flattened: the same look in every shot), `dress_to_slope(ob, deg)` (the same block set in a dressed casing face), legacy pyramid courses (`core_set`, `courses_object`, `course_heights`: use `pyramid` instead). |
| `proplib` | `props()`: rope coils, levers, log rollers, ramp sleepers, posts, wedges, water jars, jugs, baskets, bread moulds, mallets, dolerite pounders, chip and gypsum heaps, reed mats, reed sun shelters, reed/papyrus clumps, plus real models (modern finishes such as glazed vases get the period material of their kind, `PERIOD_MATERIALS`). Tubes are capped. `camp_points` / `features` (via `worldkit.camps`), `scatter_place` (via `worldkit.instancing.instancer_cells`, keeping out of `FOOTPRINTS`). |
| `hauling` | `sledge(name, loc, facing, block_size, block_mat)`: squared timber runners with capped upswept prows, squared crossbeams lashed on top (deck at 0.26 m), the block roped over its real bounds in fibre rope; faces +Y, `root["front"]` is where the hauling ropes attach. `lash(root, block)` refits the ropes after a cargo swap (no rope through the stone). One design for every shot. |
| `boats` | `boat(...)`: planked hull with rising ends, gunwale rails, one or two steering oars a side (noise-driven), rowers facing the stern with oars on rope tholes, bipod mast with rungs, yard and boom, a sail that breathes (two shape keys with noise), forestay, backstays, braces, sheets, lifts, a deck cabin on boats of 18 m and more, and heave/roll/pitch on a float empty. `bring_to_life(root, moving, f0, f1)` keys every oar on the rower's hands (or ships the oars). `hull()` is the default base (hull, deck, cargo blocks); with `lines=True` (default) the base's hull mesh is replaced by `hull_mesh` (rounded bilge flaring to the sheer, ends rising to closed posts, UV map `planking`) in `hull_planking` (strakes along the sheer, staggered butts, wet wood below the waterline). The yard is braced at a seeded angle per boat and the linen is weathered with a per-sail tone: no two sails square to the camera. |
| `settlement` | `house_shell` (walls with a door gap and lintel, palm-log roof under mud, parapet, protruding beams, window slits), `house` (+ walled yard, stair to the roof, roof clutter and things by the door into `TOWN_PROPS`), `bakery` (domed ovens, bread moulds, jars, smoke), `jar`, `town` (a grid of houses), `galleries` (barracks: their long roofs used like any roof, `camps.roof` clutter by area plus sun shelters, and roof hatches every `hatch_every` m), `scatter_town_props`. |
| `pyramid` | **One builder for a pyramid at any stage** (`build(name, Spec, Stage, at, near, near_dist, chunks, slots, notch)`). `Spec`: base, apex (slope from them; Khufu 51.84 deg), today's height, seed, `pins` (courses forced to (z0, h): a hero block's course), capstone; its seeded course table (thick low, thin high, ~203 courses for Khufu) is shared by every stage, so all shots show the same monument. `Stage`: `reached`, `ring` (`casing`: the outer ring is fine white casing laid with each course, undressed = stepped; `core`), `dressed_from` (faces dressed smooth from the top down: `detail.casing`), `capstone`, `partial` top course, `ramp` (`ramp()`: tafla lane, tiered rough-stone retaining walls, stairs, sleepers, posts, rubble), `today` (`Stage.today_of(spec)`: casing gone, weathered blocks, missing stones). Blocks: instanced shapes in 8 height x 4 length classes, each course's height, lengths spread evenly per side (no slivers, overlaps or tilt; scale within +-15 %); LOD: courses farther than `near_dist` from every `near` point are one stepped mesh with `lod_material` (same scan, per-block window and tone from face attributes, joints) - cheap and moire-free. `Slot(face, along, z, size)` + `slot_place(spec, slot)`: a hero block's place left empty and its exact location. Materials are the kit's, named for the palette rules. `qa(scene)`: pyramids built outside the builder, several ring materials on one monument, tilted or squashed course blocks, photographed masonry box-projected on monuments (double / rotated / tiling courses). A `Slot` is laid around tightly (one joint) with a backer behind the hero. Behind every ring, `course_backing` adds skins so joints show mortar `JOINT_BACK` (2.5 cm) deep instead of a 1.35 m black slot; a hero slot stays an open socket. Today's ruin: `corner_erosion` (arrises eroded 0.6-4 m, ragged per course, broken at the summit edge; the core is chamfered behind via `chamfer_rect`), `missing_chance` (missing stones in patches), each hole backed by stone `RUIN_RECESS` (0.6 m) in. A complete stage adds the pyramidion as its own stone, 3 cm proud (`Spec(pyramidion=None|"electrum"|"granite")`, `parts(spec, stage)`). Ramp (`RampPlan`, pure): the fill and walls run `sink` m under the ground past the foot, a spoil skirt (`skirt_z`) covers the foot, the crest tapers to the fill at the top and rope posts stop `clear_top` short of it (`max_top() <= height`), irregular post rows and sleepers in pieces in `weathered_timber()`. `timelapse(chunks, t0, t1, ramp, start)`: courses appear at an even rate in metres and the ramp is keyed to the laid top at each step (`growth_keys`, `height_at`, `ramp_frame`: its top on the face at that height); use `height_at(keys, t)` for sledges and a hero's path. `parts_qa` (registered with `qa`): `ramp_above_courses`, `ramp_foot_bare`, `timber_saturated`, `pyramid_no_capstone`. Pure layout functions are tested without Blender (`tests/test_pyramid.py`). |
| `masonry` | `quay(name, x0, x1, y0, y1, z0, z1, water="+x")`: a harbour quay from the pure `quay_layout` (facing courses flush with the water side, the lowest one a dark wet waterline course in `M_quay(wet=True)`, a coping of long stones of uneven height and setback, paving that never passes the coping, stairs into the water, mooring posts, cargo; any of the four water sides). `battered_wall(name, a, b, height, base, top, gate)`: a long wall of big blocks laid in courses (4 cm step each), cut by `wall_segments` into stretches of weathered uneven height that wander off the line, a roofed gateway, rubble heaps at its foot. `mastabas(name, sites, facing)`: battered bodies laid in courses (`mastaba_courses`), a chamfered top, false-door niches (dark recess in a proud stone frame) and an offering chapel on the facing side, in `M_mastaba()` (not the paving stone). Palette rules: `quay*`, `mastaba*` core limestone, `quay_wet*` `wet_stone`. Plug-ins `egypt_ok.quay`, `egypt_ok.wall`, `egypt_ok.mastabas`. |
| `marks`, `costume` | `marks.crew_mark(gang, seed, slant, width)`: a gang name dashed off in red ochre with a broad brush (~36 px of 1024: 3-4 cm), one line of real signs right to left (`GANGS` as Gardiner codes, drawn by `SIGNS` in simplified cursive), no cartouche frame, no ruled line; guarded by `decal.handmade_issues` and `hero.MIN_STROKE_M` (`tests/test_marks_piles.py`). Workers' linen and skin: see `costume`. |

- **Shared state.** `VSETS` (instance collections; `"props"`, `"props_kinds"`), `FOOTPRINTS`, `TOWN_PROPS` and `boats.ROW_STATS` are module-level objects: a project aliases them (`VSETS = EK.VSETS`) and must never rebind them.
- **Hooks** (`EK.configure(**kw)`, unknown keys raise): `pbr(name, tex, tile, tint=, tint_mix=, bright=, rough_add=)` returns a texture material (the default `pbr_default` box-projects Poly Haven maps and carries the "shade" attribute node the stone materials re-route per instance); `polyhaven_dir` and `tex_res` say where `pbr_default` looks first (`<dir>/<tex>/<tex>_<map>_<res>.jpg`), else the `worldkit.polyhaven` cache; `sketchfab_props` / `gen3d_props` replace the real-model lists; `agents()` returns an animated-agents module (`LIB`, `person(kind, loc, facing, seed=, parent=)`) for rowing and idle deck crew; `person(kind, loc, facing, seed)` makes posed stand-ins otherwise (without either, rowers are empties and the oars follow a synthetic stroke); `boat_base(...)` replaces `boats.hull`.
- **GPU.** Blocks, props and camps are geometry-nodes instances (tens of thousands for little memory); boats move through F-curve noise and shape keys only, so nothing is simulated or re-tessellated per frame.

## registry and spec: one YAML file per video, every capability a plug-in

A video is one `video.yaml`; everything it can name is a **plug-in** in `worldkit.registry`, discovered (engine `worldkit/plugins/*.py`, each kit's `worldkit/kits/<kit>/plugins.py`, the project's `plugins.py`), never imported by hand. The full list, with parameters, defaults, cost, licence and a YAML example per plug-in, is [catalogue.md](catalogue.md) (generated: `python3 scripts/video.py catalogue`).

```bash
python3 scripts/video.py check video.yaml            # schema + plug-ins + licences; errors name file:line and the YAML path
python3 scripts/video.py compile video.yaml          # video.resolved.json, job.json, reel.json, video_scene.py, CREDITS.spec.md
python3 scripts/video.py plan video.yaml             # per shot: frames, steps by stage, camera chain, licences
python3 scripts/video.py build video.yaml A          # headless CPU build in a Blender slot (scripts/blender_slot.sh), no render
python3 scripts/video.py bundle video.yaml --list    # make_bundle.py on the compiled job.json
```

- **Registry** (`worldkit/registry.py`, pure Python): `@register("water.river", params={"style": P("str", "silty", choices=...)}, kind=, stage=, cost=, licence=, doc=, example=)`. Kinds: `step` (a build step in a shot stage), `camera` (a link of a shot's camera chain), `builder` (hero builders, `fn(ctx, size, **p)`), `strokes` (painted marks), `setup` (kit options, downloads), `post` (reel.json fragments: sound cues, overlay components, music layers; checked, never run in Blender). `validate(name, params)` fills defaults and reports types, ranges, choices, missing and unknown parameters (with "did you mean"). `licence_class()` sorts licences into commercial / noncommercial / unknown; `licence_for(params)` gives a per-use licence (gen3d: vertex colours vs textured bake).
- **Spec** (`worldkit/spec/`): `load.py` (PyYAML outside Blender, file and line of every value, top-level `include:` deep-merged, `$hero.block` / `$world.street.wall` / `$vars.x` references copied in), `schema.py` (sections and defaults), `validate.py` (normalised shots: steps with ids and stages, generated hero and light-card steps, the camera chain, frames; `@step.attr` references must exist and run earlier), `compile.py` (the outputs), `project.py` (in Blender: a `worldkit.shot` project with FPS, SPANS, SHOTS, CONFIG, PIPELINE and the stage hooks), `catalogue.py`.
- **Sections**: `meta` (name, fps, length, formats), `assets` (`use: commercial | personal`, licences, ai, items), `kits`, `plugins`, `vars`, `worlds` (named recipes: steps, config, sky, extends), `cast` (carried for the characters plug-ins), `heroes` (builder or `from: "@wall.hero"`, mark, focus), `shots` (id, span or dur, world, steps, camera, hero, cards, config, sky, quality, text, label, voice, sound, transition, beats), `pipeline` (stage order and skips, carried), `post` (reel.json sections), `render` (job.json), `bundle`.
- **Steps** run stage by stage (setup, shot, after_shot, after_camera, ground, water, detail, scatter, preset, atmosphere) in spec order; a step's result is `@<id>` for later steps (`@wall.hero`: a dict key, list index or attribute). Camera keys and their ease/settle times are shot-relative by default (`relative: false` for paths shared across shots).
- **Licences**: `assets.use` defaults to `commercial`, and then `check` fails on any plug-in, asset or model whose licence is non-commercial or unknown. `use: personal` allows them, `compile` sets `WORLDKIT_ALLOW_NONCOMMERCIAL=1` in job.json (and `WORLDKIT_ALLOW_AI=1` with `assets.ai`), and the build labels them in `OUT/CREDITS.md`; `CREDITS.spec.md` lists every item with its class. Switching a video to commercial is one line.
- **Example**: `examples/specs/demo_cairo.yaml` (3 shots, a medieval Cairo wall, its reused casing block as the hero with a revealed mark, light cards, camera keys and a path, post overlay and sound cues). Tests: `python3 -m pytest tests` (pure Python); `scripts/ci_local.sh` runs them as the CI does (clean venv from `requirements-ci.txt`, no Blender) — run it before pushing to main. CI runs once per commit: pushes to main, pull requests, or by hand.

## characters: any person or creature, one casting API

`worldkit.characters` casts people of every age and build, rigged CC0 animals and people, and AI-made characters or creatures, and gives all of them the same motion sources: CMU clips, pack clips, procedural gaits, generated or captured motion. Faces can be driven from a phone video. Plug-ins: `characters.cast`, `characters.animate`, `characters.face`, `characters.crowd_role`, `characters.place` (`worldkit/plugins/characters.py`).

```python
from worldkit import characters as CH
from worldkit.kits.egypt_ok import costume_family as FAM
w = CH.cast("human", FAM.spec("woman", 7, age_years=30), costume=FAM, face=True)      # MPFB, cmu_mb rig
k = CH.cast("human", CH.human_spec("girl", 4, age_years=8, build="slim", ancestry="north_african"))
d = CH.cast("pack", dict(name="donkey", height=1.25))                                  # Quaternius CC0, its own clips
a = CH.cast("ai", dict(name="ibis_01", body="quadruped", height=0.6))                  # TRELLIS mesh, auto-rigged
CH.animate(w, "07_01"); CH.animate(d, "walk"); CH.animate(a, "trot")                   # CMU / pack clip / gait
CH.face_keys(w, "captures/face.json", head_bone="Head")                                # MediaPipe -> ARKit units
CH.register("donkey_walk", [d], "walk"); agents.person("donkey_walk", (x, y, 0), facing)   # after load_or_build
print(CH.check(d, (1, 30, 60)))                                                        # NaN, bounds, stretch
```

- **Kinds** (`cast(kind, spec)`):
  - `human`: `agents.build_body` with any costume plug-in. `human_spec(kind, seed, age_years=, build=, ancestry=, **costume_keys)` makes the MakeHuman macros. Kinds come from `PRESETS` (man, woman, teen_boy/girl, boy, girl, child, toddler, elder_man, elder_woman); `age_value(years)` maps 1 / 11 / 25 / 90 years to 0 / 0.1875 / 0.5 / 1. `BUILDS` are slim, average, heavy, muscular, frail, tall and short. `ANCESTRY` gives coarse blends of MakeHuman's three sliders. The same specs go straight into `agents.load_or_build` BODIES for crowds.
  - `pack`: a rigged glTF from `$WORLDKIT_CHARACTERS/<pack>/<name>.glb` with a `<name>.json` licence sidecar. Its clips become `ch.clips` (walk, idle, eating, gallop...). FK humanoids with Mixamo or Quaternius names are renamed to the CMU vocabulary (bones, vertex groups and clip paths, swaps safe), so CMU and generated motion retarget onto them. IK-rigged packs (Foot not a child of the leg) keep their own clips only.
  - `ai`: a model from `$WORLDKIT_GEN3D/<name>/` (`scripts/gen3d.sh`, image or `--text`). It needs `WORLDKIT_ALLOW_AI=1`, and the export licence is checked (see gen3d). With `rigged.glb` (UniRig, `scripts/autorig.sh`) the generic `bone_N` names are relabelled; otherwise `model.glb` is auto-rigged on the CPU. Credited as AI in `OUT/CREDITS.md`.
  - `mesh`: any mesh (`path=` or `object=`), auto-rigged the same way.
- **Rigging**:
  - `autorig(mesh, body="humanoid"|"quadruped", front="-Y")` fits a canonical skeleton from mesh slices and proportions. Humanoids get CMU names (Hips, LowerBack, Spine, Spine1, Neck, Head, Shoulder, Arm, ForeArm, Hand, UpLeg, Leg, Foot, ToeBase); input should be an A or T pose with arms away from the body. Quadrupeds get `QUAD` names (Hips, Spine, Chest, Neck, Head, Tail1-2, Front/Back UpperLeg/LowerLeg/Foot .L/.R).
  - Skinning uses Blender heat weights, and `capsule_weights` (distance to bone segments, left/right aware) fills what heat leaves empty.
  - `label_skeleton(rig, body)` names an unnamed skeleton from topology and geometry.
  - Characters face -Y like MPFB, so agents' instance yaw (pi) fits them all.
- **Motion** (`animate(ch, motion, frames)` loops one cycle on an NLA strip and returns `(action, cycle, m/frame)`; `motion_action` caches per motion). `motion` can be:
  - a CMU id or agents recipe (humanoids, through `mocap.apply_clip`; a costume's cloth bake runs like in agents);
  - a pack clip name;
  - a gait (`walk`, lateral sequence; `trot`, diagonal; `idle`) for creatures without clips;
  - a clip dict;
  - a motion folder `$WORLDKIT_MOTIONS/<name>/` (`motion.bvh` with CMU or SOMA names, `motion.npy` joints22, or `motion.json` mediapipe33, plus `info.json`).
  - Helpers: `load_motion`, `rename_clip(clip, SOMA_TO_CMU)`, `clip_from_joints(frames, layout="mediapipe33"|"joints22", fps, up)` (per-bone frames, twist from the hips, shoulders or body forward, feet grounded, resampled to the scene fps).
  - Non-commercial motions (`info.json` `"commercial": false`) load only with `WORLDKIT_ALLOW_NONCOMMERCIAL=1`, and every folder motion is credited.
- **Faces**: `face_units(ch)` loads the 52 ARKit units (MakeHuman faceunits01, CC0) onto an MPFB body. This works on agents' cleaned bodies because MPFB skips the removed helper vertices. `face_keys(ch, capture_json, frame_start, gain, smooth, head_bone)` keys them from `scripts/face_capture.py`; the head turn goes on an additive NLA track. Brows and lashes are joined into the head object by agents and do not follow the units yet. Use faces on hero characters, not on crowd library bodies (one mesh is shared by all their instances).
- **Crowds**: `register(role, chars, motion, phases)` copies cast characters (any kind) into `agents.LIB[role]` with phase and speed jitter and walk speed, so `agents.person(role, ...)` places donkeys or AI creatures like people. Call it after `agents.load_or_build`.
- **Checks**: `check(ch, frames)` returns bones (and deform bones), verts, NaN count, world bounds and height per frame, max displacement from rest, and edge stretch p99/max.

| Script | Where | What |
|---|---|---|
| `scripts/characters_setup.sh` | any machine, CPU | CC0 Quaternius set from `scripts/characters_assets.json` (poly.pizza, licence sidecars), faceunits01, MediaPipe models, the `mediapipe` Python env (`tools/mediapipe/PYTHON`: venv or conda-forge env, see docs/gpu.md) |
| `scripts/face_capture.py VIDEO OUT.json` | CPU (mediapipe env, via `scripts/capture.py`) | ARKit blendshape weights and head yaw/pitch/roll per frame; `--mirror` for selfie videos |
| `scripts/pose_capture.py VIDEO MOTIONDIR` | CPU (mediapipe env, via `scripts/capture.py`) | MediaPipe Pose world landmarks, a commercial-safe motion folder (in place) |
| `scripts/gen3d.sh [--text] SRC OUT [--export ...]` | GPU | TRELLIS image or text to 3D; licence-safe vertex-colour export unless the project is non-commercial |
| `scripts/autorig_setup.sh`, `scripts/autorig.sh [NAMES]` | GPU (8 GB+, Ampere or newer: UniRig needs FlashAttention-2, not on T4) | UniRig skeleton, skin and merge into `rigged.glb`; flash_attn comes as a prebuilt wheel, and without it (or on an older GPU) autorig.sh skips and `cast()` auto-rigs on the CPU |
| `scripts/motiongen_setup.sh B`, `scripts/motiongen.sh PROMPT NAME --backend B` | GPU | `kimodo` (default, commercial-safe; SOMA BVH), `mdm` / `momask` (non-commercial, joints22) |
| `scripts/videomocap_setup.sh`, `scripts/videomocap.sh VIDEO NAME [--static]` | GPU | GVHMR world-grounded capture (non-commercial), joints22 with travel |

GPU scripts print "skipped" and exit 0 without an NVIDIA GPU. Non-commercial backends refuse to install or run without `WORLDKIT_ALLOW_NONCOMMERCIAL=1`.

| Source | Licence (checked 2026-12-01) | Use |
|---|---|---|
| MakeHuman system assets, skins01, faceunits01 | CC0 (MPFB code GPL-3; outputs unclaimed) | always |
| Quaternius via poly.pizza | CC0 per model page (a few Quaternius uploads are CC-BY 3.0: check each) | always |
| CMU motion capture | free incl. commercial products, no resale of the data | always |
| TRELLIS code and weights (image-large, text-base/large/xlarge) | MIT | `WORLDKIT_ALLOW_AI=1` |
| TRELLIS `to_glb` texture bake (nvdiffrast), diffoctreerast | NVIDIA non-commercial / no commercial use | only with `WORLDKIT_ALLOW_NONCOMMERCIAL=1` |
| UniRig code and weights | MIT | AI characters |
| MediaPipe Face and Pose Landmarker | Apache-2.0 (code and model cards) | faces, video capture |
| NVIDIA Kimodo SOMA checkpoints | NVIDIA Open Model License (commercial OK, keep the notice if redistributing); code Apache-2.0; text encoder Meta Llama 3 (Community License, gated) | text to motion |
| MDM, MoMask | code MIT; weights trained on HumanML3D / AMASS (no commercial use or training); MDM loads SMPL | non-commercial only |
| GVHMR (+ SMPL / SMPL-X) | education, research, non-profit only; SMPL non-commercial | non-commercial only |
| HY-Motion (Tencent) | licence excludes the EU, UK and South Korea | not used |

## passes and realism: the AI realism pass, guided by our 3D
`worldkit.passes` (Blender) writes the control passes; `post/realism.py` (plain Python, on the GPU machine) drives
ComfyUI + Wan 2.1 VACE with them. Details, models and costs: `docs/gpu.md` "Automated realism pass".

```python
from worldkit import passes
passes.enable(scene)                      # end of the shot build: depth / normal / lineart / people (+ cryptomatte=True)
passes.reapply(scene)                     # after anything that clears the compositor (finish.look)
passes.write(out_dir, scene)              # OUT/passes/passes.json (depth range, settings)
passes.depth_range(scene)                 # (near, far) metres: camera rays over the shot, else scene bounds
passes.write_pose(pass_dir, scene)        # OUT/passes/pose.json: exact OpenPose skeletons (called by write())
```
**Exact skeletons (`write_pose`):** every person at least `POSE_MIN_PX` = 40 px tall (of 1920) gets the 18 OpenPose
COCO keypoints of its rig at every frame, by forward kinematics on the baked NLA strip (no frame changes; within
3 px of the evaluated rig, `tests/test_blender_motion.py`). `post/realism.py` draws them per frame (OpenPose
colours, limbs thinner for small people) and a shot with workflow `depth_pose` switches to `depth_rigpose`: our
skeletons over the depth inside the people mask instead of DWPose's guess from the render (it jittered frame to frame
and lost small or occluded people). The skeletons key the chunk cache. `WORLDKIT_POSE_PASS=0` skips the export.
```
python3 post/realism.py serve
python3 post/realism.py run OUT --spec reel.json [--shots A,B] [--server URL] [--dry-run] [--force] [--keep-work]
python3 post/realism.py check --spec reel.json
python3 post/realism.py preset save|list [NAME --spec reel.json --shot A --tags t1,t2]
python3 post/realism.py accept OUT/<shot> --spec reel.json     # reference frame -> library texture/ref_<video>_<shot>
```
- **Compositor:** the nodes only branch off the Render Layers node into File Output nodes (`OUT/passes/<kind>/f_####.png`).
  The atmosphere haze, camera streak and Composite chain are not touched. Every node is tagged: `enable` is idempotent, `remove` takes them out.
- **Depth:** the Z pass, not mist (the atmosphere owns mist), as 16-bit inverse depth (near/z) with one range for the whole shot.
  `depth_mode="linear"` is the alternative.
- **Normals:** camera space, through 9 camera-matrix drivers.
- **Line art:** Sobel of normals + depth.
- **People:** collections `AG_*`, `characters`, `Crowd*`, `people*`, `Agents*` (and their instancers) get `pass_index` 17 and an anti-aliased ID mask.
- **Classes** (`enable(scene, classes=True, class_rules=[("monument", ["*temple*"])])`, off by default): a label pass
  `OUT/passes/classes/f_####.png` (8-bit gray, value = class id × 16) and `OUT/passes/classes/class_ids.json`
  (`{"classes": {id: name}, "scale": 16, "encoding": "raw", "counts"}`) for `worldkit.continuity`.
  Classes `passes.CLASSES`: 0 sky (also every pixel with no object), 1 ground, 2 monument, 3 people, 4 water,
  5 vegetation, 6 props, 7 hero, 8 other (`class_names=` for another list, at most 16).
  Each object's class: custom property `ob["wk_class"]`, else the first `(class, [patterns])` rule matching its name,
  then its collections (nearest first, then their parents); `class_rules` are tested before
  `passes.DEFAULT_CLASS_RULES` (generic words: terrain, dune, river, palm, temple, crate...; `class_defaults=False`
  drops them). Instances inherit their instancer's class (collection instances, particle systems, geometry-node
  Collection/Object Info, vertex/face instancing); an unclassified instancer takes the class most of its sources
  share; the rest is `other`. `assign_classes(scene)` sets `pass_index = class id`, deterministic.
  Encoding: the object index pass, × 16 / 255 through one Math node into a File Output whose colour management is
  overridden to Raw (labels survive dithering and the view transform). The index pass holds one number per pixel,
  so with classes on the **people mask becomes the ID mask of the `people` class** (index 3 instead of 17, same
  anti-aliased `passes/people/` file; the people collections join the people class). Rejected: a shader AOV needs a
  node in every material; Cryptomatte costs a ~20 MB EXR per frame and a hash decoder. Cycles only, not
  anti-aliased (one label per pixel), no per-frame CPU work.
- **Spec** (reel.json `realism`, or video.yaml `post.realism`, plug-in `realism.pass`):
  `{model, workflow, defaults, shots: {A: {prompt, style, strength, people, preset, ref, ...}}, qa, server}`.
  Per shot, settings merge in this order: built-in < model < defaults < library preset < shot.
  Validated by `realism.validate()`.
- **Settings:** `prompt`, `style` (appended), `negative`, `strength` (the set's denoise), `people` (the people's denoise), `vace_strength`,
  `steps`, `cfg`, `seed` (+ chunk index), `shift`, `sampler`, `scheduler`, `width`×`height` (720×1280), `fps` 16,
  `window` 81 (4n+1), `overlap` 8, `ref` (`middle` | `first` | `last` | frame | image path | `texture/<name>`),
  `control` (`depth` | `lineart` | `normal`), `workflow` (`depth` | `depth_pose` | a template .json), `upscale`, `enabled`.
- **QA:** `{track, max_drift_px 24, min_contrast 0.5, min_match 0.3, max_flicker 2.5, sample_every 8}`.
- **Workflows:** `post/realism_workflows/*.json` are ComfyUI API prompts with `{{placeholders}}` plus a `meta` block
  (`save_node`, `custom_nodes`). `preflight()` checks the server has every node class and model file before the first chunk.
- **Library:** `realism_preset/<name>` units hold the look settings (no QA, no shot timing). `texture/ref_<video>_<shot>` holds the accepted reference frames.


## Framing and dressing defaults (preview audit 2026-12-02, minor rows)

```python
tgt, lens, ok = camera.fit(eye, points, margin=0.06, horizon=2 / 3)   # pitch from the horizon rule, lens to fit
keys = camera.on_horizon(keys, 2 / 3, move="eye")                    # crane the eye (aim kept) or move="aim"
crowd.frame_edge_people(scene)                                       # who the frame edge slices / who is at the lens
instancing.drop_points(instancing.point_instancers(), instancing.supports())   # props back on the relief
```

- **Horizon on a third** (`camera.horizon_pitch`, `horizon_height`, `on_horizon(keys, y, move="eye"|"aim", times=)`,
  `fit(..., horizon=y)`). cfg `horizon` per shot: `"thirds"` (default), `"centre"` / `"free"` (symmetry meant), or a
  height 0..1; `worldkit.shot` stores it, `sceneqa` reports `horizon_centre` / `horizon_off`.
- **People sliced by the frame edge** (`camera.edge_state`, `camera.EDGE_RULE`, `camera.edge_verdict`: cut while
  >= 8 % of the frame tall on more than half the shot, or while >= 25 % tall for 0.5 s in a row; in frame closer than
  1.5 m to the lens). `crowd.clear_frame_edges` (run by `shot.run` after the camera; cfg `clear_edges`) slides free
  people sideways out of (or into) frame, off solids, back on the ground; parented people and `wk_keep_place` ones are
  only reported. sceneqa: `people_cut`, `people_at_lens`.
- **Props on the ground**: `instancing.drop_points` puts instance points back on the surface under them after the
  `ground` hook (cfg `drop_props`; original heights kept in attribute `z0`, idempotent); sceneqa reports instance
  points off the ground as `floating` / `sunk`. `instancing.clear_near_camera` (cfg `clear_near_props`, metres) hides props within 3 m of the camera path; sceneqa `props_at_lens` (2.5 m).
- **worldqa**: `clone_grid` (12+ identical pieces on a rigid grid; `lattice_regular`), `on_water` (instances standing
  on open water > 3 m from the banks).
- **fauna**: shaped two-face wings with a dihedral (`wing_points`), gliders keep flexing (`flap_keys`), matte egrets.
- **camps**: water-station rows draw from the first `STATION_VARIANTS` jars at `STATION_SCALE`, uneven gaps, off the
  line, gaps. **egypt_ok.proplib**: the zir has a neck and a rolled rim; reed shelters have a sagging, frayed, leaning
  mat on two beams. **egypt_ok.boats**: with `lines=True` the deck is rebuilt inside the hull's plan.
- **Shores** (`worldkit.shores`, pure): `bank_runs(rects, probe=1.5)` gives the stretches of each water rectangle's
  edges that are real banks (the point `probe` m outward is not in another water: no bank at a canal mouth),
  `reeds` / `reeds_by_rect` place reed clumps in patches along those banks only, never in another surface's water.
  Plug-in `shores.reeds`. Guard: worldqa `on_water`.
- **Haul roads**: `terrain.add_tracks` paints roads into the ground material (per-path widths, calls accumulate);
  worldqa `ground_decal` flags any flat mesh sheet laid on the ground in its own material. Plug-in `terrain.tracks`.
- **Used roofs**: `camps.roof(area, z, rnd, K, per_m2=ROOF_DENSITY)`: clutter by roof area (at least one prop), kept
  inside the parapet, a sun shelter per 60 m2; a bare long roof reads from the air as a tennis court.
- **egypt_ok.masonry**: quay, battered wall, mastabas (see the kit table).
- **medieval_cairo.street.ground(name, area)**: packed-earth street surface (CONFIG `street`), never desert ripples.
- Tests: `tests/test_framing_dressing.py`, `tests/test_masonry_shores.py`.

## actions: scripted actions the narration names (preview audit DEFG-03)

```python
from worldkit import actions, agents as AG
t = actions.cue("reel.json", "wetsand")                 # reel.json time expression -> seconds (post/reelspec.when)
pr = AG.person("stroll", loc, facing, parent=sledge_grp, speed=0.45, travel=False)   # walks with the sledge
actions.pour(pr, target, t, t_end, hand="Left", vessel=jar_mesh, wet=wet_material, wet_offset=..., wet_name="wet_strip")
```

- **pour(actor, target, t0, t1, ...)**: a vessel follows the actor's hand (an agent's grip through
  `agents.hand_anchor`; other objects: `hold_local`), its axis set off the palm by the vessel's radius on the
  outward side (never through the body), carried at `rest_tilt`, tipped to `tilt` toward the target over `ramp` s so
  the water lands from t0; a falling stream (gravity arc, `stream_points`) from the lip, hooked to it, to the target
  (in the actor's parent space: it moves with a sledge); `wet=` grows a wet trail from the first landing point to
  wherever the target is carried. Constraints, hooks and keys only (nothing simulated, GPU-friendly).
- **tag_actor(actor, action, f0, f1, parts)**: `wk_actor`, `wk_actor_frames`, `wk_action_parts`. Every scripted
  action tags its actor.
- Guard (sceneqa provider, registered on import): `actor_unseen` (the actor out of frame, not rendered or under
  `MIN_HEIGHT` of the frame on more than 40 % of its window), `action_hidden` (a part not rendered mid-action).
- Tests: `tests/test_actions.py`.

## weather: rain and puddles, loop-safe

```python
from worldkit import weather, water
pm = water.pool_material("puddle", N, rain=[(7.0, 60, 0.35), (13.0, 83, 0.2)], rain_gate=loops.window(c, w))
weather.puddles(room, spots, pm)                     # spots: (s, y, rx, ry, yaw); irregular discs, a few mm up
weather.rain(room, N, count=3600, sources=spots, up=True, gate=loops.window(c, w), rest=0.25, lane=(0.0, 0.45))
weather.rain(room, N, count=1400, up=False)          # ordinary rain off the whole floor area
```
- `rain` is a point cloud with one hidden instanced streak (Geometry Nodes): each streak runs z0..z1 a whole number
  of times per loop (its own integer in `laps`), so every frame repeats after N; the share falling is rest..1
  with the `gate` driver (a drizzle turning into a downpour), the rest scaled to nothing (a stable point count).
  `sources` makes it start inside the puddles' inner ellipses; `lane` keeps the camera's path dry.
- The rain is lit, never emissive (`rain_material`: glass + a little translucency): a streak reads where a lamp
  is behind or beside it. The asset QA treats Glass / Refraction shaders as self-evident (no flat-colour warning).
- `pool_material(rain=...)`: per 2D-Voronoi cell one ring grows and fades `laps` times per loop from its own
  moment; the clock is the angle of driven cos(p) and sin(p), so the ripples loop exactly.
- `puddles` stores its spots on the object (`wk_puddles`); `outline` strays at most `WOBBLE` from the ellipse.
  Give puddles `pool_material(clear=True)`: a film (transparent through, a Fresnel mirror at grazing angles),
  `film_tint` darkening the ground under it; an opaque dark mirror reads as a black hole cut in the street, an
  untinted film vanishes.
- `taper` makes each streak a teardrop, its round head leading (up when rising), so a still shows the direction.
