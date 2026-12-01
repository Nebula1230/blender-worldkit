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

**Sampling.** `load_clip` imports the BVH with Blender's importer, moves the armature into a throwaway scene and samples every frame there through that scene's depsgraph. This matters: `frame_set` on the real scene would re-evaluate every character already built (minutes per clip once a crowd exists). Samples are pickled (`<clip>.bvh.<fps>fps.v2.pkl`). The first sampled frame is skipped: the cgspeed CMU release adds a T-pose as frame 1.

**Retargeting.** Rest poses differ (BVH: T-pose-ish; MPFB: A-pose), as do bone rolls and proportions. The transfer works on world-space deltas:

```text
target_rot(f) = source_rot(f) · source_rest_rot⁻¹ · target_calib_rot
```

`target_calib` is the MPFB rest skeleton swung bone by bone (top-down, minimal rotation) so each bone points where the BVH rest bone points. Per-bone twist differences cancel because both rest frames are related by a constant. From the desired armature-space matrices, each bone's `matrix_basis = (parent_pose · parent_rest⁻¹ · rest)⁻¹ · desired` is computed directly in Python (no depsgraph per bone), quaternions are made sign-continuous, and keys are written with `fcurve.keyframe_points.foreach_set`.

- **Facing:** a yaw `F` aligns the performer's hips (LeftUpLeg − RightUpLeg) with the target's. With `face_forward`, an extra yaw makes the performer face the rig's −Y at the clip's first frame, so **the rig object's rotation is the walking direction** (yaw 0 → −Y, yaw 90 → +X).
- **Scale:** root translation is scaled by the leg-length ratio (`LeftUpLeg+LeftLeg+LeftFoot`), so feet stay planted for any body.
- **Loops:** `find_cycle` searches the most self-similar pose pair (poses relative to the hips, so heading and travel don't count) away from the clip ends; loops replay that span and advance root motion by one span's travel per lap. Measured: no pose snap, the largest per-frame foot travel is normal stride speed (0.13–0.21 m).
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
```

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

## post/reelpost.py: frames → mp4

```bash
python3 post/reelpost.py FRAMES_DIR OUT.mp4 [--step 2] [--fps 24] [--size 1080x1920] [--audio a.wav]
        [--grain 6] [--vignette 0.35] [--ca 1] [--contrast 1.04] [--saturation 1.06] [--no-rife] [--keep]
```

1. With `--step 2`, **RIFE v4.6** (ncnn-vulkan, runs on Intel/AMD/NVIDIA via Vulkan) rebuilds the skipped frames: N rendered → 2N−1.
2. Lanczos upscale + light unsharp to `--size`.
3. Subtle S-curve grade, 1 px chromatic aberration, vignette, temporal grain.
4. H.264 CRF 17, yuv420p, `+faststart`; optional audio track.

For GPU renders at full frame rate use `--step 1` (no interpolation).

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

## volumes: path-traced atmosphere

```python
volumes.haze_box("valley", (x0, x1, y0, y1, z0, z1), density=0.003, falloff_height=25)
volumes.shaft_box("pit_air", bounds, density=0.012)      # sunlight through it draws shafts
volumes.dust_plume("runners", (x, y, 0), radius=3, height=2.5)
volumes.river_mist("dawn_mist", bounds)
volumes.set_quality(0.0)                                 # drop them for quick previews
```

Bounded boxes with a Principled Volume (density per metre, forward scattering, optional noise and height falloff), no shadows of their own. They need `cycles.volume_bounces >= 1` (all `gpu_*` presets).

## gpu and render: guard rails and the build-once pipeline

- `gpu.require_gpu()` enables the best Cycles backend or raises; `gpu.nvidia_info()` returns card, VRAM and driver.
- `render.py` is the in-Blender half of `scripts/render_scene.sh`: `build` imports a scene module and saves `scene.blend` (placeholders on, overwrite off) plus `scene.json`; `device` re-enables the GPU in each render job (device choice is a user preference, not saved in the `.blend`). See [gpu.md](gpu.md).

## World quality modules (any scene)

| Module | Use | Notes |
|---|---|---|
| `worldkit.sky` | `sky.apply(scene, sun_az, sun_el, mood="golden_hour")` | A photographed Poly Haven sky (CC0, real clouds) lights the scene. The sun is found in the photo, the sky is turned so it sits at `sun_az`, and its strength is calibrated to the shot's sun irradiance. Moods: golden_hour, dawn, morning, noon, clear_noon, dusk, overcast. The chosen sky is the one whose sun elevation is closest to `sun_el`; skies whose sun is hidden by cloud are avoided. Analyses are cached in `data/polyhaven/_sky_sun.json`. |
| `worldkit.terrain` | `T = Terrain(base, seed)`; `T.keep_flat(...)`, `T.quarry`, `T.outcrops`, `T.wadi`, `T.dunes`, `T.mounds`, `T.roughness`; `T.height(x, y)`; `T.build(name, area, cell, fine, fine_cell, materials, classify)` | Landforms fade out in keep-flat zones (`falloff` m), so anything built at a fixed height stays on the ground. The mesh is static (fine grid where the cameras fly, coarse beyond, with a skirt at the seam), so nothing is re-tessellated per frame. |
| `worldkit.biome` | `col, kinds = biome.library()`; `biome.grove(area, n, kinds, mix)`; `biome.cover(fields, {mat_index: kind}, kinds, roi)` | Date palms, acacias, sycamore figs, papyrus, and crop patches (green and ripe wheat, young shoots, flax), each seeded so every variant differs. Bark is a Poly Haven scan. Placed with `instancing`. |
| `worldkit.instancing` | `variants(name, objs)`, `place(name, col, pts)`, `place_cells(name, col, pts, cell)` | Geometry-nodes instances picked by index from per-point attributes (`rot`/`scl`/`idx`): hundreds of thousands of copies for almost no memory. |
| `worldkit.assets` | `search(q)`, `model(uid, height=..., max_polys=...)`, `credit(text)`, `write_credits(out)` | Human-made Sketchfab models (CC0 / CC BY only). Anything tagged or described as AI-generated is refused. Downloads need `SKETCHFAB_API_TOKEN` in the environment. Every asset is recorded, and `render.py build` writes `OUT/CREDITS.md`: the CC BY lines go in the caption. |
| `worldkit.gpu.freeze_for_gpu` | run by `render.py build` for gpu_* presets | Turns camera-culled scatter into fixed instances and switches adaptive subdivision off on meshes larger than 400 m, so no per-frame CPU work leaves the GPU idle. |
| `worldkit.museum` | `python3 -m worldkit.museum "jar" --source cleveland --culture Egypt --out photos/`, or `"id:chicago:129964,cleveland:152161"` | CC0 photos of real objects (Cleveland Museum of Art Open Access, Art Institute of Chicago public domain) with sidecar credits. No key. Backs off when rate-limited. |
| `scripts/gen3d_setup.sh` + `scripts/gen3d.sh IMAGES OUT` | on the GPU machine | Image to textured 3D with Microsoft **TRELLIS** (open source, MIT), in its own conda env. Resumable, one folder per model (`model.glb` + `info.json` carrying the photo's credit). |
| `worldkit.gen3d` | `gen3d.model(name, height=..., max_polys=...)` | Loads those models into a scene, **only when the project sets `WORLDKIT_ALLOW_AI=1`**. Each one is listed under "AI-reconstructed" in `OUT/CREDITS.md` with its source photo. |

Licence switches per project: `WORLDKIT_ALLOW_LICENSES` (`cc0` = no credit line needed, `cc0,by` = CC BY allowed with credits) and `WORLDKIT_ALLOW_AI` (`0` by default).
