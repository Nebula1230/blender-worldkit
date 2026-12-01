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

## post kit: one reel spec → finished reel

Everything after the frames (text layer, voice, music, edit, mix) is driven by one `reel.json`; no shot id appears in the code. Full reference (spec schema, components, steps): [pipeline.md](pipeline.md#post-production-the-reel-spec-and-the-post-kit).

| File | Does |
|---|---|
| `post/reelspec.py` | loads the spec (`--spec` or `$REEL_SPEC`, `$REEL_OUT` overrides `out_dir`), time expressions (`"nile"`, `"nile.end"`, `"land-0.35"`, `"end-2.5"`), tool lookup (env → spec `tools` → `<engine>/tools` → PATH) |
| `post/reelcut.py` | `timeline` · `voice` (Kokoro, slot fitting, reverb, LUFS) · `tracks` · `edit` (cut/whip/flash/wipe/dissolve/… at exact times, BT.709) · `final` (text layer + voice + ducked music) |
| `post/overlay/overlay.mjs` + `overlay.html` | the transparent text layer: hook, shot titles, big text, captions synced to the voice, honesty label, counter, gauge, inset (image or stylised papyrus), ring tracker, route map, end card |
| `post/music.py` | synthesised score (pad, drone, arp, bass, ticks, hit, shimmer, riser) whose curves, silences and hits are timed on shots |
| `post/pipeline.py` | GPU frames → `measure` → `render` (RIFE with `--step 2`) → `tracks` → `overlay` → `edit` → `final` (+ `timeline`, `voice`, `music`), resumable, each step skippable |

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

## volumes: path-traced atmosphere

```python
volumes.haze_box("valley", (x0, x1, y0, y1, z0, z1), density=0.003, falloff_height=25)
volumes.shaft_box("pit_air", bounds, density=0.012)      # sunlight through it draws shafts
volumes.dust_plume("runners", (x, y, 0), radius=3, height=2.5)
volumes.river_mist("dawn_mist", bounds)
volumes.set_quality(0.0)                                 # drop them for quick previews
```

Bounded boxes with a Principled Volume (density per metre, forward scattering, optional noise and height falloff), no shadows of their own. They need `cycles.volume_bounces >= 1` (all `gpu_*` presets).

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

## gpu and render: guard rails and the build-once pipeline

- `gpu.require_gpu()` enables the best Cycles backend or raises; `gpu.nvidia_info()` returns card, VRAM and driver.
- `render.py` is the in-Blender half of `scripts/render_scene.sh`: `build` imports a scene module and saves `scene.blend` (placeholders on, overwrite off) plus `scene.json`; `device` re-enables the GPU in each render job (device choice is a user preference, not saved in the `.blend`). See [gpu.md](gpu.md).

## World quality modules (any scene)

| Module | Use | Notes |
|---|---|---|
| `worldkit.sky` | `sky.apply(scene, sun_az, sun_el, mood="golden_hour")` | A photographed Poly Haven sky (CC0, real clouds) lights the scene. The sun is found in the photo, the sky is turned so it sits at `sun_az`, and its strength is calibrated to the shot's sun irradiance. Moods: golden_hour, dawn, morning, noon, clear_noon, dusk, overcast. The chosen sky is the one whose sun elevation is closest to `sun_el`; skies whose sun is hidden by cloud are avoided. Analyses are cached in `data/polyhaven/_sky_sun.json`. |
| `worldkit.terrain` | `T = Terrain(base, seed)`; `T.keep_flat(...)`, `T.quarry`, `T.outcrops`, `T.wadi`, `T.dunes`, `T.mounds`, `T.roughness`; `T.height(x, y)`; `T.build(name, area, cell, fine, fine_cell, materials, classify)`; real elevation: `DEM`, `fetch_srtm`, `blend_heights` (see [terrain DEM](#terrain-dem-real-elevation-data)) | Landforms fade out in keep-flat zones (`falloff` m), so anything built at a fixed height stays on the ground. The mesh is static (fine grid where the cameras fly, coarse beyond, with a skirt at the seam), so nothing is re-tessellated per frame. |
| `worldkit.biome` | `col, kinds = biome.library()`; `biome.grove(area, n, kinds, mix)`; `biome.cover(fields, {mat_index: kind}, kinds, roi)` | Date palms, acacias, sycamore figs, papyrus, and crop patches (green and ripe wheat, young shoots, flax), each seeded so every variant differs. Bark is a Poly Haven scan. Placed with `instancing`. |
| `worldkit.instancing` | `variants(name, objs)`, `place(name, col, pts)`, `place_cells(name, col, pts, cell)` | Geometry-nodes instances picked by index from per-point attributes (`rot`/`scl`/`idx`): hundreds of thousands of copies for almost no memory. |
| `worldkit.assets` | `search(q)`, `model(uid, height=..., max_polys=...)`, `credit(text)`, `write_credits(out)` | Human-made Sketchfab models (CC0 / CC BY only). Anything tagged or described as AI-generated is refused. Downloads need `SKETCHFAB_API_TOKEN` in the environment. Every asset is recorded, and `render.py build` writes `OUT/CREDITS.md`: the CC BY lines go in the caption. |
| `worldkit.gpu.freeze_for_gpu` | run by `render.py build` for gpu_* presets | Turns camera-culled scatter into fixed instances and switches adaptive subdivision off on meshes larger than 400 m, so no per-frame CPU work leaves the GPU idle. |
| `worldkit.museum` | `python3 -m worldkit.museum "jar" --source cleveland --culture Egypt --out photos/`, or `"id:chicago:129964,cleveland:152161"` | CC0 photos of real objects (Cleveland Museum of Art Open Access, Art Institute of Chicago public domain) with sidecar credits. No key. Backs off when rate-limited. |
| `scripts/gen3d_setup.sh` + `scripts/gen3d.sh IMAGES OUT` | on the GPU machine | Image to textured 3D with Microsoft **TRELLIS** (open source, MIT), in its own conda env. Resumable, one folder per model (`model.glb` + `info.json` carrying the photo's credit). |
| `worldkit.gen3d` | `gen3d.model(name, height=..., max_polys=...)` | Loads those models into a scene, **only when the project sets `WORLDKIT_ALLOW_AI=1`**. Each one is listed under "AI-reconstructed" in `OUT/CREDITS.md` with its source photo. |

Licence switches per project: `WORLDKIT_ALLOW_LICENSES` (`cc0` = no credit line needed, `cc0,by` = CC BY allowed with credits) and `WORLDKIT_ALLOW_AI` (`0` by default).

## kits/egypt_ok: ancient Egypt, Old Kingdom

`worldkit.kits` holds era-and-place kits: ready-made, historically checked building blocks for a setting. `worldkit.kits.egypt_ok` is a 4th-dynasty work site, river and town (c. 2600-2200 BCE), so every Egypt video gets the same detailed stone, sledges, boats, props and mud-brick buildings. Procedural geometry with Poly Haven CC0 textures; real models (Poly Haven props, licence-checked Sketchfab museum scans, AI-reconstructed museum objects only with `WORLDKIT_ALLOW_AI=1`) join the prop library when they load. Every builder is seeded, so a scene built twice is identical.

```python
from worldkit.kits import egypt_ok as EK
EK.configure(polyhaven_dir="assets/polyhaven", tex_res="4k")     # optional hooks, see below
EK.block_obj("cargo", -0.7, 0.7, -0.5, 0.5, 0.0, 0.9, EK.M_tura())   # a cut stone filling those bounds
EK.sledge("s1", (0, 0, 0), facing=0.3, block_mat=EK.M_tura())        # runners, lashed bars, roped block
EK.block_piles(20, (-40, 40, 20, 60), seed=1)                         # rows/stacks on rollers, with tools
col, K = EK.props()                                                   # the prop library, kind -> indices
pts = EK.camp_points(area, 80, rnd, avoid=path) + EK.features(area, rnd, shelters=3, heaps=2, jars_station=1)
EK.scatter_place("camp", col, pts)                                    # one instancer per 60 m cell
root = EK.boat("cargo1", (0, 0, 0), heading=0.0, L=20.0)              # hull, bipod mast, sail, oars, rowers
EK.bring_to_life(root, moving=True, frame_start=1, frame_end=240)     # once the shot's animation is known
EK.town(0, 0, rows=4, cols=5, seed=1, smoke=my_smoke); EK.galleries(-52, 22, rnd); EK.scatter_town_props("townprops")
EK.courses_object("Pyramid", [(z, h), ...], backing_mat, half=115.0, full_h=146.6, partial=True)
```

| Module | Contents |
|---|---|
| `materials` | Giza core, Tura and weathered limestone with a per-instance tone and texture window (`_per_instance`), red-ochre masons' marks (`marked(m)`: levelling line, crew cartouche), polished casing with course and block joints (`casing_material`), bark, worked wood, reed, tafla clay, gypsum, mud brick, plaster, roof mud, reed mats, hull planks, sewn linen sail cloth, fired clay. Each returns the existing material when there is one. |
| `stone` | `_block_bm` (dressed block, chipped corners and spalls, origin at the bottom centre, front -Y), loose-block sets (`small_set`), `block_obj`, `block_piles`, and pyramid courses: `core_set` (24 shapes + 6 marked), `courses_object(name, courses, mat, half, full_h, ...)` (a set-back core + a ring of real blocks per course + the top course laid, optionally half-laid or ruined), `course_heights`. No site constants: the caller gives the base and apex. |
| `proplib` | `props()`: rope coils, levers, log rollers, ramp sleepers, posts, wedges, water jars, jugs, baskets, bread moulds, mallets, dolerite pounders, chip and gypsum heaps, reed mats, reed sun shelters, reed/papyrus clumps, plus real models. `camp_points` / `features` (via `worldkit.camps`), `scatter_place` (via `worldkit.instancing.instancer_cells`, keeping out of `FOOTPRINTS`). |
| `hauling` | `sledge(name, loc, facing, block_size, block_mat)`: faces +Y, `root["front"]` is where the hauling ropes attach. |
| `boats` | `boat(...)`: planked hull with rising ends, gunwale rails, one or two steering oars a side (noise-driven), rowers facing the stern with oars on rope tholes, bipod mast with rungs, yard and boom, a sail that breathes (two shape keys with noise), forestay, backstays, braces, sheets, lifts, a deck cabin on boats of 18 m and more, and heave/roll/pitch on a float empty. `bring_to_life(root, moving, f0, f1)` keys every oar on the rower's hands (or ships the oars). `hull()` is the default base (hull, deck, cargo blocks). |
| `settlement` | `house_shell` (walls with a door gap and lintel, palm-log roof under mud, parapet, protruding beams, window slits), `house` (+ walled yard, stair to the roof, roof clutter and things by the door into `TOWN_PROPS`), `bakery` (domed ovens, bread moulds, jars, smoke), `jar`, `town` (a grid of houses), `galleries` (barracks), `scatter_town_props`. |
| `marks`, `costume` | Painted crew marks as decal strokes; workers' linen and skin (see those files). |

- **Shared state.** `VSETS` (instance collections; `"props"`, `"props_kinds"`), `FOOTPRINTS`, `TOWN_PROPS` and `boats.ROW_STATS` are module-level objects: a project aliases them (`VSETS = EK.VSETS`) and must never rebind them.
- **Hooks** (`EK.configure(**kw)`, unknown keys raise): `pbr(name, tex, tile, tint=, tint_mix=, bright=, rough_add=)` returns a texture material (the default `pbr_default` box-projects Poly Haven maps and carries the "shade" attribute node the stone materials re-route per instance); `polyhaven_dir` and `tex_res` say where `pbr_default` looks first (`<dir>/<tex>/<tex>_<map>_<res>.jpg`), else the `worldkit.polyhaven` cache; `sketchfab_props` / `gen3d_props` replace the real-model lists; `agents()` returns an animated-agents module (`LIB`, `person(kind, loc, facing, seed=, parent=)`) for rowing and idle deck crew; `person(kind, loc, facing, seed)` makes posed stand-ins otherwise (without either, rowers are empties and the oars follow a synthetic stroke); `boat_base(...)` replaces `boats.hull`.
- **GPU.** Blocks, props and camps are geometry-nodes instances (tens of thousands for little memory); boats move through F-curve noise and shape keys only, so nothing is simulated or re-tessellated per frame.
