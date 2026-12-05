# Pitfalls (each one was hit while building this)

| Symptom | Cause | Fix in worldkit |
|---|---|---|
| Characters stay in rest pose although the action has keys | Blender 4.4+ slotted actions: fcurves created through `action.fcurves` live in a slot that isn't auto-assigned when the action was set first | `mocap.apply_clip` assigns `animation_data.action_slot` |
| Most random people wear only shoes | MPFB keyword slots don't match MakeHuman system outfit names (`*suit*`); full-body slot chance is 25% | `people.default_spec` forces the full-body slot |
| Every clip starts with a T-pose snap | cgspeed CMU BVH files add a T-pose as frame 1 | `load_clip` skips the first sampled frames |
| Loading a clip takes minutes once a crowd exists | `frame_set` re-evaluates every character in the scene | sample in a throwaway scene through its own depsgraph |
| `view_layer.depsgraph` is `None` | a new scene's depsgraph exists only after the first evaluation | `scene.frame_set(1)` before reading it |
| BVH importer fails with `key "Hips" not found` under `temp_override(scene=...)` | the importer switches modes on the window's active object | import in the active scene, then move the armature |
| Walkers walk in random directions | the performer's heading in the capture room is preserved | `face_forward`: yaw-align to the rig's front at the clip start |
| Pose snaps at every loop | looping the whole clip joins dissimilar poses; even the best-matching span pops (the haul crews: 14–16 cm hips jump, 13.6° forearm, every 2.9 s) | `find_cycle` (whole body + velocity) then `seamless` eases the end into the start; Mixamo ranges: `crossfade_loop`; `agents.STATS[role]["seam"]` |
| Cached people keep old motion after an engine fix | the library file name only had the project's version | `agents.MOTION_VERSION` is part of the cache name: bump it when baking changes |
| Scatter layer renders nothing | OpenScatter samples the **Emitter** input; "Surface Object" only with "Use Custom Surface" | `scatter.layer` sets both |
| Scatter makes frames 10× slower | Poly Haven scans are 5k–100k faces; 1,900 stones ≈ 38 M polygons | `model_collection(max_polys=…)` + `cull_distance` |
| OpenScatter options set the wrong input | several inputs share a name (three "Seed") | keys are `"Panel/Name"`; `socket_ids()` lists them |
| `rife-ncnn-vulkan` segfaults | the 20221029 build crashes on symlinked input files | `reelpost.py` hard-links or copies |
| Upscaled frames look painted | Real-ESRGAN `animevideov3` is tuned for anime | Lanczos + unsharp instead |
| Haze turns the sky grey | mist pass is 1.0 on the sky | transparent film + Environment pass, haze only under the alpha |
| BlenderKit prints `'WindowManager' object has no attribute 'blenderkitUI'` headless | its UI handlers run in background mode | harmless; use `--no-blenderkit` for headless-only machines |
| Character feet float or sink on rolling ground | people are placed at z=0 | `crowd.populate(..., ground=obj)` raycasts the start height |
| A saved crowd .blend is ~340 MB | MPFB meshes + textures per person | save only what you need; use `subdiv=False` for background people |
| The final video stutters about every 0.5 s although the 3D render is smooth | the realism pass picked the nearest rendered frame at exactly 16 fps: steps of 1 or 2 frames, and a repeated frame every 8 on an every-2nd render (measured 2026-12-05: speed-jerk p95 0.05 in the render, 0.9 after the pass) | `realism.timeline` uses a uniform grid of rendered frames (30 fps → every 2nd = 15 fps); `tests/test_retime.py` |
| RIFE in-betweens are not on the half steps | `rife-ncnn-vulkan -n n` maps output i to input i·N/n: `-n 2N−1` drifts, an arbitrary count gives an uneven cadence | `post/retime.py`: only n = M·N |
| The motion blur pumps between neighbouring frames | `camera.limit_motion_blur` keyed 0.13 next to 0.5 | `camera.smooth_shutter` eases over 8 frames; sceneqa `shutter_pumping` |
| A crowd frame spends a third of its time before the GPU starts | Cycles motion blur re-evaluates the scene at the shutter's open and close times | gpu_guide/gpu_preview blur in post (`camera.motion_blur_mode`, `post/retime.py`) |
| Projections, tracks or smear checks 1.5x off with a camera left at sensor fit AUTO in a vertical frame | AUTO fits `sensor_width` to the frame's larger side; four modules used `sensor_height` | `camera.sensor_span` everywhere |
| People's limbs wobble or morph in the realism pass | DWPose estimated the pose from our render, per frame (jitter, small or occluded people lost) | `passes.write_pose` + workflow `depth_rigpose` (automatic for `depth_pose`) |
| A kilt flicks 20–48° in one frame on heavy bodies | the collision push moved the cloth out of a thigh within a frame | `bake_skirt`: push/smooth rounds; `agents.STATS[role]["seam"]` |
| Fingers twitch on CMU roles | the CMU finger channels are noise | `apply_clip(relax_fingers=True)` |
| Garment QA flags far people's skirts as drifting | LOD copies kept the full mesh's anchor vertex indices | `lod_collection` drops `wk_anchor_idx` (the check uses the decimated `ag_hem` attribute) |
| People QA flags rope hands on a crew that stands braced before it walks | the check took visibility once (static flag): it measured the hidden walkers | `peopleqa` keeps people with keyed visibility and skips them on frames where they are hidden |
| Boxes from the Egypt kit render with odd bump / backface shading | `_base.add_box` wound every face inward | fixed winding; the asset stage reverses inside-out solids and QA flags `inverted` |
| A rope folds into a flat crease where it turns up or down | `_rope_bm` built each ring frame from tangent × up, which jumps when the path turns vertical | parallel-transport frames + rounded corners (`_round_corners`) |
| A shot shows an object nobody reviewed | objects were built inline in shot code | the asset stage (`worldkit.modeling`, `job.py --assets`, `assets.lock.json`) |
| A shot's people change between runs with the same seeds | the agent library listed its agents in build order when built in the run, alphabetically (b10 before b2) when loaded from its file | `agents._order` sorts both the same way |
| Clay jars, pounders and reed read as plastic although bumped | one constant base colour (bump alone does not vary the colour) | scanned clay / dolerite (`materials.jar_clay`, `dolerite`), `_base.mat_varied`; asset QA `uniform_albedo` per piece |
| Fracture pieces are thin shells; chipped stone blocks keep holes | `bmesh.ops.holes_fill` fills nothing in Blender 4.5 | `prims.fill_holes` (edgeloop_fill, then contextual_create); test_prims forbids holes_fill elsewhere |
| A laptop offline for hours bills a cloud run up to the moment it reconnects | the guard set the end to "now" when it found the machine gone | `cloud.conclude` ends at the machine's last heartbeat |
