# Human motion, smoothness and GPU use: audit and fixes (2026-12-05)

Measured on the pyramid reel (final run of 2026-12-04, RTX 4090 on Vast) and on the engine's code. Every fix is
generic (engine), with a test or a QA guard; the pyramid only changed content settings.

## 1. What was measured

### Smoothness (optical flow on the frames, speed-jerk = how unevenly things move frame to frame)
| Stage | jerk p95 | spikes per shot |
|---|---|---|
| 3D render (A, D, F) | 0.03–0.10 | 0–1 |
| after the realism pass at 16 fps | ~0.9 | 11–33 |
| final reel (every shot) | 0.6–0.8 | 9–21, with a strong 0.2–0.25 s rhythm |

Causes, in order:
1. `realism.timeline` picked the **nearest rendered frame at exactly 16 fps**: steps of 1 or 2 frames, and on an
   every-2nd render one repeated frame in 8 (a stall every 0.5 s).
2. `rife-ncnn-vulkan -n n` maps output i to input i·N/n: the realism pass asked for an arbitrary count (uneven
   in-betweens) and reelpost for `2N−1` (in-betweens drift off their half steps).
3. The operator's shutter was keyed per frame: 0.13 next to 0.5 on 66 frames of E (pumping blur).

### GPU (shot E, 27 s a frame, 0.94 s of it on the GPU; same pattern on every crowd shot)
| Cost per frame | Seconds | Cause |
|---|---|---|
| "Initializing" + extra mesh update | ~10 | Cycles motion blur re-evaluates the scene at shutter open/close |
| object sync + depsgraph | ~8 | 494 distinct deforming agents (body, head, kilt), 9.45 M vertices: sync grows ~2.4 s per million |
| geometry re-pack + 2,925 BVH rebuilds | ~5.5 | deformation blur on by default: static houses, terrain tiles, frozen scatter rebuilt every frame |
| one worker per card | — | nvidia-smi read the lone render at 22 GB on a card using 11 GB (`gpuplan.worker_mb` only fixed 2+ processes) |

### Human motion
1. Loop-seam pops every lap: haul crews' hips 14–16 cm and a forearm 13.6°; the Mixamo rope pull held a frame then
   snapped 20.7°.
2. 120 fps captures decimated to 30 fps without filtering; the root plant switched feet abruptly.
3. Twins: far pools of 2–8 distinct agents (61 porters from 5 agents in C).
4. Shot D's crew walked in place for 2 s before its sledge moved.
5. The realism pass redraws people at 0.6–0.7 strength guided by depth only (or DWPose guessed from the render).
6. No QA measured motion (seams, slide).

## 2. Fixed (engine commits on gpu-engine / main)
| Commit | Fix | Guard |
|---|---|---|
| 7657ef3 | realism frames on a **uniform grid** of the rendered ones (30 fps → every 2nd = 15 fps); `post/retime.py`: exact RIFE steps (`-n M·N`), **synthetic shutter** from RIFE sub-frames after any AI pass; Cycles motion blur off for gpu_guide/gpu_preview (`camera.motion_blur_mode`), `scene.json` motion_blur/shutter/shutter_curve; `camera.smooth_shutter` eases the operator's shutter | `tests/test_retime.py`, sceneqa `shutter_pumping` |
| f00ae25 | a lone render reading more than its card uses is inflated too: second worker allowed | `test_worker_memory_of_a_lone_render_reading_twice_the_card` |
| fa93821 | `gpu.static_deform_off`: deformation blur only where geometry can change (`gpu.deforms_over_time`) | REPORT.md "Geometry BVHs rebuilt per frame"; Blender test |
| b6f07ec | filtered capture-rate sampling; `find_cycle` on 20 bones + hips height + velocity; `seamless` eased seam; `crossfade_loop` for Mixamo; soft foot plant; `agents.MOTION_VERSION` in the library name | `mocap.loop_seam` per role (`STATS[role]["seam"]`, warning > 3×); Blender test ≤ 1.5× |
| 404d519 | `agents.apply_lod`: people small on screen skin decimated meshes (same rig): full ≥ 220 px, 25 % ≥ 70 px, else 8 %; far pools 24 / 8 | Blender test: tiers, < 15 % vertices, follows the rig within 6 cm |
| 1b9d575 | `passes.write_pose` exact skeletons → realism `depth_rigpose` (automatic for `depth_pose`); `camera.sensor_span` (AUTO sensor fit was 1.5× off in four modules) | Blender test: within 3 px of the evaluated rig; realism test |
| 544f4b2 | `person(idle=...)`: the same body braced/idle outside its walking frames; rope hands follow whoever shows | Blender test |
| 048992f | motion m3: CMU fingers relaxed, kilt push/smooth rounds; LOD garments drop index anchors; people QA honours keyed visibility | seam guard (no warnings on the pyramid library), Blender test |

Seams after the fix (seam step ÷ the bone's usual step): haul walk 0.72, walk 0.78, Mixamo rope 1.28 (1.4°).
Walker foot slide ≤ 2.2 cm per step.

The seam guard then caught two older faults on its first real library build (fixed, library version m3): CMU
finger noise (the `push` role: 119° finger pop, now 1.25×) and kilt kicks from the collision push (a heavy body:
40.4° at the seam and 48.5° mid-loop; now 21.9° at the seam, 1.96×, and 33° mid-loop on that one body: better
cloth for heavy bodies is still open).

Pyramid shot D built on the laptop with all of it (gpu_guide, 2k textures): motion blur "post", shutter eased on
13 frames, LOD 116 people (12 of them the crew's braced twins) → 22 full / 5 mid / 89 far, deforming vertices
1.69 M → 0.50 M, 5,477 skeletons over 330 frames, build ~11 min (library rebuild included), peak RAM 2.6 GB, no
seam warnings, people QA as in the old run. Realism dry run on its data: 165 model frames at 15 fps (the old rule:
175 with 10 repeats), workflow depth_rigpose, skeletons drawn at ~0.3 s a frame and landing on the rendered people.

Pyramid (engineering-reels): crews braced on the rope (`pullheavy`) until the sledge moves; A, Q, G realism on
`depth_pose` (our skeletons); rope-team pools 6/2 → 12/6. The agent library rebuilds once (`_m2`).

## 3. Expected on the next GPU run (to measure, not yet measured)
- E: motion blur off (−~10 s), LOD (deforming vertices 9.45 M → about 1–2 M, −~5 s), no static rebuilds (−~4 s):
  roughly 5–8 s a frame instead of 27, and 2 workers per 4090 where VRAM allows.
- Final cadence: jerk p95 ≤ 0.15 (the script used here: optical-flow speed per frame, second difference over level).
- Check REPORT.md: "Geometry BVHs rebuilt per frame" ≈ the deforming geometry count, not 2,925.

## 4. Still open (and why)
| Item | Why not now |
|---|---|
| Haulers walk backward (CMU 81_08 "drag") | a creative choice of motion: needs a forward shoulder-rope haul (compose `aim` "shoulder" on a heavy walk, or the user's own capture `haul_lead`) and a visual check on the GPU preview |
| Straight constant-speed walker tracks, no turns/accelerations | `crowdsim.simulate` exists; per-instance speed changes need per-instance playback (retimed copies or a pose cache); next after the GPU numbers |
| Foot IK on slopes, hands IK on ropes | `locomotion.ground_feet` / `hand_ik` need per-instance rigs (hero tier, `characters`), not shared library rigs |
| Breathing, look-at, blinks (`people_layers`) | unused by the library; hero tier work |
| Pose-cache instancing (any phase per instance) | full-resolution pose caches cost more VRAM than they save; LOD first, revisit for the far tier |
| Camera PCHIP is C1 (acceleration jumps at keys) | minor next to the above |
| Kilts of heavy bodies still kick up to 33° once a lap | the spring cloth swings 46 cm on them; needs a better cloth model (or a looser kilt) for those bodies |
| Realism chunk joins (8-frame cross-fades) | the chunks already continue from the previous frames; measure after the cadence fix |
