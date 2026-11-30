---
name: populated-worlds
description: Build rich, lived-in Blender worlds headless with blender-worldkit — crowds of distinct dressed people animated with real motion capture, scattered vegetation/rocks/debris, Poly Haven props, ground and sky — and render them fast on a laptop CPU or at full quality on a GPU, finished into 9:16 reels. Use for any shot that needs people, life, density or variety.
---

# Populated worlds (blender-worldkit)

Copy this file to `<your project>/.claude/skills/populated-worlds/SKILL.md` and set `WORLDKIT` below to where you cloned the repo. Full docs: `docs/` in the repo.

```python
import sys; sys.path.insert(0, WORLDKIT)          # e.g. "/home/me/blender-worldkit"
from worldkit import crowd, finish, polyhaven as ph, scatter
rocks = ph.model_collection(["boulder_01", "namaqualand_boulder_02"], "src_rocks", max_polys=6000)
scatter.layer("rocks", ground, rocks, density=0.05, min_distance=3, scale=(0.5, 1.4), avoid=path_mesh, cull_distance=200)
C = {"walk": crowd.Clip("08_01"), "lift": crowd.Clip("26_10", root_motion=False)}
crowd.populate([(x, y, yaw_deg, "walk"), ...], C, frame_end=240, seed=4, ground=ground)
finish.render_preset(scene, "final")     # CPU laptop; "gpu_final" on a GPU (Cycles OPTIX/CUDA/HIP)
finish.handheld(cam, "INVESTIGATION", 0.45)
finish.look(scene, haze=0.35, bloom=0.3, dispersion=0.012)
```

Then `python3 $WORLDKIT/post/reelpost.py OUT/frames OUT/clip.mp4 --step 2` (CPU presets render every 2nd frame; use `--step 1` for GPU presets).

| Module | What it gives |
|---|---|
| `people` | random, dressed, rigged humans (MPFB + MakeHuman CC0 packs, `cmu_mb` rig) |
| `mocap` | CMU BVH → MPFB retargeting, baked; `find_cycle` seamless loops |
| `crowd` | many people, random phase/speed, ground snapping |
| `scatter` | OpenScatter layers from scripts; any option via `raw={"Panel/Name": value}` |
| `polyhaven` | cached CC0 models / HDRIs / PBR materials, `max_polys` decimation |
| `finish` | CPU + GPU presets, `enable_gpu`, Camera Shakify handheld, haze/bloom/lens look |
| `post/reelpost.py` | RIFE in-betweens, upscale, grade, vignette, grain, mp4 |
| `examples/yard.py` | 11-person test yard; `before` / `after` / `preview` modes |

## Rules learned the hard way

- **yaw_deg is the heading**: yaw 0 walks to −Y, 90 to +X; walks ≈ 1.4 m/s.
- **Loops use the clip's best cycle**, non-loop clips hold their last pose. CMU files start with an added T-pose (dropped).
- **Clothes** are modern MakeHuman outfits; period shots need other garments. People look CG up close: keep them mid-distance and backlit.
- **Scatter cost = instances × polygons.** Always `max_polys` (grass 1200, stones 400, boulders 6000) and `cull_distance` (~25 m for small things): preview 22 s → 6 s per frame.
- Walkers keep their start height: gentle ground for paths.
- ~5 s and lots of RAM per person; `subdiv=False` except heroes. A saved 11-person .blend ≈ 340 MB.
- Measured CPU pipeline (i5-1345U laptop): 546 s → 12.8 s per final frame; 1-minute reel ≈ 5 h render + 35 min post. GPU timings in `docs/gpu.md` are estimates until benchmarked.
- The finish removes the "game" sheen but doesn't save a weak composition: light first (low sun behind the subject, physical sky), fill the 9:16 frame with depth layers, make something change in every shot, review one still per shot before rendering the sequence.

## Clip library

`data/mocap/cmu` (setup.sh fetches 14 starter clips; `index.txt` lists 2,500+): walks 07_01, 08_01, 16_15, 02_01, heavy walk 17_08, bend+lift 26_10, scoop 02_06, sweep 13_23, pull 18_03, conversation pair 18_08 / 19_08 (place facing each other), traffic/point 13_27, sit 13_04, chores 15_04. More: `https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/<SSS>/<SS_TT>.bvh` (never clone the 1 GB repo). Or `scripts/setup.sh --clips "07_01 …"`.
