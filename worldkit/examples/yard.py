"""worldkit test scene: a populated outdoor work yard (not a reel shot).

    blender -b --python worldkit/examples/yard.py -- OUT_DIR MODE [START END]
    scripts/render_scene.sh worldkit/examples/yard.py --quality gpu_final [-- --crowd 300 --haze]

The second form uses the generic build-once / N-jobs pipeline (worldkit/render.py): build()
below. --crowd N adds N instanced background people (crowd.agents + crowd.instance), --haze a
path-traced haze volume (volumes.haze_box): both exercise the GPU-scale paths.

MODE:
  gpu     Cycles on the GPU: finish.render_preset("gpu_final") (1080x1920, every frame), same look;
          run post/reelpost.py with --step 1
  before  the first smoke test settings: Eevee defaults, 1280x720, every frame, no finish
  after   CPU pipeline: finish.render_preset("final") (720x1280, every 2nd frame, tuned Eevee),
          scatter camera culling, handheld camera, haze + bloom + dispersion;
          then run post/reelpost.py on OUT_DIR/frames
  preview same as after at 360x640 / 8 samples
Proves Poly Haven + OpenScatter + MPFB crowd + CMU mocap + finishing work together.
"""
import json
import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from worldkit import crowd, finish, polyhaven as ph, scatter, volumes  # noqa: E402


def build_world(frame_end=120, cull=False, vertical=False, crowd_n=0, haze=False):
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 24
    sc.frame_start, sc.frame_end = 1, frame_end

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=120, y_subdivisions=120, size=40)
    ground = bpy.context.object
    ground.name = "Ground"
    tex = bpy.data.textures.new("roll", "CLOUDS")
    tex.noise_scale = 6
    d = ground.modifiers.new("roll", "DISPLACE")
    d.texture, d.strength = tex, 0.6
    bpy.ops.object.modifier_apply(modifier="roll")
    bpy.ops.object.shade_smooth()
    ground.data.materials.append(ph.material("brown_mud_dry", scale=12))
    ph.world_hdri("drackenstein_quarry_puresky", strength=1.0, rotation_z=math.radians(40))

    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    if vertical:   # 9:16: closer, lower, people fill the frame
        cam.data.lens = 28
        cam.location = (5.0, -8.0, 1.6)
        cam.rotation_euler = (math.radians(84), 0, math.radians(30))
    else:
        cam.data.lens = 35
        cam.location = (8.5, -10.5, 2.4)
        cam.rotation_euler = (math.radians(81), 0, math.radians(40))

    path = bpy.data.objects.new("PathZone", bpy.data.meshes.new("PathZone"))
    sc.collection.objects.link(path)
    path.data.from_pydata([(-20, -1.6, 0), (20, -1.6, 0), (20, 1.6, 0), (-20, 1.6, 0)], [], [(0, 1, 2, 3)])
    path.hide_render = True
    print("STAGE scatter sources", round(time.time() - t0, 1), "s", flush=True)
    lod = dict(max_polys=1200) if cull else {}
    grass = ph.model_collection(["grass_medium_01", "grass_medium_02"], "src_grass", **lod)
    stones = ph.model_collection(["namaqualand_stones_01", "stone_01"], "src_stones",
                                 **({"max_polys": 400} if cull else {}))
    boulders = ph.model_collection(["boulder_01", "namaqualand_boulder_02"], "src_boulders",
                                   **({"max_polys": 6000} if cull else {}))
    near = 25 if cull else None   # beyond ~25 m the ground texture carries the detail
    scatter.layer("grass", ground, grass, density=3.0, min_distance=0.25, seed=1, scale=(0.6, 1.3),
                  avoid=path, avoid_distance=0.6, cull_distance=near,
                  raw={"Noise Mask/Enable Noise Mask": True})
    scatter.layer("stones", ground, stones, density=1.2, seed=2, scale=(0.4, 1.0), avoid=path,
                  avoid_distance=0.2, cull_distance=near)
    scatter.layer("boulders", ground, boulders, density=0.02, min_distance=4, seed=3, scale=(0.5, 1.4),
                  avoid=path, avoid_distance=3, cull_distance=200 if cull else None)

    print("STAGE props", round(time.time() - t0, 1), "s", flush=True)
    props = bpy.data.collections.new("Props")
    sc.collection.children.link(props)
    for aid, loc, rz in [("wooden_crate_01", (3.2, 2.6, 0), 20), ("wooden_crate_02", (3.9, 3.1, 0), -10),
                         ("wooden_barrels_01", (-3.5, 2.8, 0), 0), ("dead_tree_trunk", (-6, 5, 0), 70),
                         ("tool_cart", (1.5, 3.4, 0), 100)]:
        for o in ph.model(aid, collection=props):
            if o.parent is None:
                o.location, o.rotation_euler.z = loc, math.radians(rz)

    print("STAGE crowd (11 people, ~5 s each)", round(time.time() - t0, 1), "s", flush=True)
    C = {"walk": crowd.Clip("07_01"), "walk2": crowd.Clip("08_01"), "heavy": crowd.Clip("17_08"),
         "lift": crowd.Clip("26_10", root_motion=False), "scoop": crowd.Clip("02_06", root_motion=False),
         "sweep": crowd.Clip("13_23", root_motion=False), "talkA": crowd.Clip("18_08", root_motion=False),
         "talkB": crowd.Clip("19_08", root_motion=False), "point": crowd.Clip("13_27", root_motion=False)}
    # yaw is the heading: 90 walks to +X, 270 to -X
    placements = [(-9, -0.6, 90, "walk"), (-12, 0.7, 90, "walk2"), (-5, 0.2, 90, "heavy"),
                  (8, 0.5, 270, "walk"), (11, -0.4, 270, "walk2"),
                  (3.0, 3.6, 200, "lift"), (2.3, 2.2, 160, "scoop"), (-2.0, 3.5, 30, "sweep"),
                  (-4.5, -3.2, 0, "talkA"), (-4.5, -4.4, 180, "talkB"), (0.5, -3.0, 210, "point")]
    crowd.populate(placements, C, frame_end=frame_end, seed=7, ground=ground)
    if crowd_n:   # background crowd: instanced agents on a ring 14-19 m out
        import random
        print(f"STAGE instanced crowd ({crowd_n} people from a 3x2x3 agent library)", round(time.time() - t0, 1), "s", flush=True)
        lib = crowd.agents({"walk": C["walk"], "lift": C["lift"]}, n_bodies=3, phases=3,
                           frame_end=frame_end, seed=11)
        rng = random.Random(5)
        ring = []
        for _ in range(crowd_n):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(14, 19)
            ring.append((r * math.cos(a), r * math.sin(a), math.degrees(a) + 90 + rng.uniform(-20, 20),
                         rng.choice(("walk", "lift", "lift"))))
        crowd.instance(ring, lib, seed=6, ground=ground)
    if haze:
        volumes.haze_box("yard_haze", (-20, 20, -20, 20, 0, 12), density=0.02, falloff_height=4)

    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sc.collection.objects.link(sun)
    sun.data.energy, sun.data.angle = 4.0, math.radians(1.5)
    sun.rotation_euler = (math.radians(55), 0, math.radians(-35))
    print("BUILD", round(time.time() - t0, 1), "s")
    return sc, cam


def build(quality, args):
    """worldkit/render.py contract: build + finish for `quality`, return the scene."""
    crowd_n = int(args[args.index("--crowd") + 1]) if "--crowd" in args else 0
    end = int(args[args.index("--end") + 1]) if "--end" in args else 48
    sc, cam = build_world(frame_end=max(end, 120), cull=True, vertical=True, crowd_n=crowd_n, haze="--haze" in args)
    sc.frame_start, sc.frame_end = 1, end
    finish.render_preset(sc, quality)
    finish.handheld(cam, "INVESTIGATION", influence=0.45)
    finish.look(sc, haze=0.35, haze_color=(0.80, 0.76, 0.70), haze_start=4, haze_depth=60,
                bloom=0.3, dispersion=0.012)
    return sc


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    out, mode = args[0], args[1]
    start, end = (int(args[2]), int(args[3])) if len(args) > 3 else (1, 48)
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    after = mode in ("after", "preview", "gpu")
    sc, cam = build_world(frame_end=max(end, 120), cull=after, vertical=after)
    if after:
        finish.render_preset(sc, {"after": "final", "preview": "preview", "gpu": "gpu_final"}[mode])
        finish.handheld(cam, "INVESTIGATION", influence=0.45)
        finish.look(sc, haze=0.35, haze_color=(0.80, 0.76, 0.70), haze_start=4, haze_depth=60,
                    bloom=0.3, dispersion=0.012)
        if os.environ.get("WORLDKIT_DEPTH") == "1":   # control video for the AI realism pass
            finish.export_depth(sc, os.path.join(out, "depth"), near=0.5, far=25)
    else:
        sc.render.engine = "BLENDER_EEVEE_NEXT"
        sc.render.resolution_x, sc.render.resolution_y = 1280, 720
        sc.view_settings.view_transform = "AgX"
        sc.frame_step = 1
    times = []
    for f in range(start, end + 1, sc.frame_step):
        t = time.time()
        sc.frame_set(f)
        sc.render.filepath = os.path.join(out, "frames", f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        times.append(time.time() - t)
        print(f"FRAME {f} {times[-1]:.1f}s", flush=True)
    stats = {"mode": mode, "frames": len(times), "avg_s": sum(times) / len(times),
             "res": [sc.render.resolution_x, sc.render.resolution_y], "step": sc.frame_step}
    # parallel workers (scripts/run_all.sh --jobs) each write their own stats file
    with open(os.environ.get("WORLDKIT_STATS") or os.path.join(out, "stats.json"), "w") as fh:
        json.dump(stats, fh)
    print("STATS", stats)


if __name__ == "__main__":
    main()
