"""Interiors and paper in Blender: the corridor frame, wall runs, shelf boards and book filling, galleries and
ceilings (closed meshes), gravity-off lifts that loop, and the paper crane's keys. Skipped without Blender."""
import math
import os

from test_blender_motion import run_blender


def test_segment_frame_place_and_wall_run(tmp_path):
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, prims
        out = {}
        for radius in (15.3, None):
            room = I.Segment(12.0, 4.4, 5.5, radius=radius, centre=0.3, origin=(1, 2, 0), heading=0.4)
            p0, yaw0 = room.frame(0.0, 0.0, 0.0)
            p1, _ = room.frame(0.01, 0.0, 0.0)
            py, _ = room.frame(0.0, 1.0, 0.0)
            fwd = (p1 - p0).normalized()
            right = (py - p0).normalized()
            box = prims.cube("unit", 1.0)
            room.place(box, 0.0, 0.0, 0.0, face="+y", front="-y")
            bpy.context.view_layer.update()
            front = box.matrix_world.to_3x3() @ Vector((0, -1, 0))
            units = I.wall_run(room, "+y", lambda i: prims.cube(f"case{i}", 1.0), width=1.37, depth=0.58)
            bpy.context.view_layer.update()
            # neighbours never overlap: their footprints' centres are at least one width apart
            cs = [u.matrix_world.translation for u in units]
            gaps = [(a - b).length for a, b in zip(cs[:-1], cs[1:])]
            fronts = [(u.matrix_world.to_3x3() @ Vector((0, -1, 0))).dot((room.frame(room._s_of(u.matrix_world.translation), 0, 0)[0] -
                       u.matrix_world.translation).normalized()) for u in units]
            out[str(radius)] = {"yaw_fwd": [math.cos(yaw0) - fwd.x, math.sin(yaw0) - fwd.y],
                                "front_dot_right": front.dot(right), "n": len(units), "min_gap": min(gaps),
                                "facing_room": min(fronts)}
        air = I.Segment(12.0, 4.4, 5.5, radius=15.3).air()
        import bmesh
        bm = bmesh.new(); bm.from_mesh(air.data)
        out["air"] = [sum(1 for e in bm.edges if not e.is_manifold), bm.calc_volume(signed=True)]
        RESULT = out
    """)
    for key in ("15.3", "None"):
        r = res[key]
        assert abs(r["yaw_fwd"][0]) < 1e-3 and abs(r["yaw_fwd"][1]) < 1e-3, r
        assert r["front_dot_right"] > 0.99, r                 # face="+y" turns the -y front to +y
        assert r["n"] >= 7 and r["min_gap"] >= 1.37 - 1e-3, r
        assert r["facing_room"] > 0.99, r                      # fronts toward the corridor axis
    assert res["air"][0] == 0 and res["air"][1] > 12.0 * 4.0 * 5.0


def test_books_fill_real_shelf_boards_and_lift_loops(tmp_path):
    from worldkit import config
    if not os.path.isdir(os.path.join(config.POLYHAVEN, "wooden_bookshelf_worn")):
        import pytest
        pytest.skip("wooden_bookshelf_worn not in the Poly Haven cache")
    res = run_blender(tmp_path, """
        import random
        from mathutils import Vector
        from worldkit import interiors as I, loops, polyhaven as ph
        sh = ph.place("wooden_bookshelf_worn", (0, 0, 0))
        boards = I.shelf_boards(sh.data)
        books = I.fill_shelf(sh, I.book_variants(24, seed=2), random.Random(3))
        bpy.context.view_layer.update()
        xs = [v.co.x for v in sh.data.vertices]
        bad = []
        for b in books:
            cs = [b.matrix_world @ Vector(c) for c in b.bound_box]
            z0 = min(c.z for c in cs); x0 = min(c.x for c in cs); x1 = max(c.x for c in cs)
            zb = max((z for z, _ in boards if z <= z0 + 0.01), default=None)
            if zb is None or z0 < zb - 0.006 or x0 < min(xs) or x1 > max(xs):
                bad.append((b.name, round(z0, 3), zb, round(x0, 3), round(x1, 3)))
            top = max(c.z for c in cs)
            clear = dict(boards).get(zb, 0)
            if zb is not None and top > zb + clear + 0.005:
                bad.append((b.name, "too tall", round(top, 3), zb, clear))
        N = 240
        sc = bpy.context.scene
        lifted = I.lift(books, N, loops.window(0.0, 0.6), start=0, seed=1, share=0.5)
        sc.frame_set(0); up = [b.matrix_world.translation.z for b in lifted]
        sc.frame_set(120); rest = [b.matrix_world.translation.z for b in lifted]
        loops.mark(sc, N, start=0)
        RESULT = {"boards": boards, "n": len(books), "bad": bad[:10], "nbad": len(bad),
                  "lift": sum(u - r for u, r in zip(up, rest)) / max(1, len(up)), "nl": len(lifted),
                  "check": [list(map(str, r)) for r in loops.check(sc)][:5],
                  "spines": sum(1 for b in books if (b.matrix_world.to_3x3() @ Vector((0, -1, 0))).y < -0.5)}
    """)
    assert len(res["boards"]) >= 5, res["boards"]
    assert res["n"] > 80, res["n"]
    assert res["nbad"] == 0, res["bad"]
    assert res["spines"] > 0.9 * res["n"]                         # spines out of the open (-y) side
    assert res["nl"] > 20 and res["lift"] > 0.25
    assert res["check"] == []


def test_lift_slides_out_and_stays_under_the_ceiling(tmp_path):
    """Books on a high shelf: lifted, they leave the shelf's front first and stop under the ceiling (the library
    review's books rose straight up through the boards and piled into the ceiling, 2026-12-06)."""
    res = run_blender(tmp_path, """
        from mathutils import Vector
        from worldkit import interiors as I, loops, prims
        shelf = bpy.data.objects.new("shelf", None); bpy.context.scene.collection.objects.link(shelf)
        shelf.location = (0, 0, 3.2)
        books = []
        for i in range(30):
            b = prims.cube(f"b{i}", 0.05); b.parent = shelf; b.location = (i * 0.06 - 0.9, 0.0, 0.1 + (i % 3) * 0.3)
            books.append(b)
        N = 240
        sc = bpy.context.scene
        sc.frame_set(120); bpy.context.view_layer.update()
        rest = {b.name: b.matrix_world.translation.copy() for b in books}
        I.lift(books, N, loops.window(0.0, 0.6), start=0, seed=4, height=(1.0, 2.5), out=(0.4, 0.9), ceiling=4.5,
               margin=0.3)
        sc.frame_set(0); bpy.context.view_layer.update()
        top = max(b.matrix_world.translation.z for b in books)
        outs = [rest[b.name].y - b.matrix_world.translation.y for b in books]
        loops.mark(sc, N, start=0)
        RESULT = {"top": top, "out": [min(outs), max(outs)], "check": [list(map(str, r)) for r in loops.check(sc)]}
    """)
    assert res["top"] <= 4.5 - 0.3 + 1e-3, res
    assert 0.39 < res["out"][0] and res["out"][1] < 0.91, res     # out of the front (-y), by its own distance
    assert res["check"] == []


def test_gallery_ceiling_cornice_build(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import interiors as I
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3)
        objs = I.gallery(room, "+y", 2.25, 1.05) + I.gallery(room, "-y", 2.25, 1.05)
        objs += [I.coffered_ceiling(room), I.cornice(room, "+y"), I.cornice(room, "-y")]
        bpy.context.view_layer.update()
        # nothing of the gallery reaches the camera's path (y within +-0.6 of the axis, up to 2.2 m)
        from mathutils import Vector
        intr = 0
        for o in objs:
            for v in o.data.vertices:
                w = o.matrix_world @ v.co
                if w.z < 2.1 and abs(w.length - 15.3) < 0.6 and abs(w.z) > 0.0:
                    intr += 1
        RESULT = {"n": len(objs), "faces": [len(o.data.polygons) for o in objs], "in_path": intr,
                  "top": max((o.matrix_world @ v.co).z for o in objs for v in o.data.vertices)}
    """)
    assert res["n"] == 7 and min(res["faces"]) > 10
    assert res["in_path"] == 0
    assert res["top"] <= 5.5 + 1e-3


def test_paper_crane_keys(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import paper, loops
        m = paper.material("page")
        c = paper.crane("crane", 0.26, mat=m)
        keys = c.data.shape_keys.key_blocks
        sheet = [k.co.copy() for k in keys["sheet"].data]
        base = [v.co.copy() for v in c.data.vertices]
        span = max(v.x for v in base) - min(v.x for v in base)
        zs = max(abs(v.z) for v in sheet)
        side = max(v.x for v in sheet) - min(v.x for v in sheet)
        paper.drive_crane(c, 240, sheet="max(0, cos(p))**60", flap_laps=20, start=0)
        sc = bpy.context.scene
        sc.frame_set(0); s0, f0 = keys["sheet"].value, keys["flap"].value
        sc.frame_set(60); s1 = keys["sheet"].value
        loops.mark(sc, 240, start=0)
        # its silhouette reads as a crane: beak forward-most, tail tip back-most and highest, neck and tail thin
        # blades, wing tips the widest points, raised by the flap key; every crease sharp, facets flat (triangles)
        beak = max(base, key=lambda v: v.y)
        tail = min(base, key=lambda v: v.y)
        tip = max(base, key=lambda v: v.x)
        blades = [abs(v.x) for v in base if abs(v.y) > 0.09]
        flap = keys["flap"].data[[i for i, v in enumerate(base) if v == tip][0]].co
        shape = {"beak_fwd": beak.y > 0.14, "tail_back": tail.y < -0.15, "tail_high": tail.z == max(v.z for v in base),
                 "head_down": beak.z < max(v.z for v in base if v.y > 0.09), "thin": max(blades) < 0.006,
                 "tip_wide": abs(tip.y) < 0.05, "flap_up": flap.z > tip.z + 0.05,
                 "sharp": all(e.use_edge_sharp for e in c.data.edges),
                 "tris": all(len(p.vertices) == 3 for p in c.data.polygons), "folded": bool(c.data.get("wk_folded"))}
        RESULT = {"span": span, "flat": zs, "diag": side, "s0": s0, "f0": f0, "s1": s1, "shape": shape,
                  "check": [list(map(str, r)) for r in loops.check(sc)][:5],
                  "nan": any(v != v for co in base for v in co)}
    """)
    assert 0.22 < res["span"] < 0.3 and res["flat"] < 1e-6 and not res["nan"]
    assert abs(res["diag"] - 0.8 * 0.26 * 2 ** 0.5) < 1e-3        # the square sheet seen corner to corner
    assert res["s0"] > 0.99 and res["f0"] < 1e-3 and res["s1"] < 0.01
    assert all(res["shape"].values()), res["shape"]
    assert res["check"] == []


def test_deepen_keeps_shared_meshes_and_sizes_bevels_per_piece(tmp_path):
    """The asset stage's deepening of a set: a mesh shared by many copies (books, cases) is bevelled once and stays
    shared (the first library build un-shared 2,800 books: 636 s, 2.5 M triangles), and a small piece's bevel
    follows its own size, not the room's (a 3 cm book got a 2.5 cm bevel)."""
    res = run_blender(tmp_path, """
        from worldkit import modeling, prims
        col = bpy.data.collections.new("set"); bpy.context.scene.collection.children.link(col)
        hall = prims.cube("hall", 1.0, collection=col); hall.scale = (10, 10, 5)
        bpy.context.view_layer.update()
        src = prims.cube("book", 1.0, collection=col)
        src.data.transform(__import__("mathutils").Matrix.Diagonal((0.03, 0.2, 0.25, 1)))
        copies = [src]
        for i in range(30):
            o = bpy.data.objects.new(f"book{i}", src.data); col.objects.link(o); o.location = (i * 0.05, 0, 0)
            copies.append(o)
        bpy.context.view_layer.update()
        done = modeling.enhance(col, {"role": "set", "enhance": {"lods": False, "wear": False}})
        meshes = {o.data.name for o in copies}
        xs = sorted(v.co.x for v in copies[0].data.vertices)
        inner = sorted({round(abs(x), 4) for x in xs})
        q = modeling.qa(col, {"role": "set", "plugin": "x"})
        per = sum(len(p.vertices) - 2 for p in copies[0].data.polygons) + sum(len(p.vertices) - 2
                                                                             for p in hall.data.polygons)
        RESULT = {"meshes": len(meshes), "bevelled": done["bevelled"], "verts": len(copies[0].data.vertices),
                  "inner": inner, "qa_tris": q["tris"], "stored": per}
    """)
    assert res["meshes"] == 1, res                         # still one shared mesh
    assert res["verts"] > 8, res                           # and it was bevelled
    assert res["bevelled"] == 2, res                       # the hall and the book mesh: once each
    # the 3 cm book is bevelled by ~2 mm (bevel_min), so it keeps flat faces between x = +-0.013
    assert any(0.012 < x < 0.0145 for x in res["inner"]), res["inner"]
    assert res["qa_tris"] == res["stored"]                  # the budget counts what the GPU stores (once)


def test_stage_leaves_enclosures_and_volumes_alone(tmp_path):
    """A room shell faces in on purpose (the first library build had its shell turned inside out by fix_normals),
    and a haze volume has no colour to judge (it was flagged uniform_albedo)."""
    res = run_blender(tmp_path, """
        from worldkit import interiors as I, modeling, volumes
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3)
        sh = room.shell((None, None, None))
        n0 = [tuple(p.normal) for p in sh.data.polygons][:5]
        fixed = modeling.fix_normals(sh)
        air = volumes.haze_mesh(room.air(), density=0.01)
        RESULT = {"fixed": fixed, "same": n0 == [tuple(p.normal) for p in sh.data.polygons][:5],
                  "volume_exempt": modeling.self_evident(air.data.materials[0])}
    """)
    assert res == {"fixed": False, "same": True, "volume_exempt": True}


def test_camera_inside_means_inside_the_mesh_not_its_box(tmp_path):
    """sceneqa camera_inside: the ring camera stood inside the outer gallery's bounding box (an arc) and was
    flagged; inside a solid it must still be caught."""
    res = run_blender(tmp_path, """
        from mathutils import Vector
        from worldkit import interiors as I, prims, sceneqa
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3)
        gal = I.gallery(room, "+y", 2.25, 1.05, rail=False)[0]
        box = prims.cube("crate", 2.0, location=(0, 50, 1))
        bpy.context.view_layer.update()
        cam_on_path = room.frame(0.0, 0.0, 1.6)[0]
        cs = [gal.matrix_world @ Vector(c) for c in gal.bound_box]
        in_box = all(min(c[i] for c in cs) <= cam_on_path[i] <= max(c[i] for c in cs) for i in range(3))
        RESULT = {"in_box": in_box, "gallery": sceneqa._inside_solid(gal, cam_on_path),
                  "crate": sceneqa._inside_solid(box, Vector((0.2, 50.1, 1.3)))}
    """)
    assert res == {"in_box": True, "gallery": False, "crate": True}, res


def test_review_void_and_vista(tmp_path):
    """A review camera looking out of a room built alone sees the void (the library's grey exit view, 2026-12-06);
    interiors.vista puts a lit stand-in beyond the doorway and the view is full again; haze does not count."""
    res = run_blender(tmp_path, """
        import math
        from worldkit import interiors as I, modeling, prims, volumes
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        room.shell([None, None, None], collection=col)
        volumes.haze_mesh(room.air(collection=col), density=0.01)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); col.objects.link(cam)
        cam.data.lens, cam.data.sensor_fit = 24.0, "VERTICAL"
        p, _ = room.frame(5.0, 0.0, 1.6); q, _ = room.frame(8.0, 0.0, 1.6)
        cam.location = p; cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
        cam["wk_review_cam"] = True
        before = modeling.review_void(col)["cam"]
        objs = I.vista(room, "+s", collection=col)
        after = modeling.review_void(col)["cam"]
        door = prims.arch_portal("door", 2.7, 4.3, 4.4, 5.5, 0.6, collection=col)   # the set's doorway at its end
        room.place_across(door, 6.0 - 0.3)
        p, _ = room.frame(0.0, 0.0, 1.6); q, _ = room.frame(3.0, 0.0, 1.6)   # from the middle: the set, a doorway
        cam.location = p; cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
        mid = modeling.review_void(col)["cam"]
        other = bpy.data.collections.new("other_asset"); bpy.context.scene.collection.children.link(other)
        stray = I.vista(room, "-s", collection=other)            # another set's stand-in built into the same file
        wall = prims.cube("other_wall", 3.0, collection=other)
        wall.location = room.frame(2.0, 0.0, 1.6)[0]            # in front of the camera, but not this set's
        twin = room.shell([None, None, None], collection=other)  # another asset's walls exactly on this set's
        shared = modeling.review_void(col)["cam"]
        hidden_after = [other.hide_viewport, col.hide_viewport]
        RESULT = {"before": before, "after": after, "mid": mid, "shared": shared, "hidden_after": hidden_after,
                  "tags": [bool(o.get("wk_stand_in")) for o in objs]}
    """)
    assert res["before"]["void"] > 0.3, res
    assert res["after"]["void"] < 0.02 and res["after"]["stand_in"] > 0.6, res      # 1 m from the end: all stand-in
    assert res["mid"]["void"] < 0.02 and res["mid"]["stand_in"] < 0.6, res
    assert res["shared"] == res["mid"], res                  # other assets in the file are not this set's view
    assert res["hidden_after"] == [False, False], res         # and are shown again after the check
    assert all(res["tags"])


def test_floor_gloss_and_flat_image(tmp_path):
    res = run_blender(tmp_path, """
        import numpy as np
        from worldkit import modeling, prims
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        out = {}
        for name, rough, tag in (("glass_floor", 0.1, False), ("waxed", 0.4, False), ("wet_street", 0.05, True)):
            bpy.ops.mesh.primitive_plane_add(size=3.0)
            ob = bpy.context.active_object
            for c in list(ob.users_collection): c.objects.unlink(ob)
            col.objects.link(ob)
            m = bpy.data.materials.new(name); m.use_nodes = True
            b = m.node_tree.nodes["Principled BSDF"]
            add = m.node_tree.nodes.new("ShaderNodeMath"); add.operation = "ADD"
            add.inputs[0].default_value, add.inputs[1].default_value = rough / 2, rough / 2
            m.node_tree.links.new(add.outputs[0], b.inputs["Roughness"])
            if tag: m["wk_glossy"] = True
            ob.data.materials.append(m)
        out["gloss"] = [g[0] for g in modeling.floor_gloss(col)]
        for name, arr in (("flat", np.full((64, 36, 4), 0.13, np.float32)),
                          ("room", np.random.default_rng(1).random((64, 36, 4)).astype(np.float32))):
            img = bpy.data.images.new(name, 36, 64); img.pixels.foreach_set(arr.ravel())
            img.filepath_raw = f"{__import__('tempfile').gettempdir()}/wk_{name}.png"
            img.file_format = "PNG"; img.save()
            out[name] = modeling.flat_image(img.filepath_raw)
        out["limit"] = modeling.FLAT_STD
        RESULT = out
    """)
    assert res["gloss"] == ["glass_floor"], res
    assert res["flat"] < res["limit"] < res["room"], res


def test_render_loops_refuse_the_cpu(tmp_path):
    res = run_blender(tmp_path, """
        import os
        from worldkit import gpu
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
        os.environ.pop("WORLDKIT_ALLOW_CPU", None)
        try:
            gpu.assert_on_gpu(sc); refused = False
        except RuntimeError:
            refused = True
        os.environ["WORLDKIT_ALLOW_CPU"] = "1"
        gpu.assert_on_gpu(sc)                                 # on purpose: allowed
        info = gpu.use_gpu(sc)
        RESULT = {"refused": refused, "device": sc.cycles.device, "gpu": bool(info)}
    """)
    assert res["refused"]
    assert res["device"] == ("GPU" if res["gpu"] else "CPU")


def test_neon_ring_panels_cables_and_flicker(tmp_path):
    """worldkit.neon rings (tube + channel + mounts reaching the walls), interiors.panel_wall (slabs off the wall,
    seams in the gaps), interiors.cable_run (sagging between hooks, never through the floor), loops.flicker
    (periodic, between 1 - depth and 1)."""
    res = run_blender(tmp_path, """
        import bmesh
        from mathutils import Vector
        from worldkit import interiors as I, loops, neon
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        halo = neon.ring("halo", radius=1.9, tube=0.045, colour=(1, 0.3, 0.7), mount=0.22)
        room.place_across(halo, 0.0)
        halo.location.z = 2.3
        bpy.context.view_layer.update()
        ys = [halo.matrix_world @ v.co for v in halo.data.vertices]
        reach = max((p - halo.matrix_world.translation).length for p in ys)
        e = neon.pulse(halo.data.materials[0], 240, 3, flash=("1", 50, 40, 0.9), start=0)
        fc = halo.data.materials[0].node_tree.animation_data.drivers[0]
        vals = [loops._driver_value(fc, f) for f in range(0, 241, 5)]
        panels, seams = I.panel_wall(room, "+y", 0.3, 4.8, mat=None, seam_mat=neon.material("seam", (0.2, 0.9, 1)))
        wy = room.wall_y("+y")
        radial = [(Vector((v.co.x, v.co.y, 0)).length - 15.3) for v in panels.data.vertices]
        cab = I.cable_run(room, "-y", 4.9, sag=0.2)
        cz = [v.co.z for v in cab.data.vertices]
        bm = bmesh.new(); bm.from_mesh(panels.data)
        vol = bm.calc_volume(signed=True); bm.free()
        fl = loops.flicker(seed=3, depth=0.8)
        import math
        fv = [eval(loops.loop_expr(fl, 240, 0), {"sin": math.sin, "max": max, "min": min, "frame": f})
              for f in range(0, 241)]
        RESULT = {"reach": reach, "mats": [m.name for m in halo.data.materials], "vals": vals,
                  "radial": [min(radial), max(radial)], "seams": len(seams.data.polygons), "vol": vol,
                  "cable_z": [min(cz), max(cz)], "flicker": [min(fv), max(fv), fv[0] - fv[-1]]}
    """)
    assert 2.15 < res["reach"] < 2.25, res["reach"]              # mounts end at the 2.2 m walls
    assert len(res["mats"]) == 2
    assert abs(res["vals"][0] - res["vals"][-1]) < 1e-4 and max(res["vals"]) > 10      # loops, pulses
    assert 2.2 - 0.045 < res["radial"][0] and res["radial"][1] <= 2.2 + 1e-4       # proud of the outer wall only
    assert res["seams"] > 50 and res["vol"] > 0
    assert 4.9 - 0.2 * 1.3 * 1.5 - 0.1 < res["cable_z"][0] and res["cable_z"][1] < 4.95
    assert 0.2 - 1e-6 <= res["flicker"][0] < 0.9 and res["flicker"][1] == 1.0 and abs(res["flicker"][2]) < 1e-9


def test_glow_lights_a_models_emissive_glass(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import interiors as I, loops, prims
        a = prims.cube("lamp_a", 0.3); b = prims.cube("lamp_b", 0.3)
        b.data = a.data                                       # one shared mesh, like polyhaven.place copies
        glass = bpy.data.materials.new("glass"); glass.use_nodes = True
        tex = glass.node_tree.nodes.new("ShaderNodeTexNoise")
        bsdf = glass.node_tree.nodes["Principled BSDF"]
        glass.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        body = bpy.data.materials.new("body"); body.use_nodes = True
        a.data.materials.append(glass); a.data.materials.append(body)
        lit_a = I.glow(a, 6.0)
        lit_b = I.glow(b, 6.0, N=240, expr=loops.flicker(seed=1), start=0, own=True)
        c = prims.cube("lamp_c", 0.3)
        bulb = bpy.data.materials.new("Fixture_bulb"); bulb.use_nodes = True
        c.data.materials.append(bulb)
        lit_c = I.glow(c, 4.0, match=("bulb",), temperature=2500)
        bb = bulb.node_tree.nodes["Principled BSDF"]
        RESULT = {"a": [m.name for m in lit_a], "b_own": lit_b[0] is not glass,
                  "shared_strength": glass.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value,
                  "b_driven": bool(lit_b[0].node_tree.animation_data and lit_b[0].node_tree.animation_data.drivers),
                  "slot_link": b.material_slots[0].link,
                  "bulb": [len(lit_c), bb.inputs["Emission Strength"].default_value,
                           tuple(bb.inputs["Emission Color"].default_value)[:3] != (1.0, 1.0, 1.0)]}
    """)
    assert res["a"] == ["glass"] and res["shared_strength"] == 6.0          # the body is not lit
    assert res["b_own"] and res["b_driven"] and res["slot_link"] == "OBJECT"
    assert res["bulb"] == [1, 4.0, True]                                     # a plain bulb lit by name


def test_neon_white_out_is_caught(tmp_path):
    """A coloured tube the view transform turns white is caught by its displayed saturation (OCIO, the scene's own
    view), not by a strength number: the first neon tunnel passed a "strength under 12" rule at 2.5..9.5 and
    rendered white rings (2026-12-06). The QA reads the camera strength (value or the loop driver's steady glow);
    a tagged neon is an error, another coloured emission (a hot lamp) a warning; pale colours are left alone."""
    res = run_blender(tmp_path, """
        from worldkit import modeling, neon, prims
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        for name, colour, kw in (("hot", (1, 0.02, 0.45), dict(base=2.5, peak=7)), ("ok", (1, 0.02, 0.45), {}),
                                 ("white", (1, 1, 1), dict(base=20, peak=30)),
                                 ("flash", (0.0, 0.6, 1), dict(flash=("max(0, cos(p))**40", 40, 40, 0.9)))):
            ob = neon.ring(name, 1.0, 0.03, colour, collection=col)
            neon.pulse(ob.data.materials[0], 240, 0, start=0, **kw)
        lamp = prims.cube("lamp", 0.2); col.objects.link(lamp)
        for c in list(lamp.users_collection):
            if c is not col: c.objects.unlink(lamp)
        m = bpy.data.materials.new("amber"); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Emission Color"].default_value = (1, 0.35, 0.05, 1); b.inputs["Emission Strength"].default_value = 30
        lamp.data.materials.append(m)
        RESULT = sorted((n, neon_) for n, _s, _c, neon_ in modeling.emission_white_out(col))
    """)
    assert res == [["amber", False], ["hot_tube", True]], res


def test_neon_camera_strength_and_spill(tmp_path):
    """The camera sees a neon tube at its driven strength (saturated), every other ray at strength * spill (the
    light it throws); a ring wraps its tube in a glow sleeve (SLEEVE faces, same material and drive);
    fit_strength finds the brightest camera strength still reading as the colour."""
    res = run_blender(tmp_path, """
        from worldkit import neon
        m = neon.material("t", (1, 0.02, 0.45), strength=0.5, spill=9.0)
        nt = m.node_tree
        st = nt.nodes["Principled BSDF"].inputs["Emission Strength"].links[0].from_node
        gain = [l.from_node for l in st.inputs[1].links][0]
        drive = [l.from_node for l in st.inputs[0].links][0]
        neon.pulse(m, 240, 0, start=0)
        fs = neon.fit_strength((1, 0.02, 0.45))
        fc_ = neon.fit_strength((1, 0.02, 0.45), core=0.08)
        m2 = neon.material("t2", (1, 0.02, 0.45))
        e2 = neon.pulse(m2, 240, 0, base=0.5, peak=0.5, start=0, of_fit=True)
        r = neon.ring("halo", 1.0, 0.04, (0, 0.6, 1))
        tags = [d.value for d in r.data.attributes[neon.SLEEVE].data]
        rn = neon.ring("bare", 1.0, 0.04, (0, 0.6, 1), glow=0)
        out = nt.nodes["Material Output"].inputs["Surface"].links[0].from_node
        RESULT = {"of_fit": [e2, round(0.5 * fc_, 3)], "sleeve": [tags.count(0.0), tags.count(1.0), len(tags)], "bare": len(rn.data.polygons),
                  "out_fac": out.inputs[0].links[0].from_node.type,
                  "sleeve_shader": out.inputs[2].links[0].from_node.type,
                  "sleeve_r": max(v.co.x for v in r.data.vertices),"drive": drive.name, "unseen": gain.inputs[2].default_value, "seen": gain.inputs[3].default_value,
                  "factor_from": gain.inputs["Factor"].links[0].from_node.type,
                  "driven": nt.animation_data.drivers[0].data_path,
                  "fit": fs, "sat_fit": neon.saturation((1, 0.02, 0.45), fs),
                  "sat_hot": neon.saturation((1, 0.02, 0.45), 2 * fs), "sat_dim": neon.saturation((1, 0.02, 0.45), 0.3),
                  "white_display": neon.display((1, 1, 1))}
    """)
    assert res["of_fit"][0].startswith(f"{res['of_fit'][1]:.3f} + {res['of_fit'][1]:.3f}*")     # scaled to fit
    tube_faces = 96 * 12
    assert res["sleeve"][1] == tube_faces and res["sleeve"][0] == res["sleeve"][2] - tube_faces    # tube + sleeve
    assert res["bare"] == res["sleeve"][2] - tube_faces and res["out_fac"] == "ATTRIBUTE"
    assert abs(res["sleeve_r"] - 0.04 * 1.6) < 1e-4
    assert res["sleeve_shader"] == "ADD_SHADER"          # glow added over a clear sleeve: the tube shows through
    assert res["drive"] == "neon_drive" and res["unseen"] == 9.0 and res["seen"] == 1.0
    assert res["factor_from"] == "MATH" and res["driven"] == 'nodes["neon_drive"].outputs[0].default_value'
    assert 0.3 < res["fit"] < 3.0 and abs(res["sat_fit"] - 0.4) < 0.01
    assert res["sat_hot"] < 0.4 < res["sat_dim"]
    assert all(abs(x - res["white_display"][0]) < 1e-3 for x in res["white_display"])


def test_build_stamp_lists_what_the_blend_reads_from_disk(tmp_path):
    """BUILD.json (modeling.build_stamp) names every file a saved build still reads from disk: a laptop build with
    one is refused as a stand-in for the GPU machine's build (cloud.py launch --prebuilt)."""
    src = tmp_path / "assets.json"
    src.write_text('{"a": {"plugin": "x.y"}, "b": {"plugin": "x.z"}}')
    res = run_blender(tmp_path, f"""
        from worldkit import modeling
        ext = bpy.data.images.new("ext", 4, 4); ext.source = "FILE"; ext.filepath = "/somewhere/tex.jpg"
        packed = bpy.data.images.new("packed", 4, 4); packed.pack()
        st = modeling.build_stamp({str(src)!r}, {{"a"}}, {{"a": {{}}, "b": {{"error": "boom"}}}})
        RESULT = st
    """)
    assert res["external"] == ["/somewhere/tex.jpg"]
    assert res["assets"] == ["a", "b"] and res["built"] == ["a"] and res["only"] == ["a"]
    assert res["engine"]["commit"] and "dirty" in res["engine"] and res["blender"]


def test_arch_height_pointed_and_segmental():
    import importlib.util
    import math
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worldkit",
                            "interiors.py")).read()
    ns = {"math": math}
    exec(src[src.index("def arch_height"):src.index("def vault(")], ns)
    ah, an = ns["arch_height"], ns["_arch_normal"]
    for half, rise in ((2.2, 2.45), (2.2, 1.2), (0.45, 0.78)):
        assert abs(ah(0.0, half, rise) - rise) < 1e-9 and ah(half, half, rise) < 1e-9
        hs = [ah(half * i / 50, half, rise) for i in range(51)]
        assert all(a >= b - 1e-12 for a, b in zip(hs, hs[1:]))           # falls from the crown to the springing
        nx, nz = an(half * 0.5, half, rise)
        assert nz < 0 and nx < 0                                         # into the space under the right half
    # pointed: a crease at the crown (slopes do not meet flat); segmental: flat at the crown
    eps = 1e-4
    assert (ah(0, 2.2, 2.45) - ah(eps, 2.2, 2.45)) / eps > 0.05
    assert (ah(0, 2.2, 1.2) - ah(eps, 2.2, 1.2)) / eps < 0.01


def test_vault_lancet_strip_and_shaft(tmp_path):
    """interiors.vault (web facing the room, ribs hanging under it), wall_shafts, lancet (frame proud of the wall,
    glass inside its outline, tracery inside the opening), floor_strip, shaft_light (aimed into the room and down),
    lookdev.stained_glass (its palette read by the asset QA)."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, lookdev, modeling, neon
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        v = I.vault(room, 3.0, rise=2.45, bay=2.4)
        web, ribs = v["web"], v["ribs"]
        bpy.context.view_layer.update()
        down = 0
        for f in web.data.polygons:
            c = web.matrix_world @ f.center
            s = room._s_of(c)
            down += f.normal.dot(room.frame(s, 0.0, 3.0)[0] - c) > 0
        wz = [v_.co.z for v_ in web.data.vertices]
        rz = [v_.co.z for v_ in ribs.data.vertices]
        rr = [(Vector((v_.co.x, v_.co.y, 0)).length - 15.3) for v_ in ribs.data.vertices]
        sh = I.wall_shafts(room, v["bays"], 3.0, radius=0.11)
        sy = [(Vector((v_.co.x, v_.co.y, 0)).length - 15.3) for v_ in sh.data.vertices]
        win = I.lancet(room, "+y", 1.0, 1.0, 0.9, 1.9, lights=2, frame=0.14, depth=0.22)
        def wc(ob):
            out = []
            for v_ in ob.data.vertices:
                p = ob.matrix_world @ v_.co
                out.append((room._s_of(p), Vector((p.x, p.y, 0)).length - 15.3, p.z))
            return out
        st, gl, tr = wc(win["stone"]), wc(win["glass"]), wc(win["tracery"])
        strip = I.floor_strip(room, 1.1, -5, 5)
        lz = [v_.co.z for v_ in strip.data.vertices]
        ly = [Vector((v_.co.x, v_.co.y, 0)).length - 15.3 for v_ in strip.data.vertices]
        lt = I.shaft_light(room, "+y", 1.0, 2.0, pitch=35.0, skew=20.0)
        bpy.context.view_layer.update()
        d = lt.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        inward = room.frame(1.0, 0.0, 2.0)[0] - room.frame(1.0, 2.2, 2.0)[0]
        g = lookdev.stained_glass("sg", strength=1.0)
        g2 = lookdev.stained_glass("sg_hot", strength=9.0)
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        for name, m in (("a", g), ("b", g2)):
            ob = I.lancet(room, "-y", -2.0 if name == "a" else 2.0, 1.0, 0.9, 1.9, glass_mat=m)["glass"]
            for c in list(ob.users_collection): c.objects.unlink(ob)
            col.objects.link(ob)
        washed = sorted(n for n, *_ in modeling.emission_white_out(col))
        RESULT = {"down": [down, len(web.data.polygons)], "web_z": [min(wz), max(wz)], "rib_z": [min(rz), max(rz)],
                  "rib_r": [min(rr), max(rr)], "bays": v["bays"], "shaft_y": [min(sy), max(sy)],
                  "stone": [min(p[1] for p in st), max(p[1] for p in st)],
                  "glass": [min(p[0] for p in gl), max(p[0] for p in gl), min(p[2] for p in gl), max(p[2] for p in gl),
                            min(p[1] for p in gl)],
                  "tracery": [min(p[0] for p in tr), max(p[0] for p in tr), min(p[2] for p in tr), max(p[2] for p in tr)],
                  "strip": [min(lz), max(lz), min(ly), max(ly)], "light": [d.z, d.dot(inward.normalized())],
                  "washed": washed}
    """)
    assert res["down"][0] == res["down"][1]                             # every web face toward the room
    assert abs(res["web_z"][0] - 3.0) < 1e-3 and abs(res["web_z"][1] - 5.45) < 1e-3
    assert res["rib_z"][1] < 5.45 + 0.01 and res["rib_z"][0] > 2.6            # ribs under the web, from the springing
    assert -2.2 - 0.2 < res["rib_r"][0] and res["rib_r"][1] < 2.2 + 0.2       # inside the walls (a rib's half width)
    assert len(res["bays"]) == 6
    assert res["shaft_y"][1] <= 2.2 + 0.11 * 1.6 + 1e-3 and res["shaft_y"][0] >= -2.2 - 0.11 * 1.6 - 1e-3
    assert 2.2 - 0.22 - 1e-3 < res["stone"][0] and res["stone"][1] <= 2.2 + 0.011    # proud of the +y wall by 0.22
    g = res["glass"]
    assert 0.5 < g[0] < 1.0 < g[1] < 1.5 and abs(g[2] - 1.0) < 1e-3 and abs(g[3] - 2.9) < 1e-3 and g[4] < 2.2
    t = res["tracery"]
    assert g[0] - 0.03 <= t[0] and t[1] <= g[1] + 0.03 and t[2] >= 1.0 - 1e-3 and t[3] <= 2.9 + 1e-3
    assert res["strip"][0] == 0.0 and abs(res["strip"][1] - 0.012) < 1e-6 and abs(res["strip"][3] - 0.55) < 1e-3
    assert res["light"][0] < -0.4 and res["light"][1] > 0.6                  # down, into the room
    assert any(n.startswith("sg_hot") for n in res["washed"]) and not any(n == "sg" for n in res["washed"])


def test_flame_and_waver(tmp_path):
    res = run_blender(tmp_path, """
        import math
        from worldkit import interiors as I, loops
        f = I.flame("f", (1, 2, 3), height=0.04)
        bpy.context.view_layer.update()
        zs = [(f.matrix_world @ v.co).z for v in f.data.vertices]
        e = loops.waver(seed=4, depth=0.2)
        vals = [eval(loops.loop_expr(e, 240, 0), {"sin": math.sin, "frame": fr}) for fr in range(241)]
        from worldkit import modeling
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col); col.objects.link(f)
        RESULT = {"z": [min(zs), max(zs)], "shadow": f.visible_shadow, "w": [min(vals), max(vals), vals[0] - vals[-1]],
                  "hot_ok": modeling.emission_white_out(col) == [],
                  "emit": f.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value}
    """)
    assert abs(res["z"][0] - 3.0) < 1e-6 and abs(res["z"][1] - 3.04) < 1e-6 and not res["shadow"] and res["emit"] > 0
    assert res["hot_ok"]                                                  # a flame is white-hot on purpose
    assert 0.8 - 1e-9 <= res["w"][0] < 0.85 and 0.95 < res["w"][1] <= 1.0 and abs(res["w"][2]) < 1e-9


def test_polyhaven_maps_read_aliased_colour_keys(tmp_path):
    """church_bricks_02 publishes its colour only as "diff_png": maps() found no "Diffuse" and the room got a plain
    grey wall (2026-12-06). Aliases are read; a set with no colour map raises instead of degrading silently."""
    res = run_blender(tmp_path, """
        from worldkit import polyhaven as ph
        u = lambda n: {"2k": {"jpg": {"url": "https://x/" + n}}}
        sets = {"a": {"diff_png": u("a_diff.jpg"), "Rough": u("a_rough.jpg"), "nor_gl": u("a_nor.jpg")},
                "b": {"Rough": u("b_rough.jpg")}}
        ph.files = lambda aid: sets[aid]
        ph._fetch = lambda url, dest: dest
        a = ph.maps("a")
        try:
            ph.maps("b"); err = None
        except KeyError as e:
            err = str(e)
        RESULT = {"a": sorted(a), "diff": a["Diffuse"].endswith("a_diff.jpg"), "err": err}
    """)
    assert res["a"] == ["Diffuse", "Rough", "nor_gl"] and res["diff"] and "no colour map" in res["err"]


def test_stained_glass_lead_share_and_qa(tmp_path):
    """The first cathedral glass (full came width as the threshold, 3D Voronoi sliced by the pane) rendered shards of
    colour on black lead (2026-12-06). The panes are 2D cells, the threshold is half the came, the share of lead is
    measured (lookdev.came_cover) and the asset QA flags a glass that is mostly lead."""
    res = run_blender(tmp_path, """
        from worldkit import interiors as I, lookdev, modeling
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        good = lookdev.stained_glass("sg_good")
        bad = lookdev.stained_glass("sg_bad", lead=0.06)
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        for s, m in ((-2.0, good), (2.0, bad)):
            ob = I.lancet(room, "+y", s, 1.0, 0.8, 1.85, glass_mat=m)["glass"]
            for c in list(ob.users_collection): c.objects.unlink(ob)
            col.objects.link(ob)
        vor = [n for n in good.node_tree.nodes if n.type == "TEX_VORONOI"]
        came = [n for n in good.node_tree.nodes if n.type == "MATH" and n.operation == "LESS_THAN"][0]
        RESULT = {"cover": [good["wk_came_cover"], bad["wk_came_cover"]], "dims": [n.voronoi_dimensions for n in vor],
                  "threshold": came.inputs[1].default_value, "flagged": [n for n, _ in modeling.glass_lead(col)]}
    """)
    assert 0.08 < res["cover"][0] < 0.2 and res["cover"][1] > 0.6
    assert res["dims"] == ["2D", "2D"] and abs(res["threshold"] - 0.008 * 9 / 2) < 1e-6
    assert res["flagged"] == ["sg_bad"]


def test_dust_motes_lit_periodic_and_speck_qa(tmp_path):
    """Emissive motes read as snow and stars in the dark cathedral (2026-12-06): interiors.dust_motes are lit specks
    drifting on closed paths (the same at frame start and start + N), inside the room; the asset QA flags a glowing
    speck, instanced from outside the set too."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, modeling
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        h = I.dust_motes(room, 240, count=300, start=1, seed=3, clear=(0.0, 1.6, 0.8), collection=col)
        def pts(f):
            bpy.context.scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            return [tuple(i.matrix_world.translation) for i in dg.object_instances
                    if i.is_instance and i.parent and i.parent.original == h]
        a, b, c = pts(1), pts(241), pts(121)
        every = [p for f in range(1, 241, 20) for p in pts(f)]
        loop = max((Vector(x) - Vector(y)).length for x, y in zip(a, b))
        moved = max((Vector(x) - Vector(y)).length for x, y in zip(a, c))
        ys = [Vector((p[0], p[1], 0)).length - 15.3 for p in every]
        zs = [p[2] for p in every]
        lens = min(math.hypot(y_, p[2] - 1.6) for y_, p in zip(ys, every))
        clean = modeling.emissive_specks(col)
        rows = [r["kind"] for r in modeling.qa(col, {})["rows"] if "speck" in r["object"]]
        glow = bpy.data.materials.new("glow_speck"); glow.use_nodes = True
        bsdf = glow.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Emission Color"].default_value = (1, 0.9, 0.7, 1); bsdf.inputs["Emission Strength"].default_value = 0.4
        h.modifiers[0].node_group.nodes["Object Info"].inputs["Object"].default_value.data.materials[0] = glow
        speck = h.modifiers[0].node_group.nodes["Object Info"].inputs["Object"].default_value
        col.objects.unlink(speck)                            # a prototype kept outside the set is still checked
        bpy.context.scene.collection.objects.link(speck)
        RESULT = {"n": len(a), "loop": loop, "moved": moved, "y": [min(ys), max(ys)], "z": [min(zs), max(zs)], "lens": lens,
                  "clean": clean, "rows": rows, "flagged": modeling.emissive_specks(col)}
    """)
    assert res["n"] == 300 and res["loop"] < 1e-4 and res["moved"] > 0.1
    assert res["lens"] >= 0.8                                              # the camera's tube stays clear
    assert -1.9 <= res["y"][0] and res["y"][1] <= 1.9 and 0.3 <= res["z"][0] and res["z"][1] <= 5.0   # all loop long
    assert res["clean"] == [] and res["rows"] == [] and res["flagged"] == [["dust_speck", "glow_speck"]]


def test_hang_by_measured_bottom(tmp_path):
    """interiors.hang puts a fixture's lowest point at `bottom` whatever its origin (top or bottom of the scan) and
    runs the chain from its measured top to the ceiling."""
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import interiors as I
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        out = []
        for i, dz in enumerate((-0.8, 0.0)):                   # origin at the top / at the bottom
            bm = bmesh.new(); bmesh.ops.create_cube(bm, size=0.8)
            bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, 0.4 + dz))
            me = bpy.data.meshes.new(f"fx{i}"); bm.to_mesh(me)
            ob = bpy.data.objects.new(f"fx{i}", me); bpy.context.scene.collection.objects.link(ob)
            h = I.hang(room, ob, 1.0 + i, 0.0, 3.5, ceiling=5.3)
            bpy.context.view_layer.update()
            zs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]
            cz = [(h["chain"].matrix_world @ v.co).z for v in h["chain"].data.vertices]
            out.append([min(zs), max(zs), h["top"], min(cz), max(cz)])
        RESULT = out
    """)
    for lo, hi, top, c0, c1 in res:
        assert abs(lo - 3.5) < 1e-5 and abs(hi - 4.3) < 1e-5 and abs(top - 4.3) < 1e-5
        assert abs(c0 - 4.3) < 1e-4 and abs(c1 - 5.3) < 1e-4


def test_candle_on_measured_top(tmp_path):
    """interiors.candle: the flame on the measured top (origin in the middle here), the light in the flame, both
    following the candlestick; with N, a periodic flicker driver."""
    res = run_blender(tmp_path, """
        from mathutils import Vector
        from worldkit import interiors as I, prims
        st = prims.cylinder("stick", (0, 0, 1.0), (0, 0, 1.3), 0.02)        # its origin at the middle
        c = I.candle(st, energy=5.0, N=240, start=1, seed=2)
        bpy.context.view_layer.update()
        fz = [(c["flame"].matrix_world @ v.co).z for v in c["flame"].data.vertices]
        lz = c["light"].matrix_world.translation.z
        st.location.x += 1.0
        bpy.context.view_layer.update()
        moved = [c["flame"].matrix_world.translation.x, c["light"].matrix_world.translation.x]
        fc = c["light"].data.animation_data.drivers[0].driver.expression
        RESULT = {"top": list(c["top"]), "flame": [min(fz), max(fz)], "light": lz, "moved": moved, "drv": fc}
    """)
    assert abs(res["top"][2] - 1.3) < 1e-5 and abs(res["top"][0]) < 1e-5
    assert abs(res["flame"][0] - 1.304) < 1e-4 and 1.3 < res["light"] < 1.33
    assert res["moved"][1] > 0.9 and "frame" in res["drv"]


def test_hang_sway_pivots(tmp_path):
    """hang(sway=): a pendulum swings about its ceiling anchor (chain and fixture together), a bell about its own
    top; the gate expression silences the swing; the motion is periodic."""
    res = run_blender(tmp_path, """
        import bmesh
        from mathutils import Vector
        from worldkit import interiors as I
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        def fixture(nm):
            bm = bmesh.new(); bmesh.ops.create_cube(bm, size=0.6)
            me = bpy.data.meshes.new(nm); bm.to_mesh(me)
            ob = bpy.data.objects.new(nm, me); bpy.context.scene.collection.objects.link(ob)
            return ob
        sc = bpy.context.scene
        a, b, g = fixture("chand"), fixture("bell"), fixture("still")
        ha = I.hang(room, a, 0.0, 0.0, 3.0, ceiling=5.3, sway=(0.1, 3), N=240, start=1)
        hb = I.hang(room, b, 2.0, 0.0, 3.6, ceiling=5.3, sway=(0.3, 3), pivot="top", N=240, start=1)
        hg = I.hang(room, g, -2.0, 0.0, 3.0, ceiling=5.3, sway=(0.3, 3), N=240, start=1, gate="0")
        def pts(f):
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            def lohi(o):                                   # fixed local points: bottom and top centres
                h = max(c[2] for c in o.bound_box)
                mw = o.evaluated_get(dg).matrix_world
                return mw @ Vector((0, 0, -h)), mw @ Vector((0, 0, h))
            return {"a": lohi(a), "chain": lohi(ha["chain"]), "b": lohi(b), "g": lohi(g)}
        f0, fq, fN = pts(1), pts(21), pts(241)
        d = lambda x, y: (x - y).length
        RESULT = {"piv_z": [ha["pivot"].location.z, hb["pivot"].location.z],
                  "a_moves": d(fq["a"][0], f0["a"][0]), "chain_top": d(fq["chain"][1], f0["chain"][1]),
                  "chain_bottom": d(fq["chain"][0], f0["chain"][0]),
                  "b_top": d(fq["b"][1], f0["b"][1]), "b_bottom": d(fq["b"][0], f0["b"][0]),
                  "still": d(fq["g"][0], f0["g"][0]), "loop": max(d(fN[k][0], f0[k][0]) for k in f0)}
    """)
    assert abs(res["piv_z"][0] - 5.3) < 1e-5 and abs(res["piv_z"][1] - 4.2) < 1e-5
    assert res["a_moves"] > 0.1 and res["chain_bottom"] > 0.1 and res["chain_top"] < 1e-4
    assert res["b_bottom"] > 0.1 and res["b_top"] < 1e-4 and res["still"] < 1e-6 and res["loop"] < 1e-4


def test_cloud_drift_and_review_cameras(tmp_path):
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, loops
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        lt = I.shaft_light(room, "+y", 0.0, 2.0, energy=700)
        I.cloud_drift(lt, 240, seed=1, swell="1.5", start=1)
        sc = bpy.context.scene
        def ev(f):
            sc.frame_set(f)
            return lt.data.energy, lt.rotation_euler.z
        e = [ev(f) for f in range(1, 242, 12)]
        cams = I.review_cameras(room)
        bpy.context.view_layer.update()
        looks = []
        for cam, (s, look) in zip(cams, ((-5.0, 1), (0.0, 1), (4.5, -1))):
            fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            ahead = (room.frame(s + 0.5 * look, 0, 1.6)[0] - room.frame(s, 0, 1.6)[0]).normalized()
            looks.append([fwd.dot(ahead), cam.matrix_world.translation.z, bool(cam.get("wk_review_cam"))])
        RESULT = {"e": [min(x for x, _ in e), max(x for x, _ in e)], "loop": [e[0][0] - e[-1][0], e[0][1] - e[-1][1]],
                  "z": [min(z for _, z in e), max(z for _, z in e)], "cams": looks, "names": [c.name for c in cams]}
    """)
    assert 700 * 1.5 * 0.75 - 1 <= res["e"][0] < res["e"][1] <= 700 * 1.5 + 1
    assert abs(res["loop"][0]) < 1e-3 and abs(res["loop"][1]) < 1e-6 and res["z"][1] - res["z"][0] > 0.04
    assert all(d > 0.99 and abs(z - 1.6) < 1e-6 and tag for d, z, tag in res["cams"])
    assert res["names"] == ["r_review0", "r_review1", "r_review2"]


def test_steps_swing_open_afloat_and_air_slab(tmp_path):
    """steps descend from the wall into the room; swing_open turns a leaf about its measured edge (that edge stays,
    the far one moves, it shuts again: periodic) under its own parent; afloat stays within its drift and loops;
    air(z0, z1) is a slab."""
    res = run_blender(tmp_path, """
        import bmesh, math
        from mathutils import Vector
        from worldkit import interiors as I
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        st = I.steps(room, "+y", n=3, rise=0.2, tread=0.3, top=0.6)
        bpy.context.view_layer.update()
        rad = [(Vector((v.co.x, v.co.y, 0)).length - 15.3, v.co.z) for v in st.data.vertices]
        root = bpy.data.objects.new("root", None); bpy.context.scene.collection.objects.link(root)
        root.location = (2, 0, 0)
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(1.0, 0.06, 2.0), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(0.4, 0, 1.0), verts=bm.verts)       # origin 10 cm inside the hinge edge
        me = bpy.data.meshes.new("leaf"); bm.to_mesh(me)
        leaf = bpy.data.objects.new("leaf", me); bpy.context.scene.collection.objects.link(leaf)
        leaf.parent = root
        piv = I.swing_open(leaf, 1.2, 240, gate="max(0, sin(p))", hinge="min", start=1)
        sc = bpy.context.scene
        def edges(f):
            sc.frame_set(f)
            mw = leaf.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
            return mw @ Vector((-0.1, 0, 1.0)), mw @ Vector((0.9, 0, 1.0))
        h0, f0 = edges(1); h1, f1 = edges(61); hN, fN = edges(241); h3, f3 = edges(181)
        ob = bpy.data.objects.new("lamp", None); bpy.context.scene.collection.objects.link(ob)
        ob.location = (1, 2, 0.1)
        I.afloat(ob, 240, seed=3, drift=0.2, bob=0.01, start=1)
        pos = []
        for f in range(1, 242, 8):
            sc.frame_set(f); pos.append(tuple(ob.location))
        slab = room.air(z0=0.12, z1=0.7, name="mist")
        zs = [v.co.z for v in slab.data.vertices]
        RESULT = {"steps": [min(r for r, _ in rad), max(r for r, _ in rad), max(z for _, z in rad), min(z for _, z in rad)],
                  "hinge_move": (h1 - h0).length, "far_move": (f1 - f0).length, "shut": (f3 - f0).length,
                  "loop": (fN - f0).length, "piv_parent": piv.parent.name if piv.parent else None,
                  "drift": max(math.hypot(x - 1, y - 2) for x, y, _ in pos), "z": [min(p[2] for p in pos), max(p[2] for p in pos)],
                  "float_loop": [abs(a - b) for a, b in zip(pos[0], pos[-1])], "slab": [min(zs), max(zs)], "slab_name": slab.name}
    """)
    lo, hi, ztop, zbot = res["steps"]
    assert abs(hi - 2.2) < 1e-3 and abs(lo - (2.2 - 0.9)) < 1e-3 and abs(ztop - 0.6) < 1e-5 and abs(zbot) < 1e-5  # (mitred joints)
    assert res["hinge_move"] < 1e-4 and res["far_move"] > 0.8 and res["shut"] < 1e-4 and res["loop"] < 1e-4
    assert res["piv_parent"] == "root"
    assert res["drift"] <= 0.2 * math.sqrt(2) + 1e-6 and 0.089 <= res["z"][0] and res["z"][1] <= 0.111
    assert max(res["float_loop"]) < 1e-4
    assert abs(res["slab"][0] - 0.12) < 1e-6 and abs(res["slab"][1] - 0.7) < 1e-6 and res["slab_name"] == "mist"


def test_pool_water_rings_and_starfield(tmp_path):
    """water.pool: a surface facing up across the room; pool_material's ring phase and gate are loop drivers; a
    wk_glossy mirror. lookdev.starfield: emission driven by the star pattern (not a constant glow)."""
    res = run_blender(tmp_path, """
        from worldkit import interiors as I, water, lookdev
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        m = water.pool_material("pool", 240, start=1, rings=[(15.3, 0.0)], ring_gate="max(0, sin(p))")
        w = water.pool(room, 0.12, m)
        ns = [p.normal.z for p in w.data.polygons]
        zs = [v.co.z for v in w.data.vertices]
        drv = {d.data_path: d.driver.expression for d in m.node_tree.animation_data.drivers}
        sc = bpy.context.scene
        sc.frame_set(1); g0 = m.node_tree.nodes["wk_ring_gate"].outputs[0].default_value
        vals = lambda: [m.node_tree.nodes[n].outputs[0].default_value for n in ("wk_ring_gate", "wk_ring_cos", "wk_ring_sin")]
        v0 = vals(); sc.frame_set(241); vN = vals()
        loop = max(abs(a - b) for a, b in zip(v0, vN))
        sc.frame_set(61); g1 = m.node_tree.nodes["wk_ring_gate"].outputs[0].default_value
        sf = lookdev.starfield("sky")
        b = sf.node_tree.nodes["Principled BSDF"]
        from worldkit import modeling
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        for c in list(w.users_collection): c.objects.unlink(w)
        col.objects.link(w)
        qa = [r["kind"] for r in modeling.qa(col, {})["rows"] if r["kind"] in ("uniform_albedo", "flat_material")]
        RESULT = {"up": min(ns), "z": [min(zs), max(zs)], "drivers": len(drv), "gate": [g0, g1], "glossy": bool(m.get("wk_glossy")), "qa": qa, "loop": loop,
                  "star_linked": b.inputs["Emission Strength"].is_linked, "n_faces": len(w.data.polygons)}
    """)
    assert res["up"] > 0.99 and abs(res["z"][0] - 0.12) < 1e-6 and abs(res["z"][1] - 0.12) < 1e-6
    assert res["drivers"] == 3 and res["loop"] < 1e-6                 # every driven value repeats
    assert res["gate"][0] < 1e-6 and res["gate"][1] > 0.99 and res["glossy"]
    assert res["star_linked"] and res["n_faces"] == 24 and res["qa"] == []        # a mirror is not a flat colour


def test_polyhaven_wet_band(tmp_path):
    """box_layer(wet=): colour darkened and roughness lowered below a world height (a soaked wall foot)."""
    res = run_blender(tmp_path, """
        from worldkit import polyhaven as ph
        import os, tempfile
        tmp = tempfile.mkdtemp()
        paths = {}
        for k in ("Diffuse", "Rough"):
            im = bpy.data.images.new(k, 4, 4); im.filepath_raw = os.path.join(tmp, k + ".png")
            im.file_format = "PNG"; im.save(); paths[k] = im.filepath_raw
        ph.maps = lambda aid, res="2k": paths
        m = ph.box_material("wall", "x", 1.0, wet=(0.3, 0.05, 0.4, 0.1))
        nodes = m.node_tree.nodes
        mr = [n for n in nodes if n.type == "MAP_RANGE"][0]
        mixes = [n for n in nodes if n.type == "MIX"]
        RESULT = {"from": [mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value],
                  "dark": [tuple(n.inputs[7].default_value)[:3] for n in mixes if n.data_type == "RGBA"],
                  "rough": [n.inputs[3].default_value for n in mixes if n.data_type == "FLOAT"],
                  "linked": m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].is_linked}
    """)
    assert [round(x, 3) for x in res["from"]] == [0.35, 0.25]
    assert [round(x, 3) for x in res["dark"][-1]] == [0.4, 0.4, 0.4] and abs(res["rough"][0] - 0.1) < 1e-6
    assert res["linked"]


def test_smear_bvh_holds_only_static_ground(tmp_path):
    """sceneqa builds the lens-smear BVH once: anything that moves (keyed, driven, constrained, or through a parent:
    a door leaf on a driven hinge) is left out, or a leaf frozen shut reads as ground at the lens (a phantom 400 px
    smear in the moon pool, 2026-12-06)."""
    res = run_blender(tmp_path, """
        from worldkit import sceneqa as Q
        def ob(n, parent=None):
            o = bpy.data.objects.new(n, bpy.data.meshes.new(n)); bpy.context.scene.collection.objects.link(o)
            o.parent = parent
            return o
        still = ob("still")
        keyed = ob("keyed"); keyed.keyframe_insert("location", frame=1)
        driven = ob("driven"); fc = driven.driver_add("location", 0); fc.driver.expression = "frame"
        hinge = bpy.data.objects.new("hinge", None); bpy.context.scene.collection.objects.link(hinge)
        hinge.driver_add("rotation_euler", 2).driver.expression = "frame*0.01"
        leaf = ob("leaf", hinge)
        held = ob("held"); held.constraints.new("COPY_LOCATION")
        RESULT = [o.name for o in Q._static([still, keyed, driven, leaf, held])]
    """)
    assert res == ["still"]


def test_spill_unseen_gated_and_mirrored_light_qa(tmp_path):
    """interiors.spill: an unseen area light (no camera, no glossy rays) aimed at its target, its power rest..full
    with the gate and periodic. sceneqa.mirrored_lights flags a bare area light straight above a wk_glossy mirror
    (the moon pool's white card in the lake, 2026-12-06), not a spill, a fixture's face or a light beside it."""
    res = run_blender(tmp_path, """
        from mathutils import Vector
        from worldkit import interiors as I, water, sceneqa as Q
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        w = water.pool(room, 0.3, water.pool_material("pool", 240, start=1), s0=-5.0, s1=5.0)
        sp = I.spill(room, 1.0, 0.0, 3.0, (-1.0, 0.0, 0.3), energy=50.0, gate="max(0, sin(p))", rest=0.1, N=240,
                     start=1, name="door_spill")
        sc = bpy.context.scene
        e = []
        for f in (1, 61, 241):
            sc.frame_set(f); e.append(sp.data.energy)
        bpy.context.view_layer.update()
        aim = (sp.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
        want = (room.frame(-1.0, 0.0, 0.3)[0] - sp.matrix_world.translation).normalized()
        def area(n, s, y, z, **tags):
            ld = bpy.data.lights.new(n, "AREA"); ld.energy = 40.0
            ob = bpy.data.objects.new(n, ld); sc.collection.objects.link(ob)
            ob.location = room.frame(s, y, z)[0]
            for k, v in tags.items(): ob[k] = v
            return ob
        area("bare", 0.0, 0.5, 2.5); area("fitting", 2.0, 0.0, 5.4, wk_fixture=True); area("past_the_pool", 5.6, 0.0, 2.5)
        RESULT = {"unseen": [sp.visible_camera, sp.visible_glossy], "energy": e, "aim": aim.dot(want),
                  "flagged": sorted([L.name, o.name] for L, o in Q.mirrored_lights(sc)), "pool": w.name}
    """)
    assert res["unseen"] == [False, False] and res["aim"] > 0.999
    lo, hi, back = res["energy"]
    assert abs(lo - 5.0) < 1e-3 and abs(hi - 50.0) < 1e-2 and abs(back - lo) < 1e-4
    assert res["flagged"] == [["bare", res["pool"]]]


def test_lunar_moon_material(tmp_path):
    """lookdev.lunar: self-lit (emission = the albedo pattern at `glow`), relief by a bump, maria and craters
    linked into the colour (not a flat grey ball); the asset QA does not read it as a uniform or flat material."""
    res = run_blender(tmp_path, """
        from worldkit import lookdev, prims, modeling
        m = lookdev.lunar("moon", glow=2.2)
        b = m.node_tree.nodes["Principled BSDF"]
        vor = [n for n in m.node_tree.nodes if n.type == "TEX_VORONOI"]
        col = bpy.data.collections.new("wk_set"); bpy.context.scene.collection.children.link(col)
        s = prims.uv_sphere("moon", 0.7, segments=32, rings=16, mat=m)
        for c in list(s.users_collection): c.objects.unlink(s)
        col.objects.link(s)
        qa = [r["kind"] for r in modeling.qa(col, {})["rows"] if r["kind"] in ("uniform_albedo", "flat_material")]
        RESULT = {"glow": b.inputs["Emission Strength"].default_value, "linked": [b.inputs[k].is_linked for k in
                  ("Base Color", "Emission Color", "Normal")], "craters": len(vor), "tag": bool(m.get("wk_lunar")), "qa": qa,
                  "same": lookdev.lunar("moon") is m}
    """)
    assert abs(res["glow"] - 2.2) < 1e-6 and res["linked"] == [True, True, True]
    assert res["craters"] == 3 and res["tag"] and res["qa"] == [] and res["same"]


def test_weather_puddles_and_rain_loop(tmp_path):
    """weather.puddles: irregular discs facing up at z, their spots stored. weather.rain: every streak starts in a
    puddle (inner ellipse), none in the camera's lane, all between z0 and z1, rising, back exactly where they were
    after N frames, and the share falling follows the gate (rest at its foot, all at its peak)."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, weather as Wt, water
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        spots = [(-3.0, -1.2, 0.6, 0.35, 0.3), (1.0, 1.1, 0.8, 0.4, -0.5), (4.0, -0.9, 0.5, 0.5, 0.0)]
        dev = max(abs(math.hypot(u / 0.6, v / 0.35) - 1) for u, v in Wt.outline(0.6, 0.35, seed=4))
        pm = water.pool_material("puddle", 240, rain=(9.0, 70, 0.3), rain_gate="max(0, sin(p))")
        pd = Wt.puddles(room, spots, pm, z=0.004)
        ns = [p.normal.z for p in pd.data.polygons]
        zs = [v.co.z for v in pd.data.vertices]
        rn = Wt.rain(room, 240, count=400, sources=spots, up=True, z0=0.004, z1=5.4, laps=(20, 30), gate="max(0, sin(p))",
                     rest=0.2, lane=(0.0, 0.5), seed=2)
        sc = bpy.context.scene
        def inst(f):
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            out = []
            for i in dg.object_instances:
                if i.is_instance and i.parent and i.parent.original == rn:
                    m = i.matrix_world
                    out.append((tuple(m.translation), m.to_scale().x))
            return out
        a, h, b = inst(1), inst(61), inst(241)
        def local(p):
            s = room._s_of(Vector(p)); y = Vector((p[0], p[1], 0)).length - 15.3
            return s, y
        inside = []
        for (p, _) in a:
            s, y = local(p)
            ok = False
            for (ss, yy, rx, ry, yaw) in spots:
                c, sn = math.cos(yaw), math.sin(yaw)
                du, dv = s - ss, y - yy
                u, v = du * c + dv * sn, -du * sn + dv * c
                ok = ok or math.hypot(u / rx, v / ry) <= 1.0 + 1e-3
            inside.append(ok)
        pv = {d.data_path: d for d in pm.node_tree.animation_data.drivers}
        vals = lambda: [pm.node_tree.nodes[n].outputs[0].default_value for n in ("wk_rain_cos", "wk_rain_sin", "wk_rain_gate")]
        sc.frame_set(1); v0 = vals(); sc.frame_set(241); vN = vals()
        RESULT = {"dev": dev, "up": min(ns), "z": [min(zs), max(zs)], "spots": len(pd["wk_puddles"]), "n": len(a),
                  "inside": all(inside), "lane": min(abs(local(p)[1]) for p, _ in a),
                  "zr": [min(p[2] for p, _ in a + h), max(p[2] for p, _ in a + h)],
                  "loop": max((Vector(p) - Vector(q)).length for (p, _), (q, _) in zip(a, b)),
                  "falling": [sum(1 for _, s in a if s > 0.5) / len(a), sum(1 for _, s in h if s > 0.5) / len(h)],
                  "moved": max(abs(p[2] - q[2]) for (p, _), (q, _) in zip(a, h)),
                  "ripple_loop": max(abs(x - y) for x, y in zip(v0, vN)), "glossy": bool(pm.get("wk_glossy")),
                  "streak_hidden": bpy.data.objects["rain_streak"].hide_render, "rain_mat": bool(bpy.data.materials["wk_rain"].get("wk_rain")),
                  "rain_evident": __import__("worldkit.modeling", fromlist=["x"]).self_evident(bpy.data.materials["wk_rain"])}
    """)
    assert res["dev"] <= 0.22 + 1e-6 and res["up"] > 0.99 and abs(res["z"][0] - 0.004) < 1e-6 and abs(res["z"][1] - 0.004) < 1e-6
    assert res["spots"] == 3 and res["n"] == 400 and res["inside"] and res["lane"] >= 0.5
    assert res["zr"][0] >= 0.004 - 1e-4 and res["zr"][1] <= 5.4 + 1e-4 and res["moved"] > 0.1
    assert res["loop"] < 1e-3
    lo, hi = res["falling"]
    assert 0.12 < lo < 0.28 and hi > 0.97
    assert res["ripple_loop"] < 1e-6 and res["glossy"] and res["streak_hidden"] and res["rain_mat"]
    assert res["rain_evident"]                    # clear water: the asset QA's flat-colour checks leave it alone


def test_night_clouds_practical_on_material_and_dress_parts(tmp_path):
    """lookdev.night_clouds: self-lit by its cloud pattern (emission linked), drifting on loop noise with N.
    practical(material=): the light at the centre of the faces of that material (a bulb up a one-mesh pole).
    dress passes `parts` to polyhaven.place (one part of a set scan)."""
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import interiors as I, lookdev, polyhaven as ph
        sky = lookdev.night_clouds("sky", N=240)
        b = sky.node_tree.nodes["Principled BSDF"]
        groups = [n.node_tree.name for n in sky.node_tree.nodes if n.type == "GROUP"]
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=0.2)                                  # the pole's foot (metal)
        top = bmesh.ops.create_cube(bm, size=0.1)["verts"]                  # the bulb, 3.3 m up
        bmesh.ops.translate(bm, vec=(0.0, -0.5, 3.3), verts=top)
        me = bpy.data.meshes.new("lamp"); bm.to_mesh(me)
        metal, bulb = bpy.data.materials.new("lamp_metal"), bpy.data.materials.new("lamp_bulb")
        me.materials.append(metal); me.materials.append(bulb)
        for p in me.polygons:
            p.material_index = 1 if p.center.z > 1.0 else 0
        ob = bpy.data.objects.new("lamp", me); bpy.context.scene.collection.objects.link(ob)
        ob.location = (2.0, 0.0, 0.0)
        lo = I.practical(ob, energy=100.0, material="bulb")
        bpy.context.view_layer.update()
        seen = {}
        def fake_place(asset_id, **kw):
            seen[asset_id] = kw.get("parts")
            o = bpy.data.objects.new(kw.get("name") or asset_id, None); bpy.context.scene.collection.objects.link(o)
            return o
        ph.place = fake_place
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        I.dress(room, [{"asset": "metal_trash_can", "s": 1.0, "y": 0.5, "parts": ["metal_trash_can_rust"]},
                       {"asset": "trashbag", "s": 2.0, "y": 0.5}])
        RESULT = {"emis": b.inputs["Emission Color"].is_linked, "sky": bool(sky.get("wk_sky")), "loop": groups,
                  "light": list(lo.matrix_world.translation), "parts": seen}
    """)
    assert res["emis"] and res["sky"] and any(g.startswith("wk_loop_noise") for g in res["loop"])
    x, y, z = res["light"]
    assert abs(x - 2.0) < 1e-4 and abs(y + 0.5) < 1e-4 and abs(z - 3.3) < 1e-4
    assert res["parts"] == {"metal_trash_can": ["metal_trash_can_rust"], "trashbag": None}


def test_span_cables_cross_and_keep_clear(tmp_path):
    """span_cables: wall to wall across the room, lowest at mid-span by `sag`, never under `clear` (else an error)."""
    res = run_blender(tmp_path, """
        from mathutils import Vector
        from worldkit import interiors as I
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        ob = I.span_cables(room, [(-2.0, -1.5, 4.8, 0.4), (2.0, 2.6, 5.0, 0.3)], clear=2.5)
        ys = [Vector((v.co.x, v.co.y, 0)).length - 15.3 for v in ob.data.vertices]
        zs = [v.co.z for v in ob.data.vertices]
        try:
            I.span_cables(room, [(0.0, 0.0, 3.0, 0.8)], clear=2.5); err = None
        except ValueError as e:
            err = str(e)
        RESULT = {"y": [min(ys), max(ys)], "z": [min(zs), max(zs)], "err": err}
    """)
    assert res["y"][0] < -2.1 and res["y"][1] > 2.1
    assert 4.38 < res["z"][0] < 4.42 and res["z"][1] < 5.02 and res["err"] and "dips under" in res["err"]


def test_rain_teardrop_and_clear_puddle_film(tmp_path):
    """weather.rain(taper=): the streak is round at its leading end and thin at its tail (top when rising, bottom
    when falling). pool_material(clear=True): a film, transparent through and glossy by Fresnel (not a black hole)."""
    res = run_blender(tmp_path, """
        import math
        from worldkit import interiors as I, weather as Wt, water
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="r")
        def widths(ob):
            vs = ob.data.vertices
            zs = [v.co.z for v in vs]; z0, z1 = min(zs), max(zs)
            band = lambda lo, hi: max(math.hypot(v.co.x, v.co.y) for v in vs if lo <= (v.co.z - z0) / (z1 - z0) <= hi)
            return band(0.6, 0.9), band(0.05, 0.3)
        def widths_fall(ob):                              # mirrored bands: the head is at the bottom
            vs = ob.data.vertices
            zs = [v.co.z for v in vs]; z0, z1 = min(zs), max(zs)
            band = lambda lo, hi: max(math.hypot(v.co.x, v.co.y) for v in vs if lo <= (v.co.z - z0) / (z1 - z0) <= hi)
            return band(0.7, 0.95), band(0.1, 0.4)
        Wt.rain(room, 240, count=10, up=True, name="rise", taper=0.8)
        Wt.rain(room, 240, count=10, up=False, name="fall", taper=0.8)
        m = water.pool_material("film", 240, clear=True)
        out = next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
        src = out.inputs["Surface"].links[0].from_node
        kinds = sorted(l.from_node.type for l in src.inputs[1].links + src.inputs[2].links)
        fac = src.inputs["Fac"].links[0].from_node.type
        tint = max(src.inputs[1].links[0].from_node.inputs["Color"].default_value[:3])
        RESULT = {"rise": widths(bpy.data.objects["rise_streak"]), "fall": widths_fall(bpy.data.objects["fall_streak"]),
                  "mix": src.type, "kinds": kinds, "fac": fac, "tint": tint, "film": bool(m.get("wk_film")), "glossy": bool(m.get("wk_glossy"))}
    """)
    top, bottom = res["rise"]
    assert top > 1.5 * bottom                       # rising: the head is up
    top, bottom = res["fall"]
    assert bottom > 1.5 * top                       # falling: the head is down
    assert res["mix"] == "MIX_SHADER" and res["kinds"] == ["BSDF_GLOSSY", "BSDF_TRANSPARENT"] and res["fac"] == "FRESNEL"
    assert res["film"] and res["glossy"] and res["tint"] < 0.6           # water darkens the ground under it
