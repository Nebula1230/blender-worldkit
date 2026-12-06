"""Interiors and paper in Blender: the corridor frame, wall runs, shelf boards and book filling, galleries and
ceilings (closed meshes), gravity-off lifts that loop, and the paper crane's keys. Skipped without Blender."""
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
        RESULT = {"before": before, "after": after, "mid": mid, "tags": [bool(o.get("wk_stand_in")) for o in objs]}
    """)
    assert res["before"]["void"] > 0.3, res
    assert res["after"]["void"] < 0.02 and res["after"]["stand_in"] > 0.6, res      # 1 m from the end: all stand-in
    assert res["mid"]["void"] < 0.02 and res["mid"]["stand_in"] < 0.6, res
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
        RESULT = {"a": [m.name for m in lit_a], "b_own": lit_b[0] is not glass,
                  "shared_strength": glass.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value,
                  "b_driven": bool(lit_b[0].node_tree.animation_data and lit_b[0].node_tree.animation_data.drivers),
                  "slot_link": b.material_slots[0].link}
    """)
    assert res["a"] == ["glass"] and res["shared_strength"] == 6.0          # the body is not lit
    assert res["b_own"] and res["b_driven"] and res["slot_link"] == "OBJECT"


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
