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
        RESULT = {"span": span, "flat": zs, "diag": side, "s0": s0, "f0": f0, "s1": s1,
                  "check": [list(map(str, r)) for r in loops.check(sc)][:5],
                  "nan": any(v != v for co in base for v in co)}
    """)
    assert 0.22 < res["span"] < 0.3 and res["flat"] < 1e-6 and not res["nan"]
    assert abs(res["diag"] - 0.8 * 0.26 * 2 ** 0.5) < 1e-3        # the square sheet seen corner to corner
    assert res["s0"] > 0.99 and res["f0"] < 1e-3 and res["s1"] < 0.01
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
