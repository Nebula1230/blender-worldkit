"""A sculpture gallery in Blender: fracturing a scan that is not watertight (solid pieces, not eggshells), a burst that
loops and keeps a camera's path clear, glowing seams, the moving-at-lens scene check, and the gallery's architecture
(pilasters, pedestals, rope barriers, track spots, a laylight, the corridor's inverse frame). Skipped without
Blender."""
from test_blender_motion import run_blender


def test_fracture_open_scan_is_cut_solid_and_bursts_clear(tmp_path):
    """fracture.voronoi on an open, two-material mesh (a scan open at its base) cuts a solid copy: the pieces hold the
    figure's volume (the gothic statue's pieces were hollow: 0.05 of 0.17 m3, 2026-12-07), keep its materials and
    UVs, and wear the scan's own surface as their skin (the voxel copy alone read melted). burst: the pieces part, then fly; at the peak none is in the clear tube or under the floor; periodic."""
    res = run_blender(tmp_path, """
        import math, bmesh
        from mathutils import Vector
        from worldkit import fracture, loops
        bm = bmesh.new(); bm.loops.layers.uv.new("UVMap")
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.5, calc_uvs=True)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < -0.45], context="FACES")
        for f in bm.faces:
            f.material_index = 0 if f.calc_center_median().z > 0 else 1
        me = bpy.data.meshes.new("scan"); bm.to_mesh(me); bm.free()
        top, low = bpy.data.materials.new("top"), bpy.data.materials.new("low")
        me.materials.append(top); me.materials.append(low)
        scan = bpy.data.objects.new("scan", me); bpy.context.scene.collection.objects.link(scan)
        scan.location = (0.0, 0.0, 1.0)
        bpy.context.view_layer.update()
        was_closed = fracture.closed(me)
        core = bpy.data.materials.new("core"); core.use_nodes = True
        pieces = fracture.voronoi(scan, n=24, seed=3, inside=core, voxel=0.04, keep_original=True)
        skin_ref = sum(f.area for f in me.polygons)                      # the scan's surface (pieces' skins)
        solid_left = bpy.data.objects.get("scan_solid") is not None
        bpy.context.view_layer.update()
        tops = [(f.material_index) for p in pieces for f in p.data.polygons
                if f.material_index < 2 and (p.matrix_world @ f.center).z > 1.2]
        top_share = sum(1 for i in tops if i == 0) / max(1, len(tops))
        uv_layers = min(len(p.data.uv_layers) for p in pieces)
        N = 240
        gate, crack = "max(0, sin(p))**2", "max(0, sin(p))"
        tube = (Vector((-3.0, 0.0, 1.0)), Vector((3.0, 0.0, 1.0)), 0.3)
        floor = lambda q, r: Vector((q.x, q.y, max(q.z, r)))
        apart = fracture.burst(pieces, N, gate, start=1, seed=2, crack_gate=crack, clear=[tube], limit=floor,
                               whole=scan)
        fracture.seam_glow(core, N, f"{crack}*(1-{gate})", strength=6.0, start=1)
        b = core.node_tree.nodes["Principled BSDF"]
        sc = bpy.context.scene
        def state(f):
            sc.frame_set(f)
            return [tuple(p.matrix_world.translation) for p in pieces], b.inputs["Emission Strength"].default_value
        shown = {}
        for f in (1, 2, 61, 240):
            sc.frame_set(f)
            shown[f] = [not scan.hide_render, sum(not p.hide_render for p in pieces)]
        rest, glow0 = state(1)
        peak, glow_peak = state(61)
        _, glow_mid = state(21)
        back, _ = state(241)
        worst_tube, worst_floor = 9.0, 9.0
        for p, q in zip(pieces, peak):
            r = max(v.co.length for v in p.data.vertices) * max(p.scale)
            q = Vector(q)
            worst_tube = min(worst_tube, math.hypot(q.y, q.z - 1.0) - r - 0.3)
            worst_floor = min(worst_floor, q.z - r)
        RESULT = {"was_closed": was_closed, "n": len(pieces), "volume": sum(p["wk_volume"] for p in pieces),
                  "skin": sum(p["wk_skin_area"] for p in pieces) / skin_ref,
                  "shown": shown, "solid_left": solid_left, "uv": uv_layers,
                  "top_share": top_share, "inside_slot": [m.name for m in pieces[0].data.materials],
                  "rest_err": max((Vector(a) - Vector(p["wk_rest"])).length for a, p in zip(rest, pieces)),
                  "loop_err": max((Vector(a) - Vector(c)).length for a, c in zip(rest, back)),
                  "moved": min((Vector(a) - Vector(c)).length for a, c in zip(rest, peak)),
                  "tube": worst_tube, "floor": worst_floor, "glow": [glow0, glow_mid, glow_peak]}
    """)
    assert res["was_closed"] is False and not res["solid_left"]
    n = res["n"]                                       # the scan until the cracks open, then the pieces; and back
    assert res["shown"] == {"1": [True, 0], "2": [False, n], "61": [False, n], "240": [True, 0]}
    sphere = 4 / 3 * 3.14159265 * 0.5 ** 3
    assert res["n"] >= 18 and 0.7 * sphere < res["volume"] < 1.05 * sphere, res["volume"]   # a core under the skin
    assert 0.97 < res["skin"] < 1.03, res["skin"]                     # the scan's own surface, whole, on the pieces
    assert res["uv"] >= 1 and res["top_share"] > 0.95 and res["inside_slot"] == ["top", "low", "core"]
    assert res["rest_err"] < 1e-4 and res["loop_err"] < 1e-4 and res["moved"] > 0.2
    assert res["tube"] > -1e-3 and res["floor"] > -1e-3
    g0, gm, gp = res["glow"]
    assert g0 < 1e-6 and gp < 1e-4 and gm > 0.5                      # the seams glow between whole and apart


def test_moving_at_lens_flags_debris_through_the_camera(tmp_path):
    """sceneqa.moving_at_lens: a small driven piece flying through the camera is flagged at its worst frame; one
    passing 2 m away, a large moving mesh and a static one are not."""
    res = run_blender(tmp_path, """
        from worldkit import loops, prims, sceneqa as Q
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end = 1, 240
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
        cam.location = (0.0, 0.0, 1.6); sc.camera = cam
        def piece(n, size, y, moving=True):
            o = prims.cube(n, size, location=(3.0, y, 1.6))
            if moving:
                loops.driver(o, "location", 0, 240, "3.0 - 3.0*max(0, sin(p))", start=1)
            return o
        piece("debris", 0.2, 0.0); piece("passing", 0.2, 2.0); piece("wall", 3.0, 0.0); piece("still", 0.2, 0.3, False)
        RESULT = Q.moving_at_lens(sc, cam, range(1, 241, 4))
    """)
    assert [r[0] for r in res] == ["debris"] and abs(res[0][1] - 61) <= 4 and res[0][2] < 0.0


def test_gallery_architecture(tmp_path):
    """Segment.local inverts frame (ring and straight) and clamp keeps a point in ranges; pilasters stand on the
    wall from the floor to z1 (too low raises); a rope barrier sags between its posts; track spots aim at their
    targets, unseen, from the rail; a pedestal's top is wk_top with a plaque slot; a laylight glows varied; coffers
    over a span; a strip at a height."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors as I, prims, lookdev
        out = {"inv": []}
        for radius in (15.3, None):
            room = I.Segment(12.0, 4.4, 5.5, radius=radius, centre=0.3, origin=(1, 2, 0), heading=0.4)
            for c in ((2.0, -1.3, 0.7), (-5.0, 2.0, 3.0)):
                out["inv"].append(max(abs(a - b) for a, b in zip(room.local(room.frame(*c)[0]), c)))
        room = I.Segment(12.0, 4.4, 5.5, radius=15.3, name="g")
        out["clamp"] = list(room.local(room.clamp(room.frame(1.0, 2.0, 6.0)[0], y=(-1.0, 1.0), z=(0.2, 4.0))))
        out["floors"] = [room.local(room.clamp(room.frame(s_, 0.0, 0.1)[0], floors=[(0.5, 1.5, -0.5, 0.5, 0.45)]))[2]
                         for s_ in (1.0, 2.0)]
        pil = I.pilasters(room, "+y", [-2.0, 0.0, 2.0], 4.6, width=0.42, depth=0.07)
        loc = [room.local(pil.matrix_world @ v.co) for v in pil.data.vertices]
        out["pil"] = [min(c[1] for c in loc), max(c[1] for c in loc), min(c[2] for c in loc), max(c[2] for c in loc)]
        try:
            I.pilasters(room, "-y", [0.0], 0.7); out["low"] = "no error"
        except ValueError as e:
            out["low"] = str(e)
        posts, rope = I.stanchions(room, [(-1.0, -1.2), (1.0, -1.2), (1.0, 1.2)], height=0.95, sag=0.12)
        rz = [(rope.matrix_world @ v.co).z for v in rope.data.vertices]
        out["rope"] = [min(rz), max(rz), len(posts.data.vertices) > 0]
        try:
            I.stanchions(room, [(0.0, 0.0)]); out["one"] = "no error"
        except ValueError as e:
            out["one"] = str(e)
        lights = I.track_spots(room, [(1.0, -1.6, 1.2), {"at": (3.0, 1.5, 1.0), "s": 3.5, "energy": 80.0}], y=0.0)
        bpy.context.view_layer.update()
        aims = []
        for L in lights:
            d = (L.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
            aims.append(d.dot((Vector(L["wk_target"]) - L.matrix_world.translation).normalized()))
        out["spots"] = {"aim": min(aims), "unseen": [L.visible_camera for L in lights], "fixture": all(L["wk_fixture"] for L in lights),
                        "heads_s": [round(room.local(L.matrix_world.translation)[0], 2) for L in lights],
                        "z": [round(L.matrix_world.translation.z, 2) for L in lights], "energy": [L.data.energy for L in lights],
                        "track": bpy.data.objects["g_track"].data.materials[1].name}
        ped = prims.pedestal("ped", 0.5, 0.4, 1.1, plaque=bpy.data.materials.new("brass"))
        out["ped"] = [list(ped.dimensions), ped["wk_top"], len(ped.data.materials),
                      sum(1 for f in ped.data.polygons if f.material_index == 2)]
        lay = lookdev.laylight("lay", strength=1.2, frost=0.25)
        b = lay.node_tree.nodes["Principled BSDF"]
        out["lay"] = [b.inputs["Emission Strength"].is_linked, bool(lay.get("wk_laylight"))]
        cof = I.coffered_ceiling(room, every=0.5, along=(), span=(-1.0, 1.0), depth=0.03, width=0.02, name="bars")
        cy = [room.local(cof.matrix_world @ v.co)[1] for v in cof.data.vertices]
        out["span"] = [min(cy), max(cy)]
        st = I.floor_strip(room, 2.0, y=0.0, z=5.48, thickness=0.01, name="lay_strip")
        out["strip_z"] = [min(v.co.z for v in st.data.vertices), max(v.co.z for v in st.data.vertices)]
        RESULT = out
    """)
    assert max(res["inv"]) < 1e-6
    s, y, z = res["clamp"]
    assert abs(s - 1.0) < 1e-6 and abs(y - 1.0) < 1e-6 and abs(z - 4.0) < 1e-6
    assert abs(res["floors"][0] - 0.45) < 1e-6 and abs(res["floors"][1] - 0.1) < 1e-6
    y0, y1, z0, z1 = res["pil"]
    assert 2.2 - 0.07 - 0.05 - 0.005 < y0 < 2.2 - 0.07 and 2.2 < y1 < 2.215 and abs(z0) < 1e-6 and abs(z1 - 4.6) < 1e-6
    assert "no shaft" in res["low"] and "two posts" in res["one"]
    lo, hi, has_posts = res["rope"]
    assert has_posts and abs(lo - (0.95 - 0.06 - 0.12 - 0.018)) < 0.01 and abs(hi - (0.95 - 0.06 + 0.018)) < 0.01
    sp = res["spots"]
    assert sp["aim"] > 0.9999 and sp["unseen"] == [False, False] and sp["fixture"]
    assert abs(sp["heads_s"][0]) < 0.1 and abs(sp["heads_s"][1] - 3.5) < 0.1 and sp["energy"] == [120.0, 80.0]
    assert all(4.5 < z_ < 4.9 for z_ in sp["z"]) and sp["track"] == "wk_spot_lens"
    dims, top, nmat, plaque = res["ped"]
    assert abs(dims[2] - 1.1) < 1e-4 and top == 1.1 and nmat == 3 and plaque >= 6
    assert res["lay"] == [True, True]
    assert -1.01 < res["span"][0] and res["span"][1] < 1.01
    assert abs(res["strip_z"][0] - 5.48) < 1e-6 and abs(res["strip_z"][1] - 5.49) < 1e-6


def test_sceneqa_ground_skips_hidden_helpers(tmp_path):
    """sceneqa.ground_objects: a render-hidden mesh (a fracture's cutting solid, a stand-in) is not ground, so it
    adds no smear, contact or burial findings for a surface no frame shows."""
    res = run_blender(tmp_path, """
        from worldkit import prims, sceneqa as Q
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        floor = prims.cube("floor_slab", 4.0, location=(0, 0, -2.0))
        ghost = prims.cube("ghost_slab", 1.0, location=(0, 0, 1.0)); ghost.hide_render = True
        cls = lambda o: "ground"
        RESULT = sorted(o.name for o in Q.ground_objects(bpy.context.scene, cls))
    """)
    assert res == ["floor_slab"]


def test_inverted_qa_judges_closed_parts_only(tmp_path):
    """modeling.closed_volume: the signed volume of a mesh's closed components only. A closed core under an open
    skin (a fracture piece) is judged by its core; a core wound inside out is still caught."""
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import modeling
        def piece(flip):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=0.2)
            if flip:
                bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
            r = bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=0.6)   # a big open skin, facing down
            bmesh.ops.reverse_faces(bm, faces=list({f for v in r["verts"] for f in v.link_faces}))
            bmesh.ops.translate(bm, verts=r["verts"], vec=(0, 0, 0.3))
            me = bpy.data.meshes.new("p"); bm.to_mesh(me); bm.free()
            return me
        good, bad = piece(False), piece(True)
        RESULT = [modeling.signed_volume(good), list(modeling.closed_volume(good)), list(modeling.closed_volume(bad))]
    """)
    whole, (vg, ng), (vb, nb) = res
    assert whole < 0                                   # the whole mesh's sum is fooled by the open skin
    assert abs(vg - 0.008) < 1e-6 and ng == 6 and abs(vb + 0.008) < 1e-6 and nb == 6


def test_eroded_core_stays_out_of_thin_parts(tmp_path):
    """fracture.solid erode: the core keeps out of a part thinner than 2 x erode (a 4 cm rod on a ball: the hall
    statue's chains and crown showed voxel lumps through the skin, 2026-12-07) and stays under the surface; voronoi
    with skin still wears the whole scan, the rod's as skin-only or skin-over-core pieces."""
    res = run_blender(tmp_path, """
        import bmesh
        from mathutils import Vector, Matrix
        from worldkit import fracture
        bm = bmesh.new(); bm.loops.layers.uv.new("UVMap")
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.4, calc_uvs=True)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.02, radius2=0.02, depth=0.6,
                              matrix=Matrix.Translation((0.6, 0.0, 0.0)) @ Matrix.Rotation(1.5708, 4, "Y"))
        me = bpy.data.meshes.new("scan"); bm.to_mesh(me); bm.free()
        me.materials.append(bpy.data.materials.new("stone"))
        scan = bpy.data.objects.new("scan", me); bpy.context.scene.collection.objects.link(scan)
        bpy.context.view_layer.update()
        core = fracture.solid(scan, voxel=0.02, erode=0.03)
        xs = [v.co.x for v in core.data.vertices]
        rs = [v.co.length for v in core.data.vertices]
        plain = fracture.solid(scan, voxel=0.02, name="plain")
        in_rod_plain = sum(1 for v in plain.data.vertices if v.co.x > 0.45)
        pieces = fracture.voronoi(scan, n=16, seed=1, inside=bpy.data.materials.new("cut"), voxel=0.02, solidify=True,
                                  keep_original=True)
        skin_ref = sum(f.area for f in me.polygons)
        bpy.context.view_layer.update()
        rod_skin = sum(f.area for p in pieces for f in p.data.polygons if f.material_index == 0
                       and (p.matrix_world @ f.center).x > 0.5)
        from worldkit import modeling
        ball = modeling.closed_volume(core.data)[0]
        RESULT = {"max_x": max(xs), "max_r": max(rs), "plain_rod": in_rod_plain, "ball": ball,
                  "skin": sum(p["wk_skin_area"] for p in pieces) / skin_ref, "rod_skin": rod_skin,
                  "n": len(pieces)}
    """)
    assert res["plain_rod"] > 0                       # without erosion the voxel core fills the rod
    assert res["max_x"] < 0.45 and res["max_r"] < 0.43, res   # opened: none along the rod, the ball whole
    assert res["ball"] > 0.85 * 4 / 3 * 3.14159265 * 0.4 ** 3, res
    assert 0.97 < res["skin"] < 1.03 and res["rod_skin"] > 0.03 and res["n"] >= 10, res   # the rod: skin only


def test_plain_material_spares_clear_glass(tmp_path):
    """sceneqa._is_default_grey: a Principled left at the default grey is plain; the same with transmission is a
    scan's clear glass (the pillar tide's lamp, the escher clock: flagged in the ring check, 2026-12-07)."""
    res = run_blender(tmp_path, """
        from worldkit import sceneqa as Q
        def mat(n, tw):
            m = bpy.data.materials.new(n); m.use_nodes = True
            m.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = tw
            return m
        RESULT = [Q._is_default_grey(mat("grey", 0.0)), Q._is_default_grey(mat("glass", 1.0))]
    """)
    assert res == [True, False]
