"""Rooms that breathe and rooms with many gravities, in Blender: a fluted column, a real flight with its
landing and balustrade, a free-standing panelled door, set pieces standing on any surface of a room and locking
into place, a floor with slots, and columns sliding out of them in a periodic wave. Skipped without Blender."""
import math
from test_blender_motion import run_blender


def test_column_stair_and_doorway(tmp_path):
    """prims.column: base, fluted shaft and capital within its height and its capital's abacus wider than the
    shaft; interiors.stair: the landing at steps * rise, a closed mass, rails over the nosings, no rails when
    asked; interiors.doorway: a leaf hinged at the -X jamb, open toward -Y."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import prims, interiors
        col = prims.column("col", 3.0, 0.22)
        zs = [v.co.z for v in col.data.vertices]
        rs = [math.hypot(v.co.x, v.co.y) for v in col.data.vertices if 1.0 < v.co.z < 2.0]
        top_w = max(abs(v.co.x) for v in col.data.vertices if v.co.z > 2.98)
        smooth = prims.column("plain", 2.0, 0.2, flute_depth=0.0, base=False, capital=False)
        st = interiors.stair("st", steps=6, rise=0.18, going=0.3, width=1.0, landing=0.9, rails="both")
        bare = interiors.stair("bare", steps=6, rise=0.18, going=0.3, width=1.0, landing=0.9, rails="")
        top = st["wk_stair"]["top"]
        sz = max(v.co.z for v in st.data.vertices)
        bz = max(v.co.z for v in bare.data.vertices)
        sx = max(v.co.x for v in st.data.vertices)
        sy = max(abs(v.co.y) for v in st.data.vertices)
        mz = min(v.co.z for v in st.data.vertices)
        fr, leaf = interiors.doorway("door", width=0.9, height=2.1, open_deg=60)
        bpy.context.view_layer.update()
        free = leaf.matrix_world @ Vector((max(v.co.x for v in leaf.data.vertices), 0.0, 1.0))
        RESULT = {"z": [min(zs), max(zs)], "r": [min(rs), max(rs)], "top_w": top_w,
                  "plain_r": [min(math.hypot(v.co.x, v.co.y) for v in smooth.data.vertices if 0.5 < v.co.z < 1.5),
                              max(math.hypot(v.co.x, v.co.y) for v in smooth.data.vertices if 0.5 < v.co.z < 1.5)],
                  "top": top, "sz": sz, "bz": bz, "sx": sx, "sy": sy, "mz": mz,
                  "hinge": list(leaf.matrix_world.translation), "free": list(free),
                  "leaf_parent": leaf.parent.name}
    """)
    assert abs(res["z"][0]) < 1e-6 and abs(res["z"][1] - 3.0) < 1e-6
    r0, r1 = res["r"]
    assert 0.17 < r0 < r1 <= 0.221 and r1 - r0 > 0.012          # fluted: grooves cut into the shaft
    assert res["top_w"] > 0.25                                 # the abacus overhangs the shaft
    p0, p1 = res["plain_r"]
    assert p1 - p0 < 0.03                                      # unfluted, only the entasis
    assert abs(res["top"] - 1.08) < 1e-6 and res["mz"] > -1e-6
    assert abs(res["sz"] - (1.08 + 0.9 + 0.14)) < 0.02 and res["bz"] < 1.08 + 0.1   # newels over the rail; none bare
    assert abs(res["sx"] - (5 * 0.3 + 0.9)) < 0.02 and 0.55 < res["sy"] < 0.62
    assert abs(res["hinge"][0] + 0.446) < 0.01 and res["free"][1] < -0.6 and res["leaf_parent"] == "door"


def test_surfaces_as_floors(tmp_path):
    """Segment.surface_matrix: each surface's up points into the room (floor +Z, ceiling -Z, the walls toward
    the axis), local X along +s, on a ring too; on_surface stands a piece there and turns it into place."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import interiors, loops
        room = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.3, name="r")
        out = {}
        for surf, u in (("floor", 0.5), ("ceiling", -0.5), ("-y", 2.0), ("+y", 3.0)):
            m = room.surface_matrix(surf, 1.0, u, 0.1)
            p = m.translation
            up = m.to_3x3() @ Vector((0, 0, 1))
            x = m.to_3x3() @ Vector((1, 0, 0))
            axis, _ = room.frame(room._s_of(p), 0.0, 2.75)
            t = (room.frame(1.01, 0, 0)[0] - room.frame(0.99, 0, 0)[0]).normalized()
            out[surf] = {"up_in": (axis - p).normalized().dot(up), "x_t": x.dot(t), "local": list(room.local(p)),
                         "det": m.to_3x3().determinant()}
        piece = bpy.data.objects.new("piece", bpy.data.meshes.new("piece"))
        bpy.context.scene.collection.objects.link(piece)
        piece.location = (1.0, 0.0, 0.5)
        tt = interiors.on_surface(room, [piece], "-y", 0.0, 2.0, turn=1.2, gate="max(0, cos(p))**4", N=240,
                                  name="set")
        sc = bpy.context.scene
        def at(f):
            sc.frame_set(f)
            return [list(piece.matrix_world.translation), tt.rotation_euler.z]
        import bmesh
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 2.4, v.co.y * 0.8, (v.co.z + 0.5) * 0.6))     # a 2.4 m flat piece
        me = bpy.data.meshes.new("slab"); bm.to_mesh(me); bm.free()
        slab = bpy.data.objects.new("slab", me); bpy.context.scene.collection.objects.link(slab)
        tt2 = interiors.on_surface(room, [slab], "+y", 1.0, 2.5, turn=1.0, gate="max(0, cos(p))", N=240,
                                   name="outer")
        deepest = -9.0
        for fr in (1, 31, 61, 91, 121):
            sc.frame_set(fr)
            for v in slab.data.vertices:
                deepest = max(deepest, room.local(slab.matrix_world @ v.co)[1] - 2.2)
        RESULT = {"s": out, "locked": at(1), "turned": at(121), "back": at(241), "outer": [deepest, tt2["wk_lift"]]}
    """)
    for surf, d in res["s"].items():
        assert d["up_in"] > 0.6 and d["x_t"] > 0.999 and abs(d["det"] - 1) < 1e-6, (surf, d)
    assert abs(res["s"]["floor"]["local"][2] - 0.1) < 1e-6 and abs(res["s"]["ceiling"]["local"][2] - 5.4) < 1e-6
    assert abs(res["s"]["-y"]["local"][1] + 2.1) < 1e-6 and abs(res["s"]["+y"]["local"][1] - 2.1) < 1e-6
    (p_l, z_l), (p_t, z_t), (p_b, z_b) = res["locked"], res["turned"], res["back"]
    assert abs(z_l) < 1e-4 and abs(z_t - 1.2) < 1e-4 and abs(z_b - z_l) < 1e-6
    # on the -y wall the piece stands 0.5 m off the wall: its local Z is the wall's up (toward +y)
    import math
    assert abs(math.dist(p_l, p_b)) < 1e-6 and math.dist(p_l, p_t) > 0.5
    deepest, lift = res["outer"]
    assert deepest <= 1e-4 and 0.03 < lift < 0.06, res["outer"]          # off the concave wall at every turn


def test_slotted_deck_and_pistons(tmp_path):
    """slotted_deck: a ray down a slot reaches the pit's bottom, beside it the deck; shell(omit=) leaves the floor
    out. piston_field: each column shows travel within its range, hangs from the ceiling flipped, peaks with the
    gate and repeats every N frames."""
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        from worldkit import interiors, prims
        room = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.0, name="r")
        sh = room.shell([None, None, None], omit=("floor",))
        shell_floor = sum(1 for f in sh.data.polygons if abs(f.normal.z) > 0.9 and f.center.z < 0.1)
        holes = [(-2.0, 0.9, 0.6, 0.6), (1.0, -1.0, 0.6, 0.6)]
        deck = interiors.slotted_deck(room, holes, pit=0.4, collection=bpy.context.scene.collection,
                                      light={"energy": 20.0, "gate": "max(0, cos(p))", "rest": 0.25, "N": 240})
        lights = [o for o in deck.children if o.type == "LIGHT"]
        from worldkit import modeling
        razor = modeling.hard_share(deck.data)
        sc0 = bpy.context.scene
        sc0.frame_set(1); e_peak = lights[0].data.energy
        sc0.frame_set(121); e_rest = lights[0].data.energy
        bpy.context.view_layer.update()
        l_z = [round(o.matrix_world.translation.z, 4) for o in lights]
        try:
            interiors.slotted_deck(room, holes, pit=0.4, light={"depth": 0.5}, name="bad")
            bad_depth = None
        except ValueError as e:
            bad_depth = str(e)
        ceil = interiors.slotted_deck(room, [(0.0, 0.0, 0.6, 0.6)], surface="ceiling", pit=0.4)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        def hit(ob, p, d):
            t = BVHTree.FromObject(ob, dg)
            loc, n, i, dist = t.ray_cast(ob.matrix_world.inverted() @ Vector(p), Vector(d))
            return None if loc is None else [(ob.matrix_world @ loc).z, ob.data.polygons[i].material_index]
        pa = room.frame(-2.0, 0.9, 1.0)[0]
        pb = room.frame(-3.0, 0.9, 1.0)[0]
        pc = room.frame(0.0, 0.0, 1.0)[0]
        unit = prims.column("unit", 3.0, 0.22)
        spots = [(-2.0, 0.9, "floor", 0.0), (0.0, 0.0, "ceiling", math.pi)]
        f = interiors.piston_field(room, spots, unit, 240, 3.0, travel=(0.3, 2.4), laps=2, wavelength=6.0,
                                   gate="max(0, cos(p))**2", rest=0.3)
        sc = bpy.context.scene
        def tops(fr):
            sc.frame_set(fr)
            ev = f.evaluated_get(bpy.context.evaluated_depsgraph_get())
            out = []
            for ins in bpy.context.evaluated_depsgraph_get().object_instances:
                if ins.is_instance and ins.parent and ins.parent.original == f:
                    m = ins.matrix_world
                    a, b = (m @ Vector((0, 0, 0))).z, (m @ Vector((0, 0, 3.0))).z
                    out.append([a, b])
            return sorted(out)
        RESULT = {"lights": [len(lights), e_peak, e_rest, l_z, lights[0].visible_camera, bad_depth],
                  "shell_floor": shell_floor, "in_slot": hit(deck, pa, (0, 0, -1)), "beside": hit(deck, pb, (0, 0, -1)),
                  "ceil_slot": hit(ceil, pc, (0, 0, 1)), "mats": len(deck.data.materials),
                  "t": {fr: tops(fr) for fr in (1, 31, 61, 121, 241)}, "razor": razor}
    """)
    n, e_peak, e_rest, l_z, seen, bad = res["lights"]
    assert n == 2 and abs(e_peak - 20.0) < 1e-3 and abs(e_rest - 5.0) < 1e-3 and not seen   # one per slot, gated
    assert all(abs(z + 0.15) < 1e-4 for z in l_z) and bad and "outside" in bad              # inside its pit
    assert res["shell_floor"] == 0
    assert res["razor"] < 0.05, res["razor"]                   # the kerbs' edges eased (asset QA razor_edges)
    assert res["in_slot"] is not None and abs(res["in_slot"][0] + 0.4) < 1e-4   # down the slot: the pit's bottom
    assert res["beside"] is not None and abs(res["beside"][0]) < 1e-4            # beside it: the deck
    assert res["ceil_slot"] is not None and abs(res["ceil_slot"][0] - 5.9) < 1e-4
    t = res["t"]
    for fr, pair in t.items():
        assert len(pair) == 2, (fr, pair)
        floor_one = min(pair, key=lambda ab: ab[0])
        ceil_one = max(pair, key=lambda ab: ab[0])
        shown_f = floor_one[1]                                 # its top over the floor
        shown_c = 5.5 - ceil_one[1]                            # flipped: its "top" hangs below the ceiling
        assert 0.3 - 1e-4 <= shown_f <= 2.4 + 1e-4 and 0.3 - 1e-4 <= shown_c <= 2.4 + 1e-4, (fr, pair)
        assert ceil_one[0] > 5.5 + 0.5                          # its foot is up in the ceiling's pit and behind
    assert t["1"] == t["241"]
    assert len({round(min(t[k], key=lambda ab: ab[0])[1], 3) for k in t}) > 2   # it moves


def test_clock_hands_run_backwards(tmp_path):
    """clock_hands: each hand turns its whole number of turns per loop about the axis across the face, the right
    way seen from the front (the side the hands are on), and is back at its start after N frames; a hand off the
    centre raises."""
    res = run_blender(tmp_path, """
        import math, bmesh
        from mathutils import Vector
        from worldkit import interiors, prims
        root = bpy.data.objects.new("clock", None); bpy.context.scene.collection.objects.link(root)
        body = prims.cylinder("clock_body", (0, 0.02, 0), (0, -0.02, 0), 0.16)
        body.parent = root; body["wk_part"] = "clock_body"
        hands = {}
        for nm, ln in (("clock_hour_hand", 0.07), ("clock_minute_hand", 0.12)):
            bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co = Vector((v.co.x * 0.01, v.co.y * 0.004 - 0.03, (v.co.z + 0.5) * ln))   # in front (-y)
            me = bpy.data.meshes.new(nm); bm.to_mesh(me); bm.free()
            h = bpy.data.objects.new(nm, me); bpy.context.scene.collection.objects.link(h)
            h.parent = root; h["wk_part"] = nm; hands[nm] = h
        interiors.clock_hands(root, 240, turns={"hour": -1, "minute": -12}, start=1)
        sc = bpy.context.scene
        def tip(f, nm):
            sc.frame_set(f)
            h = hands[nm]
            return list(h.matrix_world @ Vector((0, 0, 0.1)))
        got = {"h0": tip(1, "clock_hour_hand"), "h1": tip(61, "clock_hour_hand"),
               "hN": tip(241, "clock_hour_hand"), "m": [tip(f, "clock_minute_hand") for f in (1, 6, 241)]}
        bad = None
        try:
            hands["clock_hour_hand"].driver_remove("rotation_euler")
            hands["clock_hour_hand"].location.x = 0.1
            interiors.clock_hands(root, 240, turns={"hour": -1})
        except ValueError as e:
            bad = str(e)
        hands["clock_hour_hand"].location.x = 0.0
        RESULT = dict(got, bad=bad)
    """)
    import math
    h0, h1, hN = res["h0"], res["h1"], res["hN"]
    # seen from the front (-y, looking +y: +x to the right), a backward quarter turn takes 12 o'clock to 9
    # o'clock: the viewer's left, world -x
    assert abs(h0[0]) < 1e-4 and h0[2] > 0.09
    assert h1[0] < -0.09 and abs(h1[2]) < 1e-3, h1
    assert math.dist(h0, hN) < 1e-4 and math.dist(res["m"][0], res["m"][2]) < 1e-4
    assert res["m"][1][0] < -0.05                          # the minute hand moves 12x faster, the same way
    assert res["bad"] and "off the face" in res["bad"]


def test_slot_lights_round_a_column(tmp_path):
    """A slot a column fills: a centre slot light sits inside the column (sceneqa light_buried names it), the
    corner lights (light at='corners') sit in the open, four a slot, each a quarter of the energy; a light inside
    its own lamp's glass, a candle's flame or a room is not buried; a bad `at` or an inset past the slot's half raises."""
    res = run_blender(tmp_path, """
        from worldkit import interiors, prims, sceneqa
        sc = bpy.context.scene
        room = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.0, name="r")
        sh = room.shell([None, None, None], omit=("floor",))
        sh["wk_enclosure"] = True
        holes = [(0.0, 0.0, 0.5, 0.5)]
        mid = interiors.slotted_deck(room, holes, pit=0.5, name="mid", light={"energy": 20.0, "depth": 0.18})
        cor = interiors.slotted_deck(room, [(3.0, 0.0, 0.5, 0.5)], pit=0.5, name="cor",
                                     light={"energy": 20.0, "depth": 0.18, "at": "corners"})
        for s_ in (0.0, 3.0):
            p, yaw = room.frame(s_, 0.0, -1.5)
            c = prims.column(f"col{s_}", 3.0, 0.2)
            c.location = p
        bulb = None
        glass = bpy.data.materials.new("glass"); glass.use_nodes = True
        glass.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
        if bulb is None:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=room.frame(-3.0, 0.0, 2.0)[0])
            bulb = bpy.context.active_object
        bulb.data.materials.append(glass)
        ld = bpy.data.lights.new("bulb_light", "POINT"); ld.energy = 10
        bl = bpy.data.objects.new("bulb_light", ld); sc.collection.objects.link(bl)
        bl.location = bulb.location
        stick = prims.column("stick", 0.3, 0.02, base=False, capital=False)
        stick.location = room.frame(-4.0, 0.0, 1.0)[0]
        interiors.candle(stick, energy=5.0, name="cand")
        bpy.context.view_layer.update()
        buried = {L.name: (name, sh_) for L, name, sh_ in sceneqa.buried_lights(sc)}
        cl = [o for o in cor.children if o.type == "LIGHT"]
        errs = []
        for kw in ({"at": "ring"}, {"at": "corners", "inset": 0.3}):
            try:
                interiors.slotted_deck(room, holes, pit=0.5, name="bad", light=dict(kw, energy=1.0))
            except ValueError as e:
                errs.append(str(e))
        RESULT = {"buried": buried, "corners": [len(cl), [o.data.energy for o in cl]],
                  "mid": [o.name for o in mid.children if o.type == "LIGHT"], "errs": errs}
    """)
    buried, (n, es) = res["buried"], res["corners"]
    assert res["mid"][0] in buried and buried[res["mid"][0]][0] == "col0.0", buried
    assert not any(k.startswith("cor_slot") for k in buried), buried            # the corners are in the open
    assert "bulb_light" not in buried, buried                                  # glass is looked through
    assert "cand_light" not in buried, buried                                  # so is a flame (no shadow)
    assert n == 4 and all(abs(e - 5.0) < 1e-6 for e in es)
    assert len(res["errs"]) == 2 and "'ring'" in res["errs"][0] and "inset" in res["errs"][1]


def test_door_onto_the_sky(tmp_path):
    """lookdev.sky_portal: a photographed sky through a surface, seen along the view in the object's own frame,
    held at `level` x the horizon band's median, the sun clamped; its mean colour kept. doorway(beyond=,
    beyond_light=, sway=): a shadowless pane filling the opening, area lights shining out of it both ways (or
    one side, all the energy) in the sky's colour, unseen; the leaf stirs round open_deg, periodic; bad sways raise."""
    res = run_blender(tmp_path, """
        import math, os
        from mathutils import Vector
        from worldkit import interiors, lookdev
        w, h = 64, 32
        img = bpy.data.images.new("sky", w, h, float_buffer=True)
        px = []
        for r in range(h):
            el = (r + 0.5) / h * 180 - 90
            for c in range(w):
                if el < 0:
                    px += [0.05, 0.05, 0.05, 1]
                elif r == h - 6 and c == 10:
                    px += [500.0, 450.0, 400.0, 1]               # the sun
                else:
                    px += [0.2, 0.4, 1.0, 1]
        img.pixels[:] = px
        path = os.path.join(os.getcwd(), "sky_test.hdr") if os.access(os.getcwd(), os.W_OK) else "/tmp/sky_test.hdr"
        img.filepath_raw, img.file_format = path, "HDR"
        img.save()
        med, col = lookdev.sky_stats(path)
        m = lookdev.sky_portal("door_sky", path, level=0.9, clamp=2.5)
        nodes = {n.bl_idname: n for n in m.node_tree.nodes}
        vt = nodes["ShaderNodeVectorTransform"]
        fr, leaf = interiors.doorway("door", width=0.8, height=2.0, open_deg=60, beyond=m,
                                     beyond_light={"energy": 40.0, "subject": "landing"}, sway=(0.12, 3, 0.0), N=240)
        sc = bpy.context.scene
        def rz(f):
            sc.frame_set(f)
            return leaf.rotation_euler.z
        bpy.context.view_layer.update()
        pane = bpy.data.objects[fr["wk_beyond"]]
        lights = [o for o in fr.children if o.type == "LIGHT"]
        shine = sorted(round((o.matrix_world.to_3x3() @ Vector((0, 0, -1))).y, 4) for o in lights)
        one, _l = interiors.doorway("one", beyond=m, beyond_light={"energy": 30.0, "sides": ("+",)})
        bpy.context.view_layer.update()
        ones = [[o.data.energy, round((o.matrix_world.to_3x3() @ Vector((0, 0, -1))).y, 4)] for o in one.children
                if o.type == "LIGHT"]
        errs = []
        for kw in ({"sway": (1.2, 3, 0.0), "N": 240}, {"sway": (0.1, 3, 0.0)}, {"sway": (0.1, 2.5, 0.0), "N": 240},
                   {"beyond_light": {"energy": 1.0, "sides": ("up",)}}):
            try:
                interiors.doorway("bad", open_deg=60, **kw)
            except ValueError as e:
                errs.append(str(e))
        RESULT = {"med": med, "col": list(col), "sky": [m.get("wk_sky_portal"), vt.convert_from, vt.convert_to,
                  nodes["ShaderNodeEmission"].inputs["Strength"].default_value],
                  "pane": [pane.parent.name, pane.visible_shadow, list(pane.dimensions)],
                  "lights": [len(lights), [o.data.energy for o in lights], shine, [o.visible_camera for o in lights],
                             list(lights[0].data.color), [o.get("worldkit_card_subject") for o in lights]],
                  "rz": [rz(1), rz(21), rz(241)], "errs": errs, "ones": ones}
    """)
    lum = 0.2126 * 0.2 + 0.7152 * 0.4 + 0.0722 * 1.0
    assert abs(res["med"] - lum) < 0.01 * lum                             # the sun does not move it (RGBE: 1 %)
    c = res["col"]
    assert abs(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] - 1.0) < 1e-3 and c[2] > 2 * c[0]   # blue, no sun
    assert res["sky"][:3] == [True, "WORLD", "OBJECT"] and abs(res["sky"][3] - 0.9) < 1e-6
    par, shadow, dims = res["pane"]
    assert par == "door" and not shadow and abs(dims[0] - 0.8) < 1e-4 and abs(dims[2] - 2.0) < 1e-4
    n, es, shine, cam, colour, subj = res["lights"]
    assert subj == ["landing", "landing"]                                   # weighed against what it lights
    assert n == 2 and es == [20.0, 20.0] and shine == [-1.0, 1.0] and not any(cam)
    assert colour[2] > colour[0] and abs(max(colour) - 1.0) < 1e-6          # the sky's colour
    r1, r21, r241 = res["rz"]
    assert abs(r1 + math.radians(60)) < 1e-4 and abs(r21 - (r1 + 0.12)) < 1e-3 and abs(r241 - r1) < 1e-6
    errs = res["errs"]
    assert len(errs) == 4 and "shuts" in errs[0] and "N" in errs[1] and "whole" in errs[2] and "sides" in errs[3]
    assert res["ones"] == [[30.0, 1.0]]                                     # one side: all of it, away from the leaf


def test_set_views_leave_the_studio_out(tmp_path):
    """modeling.render_views: a set seen from inside (review cameras) renders lit by its own lights on its own
    floor, without the studio's grey slab (it z-fought the room's floor and filled the slots of a slotted floor)
    or its key / fill / rim; a prop keeps them."""
    res = run_blender(tmp_path, f"""
        from worldkit import interiors, modeling as M, prims
        sc = bpy.context.scene
        room = bpy.data.collections.new(M.PREFIX + "room"); sc.collection.children.link(room)
        seg = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.0, name="r")
        seg.shell([None, None, None], collection=room)
        interiors.review_cameras(seg, collection=room)
        prop = bpy.data.collections.new(M.PREFIX + "box"); sc.collection.children.link(prop)
        prims.cube("box", size=1.0, location=(0, 0, 0.5)).users_collection[0].objects.unlink(bpy.data.objects["box"])
        prop.objects.link(bpy.data.objects["box"])
        out = {str(tmp_path / "views")!r}
        M.render_views("room", out, dry=True)
        in_set = sorted((o.name, o.hide_render) for o in sc.objects if o.get("wk_studio"))
        M.render_views("box", out, dry=True)
        in_prop = sorted((o.name, o.hide_render) for o in sc.objects if o.get("wk_studio"))
        RESULT = {{"set": in_set, "prop": in_prop}}
    """)
    s, p = dict(res["set"]), dict(res["prop"])
    assert s["wk_studio_floor"] and s["wk_key"] and s["wk_fill"] and s["wk_rim"] and not s["wk_cam"], s
    assert not any(p.values()), p
