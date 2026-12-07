"""worldkit.life in Blender: props rock, sway, spin and bob about their own base / top / centre, a critter scurries
along the room facing where it runs, insects circle a lamp outside its bounds, steam rises; every motion comes
back exactly after the loop (loops.check), and clutter.scatter keeps the room each motion sweeps clear and
standing on the floor. Skipped without Blender."""
import math

from test_blender_motion import run_blender

SETUP = """
        import bmesh, math
        from mathutils import Vector
        from worldkit import clutter, interiors, life, loops
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc = bpy.context.scene
        N = 240
        sc.frame_start, sc.frame_end = 1, N

        def box(name, sx, sy, sz, at=(0, 0, 0)):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co = Vector((v.co.x * sx, v.co.y * sy, (v.co.z + 0.5) * sz))
            me = bpy.data.meshes.new(name)
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new(name, me)
            sc.collection.objects.link(ob)
            ob.location = at
            return ob

        def corners(ob):
            out = []
            for o in [ob] + list(ob.children_recursive):
                if o.type == "MESH":
                    out += [list(o.matrix_world @ Vector(c)) for c in o.bound_box]
            return out

        def aabb(ob):
            cs = corners(ob)
            return [min(c[i] for c in cs) for i in range(3)], [max(c[i] for c in cs) for i in range(3)]

        def over(frames, fn):
            out = []
            for f in frames:
                sc.frame_set(f)
                bpy.context.view_layer.update()
                out.append(fn())
            sc.frame_set(1)
            return out
"""


def test_prop_motions_pivot_where_they_should_and_loop(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        chair = box("chair", 0.6, 0.9, 1.0, at=(0, 0, 0))
        chair.data.transform(__import__("mathutils").Matrix.Translation((0.3, -0.2, 0.4)))   # origin off its base
        chair.location = (0.0, 0.0, -0.4)                     # its base back at z 0
        life.rock(chair, N, amp=0.12, laps=5)
        sign = box("sign", 0.5, 0.04, 0.3, at=(3, 0, 1.5))
        life.sway(sign, N, amp=0.1, laps=7, axes="y")
        fan = box("fan", 1.2, 0.1, 0.05, at=(6, 0, 2.5))
        life.spin(fan, N, laps=7)
        lamp = box("lamp", 0.2, 0.2, 0.3, at=(9, 0, 0))
        life.bob(lamp, N, amp=0.05, laps=3)
        frames = list(range(1, N + 1, 7))
        ch = over(frames, lambda: aabb(chair))
        sg = over(frames, lambda: aabb(sign))
        fa = over(frames, lambda: [list(fan.matrix_world.col[0])[:3], aabb(fan)])
        lp = over(frames, lambda: aabb(lamp)[0][2])
        RESULT = {"loop": [list(map(str, r)) for r in loops.check(sc, N, 1)], "chair": ch, "sign": sg, "fan": fa,
                  "lamp": lp}
    """)
    assert res["loop"] == []
    tilt = 0.0
    for lo, hi in res["chair"]:                                 # rolls on its rockers: never into the floor
        assert lo[2] > -0.012, lo
        tilt = max(tilt, hi[1] - lo[1] - 0.9)
    assert tilt > 0.05                                         # and it does rock
    for lo, hi in res["sign"]:                                 # about its top, along the wall (x) only
        assert abs(hi[2] - 1.8) < 0.03 and hi[1] - lo[1] < 0.06, (lo, hi)
    assert max(hi[0] - lo[0] for lo, hi in res["sign"]) > 0.52
    xs = [round(math.degrees(math.atan2(c[1], c[0]))) % 360 for c, _ in res["fan"]]
    assert len(set(xs)) > 10                                   # it turns
    for _c, (lo, hi) in res["fan"]:
        assert abs(lo[2] - 2.5) < 1e-3 and abs((lo[0] + hi[0]) / 2 - 6) < 1e-3   # about its centre, in place
    assert max(res["lamp"]) - min(res["lamp"]) > 0.08



def test_scurry_runs_along_the_room_facing_its_way(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        room = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.4, name="r")
        room.shell([None, None, None])
        rat = box("rat", 0.08, 0.25, 0.08)                     # its nose -y (the long axis)
        M = room.surface_matrix("floor", 1.0, 1.5, 0.0)
        rat.matrix_world = M
        runner = life.scurry(rat, room, N, run=1.2, laps=3, front="-y")
        frames = list(range(1, N + 1, 3))

        def state():
            c = rat.matrix_world.translation
            L = room.local(c)
            nose = (rat.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
            ahead = (room.frame(L[0] + 0.01, L[1], 0)[0] - room.frame(L[0], L[1], 0)[0]).normalized()
            return [L[0], L[1], aabb(rat)[0][2], nose.dot(ahead), list(c)]
        st = over(frames, state)
        RESULT = {"loop": [list(map(str, r)) for r in loops.check(sc, N, 1)], "st": st}
    """)
    assert res["loop"] == []
    st = res["st"]
    ss = [s for s, *_ in st]
    ends = [st[ss.index(min(ss))][4], st[ss.index(max(ss))][4]]
    run = sum((a - b) ** 2 for a, b in zip(*ends)) ** 0.5
    assert 1.15 < run < 1.21 and max(ss) < 1.6 and min(ss) > 0.4, (run, min(ss), max(ss))   # its 1.2 m run
    for i in range(1, len(st)):
        assert abs(st[i][1] - 1.5) < 0.03 and abs(st[i][2]) < 0.01, st[i]                   # along, on the floor
        ds = st[i][0] - st[i - 1][0]
        if abs(ds) > 0.02:                                   # dashing: nose where it runs
            assert st[i][3] * (1 if ds > 0 else -1) > 0.9, (ds, st[i])
    rest = sum(1 for i in range(1, len(st)) if abs(st[i][0] - st[i - 1][0]) < 1e-3)
    assert rest >= len(st) // 5                              # it pauses at the ends


def test_swarm_circles_outside_the_lamp_and_fireflies_blink(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        lamp = box("lamp", 0.3, 0.3, 0.4, at=(0, 0, 2.0))
        moths = life.swarm(lamp, N, n=6, kind="moth", seed=3)
        flies = life.swarm((5.0, 0.0, 1.0), N, n=8, kind="firefly", radius=(1.5, 1.0, 0.4), seed=4)
        pole = box("pole", 0.2, 0.2, 4.0, at=(0, 5, 0))            # a street lamp: its bulb up a tall pole
        bulb = bpy.data.objects.new("bulb", bpy.data.lights.new("bulb", "POINT"))
        sc.collection.objects.link(bulb)
        bulb.parent = pole
        bulb.location = (0, 0, 3.6)
        round_bulb = life.swarm(bulb, N, n=5, kind="moth", core=0.3, seed=5)
        frames = list(range(1, N + 1, 5))
        bugs = [o for o in moths.children]
        dist = over(frames, lambda: [(o.matrix_world.translation - Vector((0, 0, 2.2))).length for o in bugs])
        ff = [o for o in flies.children]
        glow = over(frames, lambda: [o["wk_glow"] for o in ff])
        far = over(frames, lambda: [max(abs(o.matrix_world.translation.x - 5.0) / 1.5,
                                        abs(o.matrix_world.translation.z - 1.0) / 0.4) for o in ff])
        bd = over(frames, lambda: [(o.matrix_world.translation - Vector((0, 5, 3.6))).length
                                   for o in round_bulb.children])
        from worldkit import modeling
        mats = {}
        for o in list(moths.children_recursive) + list(flies.children_recursive):
            m = o.active_material
            bs = m.node_tree.nodes["Principled BSDF"]
            mats[m.name] = {"uniform": modeling.uniform_albedo(m), "hot": bool(m.get("wk_hot")),
                            "glows": bs.inputs["Emission Strength"].is_linked
                                     or bs.inputs["Emission Strength"].default_value > 0}
        RESULT = {"loop": [list(map(str, r)) for r in loops.check(sc, N, 1)], "dist": dist, "glow": glow, "bd": bd,
                  "mats": mats,
                  "far": far, "fx": all(o.get("wk_fx") for o in moths.children_recursive),
                  "n": [len(bugs), len(ff)]}
    """)
    assert res["loop"] == [] and res["fx"] and res["n"] == [6, 8]
    core = (0.3 ** 2 + 0.3 ** 2 + 0.4 ** 2) ** 0.5 / 2         # the lamp's bounding sphere
    for row in res["dist"]:
        assert min(row) > core + 0.02, row                    # never into the lamp
        assert max(row) < core + 0.08 + 0.6, row               # but round it
    assert max(max(r) for r in res["far"]) < 1.05
    for row in res["bd"]:                                      # round the bulb (shade 0.3 m), not the 4 m pole
        assert 0.38 - 1e-3 < min(row) and max(row) < 1.2, row
    for name, m in res["mats"].items():                       # asset QA: never one colour; only bodies glow
        assert not m["uniform"], name
        assert m["glows"] == ("firefly_body" in name) and m["hot"] == m["glows"], (name, m)
    assert any("wing" in n for n in res["mats"])
    g = [v for row in res["glow"] for v in row]
    assert max(g) > 20 and min(g) < 1                          # they blink


def test_steam_is_an_effect_that_loops(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        st = life.steam((0, 0, 1.0), N, height=0.5)
        m = st.active_material
        clock = [n for n in m.node_tree.nodes if n.name == "wk_loop_clock"][0]
        vals = over([1, N // 2, N + 1], lambda: clock.outputs[0].default_value)
        RESULT = {"loop": [list(map(str, r)) for r in loops.check(sc, N, 1)], "fx": bool(st.get("wk_fx")),
                  "vol": m.node_tree.nodes["Material Output"].inputs["Volume"].is_linked, "clock": vals,
                  "solid": clutter.solid(st)}
    """)
    assert res["loop"] == [] and res["fx"] and res["vol"] and not res["solid"]
    assert abs(res["clock"][0]) < 1e-6 and 0.4 < res["clock"][1] < 0.6


def test_scatter_keeps_the_room_a_motion_sweeps(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        room = interiors.Segment(10.0, 4.0, 3.0, name="r")
        room.shell([None, None, None])
        block = box("block", 1.0, 1.0, 1.0)
        room.place(block, 0.0, -1.2, 0.0)
        kit = [{"make": lambda n: box(n, 0.6, 0.8, 1.0), "name": "rocker", "where": "wall", "weight": 2,
                "life": {"kind": "rock", "amp": 0.15, "laps": 4}},
               {"make": lambda n: box(n, 0.08, 0.25, 0.08), "name": "rat", "weight": 2,
                "life": {"kind": "scurry", "run": 1.5, "laps": 3}},
               {"make": lambda n: box(n, 0.5, 0.5, 0.5), "name": "crate", "weight": 3}]
        placed = clutter.scatter(room, kit, 14, seed=7, N=N, start=1, lane=(0.5, 0.0, 2.8))
        frames = list(range(1, N + 1, 6))
        boxes = over(frames, lambda: [aabb(o) for o in placed])
        names = [o["wk_clutter"] for o in placed]
        try:
            clutter.scatter(room, kit, 2, seed=1)
            err = None
        except ValueError as e:
            err = str(e)
        RESULT = {"loop": [list(map(str, r)) for r in loops.check(sc, N, 1)], "boxes": boxes, "names": names,
                  "block": aabb(block), "err": err}
    """)
    assert res["loop"] == [] and "give N" in (res["err"] or "")
    names = res["names"]
    assert "rocker" in names and "rat" in names, names
    blo, bhi = res["block"]
    for row in res["boxes"]:
        for i, (lo, hi) in enumerate(row):
            assert lo[2] > -0.015 and hi[2] < 3.0, (names[i], lo)                      # in the room, not the floor
            assert -2.0 - 1e-3 < lo[1] and hi[1] < 2.0 + 1e-3, (names[i], lo, hi)
            assert not all(lo[k] < bhi[k] - 1e-3 and blo[k] < hi[k] - 1e-3 for k in range(3)), names[i]
            for j in range(i + 1, len(row)):                                           # never into each other
                a, b = row[i], row[j]
                assert not all(a[0][k] < b[1][k] - 2e-3 and b[0][k] < a[1][k] - 2e-3 for k in range(3)), \
                    (names[i], names[j])
