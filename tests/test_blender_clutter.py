"""clutter.scatter in Blender: themed props set down at random where they fit, clear of what stands in the room,
the lens lane, the lights and each other, standing on something level (a floor, a step, a crate), not over a
slot, clear of a moving thing at every sampled frame, on a ceiling in its gravity. Skipped without Blender."""
from test_blender_motion import run_blender

SETUP = """
        import bmesh, math
        from mathutils import Vector
        from worldkit import clutter, interiors, volumes
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc = bpy.context.scene

        def box(name, sx, sy, sz, at=None):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co = Vector((v.co.x * sx, v.co.y * sy, (v.co.z + 0.5) * sz))
            me = bpy.data.meshes.new(name)
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new(name, me)
            sc.collection.objects.link(ob)
            if at is not None:
                ob.location = at
            return ob

        def aabb(ob):
            bpy.context.view_layer.update()
            ps = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
            return [min(p[i] for p in ps) for i in range(3)], [max(p[i] for p in ps) for i in range(3)]

        def meet(a, b, eps=1e-3):
            return all(a[0][i] < b[1][i] - eps and b[0][i] < a[1][i] - eps for i in range(3))
"""


def test_scatter_fits_props_where_they_stand(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        room = interiors.Segment(8.0, 4.0, 3.0, name="r")             # straight along +x, +y = the right (-Y)
        room.shell([None, None, None])
        for side in ("-y", "+y"):
            interiors.wall_band(room, side, 0.0, 0.15, depth=0.06)     # a skirting: wall props slide over it
        block = box("block", 1.0, 1.0, 1.0)
        room.place(block, 1.0, -1.0, 0.0)
        step = box("step", 1.2, 1.2, 0.3)
        room.place(step, -2.5, 1.2, 0.0)
        lt = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "POINT"))
        lt.data.shadow_soft_size = 0.1
        sc.collection.objects.link(lt)
        lt.location = room.frame(2.5, 1.2, 0.3)[0]
        volumes.haze_mesh(room.air(), density=0.02)                   # a volume: no obstacle, no support
        fx = box("rain", 8.0, 4.0, 3.0)
        room.place(fx, 0.0, 0.0, 0.0)
        fx["wk_fx"] = True                                            # an effect: no obstacle either
        kit = [{"make": lambda n: box(n, 0.5, 0.5, 0.5), "name": "crate", "weight": 3},
               {"make": lambda n: box(n, 0.3, 0.3, 0.6), "name": "bin", "where": "wall", "weight": 2},
               {"make": lambda n: box(n, 0.3, 0.05, 0.3), "name": "sign", "where": "hang", "at": (1.0, 1.4)},
               {"make": lambda n: box(n, 0.12, 0.12, 0.12), "name": "cup", "rise": 0.6, "weight": 2}]
        placed = clutter.scatter(room, kit, 16, seed=5)
        first = [(o.name, list(o.matrix_world.translation)) for o in placed]
        out = []
        for o in placed:
            lo, hi = aabb(o)
            loc = list(room.local(o.matrix_world.translation))
            out.append({"name": o.name, "lo": lo, "hi": hi, "local": loc,
                        "y": [room.local(Vector(lo))[1], room.local(Vector(hi))[1]]})
        for o in placed:
            bpy.data.objects.remove(o)
        again = [(o.name, list(o.matrix_world.translation)) for o in clutter.scatter(room, kit, 16, seed=5)]
        for o in list(bpy.data.objects):
            if o.get("wk_clutter"):
                bpy.data.objects.remove(o)
        table = box("table", 1.2, 0.8, 0.5)
        room.place(table, -0.5, -1.4, 0.0)
        cups = clutter.scatter(room, [{"make": lambda n: box(n, 0.12, 0.12, 0.12), "name": "cup", "rise": 0.6}],
                               3, seed=1, lane=None, support=lambda ob: ob.name == "table", prefix="t")
        RESULT = {"on_table": [aabb(o) for o in cups], "table": aabb(table), "props": out, "block": aabb(block), "step": aabb(step), "lamp": list(lt.location),
                  "same": [p[1] for p in first] == [p[1] for p in again] and len(first) == len(again)}
    """)
    props = res["props"]
    assert len(props) >= 11, [p["name"] for p in props]
    assert res["same"]                                              # seeded: the same layout again
    blo, bhi = res["block"]
    tops = [0.0, res["step"][1][2]] + [p["hi"][2] for p in props]
    lamp = res["lamp"]
    for p in props:
        lo, hi = p["lo"], p["hi"]
        assert not all(lo[i] < bhi[i] and blo[i] < hi[i] for i in range(3)), p      # never in the block
        ys = sorted(p["y"])
        assert not (ys[1] > -0.8 and ys[0] < 0.8 and hi[2] > 0.5 and lo[2] < 2.8), p   # out of the lens lane
        assert not all(lo[i] - 0.08 < lamp[i] < hi[i] + 0.08 for i in range(3)), p   # clear of the light
        assert lo[2] > -0.03 and hi[2] < 3.0 and min(ys) > -2.0 - 1e-3 and max(ys) < 2.0 + 1e-3, p
        if "sign" in p["name"]:
            assert 0.99 < lo[2] < 1.41 and max(abs(ys[0]), abs(ys[1])) > 2.0 - 0.15, p  # on a wall, at height
        else:
            assert min(abs(lo[2] - t) for t in tops) < 0.03, p                      # it stands on something
        if "bin" in p["name"]:
            assert max(abs(ys[0]), abs(ys[1])) > 2.0 - 0.45 and lo[2] < 0.03, p     # by a wall, on the floor
            assert max(abs(ys[0]), abs(ys[1])) < 2.0 - 0.06 + 1e-3, p               # over the skirting, not in it
    for i, a in enumerate(props):
        for b in props[i + 1:]:
            assert not all(a["lo"][k] < b["hi"][k] - 2e-3 and b["lo"][k] < a["hi"][k] - 2e-3 for k in range(3)), \
                (a["name"], b["name"])                                           # no two props in each other
    assert len(res["on_table"]) == 3
    for lo, hi in res["on_table"]:                                  # rise + support: on the table, on its top
        assert abs(lo[2] - 0.5) < 0.01 and all(res["table"][0][i] - 1e-3 < lo[i] and hi[i] < res["table"][1][i]
                                               + 1e-3 for i in range(2)), (lo, hi)


def test_scatter_skips_slots_moving_things_and_stands_on_a_ceiling(tmp_path):
    res = run_blender(tmp_path, SETUP + """
        room = interiors.Segment(12.0, 4.4, 5.5, radius=15.3, centre=0.4, name="r")
        room.shell([None, None, None], omit=("floor",))
        interiors.slotted_deck(room, [(0.0, -1.2, 1.4, 1.4), (-3.0, 1.3, 1.4, 1.4)], surface="floor", pit=0.4)
        mover = box("mover", 0.8, 0.8, 0.8)
        mover.location = room.frame(-3.5, -1.3, 0.0)[0]
        mover.keyframe_insert("location", frame=1)
        mover.location = room.frame(3.5, -1.3, 0.0)[0]
        mover.keyframe_insert("location", frame=41)
        sc.frame_set(1)
        kit = [{"make": lambda n: box(n, 0.45, 0.45, 0.4), "name": "crate"},
               {"make": lambda n: box(n, 0.25, 0.25, 0.5), "name": "bin", "where": "wall"}]
        frames = (1, 11, 21, 31, 41)
        placed = clutter.scatter(room, kit, 14, seed=2, frames=frames)
        mov = []
        for f in frames:
            sc.frame_set(f)
            mov.append(aabb(mover))
        sc.frame_set(1)
        out = []
        for o in placed:
            lo, hi = aabb(o)
            cs = [room.local(o.matrix_world @ Vector(c)) for c in o.bound_box]
            out.append({"name": o.name, "lo": lo, "hi": hi, "s": [min(c[0] for c in cs), max(c[0] for c in cs)],
                        "y": [min(c[1] for c in cs), max(c[1] for c in cs)]})
        up = clutter.scatter(room, [{"make": lambda n: box(n, 0.4, 0.4, 0.5), "name": "pot"}], 5, seed=3,
                             surface="ceiling", lane=None, prefix="ceil")
        ceil = []
        for o in up:
            lo, hi = aabb(o)
            ceil.append({"up": list(o.matrix_world.to_3x3().col[2].normalized()), "top": hi[2], "bottom": lo[2]})
        RESULT = {"props": out, "mov": mov, "ceil": ceil}
    """)
    props = res["props"]
    assert len(props) >= 9, [p["name"] for p in props]
    for p in props:
        for c_s, c_y in ((0.0, -1.2), (-3.0, 1.3)):                  # nothing over a slot (its rays fall in)
            assert not (p["s"][0] < c_s + 0.7 and p["s"][1] > c_s - 0.7 and p["y"][0] < c_y + 0.7
                        and p["y"][1] > c_y - 0.7), p
        for lo, hi in res["mov"]:                                   # clear of the mover at every sampled frame
            assert not all(p["lo"][i] < hi[i] and lo[i] < p["hi"][i] for i in range(3)), p
        assert abs(p["lo"][2]) < 0.03, p                             # on the deck (its kerbs 6 mm proud)
    assert len(res["ceil"]) >= 4
    for c in res["ceil"]:
        assert c["up"][2] < -0.99                                    # upside down: the ceiling is its floor
        assert abs(c["top"] - 5.5) < 0.02 and c["bottom"] > 4.9, c


def test_book_pile_lies_flat_and_scatters(tmp_path):
    """interiors.book_pile: books lying flat, each on the one under it, the pile's bottom at its origin; a pile
    (an empty with children) scatters like any prop and lands on the floor."""
    res = run_blender(tmp_path, SETUP + """
        import random
        variants = interiors.book_variants(6, seed=1)
        pile = interiors.book_pile("pile", variants, 5, random.Random(2))
        bpy.context.view_layer.update()
        books = []
        for ch in pile.children:
            ps = [ch.matrix_world @ Vector(c) for c in ch.bound_box]
            books.append({"z": [min(p.z for p in ps), max(p.z for p in ps)], "t": ch.data["wk_book"][0]})
        room = interiors.Segment(6.0, 4.0, 3.0, name="r")
        room.shell([None, None, None])
        rnd = random.Random(3)
        piles = clutter.scatter(room, [{"make": lambda n: interiors.book_pile(n, variants, 4, rnd)}], 3, seed=4)
        lows = []
        for p in piles:
            zs = [(c.matrix_world @ Vector(v)).z for c in p.children for v in c.bound_box]
            lows.append(min(zs))
        RESULT = {"books": sorted(books, key=lambda b: b["z"][0]), "lows": lows}
    """)
    z = 0.0
    for b in res["books"]:
        assert abs(b["z"][0] - z) < 2e-3 and abs(b["z"][1] - b["z"][0] - b["t"]) < 2e-3, b   # flat, stacked
        z = b["z"][1]
    assert len(res["lows"]) == 3 and all(abs(lo) < 2e-3 for lo in res["lows"])


def test_wall_prop_stands_before_what_lines_the_wall(tmp_path):
    """A "wall" prop with "slide" stands out from its wall over a bookcase (an armchair before the shelves), its
    back to the wall, facing in; without it, it finds no room there."""
    res = run_blender(tmp_path, SETUP + """
        room = interiors.Segment(6.0, 4.0, 3.0, name="r")
        room.shell([None, None, None])
        for side, y in (("-y", -1.7), ("+y", 1.7)):                  # bookcases 0.6 m deep along both walls
            room.place(box(f"case{side}", 5.2, 0.6, 2.0), 0.0, y, 0.0)
        chair = lambda n: box(n, 0.7, 0.75, 0.9)
        far = clutter.scatter(room, [{"make": chair, "name": "chair", "where": "wall", "slide": 0.9}], 2, seed=1,
                              lane=(0.5, 0.0, 2.8))
        out = [{"lo": aabb(o)[0], "hi": aabb(o)[1], "front": list(o.matrix_world.to_3x3() @ Vector((0, -1, 0)))}
               for o in far]
        near = clutter.scatter(room, [{"make": chair, "name": "chair2", "where": "wall"}], 2, seed=1,
                               lane=(0.5, 0.0, 2.8), prefix="near")
        RESULT = {"far": out, "near": len(near)}
    """)
    assert res["near"] == 0                                         # 35 cm is not enough past a 60 cm case
    assert len(res["far"]) == 2
    for p in res["far"]:
        lo, hi = p["lo"], p["hi"]
        inner = hi[1] if hi[1] < 0 else lo[1]
        assert (hi[1] < -0.5 and lo[1] > -1.4 - 0.08 - 1e-3) or (lo[1] > 0.5 and hi[1] < 1.4 + 0.08 + 1e-3), p
        assert p["front"][1] * (1 if hi[1] < 0 else -1) > 0.9, p    # facing into the room
        assert abs(inner) > 0.5 - 1e-3
