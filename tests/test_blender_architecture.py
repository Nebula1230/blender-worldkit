"""Architecture pieces in Blender: swept mouldings (prims.sweep), arched doorways (prims.arch_portal), the ring
companion (loops.ring_follower), room haze (volumes.haze_mesh) and shared-mesh Poly Haven copies (polyhaven.place).
Skipped when no Blender is found (BLENDER=/path)."""
import os

from test_blender_motion import run_blender


def test_sweep_is_closed_mitred_and_unwrapped(tmp_path):
    res = run_blender(tmp_path, """
        import bmesh, math
        from mathutils import Vector
        from worldkit import prims
        # a rectangle frame (4 right-angle corners) and an arc cornice
        sq = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)]
        frame = prims.sweep("frame", prims.section("beam"), sq, closed=True)
        arc = prims.sweep("cornice", prims.section("cornice"), prims.arc_points(10.0, 0.0, 0.6, z=5.0))
        rib = prims.sweep("rib", prims.section("rib"), [(0, 0, 0), (0, 0, 2), (0, 1, 3), (0, 2, 3)], up=None)
        def info(o):
            bm = bmesh.new(); bm.from_mesh(o.data)
            open_edges = sum(1 for e in bm.edges if not e.is_manifold)
            vol = bm.calc_volume(signed=True)
            bm.free()
            return open_edges, vol
        # the beam section is 0.24 wide: at a mitred corner its outer edge reaches 0.12*sqrt(2) from the path point
        far = max((Vector(v.co) - Vector((2, 0, 0))).length for v in frame.data.vertices
                  if (Vector(v.co) - Vector((2, 0, 0))).length < 0.5)
        RESULT = {"frame": info(frame), "arc": info(arc), "rib": info(rib), "corner_reach": far,
                  "uv": len(frame.data.uv_layers), "sharp": sum(1 for e in frame.data.edges if e.use_edge_sharp)}
    """)
    for k in ("frame", "arc", "rib"):
        open_edges, vol = res[k]
        assert open_edges == 0, (k, res[k])
        assert vol > 0, (k, res[k])                         # outward normals
    assert res["corner_reach"] > 0.12 * 2 ** 0.5 + 0.1      # mitred: the corner keeps the section's full width
    assert res["uv"] == 1 and res["sharp"] > 0


def test_arch_portal_is_solid_and_open(tmp_path):
    res = run_blender(tmp_path, """
        import bmesh
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        from worldkit import prims
        ob = prims.arch_portal("door", 2.4, 3.8, 4.4, 5.5, 0.5)
        bpy.context.view_layer.update()
        bm = bmesh.new(); bm.from_mesh(ob.data)
        tree = BVHTree.FromBMesh(bm)
        def through(x, z):                                 # a ray through the wall along y
            return tree.ray_cast(Vector((x, -3.0, z)), Vector((0, 1, 0))) [0] is not None
        RESULT = {"clear": [through(0, 1.0), through(0, 3.6), through(1.0, 2.0)],
                  "blocked": [through(2.0, 1.0), through(0, 4.9), through(1.9, 4.5)],
                  "dims": list(ob.dimensions), "vol": bm.calc_volume(signed=True)}
        bm.free()
    """)
    assert res["clear"] == [False, False, False], res        # the opening is open up to the crown
    assert res["blocked"] == [True, True, True], res         # the wall closes round it
    assert abs(res["dims"][0] - 4.4) < 1e-3 and abs(res["dims"][2] - 5.5) < 1e-3
    assert res["vol"] > 0


def test_ring_follower_stays_ahead_and_loops(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import loops
        sc = bpy.context.scene
        N = 240
        rig, cam = loops.ring_camera(sc, radius=10.0, frames=N, start=0)
        bird = bpy.data.objects.new("bird", None); sc.collection.objects.link(bird)
        loops.ring_follower(rig, bird, 10.0, ahead=1.5, height=1.4, N=N, start=0, bob="0.1*sin(p*7)",
                            sway="0.2*sin(p*3)")
        out = []
        for f in (0, 37, 120, N):
            sc.frame_set(f)
            c, b = cam.matrix_world.translation, bird.matrix_world.translation
            fwd = cam.matrix_world.to_3x3() @ __import__("mathutils").Vector((0, 0, -1))
            out.append([(b - c).length, (b - c).normalized().dot(fwd), list(b)])
        loops.mark(sc, N, start=0)
        RESULT = {"rows": out, "check": [list(map(str, r)) for r in loops.check(sc)]}
    """)
    rows = res["rows"]
    for dist, facing, _ in rows:
        assert 1.2 < dist < 1.9 and facing > 0.8               # ahead of the lens, in front
    assert all(abs(a - b) < 1e-4 for a, b in zip(rows[0][2], rows[-1][2]))
    assert res["check"] == []


def test_haze_mesh_fills_any_closed_mesh(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import prims, volumes
        room = prims.cube("room_air", 4.0)
        volumes.haze_mesh(room, density=0.02)
        m = room.data.materials[0]
        out = m.node_tree.nodes["Material Output"]
        RESULT = {"vol": out.inputs["Volume"].is_linked, "surf": out.inputs["Surface"].is_linked,
                  "shadow": room.visible_shadow, "tag": m.get("worldkit_volume")}
    """)
    assert res == {"vol": True, "surf": False, "shadow": False, "tag": 0.02}


def test_polyhaven_place_shares_meshes_and_grounds(tmp_path):
    from worldkit import config
    if not os.path.isdir(os.path.join(config.POLYHAVEN, "vintage_grandfather_clock_01")):
        import pytest
        pytest.skip("vintage_grandfather_clock_01 not in the Poly Haven cache")
    res = run_blender(tmp_path, """
        import math
        from worldkit import polyhaven as ph
        logs = []
        a = ph.place("vintage_grandfather_clock_01", (3, 1, 0.5), (0, 0, math.pi / 2), expect=(0.63, 0.43, 2.19),
                     log=logs.append)
        b = ph.place("vintage_grandfather_clock_01", (0, 0, 0), expect=(0.63, 0.43, 4.0), log=logs.append)
        c = ph.place("vintage_grandfather_clock_01", (5, 0, 0), merge=False)
        hand = ph.place("vintage_grandfather_clock_01", (0, 0, 0), parts=["vintage_grandfather_clock_01_HourHand"])
        c2 = ph.place("vintage_grandfather_clock_01", (0, 0, 0), merge=False)
        for o in (a, c2):                                    # turned after placing: still standing on the floor
            o.rotation_euler = (0.0, 0.3, 1.0)
            o.location.z = 0.0
        bpy.context.view_layer.update()
        def zmin(o):
            objs = [o] + list(o.children) if o.type == "EMPTY" else [o]
            return min((x.matrix_world @ __import__("mathutils").Vector(v)).z for x in objs if x.type == "MESH"
                       for v in x.bound_box)
        hh = next(ch for ch in c.children if ch["wk_part"].endswith("HourHand"))
        piv = hh.matrix_world.translation - c.matrix_world.translation
        RESULT = {"pivot_hand": [round(x, 3) for x in piv],
                  "shared": a.data == b.data, "kids": len(c.children), "zmin": [zmin(a), zmin(b), zmin(c)],
                  "turned": [zmin(a), zmin(c2)], "pivot": [list(a.matrix_world.translation)],
                  "logs": logs, "hand_z": hand.dimensions.z, "a_loc": list(a.location)}
    """)
    assert res["shared"] and res["kids"] == 3
    assert abs(res["zmin"][1]) < 1e-3 and abs(res["zmin"][2]) < 1e-3
    # turned 0.3 rad about y after placing: the foot pivots about the origin (bottom centre), so it dips at most
    # half the footprint times sin(0.3) below the floor, never by the asset's own offset
    assert all(-0.35 * 0.3 < z < 0.01 for z in res["turned"]), res["turned"]
    assert len(res["logs"]) == 1 and "designed for" in res["logs"][0]      # only the 4 m expectation is off
    assert res["a_loc"] == [3, 1, 0.0]                                        # location stays free for drivers
    assert res["hand_z"] < 0.1
    assert abs(res["pivot_hand"][2] - 1.732) < 0.01 and abs(res["pivot_hand"][1] + 0.126 - 0.0) < 0.06  # spindle


def test_lathe_is_closed(tmp_path):
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import prims
        out = []
        for prof in ([(0.04, 0), (0.04, 0.06), (0.02, 0.2), (0.045, 0.45), (0.02, 0.8), (0.04, 0.85)],
                     [(0.0, 0.0), (0.1, 0.05), (0.08, 0.3), (0.0, 0.32)]):          # capped, and pointed ends
            ob = prims.lathe("turned", prof)
            bm = bmesh.new(); bm.from_mesh(ob.data)
            out.append([sum(1 for e in bm.edges if not e.is_manifold), bm.calc_volume(signed=True)])
            bm.free()
        RESULT = out
    """)
    for open_edges, vol in res:
        assert open_edges == 0 and vol > 0, res


def test_prims_carry_real_uvs(tmp_path):
    """Every face of a prim has a UV area: a zero-area UV layer reads as a blurred texture (the asset stage's
    texture_soft found the first arch_portal at 0 px/m) and breaks any UV-mapped material."""
    res = run_blender(tmp_path, """
        from worldkit import prims
        obs = [prims.arch_portal("door", 2.4, 3.8, 4.4, 5.5, 0.5),
               prims.sweep("c", prims.section("cornice"), prims.arc_points(10, 0, 0.5, z=5)),
               prims.lathe("b", [(0.04, 0), (0.04, 0.06), (0.02, 0.2), (0.04, 0.85)]),
               prims.cube("k", 1.0)]
        out = {}
        for o in obs:
            uv = o.data.uv_layers.active.data
            zero = 0
            for p in o.data.polygons:
                pts = [uv[i].uv for i in p.loop_indices]
                a = sum(abs((pts[k] - pts[0]).cross(pts[k + 1] - pts[0])) for k in range(1, len(pts) - 1))
                zero += a < 1e-9
            out[o.name] = zero
        RESULT = out
    """)
    assert all(v == 0 for v in res.values()), res
