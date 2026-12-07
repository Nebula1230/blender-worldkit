"""Checks that need Blender itself (BLENDER=/path, else <tools>/blender/blender, else the reels' Blender 4.5):
GPU freeze rules and motion baking. Skipped when no Blender is found."""
import json
import os
import subprocess
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _blender():
    for p in (os.environ.get("BLENDER"),
              os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "blender", "blender"),
              os.path.expanduser("~/Documents/engineering-reels/tools/blender-4.5.17-linux-x64/blender")):
        if p and os.path.exists(p):
            return p
    return None


def run_blender(tmp_path, body):
    """Run `body` in a factory-startup Blender with the engine importable; it must set RESULT (JSON-able)."""
    exe = _blender()
    if not exe:
        pytest.skip("Blender not found (set BLENDER)")
    out = tmp_path / "result.json"
    script = tmp_path / "script.py"
    script.write_text("import sys, json\nsys.path.insert(0, %r)\nimport bpy\nRESULT = None\n" % REPO
                      + textwrap.dedent(body)
                      + "\njson.dump(RESULT, open(%r, 'w'))\n" % str(out))
    r = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.load(open(out))


def test_deformation_blur_only_where_geometry_changes(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import gpu
        sc = bpy.context.scene
        def mesh(name):
            bpy.ops.mesh.primitive_cube_add()
            o = bpy.context.object
            o.name = name
            return o
        static = mesh("house_beam"); static.modifiers.new("b", "BEVEL")
        moved = mesh("crate"); moved.keyframe_insert("location", frame=1)       # moves, does not deform
        bpy.ops.object.armature_add(); rig = bpy.context.object
        skinned = mesh("body"); m = skinned.modifiers.new("a", "ARMATURE"); m.object = rig
        bpy.ops.object.empty_add(); hand = bpy.context.object
        hand.keyframe_insert("location", frame=1); hand.location.x = 1; hand.keyframe_insert("location", frame=9)
        rope = mesh("rope"); h = rope.modifiers.new("h", "HOOK"); h.object = hand
        bpy.ops.object.empty_add(); still = bpy.context.object
        nail = mesh("nail"); h2 = nail.modifiers.new("h", "HOOK"); h2.object = still      # hook to a still empty
        sail = mesh("sail"); sail.shape_key_add(name="Basis"); k = sail.shape_key_add(name="fill")
        k.value = 0.0; k.keyframe_insert("value", frame=1)
        timed = mesh("wake"); gm = timed.modifiers.new("g", "NODES")
        ng = bpy.data.node_groups.new("t", "GeometryNodeTree"); ng.nodes.new("GeometryNodeInputSceneTime")
        gm.node_group = ng
        src = mesh("stone")
        frozen = mesh("stones_static"); fm = frozen.modifiers.new("i", "NODES"); fm.node_group = gpu._static_group(src)
        sc.render.engine = "CYCLES"; sc.render.use_motion_blur = True
        off, kept = gpu.static_deform_off(sc)
        RESULT = {o.name: o.cycles.use_deform_motion for o in bpy.data.objects if o.type == "MESH"}
        RESULT["_counts"] = [off, kept]
    """)
    assert res["house_beam"] is False and res["crate"] is False and res["nail"] is False
    assert res["stone"] is False and res["stones_static"] is False
    assert res["body"] is True and res["rope"] is True and res["sail"] is True and res["wake"] is True


CMU = os.path.expanduser("~/Documents/engineering-reels/assets/mocap/cmu")
FBX = os.path.expanduser("~/Documents/engineering-reels/assets/external/mixamo/Pulling A Rope.fbx")


def test_library_loops_are_seamless_and_feet_planted(tmp_path):
    """2026-12-05 audit: the haul crews' hips jumped 14-16 cm and a forearm snapped 13.6 deg every lap (CMU), the
    Mixamo rope loop held a frame then snapped 20.7 deg. Every role's seam must now step like the rest of its loop,
    and walkers' planted feet must not slide."""
    if not (os.path.isdir(CMU) and os.path.exists(os.path.join(CMU, "81_08.bvh"))):
        pytest.skip("CMU clips not here")
    res = run_blender(tmp_path, f"""
        import os
        from worldkit import agents as AG
        BODY = dict(age=0.46, muscle=0.85, weight=0.40, height=0.45, proportions=0.70)
        roles = {{"walk": dict(clip="07_01", walker=True, phases=1), "haul_walk": dict(clip="81_08", walker=True, phases=1)}}
        if os.path.exists({FBX!r}):
            roles["haul"] = dict(fbx={FBX!r}, frames=list(range(145, 230)), phases=1, yaw=0.0, speed=(1.0, 1.0),
                                 offsets=(0, 0, 0))
        try:
            lib = AG.build(roles, [BODY], costume=None, rope_bodies=[BODY], frames=300, clips=[{CMU!r}],
                           mocap_cache={str(tmp_path / "mc")!r})
        except Exception as e:                 # MPFB not installed in this Blender
            RESULT = {{"skip": f"{{type(e).__name__}}: {{e}}"}}
        else:
            RESULT = {{k: {{"seam": AG.STATS[k]["seam"], "slide": AG.slide_stats(lib[k][0]) if roles[k].get("walker") else None}}
                      for k in roles}}
    """)
    if "skip" in res:
        pytest.skip(res["skip"])
    for k, r in res.items():
        assert r["seam"]["ratio"] <= 1.5, (k, r["seam"])
        assert r["seam"]["root"][0] <= max(0.02, 1.5 * r["seam"]["root"][1]), (k, r["seam"])
        if r["slide"]:
            assert r["slide"]["max"] <= 0.03, (k, r["slide"])


def test_lod_people_follow_the_rig_with_fewer_vertices(tmp_path):
    """GPU scene sync grows with deforming vertices: people small on screen skin a decimated copy (same rig)."""
    if not os.path.exists(os.path.join(CMU, "07_01.bvh")):
        pytest.skip("CMU clips not here")
    res = run_blender(tmp_path, f"""
        import math
        from mathutils import Vector
        from worldkit import agents as AG
        BODY = dict(age=0.46, muscle=0.85, weight=0.40, height=0.45, proportions=0.70)
        try:
            lib = AG.build({{"walk": dict(clip="07_01", walker=True, phases=1)}}, [BODY], costume=None, frames=60,
                           clips=[{CMU!r}], mocap_cache={str(tmp_path / "mc")!r})
        except Exception as e:
            RESULT = {{"skip": f"{{type(e).__name__}}: {{e}}"}}
        else:
            sc = bpy.context.scene
            sc.frame_start, sc.frame_end = 1, 40
            sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
            cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
            sc.collection.objects.link(cam); sc.camera = cam
            cam.location = (0, -6, 1.6); cam.rotation_euler = (math.radians(90), 0, 0)
            col = lib["walk"][0]
            insts = [AG._instance(col, (0, d, 0), 0.0) for d in (0.0, 24.0, 80.0, 400.0)]   # 6, 30, 86, 406 m from the camera
            insts.append(AG._instance(col, (60, -20, 0), 0.0))                   # behind the camera
            rep = AG.apply_lod(sc)
            def body(c):
                return next(o for o in c.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)
                            and len(o.data.vertices) > 0 and "high" not in o.name)
            full, far = insts[0].instance_collection, insts[3].instance_collection
            out = {{"cols": [e.instance_collection.name for e in insts], "rep": rep, "ext": []}}
            sc.collection.children.link(full); sc.collection.children.link(far)
            for f in (10, 20):
                sc.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                ext = []
                for c in (full, far):
                    ob = body(c).evaluated_get(dg)
                    zs = [v.co.z for v in ob.data.vertices]; ys = [v.co.y for v in ob.data.vertices]
                    ext.append([min(zs), max(zs), min(ys), max(ys)])
                out["ext"].append(ext)
            out["verts"] = [len(body(full).data.vertices), len(body(far).data.vertices)]
            RESULT = out
    """)
    if "skip" in res:
        pytest.skip(res["skip"])
    cols = res["cols"]
    assert "~L" not in cols[0] and cols[1].endswith("~L25") and cols[2].endswith("~L8") and cols[3].endswith("~L8")
    assert cols[4].endswith("~L8")                                                  # never in frame
    assert res["rep"]["verts_after"] < res["rep"]["verts_before"] + 0.4 * res["rep"]["verts_before"]
    assert res["verts"][1] < 0.15 * res["verts"][0]
    for full, far in res["ext"]:                                     # the decimated body moves with the rig
        assert all(abs(a - b) < 0.06 for a, b in zip(full, far)), (full, far)
    assert res["ext"][0][0] != res["ext"][1][0]                       # and it does move between the two frames


def test_pose_pass_matches_the_evaluated_rig(tmp_path):
    """passes.write_pose computes skeletons by forward kinematics from the baked NLA (no frame changes): they must
    land where the depsgraph puts the joints, frame after frame (the realism pass draws them as its pose control)."""
    if not os.path.exists(os.path.join(CMU, "07_01.bvh")):
        pytest.skip("CMU clips not here")
    res = run_blender(tmp_path, f"""
        import math, json, os
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Matrix
        from worldkit import agents as AG, passes
        BODY = dict(age=0.46, muscle=0.85, weight=0.40, height=0.45, proportions=0.70)
        try:
            lib = AG.build({{"walk": dict(clip="07_01", walker=True, phases=2)}}, [BODY], costume=None, frames=80,
                           clips=[{CMU!r}], mocap_cache={str(tmp_path / "mc")!r})
        except Exception as e:
            RESULT = {{"skip": f"{{type(e).__name__}}: {{e}}"}}
        else:
            sc = bpy.context.scene
            sc.frame_start, sc.frame_end = 1, 40
            sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
            cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
            sc.collection.objects.link(cam); sc.camera = cam
            cam.location = (0, -7, 1.2); cam.rotation_euler = (math.radians(90), 0, 0)
            near = AG._instance(lib["walk"][1], (0.3, 0, 0), 0.4)
            near.keyframe_insert("location", frame=1); near.location.x = -0.5; near.keyframe_insert("location", frame=40)
            far = AG._instance(lib["walk"][0], (0, 300, 0), 0.0)            # ~5 px: no skeleton
            d = str({str(tmp_path)!r})
            passes.write_pose(d, sc)
            data = json.load(open(os.path.join(d, "pose.json")))["frames"]
            err, counts = 0.0, []
            col = near.instance_collection
            rig = next(o for o in col.all_objects if o.type == "ARMATURE")
            for f in (5, 17, 33):
                sc.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                ev = rig.evaluated_get(dg)
                M = near.matrix_world @ Matrix.Translation(-col.instance_offset) @ rig.matrix_world
                kp = data[str(f)][0]["k"]
                for k, bone in ((4, "RightHand"), (7, "LeftHand"), (13, "LeftFoot")):
                    p = world_to_camera_view(sc, cam, M @ ev.pose.bones[bone].head)
                    err = max(err, math.hypot((p.x - kp[k][0]) * 1080, ((1 - p.y) - kp[k][1]) * 1920))
                counts.append(len(data[str(f)]))
            k0 = data["17"][0]["k"]
            RESULT = {{"err_px": err, "counts": counts, "neck_above_hip": k0[1][1] < k0[8][1],
                      "nose_above_neck": k0[0][1] < k0[1][1]}}
    """)
    if "skip" in res:
        pytest.skip(res["skip"])
    assert res["counts"] == [1, 1, 1]                                 # the far walker is too small
    assert res["err_px"] < 3.0, res
    assert res["neck_above_hip"] and res["nose_above_neck"]


def test_idle_twin_instead_of_walking_in_place(tmp_path):
    """Shot D (audit 2026-12-05): a crew whose sledge starts after 2 s walked in place for 60 frames. person(idle=)
    shows the same body in an idle role outside the walking frames, and hooked rope hands follow whoever shows."""
    if not os.path.exists(os.path.join(CMU, "18_08.bvh")):
        pytest.skip("CMU clips not here")
    res = run_blender(tmp_path, f"""
        from worldkit import agents as AG
        BODY = dict(age=0.46, muscle=0.85, weight=0.40, height=0.45, proportions=0.70)
        roles = {{"walk": dict(clip="07_01", walker=True, phases=1), "stand": dict(clip="18_08", phases=1)}}
        try:
            lib = AG.load_or_build(roles, [BODY], costume=None, cache={str(tmp_path)!r}, version="t", frames=80,
                                   clips=[{CMU!r}], mocap_cache={str(tmp_path / "mc")!r})
        except Exception as e:
            RESULT = {{"skip": f"{{type(e).__name__}}: {{e}}"}}
        else:
            sc = bpy.context.scene
            grp = bpy.data.objects.new("crew", None); sc.collection.objects.link(grp)
            w = AG.person("walk", (0, 0, 0), 0.0, seed=3, parent=grp, travel=False, frames=(20, 50), idle="stand")
            tw = bpy.data.objects[w["idle_twin"]]
            anchor, _ = AG.hand_anchor(w, "Right")
            from worldkit import peopleqa
            out = {{"same_body": w.instance_collection["body"] == tw.instance_collection["body"], "vis": [], "hand": [],
                   "qa_people": sorted(o.name for o in peopleqa.people(sc))}}      # both, checked frame by frame
            wr, tr = AG.rig_of(w.instance_collection), AG.rig_of(tw.instance_collection)
            for f in (10, 35, 60):
                sc.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                out["vis"].append([w.hide_render, tw.hide_render])
                a = anchor.evaluated_get(dg).matrix_world.translation
                rig = tr if f != 35 else wr
                pb = rig.evaluated_get(dg).pose.bones[anchor.constraints[0].subtarget]
                hand = w.matrix_world @ (pb.matrix.translation)
                out["hand"].append((a - hand).length)
            RESULT = out
    """)
    if "skip" in res:
        pytest.skip(res["skip"])
    assert res["same_body"] and len(res["qa_people"]) == 2
    assert res["vis"] == [[True, False], [False, True], [True, False]]      # (walker hidden, twin hidden)
    assert max(res["hand"]) < 0.01, res["hand"]                           # the rope hand is on the visible person


def test_asset_stage_models_checks_stores_and_places(tmp_path, monkeypatch):
    """worldkit.modeling: a raw box (flat shaded, razor edges, one flat colour) comes out smoothed, bevelled, with
    wear/cavity attributes wired into its material and two LODs; QA flags what is still wrong (flat material, a
    wrong real size); the unit is stored, approved, placed by a shot and swapped to a LOD when far."""
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(tmp_path / "lib"))
    res = run_blender(tmp_path, f"""
        import json, os, math
        from bpy_extras.object_utils import world_to_camera_view
        from worldkit.registry import register, P
        from worldkit import modeling as M, library as lib

        @register("test.inside_out", kind="builder", params={{}}, doc="a box wound inside out")
        def inside_out(ctx, size):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
            o = bpy.context.object
            o.data.flip_normals()
            return o

        @register("test.box", kind="builder", params={{}}, doc="a raw box")
        def box(ctx, size):
            bpy.ops.mesh.primitive_cube_add()
            o = bpy.context.object
            o.data.transform(__import__("mathutils").Matrix.Translation((0, 0, 1)))
            o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
            bpy.ops.object.transform_apply(scale=True)
            for _ in range(2):
                bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(); bpy.ops.object.mode_set(mode="OBJECT")
            m = bpy.data.materials.new("flat_grey"); m.use_nodes = True
            o.data.materials.append(m)
            return o

        assets = {{"crate": dict(plugin="test.box", size=[1.2, 0.8, 0.6], role="prop"),
                  "inside": dict(plugin="test.inside_out", size=[1.0, 1.0, 1.0], role="prop"),
                  "crate_wrong": dict(plugin="test.box", size=[1.2, 0.8, 0.6], dims=[2.4, 1.6, 1.2], role="prop")}}
        assert M.validate(assets) == [], M.validate(assets)
        before = M.hard_share(None) if False else None
        rep = M.stage_build(assets, {str(tmp_path / "out")!r})
        r = rep["crate"]
        ob = next(o for o in bpy.data.collections["AS_crate"].objects)
        mat = ob.material_slots[0].material
        out = {{"enhance": r["enhance"], "verdict": r["qa"]["verdict"], "kinds": sorted({{x["kind"] for x in r["qa"]["rows"]}}),
               "wrong": sorted({{x["kind"] for x in rep["crate_wrong"]["qa"]["rows"]}}),
               "inside": [rep["inside"]["enhance"]["normals"], sorted({{x["kind"] for x in rep["inside"]["qa"]["rows"]}})],
               "hard": M.hard_share(ob.data), "attrs": sorted(a.name for a in ob.data.attributes if a.name.startswith("wk_")),
               "wear_nodes": bool(mat.get("wk_wear_nodes")), "ref": r["ref"], "smooth": all(p.use_smooth for p in ob.data.polygons)}}
        # approve, then a shot places it: fresh file, the unit comes from the library
        proj = {str(tmp_path)!r}
        M.approve(proj, ["crate"])
        bpy.ops.wm.read_homefile(use_empty=True)
        sc = bpy.context.scene
        sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
        sc.frame_start, sc.frame_end = 1, 10
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
        cam.location = (0, -5, 0.5); cam.rotation_euler = (math.radians(90), 0, 0)
        near = M.place("crate", (0, -3, 0), project_dir=proj)            # 2 m from the camera: ~800 px tall
        far = M.place("crate", (0, 200, 0), project_dir=proj)
        lod = M.apply_lod(sc)
        out.update(near=near.instance_collection.name, far=far.instance_collection.name, lod=lod,
                   lock=json.load(open(os.path.join(proj, "assets.lock.json")))["crate"]["ref"])
        # review set-up (no render on the laptop): every view frames the asset
        bpy.ops.wm.open_mainfile(filepath={str(tmp_path / "out" / "assets.blend")!r})
        paths = M.render_views("crate", {str(tmp_path / "views")!r}, dry=True)
        sc = bpy.context.scene
        col = bpy.data.collections["AS_crate"]
        lo, hi = M.bounds(col)
        ok = []
        cam = sc.camera
        for k, (az, el) in enumerate(list(M.VIEWS) + [(35, 20)]):
            M.frame_view(sc, cam, lo, hi, az, el, closeup=k == len(M.VIEWS))
            bpy.context.view_layer.update()
            c = world_to_camera_view(sc, cam, (lo + hi) / 2)
            ok.append(0.0 < c.x < 1.0 and 0.0 < c.y < 1.0 and c.z > 0)
        out.update(views=len(paths), framed=ok)
        RESULT = out
    """)
    e = res["enhance"]
    assert e["smoothed"] == 1 and e["bevelled"] == 1 and e["wear"] == 1 and e["materials"] == 1 and len(e["lods"]) == 2
    assert res["smooth"] and res["hard"] < 0.25 and res["attrs"] == ["wk_cavity", "wk_wear"] and res["wear_nodes"]
    assert "flat_material" in res["kinds"] and "razor_edges" not in res["kinds"] and "scale" not in res["kinds"]
    assert "uniform_albedo" not in res["kinds"]                  # one finding per material: flat already says it
    assert "scale" in res["wrong"]
    assert len(res["inside"][0]) == 1 and "inverted" not in res["inside"][1]   # turned the right way out
    assert res["ref"] == "model/crate@1" and res["lock"] == "model/crate@1"
    assert res["near"] == "AS_crate" and res["far"] == "AS_crate~L8" and res["lod"]["per_level"] == [1, 0, 1]
    assert res["views"] == 6 and all(res["framed"])


def test_live_deepening_of_approved_kit_objects(tmp_path):
    """Shots build kit objects with their own parameters: an approved asset's plug-in deepens every object that
    plug-in made in the shot (tag + deepen_live); objects of unapproved plug-ins stay untouched."""
    res = run_blender(tmp_path, f"""
        import json, os
        from worldkit import modeling as M
        def box(name, plugin):
            bpy.ops.mesh.primitive_cube_add()
            o = bpy.context.object; o.name = name
            for _ in range(2):
                bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(); bpy.ops.object.mode_set(mode="OBJECT")
            m = bpy.data.materials.new(name + "_m"); m.use_nodes = True; o.data.materials.append(m)
            return M.tag(o, plugin)
        a = box("boat_a", "egypt_ok.boat"); b = box("boat_b", "egypt_ok.boat"); c = box("wall", "medieval_cairo.wall")
        src = os.path.join({str(tmp_path)!r}, "assets.json")
        json.dump({{"cargo_boat": {{"plugin": "egypt_ok.boat"}}, "street_wall": {{"plugin": "medieval_cairo.wall"}}}}, open(src, "w"))
        json.dump({{"cargo_boat": {{"ref": "model/cargo_boat@1"}}}}, open(os.path.join({str(tmp_path)!r}, "assets.lock.json"), "w"))
        done = M.deepen_live(bpy.context.scene, src, {str(tmp_path)!r})
        RESULT = {{"done": done, "polys": [len(o.data.polygons) for o in (a, b, c)],
                  "wear": [o.data.attributes.get("wk_wear") is not None for o in (a, b, c)]}}
    """)
    assert res["done"] == {"egypt_ok.boat": 2}
    assert res["polys"][0] > 96 and res["polys"][1] > 96 and res["polys"][2] == 96      # bevelled / untouched
    assert res["wear"] == [True, True, False]


def test_library_order_is_the_same_built_or_loaded(tmp_path):
    """The same seeds must pick the same agents whether the library was built in this run or loaded from its file
    (the file lists b10 before b2: shot D got two different twins)."""
    if not os.path.exists(os.path.join(CMU, "07_01.bvh")):
        pytest.skip("CMU clips not here")
    body = "dict(age=0.4 + i * 0.02, muscle=0.5, weight=0.5, height=0.5, proportions=0.5)"
    script = f"""
        from worldkit import agents as AG
        try:
            AG.load_or_build({{"walk": dict(clip="07_01", walker=True, phases=1)}}, [{body} for i in range(11)],
                             costume=None, cache={str(tmp_path / "c")!r}, version="t", frames=40,
                             clips=[{CMU!r}], mocap_cache={str(tmp_path / "mc")!r})
        except Exception as e:
            RESULT = {{"skip": f"{{type(e).__name__}}: {{e}}"}}
        else:
            RESULT = [c.name for c in AG.LIB["walk"]]
    """
    built = run_blender(tmp_path, script)
    if isinstance(built, dict):
        pytest.skip(built["skip"])
    loaded = run_blender(tmp_path, script)                       # the file exists now: loaded
    assert built == loaded and built.index("AG_walk_2_0") < built.index("AG_walk_10_0")


def test_loops_ring_camera_noise_and_check(tmp_path):
    """worldkit.loops: the ring camera, a phase driver and loop noise come back exactly at start + N; anything that
    does not (a plain keyframed move) is reported by loops.check."""
    res = run_blender(tmp_path, """
        import math
        from worldkit import loops
        sc = bpy.context.scene
        N = 240
        rig, cam = loops.ring_camera(sc, radius=15.0, frames=N)
        bpy.ops.mesh.primitive_cube_add(); cube = bpy.context.object
        loops.driver(cube, "location", 2, N, "0.5*sin(p) + 0.2*cos(3*p)")
        m = bpy.data.materials.new("m"); m.use_nodes = True
        g = m.node_tree.nodes.new("ShaderNodeGroup"); g.node_tree = loops.loop_noise(N)
        cube.data.materials.append(m)
        loops.mark(sc, N)
        ok = loops.check(sc)
        sc.frame_set(1); a = cam.matrix_world.translation.copy()
        sc.frame_set(1 + N // 4); q = cam.matrix_world.translation.copy()
        drift = bpy.data.objects.new("drift", None); sc.collection.objects.link(drift)
        drift.keyframe_insert("location", frame=1); drift.location.x = 3; drift.keyframe_insert("location", frame=200)
        bad = loops.check(sc)
        RESULT = {"ok": ok, "bad": [r[0] for r in bad], "range": [sc.frame_start, sc.frame_end],
                  "quarter": [round(q.x, 3), round(q.y, 3)], "start": [round(a.x, 3), round(a.y, 3)],
                  "expr": cube.animation_data.drivers[0].driver.expression, "valid": cube.animation_data.drivers[0].driver.is_valid}
    """)
    assert res["ok"] == [] and res["range"] == [1, 240]
    assert res["start"] == [15.0, 0.0] and abs(res["quarter"][0]) < 0.01 and abs(res["quarter"][1] - 15.0) < 0.01
    assert any(k.endswith(">drift") for k in res["bad"])
    assert "lambda" not in res["expr"] and res["valid"]


def test_voronoi_fracture_pieces_fill_the_solid(tmp_path):
    """worldkit.fracture: closed pieces whose volumes add up to the solid's, cut faces on the inside material."""
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import fracture, modeling
        me = bpy.data.meshes.new("ball"); bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new("ball", me); bpy.context.scene.collection.objects.link(ob)
        me.materials.append(bpy.data.materials.new("skin"))
        core = bpy.data.materials.new("core")
        vol0 = modeling.signed_volume(me)
        pieces = fracture.voronoi(ob, n=20, seed=4, inside=core)
        vols = [modeling.signed_volume(p.data) for p in pieces]
        inner = sum(1 for p in pieces for f in p.data.polygons if p.data.materials[f.material_index].name == "core")
        RESULT = {"n": len(pieces), "vol0": vol0, "sum": sum(vols), "neg": sum(v < 0 for v in vols),
                  "open": max(modeling.open_share(p.data) for p in pieces), "inner": inner, "hidden": ob.hide_render}
    """)
    assert res["n"] >= 15 and res["neg"] == 0 and res["hidden"] and res["inner"] > 0
    assert abs(res["sum"] - res["vol0"]) / res["vol0"] < 0.05, res
    assert res["open"] < 0.02, res


def test_fracture_of_an_open_scan_gives_solid_pieces(tmp_path):
    """A scan open at its base (the shatter hall's bust): cut from a solid copy, so every piece has a closed core
    (never a shell) wound outward, the cores hold the figure's volume; the open part of a piece is the scan's own
    skin over its core (fracture.voronoi skin=, 2026-12-07)."""
    res = run_blender(tmp_path, """
        import bmesh
        from worldkit import fracture, modeling
        me = bpy.data.meshes.new("scan"); bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < -0.8], context="FACES")
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new("scan", me); bpy.context.scene.collection.objects.link(ob)
        pieces = fracture.voronoi(ob, n=20, seed=2)
        cores = [modeling.closed_volume(p.data) for p in pieces]
        RESULT = {"n": len(pieces), "neg": sum(v <= 0 for v, _ in cores), "coreless": sum(n < 4 for _, n in cores),
                  "sum": sum(v for v, _ in cores), "skin": sum(p["wk_skin_area"] for p in pieces)}
    """)
    # cores: 0.6 voxel inside the skin, voxels by the open base left out (rays escape): ~80 % of 4.19 m3; a shell
    # cut (the bug this guards) held ~30 %
    assert res["n"] >= 15 and res["neg"] == 0 and res["coreless"] == 0 and res["sum"] > 0.7 * 4.19, res
    assert res["skin"] > 0.9 * 4 * 3.14159 * 0.9, res                 # the scan's surface (open base) on the pieces
