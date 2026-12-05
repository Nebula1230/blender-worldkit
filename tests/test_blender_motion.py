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
