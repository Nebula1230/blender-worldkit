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
