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
