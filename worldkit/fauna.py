"""Small life in the sky: flocks of birds circling (kites over a site, egrets over a river), each a body and
two flapping wings on looping keyframes. Motion blur turns the flaps into a blur, like a real camera.

    from worldkit import fauna
    fauna.flock("kites", (150, 220), n=22, radius=90, h=55, seed=1)               # dark, gliding
    fauna.flock("egrets", (0, 10), n=16, radius=70, h=18, seed=2, dark=False)
"""
import math
import random

import bmesh
import bpy


def _mat(name, rgb, rough=0.6):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def _link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def flock(name, center, n, radius, h, seed, dark=True, span=1.3):
    rnd = random.Random(seed)
    m = _mat("kite" if dark else "egret", (0.05, 0.04, 0.035) if dark else (0.85, 0.84, 0.8), 0.6)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.09)
    bmesh.ops.scale(bm, vec=(1.0, 2.6, 0.8), verts=list(bm.verts))
    body_me = bpy.data.meshes.new(name + "_body")
    bm.to_mesh(body_me)
    bm.free()
    body_me.materials.append(m)
    wing_me = {}
    for s in (-1, 1):
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in ((0, 0.12, 0), (s * span / 2, 0.02, 0.02), (s * span / 2 * 0.8, -0.14, 0.0), (0, -0.12, 0))]
        bm.faces.new(vs if s > 0 else vs[::-1])
        me = bpy.data.meshes.new(f"{name}_wing{s}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        wing_me[s] = me
    fps = bpy.context.scene.render.fps
    for i in range(n):
        piv = _link(bpy.data.objects.new(f"{name}_pivot{i}", None))
        piv.location = (center[0] + rnd.uniform(-radius, radius) * 0.4, center[1] + rnd.uniform(-radius, radius) * 0.4, 0.0)
        period = rnd.uniform(14, 28) * fps * (radius / 60.0) ** 0.5
        a0, d = rnd.uniform(0, 6.28), rnd.choice((-1, 1))
        piv.rotation_euler = (0, 0, a0)
        piv.keyframe_insert("rotation_euler", index=2, frame=0)
        piv.rotation_euler = (0, 0, a0 + d * 2 * math.pi)
        piv.keyframe_insert("rotation_euler", index=2, frame=period)
        for fc in piv.animation_data.action.fcurves:
            fc.extrapolation = "LINEAR"
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
        body = _link(bpy.data.objects.new(f"{name}_b{i}", body_me))
        body.parent = piv
        r = rnd.uniform(radius * 0.4, radius)
        body.location = (r, 0.0, h + rnd.uniform(-h * 0.35, h * 0.35))
        body.rotation_euler = (rnd.uniform(-0.15, 0.15), -d * 0.35, 0.0 if d > 0 else math.pi)
        flap = rnd.uniform(5.0, 8.0)
        for s in (-1, 1):
            w = _link(bpy.data.objects.new(f"{name}_w{i}{s}", wing_me[s]))
            w.parent = body
            gl = rnd.random() < 0.6                              # kites glide most of the time, then flap
            for k, ang in enumerate((0.55, -0.45, 0.55) if not gl else (0.12, 0.05, 0.12)):
                w.rotation_euler = (0.0, -s * ang, 0.0)
                w.keyframe_insert("rotation_euler", index=1, frame=k * flap)
            fc = w.animation_data.action.fcurves[0]
            fc.modifiers.new("CYCLES")
    print(f"[fauna] {name}: {n} {'kites' if dark else 'egrets'} over {center}", flush=True)
