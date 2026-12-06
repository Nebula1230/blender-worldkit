"""Neon and LED light sources (any video): a glowing-tube material with a hot core, halo rings sitting in an
aluminium channel with wall mounts, and chasing pulses as loop drivers.

    from worldkit import neon
    halo = neon.ring("halo0", radius=1.9, tube=0.045, colour=(1.0, 0.25, 0.7), mount=0.22)   # tube + channel + mounts
    neon.pulse(halo.data.materials[0], N=1680, i=3, base=2.5, peak=7, laps=8, lag=0.7)       # a pulse chasing a row
    strip = neon.material("seam", (0.2, 0.9, 1.0), strength=2)                                # any emissive strip

Neon reads as colour only in the dark and under WHITE_OUT (AgX bleaches brighter emission): light the room with
the tubes, not with fill lights, and keep haze thin.

A ring lies in its local YZ plane (axis along local X, origin at its centre): place it across a corridor with its
X along the corridor. The tube is slot 0 (its own material, so each ring pulses alone), the channel and mounts
slot 1. Drivers are simple expressions of the loop phase p (worldkit.loops.driver): periodic, no Python at render.
"""
import math

import bmesh
import bpy
from mathutils import Vector


WHITE_OUT = 12.0     # emission strength above which AgX's path to white bleaches a saturated colour (QA neon_white)


def material(name, colour, strength=6.0, core=0.2):
    """A lit tube: emission `colour` at `strength`, a little whiter toward the middle of the tube as seen from the
    camera (`core`), dark glass when off. Keep strength under WHITE_OUT: AgX turns brighter colour white (the loop
    room's first tunnel at 32 with core 0.6: white rings in a grey haze, 2026-12-06)."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.03, 0.03, 0.035, 1)
    b.inputs["Roughness"].default_value = 0.2
    lw = N.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    inv = N.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    L.new(lw.outputs["Facing"], inv.inputs[1])
    k = N.new("ShaderNodeMath")
    k.operation = "MULTIPLY"
    k.inputs[1].default_value = core
    L.new(inv.outputs[0], k.inputs[0])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(k.outputs[0], mix.inputs["Factor"])
    mix.inputs[6].default_value = (*colour, 1)
    mix.inputs[7].default_value = (1.0, 1.0, 1.0, 1)
    L.new(mix.outputs[2], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    m["wk_neon"] = list(colour)
    return m


def channel_material(name="neon_channel"):
    """Black anodised aluminium for channels, brackets and mounts (it disappears; the tube reads)."""
    from . import lookdev
    return lookdev.varied(name, (0.025, 0.025, 0.028), 0.38, var=0.25, scale=60.0, rough_var=0.1, Metallic=1.0)


def _channel_profile(tube):
    """A U channel's section (radial offset, axial), open toward the ring's centre, holding a tube of radius tube."""
    w, t = tube + 0.012, 0.006
    back_out, back_in, lip = tube + 0.03, tube + 0.018, -tube * 0.35
    return [(back_out, -w), (back_out, w), (lip, w), (lip, w - t), (back_in, w - t), (back_in, -w + t),
            (lip, -w + t), (lip, -w)]


def ring(name, radius=1.9, tube=0.045, colour=(1.0, 0.3, 0.7), strength=6.0, channel=True, mount=0.0,
         segments=96, tube_segments=12, collection=None, channel_mat=None):
    """A neon halo: a tube of radius `tube` on a circle of `radius` (local YZ plane), sitting in a U channel
    (channel=True) with two horizontal mounts `mount` m long to the walls at +-Y (0: none). Returns the object
    (tube material in slot 0: its own, for neon.pulse)."""
    bm = bmesh.new()
    rings = []
    for a in range(segments):
        th = 2 * math.pi * a / segments
        c = Vector((0.0, radius * math.cos(th), radius * math.sin(th)))
        n = c.normalized()
        rings.append([bm.verts.new(c + (n * math.cos(2 * math.pi * b / tube_segments) + Vector((1, 0, 0)) *
                                        math.sin(2 * math.pi * b / tube_segments)) * tube)
                      for b in range(tube_segments)])
    S, T = segments, tube_segments
    for a in range(S):
        for b in range(T):
            f = bm.faces.new((rings[a][b], rings[(a + 1) % S][b], rings[(a + 1) % S][(b + 1) % T],
                              rings[a][(b + 1) % T]))
            f.smooth = True
    if channel:
        prof = _channel_profile(tube)
        secs = []
        for a in range(segments):
            th = 2 * math.pi * a / segments
            cy, sz = math.cos(th), math.sin(th)
            secs.append([bm.verts.new((ax, (radius + dr) * cy, (radius + dr) * sz)) for dr, ax in prof])
        P = len(prof)
        for a in range(S):
            for j in range(P):
                f = bm.faces.new((secs[a][j], secs[a][(j + 1) % P], secs[(a + 1) % S][(j + 1) % P],
                                  secs[(a + 1) % S][j]))
                f.material_index = 1
    if mount > 0:
        back = radius + (tube + 0.03 if channel else tube)
        for sg in (1, -1):                                    # a square bar to each wall and a plate on it
            for (sx, sy, sz, cy) in ((0.04, mount, 0.04, sg * (back + mount / 2)),
                                     (0.16, 0.012, 0.16, sg * (back + mount - 0.006))):
                r = bmesh.ops.create_cube(bm, size=1.0)
                for v in r["verts"]:
                    v.co = Vector((v.co.x * sx, v.co.y * sy + cy, v.co.z * sz))
                for f in {f for v in r["verts"] for f in v.link_faces}:
                    f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    from . import prims
    prims.box_uv(bm, [f for f in bm.faces if f.material_index == 1], 1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material(f"{name}_tube", colour, strength))
    if channel or mount > 0:
        me.materials.append(channel_mat or channel_material())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    ob["wk_neon"] = list(colour)
    return ob


def pulse_expr(i, base=2.5, peak=7.0, laps=8, lag=0.7, sharp=3, flash=None):
    """Expression of the loop phase p: `base` glow plus a pulse `laps` times round the loop, unit i of a row lagging
    i*lag rad behind the one before (it chases along the row). flash: (window expression, amount, laps, lag): a
    fast sequential flash while the window is up (a room's peak; a flash may go white: it is a beat)."""
    e = f"{base:.3f} + {peak:.3f}*max(0, cos(p*{int(laps)} - {i * lag:.3f}))**{int(sharp)}"
    if flash:
        w, amount, flaps, flag = flash
        e += f" + ({w})*{amount:.3f}*max(0, cos(p*{int(flaps)} - {i * flag:.3f}))**8"
    return e


def pulse(mat, N, i, base=2.5, peak=7.0, laps=8, lag=0.7, sharp=3, flash=None, start=1):
    """Drive a neon material's Emission Strength with pulse_expr (periodic in N). Returns the expression."""
    from . import loops
    e = pulse_expr(i, base, peak, laps, lag, sharp, flash)
    loops.driver(mat.node_tree, 'nodes["Principled BSDF"].inputs["Emission Strength"].default_value', None, N, e,
                 start)
    return e
