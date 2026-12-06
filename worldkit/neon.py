"""Neon and LED light sources (any video): a glowing-tube material with a hot core, halo rings sitting in an
aluminium channel with wall mounts, and chasing pulses as loop drivers.

    from worldkit import neon
    halo = neon.ring("halo0", radius=1.9, tube=0.045, colour=(1.0, 0.02, 0.45), mount=0.22)  # tube + channel + mounts
    neon.pulse(halo.data.materials[0], N=1680, i=3, base=0.35, peak=0.35, laps=8, lag=0.7)   # a pulse chasing a row
    strip = neon.material("seam", (0.0, 0.6, 1.0), strength=0.5)                              # any emissive strip
    neon.fit_strength((1.0, 0.02, 0.45))      # the brightest camera strength that still reads as that colour

Two strengths: the camera (and its reflections) sees `strength`, which must stay low for the colour to survive the
view transform (AgX turns a magenta tube at strength 2 nearly white: neon.saturation measures it through the
scene's own OCIO view, and the asset QA neon_white flags tubes under MIN_SAT); every other ray (diffuse, volume)
sees strength * `spill`, so the tubes light the walls and the haze in their colour. Keep the room dark.

A ring lies in its local YZ plane (axis along local X, origin at its centre): place it across a corridor with its
X along the corridor. The tube is slot 0 (its own material, so each ring pulses alone), the channel and mounts
slot 1. Drivers are simple expressions of the loop phase p (worldkit.loops.driver): periodic, no Python at render.
"""
import math

import bmesh
import bpy
from mathutils import Vector


MIN_SAT = 0.4        # displayed HSV saturation a lit tube keeps (QA neon_white); its colour's own must reach 0.55
DRIVE = "neon_drive"  # the Value node holding a neon material's camera strength (what neon.pulse drives)
SLEEVE = "wk_sleeve"  # face attribute marking a tube's glow sleeve (1) in a neon material
GLOW_FALLOFF = 6.0    # the sleeve's glow ~ cos(view angle)**this: a halo hugging the tube, not a fat tube
_PROC = {}


def _processor(scene=None):
    """The OCIO CPU processor of the scene's view (view transform, look), scene linear in, display out."""
    import os
    import PyOpenColorIO as OCIO
    vs = (scene or bpy.context.scene).view_settings
    ds = (scene or bpy.context.scene).display_settings
    key = (ds.display_device, vs.view_transform, vs.look)
    if key not in _PROC:
        cfg = OCIO.Config.CreateFromFile(os.path.join(bpy.utils.resource_path("LOCAL"),
                                                      "datafiles", "colormanagement", "config.ocio"))
        dvt = OCIO.DisplayViewTransform(src=OCIO.ROLE_SCENE_LINEAR, display=ds.display_device, view=vs.view_transform)
        pipe = OCIO.LegacyViewingPipeline()
        pipe.setDisplayViewTransform(dvt)
        if vs.look and vs.look != "None":
            pipe.setLooksOverride(vs.look)
            pipe.setLooksOverrideEnabled(True)
        _PROC[key] = pipe.getProcessor(cfg).getDefaultCPUProcessor()
    return _PROC[key]


def display(rgb, scene=None):
    """The display colour (0..1) of scene-linear radiance `rgb` under the scene's view, look and exposure."""
    vs = (scene or bpy.context.scene).view_settings
    k = 2.0 ** vs.exposure
    return [min(1.0, max(0.0, x)) for x in _processor(scene).applyRGB([float(c) * k for c in rgb[:3]])]


def saturation(colour, strength, core=0.0, scene=None):
    """Displayed HSV saturation of a tube of `colour` at emission `strength` (its centre, `core` whitened)."""
    c = [x * (1 - core) + core for x in colour[:3]]
    d = display([x * strength for x in c], scene)
    return 0.0 if max(d) <= 0 else 1 - min(d) / max(d)


def fit_strength(colour, keep=MIN_SAT, core=0.0, scene=None, hi=20.0):
    """The highest camera strength at which `colour` still displays with saturation `keep` (bisection; 0 when even
    a dim tube of that colour is paler)."""
    lo = 0.02
    if saturation(colour, lo, core, scene) < keep:
        return 0.0
    if saturation(colour, hi, core, scene) >= keep:
        return hi
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if saturation(colour, mid, core, scene) >= keep else (lo, mid)
    return lo


def material(name, colour, strength=0.5, core=0.08, spill=8.0, glow=0.5):
    """A lit tube: emission `colour`, a little whiter toward the middle of the tube as seen from the camera (`core`),
    dark glass when off. Camera, glossy and transmission rays see `strength` (the Value node DRIVE): keep it under
    fit_strength(colour) or AgX turns it white (the loop room's tunnel at 2.5..32: white rings, 2026-12-06). Other
    rays see strength * `spill`: the light the tube throws on the room and the haze. A ring's glow sleeve (faces
    tagged SLEEVE) shows the pure colour at strength * `glow`."""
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
    drive = N.new("ShaderNodeValue")
    drive.name = drive.label = DRIVE
    drive.outputs[0].default_value = strength
    lp = N.new("ShaderNodeLightPath")
    seen = N.new("ShaderNodeMath")                             # camera | glossy | transmission: what the eye sees
    seen.operation = "MAXIMUM"
    L.new(lp.outputs["Is Camera Ray"], seen.inputs[0])
    L.new(lp.outputs["Is Glossy Ray"], seen.inputs[1])
    seen2 = N.new("ShaderNodeMath")
    seen2.operation = "MAXIMUM"
    L.new(seen.outputs[0], seen2.inputs[0])
    L.new(lp.outputs["Is Transmission Ray"], seen2.inputs[1])
    gain = N.new("ShaderNodeMix")                              # spill when unseen, 1 when seen
    gain.data_type = "FLOAT"
    L.new(seen2.outputs[0], gain.inputs["Factor"])
    gain.inputs[2].default_value = spill
    gain.inputs[3].default_value = 1.0
    st = N.new("ShaderNodeMath")
    st.operation = "MULTIPLY"
    L.new(drive.outputs[0], st.inputs[0])
    L.new(gain.outputs[0], st.inputs[1])
    L.new(st.outputs[0], b.inputs["Emission Strength"])
    # the glow sleeve (faces whose SLEEVE attribute is 1, neon.ring glow=): pure colour, dimmer than the tube (so it
    # stays saturated), densest along the tube and fading steeply to the sleeve's silhouette, ADDED over a clear
    # sleeve (the tube shows through; an opaque mix made thick solid tubes, 2026-12-06), seen by camera and glossy
    # rays only (no shadow, no extra light). It is the colour halo a lens and the air give real neon.
    att = N.new("ShaderNodeAttribute")
    att.attribute_type = "GEOMETRY"
    att.attribute_name = SLEEVE
    lw2 = N.new("ShaderNodeLayerWeight")
    lw2.inputs["Blend"].default_value = 0.5
    inv2 = N.new("ShaderNodeMath")
    inv2.operation = "SUBTRACT"
    inv2.inputs[0].default_value = 1.0
    L.new(lw2.outputs["Facing"], inv2.inputs[1])
    fall = N.new("ShaderNodeMath")
    fall.operation = "POWER"
    fall.inputs[1].default_value = GLOW_FALLOFF
    L.new(inv2.outputs[0], fall.inputs[0])
    alpha = N.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    L.new(fall.outputs[0], alpha.inputs[0])
    L.new(seen2.outputs[0], alpha.inputs[1])
    gs = N.new("ShaderNodeMath")
    gs.operation = "MULTIPLY"
    gs.inputs[1].default_value = glow
    L.new(drive.outputs[0], gs.inputs[0])
    gs2 = N.new("ShaderNodeMath")
    gs2.operation = "MULTIPLY"
    L.new(gs.outputs[0], gs2.inputs[0])
    L.new(alpha.outputs[0], gs2.inputs[1])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*colour, 1)
    L.new(gs2.outputs[0], em.inputs["Strength"])
    tr = N.new("ShaderNodeBsdfTransparent")
    sleeve = N.new("ShaderNodeAddShader")
    L.new(tr.outputs[0], sleeve.inputs[0])
    L.new(em.outputs[0], sleeve.inputs[1])
    out = N.new("ShaderNodeMixShader")
    L.new(att.outputs["Fac"], out.inputs[0])
    L.new(b.outputs[0], out.inputs[1])
    L.new(sleeve.outputs[0], out.inputs[2])
    L.new(out.outputs[0], N["Material Output"].inputs["Surface"])
    m["wk_neon"] = list(colour)
    m["wk_neon_core"] = core
    return m


def strength_path(mat):
    """The data path of a material's camera emission strength: its DRIVE node, else the Principled input."""
    if mat.node_tree.nodes.get(DRIVE) is not None:
        return f'nodes["{DRIVE}"].outputs[0].default_value'
    return 'nodes["Principled BSDF"].inputs["Emission Strength"].default_value'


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


def ring(name, radius=1.9, tube=0.045, colour=(1.0, 0.02, 0.45), strength=0.5, channel=True, mount=0.0,
         segments=96, tube_segments=12, collection=None, channel_mat=None, spill=8.0, glow=None):
    """A neon halo: a tube of radius `tube` on a circle of `radius` (local YZ plane), sitting in a U channel
    (channel=True) with two horizontal mounts `mount` m long to the walls at +-Y (0: none), wrapped in a glow sleeve
    `glow` m thick (default 0.6 * tube; 0: none). Returns the object (tube material in slot 0: its own, for
    neon.pulse)."""
    glow = 0.6 * tube if glow is None else glow
    bm = bmesh.new()
    S, T = segments, tube_segments
    sleeve = bm.faces.layers.float.new(SLEEVE)
    for r_t, tag in ((tube, 0.0), (tube + glow, 1.0)) if glow > 0 else ((tube, 0.0),):
        rings = []
        for a in range(segments):
            th = 2 * math.pi * a / segments
            c = Vector((0.0, radius * math.cos(th), radius * math.sin(th)))
            n = c.normalized()
            rings.append([bm.verts.new(c + (n * math.cos(2 * math.pi * b / tube_segments) + Vector((1, 0, 0)) *
                                            math.sin(2 * math.pi * b / tube_segments)) * r_t)
                          for b in range(tube_segments)])
        for a in range(S):
            for b in range(T):
                f = bm.faces.new((rings[a][b], rings[(a + 1) % S][b], rings[(a + 1) % S][(b + 1) % T],
                                  rings[a][(b + 1) % T]))
                f.smooth = True
                f[sleeve] = tag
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
    me.materials.append(material(f"{name}_tube", colour, strength, spill=spill))
    if channel or mount > 0:
        me.materials.append(channel_mat or channel_material())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    ob["wk_neon"] = list(colour)
    return ob


def pulse_expr(i, base=0.35, peak=0.35, laps=8, lag=0.7, sharp=3, flash=None):
    """Expression of the loop phase p: `base` glow plus a pulse `laps` times round the loop, unit i of a row lagging
    i*lag rad behind the one before (it chases along the row). flash: (window expression, amount, laps, lag): a
    fast sequential flash while the window is up (a room's peak; a flash may go white: it is a beat)."""
    e = f"{base:.3f} + {peak:.3f}*max(0, cos(p*{int(laps)} - {i * lag:.3f}))**{int(sharp)}"
    if flash:
        w, amount, flaps, flag = flash
        e += f" + ({w})*{amount:.3f}*max(0, cos(p*{int(flaps)} - {i * flag:.3f}))**8"
    return e


def pulse(mat, N, i, base=0.35, peak=0.35, laps=8, lag=0.7, sharp=3, flash=None, start=1, of_fit=False):
    """Drive a neon material's camera strength (strength_path) with pulse_expr (periodic in N). of_fit: base, peak
    and the flash amount are fractions of fit_strength of the material's colour (each colour at its own brightest
    saturated level: a palette row then reads even, and 1.0 is the edge of washing out). Returns the expression."""
    from . import loops
    if of_fit:
        f = fit_strength(mat["wk_neon"], core=float(mat.get("wk_neon_core", 0.0)))
        base, peak = base * f, peak * f
        if flash:
            flash = (flash[0], flash[1] * f, *flash[2:])
    e = pulse_expr(i, base, peak, laps, lag, sharp, flash)
    loops.driver(mat.node_tree, strength_path(mat), None, N, e, start)
    return e
