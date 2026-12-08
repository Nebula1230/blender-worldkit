"""Pixel-art look: built into the 3D, not filtered after it. Flat colour bands, dark outlines, fog toward a horizon
colour, rendered small (Eevee, no anti-aliasing) and blown up with hard pixels. A filter over a photoreal render gives
noisy dots (tested 2026-12-08 on the loop room); this look comes from the materials and the render.

    from worldkit import pixelart
    pixelart.setup(scene, pixel=3, outline=(0.02, 0.015, 0.04), fog=(8.0, 40.0))   # 1080x1920 -> 360x640 render
    m = pixelart.toon("stone", (0.18, 0.2, 0.3), pattern="brick", scale=2.5)   # flat bands, broken along mortar
    g = pixelart.glow("lantern", (1.0, 0.8, 0.4))         # flat emissive colour (a lamp, a soul)
    pixelart.upscale_filter(4)                             # ffmpeg: "scale=iw*4:ih*4:flags=neighbor"

Materials are Eevee "Shader to RGB" toon ramps (CONSTANT steps): render pixel scenes with Eevee (cheap: a 270x480
frame is a fraction of a second on a GPU). Outlines come from depth and normal edges in the compositor, one render
pixel wide (= `pixel` screen pixels after the blow-up, like hand-drawn sprites).
"""
import colorsys

NEAREST = "neighbor"


def _shade(rgb, value, sat=1.0, hue_shift=0.0):
    """rgb with its HSV value scaled by `value` and saturation by `sat`, hue nudged (shadows toward cool)."""
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    return colorsys.hsv_to_rgb((h + hue_shift) % 1.0, min(1.0, s * sat), min(1.0, v * value))


def bands(rgb, shades=3):
    """The flat colours of a toon material, darkest first: shadows shift cooler and more saturated (pixel-art
    habit), highlights warmer and paler."""
    if shades < 2:
        return [tuple(rgb)]
    out = []
    for i in range(shades):
        t = i / (shades - 1)
        out.append(_shade(rgb, 0.45 + 0.8 * t, sat=1.25 - 0.45 * t, hue_shift=-0.03 * (1 - t) + 0.015 * t))
    return out


PATTERNS = ("brick", "planks", "noise", "ripple", "tiles")


def toon(name, rgb, shades=3, steps=None, pattern=None, scale=1.0, strength=0.25):
    """An Eevee toon material: diffuse lighting -> Shader to RGB -> a CONSTANT colour ramp of `shades` flat bands
    of rgb (bands()) -> emission, so the screen shows exactly those colours. steps: the light levels where each
    band starts (default evenly over 0.05 .. 0.6). pattern: "brick", "planks", "noise", "ripple" or "tiles" in
    object space (`scale` = pattern units per metre) nudges the light level by up to `strength`, so the bands break
    along mortar lines, planks or ripples: pixel-art texture, still only the palette's colours."""
    if pattern is not None and pattern not in PATTERNS:
        raise ValueError(f"toon {name}: pattern {pattern!r} not in {PATTERNS}")
    import bpy
    m = bpy.data.materials.get(f"px_{name}")
    if m is not None:
        return m
    m = bpy.data.materials.new(f"px_{name}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    dif.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    cols = bands(rgb, shades)
    stops = steps or [0.0] + [0.05 + 0.55 * i / max(1, shades - 1) for i in range(1, shades)]
    el = ramp.color_ramp.elements
    while len(el) < len(cols):
        el.new(0.5)
    for e, pos, c in zip(el, stops, cols):
        e.position, e.color = pos, (*c, 1.0)
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    L = nt.links
    L.new(dif.outputs[0], s2r.inputs[0])
    L.new(s2r.outputs["Color"], bw.inputs[0])
    fac = bw.outputs[0]
    if pattern:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale, scale, scale)
        L.new(tc.outputs["Object"], mp.inputs["Vector"])
        if pattern in ("brick", "tiles", "planks"):
            tx = nt.nodes.new("ShaderNodeTexBrick")
            tx.inputs["Color1"].default_value = (1, 1, 1, 1)
            tx.inputs["Color2"].default_value = (0.75, 0.75, 0.75, 1)
            tx.inputs["Mortar"].default_value = (0, 0, 0, 1)
            tx.inputs["Mortar Size"].default_value = 0.03
            if pattern == "tiles":
                tx.offset = 0.0
                tx.inputs["Row Height"].default_value = tx.inputs["Brick Width"].default_value = 0.5
            if pattern == "planks":
                tx.inputs["Brick Width"].default_value = 2.5
                tx.inputs["Row Height"].default_value = 0.25
                tx.inputs["Mortar Size"].default_value = 0.015
            val = tx.outputs["Color"]
        elif pattern == "ripple":
            tx = nt.nodes.new("ShaderNodeTexWave")
            tx.wave_type = "RINGS"
            tx.inputs["Distortion"].default_value = 6.0
            val = tx.outputs["Fac"]
        else:
            tx = nt.nodes.new("ShaderNodeTexNoise")
            tx.inputs["Detail"].default_value = 1.0
            val = tx.outputs["Fac"]
        L.new(mp.outputs[0], tx.inputs["Vector"])
        pbw = nt.nodes.new("ShaderNodeRGBToBW")
        L.new(val, pbw.inputs[0])
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = 0.6
        L.new(pbw.outputs[0], sub.inputs[0])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "MULTIPLY_ADD"
        L.new(sub.outputs[0], add.inputs[0])
        add.inputs[1].default_value = strength
        L.new(fac, add.inputs[2])
        fac = add.outputs[0]
    L.new(fac, ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs[0], out.inputs["Surface"])
    m["wk_pixel"] = "toon"
    return m


def glow(name, rgb, strength=1.0):
    """A flat emissive colour (lamps, embers, souls, the sun): the same on every pixel, unlit."""
    import bpy
    m = bpy.data.materials.get(f"px_{name}")
    if m is not None:
        return m
    m = bpy.data.materials.new(f"px_{name}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    m["wk_pixel"] = "glow"
    return m


def assign(ob, mat):
    """Give a mesh object `mat` (replacing its slots; shared meshes get an object-level slot so instances of one
    mesh can wear different colours)."""
    if ob.type != "MESH":
        return ob
    if not ob.material_slots:
        ob.data.materials.append(None)
    for sl in ob.material_slots:
        sl.link = "OBJECT"
        sl.material = mat
    return ob


def setup(scene, pixel=3, outline=(0.02, 0.015, 0.04), edge=0.08, normal_edge=0.6, fog=None, fog_colour=None):
    """Render `scene` as pixel art: resolution / `pixel` (1080x1920 -> 360x640 at 3, the detailed look), Eevee, one sample, no pixel
    filter (hard edges), Standard view transform (colours stay the palette's). Compositor: outlines where depth
    jumps (> `edge`, relative) or normals turn (> `normal_edge`), in `outline` colour; fog (start, depth metres)
    blends toward `fog_colour` (default: the world colour) with distance, the cheap depth that pixel art uses."""
    import bpy
    r = scene.render
    r.engine = "BLENDER_EEVEE_NEXT"
    base = scene.get("wk_pixel_base") or (r.resolution_x, r.resolution_y)    # the frame size, kept across calls
    scene["wk_pixel_base"] = list(base)
    if base[0] % pixel or base[1] % pixel:
        raise ValueError(f"pixelart.setup: {base[0]}x{base[1]} is not a multiple of pixel {pixel} "
                         f"(the blow-up would not land on the frame size)")
    r.resolution_x, r.resolution_y = base[0] // pixel, base[1] // pixel
    r.resolution_percentage = 100
    r.filter_size = 0.0
    scene.eevee.taa_render_samples = 1
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    if fog:
        vl.use_pass_mist = True
        w = scene.world or bpy.data.worlds.new("px_world")
        scene.world = w
        w.mist_settings.start, w.mist_settings.depth = fog
        w.mist_settings.falloff = "LINEAR"
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    L = nt.links
    img = rl.outputs["Image"]
    if fog:
        fc = fog_colour or tuple(scene.world.color)
        mix = nt.nodes.new("CompositorNodeMixRGB")
        mix.inputs[2].default_value = (*fc, 1.0)
        L.new(rl.outputs["Mist"], mix.inputs[0])
        L.new(img, mix.inputs[1])
        img = mix.outputs[0]
    # depth edges: log depth (near detail, far calm) through a Sobel, thresholded
    lg = nt.nodes.new("CompositorNodeMath")
    lg.operation = "LOGARITHM"
    lg.inputs[1].default_value = 2.718281828
    L.new(rl.outputs["Depth"], lg.inputs[0])
    sob = nt.nodes.new("CompositorNodeFilter")
    sob.filter_type = "SOBEL"
    L.new(lg.outputs[0], sob.inputs["Image"])
    bw = nt.nodes.new("CompositorNodeRGBToBW")
    L.new(sob.outputs[0], bw.inputs[0])
    gt = nt.nodes.new("CompositorNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = edge
    L.new(bw.outputs[0], gt.inputs[0])
    # normal edges: creases and silhouettes against walls at the same depth
    sobn = nt.nodes.new("CompositorNodeFilter")
    sobn.filter_type = "SOBEL"
    L.new(rl.outputs["Normal"], sobn.inputs["Image"])
    bwn = nt.nodes.new("CompositorNodeRGBToBW")
    L.new(sobn.outputs[0], bwn.inputs[0])
    gtn = nt.nodes.new("CompositorNodeMath")
    gtn.operation = "GREATER_THAN"
    gtn.inputs[1].default_value = normal_edge
    L.new(bwn.outputs[0], gtn.inputs[0])
    mx = nt.nodes.new("CompositorNodeMath")
    mx.operation = "MAXIMUM"
    L.new(gt.outputs[0], mx.inputs[0])
    L.new(gtn.outputs[0], mx.inputs[1])
    ink = nt.nodes.new("CompositorNodeMixRGB")
    ink.inputs[2].default_value = (*outline, 1.0)
    L.new(mx.outputs[0], ink.inputs[0])
    L.new(img, ink.inputs[1])
    L.new(ink.outputs[0], comp.inputs["Image"])
    scene["wk_pixel"] = int(pixel)
    return scene


def upscale_filter(pixel=4):
    """The ffmpeg filter that blows a pixel render up to full size with hard pixels (no smoothing)."""
    return f"scale=iw*{int(pixel)}:ih*{int(pixel)}:flags={NEAREST}"
