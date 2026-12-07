"""Colour continuity at the source: every material of a class (sand, a stone, mudbrick...) is calibrated to one
palette albedo, whatever code made it, whatever texture it uses and whichever shot builds it. Without this the
same stone is created in several places with slightly different tints and textures and drifts shot to shot.

    from worldkit import lookdev
    PALETTE = {"sand": {"linear": (0.38, 0.30, 0.21)}, "limestone": "#b8a88e"}   # albedo: linear, or sRGB hex/0..1
    RULES = [("sand", ["plateau*", "sand*", "terrain_blend*"]), ("limestone", ["core_stone*", "crow_stone*"])]
    rows = lookdev.calibrate_scene(PALETTE, RULES)                             # -> [(material, key, measured, gain)]
    print(lookdev.report(rows))

How: the mean albedo of a material's Base Color is estimated by evaluating its node graph on mean values (image
textures: the mean of a 64x64 copy, linearised; Mix / Hue-Saturation / Bright-Contrast / Gamma / Invert / RGB /
Color Ramp nodes; noise and attribute factors at their typical value). A "wk_palette" multiply node is inserted
before Base Color with the per-channel gain target / measured (clamped), so the texture's detail is kept and only
its mean colour moves. Re-running updates that node (idempotent). Materials whose graph cannot be evaluated are
listed and left alone. No render, deterministic.
"""
import fnmatch

import bpy

NODE = "wk_palette"
_IMG_MEAN = {}


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def colour(v):
    """'#rrggbb', (r, g, b) in 0..1 or 0..255 (sRGB), or {"linear": (r, g, b)} (albedo) -> linear (r, g, b)."""
    if isinstance(v, dict):
        return tuple(float(x) for x in v["linear"][:3])
    if isinstance(v, str):
        v = v.lstrip("#")
        v = tuple(int(v[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    elif max(v[:3]) > 1.0:
        v = tuple(x / 255.0 for x in v[:3])
    return tuple(srgb_to_linear(x) for x in v[:3])


def _image_mean(img):
    key = (img.filepath, img.colorspace_settings.name)
    if key in _IMG_MEAN:
        return _IMG_MEAN[key]
    out = None
    try:
        path = bpy.path.abspath(img.filepath) if img.filepath else None
        cp = bpy.data.images.load(path, check_existing=False) if path else img.copy()
        cp.colorspace_settings.name = img.colorspace_settings.name
        if cp.size[0] > 64 or cp.size[1] > 64:
            cp.scale(64, 64)
        px = list(cp.pixels[:])
        n = len(px) // 4
        if n:
            s = [sum(px[c::4]) / n for c in range(3)]
            if not cp.is_float and cp.colorspace_settings.name.lower().startswith("srgb"):
                s = [srgb_to_linear(x) for x in s]
            out = tuple(s)
        bpy.data.images.remove(cp)
    except Exception as e:                                       # missing file, packed image...
        print(f"[lookdev] image {img.name}: no mean ({type(e).__name__})", flush=True)
    _IMG_MEAN[key] = out
    return out


def _lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _val(sock, seen):
    """Mean scalar of a socket (linked or not)."""
    if not sock.is_linked:
        v = sock.default_value
        try:
            return float(v)
        except TypeError:
            return _lum(tuple(v)[:3])
    c = _eval(sock.links[0].from_socket, seen)
    if c is None:                     # a mask or coordinate-driven factor: its typical value (deterministic, so the
        return 0.5                    # same graph measures the same in every shot, which is what continuity needs)
    return c if isinstance(c, float) else _lum(c)


def _col(sock, seen):
    """Mean colour of a socket (linked or not)."""
    if not sock.is_linked:
        v = sock.default_value
        try:
            return tuple(v)[:3]
        except TypeError:
            return (float(v),) * 3
    c = _eval(sock.links[0].from_socket, seen)
    if c is None:
        return None
    return (c,) * 3 if isinstance(c, float) else c


def _mix(blend, fac, a, b):
    if blend == "MULTIPLY":
        return tuple(x * (1 - fac + fac * y) for x, y in zip(a, b))
    if blend == "ADD":
        return tuple(x + fac * y for x, y in zip(a, b))
    if blend == "SUBTRACT":
        return tuple(x - fac * y for x, y in zip(a, b))
    if blend == "SCREEN":
        return tuple(1 - (1 - x) * (1 - fac * y) for x, y in zip(a, b))
    if blend == "DARKEN":
        return _lerp(a, tuple(min(x, y) for x, y in zip(a, b)), fac)
    if blend == "LIGHTEN":
        return _lerp(a, tuple(max(x, y) for x, y in zip(a, b)), fac)
    if blend == "OVERLAY":
        return _lerp(a, tuple(2 * x * y if x < 0.5 else 1 - 2 * (1 - x) * (1 - y) for x, y in zip(a, b)), fac)
    return _lerp(a, b, fac)                                       # MIX and the rest


def _eval(out, seen):
    """Mean value of a node output: a colour tuple, a float, or None (cannot evaluate)."""
    n = out.node
    key = (n.name, out.identifier)
    if key in seen:
        return seen[key]
    seen[key] = None                                              # cycles: unknown
    t = n.bl_idname
    r = None
    if t == "ShaderNodeTexImage":
        m = _image_mean(n.image) if n.image else None
        r = m if out.name == "Color" else (1.0 if out.name == "Alpha" else None)
    elif t == "ShaderNodeRGB":
        r = tuple(out.default_value)[:3]
    elif t == "ShaderNodeValue":
        r = float(out.default_value)
    elif t in ("ShaderNodeMix", "ShaderNodeMixRGB"):
        if t == "ShaderNodeMix" and n.data_type != "RGBA":
            fac = _val(n.inputs[0], seen)
            a, b = _val(n.inputs[2], seen), _val(n.inputs[3], seen)
            r = None if None in (fac, a, b) else a + (b - a) * fac
        else:
            if t == "ShaderNodeMix":
                fs, a_s, b_s = n.inputs[0], n.inputs[6], n.inputs[7]
            else:
                fs, a_s, b_s = n.inputs[0], n.inputs[1], n.inputs[2]
            fac, a, b = _val(fs, seen), _col(a_s, seen), _col(b_s, seen)
            if None not in (fac, a, b):
                r = _mix(n.blend_type, max(0.0, min(1.0, fac)), a, b)
    elif t == "ShaderNodeHueSaturation":
        c, sat, val, fac = _col(n.inputs["Color"], seen), _val(n.inputs["Saturation"], seen), \
            _val(n.inputs["Value"], seen), _val(n.inputs["Fac"], seen)
        if None not in (c, sat, val, fac):
            y = _lum(c)
            adj = tuple(max(0.0, (y + (x - y) * sat) * val) for x in c)
            r = _lerp(c, adj, fac)
    elif t == "ShaderNodeBrightContrast":
        c, br, co = _col(n.inputs["Color"], seen), _val(n.inputs["Bright"], seen), _val(n.inputs["Contrast"], seen)
        if None not in (c, br, co):
            a = 1.0 + co
            r = tuple(max(0.0, a * x + br - co * 0.5) for x in c)
    elif t == "ShaderNodeGamma":
        c, g = _col(n.inputs["Color"], seen), _val(n.inputs["Gamma"], seen)
        if None not in (c, g):
            r = tuple(max(0.0, x) ** g for x in c)
    elif t == "ShaderNodeInvert":
        c, fac = _col(n.inputs["Color"], seen), _val(n.inputs["Fac"], seen)
        if None not in (c, fac):
            r = _lerp(c, tuple(1 - x for x in c), fac)
    elif t == "ShaderNodeValToRGB":
        f = _val(n.inputs["Fac"], seen)
        if f is not None:
            col = n.color_ramp.evaluate(max(0.0, min(1.0, f)))
            r = tuple(col)[:3] if out.name == "Color" else float(col[3])
    elif t == "ShaderNodeRGBCurve":
        r = _col(n.inputs["Color"], seen)                         # curves: identity on the mean
    elif t == "ShaderNodeMath":
        a, b = _val(n.inputs[0], seen), _val(n.inputs[1], seen)
        op = n.operation
        if None not in (a, b):
            r = {"MULTIPLY": a * b, "ADD": a + b, "SUBTRACT": a - b, "DIVIDE": a / b if b else a,
                 "POWER": abs(a) ** b, "MINIMUM": min(a, b), "MAXIMUM": max(a, b), "ABSOLUTE": abs(a),
                 "GREATER_THAN": float(a > b), "LESS_THAN": float(a < b)}.get(op, a)
            if op == "COMPARE":
                eps = _val(n.inputs[2], seen)
                r = float(abs(a - b) <= (eps or 0.0))
            if n.use_clamp:
                r = max(0.0, min(1.0, r))
    elif t == "ShaderNodeMapRange" and getattr(n, "data_type", "FLOAT") == "FLOAT":
        v, a0, a1, b0, b1 = (_val(n.inputs[i], seen) for i in range(5))
        u = 0.0 if a1 == a0 else (v - a0) / (a1 - a0)
        if n.clamp:
            u = max(0.0, min(1.0, u))
        r = b0 + (b1 - b0) * u
    elif t in ("ShaderNodeTexNoise", "ShaderNodeTexMusgrave", "ShaderNodeTexVoronoi", "ShaderNodeTexWave",
               "ShaderNodeTexMagic", "ShaderNodeTexGradient", "ShaderNodeTexChecker", "ShaderNodeTexBrick"):
        r = 0.5 if out.type == "VALUE" else (0.5, 0.5, 0.5)       # procedural masks: their typical mean
    elif t == "ShaderNodeObjectInfo" and out.name == "Random":
        r = 0.5                                                   # uniform per instance: its mean
    elif t in ("ShaderNodeAttribute", "ShaderNodeObjectInfo", "ShaderNodeVertexColor"):
        r = 1.0 if out.type == "VALUE" else (1.0, 1.0, 1.0)       # per-face shade around 1: neutral
    elif t == "ShaderNodeSeparateColor" or t == "ShaderNodeSeparateRGB":
        c = _col(n.inputs[0], seen)
        if c is not None:
            r = c[["Red", "Green", "Blue", "R", "G", "B"].index(out.name) % 3] if out.name in (
                "Red", "Green", "Blue", "R", "G", "B") else _lum(c)
    elif t in ("ShaderNodeCombineColor", "ShaderNodeCombineRGB", "ShaderNodeCombineXYZ"):
        v = [_val(s, seen) for s in n.inputs[:3]]
        r = None if None in v else tuple(v)
    elif t == "NodeReroute":
        r = _eval(n.inputs[0].links[0].from_socket, seen) if n.inputs[0].is_linked else None
    seen[key] = r
    return r


def _base_socket(m):
    if not m or not m.use_nodes or not m.node_tree:
        return None, None
    b = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    return (b, b.inputs["Base Color"]) if b else (None, None)


def mean_albedo(m):
    """Mean linear albedo of material `m` before any palette node, or None when it cannot be evaluated."""
    b, sock = _base_socket(m)
    if sock is None:
        return None
    if sock.is_linked and sock.links[0].from_node.name == NODE:
        sock = sock.links[0].from_node.inputs[6]
    c = _col(sock, {})
    return c if c is None else tuple(max(1e-4, x) for x in c)


def calibrate(m, target, strength=1.0, max_gain=4.0):
    """Move material `m`'s mean albedo to `target` (linear rgb). Returns (measured, gain) or None."""
    meas = mean_albedo(m)
    b, sock = _base_socket(m)
    if meas is None or sock is None:
        return None
    gain = tuple(min(max_gain, max(1.0 / max_gain, (t / x) ** strength)) for t, x in zip(target, meas))
    nt = m.node_tree
    node = nt.nodes.get(NODE)
    if node is None:
        node = nt.nodes.new("ShaderNodeMix")
        node.name = node.label = NODE
        node.data_type = "RGBA"
        node.blend_type = "MULTIPLY"
        node.inputs[0].default_value = 1.0
        if sock.is_linked:
            nt.links.new(sock.links[0].from_socket, node.inputs[6])
        else:
            node.inputs[6].default_value = (*tuple(sock.default_value)[:3], 1.0)
        nt.links.new(node.outputs[2], sock)
    node.inputs[7].default_value = (*gain, 1.0)
    return meas, gain


def calibrate_scene(palette, rules, strength=1.0, materials=None, log=print):
    """Calibrate every material whose name matches a rule (first match wins; Blender's .001 copies included).
    palette: {key: colour}; rules: [(key, [glob, ...])]. Returns [(material, key, measured, gain | None)]."""
    pal = {k: colour(v) for k, v in palette.items()}
    rows = []
    for m in (materials or bpy.data.materials):
        base = m.name.split(".")[0] if m.name[-4:-3] == "." and m.name[-3:].isdigit() else m.name
        key = next((k for k, globs in rules if any(fnmatch.fnmatch(base, g) for g in globs)), None)
        if key is None or key not in pal:
            continue
        res = calibrate(m, pal[key], strength)
        rows.append((m.name, key, res[0] if res else None, res[1] if res else None))
    n_ok = sum(1 for r in rows if r[3])
    if log:
        log(f"lookdev: {n_ok}/{len(rows)} materials calibrated to the palette"
            + (f"; not evaluable: {', '.join(r[0] for r in rows if not r[3])}" if n_ok < len(rows) else ""))
    return rows


def report(rows):
    """Markdown table of calibrate_scene rows."""
    L = ["| Material | Palette | Measured (lin) | Gain |", "|---|---|---|---|"]
    for name, key, meas, gain in rows:
        f = (lambda c: "-" if c is None else "(" + ", ".join(f"{x:.3f}" for x in c) + ")")
        L.append(f"| {name} | {key} | {f(meas)} | {f(gain)} |")
    return "\n".join(L)


def varied(name, rgb, rough=0.6, var=0.3, scale=6.0, detail=6.0, rough_var=0.15, **principled):
    """A material whose colour varies across the surface (object-space noise: +-var in tone, a hint of hue, roughness
    +-rough_var): cloth, paper, painted or wet floors, anything one flat colour would make read as plastic (asset QA
    flat_material / uniform_albedo). principled: other Principled inputs by name (e.g. Metallic=0.2)."""
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    for k, v in principled.items():
        b.inputs[k].default_value = v
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = scale, detail
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*[max(0.0, c * (1 - var)) for c in rgb], 1)
    ramp.color_ramp.elements[1].color = (*[min(1.0, c * (1 + var) + 0.01) for c in rgb], 1)
    L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.0, rough - rough_var)
    mr.inputs["To Max"].default_value = min(1.0, rough + rough_var)
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], b.inputs["Roughness"])
    return m


GLASS_PALETTE = [(0.04, 0.12, 0.75), (0.7, 0.04, 0.06), (0.95, 0.55, 0.06), (0.06, 0.34, 0.09),
                 (0.85, 0.78, 0.55), (0.35, 0.06, 0.6), (0.05, 0.3, 0.75)]


def starfield(name, base=(0.010, 0.014, 0.035), density=14.0, size=0.12, strength=4.0, colour=(0.85, 0.9, 1.0),
              seed=0.0, rough=0.9):
    """A night sky on a surface (a painted vault, a dome): stars at the points of a 3D Voronoi of `density` cells per
    metre of the world position, each `size` of a cell across times its own random size, its brightness random (a few
    bright, many faint) up to `strength`, over the `base` colour. In still water its reflection reads as the sky."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Roughness"].default_value = rough
    geo = N.new("ShaderNodeNewGeometry")
    off = N.new("ShaderNodeVectorMath")
    off.operation = "ADD"
    off.inputs[1].default_value = (seed * 7.31, seed * 3.17, seed * 1.93)
    L.new(geo.outputs["Position"], off.inputs[0])
    vor = N.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = density
    L.new(off.outputs[0], vor.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateColor")
    L.new(vor.outputs["Color"], sep.inputs["Color"])

    def op(kind, a, bb=None):
        n = N.new("ShaderNodeMath")
        n.operation = kind
        for i, v in enumerate((a, bb)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    r = op("MULTIPLY", op("ADD", op("MULTIPLY", sep.outputs[0], 0.7), 0.3), size / 2)   # this star's radius (cells)
    star = N.new("ShaderNodeMapRange")                       # 1 at its point, 0 at its radius
    star.clamp = True
    star.inputs["From Min"].default_value, star.inputs["To Min"].default_value, star.inputs["To Max"].default_value = 0.0, 1.0, 0.0
    L.new(vor.outputs["Distance"], star.inputs["Value"])
    L.new(r, star.inputs["From Max"])
    g = sep.outputs[1]
    bright = op("MULTIPLY", op("ADD", op("MULTIPLY", op("POWER", g, 3.0), 0.85), 0.15), strength)
    L.new(op("MULTIPLY", star.outputs["Result"], bright), b.inputs["Emission Strength"])
    b.inputs["Emission Color"].default_value = (*colour, 1)
    return m


def laylight(name, colour=(0.9, 0.94, 1.0), strength=1.0, frost=0.25, scale=1.5, seed=0.0):
    """A museum laylight: frosted glass lit from a skylight above, seen from below: a soft even glow `strength` of
    `colour`, varied `frost` (0..1) by a world-space noise `scale` m across (dust, uneven frosting), over a pale base.
    Tagged wk_laylight (an emissive ceiling the camera sees: sceneqa emissive_visible)."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = 0.6
    b.inputs["Emission Color"].default_value = (*colour, 1)
    geo = N.new("ShaderNodeNewGeometry")
    off = N.new("ShaderNodeVectorMath")
    off.operation = "ADD"
    off.inputs[1].default_value = (seed * 5.3, seed * 2.9, seed * 1.7)
    L.new(geo.outputs["Position"], off.inputs[0])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.0 / max(1e-3, scale)
    nz.inputs["Detail"].default_value = 4.0
    L.new(off.outputs[0], nz.inputs["Vector"])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.3, 0.7
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = strength * (1 - frost), strength
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], b.inputs["Emission Strength"])
    m["wk_laylight"] = True
    return m


def sky_stats(path, band=(0.0, 50.0), clamp=2.5):
    """Median luminance and mean colour (luminance 1) of an equirectangular sky between elevations band (degrees),
    the sun excluded (pixels over `clamp` x the median). Cached per path."""
    import numpy as np
    key = ("sky", path, band, clamp)
    if key in _IMG_MEAN:
        return _IMG_MEAN[key]
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]                        # row 0: the bottom (nadir), the last: the zenith
    el = (np.arange(h) + 0.5) / h * 180.0 - 90.0
    rows = px[(el >= band[0]) & (el <= band[1])].reshape(-1, 3)
    lum = rows @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    med = float(np.median(lum))
    if med <= 0:
        raise ValueError(f"sky_stats: {path} is black between {band} degrees")
    keep = rows[lum <= clamp * med]
    c = keep.mean(axis=0)
    c = c / max(1e-6, float(c @ np.array([0.2126, 0.7152, 0.0722])))
    out = (med, tuple(float(x) for x in c))
    _IMG_MEAN[key] = out
    return out


def sky_portal(name, path, level=0.8, clamp=2.5, yaw=0.0):
    """A window onto a photographed sky (an equirectangular HDRI): what the camera sees through the surface is the
    sky in that direction, measured in the object's own frame (local Z up: a pane on a set standing on a wall or
    hanging from a ceiling shows a sky that turns with it), turned `yaw` radians. Emission only, its horizon band
    (sky_stats, 0..50 degrees) held at `level` x its median and everything clamped to `clamp` x that (the sun
    disc would wash out white). Tagged wk_sky_portal; m["wk_sky_colour"] is the sky's mean colour (luminance 1), to
    light what the window opens on. A camera-visible glow (sceneqa emissive_visible)."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    med, col = sky_stats(path, clamp=clamp)
    img = bpy.data.images.load(path, check_existing=True)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.remove(N["Principled BSDF"])
    geo = N.new("ShaderNodeNewGeometry")
    neg = N.new("ShaderNodeVectorMath")
    neg.operation = "SCALE"
    neg.inputs["Scale"].default_value = -1.0
    L.new(geo.outputs["Incoming"], neg.inputs[0])            # the view direction, through the pane
    vt = N.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "VECTOR", "WORLD", "OBJECT"
    L.new(neg.outputs[0], vt.inputs[0])
    mp = N.new("ShaderNodeMapping")
    mp.vector_type = "VECTOR"
    mp.inputs["Rotation"].default_value = (0.0, 0.0, yaw)
    L.new(vt.outputs[0], mp.inputs["Vector"])
    env = N.new("ShaderNodeTexEnvironment")
    env.image = img
    L.new(mp.outputs[0], env.inputs["Vector"])
    norm = N.new("ShaderNodeVectorMath")
    norm.operation = "SCALE"
    norm.inputs["Scale"].default_value = 1.0 / med
    L.new(env.outputs["Color"], norm.inputs[0])
    cap = N.new("ShaderNodeVectorMath")
    cap.operation = "MINIMUM"
    cap.inputs[1].default_value = (clamp, clamp, clamp)
    L.new(norm.outputs[0], cap.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = level
    L.new(cap.outputs[0], em.inputs["Color"])
    L.new(em.outputs[0], N["Material Output"].inputs["Surface"])
    m["wk_sky_portal"] = True
    m["wk_sky_colour"] = col
    m["wk_sky_level"] = level
    return m


def night_clouds(name, N=None, start=1, base=(0.004, 0.006, 0.011), glow=(0.15, 0.125, 0.105), strength=1.0,
                 scale=0.3, detail=6.0, cover=(0.38, 0.72)):
    """A night sky of low cloud for a ceiling or a dome: dark gaps (`base`) and cloud lit from below by a city's
    glow (`glow`), a noise of `scale` cells per metre whose Fac maps `cover` to gap..cloud, self-lit at `strength`
    (a sky is a light source, faintly). With the loop length N the clouds drift and come back exactly
    (loops.loop_noise), else they stand still. In still water or puddles its reflection reads as the sky."""
    from . import loops
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    Nn, L = m.node_tree.nodes, m.node_tree.links
    b = Nn["Principled BSDF"]
    b.inputs["Roughness"].default_value = 1.0
    geo = Nn.new("ShaderNodeNewGeometry")
    if N:
        n = Nn.new("ShaderNodeGroup")
        n.node_tree = loops.loop_noise(N, start=start)
    else:
        n = Nn.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
    L.new(geo.outputs["Position"], n.inputs["Vector"])
    mr = Nn.new("ShaderNodeMapRange")
    mr.clamp, mr.interpolation_type = True, "SMOOTHSTEP"
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = cover
    L.new(n.outputs["Fac"], mr.inputs["Value"])
    mix = Nn.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value, mix.inputs[7].default_value = (*base, 1), (*glow, 1)
    L.new(mr.outputs["Result"], mix.inputs["Factor"])
    L.new(mix.outputs[2], b.inputs["Base Color"])
    L.new(mix.outputs[2], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    m["wk_sky"] = True
    return m


def lunar(name, glow=2.0, maria=1.4, craters=((5.0, 1.0), (13.0, 0.6), (34.0, 0.35)), highland=0.78, mare=0.3,
          tint=(1.0, 0.98, 0.94), seed=0.0, bump=0.35):
    """A moon's face on a sphere (object space): dark maria from a noise of `maria` cells across, over bright
    highlands; craters at each (cells, weight) scale of a 3D Voronoi, every cell one crater of its own radius with a
    darker bowl floor and a bright raised rim (albedo and a bump height); fine mottling. Self-lit: the albedo is
    also its emission at `glow` (a moon reads luminous, not a plaster ball: 1.2 looked matte grey under AgX in the
    moon pool, 2026-12-06), so its maria and craters stay legible at any brightness."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.95

    def op(kind, a, bb=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation, n.use_clamp = kind, clamp
        for i, v in enumerate((a, bb)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    tc = N.new("ShaderNodeTexCoord")
    co = N.new("ShaderNodeVectorMath")
    co.operation = "ADD"
    co.inputs[1].default_value = (seed * 5.37, seed * 2.11, seed * 3.73)
    L.new(tc.outputs["Object"], co.inputs[0])
    noise = N.new("ShaderNodeTexNoise")                           # the maria: smooth-edged dark seas
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = maria, 5.0
    noise.inputs["Roughness"].default_value = 0.55
    L.new(co.outputs[0], noise.inputs["Vector"])
    sea = N.new("ShaderNodeMapRange")
    sea.clamp, sea.interpolation_type = True, "SMOOTHSTEP"
    sea.inputs["From Min"].default_value, sea.inputs["From Max"].default_value = 0.47, 0.56
    L.new(noise.outputs["Fac"], sea.inputs["Value"])
    albedo = op("ADD", op("MULTIPLY", sea.outputs["Result"], mare - highland), highland)
    fine = N.new("ShaderNodeTexNoise")                            # regolith mottling
    fine.inputs["Scale"].default_value, fine.inputs["Detail"].default_value = 18.0, 8.0
    L.new(co.outputs[0], fine.inputs["Vector"])
    albedo = op("MULTIPLY", albedo, op("ADD", op("MULTIPLY", fine.outputs["Fac"], 0.3), 0.85))
    height = None
    for cells, w in craters:
        vor = N.new("ShaderNodeTexVoronoi")
        vor.feature, vor.inputs["Scale"].default_value = "F1", cells
        L.new(co.outputs[0], vor.inputs["Vector"])
        sep = N.new("ShaderNodeSeparateColor")
        L.new(vor.outputs["Color"], sep.inputs["Color"])
        rad = op("ADD", op("MULTIPLY", sep.outputs[0], 0.26), 0.12)          # this crater's radius (cells)
        t = op("DIVIDE", vor.outputs["Distance"], rad)
        floor = op("SUBTRACT", 1.0, t, clamp=True)                           # 1 at the centre, 0 at the rim
        rim = op("SUBTRACT", 1.0, op("DIVIDE", op("ABSOLUTE", op("SUBTRACT", t, 1.0)), 0.3), clamp=True)
        shade = op("ADD", op("SUBTRACT", 1.0, op("MULTIPLY", floor, 0.35 * w)), op("MULTIPLY", rim, 0.3 * w))
        albedo = op("MULTIPLY", albedo, shade)
        h = op("MULTIPLY", op("SUBTRACT", op("MULTIPLY", rim, 0.7), floor), w)
        height = h if height is None else op("ADD", height, h)
    rgb = N.new("ShaderNodeCombineColor")
    for i in range(3):
        L.new(op("MULTIPLY", albedo, tint[i]), rgb.inputs[i])
    L.new(rgb.outputs["Color"], b.inputs["Base Color"])
    L.new(rgb.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = glow
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    L.new(height, bp.inputs["Height"])
    L.new(bp.outputs["Normal"], b.inputs["Normal"])
    m["wk_lunar"] = True
    return m


def came_cover(cells, lead, samples=4000, seed=0):
    """Share of a stained glass covered by its lead: 2D Voronoi panes, `cells` per metre (one random point per unit
    cell, as Blender's Voronoi at randomness 1), cames `lead` m wide centred on the pane edges. Pure Python: the
    distance from a point to its pane's edge is the least distance to a bisector with a neighbouring point."""
    import math
    import random
    rnd = random.Random(seed)
    k = 8
    pts = {(i, j): (i + rnd.random(), j + rnd.random()) for i in range(-2, k + 2) for j in range(-2, k + 2)}
    half, hit = lead * cells / 2, 0
    for _ in range(samples):
        px, py = rnd.uniform(0, k), rnd.uniform(0, k)
        near = [pts[(int(px) + a, int(py) + b)] for a in range(-2, 3) for b in range(-2, 3)]
        c = min(near, key=lambda q: (q[0] - px) ** 2 + (q[1] - py) ** 2)
        d = min(((q[0] - c[0]) * ((q[0] + c[0]) / 2 - px) + (q[1] - c[1]) * ((q[1] + c[1]) / 2 - py))
                / math.hypot(q[0] - c[0], q[1] - c[1]) for q in near if q is not c)
        hit += d < half
    return hit / samples


def stained_glass(name, palette=None, cells=9.0, lead=0.008, strength=1.0, seed=0.0, thickness=0.25):
    """Backlit stained glass: Voronoi panes (`cells` per metre of UV) in the `palette` colours, joined by dark lead
    cames `lead` wide (UV metres), each pane a little uneven (`thickness`: +-tone, blown glass), emissive at
    `strength`. Keep strength near 1: brighter colour turns white under AgX (worldkit.neon.saturation; the asset
    QA neon_white reads the palette from m["wk_emit_palette"]). `seed` shifts the pane layout. The panes are 2D
    cells (a 3D Voronoi sliced by the glass gives slivers) and the came threshold is half its width: the first
    cathedral glass used the full width on 3D cells and showed shards of colour on black lead (2026-12-06); the
    share of lead (came_cover) is stored in m["wk_came_cover"] for the asset QA (glass_lead)."""
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    palette = palette or GLASS_PALETTE
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.02, 0.02, 0.025, 1)
    b.inputs["Roughness"].default_value = 0.25
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (seed * 7.31, seed * 3.17, 0.0)
    L.new(tc.outputs["UV"], mp.inputs["Vector"])
    cellv = N.new("ShaderNodeTexVoronoi")
    cellv.voronoi_dimensions = "2D"
    cellv.inputs["Scale"].default_value = cells
    L.new(mp.outputs["Vector"], cellv.inputs["Vector"])
    edge = N.new("ShaderNodeTexVoronoi")
    edge.voronoi_dimensions = "2D"
    edge.feature = "DISTANCE_TO_EDGE"
    edge.inputs["Scale"].default_value = cells
    L.new(mp.outputs["Vector"], edge.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateColor")
    L.new(cellv.outputs["Color"], sep.inputs["Color"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    while len(els) < len(palette):
        els.new(0.5)
    for i, c in enumerate(palette):
        els[i].position = i / len(palette)
        els[i].color = (*c, 1)
    L.new(sep.outputs[0], ramp.inputs["Fac"])
    tone = N.new("ShaderNodeMath")                            # each pane's own thickness
    tone.operation = "MULTIPLY_ADD"
    tone.inputs[1].default_value = 2 * thickness
    tone.inputs[2].default_value = 1 - thickness
    L.new(sep.outputs[1], tone.inputs[0])
    shade = N.new("ShaderNodeMix")
    shade.data_type = "RGBA"
    shade.blend_type = "MULTIPLY"
    shade.inputs["Factor"].default_value = 1.0
    L.new(ramp.outputs["Color"], shade.inputs[6])
    comb = N.new("ShaderNodeCombineColor")
    for i in range(3):
        L.new(tone.outputs[0], comb.inputs[i])
    L.new(comb.outputs[0], shade.inputs[7])
    came = N.new("ShaderNodeMath")                           # 1 on the lead lines
    came.operation = "LESS_THAN"
    came.inputs[1].default_value = lead * cells / 2        # half the came on each side of the edge
    L.new(edge.outputs["Distance"], came.inputs[0])
    out = N.new("ShaderNodeMix")
    out.data_type = "RGBA"
    L.new(came.outputs[0], out.inputs["Factor"])
    L.new(shade.outputs[2], out.inputs[6])
    out.inputs[7].default_value = (0.0, 0.0, 0.0, 1)
    L.new(out.outputs[2], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    m["wk_emit_palette"] = [list(c) for c in palette]
    m["wk_came_cover"] = came_cover(cells, lead)
    return m


def leather(name, rgb, rough=0.48, var=0.35, grain=700.0, grain_depth=0.25, crease=0.12):
    """Leather (book covers, saddles, chairs): tanned blotches in tone (+-var) over the base colour, a fine pebbled
    grain (Voronoi, `grain` cells per metre) and soft creases as bump, a satin roughness that varies with the
    blotches. A noise-only colour with no grain read as felt on the library's books (2026-12-06 review)."""
    import bpy
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    blot = N.new("ShaderNodeTexNoise")
    blot.inputs["Scale"].default_value, blot.inputs["Detail"].default_value = 9.0, 8.0
    blot.inputs["Roughness"].default_value = 0.62
    L.new(tc.outputs["Object"], blot.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.3, 0.72
    ramp.color_ramp.elements[0].color = (*[max(0.0, c * (1 - var)) for c in rgb], 1)
    ramp.color_ramp.elements[1].color = (*[min(1.0, c * (1 + var * 0.6) + 0.006) for c in rgb], 1)
    L.new(blot.outputs["Fac"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = rough + 0.12, rough - 0.1
    L.new(blot.outputs["Fac"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], b.inputs["Roughness"])
    vor = N.new("ShaderNodeTexVoronoi")
    vor.feature, vor.distance = "SMOOTH_F1", "EUCLIDEAN"
    vor.inputs["Scale"].default_value = grain
    L.new(tc.outputs["Object"], vor.inputs["Vector"])
    cr = N.new("ShaderNodeTexNoise")
    cr.inputs["Scale"].default_value, cr.inputs["Detail"].default_value = 40.0, 4.0
    cr.inputs["Distortion"].default_value = 1.5
    L.new(tc.outputs["Object"], cr.inputs["Vector"])
    bp1 = N.new("ShaderNodeBump")
    bp1.inputs["Strength"].default_value = grain_depth
    bp1.inputs["Distance"].default_value = 0.0004
    L.new(vor.outputs["Distance"], bp1.inputs["Height"])
    bp2 = N.new("ShaderNodeBump")
    bp2.inputs["Strength"].default_value = crease
    bp2.inputs["Distance"].default_value = 0.001
    L.new(cr.outputs["Fac"], bp2.inputs["Height"])
    L.new(bp1.outputs["Normal"], bp2.inputs["Normal"])
    L.new(bp2.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Specular IOR Level"].default_value = 0.45
    return m
