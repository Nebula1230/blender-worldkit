"""Turned and painted vessels (any video): amphorae, kraters, lekythoi, hydriai, jars, goblets, from a named
silhouette or any profile, with real wall thickness, swept handles and hand-painted bands.

    from worldkit import vessels
    ob = vessels.vessel("amphora", height=0.7, shape="neck_amphora",
                        bands=[{"z": (0.08, 0.16), "pattern": "rays"},
                               {"z": (0.40, 0.52), "pattern": "meander"},
                               {"z": (0.62, 0.66), "pattern": "lines", "n": 3},
                               {"z": (0.80, 0.90), "pattern": "zigzag"}],
                        clay=(0.62, 0.33, 0.17), glaze=(0.03, 0.025, 0.02), seed=4)

Shapes (SHAPES) are control points (radius, z) as fractions of the height, bottom to top, smoothed (centripetal
Catmull-Rom; the base stays flat) and turned (prims.lathe_bm). The wall is `wall` thick: the profile runs up the
outside, over a rounded lip, down the inside to a floor above the foot, so a mouth shows its inside. Handles
(HANDLES per shape, or given) are tubes swept from inside the wall out and back in: "vertical" (neck to shoulder:
an amphora's), "loop" (a horizontal ear below the rim: a krater's, a hydria's). Bands are painted where the vessel
stands between heights z0..z1 (fractions): the paint is a texture laid along the outer profile (u round, v up the
profile), each band's motif repeated round so its tiles stay about square, edges wobbling as a brush's do. The
glaze shines, the clay is matte; where it rubbed off (noise), the clay shows through. The inside and the handles
are glazed. pattern_mask / outer / sample are pure Python (numpy): tested without Blender.
"""
import math

import numpy as np

# silhouettes: (radius, z) as fractions of the height, bottom to top; the first point is the base's edge
SHAPES = {
    "neck_amphora": [(0.17, 0.0), (0.17, 0.035), (0.11, 0.07), (0.13, 0.12), (0.24, 0.25), (0.33, 0.42),
                     (0.355, 0.55), (0.31, 0.68), (0.2, 0.76), (0.135, 0.8), (0.125, 0.9), (0.15, 0.96),
                     (0.17, 0.985), (0.16, 1.0)],
    "bell_krater": [(0.2, 0.0), (0.2, 0.04), (0.13, 0.09), (0.14, 0.15), (0.29, 0.3), (0.37, 0.5), (0.41, 0.74),
                    (0.45, 0.9), (0.48, 0.97), (0.47, 1.0)],
    "lekythos": [(0.12, 0.0), (0.12, 0.03), (0.08, 0.07), (0.12, 0.12), (0.16, 0.3), (0.17, 0.55), (0.165, 0.6),
                 (0.11, 0.65), (0.055, 0.68), (0.05, 0.82), (0.075, 0.9), (0.08, 0.96), (0.07, 1.0)],
    "hydria": [(0.18, 0.0), (0.18, 0.03), (0.13, 0.07), (0.17, 0.14), (0.33, 0.35), (0.38, 0.55), (0.35, 0.68),
               (0.2, 0.78), (0.12, 0.82), (0.115, 0.92), (0.16, 0.98), (0.155, 1.0)],
    "jar": [(0.2, 0.0), (0.22, 0.03), (0.32, 0.2), (0.38, 0.45), (0.35, 0.7), (0.24, 0.86), (0.2, 0.92),
            (0.22, 0.97), (0.21, 1.0)],
    "goblet": [(0.28, 0.0), (0.28, 0.02), (0.1, 0.05), (0.045, 0.1), (0.04, 0.38), (0.07, 0.43), (0.24, 0.55),
               (0.32, 0.75), (0.34, 1.0)],
}
# handles per shape: kind, heights (fractions), how far out (fraction of the height), how many, section (w, t)
HANDLES = {
    "neck_amphora": [{"kind": "vertical", "z": (0.92, 0.68), "reach": 0.1, "count": 2, "section": (0.045, 0.026)}],
    "bell_krater": [{"kind": "loop", "z": 0.72, "reach": 0.09, "span": 0.42, "count": 2, "tilt": 0.5,
                     "section": (0.032, 0.026)}],
    "hydria": [{"kind": "loop", "z": 0.55, "reach": 0.07, "span": 0.4, "count": 2, "tilt": 0.25,
                "section": (0.03, 0.024)},
               {"kind": "vertical", "z": (0.93, 0.66), "reach": 0.09, "count": 1, "angle": math.pi / 2,
                "section": (0.045, 0.026)}],
    "lekythos": [{"kind": "vertical", "z": (0.8, 0.63), "reach": 0.07, "count": 1, "section": (0.035, 0.02)}],
    "jar": [], "goblet": [],
}
PATTERNS = ("solid", "lines", "meander", "zigzag", "wave", "dots", "rays", "tongues", "lattice", "checker")

# the running meander (Greek key) on a 6 x 5 grid, top row first: one period; the line runs on into the next tile
_MEANDER = ["#####.",
            "#...#.",
            "#.###.",
            "#.#...",
            "#.####"]


# ------------------------------------------------------------------ the profile (pure)
def _catmull(points, n=8):
    """Centripetal Catmull-Rom through `points` [(r, z)], `n` samples per span (the ends repeated)."""
    P = [np.array(p, float) for p in points]
    P = [P[0] + (P[0] - P[1])] + P + [P[-1] + (P[-1] - P[-2])]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0) ** 0.5, 1e-6)
        t2 = t1 + max(np.linalg.norm(p2 - p1) ** 0.5, 1e-6)
        t3 = t2 + max(np.linalg.norm(p3 - p2) ** 0.5, 1e-6)
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append(tuple((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2))
    out.append(tuple(P[-2]))
    return out


def outer(shape, height, n=8):
    """The outer silhouette [(r, z)] in metres, bottom (r = 0, z = 0) to the top of the lip: `shape` a SHAPES name
    or control points (fractions)."""
    pts = SHAPES[shape] if isinstance(shape, str) else shape
    curve = [(max(0.0, r) * height, max(0.0, z) * height) for r, z in _catmull(pts, n)]
    return [(0.0, 0.0)] + curve


def radius_at(prof, z):
    """The outer radius at height z (the first crossing from below; the lip's overhang ignored)."""
    for (r0, z0), (r1, z1) in zip(prof[1:-1], prof[2:]):
        if z0 <= z <= z1 and z1 > z0:
            return r0 + (r1 - r0) * (z - z0) / (z1 - z0)
    return prof[-1][0] if z >= prof[-1][1] else prof[1][0]


def lathe_profile(shape, height, wall=None, floor=None, n=8):
    """The full turned profile: up the outside, over a rounded lip, down the inside (the outer one offset inward by
    `wall`, default 2 % of the height, at least 4 mm) to a floor `floor` m above the base (default: the foot's top).
    Returns (points [(r, z)], index of the last outer point): v of the paint runs over the outer part only."""
    out = outer(shape, height, n)
    wall = max(0.004, 0.02 * height) if wall is None else wall
    rt, zt = out[-1]
    lip = [(rt - wall * (0.5 - 0.5 * math.cos(a)), zt + wall * 0.45 * math.sin(a))
           for a in np.linspace(0.0, math.pi, 7)[1:]]
    zf = floor if floor is not None else max(z for r, z in out[:4]) + wall
    inner = []
    for r, z in reversed(out[1:-1]):
        if z <= zf:
            break
        inner.append((max(0.0, r - wall), z))
    inner.append((max(0.0, radius_at(out, zf) - wall) * 0.6, zf))
    inner.append((0.0, zf))
    return out + lip + inner, len(out) - 1


def arc_lengths(prof):
    s = [0.0]
    for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
        s.append(s[-1] + math.hypot(r1 - r0, z1 - z0))
    return s


def v_at(prof, s_outer, z):
    """The paint coordinate v (0 at the base, 1 at the top of the outer profile) where the outside stands at z m."""
    for i in range(1, len(prof) - 1):
        z0, z1 = prof[i][1], prof[i + 1][1]
        if z0 <= z <= z1 and z1 > z0:
            s = s_outer[i] + (s_outer[i + 1] - s_outer[i]) * (z - z0) / (z1 - z0)
            return s / s_outer[-1]
    return 1.0 if z >= prof[-1][1] else s_outer[1] / s_outer[-1]


# ------------------------------------------------------------------ the paint (pure)
def _tile(pattern, x, y, band):
    """Paint (bool) at tile coordinates x in [0, 1) across one repeat, y in [0, 1) up the band."""
    n = band.get("n", 3)
    if pattern == "solid":
        return np.ones_like(x, bool)
    if pattern == "lines":
        k = np.floor(y * (2 * n - 1)).astype(int)
        return k % 2 == 0
    if pattern == "meander":
        g = np.array([[c == "#" for c in row] for row in _MEANDER[::-1]])     # row 0 at the bottom
        gy, gx = g.shape
        return g[np.clip((y * gy).astype(int), 0, gy - 1), np.clip((x * gx).astype(int), 0, gx - 1)]
    if pattern == "zigzag":
        w = band.get("width", 0.22)
        tri = 1.0 - np.abs(2.0 * x - 1.0)                                     # 0 -> 1 -> 0 across the tile
        return np.abs(y - (0.15 + 0.7 * tri)) < w / 2
    if pattern == "wave":
        top = 0.5 + 0.32 * np.sin(2 * math.pi * x) + 0.08 * np.sin(4 * math.pi * x + 1.0)
        return y < top
    if pattern == "dots":
        return (x - 0.5) ** 2 + ((y - 0.5) * 1.0) ** 2 < band.get("size", 0.3) ** 2
    if pattern == "rays":
        return np.abs(x - 0.5) < 0.5 * (1.0 - y) * band.get("width", 0.9)
    if pattern == "tongues":
        cx = np.abs(x - 0.5)
        return (cx < 0.38) & ((y > 0.4) | ((cx / 0.38) ** 2 + ((0.4 - y) / 0.4) ** 2 < 1.0))
    if pattern == "lattice":
        d1 = np.abs(((x + y) % 1.0) - 0.5)
        d2 = np.abs(((x - y) % 1.0) - 0.5)
        return np.minimum(d1, d2) < band.get("width", 0.09)
    if pattern == "checker":
        return (np.floor(x * 2) + np.floor(y * 2)) % 2 == 0
    raise ValueError(f"vessels: a pattern is one of {PATTERNS}, not {pattern!r}")


def band_repeats(prof, s_outer, band, height, aspect=None):
    """How many times a band's motif goes round: its tiles about `aspect` (width / height; the meander's 6/5)
    wide for the band's height at its middle radius; at least 3 (a band's "repeat" sets it)."""
    if band.get("repeat"):
        return int(band["repeat"])
    z0, z1 = band["z"]
    zm = (z0 + z1) / 2 * height
    r = radius_at(prof, zm)
    v0, v1 = v_at(prof, s_outer, z0 * height), v_at(prof, s_outer, z1 * height)
    h = (v1 - v0) * s_outer[-1]
    a = aspect or {"meander": 1.2, "lines": 4.0, "solid": 4.0, "dots": 1.4, "rays": 0.7, "tongues": 0.6,
                   "zigzag": 1.0, "wave": 1.8, "lattice": 1.0, "checker": 1.0}.get(band.get("pattern"), 1.0)
    return max(3, int(round(2 * math.pi * r / max(h * a, 1e-6))))


def pattern_mask(prof, s_outer, bands, height, size=(2048, 1024), seed=0, wobble=0.004):
    """The paint as an image: an (h, w) float array, 1 where the glaze is, rows from v = 0 (the base) up to v = 1
    (the top of the outer profile), columns round the vessel. Each band between its heights (fractions), its
    motif repeated round (band_repeats); its edges wobble by up to `wobble` of the profile's length, as a brush's
    do (low-frequency, seeded)."""
    W, H = size
    rng = np.random.default_rng(seed)
    mask = np.zeros((H, W), np.float32)
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    for b in bands:
        pat = b.get("pattern", "solid")
        if pat not in PATTERNS:
            raise ValueError(f"vessels: a pattern is one of {PATTERNS}, not {pat!r}")
        z0, z1 = b["z"]
        v0, v1 = v_at(prof, s_outer, z0 * height), v_at(prof, s_outer, z1 * height)
        ph = rng.uniform(0, 2 * math.pi, 4)
        wob = lambda p: wobble * (np.sin(2 * math.pi * 3 * U + p[0]) * 0.6 + np.sin(2 * math.pi * 7 * U + p[1]) * 0.4)
        lo, hi = v0 + wob(ph[:2]), v1 + wob(ph[2:])
        inside = (V >= lo) & (V < hi)
        if not inside.any():
            continue
        k = band_repeats(prof, s_outer, b, height)
        x = (U * k) % 1.0
        y = np.clip((V - lo) / np.maximum(hi - lo, 1e-6), 0.0, 0.999)
        paint = _tile(pat, x, y, b)
        if b.get("frame", pat not in ("solid", "lines")):          # a thin line above and below the motif
            t = 0.0015 / max(v1 - v0, 1e-6) * 3
            paint = paint | (y < t) | (y > 1 - t)
        mask[inside & paint] = 1.0
    return mask


# ------------------------------------------------------------------ Blender
def _material(name, mask, clay, glaze, seed):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bs = N["Principled BSDF"]
    H, W = mask.shape
    img = bpy.data.images.new(f"{name}_paint", W, H, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"            # before the pixels: changing it later regenerates them
    rgba = np.repeat(mask[:, :, None], 4, axis=2)
    rgba[:, :, 3] = 1.0
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    img.update()
    img.pack()                                             # in the .blend (a prebuilt review takes the file alone)
    if img.packed_file is None:
        raise RuntimeError(f"vessels: {img.name} could not be packed into the file")
    uv = N.new("ShaderNodeUVMap")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(uv.outputs[0], sep.inputs[0])
    tex = N.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Cubic"
    tex.extension = "EXTEND"
    L.new(uv.outputs[0], tex.inputs["Vector"])
    inside = N.new("ShaderNodeMath")                       # v > 1: the inside, the lip's top: glazed
    inside.operation = "GREATER_THAN"
    inside.inputs[1].default_value = 0.999
    L.new(sep.outputs[1], inside.inputs[0])
    paint = N.new("ShaderNodeMath")
    paint.operation = "MAXIMUM"
    L.new(tex.outputs["Color"], paint.inputs[0])
    L.new(inside.outputs[0], paint.inputs[1])
    attr = N.new("ShaderNodeAttribute")                    # handles: all glaze (their faces' "wk_glaze" = 1)
    attr.attribute_name = "wk_glaze"
    paint2 = N.new("ShaderNodeMath")
    paint2.operation = "MAXIMUM"
    L.new(paint.outputs[0], paint2.inputs[0])
    L.new(attr.outputs["Fac"], paint2.inputs[1])
    tc = N.new("ShaderNodeTexCoord")
    wear = N.new("ShaderNodeTexNoise")                     # rubbed-off glaze: patches where the clay shows
    wear.noise_dimensions = "4D"
    wear.inputs["Scale"].default_value = 26.0
    wear.inputs["Detail"].default_value = 6.0
    wear.inputs["Roughness"].default_value = 0.65
    wear.inputs["W"].default_value = float(seed % 97)
    L.new(tc.outputs["Object"], wear.inputs["Vector"])
    rub = N.new("ShaderNodeMapRange")
    rub.inputs["From Min"].default_value = 0.6
    rub.inputs["From Max"].default_value = 0.66
    rub.inputs["To Min"].default_value = 1.0
    rub.inputs["To Max"].default_value = 0.0
    L.new(wear.outputs["Fac"], rub.inputs["Value"])
    g = N.new("ShaderNodeMath")
    g.operation = "MULTIPLY"
    L.new(paint2.outputs[0], g.inputs[0])
    L.new(rub.outputs[0], g.inputs[1])
    var = N.new("ShaderNodeTexNoise")                      # the clay's firing: warm and cool patches
    var.noise_dimensions = "4D"
    var.inputs["Scale"].default_value = 3.0
    var.inputs["Detail"].default_value = 3.0
    var.inputs["W"].default_value = float(seed % 89) + 0.5
    L.new(tc.outputs["Object"], var.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*[c * 0.82 for c in clay], 1)
    ramp.color_ramp.elements[1].color = (*[min(1.0, c * 1.12) for c in clay], 1)
    L.new(var.outputs["Fac"], ramp.inputs["Fac"])
    col = N.new("ShaderNodeMix")
    col.data_type = "RGBA"
    L.new(g.outputs[0], col.inputs["Factor"])
    L.new(ramp.outputs["Color"], col.inputs[6])
    col.inputs[7].default_value = (*glaze, 1)
    L.new(col.outputs[2], bs.inputs["Base Color"])
    rough = N.new("ShaderNodeMapRange")                    # glaze 0.22 (a sheen), clay 0.7
    rough.inputs["To Min"].default_value = 0.7
    rough.inputs["To Max"].default_value = 0.22
    L.new(g.outputs[0], rough.inputs["Value"])
    L.new(rough.outputs[0], bs.inputs["Roughness"])
    bump = N.new("ShaderNodeBump")                         # the glaze stands a hair proud of the clay
    bump.inputs["Strength"].default_value = 0.15
    bump.inputs["Distance"].default_value = 0.0004
    L.new(g.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs[0], bs.inputs["Normal"])
    return m


def _handle_paths(prof, height, spec, wall):
    """Sweep paths (lists of 3D points) for one handle spec, each starting and ending inside the wall."""
    out = []
    count = spec.get("count", 2)
    a0 = spec.get("angle", 0.0)
    reach = spec["reach"] * height
    w, _t = spec["section"]
    sink = w * height * 0.45                                   # its ends set into the wall
    for i in range(count):
        a = a0 + 2 * math.pi * i / count
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        if spec["kind"] == "vertical":
            zt, zb = spec["z"][0] * height, spec["z"][1] * height
            rt, rb = radius_at(prof, zt), radius_at(prof, zb)
            for t in np.linspace(0.0, 1.0, 24):
                # out from the neck, a shoulder of an arch, down to the body: a quarter ellipse + a drop
                z = zt + (zb - zt) * (t ** 1.6) + 0.06 * height * math.sin(math.pi * min(1.0, t * 1.4)) * (1 - t)
                base = rt + (rb - rt) * t
                r = base + reach * math.sin(math.pi * t) ** 0.7 - sink * (1 - math.sin(math.pi * t))
                pts.append((r * ca, r * sa, z))
        elif spec["kind"] == "loop":
            z = spec["z"] * height
            r0 = radius_at(prof, z)
            span = spec.get("span", 0.4)
            tilt = spec.get("tilt", 0.3)
            for t in np.linspace(0.0, 1.0, 24):
                b = a + span * (t - 0.5)
                bulge = math.sin(math.pi * t)
                r = r0 - sink * (1 - bulge) + reach * bulge
                pts.append((r * math.cos(b), r * math.sin(b), z + tilt * reach * bulge))
        else:
            raise ValueError(f"vessels: a handle is 'vertical' or 'loop', not {spec['kind']!r}")
        out.append(pts)
    return out


def vessel(name, height=0.6, shape="neck_amphora", bands=(), handles=None, wall=None, clay=(0.62, 0.33, 0.17),
           glaze=(0.03, 0.025, 0.02), segments=96, seed=0, paint_size=(2048, 1024), collection=None):
    """A turned, painted vessel standing on z = 0 (its origin at the base's centre): see the module. handles: a
    list of handle specs (HANDLES' form; None: the shape's own, [] none). Returns the object (ob["wk_vessel"]: its
    shape and height)."""
    import bmesh
    import bpy
    from . import prims
    prof, n_out = lathe_profile(shape, height, wall)
    bm = bmesh.new()
    prims.lathe_bm(bm, prof, segments=segments, smooth_angle=50.0)
    # the paint's v: lathe_bm's v is the arc length along the profile (m); over the outer part's length it runs
    # 0 -> 1 up the outside, past 1 over the lip and down the inside (glazed)
    s = arc_lengths(prof)
    s_out = s[:n_out + 1]
    uvl = bm.loops.layers.uv.active
    for f in bm.faces:
        for lp in f.loops:
            lp[uvl].uv.y /= s_out[-1]
    gl = bm.faces.layers.float.new("wk_glaze")
    wall_ = max(0.004, 0.02 * height) if wall is None else wall
    for spec in (HANDLES.get(shape, []) if handles is None and isinstance(shape, str) else (handles or [])):
        w, t = spec["section"]
        sec = [(0.5 * w * height * math.cos(a), 0.5 * t * height * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
        for path in _handle_paths(prof, height, spec, wall_):
            before = set(bm.faces)
            prims.sweep_bm(bm, sec, path, up=(0.0, 0.0, 1.0) if spec["kind"] == "loop" else None, closed=False,
                           closed_profile=True, caps=True)
            for f in set(bm.faces) - before:
                f[gl] = 1.0
                f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    # the face layer as an attribute the material reads (Attribute node "wk_glaze": face domain, float)
    mask = pattern_mask(prof, s_out, bands, height, size=paint_size, seed=seed)
    me.materials.append(_material(f"{name}_ware", mask, clay, glaze, seed))
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    ob["wk_vessel"] = f"{shape if isinstance(shape, str) else 'custom'} {height:.2f} m"
    return ob
