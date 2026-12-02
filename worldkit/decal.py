"""Painted marks on objects: brush strokes drawn procedurally into an image (dry brush, streaks, stroke order),
shown as a thin decal on one face of an object, optionally revealed stroke by stroke over time.

    from worldkit import decal
    strokes = [([(112, 112), (116, 250), (110, 402)], 13), ...]   # polylines in image pixels (y down), width px
    img = decal.image("crew_mark", strokes, size=(1024, 512))      # R = paint coverage, G = when painted (0..1)
    m = decal.material("ochre", img, colour=((0.30, 0.065, 0.03), (0.52, 0.12, 0.05)), reveal=(4.0, 5.7))
    d = decal.on_face(obj, "-Y", size=(1.3, 1.0, 0.85), material=m)   # obj: origin bottom centre, faces +-X / +-Y

Helpers: `line(pts, w)`, `arc(cx, cy, rx, ry, a0, a1, n, w)` and `rounded_rect(...)` build stroke lists.
Image and material are cached by name; the image is packed into the .blend (render jobs need no files).
Readability guard: `contrast(material, base_albedo)` estimates the mark's Weber luminance contrast against the
surface it is painted on, after opacity and wear (worldkit.hero.qa flags marks below hero.MIN_CONTRAST).
Hand-made guards (pure python): `handmade_issues(strokes, size)` flags ruled geometry in a mark meant to be
painted by hand (a closed frame such as a neat cartouche, a ruled guide line); `stroke_m(strokes, size, width_m)`
is the brush width in metres once on the object (thin strokes vanish at a distance: hero.MIN_STROKE_M);
`reveal_share(t, reveal)` the share painted at time t (hero.qa: a mark already painted when its shot opens).
"""
import math

try:
    import bpy
except ImportError:                                      # contrast() / survival() run without Blender
    bpy = None

FPS = 30
OCHRE = ((0.30, 0.065, 0.03), (0.52, 0.12, 0.05))      # dark, light red ochre (linear)


def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def survival(wear, sd=0.075):
    """Share of the paint left by material(wear=): the noise (mean ~0.5) must exceed ~0.40 + 0.3 * wear."""
    if wear <= 0:
        return 1.0
    t = 0.40 + 0.3 * wear
    return 0.5 * math.erfc((t - 0.5) / (sd * math.sqrt(2)))


def contrast(m, base_albedo, coverage=1.0):
    """Weber contrast (base - mark) / base of a decal material (made by material()) on a surface of linear
    `base_albedo`: pigment luminance, opacity and wear survival. 0 = invisible; a fresh ochre mark on white
    limestone ~0.6; >= 0.3 reads from a few metres."""
    if m is None:
        return 0.0
    get = m.get if hasattr(m, "get") else (lambda k, d=None: d)
    col = get("wk_colour") or OCHRE
    paint = sum(_lum(c) for c in col) / len(col)
    base = _lum(base_albedo) or 1e-6
    a = float(get("wk_opacity", 0.93)) * survival(float(get("wk_wear", 0.0))) * coverage
    return max(0.0, a * (base - paint) / base)


def reveal_share(t, reveal):
    """Share of a mark painted at time t (s) for material(reveal=(t0, t1)) (None: always fully painted)."""
    if not reveal:
        return 1.0
    t0, t1 = reveal
    return min(1.0, max(0.0, (t - t0) / max(1e-6, t1 - t0)))


def stroke_m(strokes, size, width_m):
    """Median brush width of `strokes` in metres when the `size` (W, H) px image spans `width_m` m."""
    ws = sorted(w for _p, w in strokes) or [0.0]
    return ws[len(ws) // 2] * width_m / float(size[0])


def _closed(pts, tol):
    return len(pts) > 3 and math.dist(pts[0], pts[-1]) <= tol


def _straightness(pts):
    """Largest distance (px) of a polyline's points from its end-to-end chord, and the chord length."""
    (ax, ay), (bx, by) = pts[0], pts[-1]
    L = math.hypot(bx - ax, by - ay) or 1e-6
    return max(abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / L for x, y in pts), L


def handmade_issues(strokes, size=(1024, 512), frame=0.35, line=0.45, straight=0.012):
    """Ruled geometry in a mark meant to be dashed off by hand: [(kind, stroke index, value)].
    ruled_frame: a closed stroke enclosing > `frame` of the image width or > 2x `frame` of its height (a neat
    cartouche or border); ruled_line: a stroke longer than `line` x width whose points stay within `straight` x its
    length of the chord (a ruled guide line). Small closed loops (a sign's ring) and short strokes are fine."""
    W, H = size
    out = []
    for i, (pts, _w) in enumerate(strokes):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if _closed(pts, 0.02 * W) and (max(xs) - min(xs) > frame * W or max(ys) - min(ys) > 2 * frame * H):
            out.append(("ruled_frame", i, round((max(xs) - min(xs)) / W, 2)))
            continue
        dev, L = _straightness(pts)
        if L > line * W and dev <= straight * L:
            out.append(("ruled_line", i, round(L / W, 2)))
    return out


def line(pts, w=11.0):
    return ([(float(x), float(y)) for x, y in pts], float(w))


def arc(cx, cy, rx, ry, a0=0.0, a1=2 * math.pi, n=36, w=11.0):
    return line([(cx + rx * math.cos(a0 + (a1 - a0) * i / n), cy + ry * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)], w)


def rounded_rect(x0, x1, y0, y1, r, w=11.0, n=10):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -0.5 * math.pi), (x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, 0.5 * math.pi),
                       (x0 + r, y0 + r, math.pi)):
        pts += [(cx + r * math.cos(a0 + 0.5 * math.pi * i / n), cy + r * math.sin(a0 + 0.5 * math.pi * i / n)) for i in range(n + 1)]
    pts.append(pts[0])
    return line(pts, w)


def image(name, strokes, size=(1024, 512), seed=4, dry=0.45):
    """Paint `strokes` (in order) into a packed image: R = coverage with dry-brush streaks, G = paint time 0..1."""
    import numpy as np
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    W, H = size
    rng = np.random.default_rng(seed)
    cov = np.zeros((H, W), np.float32)
    order = np.ones((H, W), np.float32)
    low = rng.random((H // 16 + 2, W // 16 + 2)).astype(np.float32)
    blot = np.kron(low, np.ones((16, 16), np.float32))[:H, :W]
    streak = np.repeat(rng.random((H, W // 6 + 1)).astype(np.float32), 6, axis=1)[:, :W]
    k = np.ones(9, np.float32) / 9
    streak = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, streak)
    n = len(strokes)
    for si, (pts, w) in enumerate(strokes):
        lens = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
        total = sum(lens) or 1.0
        acc = 0.0
        for (a, b), L in zip(zip(pts[:-1], pts[1:]), lens):
            pad = w * 1.6 + 3
            xa, xb = int(max(0, min(a[0], b[0]) - pad)), int(min(W, max(a[0], b[0]) + pad + 1))
            ya, yb = int(max(0, min(a[1], b[1]) - pad)), int(min(H, max(a[1], b[1]) + pad + 1))
            if xb <= xa or yb <= ya:
                acc += L
                continue
            yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
            dx, dy = b[0] - a[0], b[1] - a[1]
            l2 = dx * dx + dy * dy or 1e-6
            t = np.clip(((xx - a[0]) * dx + (yy - a[1]) * dy) / l2, 0.0, 1.0)
            d = np.hypot(xx - (a[0] + t * dx), yy - (a[1] + t * dy))
            wj = w * (0.85 + 0.3 * blot[ya:yb, xa:xb])
            alpha = np.clip((wj - d) / 2.0, 0.0, 1.0)
            alpha *= (1 - dry) + dry * np.clip(streak[ya:yb, xa:xb] * 1.3, 0, 1)
            when = (si + (acc + t * L) / total) / n
            sub = cov[ya:yb, xa:xb]
            painted = alpha > 0.02
            o = order[ya:yb, xa:xb]
            o[painted] = np.minimum(o[painted], when[painted])
            np.maximum(sub, alpha, out=sub)
            acc += L
    rgba = np.zeros((H, W, 4), np.float32)
    rgba[..., 0] = cov
    rgba[..., 1] = order
    rgba[..., 3] = 1.0
    img = bpy.data.images.new(name, W, H, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.flipud(rgba).ravel())
    img.pack()
    print(f"[decal] {name}: {n} strokes, {float((cov > 0.3).mean()) * 100:.1f}% painted", flush=True)
    return img


def material(name, img, colour=OCHRE, roughness=0.88, opacity=0.93,
             reveal=None, fps=FPS, wear=0.0, wear_scale=9.0):
    """Paint material from a decal image. colour = (dark, light) pigment, varied by noise. reveal = (t0, t1):
    strokes appear in painting order between those times (seconds). wear 0..1: centuries of weathering, the
    paint survives only in patches (0.6 = a faint trace); lower `opacity` too for a faded mark."""
    key = name + ("_anim" if reveal else "") + (f"_worn{int(wear * 100)}" if wear > 0 else "")
    m = bpy.data.materials.get(key)
    if m is not None:
        return m
    m = bpy.data.materials.new(key)
    m["wk_colour"] = [list(c) for c in colour]
    m["wk_opacity"] = float(opacity)
    m["wk_wear"] = float(wear)
    if reveal:
        m["wk_reveal"] = [float(reveal[0]), float(reveal[1])]
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    uv = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    rv = nt.nodes.new("ShaderNodeValue")
    rv.name = rv.label = "reveal"
    rv.outputs[0].default_value = 1.1
    lt = nt.nodes.new("ShaderNodeMath")
    lt.operation = "LESS_THAN"
    nt.links.new(sep.outputs["Green"], lt.inputs[0])
    nt.links.new(rv.outputs[0], lt.inputs[1])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Red"], mul.inputs[0])
    nt.links.new(lt.outputs[0], mul.inputs[1])
    a = nt.nodes.new("ShaderNodeMath")
    a.operation = "MULTIPLY"
    a.inputs[1].default_value = opacity
    nt.links.new(mul.outputs[0], a.inputs[0])
    if wear > 0:                                         # weathering: keep the paint only where a noise is high
        wn = nt.nodes.new("ShaderNodeTexNoise")
        wn.inputs["Scale"].default_value = wear_scale
        wn.inputs["Detail"].default_value = 8.0
        wn.inputs["Roughness"].default_value = 0.65
        nt.links.new(uv.outputs["UV"], wn.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.35 + 0.3 * wear
        mr.inputs["From Max"].default_value = 0.45 + 0.3 * wear
        nt.links.new(wn.outputs["Fac"], mr.inputs["Value"])
        wm = nt.nodes.new("ShaderNodeMath")
        wm.operation = "MULTIPLY"
        nt.links.new(a.outputs[0], wm.inputs[0])
        nt.links.new(mr.outputs["Result"], wm.inputs[1])
        nt.links.new(wm.outputs[0], b.inputs["Alpha"])
    else:
        nt.links.new(a.outputs[0], b.inputs["Alpha"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 60.0
    nz.inputs["Detail"].default_value = 4.0
    nt.links.new(uv.outputs["UV"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*colour[0], 1)
    ramp.color_ramp.elements[1].color = (*colour[1], 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = roughness
    if reveal:
        t0, t1 = reveal
        rv.outputs[0].default_value = 0.0
        rv.outputs[0].keyframe_insert("default_value", frame=round(t0 * fps))
        rv.outputs[0].default_value = 1.02
        rv.outputs[0].keyframe_insert("default_value", frame=round(t1 * fps))
        for fc in nt.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return m


def on_face(obj, face, size, material, name=None, fill=0.86, aspect=2.0, height=0.52, offset=0.003):
    """A decal quad 3 mm off one face of a box-like object (origin bottom centre; size = (x, y, z) extents),
    UVs reading left to right for a viewer facing that face. Parented to obj; casts no shadow."""
    L, Dp, H = size
    span = Dp if face in ("+X", "-X") else L
    w = min(span * fill, H * 0.84 * aspect)
    h = w / aspect
    zc = H * height
    corners = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        s = (u - 0.5) * w
        z = zc + (v - 0.5) * h
        p = {"-Y": (s, -Dp / 2 - offset, z), "+Y": (-s, Dp / 2 + offset, z),
             "-X": (-L / 2 - offset, -s, z), "+X": (L / 2 + offset, s, z)}[face]
        corners.append((p, (u, v)))
    me = bpy.data.meshes.new(name or obj.name + "_decal")
    me.from_pydata([c[0] for c in corners], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    for li, loop in enumerate(me.loops):
        uvl.data[li].uv = corners[loop.vertex_index][1]
    me.materials.append(material)
    ob = bpy.data.objects.new(me.name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = obj
    ob.visible_shadow = False
    ob["detailed"] = 1
    ob["wk_decal_m"] = (round(w, 4), round(h, 4))            # its size on the object (hero.qa: stroke width in m)
    return ob
