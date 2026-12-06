"""Paper: a printed page material, loose sheets and an origami crane that unfolds back into its sheet (any video).

    from worldkit import paper
    m = paper.material("page", text=True)                       # off-white fibres, printed lines, light through it
    crane = paper.crane("crane", size=0.26, mat=m)              # shape keys "sheet" (flat square) and "flap"
    paper.drive_crane(crane, N=1680, sheet="max(0, cos(p))**60", flap_laps=100)   # a page at p=0 that folds up
    sheet = paper.sheet("page", 0.15, 0.21, curl=0.02, mat=m)

The crane is a crease pattern: landmark points of the square sheet and where each lands on the folded bird, joined
by flat triangles (a keel of body flaps, wings with a valley crease, a thin neck, a head bent down, a raised tail),
every edge a sharp fold. Its basis is the folded crane, the "sheet" key the flat square (1 = a page, 0 = a crane).
UVs are the sheet's, so printed lines stay on the paper through the fold.
"""
import math

import bmesh
import bpy


def material(name="paper", tint=(0.9, 0.87, 0.8), text=True, translucency=0.25, ink=(0.08, 0.07, 0.06)):
    """Paper: fibre noise, optional printed text lines (UV space, margins kept), a little light through it."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    out = N["Material Output"]
    tc = N.new("ShaderNodeTexCoord")
    fib = N.new("ShaderNodeTexNoise")
    fib.inputs["Scale"].default_value, fib.inputs["Detail"].default_value = 180.0, 6.0
    L.new(tc.outputs["Object"], fib.inputs["Vector"])
    base = N.new("ShaderNodeMix")
    base.data_type = "RGBA"
    base.inputs["Factor"].default_value = 0.12
    base.inputs[6].default_value = (*tint, 1)
    L.new(fib.outputs["Color"], base.inputs[7])
    col = base.outputs[2]
    if text:
        br = N.new("ShaderNodeTexBrick")                         # words on lines: short bricks, wide mortar rows
        br.offset, br.squash = 0.5, 1.0
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = 0.055
        br.inputs["Row Height"].default_value = 0.035
        br.inputs["Mortar Size"].default_value = 0.012
        br.inputs["Color1"].default_value = (*ink, 1)
        br.inputs["Color2"].default_value = (*ink, 1)
        br.inputs["Mortar"].default_value = (1, 1, 1, 1)
        L.new(tc.outputs["UV"], br.inputs["Vector"])
        sep = N.new("ShaderNodeSeparateXYZ")                     # margins: no print within 10 % of the edges
        L.new(tc.outputs["UV"], sep.inputs[0])
        mask = None
        for ax in ("X", "Y"):
            lo = N.new("ShaderNodeMath")
            lo.operation = "GREATER_THAN"
            lo.inputs[1].default_value = 0.1
            L.new(sep.outputs[ax], lo.inputs[0])
            hi = N.new("ShaderNodeMath")
            hi.operation = "LESS_THAN"
            hi.inputs[1].default_value = 0.9
            L.new(sep.outputs[ax], hi.inputs[0])
            mul = N.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            L.new(lo.outputs[0], mul.inputs[0])
            L.new(hi.outputs[0], mul.inputs[1])
            if mask is None:
                mask = mul.outputs[0]
            else:
                m2 = N.new("ShaderNodeMath")
                m2.operation = "MULTIPLY"
                L.new(mask, m2.inputs[0])
                L.new(mul.outputs[0], m2.inputs[1])
                mask = m2.outputs[0]
        inv = N.new("ShaderNodeMath")                            # ink where the brick (not the mortar) is
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        L.new(br.outputs["Fac"], inv.inputs[1])
        k = N.new("ShaderNodeMath")
        k.operation = "MULTIPLY"
        L.new(inv.outputs[0], k.inputs[0])
        L.new(mask, k.inputs[1])
        k2 = N.new("ShaderNodeMath")
        k2.operation = "MULTIPLY"
        k2.inputs[1].default_value = 0.55                        # faded print
        L.new(k.outputs[0], k2.inputs[0])
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        L.new(k2.outputs[0], mix.inputs["Factor"])
        L.new(col, mix.inputs[6])
        mix.inputs[7].default_value = (*ink, 1)
        col = mix.outputs[2]
    L.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.75
    if translucency > 0:
        tr = N.new("ShaderNodeBsdfTranslucent")
        L.new(col, tr.inputs["Color"])
        ms = N.new("ShaderNodeMixShader")
        ms.inputs["Fac"].default_value = translucency
        L.new(b.outputs[0], ms.inputs[1])
        L.new(tr.outputs[0], ms.inputs[2])
        L.new(ms.outputs[0], out.inputs["Surface"])
    return m


def sheet(name, w=0.15, h=0.21, curl=0.015, mat=None, collection=None, segs=6):
    """A loose page (w x h, curled `curl` m along its length), origin at its centre, UVs 0..1."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    vs = [[bm.verts.new(((i / segs - 0.5) * w, (j / segs - 0.5) * h,
                         curl * math.sin(math.pi * j / segs) + curl * 0.4 * math.sin(math.pi * i / segs)))
           for j in range(segs + 1)] for i in range(segs + 1)]
    for i in range(segs):
        for j in range(segs):
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
            for lp, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                lp[uv].uv = (a / segs, b / segs)
            f.smooth = True
    return _finish(name, bm, mat, collection)


# The folded crane, as a crease pattern: points of the square sheet (diamond coordinates x, y with |x| + |y| <= 1;
# x toward the wing tips, y toward the head (+) and the tail (-)) and where each lands on the folded bird (metres
# for a 0.26 m wingspan; +Y forward, Z up). Right half only (x >= 0); the left half mirrors it. Every facet between
# them is flat (a triangle), so the paper reads as folded, not modelled: a keel of two body flaps, two wings with a
# valley crease, a thin neck ending in a head bent down, and a thin raised tail.
_CRANE = [
    # wing: tip, leading / trailing edges, the valley crease, the root along the back
    ((1.0, 0.0), (0.130, -0.030, 0.066)), ((0.65, 0.35), (0.072, 0.012, 0.040)),
    ((0.65, -0.35), (0.066, -0.052, 0.036)), ((0.65, 0.0), (0.070, -0.018, 0.030)),
    ((0.3, 0.7), (0.010, 0.040, 0.014)), ((0.3, 0.35), (0.010, 0.020, 0.016)), ((0.3, 0.0), (0.010, -0.003, 0.017)),
    ((0.3, -0.35), (0.010, -0.025, 0.016)), ((0.3, -0.7), (0.010, -0.045, 0.014)),
    # body: the keel and its sides
    ((0.0, 0.0), (0.0, -0.002, -0.048)), ((0.0, 0.2), (0.0, 0.025, -0.036)), ((0.0, -0.2), (0.0, -0.030, -0.036)),
    ((0.15, 0.0), (0.024, -0.002, -0.014)), ((0.15, 0.25), (0.018, 0.024, -0.008)),
    ((0.15, -0.25), (0.018, -0.028, -0.008)), ((0.0, 0.4), (0.0, 0.052, -0.020)), ((0.0, -0.4), (0.0, -0.058, -0.020)),
    # neck and head (the beak at the sheet's corner)
    ((0.15, 0.55), (0.005, 0.060, 0.010)), ((0.0, 0.6), (0.0, 0.078, 0.012)), ((0.2, 0.8), (0.004, 0.090, 0.068)),
    ((0.08, 0.8), (0.003, 0.108, 0.075)), ((0.0, 0.8), (0.0, 0.118, 0.076)), ((0.1, 0.9), (0.003, 0.128, 0.104)),
    ((0.0, 0.9), (0.0, 0.130, 0.090)), ((0.0, 1.0), (0.0, 0.158, 0.074)),
    # tail
    ((0.15, -0.55), (0.005, -0.066, 0.010)), ((0.0, -0.6), (0.0, -0.084, 0.014)), ((0.2, -0.8), (0.004, -0.100, 0.070)),
    ((0.08, -0.8), (0.003, -0.118, 0.080)), ((0.0, -0.8), (0.0, -0.122, 0.080)), ((0.1, -0.9), (0.003, -0.140, 0.112)),
    ((0.0, -0.9), (0.0, -0.142, 0.104)), ((0.0, -1.0), (0.0, -0.160, 0.128)),
]
_WING_ROOT = (0.010, 0.016)          # (X, Z) of the hinge along the back the wings flap about
_FOLDS = [((0.3, -0.7), (0.3, 0.7)), ((0.3, 0.0), (0.65, 0.0)), ((0.65, 0.0), (1.0, 0.0)),   # wing root, crease
          ((0.0, 0.4), (0.0, 1.0)), ((0.0, -0.4), (0.0, -1.0)), ((0.0, -0.4), (0.0, 0.4))]   # neck, tail, keel


def _crane_pattern():
    """(sheet points, folded points) of both halves: mirrored across x = 0, the centre line shared."""
    pts = []
    for (x, y), (X, Y, Z) in _CRANE:
        pts.append(((x, y), (X, Y, Z)))
        if x > 0:
            pts.append(((-x, y), (-X, Y, Z)))
    return pts


def crane(name="crane", size=0.26, mat=None, collection=None, sheet_size=None):
    """An origami crane (wingspan ~size) folded from a square sheet along a crease pattern (flat facets, sharp
    folds), with shape keys "sheet" (the flat square, side `sheet_size`, default 0.8 * size) and "flap" (wings
    raised 40 deg about the back). Origin at the middle of its back, +Y forward (the head)."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    k = size / 0.26
    side = sheet_size or 0.8 * size
    pts = _crane_pattern()
    index = {p[0]: i for i, p in enumerate(pts)}
    edges = []
    for a, b in _FOLDS:
        for sx in ((1, -1) if a[0] or b[0] else (1,)):
            edges.append((index[(a[0] * sx, a[1])], index[(b[0] * sx, b[1])]))
    co, _e, faces, orig, _oe, _of = delaunay_2d_cdt([Vector(p[0]) for p in pts], edges, [], 0, 1e-6, True)
    to_in = [o[0] if o else None for o in orig]
    if any(i is None for i in to_in):
        raise ValueError("crane crease pattern: the triangulation added points (crossing folds)")
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    vs = [bm.verts.new(Vector(pts[i][1]) * k) for i in to_in]
    for f in faces:
        face = bm.faces.new([vs[i] for i in f])
        for lp, i in zip(face.loops, f):
            x, y = pts[to_in[i]][0]
            lp[uv].uv = ((x + y + 1) / 2, (y - x + 1) / 2)          # the sheet's own UVs: print stays on the paper
        face.smooth = False
    bm.normal_update()
    ob = _finish(name, bm, mat, collection)
    me = ob.data
    for e in me.edges:
        e.use_edge_sharp = True                                    # paper: every crease is a crease
    me["wk_folded"] = True                                         # (asset QA: sharp on purpose, never bevelled)
    ob.shape_key_add(name="Basis")
    ks = ob.shape_key_add(name="sheet", from_mix=False)
    kf = ob.shape_key_add(name="flap", from_mix=False)
    hx, hz = _WING_ROOT[0] * k, _WING_ROOT[1] * k
    ang = math.radians(40.0)
    for v, i in zip(me.vertices, to_in):
        x, y = pts[i][0]
        ks.data[v.index].co = (x * side / math.sqrt(2), y * side / math.sqrt(2), 0.0)   # the square, turned 45 deg
        c = v.co.copy()
        if abs(x) >= 0.3 - 1e-6 and abs(v.co.x) > hx - 1e-6:       # a wing point: turn about the hinge on its side
            sg = 1.0 if c.x > 0 else -1.0
            dx, dz = abs(c.x) - hx, c.z - hz
            c.x = sg * (hx + dx * math.cos(ang) - dz * math.sin(ang))
            c.z = hz + dx * math.sin(ang) + dz * math.cos(ang)
        kf.data[v.index].co = c
    ob["wk_paper_crane"] = True
    return ob


def drive_crane(ob, N, sheet=None, flap_laps=100, flap=1.0, start=1):
    """Drivers (loop phase p): the "sheet" key from the expression `sheet` (1 = flat page), the wing flap at
    flap_laps beats per loop, faded out while the crane is a sheet. Periodic in N."""
    from . import loops
    keys = ob.data.shape_keys
    s_expr = sheet or "0"
    if sheet:
        loops.driver(keys, 'key_blocks["sheet"].value', None, N, s_expr, start)
    loops.driver(keys, 'key_blocks["flap"].value', None, N,
                 f"{flap:.3f}*(0.5 + 0.5*sin(p*{int(flap_laps)}))*(1 - min(1, {s_expr}))", start)
    return ob


def _finish(name, bm, mat, collection):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if mat is not None:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    return ob
