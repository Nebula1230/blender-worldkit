"""Paper: a printed page material, loose sheets and an origami crane that unfolds back into its sheet (any video).

    from worldkit import paper
    m = paper.material("page", text=True)                       # off-white fibres, printed lines, light through it
    crane = paper.crane("crane", size=0.26, mat=m)              # shape keys "sheet" (flat square) and "flap"
    paper.drive_crane(crane, N=1680, sheet="max(0, cos(p))**60", flap_laps=100)   # a page at p=0 that folds up
    sheet = paper.sheet("page", 0.15, 0.21, curl=0.02, mat=m)

The crane is a 16 x 16 grid over a square sheet folded by a smooth map (keel, wings, neck, head, tail): its basis
is the folded crane, the "sheet" key the flat square, so a key at 1 is a page and 0 a crane, with every facet in
between a believable fold. UVs are the sheet's, so printed lines stay on the paper through the fold.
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


def _smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def _crane_point(x, y):
    """The folded crane (wingspan ~0.26 m, +Y forward, Z up) at sheet point (x, y), |x| + |y| <= 1: x toward the
    wing tips, y toward head (+) and tail (-)."""
    ax, sx = abs(x), (1.0 if x >= 0 else -1.0)
    if ax < 0.25:                                                # the keel: two flaps hanging under the back
        X, Z, tw = x * 0.15, -(0.25 - ax) * 0.22, 0.0
    else:
        tw = (ax - 0.25) / 0.75
        X, Z = sx * (0.0375 + tw * 0.095), 0.05 * tw ** 1.3      # wings, a slight dihedral
    Y = y * 0.09 * (1 - 0.55 * tw) - 0.018 * tw                  # wings taper and sweep back
    ay, sy = abs(y), (1.0 if y >= 0 else -1.0)
    n = _smooth(0.3, 0.62, ay) * (1 - _smooth(0.12, 0.33, ax))  # neck and tail: the narrow ends of the diamond
    u = max(0.0, min(1.0, (ay - 0.3) / 0.7))
    NY, NZ, NX = sy * (0.035 + u * 0.1), -0.035 + u * (0.115 if sy > 0 else 0.1), x * 0.06
    if sy > 0 and u > 0.8:                                       # the head folds down at the neck's tip
        NZ -= (u - 0.8) * 0.18
        NY += (u - 0.8) * 0.03
    return (X + (NX - X) * n, Y + (NY - Y) * n, Z + (NZ - Z) * n), tw * (1 - n)


def crane(name="crane", size=0.26, mat=None, collection=None, grid=16, sheet_size=None):
    """An origami crane (wingspan ~size) with shape keys "sheet" (the flat square it is folded from, side
    `sheet_size`, default 0.8 * size) and "flap" (wings raised). Origin at its centre of mass, +Y forward."""
    k = size / 0.26
    side = sheet_size or 0.8 * size
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    wing, flat, vs = [], [], []
    for i in range(grid + 1):
        row = []
        for j in range(grid + 1):
            a, b = 2 * i / grid - 1, 2 * j / grid - 1                 # the square sheet ...
            x, y = (a - b) / 2, (a + b) / 2                           # ... turned 45 deg: a diamond
            p, w = _crane_point(x, y)
            row.append(bm.verts.new((p[0] * k, p[1] * k, p[2] * k)))
            wing.append(w)
            flat.append((x * side / math.sqrt(2), y * side / math.sqrt(2), 0.0))   # the square, turned 45 deg
        vs.append(row)
    for i in range(grid):
        for j in range(grid):
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
            for lp, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                lp[uv].uv = (a / grid, b / grid)
    ob = _finish(name, bm, mat, collection)
    me = ob.data
    ob.shape_key_add(name="Basis")
    ks = ob.shape_key_add(name="sheet", from_mix=False)
    kf = ob.shape_key_add(name="flap", from_mix=False)
    for v, fl, w in zip(me.vertices, flat, wing):
        ks.data[v.index].co = fl
        c = v.co.copy()
        if w > 0:                                                    # wings up: tips rise, span narrows a little
            c.z += 0.09 * k * w
            c.x *= 1 - 0.25 * w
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
