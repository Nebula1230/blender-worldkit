"""Cut stone: dressed blocks with chipped corners and spalled edges, single blocks (cargo, a sledge's load),
stockpiles on log rollers with their tools, and pyramid courses laid as rings of individual blocks.

    o = block_obj("cargo", x0, x1, y0, y1, z0, z1, M_tura())      # a real cut stone filling those bounds
    block_piles(30, (x0, x1, y0, y1), seed=1)                       # rows / stacks of blocks with tools
    col = core_set()                                                # 24 block shapes + 6 with masons' marks
    courses_object("Pyramid", [(z, h), ...], backing_mat, half=115.0, full_h=146.6, partial=True)
    ob = hero_block("hero", (1.3, 1.0, 0.85), seed=2560)              # close-up block: dense mesh, chisel marks
    dress_to_slope(ob, 51.84)                                       # the same block set in a dressed casing face
    pyramids: worldkit.kits.egypt_ok.pyramid (one builder, any stage); courses_object below is legacy

Every block set is an instance collection in VSETS (built once per scene, seeded by name).
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

from ._base import VSETS, add_box, link, log, rng
from .materials import M_core, M_ruin, M_tura, marked
from .proplib import _variant_collection, instancer, props, scatter_place


# ---------------------------------------------------------------- block geometry
def _block_bm(L, D, H, rnd, bevel=0.03, chips=(1, 3), chip=(0.05, 0.16), erode=False):
    """A dressed stone block, origin at the bottom centre, front face -Y: uneven corners, rounded edges, chips."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= L
        v.co.y *= D
        v.co.z = (v.co.z + 0.5) * H
        v.co.x += rnd.uniform(-0.012, 0.012)
        v.co.y += rnd.uniform(-0.012, 0.012)
        if v.co.z > 0.1:
            v.co.z += rnd.uniform(-0.012, 0.012)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel * (2.2 if erode else 1.0), offset_type="OFFSET",
                    segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
    nchips = rnd.randint(*chips) + (rnd.randint(4, 8) if erode else 0)
    for _ in range(nchips):
        sx, sy = rnd.choice((-1, 1)), rnd.choice((-1, 1))
        top = rnd.random() < 0.75
        sz = 1 if top else -1
        depth = rnd.uniform(*chip) * (2.2 if erode else 1.0)
        if rnd.random() < 0.5:                                   # a corner knocked off
            P = Vector((sx * L / 2, sy * D / 2, H if top else 0.0))
            nrm = Vector((sx * rnd.uniform(0.5, 1.2), sy * rnd.uniform(0.5, 1.2), sz * rnd.uniform(0.5, 1.2))).normalized()
        else:                                                    # a spall along an edge
            along = rnd.uniform(-0.35, 0.35)
            if rnd.random() < 0.5:
                P = Vector((along * L, sy * D / 2, H if top else 0.0))
                nrm = Vector((rnd.uniform(-0.15, 0.15), sy * rnd.uniform(0.6, 1.2), sz * rnd.uniform(0.6, 1.2))).normalized()
            else:
                P = Vector((sx * L / 2, along * D, H if top else 0.0))
                nrm = Vector((sx * rnd.uniform(0.6, 1.2), rnd.uniform(-0.15, 0.15), sz * rnd.uniform(0.6, 1.2))).normalized()
        co = P - nrm * depth
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=co, plane_no=nrm, clear_outer=True)
        edges = [e for e in bm.edges if e.is_boundary]
        if edges:
            bmesh.ops.holes_fill(bm, edges=edges, sides=0)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for f in bm.faces:
        f.smooth = False
    return bm


def _block_object(name, L, D, H, rnd, mat, erode=False):
    me = bpy.data.meshes.new(name)
    _block_bm(L, D, H, rnd, erode=erode).to_mesh(me)
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    o["dims"] = (L, D, H)
    o["detailed"] = 1
    return o


def _override_mat(o, m):
    o.material_slots[0].link = "OBJECT"
    o.material_slots[0].material = m


# ---------------------------------------------------------------- single blocks, stockpiles
SMALL = ((1.1, 1.0, 0.85), (1.3, 1.0, 0.85), (1.6, 1.05, 0.9))


def small_set(white):
    """Six loose blocks (three sizes x 2), white Tura or core limestone; core sets add two marked ones."""
    key = "white_small" if white else "pile_small"
    if key in VSETS:
        return VSETS[key]
    mat = M_tura() if white else M_core()
    rnd = rng(key)
    objs = [_block_object(key, L, D, H, rnd, mat) for (L, D, H) in SMALL for _ in range(2)]
    if not white:
        mk = marked(mat)
        for i in (2, 4):
            o = bpy.data.objects.new(key + "_m", objs[i].data)
            o["dims"] = objs[i]["dims"]
            _override_mat(o, mk)
            objs.append(o)
    VSETS[key] = _variant_collection(key, objs)
    return VSETS[key]


def _is_white(material):
    n = (material.name if material else "").lower()
    return n.startswith(("tura", "white", "casing", "causeway"))


def block_obj(name, x0, x1, y0, y1, z0, z1, material):
    """A single block (cargo, the last block, a sledge's load) as a real cut stone with the same bounds.
    White (Tura) when the material's name starts with tura/white/casing/causeway."""
    col = small_set(_is_white(material))
    L, D, H = x1 - x0, y1 - y0, z1 - z0
    src = min(col.objects[:6], key=lambda o: abs(o["dims"][0] - L) + abs(o["dims"][1] - D))
    o = link(bpy.data.objects.new(name, src.data))
    o["detailed"] = 1
    o.location = ((x0 + x1) / 2, (y0 + y1) / 2, z0)
    o.scale = (L / src["dims"][0], D / src["dims"][1], H / src["dims"][2])
    return o


def block_piles(n, region, seed=0, white=False):
    """Stockpiles instead of loose boxes: rows of 1-4 blocks, some stacked, some on log rollers, with tools."""
    rnd = random.Random(seed + 900)
    col = small_set(white)
    nv = len(col.objects)
    _, K = props()
    blocks, gear = [], []
    for i in range(n):
        x, y = rnd.uniform(region[0], region[1]), rnd.uniform(region[2], region[3])
        th = rnd.uniform(0, math.pi)
        c, s = math.cos(th), math.sin(th)
        k = rnd.choice((1, 1, 2, 2, 3, 4))
        logs = rnd.random() < 0.3
        z0 = 0.26 if logs else 0.0
        for j in range(k):
            lx = (j - (k - 1) / 2) * 1.5
            vi = rnd.randrange(nv)
            blocks.append((x + c * lx, y + s * lx, z0, rnd.gauss(0, 0.01), rnd.gauss(0, 0.01), th + rnd.gauss(0, 0.04), 1, 1, 1, vi))
        if k >= 2 and rnd.random() < 0.4:
            for j in range(k - 1):
                lx = (j - (k - 2) / 2) * 1.5
                blocks.append((x + c * lx, y + s * lx, z0 + 0.87, rnd.gauss(0, 0.01), rnd.gauss(0, 0.01), th + rnd.gauss(0, 0.05), 1, 1, 1, rnd.randrange(nv)))
        if logs:
            for ly in (-0.35, 0.35):
                gear.append((x - s * ly, y + c * ly, 0.0, 0, 0, th + rnd.gauss(0, 0.05), (k * 1.5 + 0.6) / 2.0, 1, 1, K["log"][0]))
        for _ in range(rnd.choice((0, 1, 1, 2, 3))):
            kind = rnd.choice(("lever", "coil", "wedge", "basket", "jar", "tool", "pounder"))
            a, r = rnd.uniform(0, 6.28), rnd.uniform(1.2, 2.6)
            sc_ = rnd.uniform(0.9, 1.25)
            gear.append((x + math.cos(a) * r, y + math.sin(a) * r, 0.0, 0, 0, rnd.uniform(0, 6.28), sc_, sc_, sc_, rnd.choice(K[kind])))
    scatter_place(f"piles{seed}", col, blocks)
    scatter_place(f"pilegear{seed}", VSETS["props"], gear)


# ---------------------------------------------------------------- close-up (hero) blocks
def chiselled(m, depth=0.0025, pitch=0.022, patch=0.09, pits=0.5, seed=0.0):
    """Copy of a block material with dressing marks: patches of parallel copper-chisel strokes and pounder pits,
    a little fresher (lighter, rougher) in the grooves. Displacement 'BOTH', inward only (midlevel 1) and at
    most `depth` m, so a decal 3 mm off a face (worldkit.decal.on_face) stays clear while depth < 3 mm."""
    name = f"{m.name}_chisel"
    mm = bpy.data.materials.get(name)
    if mm:
        return mm
    from .detail import G, _base_col, _bsdf, _displace, _linked, chisel_group
    mm = m.copy()
    mm.name = name
    g = G(mm.node_tree)
    b = _bsdf(mm)
    tc = g.N.new("ShaderNodeTexCoord")
    ch = g.group(chisel_group(), Vector=tc.outputs["Object"], Patch=patch, Pitch=pitch, Pits=pits, Seed=seed)
    g.L.new(g.mix(g.m("MULTIPLY", ch["Groove"], 0.5), _base_col(b), (1.06, 1.05, 1.02), "MULTIPLY"), b.inputs["Base Color"])
    r = _linked(b.inputs["Roughness"]) or b.inputs["Roughness"].default_value
    g.L.new(g.m("ADD", r, g.m("MULTIPLY", ch["Groove"], 0.12), clamp=True), b.inputs["Roughness"])
    _displace(mm, g, ch["Height"], depth, midlevel=1.0)
    mm["wk_detail"] = "chisel"
    mm["chisel_depth"] = depth
    return mm


def densify(bm, spacing, max_faces=400_000):
    """Split every edge longer than `spacing` (after triangulating) until none is left: a dense, shape-true mesh
    for displacement, made once at build time (no subdivision modifier). Stops early at max_faces."""
    bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
    for _ in range(14):
        long_ = [e for e in bm.edges if e.calc_length() > spacing]
        if not long_ or len(bm.faces) > max_faces:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    return bm


def hero_material(name="tura_hero", tex="rock_boulder_dry", tile=2.5, tint=(1.0, 0.97, 0.90), flat=0.72, grain=0.05,
                  rough=0.55):
    """The hero block's stone: fine white Tura limestone, the same in every shot. The scan is kept for its grain
    only (`flat` of its contrast removed: no marble veins, no dirty patches), plus a fine grain noise; lookdev's
    palette (rule tura*) sets its albedo like every other Tura stone. Not per-instance: one block, one look."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    from ._base import pbr
    from .detail import G, _base_col, _bsdf
    m = pbr(name, tex, tile, tint=tint, tint_mix=0.45, bright=1.5, rough_add=0.0)
    g = G(m.node_tree)
    b = _bsdf(m)
    tc = g.N.new("ShaderNodeTexCoord")
    c = _base_col(b)
    c = g.mix(flat, c, (0.80, 0.76, 0.68, 1.0))                     # keep the grain, drop the veins
    fine = g.noise(tc.outputs["Object"], 45.0, 4.0)["Fac"]
    c = g.mix(1.0, c, g.comb(*(g.rng(fine, 0.3, 0.7, 1 - grain, 1 + grain),) * 3), "MULTIPLY")
    g.L.new(c, b.inputs["Base Color"])
    r = g.m("ADD", rough, g.m("MULTIPLY", g.m("SUBTRACT", fine, 0.5), 0.12))
    g.L.new(r, b.inputs["Roughness"])
    m["wk_hero_material"] = 1
    return m


def dress_to_slope(ob, slope_deg, face="-Y", proud=0.003, band=0.35):
    """Cut a box block's `face` to a casing slope (a block set in a dressed pyramid face): the face's vertices
    move out so the face leans back at `slope_deg` from the horizontal, its top edge fixed, `proud` m in front
    of the ideal plane so the stone reads as one block in the smooth casing. Only the front `band` m deforms;
    the marked (opposite) face is untouched."""
    me = ob.data
    L, Dp, H = ob["dims"]
    k = 1.0 / math.tan(math.radians(slope_deg))
    ax, sg = {"-Y": (1, -1), "+Y": (1, 1), "-X": (0, -1), "+X": (0, 1)}[face]
    half = (Dp if ax == 1 else L) / 2
    for v in me.vertices:
        d = v.co[ax] * sg                                           # distance toward the face
        wgt = min(1.0, max(0.0, (d - (half - band)) / band))
        v.co[ax] += sg * wgt * ((H - v.co.z) * k + proud)
    me.update()
    ob["dressed_slope"] = slope_deg
    return ob


def hero_block(name, size, seed=2560, mat=None, chips=(0, 1), chip=(0.03, 0.07), chisel=True, spacing=0.016,
               depth=0.0025, sharp=50.0):
    """A block built to be seen at 4K: the dressed-block shape (_block_bm, few chips; same shape as a plain block
    of that seed) densified to edges <= `spacing` m so the chiselled() material displaces real vertices; smooth
    shaded with edges sharper than `sharp` degrees kept. Origin bottom centre, front face -Y, faces planar (a
    decal can sit on them). ~210k triangles (~75 MB on the GPU) for 1.3 x 1.0 x 0.85 m at 16 mm, 1.8 s.
    chisel=False or spacing=0: the plain low-poly block (bump only)."""
    L, Dp, H = size
    base = mat or hero_material()
    bm = _block_bm(L, Dp, H, random.Random(seed), chips=chips, chip=chip)
    dense = bool(chisel and spacing)
    if dense:
        densify(bm, spacing)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if dense:
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(sharp))
        me.materials.append(chiselled(base, depth=depth))
    else:
        me.materials.append(base)
    ob = bpy.data.objects.new(name, me)
    ob["detailed"] = 1
    ob["dims"] = (L, Dp, H)
    ob["wk_hero_seed"] = seed
    return ob


# ---------------------------------------------------------------- pyramid courses
# (legacy: worldkit.kits.egypt_ok.pyramid.build is the one pyramid builder; these stay for old projects)
HC = (0.65, 0.95, 1.3)                  # block height classes (Giza courses are 0.55-1.42 m)
LC = (1.05, 1.4, 1.8, 2.2)              # lengths
DEPTH = 1.35


def core_set(key="core"):
    """24 shapes (3 heights x 4 lengths x 2) + 6 with masons' marks; key 'ruin' = eroded, unmarked."""
    if key in VSETS:
        return VSETS[key]
    ruin = key == "ruin"
    mat = M_ruin() if ruin else M_core()
    rnd = rng(key)
    objs = []
    for H in HC:
        for L in LC:
            for alt in range(2):
                objs.append(_block_object(key, L, DEPTH, H, rnd, mat, erode=ruin))
    mk = marked(mat)
    for hc in range(3):
        for lc in (1, 2):
            src = objs[(hc * 4 + lc) * 2]
            o = bpy.data.objects.new(key + "_m", src.data)
            o["dims"] = src["dims"]
            if not ruin:
                _override_mat(o, mk)
            objs.append(o)
    VSETS[key] = _variant_collection(key, objs)
    return VSETS[key]


def _core_idx(hc, lc, rnd, mark_p):
    if mark_p and lc in (1, 2) and rnd.random() < mark_p:
        return 24 + hc * 2 + (0 if lc == 1 else 1)
    return (hc * 4 + lc) * 2 + rnd.randrange(2)


def _ring(z, h, w, cx, cy, rnd, ruin=False, notch=None, mark_p=0.035):
    """One course's outer ring of blocks around a square of half-width w (notch: x0, x1, depth, z0, z1 gap on +Y)."""
    pts = []
    hc = min(range(3), key=lambda i: abs(HC[i] - h))
    sz = h / HC[hc] * 0.985
    sides = (((0, -1), 0.0), ((1, 0), math.pi / 2), ((0, 1), math.pi), ((-1, 0), -math.pi / 2))
    for s, ((nx, ny), rz) in enumerate(sides):
        tx, ty = -ny, nx
        t0, t1 = (-w, w) if s in (0, 2) else (-w + DEPTH, w - DEPTH)
        t = t0
        while t < t1 - 0.25:
            lc = rnd.choices(range(4), weights=(0.25, 0.35, 0.25, 0.15))[0]
            Lb, sx = LC[lc], 1.0
            rem = t1 - t
            if rem < Lb + 0.6:                                    # last block of the side: fit it
                lc = min(range(4), key=lambda i: abs(LC[i] - rem))
                Lb = LC[lc]
                sx = max(0.3, (rem - 0.015) / Lb)
            c = t + Lb * sx / 2
            t += Lb * sx + rnd.uniform(0.012, 0.03)
            if ruin:
                setback = abs(rnd.gauss(0.0, 0.12))
                if rnd.random() < 0.06 or (abs(c) > w - 2.5 and rnd.random() < 0.25):
                    continue                                      # missing stones, worn corners
            else:
                setback = rnd.gauss(0.0, 0.02)
            if notch and s == 2 and z + h > notch[3] and z < notch[4] and notch[0] - 0.6 < cx + tx * c < notch[1] + 0.6:
                continue
            d = w - DEPTH / 2 - setback
            jr = 0.03 if ruin else 0.006
            pts.append((cx + nx * d + tx * c, cy + ny * d + ty * c, z + rnd.uniform(-0.006, 0.006),
                        rnd.gauss(0, jr * 0.4), rnd.gauss(0, jr * 0.4), rz + rnd.gauss(0, jr), sx, 1.0, sz,
                        _core_idx(hc, lc, rnd, 0.0 if ruin else mark_p)))
    return pts


def _fill(z, h, w, cx, cy, rnd, ruin=False, partial=False):
    """The top course: rows of blocks over the whole platform; under construction, the north half (ramp side)
    is still being laid."""
    pts = []
    hc = min(range(3), key=lambda i: abs(HC[i] - h))
    sz = h / HC[hc] * 0.985
    y = -w + 0.05
    while y < w - 0.4:
        dy = min(DEPTH, w - y)
        x = -w + rnd.uniform(0.0, 0.8)
        while x < w - 0.3:
            lc = rnd.choices(range(4), weights=(0.25, 0.35, 0.25, 0.15))[0]
            Lb = min(LC[lc], w - x)
            sx = Lb / LC[lc]
            keep = 1.0
            if partial:
                keep = 0.45 if y > 0.25 * w else 0.93
            if ruin:
                keep = 0.9
            if rnd.random() < keep:
                pts.append((cx + x + Lb / 2, cy + y + dy / 2, z, 0.0, 0.0, rnd.choice((0.0, math.pi)) + rnd.gauss(0, 0.008),
                            sx, dy / DEPTH, sz, _core_idx(hc, lc, rnd, 0.0)))
            x += Lb + rnd.uniform(0.012, 0.03)
        y += dy + rnd.uniform(0.012, 0.03)
    return pts


def courses_object(name, courses, mat, half, full_h, cx=0.0, cy=0.0, inset=1.2, notch=None,
                   fill_top=True, partial=False, ruin=False, seed=0):
    """A stepped pyramid of `courses` [(z, h), ...] with base half-width `half` and apex height `full_h`:
    a backing core (set back, material `mat`) + a ring of real blocks on every course + the top course laid in
    blocks (`partial`: its north half still being laid; `ruin`: eroded blocks, missing stones)."""
    rnd = random.Random(seed)
    col = core_set("ruin" if ruin else "core")
    bm = bmesh.new()
    shade = bm.faces.layers.float.new("shade")
    pts = []
    last = len(courses) - 1
    for i, (z, h) in enumerate(courses):
        w = half * (1 - (z + h) / full_h) - inset
        if w <= 0.4:
            continue
        top = fill_top and i == last
        if not top:
            wi = w - 0.25
            n0 = len(bm.faces)
            if notch and z + h > notch[3] and z < notch[4]:
                x0, x1, depth = notch[0], notch[1], notch[2]
                yb = cy + w - depth
                add_box(bm, cx - wi, cx + wi, cy - wi, yb, z, z + h - 0.015)
                add_box(bm, cx - wi, x0, yb, cy + wi, z, z + h - 0.015)
                add_box(bm, x1, cx + wi, yb, cy + wi, z, z + h - 0.015)
            else:
                add_box(bm, cx - wi, cx + wi, cy - wi, cy + wi, z, z + h - 0.015)
            v = rnd.uniform(0.72, 1.12)
            for f in list(bm.faces)[n0:]:
                f[shade] = v
        if w > 2 * DEPTH + 0.5:
            pts += _ring(z, h, w, cx, cy, rnd, ruin=ruin, notch=notch)
            if top:
                pts += _fill(z, h, w - DEPTH, cx, cy, rnd, ruin=ruin, partial=partial and w > 30)
        else:
            pts += _fill(z, h, w, cx, cy, rnd, ruin=ruin)
    ob = instancer(name, col, pts, bm=bm, mats=(mat,))
    log(f"{name}: {len(courses)} courses, {len(pts)} blocks")
    return ob


def course_heights(total, rnd=random):
    """Course heights up to `total` m: thick at the bottom (~1.4 m) and thin near the top (~0.55 m), irregular."""
    hs, z = [], 0.0
    while z < total:
        h = (1.42 - 0.85 * z / total) * rnd.uniform(0.85, 1.15)
        h = min(h, total - z)
        hs.append(h)
        z += h
    return hs
