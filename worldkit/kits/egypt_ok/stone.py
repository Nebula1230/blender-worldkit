"""Cut stone: dressed blocks with chipped corners and spalled edges, single blocks (cargo, a sledge's load),
stockpiles on log rollers with their tools, and pyramid courses laid as rings of individual blocks.

    o = block_obj("cargo", x0, x1, y0, y1, z0, z1, M_tura())      # a real cut stone filling those bounds
    block_piles(30, (x0, x1, y0, y1), seed=1)                       # a stone yard: rows of stacked piles, tools in the aisles
    plan = pile_plan(30, (x0, x1, y0, y1), dims, seed=1)            # the same layout, pure python (check_piles guards it)
    col = core_set()                                                # 24 block shapes + 6 with masons' marks
    courses_object("Pyramid", [(z, h), ...], backing_mat, half=115.0, full_h=146.6, partial=True)
    ob = hero_block("hero", (1.3, 1.0, 0.85), seed=2560)              # close-up block: dense mesh, chisel marks
    dress_to_slope(ob, 51.84)                                       # the same block set in a dressed casing face
    pyramids: worldkit.kits.egypt_ok.pyramid (one builder, any stage); courses_object below is legacy

Every block set is an instance collection in VSETS (built once per scene, seeded by name). Loose blocks (stockpiles,
cargo) wear yard_weathered() stone: grime where they meet the ground, dust on their tops, broken tone; sceneqa
check `stone_clean` (registered here) flags a block tagged wk_ground_contact whose material lacks it.
"""
import math
import random
from worldkit.modeling import tag as _tag_asset  # noqa: E402  (asset stage: live deepening)

try:                                                     # pile_plan / check_piles run without Blender
    import bmesh
    import bpy
    from mathutils import Vector

    from ._base import VSETS, add_box, link, log, rng
    from .materials import M_core, M_ruin, M_tura, marked
    from .proplib import _variant_collection, instancer, props, scatter_place
except ImportError:
    bpy = None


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
        from worldkit.prims import fill_holes
        fill_holes(bm)                               # the chip's cut face (holes_fill filled nothing in 4.5)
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


def yard_weathered(m, grime=0.28, grime_h=0.22, dust=0.38, dust_rgb=(0.80, 0.68, 0.52), tone=0.12, name=None):
    """Copy of a block material for stone lying in a yard or on the ground (preview: clean, flat white cubes): a
    darker band of grime and sand splash `grime_h` m up from the base (object z, origin at the bottom), sand dust
    settled on up-facing faces (world normal), a broken large-scale tone (+-`tone`) and a fine pitting bump.
    Multiplies/mixes the scan's own colour, so lookdev's palette still sets the class albedo. Tagged wk_weathered."""
    name = name or f"{m.name}_yard"
    mm = bpy.data.materials.get(name)
    if mm:
        return mm
    from .detail import G, _base_col, _bsdf
    mm = m.copy()
    mm.name = name
    g = G(mm.node_tree)
    b = _bsdf(mm)
    tc = g.N.new("ShaderNodeTexCoord")
    geo = g.N.new("ShaderNodeNewGeometry")
    sep = g.N.new("ShaderNodeSeparateXYZ")
    g.L.new(tc.outputs["Object"], sep.inputs["Vector"])
    wob = g.noise(tc.outputs["Object"], 3.0, 3.0)["Fac"]
    zz = g.m("ADD", sep.outputs["Z"], g.m("MULTIPLY", g.m("SUBTRACT", wob, 0.5), 0.12))
    low = g.m("SUBTRACT", 1.0, g.rng(zz, 0.0, grime_h, 0.0, 1.0))                # 1 at the base, 0 above grime_h
    c = g.mix(g.m("MULTIPLY", low, grime), _base_col(b), (0.42, 0.36, 0.29, 1.0), "MULTIPLY")
    nz = g.N.new("ShaderNodeSeparateXYZ")
    g.L.new(geo.outputs["Normal"], nz.inputs["Vector"])
    up = g.rng(nz.outputs["Z"], 0.55, 0.9, 0.0, 1.0)
    patchy = g.rng(g.noise(tc.outputs["Object"], 7.0, 4.0)["Fac"], 0.35, 0.65, 0.4, 1.0)
    c = g.mix(g.m("MULTIPLY", g.m("MULTIPLY", up, patchy), dust), c, (*dust_rgb, 1.0))
    t = g.rng(g.noise(tc.outputs["Object"], 0.8, 2.0)["Fac"], 0.3, 0.7, 1.0 - tone, 1.0 + tone)
    c = g.mix(1.0, c, g.comb(t, t, t), "MULTIPLY")
    g.L.new(c, b.inputs["Base Color"])
    pit = g.N.new("ShaderNodeBump")
    pit.inputs["Strength"].default_value = 0.25
    pit.inputs["Distance"].default_value = 0.004
    g.L.new(g.noise(tc.outputs["Object"], 38.0, 4.0)["Fac"], pit.inputs["Height"])
    old = b.inputs["Normal"].links[0].from_socket if b.inputs["Normal"].links else None
    if old is not None:
        g.L.new(old, pit.inputs["Normal"])
    g.L.new(pit.outputs["Normal"], b.inputs["Normal"])
    mm["wk_weathered"] = 1
    return mm


def small_set(white):
    """Six loose blocks (three sizes x 2), white Tura or core limestone, in yard_weathered() stone; core sets add
    two marked ones. Tagged wk_ground_contact (sceneqa stone_clean)."""
    key = "white_small" if white else "pile_small"
    if key in VSETS:
        return VSETS[key]
    mat = yard_weathered(M_tura() if white else M_core())
    rnd = rng(key)
    objs = [_block_object(key, L, D, H, rnd, mat) for (L, D, H) in SMALL for _ in range(2)]
    if not white:
        mk = yard_weathered(marked(M_core()))
        for i in (2, 4):
            o = bpy.data.objects.new(key + "_m", objs[i].data)
            o["dims"] = objs[i]["dims"]
            _override_mat(o, mk)
            objs.append(o)
    for o in objs:
        o["wk_ground_contact"] = 1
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
    return _tag_asset(o, "egypt_ok.block")


GEAR_KINDS = ("lever", "coil", "wedge", "basket", "jar", "tool", "pounder")


def pile_plan(n, region, dims, seed=0, depth=None, aisle=(2.2, 3.2), gap=(1.2, 2.6), joint=(0.03, 0.09),
              per_pile=(2, 3, 3, 4, 4, 5), stack=0.45, logs=0.3, log_h=0.26):
    """A stone yard, pure python: up to `n` piles laid in rows along the region's long axis (one heading for the
    yard, aisles between rows), each pile a row of blocks end to end (lengths from `dims`, the variants' (L, D, H)
    list), some with a second course over the joints (never a third: no columns), some on two log rollers.
    Returns dict(blocks=[(x, y, z, rx, ry, rz, sx, sy, sz, variant, layer, pile)], piles=[(cx, cy, heading, length,
    depth)], logs=[(x, y, heading, length)], gear=[(x, y, heading, scale, kind)])."""
    x0, x1, y0, y1 = region
    rnd = random.Random(seed + 900)
    D = depth or max(d[1] for d in dims)
    th = 0.0 if (x1 - x0) >= (y1 - y0) else math.pi / 2
    th += rnd.gauss(0.0, 0.03)
    c, s_ = math.cos(th), math.sin(th)
    cx0, cy0 = (x0 + x1) / 2, (y0 + y1) / 2
    half_u = abs((x1 - x0) / 2 * c) + abs((y1 - y0) / 2 * s_)       # the region in the yard's frame (u along rows)
    half_v = abs((x1 - x0) / 2 * s_) + abs((y1 - y0) / 2 * c)

    def world(u, v):
        return cx0 + c * u - s_ * v, cy0 + s_ * u + c * v

    def inside(u, v):
        x, y = world(u, v)
        return x0 <= x <= x1 and y0 <= y <= y1
    out = dict(blocks=[], piles=[], logs=[], gear=[])
    nv = len(dims)
    v = -half_v + D / 2 + 0.3
    while v < half_v - D / 2 and len(out["piles"]) < n:
        u = -half_u + rnd.uniform(0.3, 2.0)
        while len(out["piles"]) < n:
            k = rnd.choice(per_pile)
            vis = [rnd.randrange(nv) for _ in range(k)]
            js = [rnd.uniform(*joint) for _ in range(k - 1)]
            length = sum(dims[i][0] for i in vis) + sum(js)
            if u + length > half_u - 0.3:
                break
            ends = [(u, v - D / 2), (u + length, v - D / 2), (u, v + D / 2), (u + length, v + D / 2)]
            if rnd.random() < 0.12 or not all(inside(*e) for e in ends):     # a gap in the row, or off the region
                u += length + rnd.uniform(*gap)
                continue
            pi = len(out["piles"])
            on_logs = rnd.random() < logs
            z0 = log_h if on_logs else 0.0
            hp = th + rnd.gauss(0.0, 0.012)
            vv = v + rnd.uniform(-0.08, 0.08)
            a = u
            bottom = []
            for j, vi in enumerate(vis):
                L = dims[vi][0]
                bx, by = world(a + L / 2, vv)
                out["blocks"].append((bx, by, z0, rnd.gauss(0, 0.006), rnd.gauss(0, 0.006), hp + rnd.gauss(0, 0.015),
                                      1, 1, 1, vi, 0, pi))
                bottom.append((a, a + L, dims[vi][2]))
                a += L + (js[j] if j < k - 1 else 0.0)
            if k >= 2 and rnd.random() < stack:              # a second course, each block over a joint
                prev = -1e9                                          # end of the last upper block (no overlap)
                for j in range(k - 1):
                    (a0, a1, h0), (b0, b1, h1) = bottom[j], bottom[j + 1]
                    mid = ((a0 + a1) / 2 + (b0 + b1) / 2) / 2         # over the joint, between the two centres
                    room = 2 * min(mid - a0, b1 - mid, mid - prev - rnd.uniform(*joint))   # over the two below
                    fit = [i for i in range(nv) if b0 - a1 + 0.3 < dims[i][0] <= room]
                    if not fit or rnd.random() < 0.15:
                        continue
                    vi = rnd.choice(fit)
                    prev = mid + dims[vi][0] / 2
                    bx, by = world(mid, vv)
                    out["blocks"].append((bx, by, z0 + max(h0, h1) + 0.004, rnd.gauss(0, 0.006), rnd.gauss(0, 0.006),
                                          hp + rnd.gauss(0, 0.02), 1, 1, 1, vi, 1, pi))
            pcx, pcy = world(u + length / 2, vv)
            out["piles"].append((pcx, pcy, hp, length, D))
            if on_logs:
                for lv in (-0.3 * D, 0.3 * D):
                    lx, ly = world(u + length / 2, vv + lv)
                    out["logs"].append((lx, ly, hp, length + 0.6))
            for _ in range(rnd.choice((0, 1, 1, 2, 3))):     # tools in the aisle beside the pile, never on it
                gu = rnd.uniform(u, u + length)
                gv = vv + rnd.choice((-1, 1)) * (D / 2 + rnd.uniform(0.5, 1.1))
                gx, gy = world(gu, gv)
                out["gear"].append((gx, gy, rnd.uniform(0, 6.28), rnd.uniform(0.9, 1.25), rnd.choice(GEAR_KINDS)))
            u += length + rnd.uniform(*gap)
        v += D + rnd.uniform(*aisle)
    return out


def check_piles(plan, dims, tol=0.01):
    """Guard for pile_plan: {"overlaps": blocks of one course intersecting (yard frame), "columns": piles more than
    two courses high, "unsupported": upper blocks not over two lower ones, "pile_overlaps": piles intersecting}."""
    st = dict(overlaps=0, columns=0, unsupported=0, pile_overlaps=0)
    by = {}
    for b in plan["blocks"]:
        by.setdefault((b[11], b[10]), []).append(b)
    for (pi, layer), bs in by.items():
        th = plan["piles"][pi][2]
        c, s_ = math.cos(th), math.sin(th)
        iv = sorted(((b[0] * c + b[1] * s_) - dims[b[9]][0] / 2, (b[0] * c + b[1] * s_) + dims[b[9]][0] / 2) for b in bs)
        st["overlaps"] += sum(1 for p, q in zip(iv[:-1], iv[1:]) if q[0] < p[1] - tol)
        if layer >= 2:
            st["columns"] += 1
        if layer == 1:
            low = sorted(((b[0] * c + b[1] * s_) - dims[b[9]][0] / 2, (b[0] * c + b[1] * s_) + dims[b[9]][0] / 2)
                         for b in by.get((pi, 0), []))
            for a0, a1 in iv:
                under = [q for q in low if q[0] < a1 - tol and q[1] > a0 + tol]
                if len(under) < 2:
                    st["unsupported"] += 1
    ps = plan["piles"]
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            (ax, ay, th, La, Da), (bx, by_, _t, Lb, Db) = ps[i], ps[j]
            c, s_ = math.cos(th), math.sin(th)
            du, dv = (bx - ax) * c + (by_ - ay) * s_, -(bx - ax) * s_ + (by_ - ay) * c
            if abs(du) < (La + Lb) / 2 - tol and abs(dv) < (Da + Db) / 2 - tol:
                st["pile_overlaps"] += 1
    return st


def block_piles(n, region, seed=0, white=False):
    """A stone yard instead of a random scatter (preview: blocks strewn like an explosion, piles merging into
    columns): pile_plan's rows of piles, a second course over the joints, log rollers, tools in the aisles."""
    col = small_set(white)
    dims = [tuple(o["dims"]) for o in col.objects]
    _, K = props()
    plan = pile_plan(n, region, dims, seed=seed)
    rnd = random.Random(seed + 901)
    blocks = [b[:10] for b in plan["blocks"]]
    gear = [(x, y, 0.0, 0, 0, h, L / 2.0, 1, 1, K["log"][0]) for x, y, h, L in plan["logs"]]
    gear += [(x, y, 0.0, 0, 0, h, sc_, sc_, sc_, rnd.choice(K[kind])) for x, y, h, sc_, kind in plan["gear"] if K.get(kind)]
    scatter_place(f"piles{seed}", col, blocks)
    scatter_place(f"pilegear{seed}", VSETS["props"], gear)
    st = check_piles(plan, dims)
    log(f"block piles {seed}: {len(plan['piles'])} piles, {len(blocks)} blocks in rows; {st}")
    return plan


def stone_qa(scene=None):
    """sceneqa provider: a loose block resting on the ground (wk_ground_contact) in plain scan stone (no
    yard_weathered grime and dust: it reads as a clean white cube), as a scene object or in an instanced set."""
    sc = scene or bpy.context.scene
    seen, issues = set(), []

    def check(o, via):
        if o.name in seen or not o.get("wk_ground_contact") or o.type != "MESH":
            return
        seen.add(o.name)
        for sl in o.material_slots:
            if sl.material is not None and not sl.material.get("wk_weathered"):
                issues.append(dict(kind="stone_clean", object=via or o.name, frame=None, value=sl.material.name,
                                   hint="a loose block in plain scan stone: no ground grime or dust (stone.yard_weathered)"))
                return
    for o in sc.objects:
        check(o, None)
        if o.instance_type == "COLLECTION" and o.instance_collection is not None:
            for c in o.instance_collection.all_objects:
                check(c, o.name)
        for md in getattr(o, "modifiers", []):
            if md.type == "NODES" and md.node_group is not None:
                for nd in md.node_group.nodes:
                    coll = getattr(nd, "inputs", None) and nd.inputs.get("Collection")
                    cv = getattr(coll, "default_value", None) if coll is not None else None
                    if cv is not None:
                        for c in cv.all_objects:
                            check(c, o.name)
    return issues


if bpy is not None:
    try:
        from ... import sceneqa as _sceneqa
        _sceneqa.register(stone_qa)
    except Exception:                                    # noqa: BLE001
        pass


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
    return _tag_asset(ob, "egypt_ok.block")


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
