"""Large dressed-stone works of the Old Kingdom: a harbour quay, a long battered wall (an enclosure, the Wall of
the Crow), and fields of mastaba tombs. Every piece is laid in courses of stone, never a smooth box: what makes
them read as masonry at a distance is the course lines, the uneven weathered top, the waterline and the niches.

    from worldkit.kits.egypt_ok import masonry as MS
    MS.quay("quay", 310, 316, -70, 70, 0.0, 1.6, water="+x")          # facing courses, coping, paving, stairs, posts
    MS.battered_wall("crow_wall", (95, -172), (295, -172), gate=(120, 2.4, 7.0))
    MS.mastabas("mastabas", [(222, -45, 12, 24, 5.5), ...], facing="+x")

The layouts are pure functions (quay_layout, wall_segments, mastaba_courses: no Blender, tested in
tests/test_masonry_shores.py). Preview audit rows they close: AQBC-63 (a quay with a white plastic bevel rim:
slabs overhung the face in one bright stone), DEFG-29 (the Wall of the Crow as a flat grey slab with a ruler
top), HIJ-08 (mastabas as untextured sugar cubes in the paving material).
"""
import math
import random

try:                                                    # the layouts run without Blender
    import bmesh
    import bpy
except ImportError:                                     # pragma: no cover
    bmesh = bpy = None

WATER_SIDES = ("+x", "-x", "+y", "-y")


# ================================================================== pure layouts
def _to_world(water, x0, x1, y0, y1):
    """(u, v, heading) -> (x, y, heading) for a quay whose water side is `water`: u across (0 at the land edge,
    the face at the far end), v along the face."""
    if water == "+x":
        return lambda u, v, h: (x0 + u, v, h)
    if water == "-x":
        return lambda u, v, h: (x1 - u, v, math.pi - h)
    if water == "+y":
        return lambda u, v, h: (v, y0 + u, math.pi / 2 - h)
    if water == "-y":
        return lambda u, v, h: (v, y1 - u, h - math.pi / 2)
    raise ValueError(f"water side {water!r} not in {WATER_SIDES}")


def _uv_range(water, x0, x1, y0, y1):
    return (x1 - x0, y0, y1) if water in ("+x", "-x") else (y1 - y0, x0, x1)


def quay_layout(x0, x1, y0, y1, z0, z1, dims, water="+x", seed=31, course_h=0.72, coping=(1.0, 0.32),
                slab=(1.0, 1.1, 0.2)):
    """Instance points of a quay's stones: dict(wet=[...], face=[...], coping=[...], paving=[...]), each point
    (x, y, z, rx, ry, rz, sx, sy, sz, vi) with vi an index into `dims` [(L, D, H), ...] (blocks with their origin
    at the bottom centre, L along their local X). The face is laid in courses (the lowest one `wet`, at the
    waterline) flush with the water side; a coping course of long stones of uneven height and setback caps it;
    the paving never passes the coping (no slab overhangs the face as a rim). water: "+x", "-x", "+y", "-y"."""
    rnd = random.Random(seed)
    W, V0, V1 = _uv_range(water, x0, x1, y0, y1)
    put = _to_world(water, x0, x1, y0, y1)
    cd, ch_ = coping
    out = {"wet": [], "face": [], "coping": [], "paving": []}

    def add(kind, u, v, z, h, sx, sy, sz, vi):
        x, y, hh = put(u, v, h)
        out[kind].append((x, y, z, 0.0, 0.0, hh, sx, sy, sz, vi))
    top_face = z1 - ch_
    nc = max(1, int(round((top_face - z0) / course_h)))
    ch = (top_face - z0) / nc
    for c in range(nc):
        v = V0 + (0.55 if c % 2 else 0.0)
        while v < V1 - 0.3:
            vi = rnd.randrange(len(dims))
            L, D, H = dims[vi]
            sx = min(1.0, (V1 - v) / L)
            add("wet" if c == 0 else "face", W - D / 2, v + L * sx / 2, z0 + c * ch, math.pi / 2 + rnd.gauss(0, 0.008),
                sx, 1.0, ch / H, vi)
            v += L * sx + rnd.uniform(0.015, 0.03)
    v = V0                                                       # the coping: long stones, uneven, set back a little
    while v < V1 - 0.3:
        vi = rnd.randrange(len(dims))
        L, D, H = dims[vi]
        Lc = min(rnd.uniform(1.1, 1.7), V1 - v)
        back = rnd.uniform(0.0, 0.035)
        add("coping", W - cd / 2 - back, v + Lc / 2, top_face + rnd.uniform(-0.02, 0.02), math.pi / 2 + rnd.gauss(0, 0.012),
            Lc / L, cd / D, (ch_ + rnd.uniform(-0.03, 0.03)) / H, vi)
        v += Lc + rnd.uniform(0.012, 0.03)
    su, sv, st = slab                                            # paving: rows across, never past the coping
    end = W - cd - 0.02
    u = 0.1
    while u < end - 0.2:
        a = min(su, end - u)
        v = V0
        while v < V1 - 0.3:
            vi = rnd.randrange(len(dims))
            L, D, H = dims[vi]
            b = min(sv, V1 - v)
            add("paving", u + a / 2, v + b / 2, z1 - st, rnd.choice((0.0, math.pi)) + rnd.gauss(0, 0.01),
                (a - 0.02) / L, (b - 0.02) / D, st / H, vi)
            v += b + rnd.uniform(0.01, 0.03)
        u += a + rnd.uniform(0.01, 0.03)
    return out


def wall_segments(length, height, seed=0, seg=(6.0, 14.0), weather=(0.0, 0.9), gate=None):
    """A long wall cut into stretches of its own top height (weathered, or courses not yet laid): [(s0, s1, top)]
    along 0..length, the tops between height - weather[1] and height - weather[0]; gate=(s, width, ...) leaves the
    opening [s - width/2, s + width/2] out. Neighbouring stretches always differ (never a ruler-straight top)."""
    rnd = random.Random(seed)
    cuts = [(0.0, length)]
    if gate:
        g0, g1 = gate[0] - gate[1] / 2, gate[0] + gate[1] / 2
        cuts = [(0.0, g0), (g1, length)]
    out = []
    last = None
    for a, b in cuts:
        s = a
        while s < b - 1e-6:
            e = min(b, s + rnd.uniform(*seg))
            if b - e < seg[0] * 0.5:
                e = b
            top = height - rnd.uniform(*weather)
            if last is not None and abs(top - last) < 0.12:
                top = top - 0.25 if top - 0.25 >= height - weather[1] else top + 0.25
            out.append((s, e, top))
            last = top
            s = e
    return out


def mastaba_courses(h, course=0.62, batter=0.1):
    """The courses of a mastaba's battered body: [(z0, z1, inset0, inset1)], inset = how far the face has stepped
    in at that height (batter m per m of height, plus 3 cm at each course: visible course lines)."""
    n = max(3, int(round(h / course)))
    ch = h / n
    out = []
    for k in range(n):
        z0, z1 = k * ch, (k + 1) * ch
        out.append((z0, z1, z0 * batter + 0.03 * k, z1 * batter + 0.03 * k))
    return out


# ================================================================== materials
def M_quay(wet=False):
    """Harbour masonry: weathered buff limestone; wet=True: the waterline course, darker and glossier."""
    from .materials import _mat
    if wet:
        return _mat("quay_wet", "sandstone_cracks", 2.2, (0.50, 0.43, 0.33), 0.7, 0.7, rough_add=-0.25, per_instance=True, sat=0.5)
    return _mat("quay_masonry", "sandstone_cracks", 2.2, (0.86, 0.77, 0.63), 0.65, 0.95, per_instance=True, sat=0.5)


def M_wall():
    """Big local-limestone blocks for long walls: the block pattern reads at distance."""
    from .materials import _mat
    return _mat("crow_stone", "large_sandstone_blocks", 4.5, (0.95, 0.87, 0.72), 0.6, 1.1, sat=0.6)


def M_mastaba():
    """Mastaba masonry: buff limestone laid in courses (not the white paving: no sugar cubes)."""
    from .materials import _mat
    return _mat("mastaba_stone", "large_sandstone_blocks", 3.2, (0.93, 0.86, 0.74), 0.6, 1.05, sat=0.55)


def _niche_mat():
    from ._base import mat_basic
    return mat_basic("niche_shadow", (0.075, 0.062, 0.05), 0.95)


# ================================================================== builders
def _quay_set(key, wet):
    from ._base import VSETS, rng
    from .proplib import _variant_collection
    from .stone import SMALL, _block_object
    if key in VSETS:
        return VSETS[key]
    rnd = rng(key)
    mat = M_quay(wet)
    VSETS[key] = _variant_collection(key, [_block_object(key, L, D, H, rnd, mat) for (L, D, H) in SMALL for _ in range(2)])
    return VSETS[key]


def quay(name, x0, x1, y0, y1, z0, z1, water="+x", seed=31, stairs=3, posts=True, cargo=70):
    """A stone harbour quay over the rectangle, its face on the `water` side: a rubble core, facing courses (the
    waterline course wet and dark), a coping of long uneven stones, paving, stairs down into the water, mooring
    posts and cargo. Returns the core object (everything else is parented to it)."""
    from ._base import FOOTPRINTS, add_box, mesh_obj
    from .proplib import camp_points, instancer, props
    from .stone import SMALL
    rnd = random.Random(seed)
    dims = [d for d in SMALL for _ in range(2)]
    lay = quay_layout(x0, x1, y0, y1, z0, z1, dims, water=water, seed=seed)
    W, V0, V1 = _uv_range(water, x0, x1, y0, y1)
    put = _to_world(water, x0, x1, y0, y1)

    def box_uv(bm, u0, u1, v0, v1, za, zb):
        (ax, ay, _), (bx, by, _) = put(u0, v0, 0.0), put(u1, v1, 0.0)
        add_box(bm, min(ax, bx), max(ax, bx), min(ay, by), max(ay, by), za, zb)
    bm = bmesh.new()
    box_uv(bm, 0.0, W - 0.9, V0, V1, z0, z1 - 0.2)
    core = mesh_obj(name, bm, M_quay())
    core["detailed"] = 1
    instancer(name + "_wetline", _quay_set("quay_wet", True), lay["wet"], parent=core)
    instancer(name + "_stone", _quay_set("quay_dry", False), lay["face"] + lay["coping"] + lay["paving"], parent=core)
    bm = bmesh.new()                                             # stairs down into the water
    for i in range(stairs):
        vc = V0 + (V1 - V0) * (i + 0.5) / stairs + rnd.uniform(-4, 4)
        for k in range(6):
            zt = z1 - k * (z1 - z0 + 0.6) / 6
            box_uv(bm, W, W + 0.45 * (k + 1), vc - 1.6, vc + 1.6, z0 - 0.8, zt)
    if stairs:
        mesh_obj(name + "_steps", bm, M_quay()).parent = core
    else:
        bm.free()
    gear = []
    col, K = props() if (posts or cargo) else (None, {})
    if posts and "post" in K:                                    # mooring posts along the face
        v = V0 + 3
        while v < V1 - 2:
            x, y, _ = put(W - 1.4, v, 0.0)
            gear.append((x, y, z1 - 0.5, 0, 0, rnd.uniform(0, 6.28), 1.1, 1.1, 0.8, rnd.choice(K["post"])))
            v += rnd.uniform(6.5, 9.0)
    if cargo:
        (ax, ay, _), (bx, by, _) = put(0.5, V0 + 2, 0.0), put(W - 1.6, V1 - 2, 0.0)
        gear += camp_points((min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)), cargo, rnd, z=z1)
    if gear:
        instancer(name + "_gear", col, gear, parent=core)
    FOOTPRINTS.append((x0, x1, y0, y1))
    return core


def _slab_x(bm, s0, s1, hw0, hw1, z0, z1, dy=0.0):
    """A wall slice along X from s0 to s1: trapezoid section, half width hw0 at z0 and hw1 at z1, centred on dy."""
    vs = [bm.verts.new((s, dy + sy * hw, z)) for s in (s0, s1) for (sy, hw, z) in ((-1, hw0, z0), (1, hw0, z0), (1, hw1, z1), (-1, hw1, z1))]
    for f in ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        bm.faces.new([vs[i] for i in f])


def battered_wall(name, a, b, height=9.8, base=10.0, top=6.4, gate=None, seed=0, course=1.1, mat=None, rubble=True):
    """A long battered wall of big blocks from a=(x, y) to b: `base` m thick at the foot, `top` at full height,
    laid in courses (a 4 cm step at each), cut into stretches of uneven weathered height (wall_segments) that
    wander a little off the line; gate=(distance from a, width, clear height) leaves a roofed gateway. Rubble and
    sand heaps soften its foot. Returns the wall object."""
    from ._base import FOOTPRINTS, add_box, mesh_obj
    ax, ay = a
    bx, by = b
    Ls = math.hypot(bx - ax, by - ay)
    rnd = random.Random(seed)
    bm = bmesh.new()
    for s0, s1, h in wall_segments(Ls, height, seed=seed, gate=gate):
        dy = rnd.uniform(-0.12, 0.12)
        n = max(1, int(round(h / course)))
        for k in range(n):
            z0, z1 = h * k / n, h * (k + 1) / n
            hw0 = (base + (top - base) * z0 / height) / 2 - 0.04 * (k > 0)
            hw1 = (base + (top - base) * z1 / height) / 2
            _slab_x(bm, s0 + 0.03, s1 - 0.03, hw0, hw1, z0, z1, dy)
    if gate:
        g, gw, gh = gate[0], gate[1], gate[2] if len(gate) > 2 else 0.7 * height
        add_box(bm, g - gw / 2 - 0.1, g + gw / 2 + 0.1, -top / 2 - 0.6, top / 2 + 0.6, gh, height)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    o = mesh_obj(name, bm, mat or M_wall())
    o.location = (ax, ay, 0.0)
    o.rotation_euler = (0.0, 0.0, math.atan2(by - ay, bx - ax))
    o["detailed"] = 1
    if rubble:
        from .proplib import instancer, props
        col, K = props()
        kinds = K.get("heap", [])
        if kinds:
            pts = []
            s = rnd.uniform(2, 6)
            while s < Ls - 2:
                side = rnd.choice((-1, 1))
                k_ = rnd.uniform(1.6, 3.2)
                pts.append((s, side * (base / 2 + rnd.uniform(0.3, 1.2)), -0.15, 0, 0, rnd.uniform(0, 6.28), k_, k_ * 0.8, k_ * 0.6,
                            rnd.choice(kinds)))
                s += rnd.uniform(5, 13)
            instancer(name + "_foot", col, pts, parent=o)
    c, s_ = math.cos(o.rotation_euler.z), math.sin(o.rotation_euler.z)
    xs = [ax, bx, ax - s_ * base, bx + s_ * base]
    ys = [ay, by, ay + c * base, by - c * base]
    FOOTPRINTS.append((min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1))
    return o


def mastabas(name, sites, facing="+x", course=0.62, batter=0.1, niches=2, chapel=True):
    """A field of mastaba tombs as one mesh: each site (cx, cy, w, d, h) a battered body laid in courses with a
    chamfered top, `niches` false-door niches on the `facing` side (dark recess in a stone frame: the southern one
    the main offering place) and, with chapel=True, an offering chapel against the southern niche.
    facing: "+x" (east, as at Giza) or "-x". Returns the object."""
    from ._base import FOOTPRINTS, add_box, mesh_obj
    if facing not in ("+x", "-x"):
        raise ValueError(f"mastabas: facing {facing!r} not in ('+x', '-x')")
    sg = 1.0 if facing == "+x" else -1.0
    bm = bmesh.new()
    niche_faces = []

    def frustum(x0, x1, y0, y1, z0, z1, i0, i1):
        vs = [bm.verts.new(p) for p in ((x0 + i0, y0 + i0, z0), (x1 - i0, y0 + i0, z0), (x1 - i0, y1 - i0, z0), (x0 + i0, y1 - i0, z0),
                                        (x0 + i1, y0 + i1, z1), (x1 - i1, y0 + i1, z1), (x1 - i1, y1 - i1, z1), (x0 + i1, y1 - i1, z1))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            bm.faces.new([vs[i] for i in f])

    def slanted(xa, xb, y0, y1, z0, z1, lean, proud):
        """A thin panel on the battered face (its outer face follows the batter), `proud` m out of it."""
        f0 = len(bm.faces)
        vs = [bm.verts.new(p) for p in ((xa, y0, z0), (xb + sg * proud, y0, z0), (xb + sg * proud, y1, z0), (xa, y1, z0),
                                        (xa - sg * lean, y0, z1), (xb + sg * (proud - lean), y0, z1), (xb + sg * (proud - lean), y1, z1),
                                        (xa - sg * lean, y1, z1))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            bm.faces.new([vs[i] for i in f])
        return list(range(f0, len(bm.faces)))
    for (cx, cy, w, d, h) in sites:
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
        cs = mastaba_courses(h, course, batter)
        for (z0, z1, i0, i1) in cs:
            frustum(x0, x1, y0, y1, z0, z1, i0, i1)
        it = cs[-1][3]
        frustum(x0, x1, y0, y1, h, h + 0.18, it + 0.05, it + 0.32)           # chamfered top
        face_x = x1 if sg > 0 else x0
        zt = 0.72 * h
        spots = [y0 + d * (0.18 + 0.64 * k / max(1, niches - 1)) for k in range(niches)] if niches > 1 else [cy]
        zc = next(c for c in cs if c[1] >= zt + 0.3 - 1e-6)
        lean = zc[2] + (zc[3] - zc[2]) * (zt + 0.3 - zc[0]) / (zc[1] - zc[0])      # the face's step-in at the frame top
        for k, yn in enumerate(spots):
            nw = 1.1 if k == 0 else 0.8                                      # the southern niche is the main one
            xa = face_x - sg * 0.3                                           # (both panels start inside the body)
            slanted(xa, face_x, yn - nw / 2 - 0.35, yn + nw / 2 + 0.35, 0.0, zt + 0.3, lean, 0.2)     # stone frame
            niche_faces += slanted(xa, face_x, yn - nw / 2, yn + nw / 2, 0.05, zt, lean * zt / (zt + 0.3), 0.08)  # recess
        if chapel:
            yc = spots[0]
            cx0 = face_x + sg * 0.15
            cx1 = face_x + sg * 3.2
            lo, hi = sorted((cx0, cx1))
            ch = min(3.0, 0.55 * h)
            add_box(bm, lo, hi, yc - 1.9, yc - 1.5, 0, ch)                   # side walls
            add_box(bm, lo, hi, yc + 1.5, yc + 1.9, 0, ch)
            far = (hi - 0.4, hi) if sg > 0 else (lo, lo + 0.4)
            add_box(bm, far[0], far[1], yc - 1.5, yc - 0.45, 0, ch)          # front wall with a door
            add_box(bm, far[0], far[1], yc + 0.45, yc + 1.5, 0, ch)
            add_box(bm, far[0], far[1], yc - 0.45, yc + 0.45, 2.0, ch)
            add_box(bm, lo - 0.1, hi + 0.1, yc - 2.0, yc + 2.0, ch, ch + 0.28)   # roof slab
        FOOTPRINTS.append((x0 - 1 - 4 * (sg < 0), x1 + 1 + 4 * (sg > 0), y0 - 1, y1 + 1))
    bm.faces.ensure_lookup_table()
    for i in niche_faces:
        bm.faces[i].material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    o = mesh_obj(name, bm, M_mastaba())
    o.data.materials.append(_niche_mat())
    o["detailed"] = 1
    return o
