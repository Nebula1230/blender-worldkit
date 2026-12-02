"""One pyramid, any construction stage: the same monument (same course table, same blocks, same materials) for every
shot of a video, from the first courses to the finished white casing and today's stepped ruin.

    from worldkit.kits.egypt_ok import pyramid as PY
    KHUFU = PY.Spec(base=230.33, apex=146.6, today=138.5, seed=2560, pins=[(123.1, 0.85)])   # once per video
    PY.build("pyramid", KHUFU, PY.Stage(reached=95.0, ramp=True))                 # under construction
    PY.build("pyramid", KHUFU, PY.Stage(reached=146.6, dressed_from=0.0))         # finished, polished casing
    PY.build("pyramid", KHUFU, PY.Stage.today_of(KHUFU), near=[cam_pos], near_dist=180.0)   # today's ruin
    loc, rz = PY.slot_place(KHUFU, PY.Slot("-Y", 3.0, 123.5))                    # where a hero block sits

Model (generic: any square pyramid, any setting):
  - Spec: base side, apex height (slope = atan(apex / half base); Khufu 51.84 deg), a seeded course table shared
    by every stage (thick courses low, thin high, irregular), `pins`: courses forced to (z0, h) (a hero block's
    course), the height of today's ruin and the capstone height.
  - Stage: `reached` (top of the laid courses), `ring` ("casing": the outer ring of each course is fine white
    casing stone, laid with the course and still undressed = stepped; "core": local stone), `dressed_from` (z
    above which the faces are dressed smooth and polished; dressing runs from the top down; None = not started),
    `capstone`, `partial` (the top course still being laid), `ramp` (True or ramp() kwargs), `today` (casing
    gone, weathered core blocks, missing stones, top courses gone).
  - Blocks: every course is a ring of instanced cut blocks whose height is the course's height (shapes in 8
    height classes, scaled < 8 %), lengths spread evenly along the side (no slivers, no overlaps, no tilt);
    the top course is laid as a platform; a backing core is set back behind the ring, with skins right behind
    the ring so every joint shows mortar JOINT_BACK deep (course_backing: no slot down to the core renders black).
  - Today's ruin: arrises eroded back 0.6-4 m, ragged course to course and broken at the summit edge
    (corner_erosion; the core is chamfered behind), missing stones in patches (missing_chance), each hole with a
    stone face RUIN_RECESS behind it or a stone pushed in.
  - Capstone: a complete stage gets the pyramidion as its own stone (Spec(pyramidion=None|"electrum"|"granite")).
  - Ramp (ramp(), RampPlan): the fill and walls run `sink` m under the ground past the foot, a spoil skirt covers
    the foot, the wall crest tapers to the fill at the top, rope posts stand in irregular rows short of the top,
    sleepers are hewn beams in pieces, all in weathered grey-brown timber. timelapse(chunks, t0, t1, ramp) grows
    the courses at an even rate in metres and keys the ramp to the laid top at every step (ramp_frame).
  - LOD: courses farther than `near_dist` from every `near` point (cameras, the hero) are one stepped mesh with
    a shader of the same blocks (per-block tone and texture window, joints): far views stay cheap and free of
    moire. near=None: all far (aerials); near="all": all blocks.
  - Materials: the kit's (materials.M_tura / M_core / M_ruin, detail.casing), narrowed per-block tone, named so
    worldkit.lookdev's palette rules (palette.py) calibrate them like every other stone of the video.
  - Every object is tagged wk_builder="egypt_ok.pyramid" and wk_monument=<spec name>; qa(scene) checks the
    scene for pyramids built some other way, mixed materials, slivers, overlaps and tilted blocks; parts_qa: a ramp
    above the laid courses at any frame, a bare ramp foot, saturated ramp timber, a finished pyramid without its
    pyramidion.
Pure layout functions (course_table, ring_layout, fill_layout, slot_place) need no Blender (tests/test_pyramid.py).
"""
import math
import random
import zlib

BUILDER = "egypt_ok.pyramid"
HCLS = (0.55, 0.64, 0.74, 0.85, 0.97, 1.10, 1.25, 1.42)     # block height classes (Giza courses 0.55-1.42 m)
LCLS = (1.0, 1.3, 1.65, 2.05)                                # block lengths
DEPTH = 1.35                                                 # ring depth (casing / outer core blocks)
JOINT = 0.02
JOINT_BACK = 0.025                                           # depth of the backing behind a joint (mortar line, no slot)
RUIN_RECESS = 0.6                                            # today: the stone face behind a missing block (a cavity)
SIDES = (((0, -1), 0.0, "-Y"), ((1, 0), math.pi / 2, "+X"), ((0, 1), math.pi, "+Y"), ((-1, 0), -math.pi / 2, "-X"))


# ================================================================== spec, stage (pure python)
class Spec:
    """A pyramid's fixed design. `name` tags its objects (wk_monument)."""

    def __init__(self, base=230.33, apex=146.6, today=None, seed=0, pins=(), capstone=1.5, name="pyramid",
                 bottom=1.42, top=0.55, irregular=0.13, falloff=4.0, today_inset=1.2, pyramidion=None):
        self.base, self.apex, self.today_h, self.seed = float(base), float(apex), today, int(seed)
        self.pyramidion = pyramidion                    # capstone finish: None = the casing stone, "electrum", "granite"
        self.pins = tuple(sorted((float(a), float(b)) for a, b in pins))
        self.capstone, self.name = float(capstone), name
        self.bottom, self.top, self.irregular, self.today_inset = bottom, top, irregular, today_inset
        self.falloff = falloff
        self._table = None

    @property
    def half(self):
        return self.base / 2

    @property
    def slope_deg(self):
        return math.degrees(math.atan(self.apex / self.half))

    def w(self, z):
        """Half-width of the ideal (casing) plane at height z."""
        return self.half * (1 - z / self.apex)

    def courses(self):
        if self._table is None:
            self._table = course_table(self.apex - self.capstone, self.seed, self.pins, self.bottom, self.top, self.irregular,
                                       falloff=self.falloff)
        return self._table

    def course_at(self, z):
        for i, (z0, h) in enumerate(self.courses()):
            if z0 <= z < z0 + h:
                return i, z0, h
        z0, h = self.courses()[-1]
        return len(self.courses()) - 1, z0, h

    def ruin_top(self):
        """Height of today's ruin (its weathered top)."""
        return self.today_h or self.apex - 8.0

    def key(self):
        return dict(base=self.base, apex=self.apex, seed=self.seed, pins=self.pins, capstone=self.capstone,
                    pyramidion=self.pyramidion)


class Stage:
    def __init__(self, reached=None, ring="casing", dressed_from=None, capstone=False, partial=True, ramp=None,
                 today=False, missing=0.04):
        self.reached, self.ring, self.dressed_from = reached, ring, dressed_from
        self.capstone, self.partial, self.ramp, self.today, self.missing = capstone, partial, ramp, today, missing

    @classmethod
    def complete(cls):
        return cls(reached=None, dressed_from=0.0, capstone=True, partial=False)

    @classmethod
    def today_of(cls, spec):
        return cls(reached=spec.today_h or spec.apex - 8.0, ring="core", today=True, partial=False)



def course_table(total, seed=0, pins=(), bottom=1.42, top=0.55, irregular=0.13, min_h=0.42, falloff=4.0):
    """[(z0, h)] from 0 to `total`: heights fall fast from `bottom` to `top` ((1 - z/total)^falloff: Khufu's
    ~1.4 m base courses, ~0.7 m average, ~200 courses), irregular, deterministic from `seed`;
    each pin (z0, h) becomes a course exactly (the course before it is stretched or shortened to meet it)."""
    rnd = random.Random(seed * 7919 + 17)
    out, z = [], 0.0
    pins = list(pins)
    while z < total - 1e-6:
        if pins and z >= pins[0][0] - 1e-6:
            pz, ph = pins.pop(0)
            out.append((z, ph + (pz - z)))
            z += ph + (pz - z)
            continue
        h = (top + (bottom - top) * (1 - z / total) ** falloff) * (1 + rnd.uniform(-irregular, irregular))
        if pins and z + h > pins[0][0] - min_h:             # meet the pin exactly
            h = pins[0][0] - z
            if h < min_h and out:
                pz0, ph0 = out.pop()
                z, h = pz0, ph0 + h
        if total - (z + h) < min_h:                         # no thin last course
            h = total - z
        out.append((z, h))
        z += h
    return out


# ================================================================== weathering of today's ruin (pure python)
def _h01(*a):
    """Deterministic hash of numbers -> [0, 1)."""
    return zlib.crc32(repr(tuple(round(float(v), 4) for v in a)).encode()) / 4294967296.0


def _sm(t):
    return t * t * (3 - 2 * t)


def vnoise(x, y=0.0, *key):
    """Smooth value noise in [0, 1) over (x, y), one field per `key` (deterministic, no Blender)."""
    i, j = math.floor(x), math.floor(y)
    fx, fy = _sm(x - i), _sm(y - j)
    a, b = _h01(i, j, *key), _h01(i + 1, j, *key)
    c, d = _h01(i, j + 1, *key), _h01(i + 1, j + 1, *key)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))              # corner k: (sign x, sign y)


def corner_of(side, along):
    """The corner (index in CORNERS) at the `along` end of ring side `side` (SIDES order)."""
    return {(0, 1): 1, (0, -1): 0, (1, 1): 2, (1, -1): 1, (2, 1): 3, (2, -1): 2, (3, 1): 0, (3, -1): 3}[(side, 1 if along >= 0 else -1)]


def corner_erosion(spec, z, corner):
    """Today's ruin: how far (m, along both faces) the arris at `corner` has lost its blocks at height z: 0.6-4 m,
    ragged from course to course (value noise over z, its own field per corner), much more near the ruin's top
    (the summit edge is broken back). Ruler-straight arrises read as a new proxy, not a 4,500-year-old core."""
    n = 0.65 * vnoise(z / 2.6, 0.0, spec.seed, corner, 1) + 0.35 * vnoise(z / 0.8, 0.0, spec.seed, corner, 2)
    near_top = max(0.0, 1.0 - (spec.ruin_top() - z) / 8.0)
    return 0.6 + 3.4 * n + 4.5 * near_top


def missing_chance(spec, side, along, z, base):
    """Share of today's ring blocks gone at (side, along, z): in patches (value noise along the face and up the
    courses, not a uniform sprinkle that reads as a regular scatter of dead pixels), more in the top courses."""
    n = vnoise(along / 7.0 + 53.0 * side, z / 3.5, spec.seed, 7)
    p = base * (0.2 + 4.0 * max(0.0, n - 0.5) / 0.5)
    p += 0.3 * max(0.0, 1.0 - (spec.ruin_top() - z) / 5.0)
    return min(0.8, p)


def course_backing(spec, i, w, wc, today=False, slots=(), notch=None, zh=None, recess=None):
    """What stands behind course i's ring (half-width w; inner core half-width wc): the inner core's corner
    cuts (today: eroded arrises, legs in m along its edges) and the backing skins right behind the ring
    [(side, a0, a1)] (along ranges, outer face `recess` m behind the ring's face): every joint between laid
    blocks shows mortar JOINT_BACK deep and every missing ruin block a stone face RUIN_RECESS deep, never a
    1.35 m slot that renders black. A hero slot's place and a notch are left open (the socket stays a socket).
    Pure python (tests/test_pyramid.py)."""
    z, h = zh or spec.courses()[i]
    recess = recess if recess is not None else (RUIN_RECESS if today else JOINT_BACK)
    ero = [corner_erosion(spec, z, k) if today else 0.0 for k in range(4)]
    cuts = [max(0.0, e - (w - wc)) for e in ero]
    wo = w - recess
    skins = []
    if wo <= wc + 0.02:
        return dict(cuts=cuts, skins=skins, recess=recess, erosion=ero, outer=wo)
    for s, (_n, _rz, face) in enumerate(SIDES):
        lim = wo if s in (0, 2) else wc
        a0, a1 = -lim, lim
        if today:                                        # the eroded arris: no skin there (the core is cut back)
            a0 = max(a0, -(w - ero[corner_of(s, -1.0)]))
            a1 = min(a1, w - ero[corner_of(s, 1.0)])
        holes = []
        for sl in slots:
            if sl.face == face and sl.z0 is not None and abs(sl.z0 - z) < 0.05:
                holes.append((sl.along - sl.size[0] / 2 - JOINT / 2, sl.along + sl.size[0] / 2 + JOINT / 2))
        if notch and s == 2 and z + h > notch[3] and z < notch[4]:
            holes.append((-notch[1] - 0.6, -notch[0] + 0.6))   # side +Y runs along -x
        spans = [(a0, a1)]
        for ha, hb in sorted(holes):
            nxt = []
            for sa, sb in spans:
                if hb <= sa or ha >= sb:
                    nxt.append((sa, sb))
                    continue
                if ha > sa:
                    nxt.append((sa, ha))
                if hb < sb:
                    nxt.append((hb, sb))
            spans = nxt
        skins += [(s, sa, sb) for sa, sb in spans if sb - sa > 0.05]
    return dict(cuts=cuts, skins=skins, recess=recess, erosion=ero, outer=wo)


def chamfer_rect(x0, x1, y0, y1, cuts=(0.0, 0.0, 0.0, 0.0)):
    """A rectangle (CCW from above) with corner k (CORNERS order) cut by a chamfer of leg cuts[k] m."""
    P = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    lim = 0.5 * min(x1 - x0, y1 - y0) - 0.05
    out = []
    for k in range(4):
        c = min(max(0.0, cuts[k]), max(0.0, lim))
        if c < 1e-3:
            out.append(P[k])
            continue
        (px, py), (ax, ay), (bx, by) = P[k], P[k - 1], P[(k + 1) % 4]
        li, lo = math.hypot(px - ax, py - ay), math.hypot(bx - px, by - py)
        out.append((px - (px - ax) / li * c, py - (py - ay) / li * c))
        out.append((px + (bx - px) / lo * c, py + (by - py) / lo * c))
    return out


def ring_layout(spec, i, inset=0.0, rnd=None, today=False, slots=(), notch=None, missing=0.04, zh=None):
    """The outer ring of course i: [(side, cx, cy, z, rz, L, D, H, setback)] in the pyramid's frame. Lengths are
    spread evenly over each side (nominal ~1.2 + 0.6 h m, +-12 %), so no block is shorter than 0.8 x nominal."""
    rnd = rnd or random.Random(spec.seed * 1000 + i)
    z, h = zh or spec.courses()[i]
    w = spec.w(z + h) - inset
    if w < 2 * DEPTH + 0.5:
        return []
    nom = 1.2 + 0.6 * h
    out = []
    for s, ((nx, ny), rz, face) in enumerate(SIDES):
        tx, ty = -ny, nx
        t0, t1 = (-w, w) if s in (0, 2) else (-w + DEPTH, w - DEPTH)
        here = [sl for sl in slots if sl.face == face and sl.z0 is not None and abs(sl.z0 - z) < 0.05]
        spans, a = [], t0
        for sl in sorted(here, key=lambda q: q.along):          # a hero's place: the ring is laid around it
            spans.append((a, sl.along - sl.size[0] / 2 - JOINT / 2))
            a = sl.along + sl.size[0] / 2 + JOINT / 2
            df = DEPTH - sl.size[1] - JOINT                     # and a backer behind it (no hole seen from above)
            if df > 0.1:
                d = w - sl.size[1] - JOINT - df / 2
                out.append((s, nx * d + tx * sl.along, ny * d + ty * sl.along, z, rz, sl.size[0], df, h, 0.0))
        spans.append((a, t1))
        for sa, sb_ in spans:
            span = sb_ - sa
            if span < 0.3:
                continue
            n = max(1, round(span / (nom + JOINT)))
            ls = [1 + rnd.uniform(-0.12, 0.12) for _ in range(n)]
            k = (span - n * JOINT) / sum(ls)
            t = sa + JOINT / 2
            for li in ls:
                L = li * k
                c = t + L / 2
                t += L + JOINT
                sunk = 0.0
                if today:
                    if abs(c) + L / 2 > w - corner_erosion(spec, z, corner_of(s, c)):
                        continue                                # the eroded arris (course_backing cuts the core)
                    if rnd.random() < missing_chance(spec, s, c, z, missing):
                        if rnd.random() < 0.45:
                            continue                            # a missing stone: the core RUIN_RECESS behind it
                        sunk = rnd.uniform(0.22, 0.5)           # a stone pushed in / the packing block behind
                if notch and s == 2 and z + h > notch[3] and z < notch[4] and notch[0] - 0.6 < -c < notch[1] + 0.6:
                    continue                                    # (side +Y runs along -x)
                sb = (sunk or min(0.12, abs(rnd.gauss(0.0, 0.04)))) if today else min(0.012, abs(rnd.gauss(0.0, 0.004)))
                d = w - DEPTH / 2 - sb
                out.append((s, nx * d + tx * c, ny * d + ty * c, z, rz, L, DEPTH, h, sb))
    return out


def fill_layout(spec, i, inset=0.0, rnd=None, partial=False, keep=1.0, zh=None):
    """The top course laid as a platform inside its ring: rows of blocks (row depth DEPTH, the last row fitted),
    lengths spread evenly per row. partial: the north half is still being laid."""
    rnd = rnd or random.Random(spec.seed * 1000 + i + 500)
    z, h = zh or spec.courses()[i]
    w = spec.w(z + h) - inset
    wi = w - DEPTH - JOINT if w >= 2 * DEPTH + 0.5 else w
    if wi < 0.4:
        return []
    nom = 1.2 + 0.6 * h
    rows = max(1, round(2 * wi / (DEPTH + JOINT)))
    if (2 * wi - rows * JOINT) / rows > 1.3 * DEPTH:
        rows += 1
    dy = (2 * wi - rows * JOINT) / rows
    out = []
    for r in range(rows):
        y = -wi + JOINT / 2 + r * (dy + JOINT) + dy / 2
        n = max(1, round(2 * wi / (nom + JOINT)))
        ls = [1 + rnd.uniform(-0.12, 0.12) for _ in range(n)]
        k = (2 * wi - n * JOINT) / sum(ls)
        x = -wi + JOINT / 2
        for li in ls:
            L = li * k
            c = x + L / 2
            x += L + JOINT
            kp = keep * ((0.45 if y > 0.25 * wi else 0.93) if partial and wi > 30 else 1.0)
            if rnd.random() < kp:
                out.append((-1, c, y, z, rnd.choice((0.0, math.pi)), L, dy, h, 0.0))
    return out


class Slot:
    """A hero block's place in the casing: face (-Y, +X, +Y, -X), offset along the face (m), a height inside
    its course and its size (L along the face, D deep, H = the course height when pinned)."""

    def __init__(self, face="-Y", along=0.0, z=0.0, size=(1.3, 1.0, 0.85)):
        self.face, self.along, self.z, self.size = face, float(along), float(z), tuple(size)
        self.z0 = None

    def resolve(self, spec):
        _, z0, _ = spec.course_at(self.z)
        self.z0 = z0
        return self


def slot_place(spec, slot, inset=0.0):
    """(location (x, y, z) of the block's bottom centre, rz) for a block in `slot`, its local -Y face out, its
    outer top edge on the ideal plane (where the ring blocks of that course stand)."""
    slot.resolve(spec)
    _, z0, h = spec.course_at(slot.z)
    (nx, ny), rz, _ = next(sd for sd in SIDES if sd[2] == slot.face)
    tx, ty = -ny, nx
    d = spec.w(z0 + h) - inset - slot.size[1] / 2
    return (nx * d + tx * slot.along, ny * d + ty * slot.along, z0), rz


def check_layout(blocks, tol=0.004):
    """Numbers for tests and qa: slivers (L < 0.6 m), overlaps between neighbours on one side, size range."""
    by = {}
    for b in blocks:
        by.setdefault((b[0], round(b[3], 3)), []).append(b)
    overlaps = 0
    for (s, _), bs in by.items():
        if s < 0:
            continue
        key = (lambda b: b[1]) if s in (0, 2) else (lambda b: b[2])
        bs = sorted(bs, key=key)
        for a, b in zip(bs[:-1], bs[1:]):
            if key(b) - key(a) < (a[5] + b[5]) / 2 - tol:
                overlaps += 1
    Ls = [b[5] for b in blocks]
    return dict(n=len(blocks), slivers=sum(1 for L in Ls if L < 0.6), overlaps=overlaps,
                L=(min(Ls), max(Ls)) if Ls else (0, 0))


def laid_top(spec, reached):
    """Top of the laid courses at `reached` (None = all): the course being laid ends exactly at `reached` when at
    least 0.45 m of it is laid, else the course below is the top."""
    table = spec.courses()
    full = table[-1][0] + table[-1][1]
    top_z = min(reached, full) if reached is not None else full
    for z, h in table:
        if z + 0.45 <= top_z < z + h - 1e-3:
            return top_z
    idx = [z + h for z, h in table if z + h <= top_z + 1e-3]
    return idx[-1] if idx else 0.0


def parts(spec, stage):
    """The parts build() makes for `stage` (pure): courses, casing (dressed faces), capstone (the pyramidion, on a
    complete pyramid whose stage sets capstone), ramp. qa: a finished pyramid without its pyramidion is flagged."""
    table = spec.courses()
    full = table[-1][0] + table[-1][1]
    top = laid_top(spec, stage.reached)
    out = ["courses"]
    if stage.dressed_from is not None and top > stage.dressed_from:
        out.append("casing")
    if stage.capstone and top >= full - 1e-3:
        out.append("capstone")
    if stage.ramp:
        out.append("ramp")
    return out


# ================================================================== Blender side
def _bpy():
    import bpy
    return bpy


def _tag(ob, spec, part):
    ob["wk_builder"] = BUILDER
    ob["wk_monument"] = spec.name
    ob["wk_part"] = part
    ob["wk_class"] = "monument"                         # worldkit.passes class (continuity, sceneqa ground)
    ob["detailed"] = 1
    return ob


def _narrow(m, lo, hi, suffix, rough_min=0.62):
    """Copy of a per-instance kit material with a narrower per-block tone range (lo..hi) and a matte floor on
    roughness (undressed or weathered stone: no glassy sheen or fresnel rim on a face seen at grazing angles)."""
    bpy = _bpy()
    name = f"{m.name}_{suffix}"
    mm = bpy.data.materials.get(name)
    if mm:
        return mm
    mm = m.copy()
    mm.name = name
    nt = mm.node_tree
    for n in nt.nodes:
        if n.type == "MAP_RANGE" and n.inputs["Value"].links and n.inputs["Value"].links[0].from_node.type == "OBJECT_INFO":
            n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = lo, hi
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    r = b.inputs["Roughness"]
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    mx.inputs[1].default_value = rough_min
    if r.links:
        nt.links.new(r.links[0].from_socket, mx.inputs[0])
    else:
        mx.inputs[0].default_value = r.default_value
    nt.links.new(mx.outputs[0], r)
    b.inputs["Specular IOR Level"].default_value = min(b.inputs["Specular IOR Level"].default_value, 0.4)
    return mm


def materials(kind):
    """(ring material, inner core material) for 'casing' / 'core' / 'today' (shared by every stage of a video)."""
    from .materials import M_core, M_ruin, M_tura
    core = _narrow(M_core(), 0.9, 1.08, "pyr")
    if kind == "casing":
        return _narrow(M_tura(), 0.94, 1.05, "pyr"), core
    if kind == "today":
        r = _narrow(M_ruin(), 0.88, 1.08, "pyr")
        return r, r
    return core, core


def pyramidion_material(finish=None, stone=None):
    """The capstone's material: None = the stone it sits on (`stone`), "electrum" = a gilded cap (illustrative:
    label it), "granite" = dark grey granite (Middle Kingdom pyramidia)."""
    bpy = _bpy()
    if finish in (None, "stone", "tura"):
        return stone
    name = f"pyramidion_{finish}"
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    if finish == "electrum":
        b.inputs["Base Color"].default_value = (0.86, 0.66, 0.34, 1)
        b.inputs["Metallic"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.32
    else:
        b.inputs["Base Color"].default_value = (0.07, 0.07, 0.075, 1)
        b.inputs["Roughness"].default_value = 0.35
    return m


def lod_material(m, tone=0.06):
    """The far version of a block material, for one stepped mesh: the same scan, but each block of the shader
    (face attributes clen/crow: nominal block length, course random) gets its own texture window and tone, as the
    instanced blocks do (Object Info > Random). Joints are left to the geometry's course steps: at the distances
    this is used they are sub-pixel, and a joint mask would bias worldkit.lookdev's mean (it calibrates both
    versions to one palette albedo, so near blocks and far courses keep one brightness)."""
    bpy = _bpy()
    name = m.name + "_lod"
    mm = bpy.data.materials.get(name)
    if mm:
        return mm
    from .detail import G, _base_col, _bsdf, _face_uv
    mm = m.copy()
    mm.name = name
    g = G(mm.node_tree)
    b = _bsdf(mm)
    tc = g.N.new("ShaderNodeTexCoord")

    def attr(nm):
        a = g.N.new("ShaderNodeAttribute")
        a.attribute_name = nm
        return a.outputs["Fac"]
    u, _, _ = _face_uv(g, tc.outputs["Object"], tc.outputs["Normal"])
    clen, crow = attr("clen"), attr("crow")
    col = g.m("FLOOR", g.m("ADD", g.m("DIVIDE", u, g.m("MAXIMUM", clen, 0.3)), g.m("MULTIPLY", crow, 7.0)))
    rid = g.white(g.comb(col, g.m("MULTIPLY", crow, 113.0), 0.0))["Value"]
    for n in list(mm.node_tree.nodes):                  # the per-block window/tone: from the shader's block id
        if n.type == "MAP_RANGE" and n.inputs["Value"].links and n.inputs["Value"].links[0].from_node.type == "OBJECT_INFO":
            g.L.new(rid, n.inputs["Value"])
    c = g.mix(1.0, _base_col(b), g.comb(*(g.rng(rid, 0.0, 1.0, 1 - tone, 1 + tone),) * 3), "MULTIPLY")
    g.L.new(c, b.inputs["Base Color"])
    mm["wk_detail"] = "pyramid_lod"
    return mm


_SETS = {}
NSHAPES = len(HCLS) * len(LCLS) * 2


def block_set(kind):
    """Instance collection of 2 x 64 block shapes: index (hi * 4 + li) * 2 + alt in the ring material, + NSHAPES in
    the inner core material (8 heights x 4 lengths x 2 variants). 'casing' / 'core' share meshes; 'today' blocks
    are weathered (chips <= 18 % of the height: never pebbles)."""
    bpy = _bpy()
    from .proplib import _variant_collection
    from .stone import _block_bm
    if kind in _SETS and _SETS[kind].name in bpy.data.collections:
        return _SETS[kind]
    ring_m, core_m = materials(kind)
    mk = "_meshes_today" if kind == "today" else "_meshes"
    shapes = _SETS.get(mk)
    if shapes is None:
        rnd = random.Random(23 if kind == "today" else 11)
        shapes = []
        for H in HCLS:
            for L in LCLS:
                for alt in range(2):
                    if kind == "today":
                        bm = _block_bm(L, DEPTH, H, rnd, bevel=min(0.05, 0.06 * H), chips=(2, 4), chip=(0.04, min(0.15, 0.18 * H)))
                    else:
                        bm = _block_bm(L, DEPTH, H, rnd, bevel=min(0.025, 0.035 * H), chips=(0, 2), chip=(0.03, min(0.08, 0.1 * H)))
                    me = bpy.data.meshes.new("pyr_block_t" if kind == "today" else "pyr_block")
                    bm.to_mesh(me)
                    bm.free()
                    me.materials.append(ring_m)
                    shapes.append((me, (L, DEPTH, H)))
        _SETS[mk] = shapes
    objs = []
    for m in (ring_m, core_m):
        for me, dims in shapes:
            o = bpy.data.objects.new(f"pyr_{kind}", me)
            o["dims"] = dims
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = m
            objs.append(o)
    _SETS[kind] = _variant_collection(f"pyr_{kind}", objs)
    return _SETS[kind]


def _pts(blocks, offset=0):
    """Layout rows -> instancer points (x, y, z, rx, ry, rz, sx, sy, sz, idx): the nearest shape, so every scale
    stays within ~+-15 % (length) and +-8 % (height); no tilt."""
    pts = []
    for (_, x, y, z, rz, L, D, H, _) in blocks:
        hi = min(range(len(HCLS)), key=lambda k: abs(HCLS[k] - H))
        li = min(range(len(LCLS)), key=lambda k: abs(LCLS[k] - L))
        alt = int((x * 7.31 + y * 3.17 + z * 11.3) * 10) & 1
        pts.append((x, y, z + 0.002, 0.0, 0.0, rz, L / LCLS[li], D / DEPTH, (H - 0.006) / HCLS[hi],
                    offset + (hi * len(LCLS) + li) * 2 + alt))
    return pts


LAYERS = ("cz0", "ch", "clen", "crow")


def _box_attrs(bm, lay, x0, x1, y0, y1, z0, z1, a, mat=0):
    from ._base import add_box
    n0 = len(bm.faces)
    add_box(bm, x0, x1, y0, y1, z0, z1)
    bm.faces.ensure_lookup_table()
    for f in list(bm.faces)[n0:]:
        f.material_index = mat
        for k, v in a.items():
            f[lay[k]] = v


def _prism(bm, lay, poly, z0, z1, a, mat=0):
    """A vertical prism over a convex polygon (CCW from above), faces outward, with the course attributes."""
    lo = [bm.verts.new((x, y, z0)) for x, y in poly]
    hi = [bm.verts.new((x, y, z1)) for x, y in poly]
    n = len(poly)
    fs = [bm.faces.new(lo[::-1]), bm.faces.new(hi)]
    for k in range(n):
        fs.append(bm.faces.new((lo[k], lo[(k + 1) % n], hi[(k + 1) % n], hi[k])))
    for f in fs:
        f.material_index = mat
        for k, v in a.items():
            f[lay[k]] = v


def _course_boxes(bm, lay, w, z, h, cut, notch, attrs, mat=0, cuts=None):
    """One course as a box (half-width w), split around the north notch (x0, x1, depth, z0, z1); cuts: chamfer
    legs at the four corners (CORNERS order; today's eroded arrises)."""
    c = list(cuts or (0.0, 0.0, 0.0, 0.0))
    if notch and z + h > notch[3] and z < notch[4]:
        x0, x1, dep = notch[0], notch[1], notch[2]
        yb = w - dep
        _prism(bm, lay, chamfer_rect(-w, w, -w, yb, (c[0], c[1], 0.0, 0.0)), z, z + h - cut, attrs, mat)
        _prism(bm, lay, chamfer_rect(-w, x0, yb, w, (0.0, 0.0, 0.0, c[3])), z, z + h - cut, attrs, mat)
        _prism(bm, lay, chamfer_rect(x1, w, yb, w, (0.0, 0.0, c[2], 0.0)), z, z + h - cut, attrs, mat)
    elif any(v > 1e-3 for v in c):
        _prism(bm, lay, chamfer_rect(-w, w, -w, w, c), z, z + h - cut, attrs, mat)
    else:
        _box_attrs(bm, lay, -w, w, -w, w, z, z + h - cut, attrs, mat)


def _skins(bm, lay, back, wc, z0, z1, attrs, mat=0):
    """The backing skins of course_backing(): slabs between the inner core (wc) and `outer`, along each side."""
    wo = back["outer"]
    for s, a0, a1 in back["skins"]:
        (nx, ny), _rz, _f = SIDES[s]
        tx, ty = -ny, nx
        pts = [(nx * d + tx * a, ny * d + ty * a) for d, a in ((wc, a0), (wo, a0), (wo, a1), (wc, a1))]
        area2 = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
        _prism(bm, lay, pts if area2 > 0 else pts[::-1], z0, z1, attrs, mat)


def _near(z, h, w, near, near_dist):
    if near is None:
        return False
    if near == "all":
        return True
    for p in near:
        dh = abs(max(abs(p[0]), abs(p[1])) - w)
        if math.hypot(dh, p[2] - (z + h / 2)) < near_dist:
            return True
    return False


def _shell(bm, spec, z0, z1, proud=0.0):
    """The dressed casing between z0 and z1 on the ideal plane (a frustum, or a point at the apex)."""
    a, b = spec.w(z0) + proud, spec.w(z1) + proud
    lo = [bm.verts.new(p) for p in ((-a, -a, z0), (a, -a, z0), (a, a, z0), (-a, a, z0))]
    if b < 1e-3:
        top = bm.verts.new((0.0, 0.0, z1))
        for k in range(4):
            bm.faces.new((lo[k], lo[(k + 1) % 4], top))
    else:
        hi = [bm.verts.new(p) for p in ((-b, -b, z1), (b, -b, z1), (b, b, z1), (-b, b, z1))]
        for k in range(4):
            bm.faces.new((lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]))
        bm.faces.new(hi)
    bm.faces.new(lo[::-1])


def _mesh_object(name, bm, mats, at):
    bpy = _bpy()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = at
    return o


def build(name, spec, stage, at=(0.0, 0.0, 0.0), near=None, near_dist=220.0, chunks=1, slots=(), notch=None,
          casing_mat=None, log=print):
    """Build `spec` at `stage`. Returns dict(objects=[...], chunks=[...], top=z, stats={...}, slots={face: (loc, rz)},
    ramp=obj). near: world points (cameras, the subject) where courses within near_dist are real blocks; None =
    all far (shader), "all" = all blocks. chunks > 1: the laid courses in that many single objects <name><k> with
    ["z_top"] (a timelapse shows them in turn). slots: Slot()s left empty in the ring (a hero block goes there).
    notch: (x0, x1, depth, z0, z1) recess in the north face (an entrance). casing_mat: default detail.casing()."""
    import bmesh
    from .proplib import instancer
    cx, cy, cz = at
    near_l = near if near in (None, "all") else [(p[0] - cx, p[1] - cy, p[2] - cz) for p in near]
    table = list(spec.courses())
    full = table[-1][0] + table[-1][1]
    top_z = min(stage.reached, full) if stage.reached is not None else full
    for i, (z, h) in enumerate(table):                  # the course being laid ends exactly at `reached`
        if z + 0.45 <= top_z < z + h - 1e-3:
            table[i] = (z, top_z - z)
    idx = [i for i, (z, h) in enumerate(table) if z + h <= top_z + 1e-3]
    top_z = table[idx[-1]][0] + table[idx[-1]][1] if idx else 0.0
    kind = "today" if stage.today else ("casing" if stage.ring == "casing" else "core")
    ring_m, core_m = materials(kind)
    mats = (core_m, lod_material(ring_m), lod_material(core_m))      # backing, far courses, far platform
    inset = spec.today_inset if stage.today else 0.0
    slots = [s.resolve(spec) for s in slots]
    dz = stage.dressed_from
    col = block_set(kind)
    objs, chunk_objs = [], []
    n_ch = max(1, chunks)
    per = math.ceil(len(idx) / n_ch) if idx else 1
    groups = [idx[k * per:(k + 1) * per] for k in range(n_ch)]
    stats = dict(blocks=0, near=0, far=0, slivers=0, overlaps=0)
    for k, grp in enumerate(groups):
        grp = [i for i in grp if dz is None or table[i][0] < dz - 1e-6]      # under the dressed casing: none
        if not grp:
            continue
        nm = name if chunks == 1 else f"{name}{k}"
        last_of_all = grp[-1] == idx[-1]
        bm = bmesh.new()
        lay = {a: bm.faces.layers.float.new(a) for a in LAYERS}
        ring_blocks, fill_blocks = [], []
        for j, i in enumerate(grp):
            z, h = table[i]
            w = spec.w(z + h) - inset
            if w <= 0.3:
                continue
            rnd = random.Random(spec.seed * 1000 + i)
            attrs = dict(cz0=z, ch=h, clen=1.2 + 0.6 * h, crow=rnd.random())
            top = j == len(grp) - 1
            if _near(z, h, w, near_l, near_dist):
                stats["near"] += 1
                rb = ring_layout(spec, i, inset, rnd, stage.today, slots, notch, stage.missing, zh=(z, h))
                ring_blocks += rb
                if top:
                    fill_blocks += fill_layout(spec, i, inset, partial=stage.partial and last_of_all,
                                               keep=0.85 if stage.today else 1.0, zh=(z, h))
                # the backing core, set back behind the ring (on top: just under the laid blocks, so the walking
                # surface exists as a mesh for ground queries and gaps in the top course show a bedding floor),
                # and the skins right behind the ring: joints show mortar JOINT_BACK deep (not a 1.35 m slot that
                # renders black), a missing ruin block a stone face RUIN_RECESS deep; today's arrises cut back
                wc = max(0.2, w - DEPTH + 0.03 if rb else w)
                back = course_backing(spec, i, w, wc, stage.today, slots, notch, zh=(z, h)) if rb else None
                _course_boxes(bm, lay, wc, z, h, 0.03 if top else 0.012, notch, attrs, 0, cuts=back and back["cuts"])
                if back:
                    _skins(bm, lay, back, wc, z, z + h - (0.03 if top else 0.0), attrs, 0)
            else:
                stats["far"] += 1
                ero = [corner_erosion(spec, z, k) for k in range(4)] if stage.today else None
                _course_boxes(bm, lay, w, z, h, 0.0, notch, attrs, 1, cuts=ero)
                if top and w > DEPTH + 0.5:                 # the laid inner core on top
                    a = w - DEPTH
                    _box_attrs(bm, lay, -a, a, -a, a, z + h - 0.02, z + h + 0.004, attrs, 2)
        pts = _pts(ring_blocks) + _pts(fill_blocks, NSHAPES)
        ob = instancer(nm, col, pts, bm=bm, mats=mats, location=at)
        _tag(ob, spec, "courses")
        ob["z_top"] = table[grp[-1]][0] + table[grp[-1]][1]
        objs.append(ob)
        chunk_objs.append(ob)
        st = check_layout(ring_blocks)
        stats["blocks"] += st["n"] + len(fill_blocks)
        stats["slivers"] += st["slivers"]
        stats["overlaps"] += st["overlaps"]
    if dz is not None and top_z > dz:                       # the dressed casing, top down to dressed_from
        bm = bmesh.new()
        _shell(bm, spec, dz, top_z)                         # (to the last course: the pyramidion is its own stone)
        if casing_mat is None:
            from .detail import casing
            casing_mat = casing()
        cas = _tag(_mesh_object(name + "_casing", bm, (casing_mat,), at), spec, "casing")
        cas["wk_complete"] = int(top_z >= full - 1e-3)
        objs.append(cas)
    if "capstone" in parts(spec, stage):                    # the pyramidion on the last course
        bm = bmesh.new()
        _shell(bm, spec, full, spec.apex, proud=0.03)       # 3 cm proud: its bed joint reads as one set stone
        pm = pyramidion_material(spec.pyramidion, casing_mat if dz is not None else ring_m)
        objs.append(_tag(_mesh_object(name + "_capstone", bm, (pm,), at), spec, "capstone"))
    out = dict(objects=objs, chunks=chunk_objs, top=top_z, stats=stats,
               slots={s.face: slot_place(spec, s, inset) for s in slots})
    if stage.ramp:
        kw = dict(stage.ramp) if isinstance(stage.ramp, dict) else {}
        r = ramp(kw.pop("name", "ramp"), spec, top_z, at=at, **kw)
        objs.append(r)
        out["ramp"] = r
    if log:
        log(f"[pyramid] {name}: {spec.name} {kind} to {top_z:.1f} m of {spec.apex:.1f} (base {spec.base:.1f}, slope "
            f"{spec.slope_deg:.2f} deg), {len(idx)} courses ({stats['near']} blocks / {stats['far']} far), "
            f"{stats['blocks']} blocks, slivers {stats['slivers']}, overlaps {stats['overlaps']}"
            + (f", dressed from {dz:.1f} m" if dz is not None else "") + (", ramp" if stage.ramp else ""))
    return out



# ================================================================== the construction ramp
def ramp_material(name="rubble_ramp_wall"):
    """Retaining walls of rough local stone laid in small irregular courses (lookdev class: core limestone)."""
    m = _bpy().data.materials.get(name)
    if m:
        return m
    from ._base import pbr
    from .detail import G, _base_col, _bsdf, _face_uv, masonry_group
    m = pbr(name, "sandstone_cracks", 1.6, tint=(0.92, 0.84, 0.70), tint_mix=0.6, bright=1.1)
    g = G(m.node_tree)
    b = _bsdf(m)
    tc = g.N.new("ShaderNodeTexCoord")
    u, v, _ = _face_uv(g, tc.outputs["Object"], tc.outputs["Normal"])
    ms = g.group(masonry_group(), U=u, V=v, Course=0.42, Length=0.7, Irregular=0.38, Seed=3.0)
    idr = g.sep(ms["ID"])
    jl = g.rng(ms["Edge"], 0.015, 0.05, 1.0, 0.0, smooth=True)
    c = _base_col(b)
    c = g.mix(1.0, c, g.comb(*(g.rng(idr["X"], 0.0, 1.0, 0.8, 1.15),) * 3), "MULTIPLY")
    c = g.mix(g.m("MULTIPLY", jl, 0.7), c, (0.30, 0.25, 0.19, 1.0), "MULTIPLY")
    g.L.new(c, b.inputs["Base Color"])
    m["wk_detail"] = "ramp_wall"
    return m


# ---------------------------------------------------------------- ramp layout (pure python)
WEATHERED_TINT = (0.60, 0.56, 0.50)     # sun-bleached, dusty hardwood: grey-brown (a saturated orange reads as new decking)


def saturation(rgb):
    """HSV saturation of a linear rgb (0 = grey)."""
    mx = max(rgb)
    return 0.0 if mx <= 1e-6 else (mx - min(rgb)) / mx


class RampPlan:
    """The layout of a straight ramp of `height` on a pyramid (pure python; ramp() builds it, tests check it):
    its ends (y1 at the face, y0 at the foot), the surface z along it (the incline carries on `sink` m under the
    ground past the foot, so the fill meets the displaced terrain at its own angle, never coplanar), the wall
    crest (tapered to nothing at the top, so no wall stands above the platform), the post rows (irregular, kept
    `clear_top` m from the top), the sleepers and the spoil skirt at the foot."""

    def __init__(self, spec, height, run=2.2, foot=40.0, width=18.0, crest=0.9, crest_taper=6.0, lane=7.2,
                 sink=0.4, clear_top=8.0, seed=0):
        self.height, self.run, self.foot, self.hw, self.lane, self.sink = height, run, foot, width / 2, lane, sink
        self.y1, self.y0 = ramp_ends(spec, height, run, foot)
        self.slope = height / max(1e-6, self.y0 - self.y1)
        self.crest = crest
        self.crest_taper = max(crest_taper, 1.05 * crest / max(1e-6, self.slope))   # crest + surface <= height
        self.toe = sink / max(1e-6, self.slope)
        self.clear_top = max(clear_top, 1.25 / max(1e-6, self.slope))   # the tallest post's top stays under the top
        self.seed = seed

    def z(self, y):
        """Surface height at y (negative past the foot: the toe under the ground)."""
        return max(-self.sink, self.height * (self.y0 - y) / (self.y0 - self.y1))

    def crest_at(self, y):
        return self.crest * min(1.0, max(0.0, (y - self.y1) / self.crest_taper))

    def posts(self, side):
        """[(y, height, lean)] of one post row: spacing 2.8-6.5 m, a few gone, none near the top or the foot."""
        rnd = random.Random(self.seed * 31 + (7 if side > 0 else 3) + int(self.height * 10))
        out, y = [], self.y1 + self.clear_top + rnd.uniform(0.0, 2.0)
        while y < self.y0 - 3.0:
            if rnd.random() > 0.15:
                out.append((y, rnd.uniform(1.0, 1.55), rnd.gauss(0.0, 0.035)))
            y += rnd.uniform(2.8, 6.5)
        return out

    def sleepers(self):
        """[(y, x0, x1)]: hewn beams across the sledge lane every ~1.7 m, laid in 3-4 pieces (never one 14 m log)."""
        rnd = random.Random(self.seed * 17 + int(self.height * 10) + 1)
        out, y = [], self.y1 + 1.5
        while y < self.y0 - 1.0:
            x = -self.lane + rnd.uniform(0.0, 0.3)
            while x < self.lane - 0.8:
                L = min(rnd.uniform(2.9, 3.9), self.lane - x)
                if rnd.random() > 0.12:
                    out.append((y + rnd.gauss(0, 0.05), x, x + L))
                x += L + rnd.uniform(0.05, 0.35)
            y += rnd.uniform(1.5, 1.9)
        return out

    def skirt_z(self, x, y, peak=0.9):
        """The spoil skirt at the foot (height above ground, or below it where it fades): heaped against the wall
        ends and spread in front, low along the sledge lane, buried at its rim."""
        d = y - self.y0
        ax = abs(x)
        lat = _sm(min(1.0, max(0.0, (ax - 0.45 * self.lane) / max(0.5, self.hw - 0.45 * self.lane))))
        along = math.exp(-((d - 0.8) / 2.6) ** 2)
        edge = max(0.0, (ax - (self.hw + 3.0)) / 4.0) + max(0.0, (d - 4.5) / 3.0) + max(0.0, (-d - 2.0) / 2.0)
        n = vnoise(x / 1.7, y / 1.7, self.seed, 11)
        e = min(1.0, edge)
        return (0.06 + (peak - 0.06) * lat) * along * (0.7 + 0.6 * n) * (1.0 - e) - (self.sink + 0.1) * e

    def max_top(self):
        """The highest point of the ramp's walls and posts above the ground (<= height: nothing above the platform)."""
        ys = [self.y1 + (self.y0 - self.y1) * k / 400 for k in range(401)]
        z = max(self.z(y) + self.crest_at(y) for y in ys)
        for s in (-1, 1):
            z = max([z] + [self.z(y) - 0.35 + h for y, h, _ in self.posts(s)])
        return z


def ramp_ends(spec, height, run=2.2, foot=40.0):
    """(y1, y0): a ramp of `height` meets the face at y1 = w(height) and starts run * height + foot further out."""
    y1 = spec.w(height)
    return y1, y1 + run * height + foot


def ramp_frame(spec, built, h, run=2.2, foot=40.0, at_y=0.0):
    """(location y, scale y, scale z) turning a ramp built to `built` m into the ramp of height h: its top on the
    face at h, its foot run * h + foot further out (every ramp vertex is linear in the height, so this is exact for
    the fill and the walls' line; a timelapse keys it with the courses)."""
    y1, y0 = ramp_ends(spec, built, run, foot)
    y1h, y0h = ramp_ends(spec, h, run, foot)
    a = (y0h - y1h) / (y0 - y1)
    return at_y + y1h - a * y1, a, h / max(1e-6, built)


def growth_keys(z_tops, start, t0, t1):
    """[(t, z)]: the laid top over a timelapse from t0 to t1. Chunks (their z_top) up to `start` are laid at t0,
    the others appear at times proportional to their height (an even rate in metres, the last at t1)."""
    zs = sorted(z_tops)
    base = max([z for z in zs if z <= start + 1e-6], default=0.0)
    late = [z for z in zs if z > start + 1e-6]
    keys = [(t0, base)]
    top = late[-1] if late else base
    for z in late:
        keys.append((t0 + (t1 - t0) * (z - base) / max(1e-6, top - base), z))
    return keys


def height_at(keys, t):
    """The laid top at time t from growth_keys (a step: a course is there or not)."""
    z = keys[0][1]
    for tk, zk in keys:
        if t + 1e-9 >= tk:
            z = zk
    return z


def ramp_lead(course_keys, ramp_keys, times):
    """Worst amount (m) by which the ramp's height leads the laid courses over `times` (both step keys); > 0 =
    the ramp pokes above the platform (DEFG-39's class)."""
    return max(height_at(ramp_keys, t) - height_at(course_keys, t) for t in times)


# ---------------------------------------------------------------- Blender side
def weathered_timber(name="ramp_timber_weathered"):
    """Worked hardwood after a season on a building site: grey-brown, sun-bleached and dusty, matte."""
    bpy = _bpy()
    m = bpy.data.materials.get(name)
    if m:
        return m
    from ._base import pbr
    from .materials import desaturate
    m = pbr(name, "rough_wood", 0.9, tint=WEATHERED_TINT, tint_mix=0.75, bright=0.9, rough_add=0.1)
    desaturate(m, 0.3)
    m["wk_timber"] = "weathered"
    return m


def _timber_set():
    """Instance collection: 3 hewn posts (tapered, faceted, crooked; 1 m tall, scaled per post) and 2 hewn beams
    (sleeper pieces, 1 m long along x, scaled per piece), in weathered_timber()."""
    bpy = _bpy()
    import bmesh
    from .proplib import _variant_collection
    if "ramp_timber" in _SETS and _SETS["ramp_timber"].name in bpy.data.collections:
        return _SETS["ramp_timber"]
    rnd = random.Random(2718)
    m = weathered_timber()
    objs = []
    for k in range(3):                                   # posts
        bm = bmesh.new()
        n, r = 7, rnd.uniform(0.085, 0.12)
        rows = []
        for zz in (0.0, 0.35, 0.7, 1.0):
            rr = r * (1.0 - 0.18 * zz)
            off = (0.012 * math.sin(zz * 3 + k), 0.01 * math.cos(zz * 2.3 + k))
            rows.append([bm.verts.new((off[0] + rr * (1 + rnd.uniform(-0.1, 0.1)) * math.cos(2 * math.pi * q / n),
                                       off[1] + rr * (1 + rnd.uniform(-0.1, 0.1)) * math.sin(2 * math.pi * q / n), zz))
                         for q in range(n)])
        for a, b in zip(rows[:-1], rows[1:]):
            for q in range(n):
                bm.faces.new((a[q], a[(q + 1) % n], b[(q + 1) % n], b[q]))
        bm.faces.new(rows[-1])
        bm.faces.new(rows[0][::-1])
        me = bpy.data.meshes.new("ramp_post")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        objs.append(bpy.data.objects.new("ramp_post", me))
    for k in range(2):                                   # beams: 1 m along x, 0.22 wide, 0.12 high, uneven
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.y *= 0.22 * (1 + rnd.uniform(-0.12, 0.12))
            v.co.z = (v.co.z + 0.5) * 0.12 * (1 + rnd.uniform(-0.2, 0.1))
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.015, segments=1, affect="EDGES", clamp_overlap=True)
        me = bpy.data.meshes.new("ramp_beam")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        objs.append(bpy.data.objects.new("ramp_beam", me))
    _SETS["ramp_timber"] = _variant_collection("ramp_timber", objs)
    return _SETS["ramp_timber"]


def ramp(name, spec, height, at=(0.0, 0.0, 0.0), face="+Y", width=18.0, run=2.2, foot=40.0, tier=5.0,
         setback=0.4, batter=0.04, crest=0.9, lane=7.2, tracks=(-3.2, 0.0, 3.2), extras=True, seed=0, sink=0.4,
         skirt=True):
    """A straight construction ramp on `face` reaching `height`: a tafla-surfaced fill (detail.ramp_surface)
    between battered retaining walls of rough stone stepped back in tiers every `tier` m (they read as built,
    not as a wedge), stairs and post rows along both sides, timber sleepers across the sledge lane, rubble.
    Length run * height + foot. One root object `name` (z-scalable for a timelapse: see timelapse()), parts as
    children. The fill and the walls carry on `sink` m under the ground at the foot (never coplanar with the
    terrain: no fizzy contact line), a spoil skirt covers the foot (skirt=True), the wall crest tapers to the
    surface at the top and the posts stop short of it (nothing stands above the platform)."""
    import bmesh
    from . import detail as DT
    from ._base import mesh_obj
    if face != "+Y":
        raise ValueError("ramp: only face '+Y' (north) is built; rotate the pyramid's frame for others")
    P = RampPlan(spec, height, run=run, foot=foot, width=width, crest=crest, lane=lane, sink=sink, seed=seed)
    hw, y1, y0 = P.hw, P.y1, P.y0
    ye = y0 + P.toe                                      # the end of the toe, under the ground
    rz = P.z
    bm = bmesh.new()
    ny = max(4, int((y0 - y1) / 4.0))
    ys = [y1 + (y0 - y1) * k / ny for k in range(ny + 1)] + [ye]
    rows = [(bm.verts.new((-hw, y, rz(y))), bm.verts.new((hw, y, rz(y)))) for y in ys]
    for (a0, a1), (b0, b1) in zip(rows[:-1], rows[1:]):
        bm.faces.new((a0, a1, b1, b0))
    o = mesh_obj(name, bm, DT.ramp_surface(half_width=hw - 1.5, lane=lane, tracks=tracks))
    o.location = at
    o["detailed"] = 1
    o["wk_builder"] = BUILDER
    o["wk_monument"] = spec.name
    o["wk_part"] = "ramp"
    o["wk_class"] = "monument"
    o["wk_height"], o["wk_run"], o["wk_foot"] = float(height), float(run), float(foot)
    o["wk_half"], o["wk_apex"] = float(spec.half), float(spec.apex)
    o["wk_sink"] = float(sink)
    # retaining walls: cross-sections every ~4 m along the ramp, stepped back in tiers; the lowest tier starts
    # `sink` under the ground, the crest tapers to the fill at the top
    nt = max(1, int(math.ceil((height + crest) / tier)))
    bm = bmesh.new()
    for s in (-1, 1):
        rows = []
        for y in ys:
            top = rz(y) + P.crest_at(y)
            prof = []
            xt = hw + 1.6                                   # the crest's outer edge
            nk = max(1, int(math.ceil(max(top, 0.0) / tier)))   # tiers of this section (the foot has one)
            for t in range(nt):
                if t >= nk:
                    prof += [(xt, top), (xt, top)]          # (collapsed: same point count for every section)
                    continue
                za, zb = (t * tier if t else -sink), min((t + 1) * tier, top)
                back = setback * (nk - 1 - t)
                prof += [(xt + back + batter * (top - za), za), (xt + back + batter * (top - zb), zb)]
            prof += [(hw, top)]
            rows.append([bm.verts.new((s * x, y, z)) for x, z in prof])
        for ra, rb in zip(rows[:-1], rows[1:]):
            for q in range(len(ra) - 1):
                f = (ra[q], rb[q], rb[q + 1], ra[q + 1])
                try:
                    bm.faces.new(f if s > 0 else f[::-1])
                except ValueError:
                    pass
        for ra in (rows[0], rows[-1]):                  # end caps
            try:
                bm.faces.new(ra + [bm.verts.new((s * hw, ra[0].co.y, -sink))])
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=list(bm.edges))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    walls = mesh_obj(name + "_walls", bm, ramp_material())
    walls.parent = o
    walls["detailed"] = 1
    walls["wk_builder"] = BUILDER
    if skirt:
        _ramp_skirt(o, name, P)
    if extras:
        _ramp_extras(o, name, P, seed)
    print(f"[pyramid] ramp {name}: {height:.1f} m high, {y0 - y1:.0f} m long ({math.degrees(math.atan2(height, y0 - y1)):.1f} deg), "
          f"{width:.0f} m wide, walls in {nt} tiers of {tier:.0f} m, foot {sink:.2f} m under the ground"
          + (" with a spoil skirt" if skirt else ""), flush=True)
    return o


def _ramp_skirt(o, name, P, cell=0.75):
    """The spoil skirt at the ramp's foot (RampPlan.skirt_z): a draped heightfield of packed limestone rubble."""
    import bmesh
    from ._base import mesh_obj
    from .materials import M_rubble
    x0, x1 = -P.hw - 7.0, P.hw + 7.0
    ya, yb = P.y0 - 4.0, P.y0 + 7.5
    nx, nyy = int((x1 - x0) / cell), int((yb - ya) / cell)
    bm = bmesh.new()
    vs = [[bm.verts.new((x0 + (x1 - x0) * i / nx, ya + (yb - ya) * j / nyy,
                         P.skirt_z(x0 + (x1 - x0) * i / nx, ya + (yb - ya) * j / nyy))) for i in range(nx + 1)] for j in range(nyy + 1)]
    for j in range(nyy):
        for i in range(nx):
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    sk = mesh_obj(name + "_skirt", bm, M_rubble())
    sk.parent = o
    sk["detailed"] = 1
    sk["wk_builder"] = BUILDER
    sk["wk_part"] = "ramp_skirt"
    return sk


def _ramp_extras(o, name, P, seed):
    import bmesh
    from . import detail as DT
    from ._base import add_box, mesh_obj
    from .materials import _mat
    from .proplib import instancer
    height, y0, y1, hw, rz = P.height, P.y0, P.y1, P.hw, P.z
    bm = bmesh.new()
    rise = 0.32
    n = max(1, int(height / rise))
    yz = lambda z: y0 - z * (y0 - y1) / height                     # noqa: E731
    for s in (-1, 1):
        for k in range(n):
            zt = (k + 1) * rise
            add_box(bm, *sorted((s * (hw - 1.5), s * hw)), yz(zt), yz(zt - rise) + 0.05, max(-P.sink, zt - rise - 0.5), zt)
    st = mesh_obj(name + "_stairs", bm, _mat("stair_stone", "sandstone_cracks", 2.0, (0.95, 0.88, 0.74), 0.65, 1.15, sat=0.5))
    st.parent = o
    st["detailed"] = 1
    col = _timber_set()
    rnd = random.Random(seed + int(height))
    pts = []
    for y, xa, xb in P.sleepers():                       # hewn beams sunk in the tafla: ~3 cm of their top shows
        pts.append(((xa + xb) / 2, y, rz(y) - 0.09, 0.0, 0.0, rnd.gauss(0, 0.02), xb - xa, 1.0, 1.0, 3 + rnd.randrange(2)))
    for s in (-1, 1):                                    # the rope posts, irregular, set 0.35 m into the fill
        for y, h, lean in P.posts(s):
            pts.append((s * (hw - 1.65) + rnd.gauss(0, 0.06), y, rz(y) - 0.35, lean, rnd.gauss(0, 0.03), rnd.uniform(0, 6.28),
                        1.0, 1.0, h + 0.35, rnd.randrange(3)))
    tim = instancer(name + "_timber", col, pts, parent=o)
    tim["wk_part"] = "ramp_timber"
    tim["wk_builder"] = BUILDER
    DT.debris(name + "_rubble", (-(hw - 1.5), hw - 1.5, y1, y0), n=int(10 * (y0 - y1)), seed=seed + int(height),
              z_at=lambda x, y: rz(y), where=lambda x, y: abs(x) > 6.0 and rz(y) > 0.3, clumps=0.3, parent=o)


def timelapse(chunks, t0, t1, ramp=None, start=None, fps=30, frame0=0):
    """A pyramid growing between t0 and t1 (s): chunks (build(..., chunks=n)["chunks"], each with ["z_top"]) up to
    `start` m are there from the start, the others appear at an even rate in metres; the ramp (build()'s, or
    ramp()) is keyed to the laid top at every step (ramp_frame: its top on the face at that height, never above
    it). Constant keys on render visibility (with children) and on the ramp's location y / scale y, z.
    Returns the step keys [(t, z)]; height_at(keys, t) gives the laid top for sledges and the hero's path."""
    zs = [o["z_top"] for o in chunks]
    start = min(zs) if start is None else start
    keys = growth_keys(zs, start, t0, t1)
    for o in chunks:
        t_on = next((t for t, z in keys if abs(z - o["z_top"]) < 1e-6), t0)
        on0 = o["z_top"] <= start + 1e-6
        for x in [o] + list(o.children_recursive):
            x.hide_render = not on0
            x.keyframe_insert("hide_render", frame=frame0)
            if not on0:
                x.hide_render = False
                x.keyframe_insert("hide_render", frame=round(t_on * fps))
    if ramp is not None and ramp.get("wk_height"):
        sp = Spec(base=2 * ramp["wk_half"], apex=ramp["wk_apex"])
        y_at = ramp.location.y                           # (as built: ramp_frame(built -> built) is the identity)
        ramp["wk_ramp_keys"] = [list(k) for k in keys]
        for i, (t, z) in enumerate(keys):
            ly, sy, sz = ramp_frame(sp, ramp["wk_height"], max(z, 1.0), ramp["wk_run"], ramp["wk_foot"], y_at)
            f = frame0 if i == 0 else round(t * fps)
            ramp.location.y, ramp.scale.y, ramp.scale.z = ly, sy, sz
            ramp.keyframe_insert("location", index=1, frame=f)
            ramp.keyframe_insert("scale", index=1, frame=f)
            ramp.keyframe_insert("scale", index=2, frame=f)
        for fc in ramp.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
    return keys



# ================================================================== scene check
def qa(scene=None, names=("*pyramid*", "Pyramid*", "core_*", "queen*"), max_tilt=0.02, scale_range=(0.75, 1.3),
       min_height=20.0, masonry_words=("block", "brick", "tile", "masonry", "wall")):
    """Issues (kind, object, frame, value, hint) for worldkit.sceneqa: a pyramid-like mesh not made by this
    builder (one monument, several builders), one monument with several ring materials, and instanced course
    blocks tilted, squashed or stretched beyond the shape library (slivers, slabs, pebbles), and photographed
    masonry textures box-projected on monuments taller than `min_height` (double, rotated, tiling courses)."""
    import fnmatch
    bpy = _bpy()
    sc = scene or bpy.context.scene
    issues = []
    mats = {}
    seen_tex = set()
    for o in sc.objects:
        if o.type != "MESH" or o.parent is not None and o.parent.get("wk_builder") == BUILDER:
            continue
        nm = o.name.lower()
        if any(fnmatch.fnmatch(nm, p.lower()) for p in names) and o.get("wk_builder") != BUILDER and o.dimensions.z > 8.0:
            issues.append(dict(kind="monument_builder", object=o.name, frame=None, value=o.get("wk_builder", "none"),
                               hint="a pyramid built outside egypt_ok.pyramid.build: it will not match the other shots"))
        if o.get("wk_builder") == BUILDER and o.get("wk_part") in ("courses", "far") and o.data.materials:
            base = o.data.materials[0].name.replace("_lod", "")
            mats.setdefault(o.get("wk_monument"), set()).add(base.split(".")[0])
        if o.get("wk_builder") == BUILDER and "scl" in o.data.attributes and "rot" in o.data.attributes:
            import numpy as np
            n = len(o.data.vertices)
            rot = np.zeros(n * 3, np.float32)
            scl = np.ones(n * 3, np.float32)
            o.data.attributes["rot"].data.foreach_get("vector", rot)
            o.data.attributes["scl"].data.foreach_get("vector", scl)
            isp = np.zeros(n, bool)
            o.data.attributes["is_pt"].data.foreach_get("value", isp)
            rot, scl = rot.reshape(-1, 3)[isp], scl.reshape(-1, 3)[isp]
            tilt = int((np.abs(rot[:, :2]) > max_tilt).any(axis=1).sum()) if len(rot) else 0
            ls = scl[:, [0, 2]]                     # length and height (depth: backers behind a hero are thin)
            bad = int(((ls < scale_range[0]) | (ls > scale_range[1])).any(axis=1).sum()) if len(ls) else 0
            if tilt:
                issues.append(dict(kind="block_tilt", object=o.name, frame=None, value=tilt, hint=f"{tilt} course blocks tilted > {max_tilt} rad"))
            if bad:
                issues.append(dict(kind="block_sliver", object=o.name, frame=None, value=bad,
                                   hint=f"{bad} course blocks scaled outside {scale_range}: slivers or slabs"))
    for o in sc.objects:                                # a photo of masonry box-projected on a built monument
        if o.type != "MESH" or o.dimensions.z < min_height or not o.data.materials:
            continue
        for m in o.data.materials:
            if not (m and m.node_tree) or m.name in seen_tex:
                continue
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image and n.projection == "BOX" and \
                        any(k in n.image.name.lower() for k in masonry_words):
                    seen_tex.add(m.name)
                    issues.append(dict(kind="masonry_photo", object=o.name, frame=None, value=f"{m.name}: {n.image.name}",
                                       hint="a photographed block/brick pattern box-projected on a monument: its courses "
                                            "double the real ones, turn 90 deg on some faces and tile; use block geometry "
                                            "or a course shader (egypt_ok.pyramid, detail.casing)"))
                    break
    for mon, ms in mats.items():
        if len(ms) > 2:
            issues.append(dict(kind="monument_materials", object=mon, frame=None, value=sorted(ms),
                               hint="one monument with more than one ring / core material"))
    return issues + parts_qa(sc)


def _fc(o, path, index):
    ad = o.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            if fc.data_path == path and fc.array_index == index:
                return fc
    return None


def parts_qa(scene=None, step=5, max_sat=0.45, tol=0.05):
    """The builder's parts: a ramp whose top leads the laid courses at any frame (ramp_above_courses: it pokes
    above the platform in a timelapse; key it with timelapse()), a ramp foot without its skirt or sunk toe
    (ramp_foot_bare: a coplanar, fizzy contact line), saturated orange ramp timber (timber_saturated: new
    decking, not a working site), a complete dressed pyramid without its pyramidion (pyramid_no_capstone)."""
    bpy = _bpy()
    sc = scene or bpy.context.scene
    issues = []
    objs = list(sc.objects)
    courses = {}
    for o in objs:
        if o.get("wk_builder") == BUILDER and o.get("wk_part") == "courses" and "z_top" in o:
            courses.setdefault(o.get("wk_monument"), []).append(o)
    for r in objs:
        if r.get("wk_builder") != BUILDER or r.get("wk_part") != "ramp":
            continue
        kids = list(r.children)
        if not (r.get("wk_sink", 0.0) > 0.05 and any(c.get("wk_part") == "ramp_skirt" for c in kids)):
            issues.append(dict(kind="ramp_foot_bare", object=r.name, frame=None, value=r.get("wk_sink", 0.0),
                               hint="the ramp's foot ends on the ground plane: sink it and skirt it with spoil (pyramid.ramp)"))
        fz = _fc(r, "scale", 2)
        cs = courses.get(r.get("wk_monument"), [])
        if fz is not None and cs and r.get("wk_height"):
            f0, f1 = sc.frame_start, sc.frame_end
            for f in list(range(f0, f1 + 1, step)) + [f1]:
                vis = []
                for c in cs:
                    fh = _fc(c, "hide_render", 0)
                    hidden = fh.evaluate(f) > 0.5 if fh is not None else c.hide_render
                    if not hidden:
                        vis.append(c["z_top"])
                if not vis:
                    continue
                lead = r["wk_height"] * fz.evaluate(f) - max(vis)
                if lead > tol:
                    issues.append(dict(kind="ramp_above_courses", object=r.name, frame=f, value=round(lead, 2),
                                       hint=f"the ramp's top is {lead:.1f} m above the laid courses: key it with "
                                            "pyramid.timelapse (ramp_frame per step)"))
                    break
        for c in kids:
            if c.get("wk_part") != "ramp_timber":
                continue
            ms = set()
            for md in c.modifiers:                       # the instanced collection(s) of the instancer's node group
                ng = getattr(md, "node_group", None)
                for nd in (ng.nodes if ng else ()):
                    if nd.type == "COLLECTION_INFO" and nd.inputs["Collection"].default_value is not None:
                        for ob in nd.inputs["Collection"].default_value.all_objects:
                            ms |= {m for m in getattr(ob.data, "materials", ()) if m}
            from ... import lookdev
            for m in ms:
                try:
                    alb = lookdev.mean_albedo(m)
                except Exception:                        # noqa: BLE001
                    alb = None
                if alb and saturation(alb) > max_sat:
                    issues.append(dict(kind="timber_saturated", object=c.name, frame=None, value=round(saturation(alb), 2),
                                       hint="ramp timber reads as new orange decking: weathered grey-brown (pyramid.weathered_timber)"))
    mons = {}
    for o in objs:
        if o.get("wk_builder") == BUILDER and o.get("wk_part") in ("casing", "capstone"):
            mons.setdefault(o.get("wk_monument"), {})[o["wk_part"]] = o
    for mon, d in mons.items():
        cas = d.get("casing")
        if cas is not None and cas.get("wk_complete") and "capstone" not in d:
            issues.append(dict(kind="pyramid_no_capstone", object=cas.name, frame=None, value=None,
                               hint="a finished pyramid without its pyramidion (Stage.complete() sets it)"))
    return issues


try:                                                     # every build checks its monuments (worldkit.sceneqa)
    from ... import sceneqa as _sceneqa
    _sceneqa.register(qa)
except Exception:                                        # noqa: BLE001  (sceneqa needs bpy; pure imports skip it)
    pass
