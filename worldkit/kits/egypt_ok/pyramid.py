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
    the top course is laid as a platform; a backing core is set back behind the ring (never seen).
  - LOD: courses farther than `near_dist` from every `near` point (cameras, the hero) are one stepped mesh with
    a shader of the same blocks (per-block tone and texture window, joints): far views stay cheap and free of
    moire. near=None: all far (aerials); near="all": all blocks.
  - Materials: the kit's (materials.M_tura / M_core / M_ruin, detail.casing), narrowed per-block tone, named so
    worldkit.lookdev's palette rules (palette.py) calibrate them like every other stone of the video.
  - Every object is tagged wk_builder="egypt_ok.pyramid" and wk_monument=<spec name>; qa(scene) checks the
    scene for pyramids built some other way, mixed materials, slivers, overlaps and tilted blocks.
Pure layout functions (course_table, ring_layout, fill_layout, slot_place) need no Blender (tests/test_pyramid.py).
"""
import math
import random

BUILDER = "egypt_ok.pyramid"
HCLS = (0.55, 0.64, 0.74, 0.85, 0.97, 1.10, 1.25, 1.42)     # block height classes (Giza courses 0.55-1.42 m)
LCLS = (1.0, 1.3, 1.65, 2.05)                                # block lengths
DEPTH = 1.35                                                 # ring depth (casing / outer core blocks)
JOINT = 0.02
SIDES = (((0, -1), 0.0, "-Y"), ((1, 0), math.pi / 2, "+X"), ((0, 1), math.pi, "+Y"), ((-1, 0), -math.pi / 2, "-X"))


# ================================================================== spec, stage (pure python)
class Spec:
    """A pyramid's fixed design. `name` tags its objects (wk_monument)."""

    def __init__(self, base=230.33, apex=146.6, today=None, seed=0, pins=(), capstone=1.5, name="pyramid",
                 bottom=1.42, top=0.55, irregular=0.13, falloff=4.0, today_inset=1.2):
        self.base, self.apex, self.today_h, self.seed = float(base), float(apex), today, int(seed)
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

    def key(self):
        return dict(base=self.base, apex=self.apex, seed=self.seed, pins=self.pins, capstone=self.capstone)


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
                if today and (rnd.random() < missing or (abs(c) > w - 2.5 and rnd.random() < 0.2)):
                    continue                                    # missing stones, worn arrises
                if notch and s == 2 and z + h > notch[3] and z < notch[4] and notch[0] - 0.6 < c < notch[1] + 0.6:
                    continue
                sb = min(0.12, abs(rnd.gauss(0.0, 0.04))) if today else min(0.012, abs(rnd.gauss(0.0, 0.004)))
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


def _course_boxes(bm, lay, w, z, h, cut, notch, attrs, mat=0):
    """One course as a box (half-width w), split around the north notch (x0, x1, depth, z0, z1)."""
    if notch and z + h > notch[3] and z < notch[4]:
        x0, x1, dep = notch[0], notch[1], notch[2]
        yb = w - dep
        _box_attrs(bm, lay, -w, w, -w, yb, z, z + h - cut, attrs, mat)
        _box_attrs(bm, lay, -w, x0, yb, w, z, z + h - cut, attrs, mat)
        _box_attrs(bm, lay, x1, w, yb, w, z, z + h - cut, attrs, mat)
    else:
        _box_attrs(bm, lay, -w, w, -w, w, z, z + h - cut, attrs, mat)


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
                # surface exists as a mesh for ground queries and gaps in the top course show a bedding floor)
                _course_boxes(bm, lay, max(0.2, w - DEPTH + 0.03 if rb else w), z, h, 0.03 if top else 0.012, notch, attrs, 0)
            else:
                stats["far"] += 1
                _course_boxes(bm, lay, w, z, h, 0.0, notch, attrs, 1)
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
        _shell(bm, spec, dz, spec.apex if top_z >= full - 1e-3 else top_z)
        if casing_mat is None:
            from .detail import casing
            casing_mat = casing()
        objs.append(_tag(_mesh_object(name + "_casing", bm, (casing_mat,), at), spec, "casing"))
    elif stage.capstone and top_z >= full - 1e-3:           # a pyramidion on the last course
        bm = bmesh.new()
        _shell(bm, spec, full, spec.apex)
        objs.append(_tag(_mesh_object(name + "_capstone", bm, (ring_m,), at), spec, "capstone"))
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


def ramp(name, spec, height, at=(0.0, 0.0, 0.0), face="+Y", width=18.0, run=2.2, foot=40.0, tier=5.0,
         setback=0.4, batter=0.04, crest=0.9, lane=7.2, tracks=(-3.2, 0.0, 3.2), extras=True, seed=0):
    """A straight construction ramp on `face` reaching `height`: a tafla-surfaced fill (detail.ramp_surface)
    between battered retaining walls of rough stone stepped back in tiers every `tier` m (they read as built,
    not as a wedge), stairs and post rows along both sides, timber sleepers across the sledge lane, rubble.
    Length run * height + foot. One root object `name` (z-scalable for a timelapse), parts as children."""
    import bmesh
    from . import detail as DT
    from ._base import mesh_obj
    if face != "+Y":
        raise ValueError("ramp: only face '+Y' (north) is built; rotate the pyramid's frame for others")
    hw = width / 2
    y1 = spec.w(height)
    y0 = y1 + run * height + foot
    rz = lambda y: max(0.0, height * (y0 - y) / (y0 - y1))           # noqa: E731
    bm = bmesh.new()
    ny = max(4, int((y0 - y1) / 4.0))
    rows = [(bm.verts.new((-hw, y, rz(y))), bm.verts.new((hw, y, rz(y)))) for y in (y1 + (y0 - y1) * k / ny for k in range(ny + 1))]
    for (a0, a1), (b0, b1) in zip(rows[:-1], rows[1:]):
        bm.faces.new((a0, a1, b1, b0))
    o = mesh_obj(name, bm, DT.ramp_surface(half_width=hw - 1.5, lane=lane, tracks=tracks))
    o.location = at
    o["detailed"] = 1
    o["wk_builder"] = BUILDER
    o["wk_monument"] = spec.name
    o["wk_part"] = "ramp"
    o["wk_class"] = "monument"
    # retaining walls: cross-sections every ~4 m along the ramp, stepped back in tiers
    nt = max(1, int(math.ceil((height + crest) / tier)))
    bm = bmesh.new()
    for s in (-1, 1):
        rows = []
        for k in range(ny + 1):
            y = y1 + (y0 - y1) * k / ny
            top = rz(y) + crest
            prof = []
            xt = hw + 1.6                                   # the crest's outer edge
            nk = max(1, int(math.ceil(top / tier)))         # tiers of this section (the foot has one)
            for t in range(nt):
                if t >= nk:
                    prof += [(xt, top), (xt, top)]          # (collapsed: same point count for every section)
                    continue
                za, zb = t * tier, min((t + 1) * tier, top)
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
                bm.faces.new(ra + [bm.verts.new((s * hw, ra[0].co.y, 0.0))])
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=list(bm.edges))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    walls = mesh_obj(name + "_walls", bm, ramp_material())
    walls.parent = o
    walls["detailed"] = 1
    walls["wk_builder"] = BUILDER
    if extras:
        _ramp_extras(o, name, height, y0, y1, hw, rz, seed)
    print(f"[pyramid] ramp {name}: {height:.1f} m high, {y0 - y1:.0f} m long ({math.degrees(math.atan2(height, y0 - y1)):.1f} deg), "
          f"{width:.0f} m wide, walls in {nt} tiers of {tier:.0f} m", flush=True)
    return o


def _ramp_extras(o, name, height, y0, y1, hw, rz, seed):
    import bmesh
    from . import detail as DT
    from ._base import add_box, mesh_obj
    from .materials import _mat
    from .proplib import instancer, props
    bm = bmesh.new()
    rise = 0.32
    n = max(1, int(height / rise))
    yz = lambda z: y0 - z * (y0 - y1) / height                     # noqa: E731
    for s in (-1, 1):
        for k in range(n):
            zt = (k + 1) * rise
            add_box(bm, *sorted((s * (hw - 1.5), s * hw)), yz(zt), yz(zt - rise) + 0.05, max(0.0, zt - rise - 0.5), zt)
    st = mesh_obj(name + "_stairs", bm, _mat("stair_stone", "sandstone_cracks", 2.0, (0.95, 0.88, 0.74), 0.65, 1.15, sat=0.5))
    st.parent = o
    st["detailed"] = 1
    col, K = props()
    rnd = random.Random(seed + int(height))
    pts = []
    y = y1 + 3.0
    while y < y0 - 2.0:
        pts.append((rnd.uniform(-0.2, 0.2), y, rz(y) - 0.09, 0.0, 0.0, rnd.gauss(0, 0.02), 1.0, rnd.uniform(0.9, 1.1),
                    rnd.uniform(0.9, 1.1), rnd.choice(K["sleeper"])))
        y += rnd.uniform(1.5, 1.9)
    y = y1 + 2.0
    while y < y0 - 1.0:
        for s in (-1, 1):
            pts.append((s * (hw - 1.65), y, rz(y) - 0.35, rnd.gauss(0, 0.03), rnd.gauss(0, 0.03), rnd.uniform(0, 6.28), 1.0, 1.0,
                        rnd.uniform(0.85, 1.15), rnd.choice(K["post"])))
        y += 2.6
    instancer(name + "_timber", col, pts, parent=o)
    DT.debris(name + "_rubble", (-(hw - 1.5), hw - 1.5, y1, y0), n=int(10 * (y0 - y1)), seed=seed + int(height),
              z_at=lambda x, y: rz(y), where=lambda x, y: abs(x) > 6.0, clumps=0.3, parent=o)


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
    return issues


try:                                                     # every build checks its monuments (worldkit.sceneqa)
    from ... import sceneqa as _sceneqa
    _sceneqa.register(qa)
except Exception:                                        # noqa: BLE001  (sceneqa needs bpy; pure imports skip it)
    pass
