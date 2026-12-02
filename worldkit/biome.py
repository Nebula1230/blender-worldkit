"""Vegetation for any warm-climate scene: date palms, acacias, sycamore figs, papyrus, reeds, crops, shrubs.
Procedural geometry (seeded, so every variant differs) + Poly Haven bark scans (CC0); instanced by the thousand.

    from worldkit import biome, instancing as inst
    col, kinds = biome.library(palms=6, acacias=3, sycamores=2, papyrus=3, crops=("wheat_green", "wheat_ripe", "young"))
    pts = biome.grove((600, 900, 100, 400), n=60, kinds=kinds, mix={"palm": 0.75, "acacia": 0.15, "sycamore": 0.1}, seed=3)
    pts += biome.cover(fields_obj, {0: "wheat_green", 2: "wheat_ripe"}, kinds, roi=(560, 1600, -200, 600))
    inst.place_cells("veg", col, pts)
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

from . import instancing


# ---------------------------------------------------------------- materials
def _principled(name, rgb, rough=0.6, sss=0.0, trans=0.0, vary=0.0, alpha_noise=None):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
    if trans:
        b.inputs["Transmission Weight"].default_value = trans
    if vary:                                                    # per-instance and per-leaf colour variation
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 3.0
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        nt.links.new(oi.outputs["Random"], add.inputs[0])
        nt.links.new(nz.outputs["Fac"], add.inputs[1])
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Max"].default_value = 2.0
        mr.inputs["To Min"].default_value = 1.0 - vary
        mr.inputs["To Max"].default_value = 1.0 + vary
        nt.links.new(add.outputs[0], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], hsv.inputs["Value"])
        hsv.inputs["Color"].default_value = (*rgb, 1)
        hue = nt.nodes.new("ShaderNodeMapRange")
        hue.inputs["From Max"].default_value = 2.0
        hue.inputs["To Min"].default_value = 0.5 - vary * 0.12
        hue.inputs["To Max"].default_value = 0.5 + vary * 0.12
        nt.links.new(add.outputs[0], hue.inputs["Value"])
        nt.links.new(hue.outputs["Result"], hsv.inputs["Hue"])
        nt.links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    if alpha_noise:                                             # leafy holes in foliage blobs
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = alpha_noise
        nz.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.47
        nt.links.new(nz.outputs["Fac"], gt.inputs[0])
        nt.links.new(gt.outputs[0], b.inputs["Alpha"])
    return m


def bark_material(name="bark_veg", asset="bark_brown_02", scale=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    try:
        from . import polyhaven as ph
        return ph.box_material(name, asset, tile=1.2 / scale, tint=(0.75, 0.62, 0.48), tint_mix=0.3)
    except Exception as e:
        print(f"[biome] bark scan unavailable ({type(e).__name__}); procedural bark", flush=True)
        return _principled(name, (0.22, 0.16, 0.11), 0.85)


def frond_material():
    return _principled("frond", (0.17, 0.26, 0.08), 0.55, sss=0.12, vary=0.18)


def dead_frond_material():
    return _principled("frond_dead", (0.42, 0.32, 0.17), 0.75, vary=0.15)


def leaf_material(kind="acacia"):
    rgb = {"acacia": (0.20, 0.28, 0.09), "sycamore": (0.14, 0.24, 0.07)}[kind]
    return _principled(f"leaves_{kind}", rgb, 0.6, sss=0.1, vary=0.2, alpha_noise=14.0 if kind == "acacia" else 11.0)


def _obj(name, bm, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    return bpy.data.objects.new(name, me)


def _tube(bm, pts, radii, sides=8, mat=0):
    rings = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        a = t.cross(Vector((0, 0, 1)))
        if a.length < 1e-4:
            a = t.cross(Vector((1, 0, 0)))
        a.normalize()
        b = t.cross(a)
        r = radii[i]
        rings.append([bm.verts.new(p + (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r)
                      for k in range(sides)])
    for ra, rb in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            f = bm.faces.new((ra[k], ra[(k + 1) % sides], rb[(k + 1) % sides], rb[k]))
            f.material_index = mat
            f.smooth = True


def _leaf(bm, base, direction, side, length, width, mat):
    tip = base + direction * length
    mid = base + direction * (length * 0.45)
    vs = [bm.verts.new(base), bm.verts.new(mid + side * width), bm.verts.new(tip), bm.verts.new(mid - side * width)]
    f = bm.faces.new(vs)
    f.material_index = mat
    f.smooth = True


# ---------------------------------------------------------------- date palm
def palm(seed):
    """Date palm (Phoenix dactylifera): curved trunk with leaf-base knobs, 25-40 pinnate fronds arching from
    the crown (older ones drooping), a skirt of dead fronds, date clusters on some."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    H = rnd.uniform(8.0, 17.0)
    lean = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), 0)).normalized() * rnd.uniform(0.2, 1.6)
    n = int(H / 0.22)
    pts, radii = [], []
    for i in range(n + 1):
        u = i / n
        pts.append(lean * (u ** 2) + Vector((0, 0, H * u)))
        radii.append((0.30 - 0.06 * u) * (1.0 + 0.10 * (i % 2)))               # leaf-base knobs
    _tube(bm, pts, radii, sides=10, mat=0)
    top = pts[-1]
    crown_axis = (pts[-1] - pts[-3]).normalized()
    nf = rnd.randint(25, 40)
    for f in range(nf):
        tier = f / nf
        az = f * 2.39996 + rnd.uniform(-0.15, 0.15)                              # golden-angle phyllotaxis
        rise = 1.1 - 1.6 * tier + rnd.uniform(-0.2, 0.2)                         # young fronds up, old ones down
        dirh = Vector((math.cos(az), math.sin(az), 0.0))
        L = rnd.uniform(3.0, 4.8)
        spine = []
        for i in range(13):
            u = i / 12
            spine.append(top + crown_axis * 0.2 + dirh * (L * u) + Vector((0, 0, L * (rise * u - 0.55 * u * u))))
        _tube(bm, spine, [0.035 * (1 - 0.8 * i / 12) for i in range(13)], sides=4, mat=1)
        for i in range(2, 13):
            p, prev = spine[i], spine[i - 1]
            t = (p - prev).normalized()
            side = t.cross(Vector((0, 0, 1))).normalized()
            ll = 0.55 * math.sin(math.pi * min(1.0, i / 12 + 0.1)) + 0.12
            # a real frond carries 120-240 leaflets: 3 per segment and side, a little wider than one leaflet, so
            # the crown still reads as a crown from 100-200 m (with 1 per segment it thinned to a bare trunk)
            for k in range(3):
                for s in (-1, 1):
                    d = (side * s * 0.8 + t * (0.25 + 0.1 * k) + Vector((0, 0, 0.35 - 0.08 * k))).normalized()
                    _leaf(bm, prev + (p - prev) * ((k + 0.5) / 3), d, t * 0.5, ll * (1.0 - 0.06 * k), 0.04, 1)
    for f in range(rnd.randint(5, 12)):                                          # dead fronds hanging down
        az = rnd.uniform(0, 6.28)
        dirh = Vector((math.cos(az), math.sin(az), 0.0))
        base = top - Vector((0, 0, rnd.uniform(0.2, 0.7)))
        L = rnd.uniform(2.0, 3.5)
        spine = [base + dirh * (0.4 * L * i / 6) - Vector((0, 0, L * (i / 6) ** 1.2)) for i in range(7)]
        _tube(bm, spine, [0.03] * 7, sides=4, mat=2)
        for i in range(1, 7):
            t = (spine[i] - spine[i - 1]).normalized()
            side = t.cross(Vector((0, 0, 1)))
            side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
            for s in (-1, 1):
                _leaf(bm, spine[i], (side * s * 0.4 + t).normalized(), t * 0.3, 0.4, 0.02, 2)
    if rnd.random() < 0.5:                                                        # date clusters
        for k in range(rnd.randint(2, 5)):
            az = rnd.uniform(0, 6.28)
            c = top + Vector((math.cos(az) * 0.5, math.sin(az) * 0.5, -0.6))
            r = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.22)
            for v in r["verts"]:
                v.co = c + Vector((v.co.x, v.co.y, v.co.z * 1.8))
            for fc in {f for v in r["verts"] for f in v.link_faces}:
                fc.material_index = 3
    o = _obj(f"palm{seed}", bm, [bark_material(), frond_material(), dead_frond_material(),
                                 _principled("dates", (0.55, 0.22, 0.05), 0.45)])
    return o


# ---------------------------------------------------------------- broadleaf trees
def tree(seed, kind="acacia"):
    """acacia (Vachellia nilotica): a short trunk, spreading limbs, a flat umbrella crown;
    sycamore fig: a thick trunk, a broad dense dome. Foliage = noise-holed blobs at the branch tips."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    acacia = kind == "acacia"
    H = rnd.uniform(4.0, 7.0) if acacia else rnd.uniform(7.0, 11.0)
    trunk_h = H * (0.35 if acacia else 0.4)
    r0 = rnd.uniform(0.16, 0.24) if acacia else rnd.uniform(0.35, 0.55)
    base = Vector((0, 0, 0))
    tips = []

    def branch(p, d, length, r, depth):
        pts = [p + d * (length * i / 5) + Vector((rnd.uniform(-0.1, 0.1), rnd.uniform(-0.1, 0.1), 0)) * (i > 0) for i in range(6)]
        _tube(bm, pts, [r * (1 - 0.5 * i / 5) for i in range(6)], sides=7, mat=0)
        end = pts[-1]
        if depth == 0:
            tips.append(end)
            return
        for _ in range(rnd.randint(2, 3)):
            spread = 0.9 if acacia else 0.6
            nd = (d + Vector((rnd.uniform(-spread, spread), rnd.uniform(-spread, spread), rnd.uniform(-0.1, 0.35 if acacia else 0.6)))).normalized()
            if acacia:
                nd.z = min(nd.z, 0.45)
                nd.normalize()
            branch(end, nd, length * rnd.uniform(0.55, 0.8), r * 0.6, depth - 1)
    branch(base, Vector((rnd.uniform(-0.1, 0.1), rnd.uniform(-0.1, 0.1), 1)).normalized(), trunk_h, r0, 3)
    leaves = leaf_material(kind)
    top = max(t.z for t in tips)
    for t in tips:
        r = rnd.uniform(0.9, 1.6) if acacia else rnd.uniform(1.4, 2.4)
        res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)
        s_ = rnd.uniform(0, 50)
        for v in res["verts"]:
            v.co.z *= 0.45 if acacia else 0.8
            v.co *= 1.0 + 0.3 * noise.noise(v.co * 1.5 + Vector((s_, 0, 0)))
            v.co += Vector((t.x, t.y, (top - 0.2) if acacia else t.z))
        for fc in {f for v in res["verts"] for f in v.link_faces}:
            fc.material_index = 1
            fc.smooth = True
    return _obj(f"{kind}{seed}", bm, [bark_material(), leaves])


# ---------------------------------------------------------------- papyrus, crops
def papyrus(seed):
    rnd = random.Random(seed)
    bm = bmesh.new()
    for s in range(rnd.randint(14, 26)):
        a, r = rnd.uniform(0, 6.28), rnd.uniform(0, 0.5)
        b = Vector((r * math.cos(a), r * math.sin(a), 0))
        h = rnd.uniform(1.8, 3.2)
        tilt = Vector((math.cos(a), math.sin(a), 0)) * rnd.uniform(0.05, 0.4)
        top = b + tilt + Vector((0, 0, h))
        _tube(bm, [b, b + tilt * 0.3 + Vector((0, 0, h * 0.5)), top], [0.012, 0.009, 0.006], sides=3, mat=0)
        for k in range(rnd.randint(14, 22)):                                   # the umbrella of rays
            az = k * 2.39996
            d = Vector((math.cos(az), math.sin(az), rnd.uniform(-0.2, 0.6))).normalized()
            side = d.cross(Vector((0, 0, 1)))
            side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
            _leaf(bm, top, d, side, rnd.uniform(0.25, 0.4), 0.008, 1)
    return _obj(f"papyrus{seed}", bm, [_principled("papyrus_stem", (0.22, 0.34, 0.1), 0.5, sss=0.1, vary=0.15),
                                       _principled("papyrus_head", (0.3, 0.38, 0.12), 0.6, sss=0.1, vary=0.2)])


CROPS = {"wheat_ripe": ((0.78, 0.64, 0.30), (0.75, 1.05), True), "wheat_green": ((0.30, 0.45, 0.12), (0.6, 0.95), True),
         "young": ((0.33, 0.52, 0.14), (0.15, 0.35), False), "flax": ((0.28, 0.42, 0.16), (0.5, 0.8), False)}


def crop_patch(seed, kind="wheat_ripe", size=2.5, rows=True):
    """A size x size m patch of a crop (instanced edge to edge over a field)."""
    rnd = random.Random(seed)
    rgb, (h0, h1), ear = CROPS[kind]
    bm = bmesh.new()
    n = int(size * size * (55 if kind != "young" else 80))
    for i in range(n):
        if rows:
            x = (round(rnd.uniform(-size / 2, size / 2) / 0.22) * 0.22) + rnd.gauss(0, 0.025)
        else:
            x = rnd.uniform(-size / 2, size / 2)
        y = rnd.uniform(-size / 2, size / 2)
        h = rnd.uniform(h0, h1)
        a = rnd.uniform(0, 6.28)
        lean = Vector((math.cos(a), math.sin(a), 0)) * rnd.uniform(0.0, 0.12) * h
        b = Vector((x, y, 0))
        side = Vector((-math.sin(a), math.cos(a), 0)) * 0.006
        top = b + lean + Vector((0, 0, h))
        v = [bm.verts.new(b - side), bm.verts.new(b + side), bm.verts.new(top + side * 0.3), bm.verts.new(top - side * 0.3)]
        bm.faces.new(v)
        if ear:
            e = [bm.verts.new(top - side * 2), bm.verts.new(top + side * 2), bm.verts.new(top + side + Vector((0, 0, 0.09))),
                 bm.verts.new(top - side + Vector((0, 0, 0.09)))]
            f = bm.faces.new(e)
            f.material_index = 1
    ear_rgb = (min(1, rgb[0] * 1.1), min(1, rgb[1] * 1.05), rgb[2])
    return _obj(f"crop_{kind}{seed}", bm, [_principled(f"crop_{kind}", rgb, 0.55, sss=0.08, vary=0.15),
                                            _principled(f"ear_{kind}", ear_rgb, 0.5, vary=0.12)])


# ---------------------------------------------------------------- library + placement
def library(palms=6, acacias=3, sycamores=2, papyrus_n=3, crops=("wheat_green", "wheat_ripe", "young"), seed=0):
    """All variants in one instancing collection; returns (collection, {kind: [indices]})."""
    key = f"biome_{palms}_{acacias}_{sycamores}_{papyrus_n}_{'-'.join(crops)}_{seed}"
    if key in bpy.data.collections:
        col = bpy.data.collections[key]
        return col, {k: list(v) for k, v in col["kinds"].items()}
    items = [("palm", palm(seed + i)) for i in range(palms)]
    items += [("acacia", tree(seed + 100 + i, "acacia")) for i in range(acacias)]
    items += [("sycamore", tree(seed + 200 + i, "sycamore")) for i in range(sycamores)]
    items += [("papyrus", papyrus(seed + 300 + i)) for i in range(papyrus_n)]
    for c in crops:
        items += [(c, crop_patch(seed + 400 + k, c)) for k in range(2)]
    kinds = {}
    for i, (k, _) in enumerate(items):
        kinds.setdefault(k, []).append(i)
    col = instancing.variants(key, [o for _, o in items])
    col["kinds"] = kinds
    print(f"BIOME library: {', '.join(f'{k} x{len(v)}' for k, v in kinds.items())}", flush=True)
    return col, kinds


def grove(area, n, kinds, mix=None, seed=0, z=0.0, clump=0.7, keep_out=()):
    """n trees in natural clumps over area (x0, x1, y0, y1). mix: {kind: weight}."""
    rnd = random.Random(seed)
    mix = {k: w for k, w in (mix or {"palm": 1.0}).items() if k in kinds}
    centres = [(rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])) for _ in range(max(1, n // 12))]
    pts = []
    tries = 0
    while len(pts) < n and tries < n * 8:
        tries += 1
        if rnd.random() < clump:
            cx, cy = rnd.choice(centres)
            x, y = cx + rnd.gauss(0, 14), cy + rnd.gauss(0, 14)
        else:
            x, y = rnd.uniform(area[0], area[1]), rnd.uniform(area[2], area[3])
        if not (area[0] < x < area[1] and area[2] < y < area[3]) or any(r[0] < x < r[1] and r[2] < y < r[3] for r in keep_out):
            continue
        k = rnd.choices(list(mix), weights=list(mix.values()))[0]
        s = rnd.uniform(0.8, 1.2)
        pts.append((x, y, z, 0, 0, rnd.uniform(0, 6.28), s, s, s * rnd.uniform(0.9, 1.1), rnd.choice(kinds[k])))
    return pts


def cover(obj, rules, kinds, roi=None, patch=2.5, seed=0, z_offset=0.0):
    """Plant crop patches edge to edge over the faces of obj whose material index is in rules
    ({index: kind}); roi (x0, x1, y0, y1) limits it to where the cameras look."""
    rnd = random.Random(seed)
    mw = obj.matrix_world
    pts = []
    for p in obj.data.polygons:
        kind = rules.get(p.material_index)
        if kind is None or kind not in kinds:
            continue
        vs = [mw @ obj.data.vertices[i].co for i in p.vertices]
        x0, x1 = min(v.x for v in vs), max(v.x for v in vs)
        y0, y1 = min(v.y for v in vs), max(v.y for v in vs)
        if roi and (x1 < roi[0] or x0 > roi[1] or y1 < roi[2] or y0 > roi[3]):
            continue
        zc = sum(v.z for v in vs) / len(vs) + z_offset
        rot = rnd.choice((0.0, math.pi / 2))
        x = x0 + patch / 2
        while x < x1 - patch * 0.3:
            y = y0 + patch / 2
            while y < y1 - patch * 0.3:
                if not roi or (roi[0] < x < roi[1] and roi[2] < y < roi[3]):
                    pts.append((x, y, zc, 0, 0, rot, 1, 1, rnd.uniform(0.85, 1.15), rnd.choice(kinds[kind])))
                y += patch
            x += patch
    return pts
