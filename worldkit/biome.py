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
                    _leaf(bm, prev + (p - prev) * ((k + 0.5) / 3), d, t * 0.5, ll * (1.0 - 0.06 * k), 0.06, 1)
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
    # foliage: every branch tip carries a cluster of small, irregular clumps (5-9) spread around it, with gaps
    # between clusters where the limbs and the sky show through; one smooth ball per tip read as a lollipop
    for t in tips:
        R = rnd.uniform(1.0, 1.7) if acacia else rnd.uniform(1.5, 2.5)
        c0 = Vector((t.x, t.y, (top - 0.25 + rnd.uniform(-0.25, 0.15)) if acacia else t.z))
        for _ in range(rnd.randint(5, 9)):
            off = Vector((rnd.gauss(0, 0.55), rnd.gauss(0, 0.55), rnd.gauss(0, 0.25 if acacia else 0.45))) * R
            r = R * rnd.uniform(0.32, 0.55)
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r)
            s_ = rnd.uniform(0, 50)
            for v in res["verts"]:
                v.co.z *= 0.5 if acacia else 0.8
                v.co *= 1.0 + 0.45 * noise.noise(v.co * 2.2 + Vector((s_, 0, 0)))
                v.co += c0 + off
            for fc in {f for v in res["verts"] for f in v.link_faces}:
                fc.material_index = 1
                fc.smooth = False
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


# linear albedos of the plants (a lit green leaf is ~0.1, not the 0.3-0.5 lime of a lawn in sRGB terms)
CROPS = {"wheat_ripe": ((0.50, 0.40, 0.19), (0.75, 1.05), True), "wheat_green": ((0.10, 0.155, 0.045), (0.6, 0.95), True),
         "young": ((0.12, 0.18, 0.055), (0.15, 0.35), False), "flax": ((0.09, 0.13, 0.05), (0.5, 0.8), False)}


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


# ---------------------------------------------------------------- farmland
# (material name, crop colour, cover 0..1 (soil shows between the rows), row spacing m, weight). Linear albedos:
# a green cereal canopy is dark (~0.1), never the lime of a lawn; fallow is ploughed silt.
FIELD_KINDS = [("crop_green", (0.075, 0.115, 0.035), 0.92, 0.25, 5), ("crop_young", (0.10, 0.15, 0.045), 0.45, 0.35, 3),
               ("crop_ripe", (0.40, 0.31, 0.14), 0.95, 0.22, 2), ("silt", (0.15, 0.11, 0.075), 0.0, 0.7, 2),
               ("crop_dark", (0.05, 0.085, 0.03), 0.95, 0.3, 2)]
SOIL = (0.16, 0.115, 0.08)


def crop_material(name, rgb, cover=0.9, rows=0.3, soil=SOIL):
    """A field seen from 20 m to 3 km: crop rows over silt (cover = how much of the soil the crop hides), a
    per-parcel tone and row direction (face attribute 'shade'), slow patches of lusher and thinner growth,
    fine leaf noise, furrow bump. Object-space, no UVs."""
    m = bpy.data.materials.get(name)
    if m is not None and m.get("wk_crop"):
        return m
    m = m or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    b = N.new("ShaderNodeBsdfPrincipled")
    L.new(b.outputs[0], out.inputs["Surface"])
    tc = N.new("ShaderNodeTexCoord")
    sh = N.new("ShaderNodeAttribute")
    sh.attribute_name = "shade"

    def mth(op, a, c=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        for k, v in enumerate((a, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L.new(v, n.inputs[k])
        return n.outputs[0]

    def nz(scale, detail=4.0, vec=None):
        n = N.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        L.new(vec or tc.outputs["Object"], n.inputs["Vector"])
        return n.outputs["Fac"]
    # rows: along x or y per parcel (shade > 1 -> along y), spacing `rows`
    rot = N.new("ShaderNodeVectorRotate")
    rot.rotation_type = "Z_AXIS"
    L.new(tc.outputs["Object"], rot.inputs["Vector"])
    L.new(mth("MULTIPLY", mth("GREATER_THAN", sh.outputs["Fac"], 1.0), math.pi / 2), rot.inputs["Angle"])
    wv = N.new("ShaderNodeTexWave")
    wv.wave_type = "BANDS"
    wv.bands_direction = "X"
    wv.inputs["Scale"].default_value = 1.0 / max(0.05, rows)
    wv.inputs["Distortion"].default_value = 0.4
    wv.inputs["Detail Scale"].default_value = 2.0
    L.new(rot.outputs["Vector"], wv.inputs["Vector"])
    row = wv.outputs["Fac"]
    patch = nz(0.045, 3.0)                                       # 20-40 m patches: lusher / thinner
    cov = mth("ADD", mth("MULTIPLY", mth("SUBTRACT", patch, 0.5), 0.6), cover)
    crop_here = N.new("ShaderNodeMapRange")                      # crop where the row profile beats (1 - cover)
    L.new(row, crop_here.inputs["Value"])
    L.new(mth("SUBTRACT", 1.0, cov), crop_here.inputs["From Min"])
    L.new(mth("ADD", mth("SUBTRACT", 1.0, cov), 0.12), crop_here.inputs["From Max"])
    fine = nz(6.0, 6.0)
    ccol = N.new("ShaderNodeHueSaturation")                      # crop colour x tone (parcel, patches, leaves)
    ccol.inputs["Color"].default_value = (*rgb, 1)
    tone = mth("MULTIPLY", mth("ADD", mth("MULTIPLY", mth("FRACT", sh.outputs["Fac"]), 0.35), 0.82),
               mth("ADD", mth("MULTIPLY", patch, 0.35), mth("ADD", mth("MULTIPLY", fine, 0.25), 0.62)))
    L.new(tone, ccol.inputs["Value"])
    scol = N.new("ShaderNodeHueSaturation")
    scol.inputs["Color"].default_value = (*soil, 1)
    L.new(mth("ADD", mth("MULTIPLY", nz(1.5, 5.0), 0.4), 0.8), scol.inputs["Value"])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(crop_here.outputs["Result"], mix.inputs[0])
    L.new(scol.outputs["Color"], mix.inputs[6])
    L.new(ccol.outputs["Color"], mix.inputs[7])
    L.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    b.inputs["Sheen Weight"].default_value = 0.3 if cover > 0 else 0.0
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.35
    bp.inputs["Distance"].default_value = 0.06
    L.new(mth("ADD", row, mth("MULTIPLY", fine, 0.3)), bp.inputs["Height"])
    L.new(bp.outputs["Normal"], b.inputs["Normal"])
    m["wk_crop"] = 1
    return m


def rect_minus(r, holes):
    """Axis-aligned rectangle r (x0, x1, y0, y1) minus the rectangles `holes`: a list of disjoint rectangles."""
    out = [r]
    for h in holes:
        nxt = []
        for (x0, x1, y0, y1) in out:
            hx0, hx1, hy0, hy1 = max(x0, h[0]), min(x1, h[1]), max(y0, h[2]), min(y1, h[3])
            if hx0 >= hx1 or hy0 >= hy1:
                nxt.append((x0, x1, y0, y1))
                continue
            if y0 < hy0:
                nxt.append((x0, x1, y0, hy0))
            if hy1 < y1:
                nxt.append((x0, x1, hy1, y1))
            if x0 < hx0:
                nxt.append((x0, hx0, hy0, hy1))
            if hx1 < x1:
                nxt.append((hx1, x1, hy0, hy1))
        out = nxt
    return [q for q in out if q[1] - q[0] > 0.5 and q[3] - q[2] > 0.5]


def water_rects(scene=None, pad=3.0, match=None):
    """World-space bounds (x0, x1, y0, y1), grown by `pad`, of the scene's water surfaces: objects with a
    'wk_river' property, or whose first material name matches match(name) (default: water/river/nile/canal/sea)."""
    from mathutils import Vector as V
    scene = scene or bpy.context.scene
    match = match or (lambda n: any(k in n.lower() for k in ("water", "river", "nile", "canal", "sea", "lake")))
    out = []
    for o in scene.objects:
        if o.type != "MESH" or o.name.endswith(("_bank", "_wake", "_wetbank", "_reeds")):
            continue
        m = o.active_material
        if o.get("wk_river") is None and not (m and match(m.name)):
            continue
        cs = [o.matrix_world @ V(c) for c in o.bound_box]
        out.append((min(c.x for c in cs) - pad, max(c.x for c in cs) + pad, min(c.y for c in cs) - pad, max(c.y for c in cs) + pad))
    return out


def fields(name, area, seed=0, keep_out=(), z=0.15, kinds=None, parcel=(30.0, 80.0), depth=(22.0, 48.0),
           path=(0.8, 2.0), base=True):
    """Irregular farmland parcels over `area` (x0, x1, y0, y1) as one mesh, never inside `keep_out` rectangles
    (water, monuments: parcels are trimmed, not dropped). Material slots follow `kinds` (FIELD_KINDS: crop,
    young crop, ripe, fallow silt, dark); base=True also lays bare silt (slot 3) between the parcels, so paths
    and ditches read as farm earth, not desert. Face attribute 'shade': parcel tone (fraction) and row
    direction (> 1: rows along y)."""
    kinds = kinds or FIELD_KINDS
    rnd = random.Random(seed + int(area[0]) * 7 + int(area[2]))
    bm = bmesh.new()
    shade = bm.faces.layers.float.new("shade")

    def quad(x0, x1, y0, y1, zz, mi, sv, jit=0.0):
        js = [(rnd.uniform(0, jit), rnd.uniform(0, jit)) for _ in range(4)]
        vs = [bm.verts.new(v) for v in ((x0 + js[0][0], y0 + js[0][1], zz), (x1 - js[1][0], y0 + js[1][1], zz),
                                        (x1 - js[2][0], y1 - js[2][1], zz), (x0 + js[3][0], y1 - js[3][1], zz))]
        f = bm.faces.new(vs)
        f.material_index = mi
        f[shade] = sv
        return f
    weights = [k[4] for k in kinds]
    y = area[2]
    n = 0
    while y < area[3]:
        dy = min(rnd.uniform(*depth), area[3] - y)
        x = area[0]
        while x < area[1]:
            dx = min(rnd.uniform(*parcel), area[1] - x)
            g = rnd.uniform(*path)
            mi = rnd.choices(range(len(kinds)), weights=weights)[0]
            sv = rnd.uniform(0.0, 0.99) + (1.0 if rnd.random() < 0.5 else 0.0)
            for (a0, a1, b0, b1) in rect_minus((x + g / 2, x + dx - g / 2, y + g / 2, y + dy - g / 2), keep_out):
                if a1 - a0 > 2.0 and b1 - b0 > 2.0:
                    quad(a0, a1, b0, b1, z, mi, sv, jit=min(2.5, 0.06 * min(a1 - a0, b1 - b0)))
                    n += 1
            x += dx
        y += dy
    if base:                                                     # farm earth under the paths and ditches
        for (a0, a1, b0, b1) in rect_minus(tuple(area), keep_out):
            quad(a0, a1, b0, b1, z - 0.04, 3, 0.5)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for k in kinds:
        me.materials.append(crop_material(k[0], k[1], cover=k[2], rows=k[3]))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["wk_fields"] = list(area)
    print(f"BIOME fields {name}: {n} parcels over {tuple(round(v) for v in area)}, {len(keep_out)} keep-out", flush=True)
    return ob


def clip_fields(ob, keep_out):
    """Trim an existing fields mesh (axis-aligned quads) out of `keep_out` rectangles (e.g. water added after
    the fields). Returns the number of faces changed."""
    if not keep_out:
        return 0
    M = ob.matrix_world
    inv = M.inverted()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    sl = bm.faces.layers.float.get("shade")
    changed, new = [], []
    for f in list(bm.faces):
        ws = [M @ v.co for v in f.verts]
        r = (min(v.x for v in ws), max(v.x for v in ws), min(v.y for v in ws), max(v.y for v in ws))
        if not any(h[0] < r[1] and h[1] > r[0] and h[2] < r[3] and h[3] > r[2] for h in keep_out):
            continue
        zz = sum(v.z for v in ws) / len(ws)
        for q in rect_minus(r, keep_out):
            new.append((q, zz, f.material_index, f[sl] if sl else 0.0))
        changed.append(f)
    bmesh.ops.delete(bm, geom=changed, context="FACES")
    sl = sl or bm.faces.layers.float.new("shade")
    for (x0, x1, y0, y1), zz, mi, sv in new:
        vs = [bm.verts.new(inv @ Vector(p)) for p in ((x0, y0, zz), (x1, y0, zz), (x1, y1, zz), (x0, y1, zz))]
        nf = bm.faces.new(vs)
        nf.material_index = mi
        nf[sl] = sv
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return len(changed)
