"""The prop library of an Old Kingdom work site and the helpers that scatter it.

props() builds one instance collection (VSETS["props"]) of procedural pieces (rope coils, levers, log rollers,
ramp sleepers, posts, wedges, water jars, jugs, baskets, bread moulds, mallets, dolerite pounders, stone-chip
and gypsum heaps, reed mats, reed sun shelters, reed/papyrus clumps) plus real models when they load
(Sketchfab CC0/CC BY museum scans, AI-reconstructed museum objects when the project allows them, Poly Haven
CC0 baskets, vases, bowls, mallet, log pile, brush), and kind -> indices (VSETS["props_kinds"]).

    col, K = props()
    pts = camp_points((x0, x1, y0, y1), 70, rnd, avoid=path)          # clusters of tools, jars, baskets...
    pts += features(area, rnd, shelters=3, heaps=2, jars_station=1)    # shelters, spoil heaps, water stations
    scatter_place("camp", col, pts)                                     # one instancer per 60 m cell
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

from ... import camps, instancing
from ._base import CONFIG, FOOTPRINTS, VSETS, log, mat_basic, mat_varied, rng
from .materials import M_bark, M_core, M_gypsum, M_jar, M_reed, M_wood, rope_fibre
from worldkit.modeling import tag as _tag_asset  # noqa: E402  (asset stage: live deepening)

instancer = instancing.instancer
_gn_group = instancing.group_with_base
_variant_collection = instancing.variants


def scatter_place(name, col, pts, cell=60.0):
    """Ground-level instances split into cells (one object each), so each cell can be dropped onto the terrain
    by its own centre. Points inside FOOTPRINTS are skipped."""
    return instancing.instancer_cells(name, col, pts, cell=cell, keep_out=FOOTPRINTS)


# ---------------------------------------------------------------- procedural geometry
def _lathe_bm(prof, segs=16):
    bm = bmesh.new()
    rows = [[bm.verts.new((r * math.cos(2 * math.pi * k / segs), r * math.sin(2 * math.pi * k / segs), z)) for k in range(segs)]
            for r, z in prof]
    for a, b in zip(rows[:-1], rows[1:]):
        for k in range(segs):
            bm.faces.new((a[k], a[(k + 1) % segs], b[(k + 1) % segs], b[k]))
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    return bm


def _tube_bm(bm, pts, r, sides=6, caps=True):
    """A tube of radius r along pts; caps=True closes both ends (an open end seen end-on reads as a hollow pipe)."""
    pts = [Vector(p) for p in pts]
    rings = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        a = t.cross(Vector((0, 0, 1)))
        if a.length < 1e-4:
            a = t.cross(Vector((1, 0, 0)))
        a.normalize()
        b = t.cross(a)
        rings.append([bm.verts.new(p + (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r)
                      for k in range(sides)])
    for ra, rb in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            bm.faces.new((ra[k], ra[(k + 1) % sides], rb[(k + 1) % sides], rb[k]))
    if caps and len(rings) > 1 and (pts[0] - pts[-1]).length > r:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])


def _cyl_bm(L, r, segs=10, axis="X"):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r * 0.92, depth=L)
    if axis == "X":
        bmesh.ops.rotate(bm, verts=list(bm.verts), cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
        bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, 0, r))
    else:
        bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0, 0, L / 2))
    for v in bm.verts:                                          # a little crooked, like a real pole
        v.co.y += 0.02 * math.sin(v.co.x * 1.3) if axis == "X" else 0.0
    return bm


def _heap_bm(rnd, flat=0.35):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    off = Vector((rnd.uniform(0, 50), rnd.uniform(0, 50), 0))
    for v in bm.verts:
        n = noise.noise(v.co * 1.7 + off)
        v.co *= 1.0 + 0.25 * n
        v.co.z = max(0.0, v.co.z) * flat
    for f in bm.faces:
        f.smooth = True
    return bm


def _obj(name, bm, mat, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if mat:
        me.materials.append(mat)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    return bpy.data.objects.new(name, me)


# ---------------------------------------------------------------- real models
POLYHAVEN_PROPS = {"basket": ["wicker_basket_01", "wicker_basket_02"],
                   "jar": ["ceramic_vase_01", "ceramic_vase_03", "ceramic_vase_04", "antique_ceramic_vase_01"],
                   "bowl": ["wooden_bowl_01", "wooden_bowl_02"],
                   "tool": ["wooden_hammer_01"],
                   "logpile": ["dead_tree_trunk"],
                   "brush": ["dry_branches_medium_01"]}


# real models whose shape fits the period but whose finish does not (Poly Haven's vases are white glazed
# porcelain): their materials are replaced by the kit's period material for the kind
PERIOD_MATERIALS = {"jar": M_jar}


def _polyhaven_props():
    """Poly Haven models (CC0), each joined into one mesh at the origin, sitting on z = 0. Skipped offline."""
    wanted = POLYHAVEN_PROPS
    out = {}
    try:
        from worldkit import polyhaven as ph
    except Exception as e:
        log(f"poly haven props skipped ({e})")
        return out
    tmp = bpy.data.collections.new("ph_tmp")
    for kind, ids in wanted.items():
        for aid in ids:
            try:
                new = ph.model(aid, "1k", tmp)
            except Exception as e:
                log(f"  {aid} skipped ({type(e).__name__})")
                continue
            meshes = [o for o in new if o.type == "MESH"]
            if not meshes:
                continue
            bm = bmesh.new()
            mats = []
            for o in meshes:
                b2 = bmesh.new()
                b2.from_mesh(o.data)
                b2.transform(o.matrix_world)
                base = len(mats)
                for m in o.data.materials:
                    mats.append(m)
                for f in b2.faces:
                    f.material_index += base
                tme = bpy.data.meshes.new("t")
                b2.to_mesh(tme)
                b2.free()
                bm.from_mesh(tme)
                bpy.data.meshes.remove(tme)
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            bmesh.ops.translate(bm, verts=list(bm.verts), vec=(-(min(xs) + max(xs)) / 2, -(min(ys) + max(ys)) / 2, -min(zs)))
            me = bpy.data.meshes.new(aid)
            bm.to_mesh(me)
            bm.free()
            for m in mats:
                me.materials.append(m)
            if kind in PERIOD_MATERIALS:                       # glazed / modern finishes -> period ones
                me.materials.clear()
                me.materials.append(PERIOD_MATERIALS[kind]())
                for p in me.polygons:
                    p.material_index = 0
            o = bpy.data.objects.new(aid, me)
            if len(me.polygons) > 4000:
                tmpc = bpy.context.scene.collection
                tmpc.objects.link(o)
                ph.decimate(o, 4000 if kind != "logpile" else 6000)
                tmpc.objects.unlink(o)
            out.setdefault(kind, []).append(o)
            for x in new:
                bpy.data.objects.remove(x, do_unlink=True)
    bpy.data.collections.remove(tmp)
    log(f"poly haven props: {sum(len(v) for v in out.values())} models")
    return out


SKETCHFAB_PROPS = [                                              # CC0 museum scans first, then CC BY (needs a credit)
    ("jar", "cef5cab281b8423f9abdf11b420aeb83", dict(height=0.72, max_polys=20000, name="sf_storage_jar")),
    ("jar", "f64c57d647324140add058dcbcafccf9", dict(height=0.32, max_polys=15000, name="sf_travertine_jar")),
    ("quern", "5dd8cde3ed094770a92f1552a0b5853d", dict(length=0.62, max_polys=15000, name="sf_saddle_quern")),
    ("jar", "f53afbe2077a4c12bc7e13dffeac11f1", dict(height=0.62, max_polys=20000, name="sf_pottery")),
    ("jar", "4bb5d53be21d4cbd9bf39fc4a8043cac", dict(height=0.55, max_polys=8000, name="sf_vase")),
    ("basket", "81b9a15bbb284add917056520897d6a4", dict(height=0.8, max_polys=15000, name="sf_baskets")),
    ("basket", "7c30d436083045be803ea11b3ce22271", dict(height=0.32, max_polys=10000, name="sf_basket")),
    ("donkey", "2b4086035df94d9e88fd0f18d34b3872", dict(height=1.5, max_polys=25000, name="sf_donkey")),
]
# AI-reconstructed from CC0 museum photos of real Old Kingdom objects (scripts/gen3d.sh on the GPU machine);
# loaded only when the project sets WORLDKIT_ALLOW_AI=1 and the models were generated
GEN3D_PROPS = [
    ("jar", "chicago_129964_jar", dict(height=0.55, max_polys=20000)),                        # Old Kingdom jar
    ("jar", "cleveland_101374_squat_jar_with_lug_handles", dict(height=0.38, max_polys=20000)),
    ("bowl", "chicago_130073_bowl", dict(length=0.32, max_polys=12000)),                      # Old Kingdom bowl
    ("bowl", "cleveland_152161_spouted_bowl", dict(length=0.3, max_polys=12000)),             # Dynasty 4
    ("tool", "chicago_136378_mortar_and_pestle", dict(length=0.36, max_polys=12000)),
    ("headrest", "cleveland_94073_headrest_of_irut", dict(height=0.21, max_polys=12000)),     # Dynasties 5-6
]


# ---------------------------------------------------------------- the library
def props():
    """The prop library (procedural + real models) and kind -> instance indices. Built once per scene."""
    if "props" in VSETS:
        return VSETS["props"], VSETS["props_kinds"]
    rnd = rng("props")
    wood, bark, reed, jar = M_wood(), M_bark(), M_reed(), M_jar()
    items = []                                                  # (kind, object)
    for _ in range(2):                                          # rope coils: loose, uneven, a loop piled on top
        bm = bmesh.new()
        pts, turns = [], rnd.uniform(3.0, 4.5)
        off = Vector((rnd.uniform(0, 50), rnd.uniform(0, 50), 0.0))
        nt_ = int(turns * 24)
        for i in range(nt_):
            a = i / 24 * 2 * math.pi
            r = (0.1 + 0.22 * i / nt_) * (1.0 + 0.18 * noise.noise(Vector((math.cos(a), math.sin(a), i / 40.0)) + off))
            z = 0.024 + 0.035 * max(0.0, noise.noise(Vector((i / 9.0, 0.0, 0.0)) + off)) + 0.045 * (i > nt_ - 30)
            pts.append((r * math.cos(a), r * math.sin(a), z))
        pts.append((pts[-1][0] * 1.6 + 0.1, pts[-1][1] * 1.6, 0.025))    # the free end runs off along the ground
        _tube_bm(bm, pts, 0.022, 7)
        items.append(("coil", _obj("coil", bm, rope_fibre(), True)))
    for L in (3.2, 3.9):                                        # levers (lying)
        items.append(("lever", _obj("lever", _cyl_bm(L, 0.065), wood, True)))
    for L in (2.0, 2.6):                                        # log rollers
        items.append(("log", _obj("roller", _cyl_bm(L, 0.13, 12), bark, True)))
    for L in (14.4, 14.4):                                      # ramp sleepers (across a 14.4 m lane)
        items.append(("sleeper", _obj("sleeper", _cyl_bm(L, 0.15, 12), bark, True)))
    for H in (1.6, 1.9):                                        # posts
        items.append(("post", _obj("post", _cyl_bm(H, 0.11, 10, axis="Z"), bark, True)))
    bm = bmesh.new()                                            # wedge
    vs = [bm.verts.new(p) for p in ((-0.15, -0.06, 0), (0.15, -0.06, 0), (0.15, 0.06, 0), (-0.15, 0.06, 0), (-0.15, -0.06, 0.1), (-0.15, 0.06, 0.1))]
    for f in ((0, 3, 2, 1), (0, 1, 4), (3, 5, 2), (0, 4, 5, 3), (1, 2, 5, 4)):
        bm.faces.new([vs[i] for i in f])
    items.append(("wedge", _obj("wedge", bm, wood)))
    # zir (storage / water jar): narrow foot, full belly, a clear neck and a rolled rim (preview: a neckless egg)
    items.append(("jar", _obj("zir", _lathe_bm([(0.0, 0.0), (0.05, 0.0), (0.20, 0.12), (0.28, 0.34), (0.28, 0.50),
                                                  (0.21, 0.64), (0.115, 0.72), (0.095, 0.79), (0.10, 0.85), (0.135, 0.875),
                                                  (0.13, 0.895), (0.09, 0.89), (0.08, 0.83)]), jar, True)))
    items.append(("jar", _obj("jug", _lathe_bm([(0.0, 0.0), (0.06, 0.0), (0.14, 0.12), (0.15, 0.26), (0.08, 0.36), (0.05, 0.42),
                                                  (0.065, 0.45), (0.05, 0.45)]), jar, True)))
    items.append(("basket", _obj("basket", _lathe_bm([(0.0, 0.0), (0.20, 0.0), (0.30, 0.10), (0.33, 0.24), (0.31, 0.24), (0.28, 0.11), (0.18, 0.02), (0.0, 0.02)], 20), reed, True)))
    items.append(("mould", _obj("mould", _lathe_bm([(0.0, 0.0), (0.16, 0.0), (0.13, 0.12), (0.09, 0.28), (0.0, 0.30)]), jar, True)))
    items.append(("tool", _obj("mallet", _lathe_bm([(0.0, 0.0), (0.05, 0.0), (0.065, 0.12), (0.06, 0.2), (0.022, 0.21), (0.02, 0.42), (0.0, 0.42)]), wood, True)))
    o = items[-1][1]
    o.data.transform(Matrix.Translation((0, 0, 0.065)) @ Matrix.Rotation(math.pi / 2, 4, "Y"))
    from .materials import dolerite
    dol = dolerite()
    for _ in range(2):                                          # dolerite pounders (smooth, worn round)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.13)
        for v in bm.verts:
            v.co *= rnd.uniform(0.85, 1.1)
            v.co.z += 0.11
        items.append(("pounder", _obj("pounder", bm, dol, True)))
    for _ in range(2):
        items.append(("heap", _obj("chips_heap", _heap_bm(rnd), M_core(), True)))
    items.append(("gypsum", _obj("gypsum_heap", _heap_bm(rnd, 0.45), M_gypsum(), True)))
    items.append(("mat", _obj("mat_roll", _cyl_bm(1.8, 0.16, 12), reed, True)))
    for k in range(2):                                          # reed sun shelters
        bm = bmesh.new()
        W_, D_, H_ = (3.2, 2.6, 2.25) if k == 0 else (4.4, 3.0, 2.4)
        for x in (-W_ / 2, W_ / 2):
            for y in (-D_ / 2, D_ / 2):
                h = H_ + (0.25 if y < 0 else -0.05)
                c = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.06, radius2=0.05, depth=h)
                bmesh.ops.translate(bm, verts=c["verts"], vec=(x, y, h / 2))
        for y in (-D_ / 2, D_ / 2):                              # the two beams the mat lies on
            c = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.05, radius2=0.05, depth=W_ + 0.3)
            bmesh.ops.rotate(bm, verts=c["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
            bmesh.ops.translate(bm, verts=c["verts"], vec=(0, y, H_ + (0.25 if y < 0 else -0.05) + 0.03))
        post_faces = len(bm.faces)
        # the reed mat: sagging between the beams, leaning to the back, frayed and uneven at its edges (preview:
        # a flat tilted slab on four legs read as a picnic table / a solar panel from the crane)
        g = bmesh.ops.create_grid(bm, x_segments=10, y_segments=7, size=0.5)
        for v in g["verts"]:
            u, w_ = v.co.x * 2, v.co.y * 2                           # -1..1
            edge = max(abs(u), abs(w_)) > 0.99
            x = u * (W_ + 0.7) / 2 + (rnd.uniform(-0.14, 0.14) if edge else 0.0)
            y = w_ * (D_ + 0.6) / 2 + (rnd.uniform(-0.12, 0.12) if edge else 0.0)
            sag = -0.14 * (1 - u * u) * (1 - min(1.0, (w_ * D_ / (D_ + 0.6)) ** 2))
            v.co = (x, y, H_ + 0.13 - 0.15 * w_ + sag + rnd.uniform(-0.02, 0.02))
        for i, f in enumerate(bm.faces):
            f.material_index = 0 if i < post_faces else 1
        o = _obj("shelter", bm, bark)
        o.data.materials.append(reed)
        items.append(("shelter", o))
    rg = mat_varied("reed_green", (0.20, 0.27, 0.08), 0.55, var=0.35, scale=9.0, sss=0.15, sss_rgb=(0.5, 0.7, 0.2))
    rd = mat_varied("reed_dry", (0.46, 0.38, 0.20), 0.7, var=0.3, scale=9.0)
    for k in range(3):                                           # reed / papyrus clumps for the shores
        bm = bmesh.new()
        dry_faces = []
        for b in range(rnd.randint(26, 40)):
            a, r = rnd.uniform(0, 6.28), rnd.uniform(0, 0.4)
            base = Vector((r * math.cos(a), r * math.sin(a), 0.0))
            h = rnd.uniform(0.9, 2.3)
            lean = Vector((math.cos(a), math.sin(a), 0.0)) * rnd.uniform(0.05, 0.45)
            w = rnd.uniform(0.012, 0.028)
            side = Vector((-math.sin(a), math.cos(a), 0.0)) * w
            pts = [base + lean * (u * u) + Vector((0, 0, h * u)) for u in (0.0, 0.35, 0.7, 1.0)]
            row = []
            for i, p in enumerate(pts):
                f = 1.0 - i / 3.0
                row.append((bm.verts.new(p - side * f), bm.verts.new(p + side * f)))
            for i in range(3):
                fc = bm.faces.new((row[i][0], row[i][1], row[i + 1][1], row[i + 1][0]))
                if b % 4 == 0:
                    dry_faces.append(fc)
        for fc in dry_faces:
            fc.material_index = 1
        o = _obj("reeds", bm, rg, True)
        o.data.materials.append(rd)
        items.append(("reed", o))
    sf = CONFIG["sketchfab_props"]
    for kind, uid, kw in (SKETCHFAB_PROPS if sf is None else sf):     # real models (Sketchfab, licence-checked, credited)
        try:
            from worldkit import assets
            items.append((kind, assets.model(uid, **kw)))
        except Exception as e:
            log(f"sketchfab {kind} {uid[:8]} skipped ({type(e).__name__}: {e})")
    g3 = CONFIG["gen3d_props"]
    g3 = GEN3D_PROPS if g3 is None else g3
    try:                                                          # AI-reconstructed museum objects, if generated
        from worldkit import gen3d
        if gen3d.allowed():
            have = set(gen3d.available())
            for kind, name, kw in g3:
                if name in have:
                    items.append((kind, gen3d.model(name, **kw)))
            log(f"gen3d: {len([n for _, n, _ in g3 if n in have])}/{len(g3)} museum objects available")
    except Exception as e:
        log(f"gen3d props skipped ({type(e).__name__}: {e})")
    for kind, objs in _polyhaven_props().items():
        for o in objs:
            items.append((kind, o))
    kinds = {}
    for i, (k, _) in enumerate(items):
        kinds.setdefault(k, []).append(i)
    col = _variant_collection("props", [o for _, o in items])
    VSETS["props"], VSETS["props_kinds"] = col, kinds
    _tag_asset(list(col.all_objects), "egypt_ok.props")
    return col, kinds


# ---------------------------------------------------------------- camps
CAMP = camps.MIX                  # what a work area holds: (kind, relative weight, scale range)


def camp_points(area, n, rnd, z=0.0, mix=CAMP, avoid=None, keep=None):
    """n props scattered in clusters over area (x0, x1, y0, y1)."""
    col, K = props()
    return camps.clutter(area, n, rnd, K, mix=mix, z=z, avoid=avoid, keep=keep)


def features(area, rnd, z=0.0, shelters=0, heaps=0, gypsum=0, jars_station=0, avoid=None):
    """Reed shelters with jars and baskets in their shade, stone-chip spoil heaps, gypsum heaps, rows of big
    water jars (for wetting the sand)."""
    col, K = props()
    return camps.features(area, rnd, K, z=z, shelters=shelters, heaps=heaps, gypsum=gypsum, jars_station=jars_station, avoid=avoid)
