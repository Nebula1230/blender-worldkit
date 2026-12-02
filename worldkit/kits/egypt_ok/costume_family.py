"""Old Kingdom Egypt (c. 2560 BCE) families for worldkit.agents / worldkit.characters: women, children and elders.

    from worldkit import agents as AG
    from worldkit.kits.egypt_ok import costume_family as FAM
    BODIES = FAM.bodies("woman", 4, seed=1) + FAM.bodies("child", 3, seed=2) + FAM.bodies("elder_man", 2, seed=3)
    AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume_family", cache=..., version="fam1")
    # or one hero: worldkit.characters.cast("human", FAM.spec("woman", 7), costume=FAM)

A costume plugin with the same hooks as worldkit.kits.egypt_ok.costume (skin, prepare, head, dress, bake,
prop_mesh); men's kilts, heads and tools are delegated to it, so the two mix in one library.
Body spec keys read here (on top of the base costume's tone / head):
    kind      a worldkit.characters PRESETS kind (woman, girl, boy, child, toddler, elder_man, elder_woman...)
    garment   "dress" (women's linen sheath), "kilt", "short_kilt" (children), "none"; default from kind/age
    head      base styles ("shaved", "crop", "cloth", "wig") + "wig_long" (tripartite wig: cap, two front lappets
              over the shoulders, a back mass) + "sidelock" (shaved head, braided lock of youth on the right)
    grey      0..1: greyed hair (elders)
    dress_top "armpit" (default: chest covered) or "bust" (under the breasts, as in tomb paintings)
    hem       "calf" (working women, default) or "ankle"
Extra prop meshes: basket (carried on the head or at the hip), bread_mould (conical bread pot, bedja).
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

from worldkit import agents as AG
from worldkit.kits.egypt_ok import costume as BASE

N_DRESS = 12                                             # skirt bones around the dress below the hips
GREY = (0.33, 0.31, 0.29)                                # linear RGB of grey-white hair
FEMALE_TEX = ((0.5, "young_darkskinned_female_diffuse.png"), (0.64, "middleage_darkskinned_female_diffuse.png"),
              (9.0, "old_darkskinned_female_diffuse.png"))
FEMALE_KINDS = ("woman", "girl", "teen_girl", "elder_woman")
CHILD_AGE = 0.19                                         # MakeHuman age macro below ~11.5 years: a child


# ---------------------------------------------------------------- presets
KIT_DEFAULTS = {
    "woman":       dict(garment="dress", head="wig_long"),
    "teen_girl":   dict(garment="dress", head="wig_long"),
    "girl":        dict(garment="short_kilt", head="sidelock"),
    "boy":         dict(garment="short_kilt", head="sidelock"),
    "child":       dict(garment="short_kilt", head="sidelock"),
    "toddler":     dict(garment="short_kilt", head="sidelock"),
    "teen_boy":    dict(garment="kilt", head="crop"),
    "man":         dict(garment="kilt", head="crop"),
    "elder_man":   dict(garment="kilt", head="crop", grey=0.8),
    "elder_woman": dict(garment="dress", head="wig_long", grey=0.75, hem="ankle"),
}


def spec(kind, seed=0, **kw):
    """One body spec for this kit: worldkit.characters.human_spec + the kit's garment / head / tone defaults."""
    from worldkit import characters as CH
    rnd = random.Random(f"fam:{kind}:{seed}")
    d = dict(KIT_DEFAULTS.get(kind, {}))
    d.update(tone=rnd.randrange(len(BASE.TONES)))
    d.update(kw)
    return CH.human_spec(kind, seed, ancestry=d.pop("ancestry", "north_african"), **d)


def bodies(kind, n, seed=0, **kw):
    """n distinct specs of one kind (ages jittered within the kind's range)."""
    from worldkit import characters as CH
    base_years = CH.PRESETS[kind]["years"]
    rnd = random.Random(f"fam:{kind}:{seed}:ages")
    span = {"toddler": 1.5, "child": 2.5, "boy": 2.5, "girl": 2.5}.get(kind, 8.0)
    return [spec(kind, seed * 100 + i, age_years=max(2.0, base_years + rnd.uniform(-span, span)), **kw) for i in range(n)]


def _kind(sp):
    if sp.get("kind"):
        return sp["kind"]
    if sp["age"] < CHILD_AGE:
        return "child"
    return "woman" if sp.get("gender", 1.0) < 0.5 else "man"


def _opt(sp, key):
    return sp.get(key, KIT_DEFAULTS.get(_kind(sp), {}).get(key))


# ---------------------------------------------------------------- skin
def skin(name, sp):
    """The base costume's recoloured photographic skin; women and girls get MakeHuman's female textures."""
    sp.setdefault("tone", random.Random(name).randrange(len(BASE.TONES)))
    stubble = _opt(sp, "head") in ("shaved", "sidelock")
    m = BASE.skin_material(name, sp["age"], BASE.TONES[sp["tone"]], stubble)
    if sp.get("gender", 1.0) < 0.5 and m.use_nodes:
        fn = next(f for a, f in FEMALE_TEX if sp["age"] <= a)
        path = AG.mpfb()["AS"].find_asset_absolute_path(fn, "skins")
        tex = next((n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"), None)
        if path and tex is not None:
            tex.image = bpy.data.images.load(path, check_existing=True)
    return m


def prepare(body):
    BASE.prepare(body)


# ---------------------------------------------------------------- hair
def grey_material(m, amount):
    """A copy of hair material `m` greyed by `amount` (0..1)."""
    if not amount or m is None:
        return m
    name = f"{m.name}_grey{int(round(amount * 10))}"
    g = bpy.data.materials.get(name)
    if g:
        return g
    g = m.copy()
    g.name = name
    b = g.node_tree.nodes.get("Principled BSDF")
    if b is not None:
        c = b.inputs["Base Color"].default_value
        b.inputs["Base Color"].default_value = tuple(c[i] + (GREY[i] - c[i]) * amount for i in range(3)) + (1.0,)
        b.inputs["Roughness"].default_value = min(0.75, b.inputs["Roughness"].default_value + 0.12 * amount)
    return g


def _join(target, others):
    objs = [target] + [o for o in others if o is not None]
    if len(objs) > 1:
        with bpy.context.temp_override(active_object=target, object=target, selected_objects=objs,
                                       selected_editable_objects=objs):
            bpy.ops.object.join()
    return target


def _slab(bm, path, widths, thick, side, wave=0.0, seed=0):
    """A tapered slab of hair along `path` (points), `side` = the across direction; returns its faces."""
    rnd = random.Random(seed)
    rows = []
    n = len(path)
    for i, p in enumerate(path):
        t = i / (n - 1)
        w = widths[0] + (widths[1] - widths[0]) * t
        d = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]
        nrm = d.cross(side).normalized()
        bump = wave * math.sin(t * math.pi * 7 + rnd.random())
        rows.append([bm.verts.new(p + side * (sx * w / 2) + nrm * (sz * (thick / 2 + bump))) for sx, sz in
                     ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    faces = []
    for a, b in zip(rows[:-1], rows[1:]):
        for k in range(4):
            faces.append(bm.faces.new((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k])))
    faces.append(bm.faces.new(rows[0][::-1]))
    faces.append(bm.faces.new(rows[-1]))
    return faces


def _skinned(bm, name, body, mat, only=None):
    me = bpy.data.meshes.new(name)
    for f in bm.faces:
        f.smooth = True
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for cl in body["mesh"].users_collection:
        cl.objects.link(ob)
    me.materials.append(mat)
    AG.copy_weights(me, ob, body["mesh"], body["rig"], body["kd"], body["gname"], k=6, only=only)
    return ob


def long_wig(body):
    """Tripartite wig: the base costume's round wig cap, two front lappets falling over the collarbones and a back
    mass down to the shoulder blades (tiered: wavy bands), skinned like the head, neck and shoulders under it."""
    mesh, rig = body["mesh"], body["rig"]
    c, ez = body["center"], body["eye_z"]
    cap = BASE.head_shell(mesh, rig, "wig", c, ez, body["hv"], body["kd"], body["gname"], body["name"])
    sh = rig.data.bones[AG.bone_name(rig, "LeftArm")].head_local
    hw = max(abs(v.x - c.x) for v in body["hv"]) + 0.012                # head half-width (cap sits outside it)
    bm = bmesh.new()
    rnd = random.Random(body["seed"])
    bottom = sh.z - 0.09 - 0.03 * rnd.random()
    for s in (1, -1):                                                    # front lappets (MPFB faces -Y)
        top = Vector((c.x + s * hw * 0.9, c.y - 0.005, ez - 0.02))
        mid = Vector((c.x + s * (hw + 0.012), c.y - 0.03, ez - 0.10))
        low = Vector((c.x + s * (abs(sh.x - c.x) * 0.55), sh.y - 0.075, bottom))
        path = [top.lerp(mid, t / 3) for t in range(3)] + [mid.lerp(low, t / 5) for t in range(6)]
        _slab(bm, path, (0.05, 0.065), 0.022, Vector((1, 0, 0)), wave=0.002, seed=body["seed"] + s)
    back_top = Vector((c.x, c.y + hw * 0.95, ez - 0.01))
    back_low = Vector((c.x, sh.y + 0.10, bottom - 0.04))
    path = [back_top.lerp(back_low, t / 7) for t in range(8)]
    _slab(bm, path, (2 * hw * 0.95, 0.20), 0.03, Vector((1, 0, 0)), wave=0.003, seed=body["seed"])
    hair = cap.data.materials[0] if cap.data.materials else BASE.hair_material("wig")
    lap = _skinned(bm, f"wiglong_{body['name']}", body, hair,
                   only=lambda n: any(k in n for k in ("Head", "Neck", "Spine", "Shoulder", "Clavicle")))
    lap.parent = cap.parent
    return _join(cap, [lap])


def sidelock(body):
    """The braided lock of youth hanging from the right side of a shaved head (rigid on the head bone)."""
    mesh, rig = body["mesh"], body["rig"]
    c, ez = body["center"], body["eye_z"]
    hw = max(abs(v.x - c.x) for v in body["hv"])
    rnd = random.Random(body["seed"])
    root = Vector((c.x - hw * 0.92, c.y + 0.012, ez + 0.035))          # the character's right side is -X
    length = 0.13 + 0.06 * rnd.random()
    pts = []
    for i in range(14):
        t = i / 13
        curl = 0.03 * max(0.0, t - 0.75) / 0.25                          # the end curls forward / up
        pts.append(root + Vector((-0.012 * math.sin(math.pi * t), -0.01 * t - curl, -length * t + curl * 0.6)))
    bm = bmesh.new()
    segs = 8
    rings = []
    for i, p in enumerate(pts):
        t = i / (len(pts) - 1)
        r = (0.011 - 0.006 * t) * (1.0 + 0.18 * math.sin(i * math.pi))  # plaits: bulges along the braid
        rings.append([bm.verts.new(p + Vector((r * math.cos(2 * math.pi * k / segs), r * math.sin(2 * math.pi * k / segs) * 0.8, 0)))
                      for k in range(segs)])
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(segs):
            bm.faces.new((a[k], a[(k + 1) % segs], b[(k + 1) % segs], b[k]))
    bm.faces.new(rings[-1])
    me = bpy.data.meshes.new(f"sidelock_{body['name']}")
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(me.name, me)
    for cl in mesh.users_collection:
        cl.objects.link(ob)
    me.materials.append(BASE.hair_material("crop"))
    g = ob.vertex_groups.new(name=AG.bone_name(rig, "Head"))
    g.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    mod = ob.modifiers.new("arm", "ARMATURE")
    mod.object = rig
    ob.parent = rig
    return ob


def head(body):
    sp = body["spec"]
    style = _opt(sp, "head") or "shaved"
    if style == "wig_long":
        ob = long_wig(body)
    elif style == "sidelock":
        ob = sidelock(body)
    else:
        b2 = dict(body, spec=dict(sp, head=style))
        ob = BASE.head(b2)
    g = _opt(sp, "grey") or 0.0
    if ob is not None and g:
        ob.data.materials[0] = grey_material(ob.data.materials[0], g)
    return ob


# ---------------------------------------------------------------- garments
def _leg_colliders(body, pad=0.012, q=0.9):
    """Leg capsules (bone_a, bone_b, radius) from the body flesh around each leg bone (cloth collisions)."""
    rig, me, dom = body["rig"], body["mesh"], body["dom"]
    out = []
    for side in ("Left", "Right"):
        for a, b in (("UpLeg", "Leg"), ("Leg", "Foot")):
            ba, bb = AG.bone_name(rig, side + a), AG.bone_name(rig, side + b)
            A, Bp = rig.data.bones[ba].head_local, rig.data.bones[bb].head_local
            ab = Bp - A
            ds = sorted((v.co - (A + ab * ((v.co - A).dot(ab) / ab.length_squared))).length
                        for v, g in zip(me.data.vertices, dom)
                        if g == ba and 0.45 < (v.co - A).dot(ab) / ab.length_squared < 0.95)
            out.append((ba, bb, (ds[int(len(ds) * q)] if ds else 0.06) + pad))
    return out


def _torso_bone(n):
    n = n.lower()
    return not any(k in n for k in ("arm", "hand", "finger", "thumb"))


def sheath_dress(body, i):
    """Linen sheath dress from the armpits (or under the bust) to mid-calf (or the ankles) with two shoulder
    straps. Above the hips it follows the body; below, it hangs from N_DRESS skirt bones (sway and leg collisions
    baked by the base costume's bake hook). Returns (object, skirt bones, colliders)."""
    from worldkit import mocap
    rig, me, dom = body["rig"], body["mesh"], body["dom"]
    sp = body["spec"]
    B = rig.data.bones
    hips_b = AG.bone(rig, "Hips", "mixamorig:Hips")
    hips = hips_b.head_local
    sh = B[AG.bone_name(rig, "LeftArm")].head_local
    knee = B[AG.bone_name(rig, "LeftLeg")].head_local
    ankle = B[AG.bone_name(rig, "LeftFoot")].head_local
    top = sh.z - (0.085 if _opt(sp, "dress_top") != "bust" else 0.16) * (sh.z / 1.4)
    hem = (ankle.z + 0.07) if _opt(sp, "hem") == "ankle" else (knee.z + ankle.z) / 2
    cloth = [v.co.copy() for v, g in zip(me.data.vertices, dom) if g and _torso_bone(g)]
    RINGS, SEGS = 22, 72

    def ring(z, below):
        band = [co for co in cloth if abs(co.z - z) < 0.03 and abs(co.x - hips.x) < 0.3]
        cx = sum(co.x for co in band) / len(band) if band else hips.x
        cy = sum(co.y for co in band) / len(band) if band else hips.y
        rx = max((abs(co.x - cx) for co in band), default=0.15) + 0.012 + 0.03 * below
        ry = max((abs(co.y - cy) for co in band), default=0.11) + 0.014 + 0.03 * below
        return cx, cy, rx, ry

    zs = [top + (hem - top) * r / (RINGS - 1) for r in range(RINGS)]
    meas = [ring(z, max(0.0, (hips.z - z) / max(hips.z - hem, 1e-3))) for z in zs]
    for r in range(1, RINGS):                                            # below the hips the cloth falls straight
        if zs[r] < hips.z:
            cx, cy, rx, ry = meas[r]
            meas[r] = (cx, cy, max(rx, meas[r - 1][2]), max(ry, meas[r - 1][3]))
    r_hip = min(range(RINGS), key=lambda r: abs(zs[r] - (hips.z - 0.05)))
    heads, tails = [], []
    for j in range(N_DRESS):
        a = 2 * math.pi * j / N_DRESS - math.pi / 2
        cx, cy, rx, ry = meas[r_hip]
        heads.append((cx + rx * math.cos(a), cy + ry * math.sin(a), zs[r_hip]))
        cx, cy, rx, ry = meas[-1]
        tails.append((cx + rx * math.cos(a), cy + ry * math.sin(a), hem))
    skirt = mocap.add_skirt_bones(rig, hips_b.name, heads, tails, prefix="dress")
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    ang_l = bm.verts.layers.float.new("ag_ang")
    rnd = random.Random(i * 17 + 3)
    grid = []
    for r, z in enumerate(zs):
        cx, cy, rx, ry = meas[r]
        t = r / (RINGS - 1)
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            d = 0.004 * t * math.sin(6 * a + rnd.random()) + 0.003 * t * math.sin(11 * a + i)    # soft vertical folds
            v = bm.verts.new((cx + (rx + d) * math.cos(a), cy + (ry + d) * math.sin(a), z))
            v[hem_l] = t
            v[ang_l] = a
            row.append(v)
        grid.append(row)
    for r in range(RINGS - 1):
        for s in range(SEGS):
            bm.faces.new((grid[r][s], grid[r][(s + 1) % SEGS], grid[r + 1][(s + 1) % SEGS], grid[r + 1][s]))
    # straps: from the front top edge over each shoulder to the back top edge
    cx, cy, rx, ry = meas[0]
    for sgn in (1, -1):
        x = cx + sgn * min(rx * 0.45, abs(sh.x - cx) * 0.55)
        over = Vector((x, sh.y, sh.z + 0.03))
        pf, pb = Vector((x, cy - ry, top)), Vector((x, cy + ry, top))
        path = [pf.lerp(over, t / 5) for t in range(5)] + [over.lerp(pb, t / 5) for t in range(6)]
        rows = []
        for p in path:
            co, idx, _ = body["kd"].find(p)
            n = me.data.vertices[idx].normal
            q = co + n * 0.007 if (p - co).length < 0.08 else p
            row = [bm.verts.new(q + Vector((sgn * k * 0.018, 0, 0))) for k in (-1, 1)]
            for v in row:
                v[hem_l] = -0.1
                v[ang_l] = 0.0
            rows.append(row)
        for a_, b_ in zip(rows[:-1], rows[1:]):
            bm.faces.new((a_[0], a_[1], b_[1], b_[0]))
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = (math.atan2(co.y - hips.y, co.x - hips.x) * 0.2, co.z)
    mesh = bpy.data.meshes.new(f"dress_{rig.name}")
    bm.to_mesh(mesh)
    bm.free()
    ob = bpy.data.objects.new(mesh.name, mesh)
    for cl in me.users_collection:
        cl.objects.link(ob)
    mesh.materials.append(BASE.linen_material(i))
    AG.copy_weights(mesh, ob, me, rig, body["kd"], body["gname"], k=6, only=_torso_bone)
    hem_a = [x.value for x in mesh.attributes["ag_hem"].data]
    ang_a = [x.value for x in mesh.attributes["ag_ang"].data]
    groups = [ob.vertex_groups.new(name=n) for n in skirt]
    t_hip = (top - zs[r_hip]) / max(top - hem, 1e-3)
    for v in mesh.vertices:
        t = hem_a[v.index]
        wp = AG.smoothstep((t - t_hip) / 0.2) if t >= 0 else 0.0
        if wp <= 0.0:
            continue
        for g in v.groups:
            g.weight *= (1.0 - wp)
        x = ((ang_a[v.index] + math.pi / 2) % (2 * math.pi)) / (2 * math.pi) * N_DRESS
        j0, f = int(x) % N_DRESS, x - int(x)
        groups[j0].add([v.index], wp * (1 - f), "REPLACE")
        groups[(j0 + 1) % N_DRESS].add([v.index], wp * f, "REPLACE")
    mesh.attributes.remove(mesh.attributes["ag_ang"])
    ob.parent = rig
    ob.modifiers.new("arm", "ARMATURE").object = rig
    safe_solidify(ob.modifiers.new("cloth", "SOLIDIFY"), 0.003)
    return ob, skirt, _leg_colliders(body)


def safe_solidify(sol, thickness):
    """Cloth thickness without spikes: even-thickness solidify shoots vertices metres away where swaying cloth folds
    sharply (measured: 28 m on one frame of a baked dress), so no even offset and a clamped offset."""
    sol.thickness, sol.offset = thickness, 1.0
    sol.use_even_offset = False
    sol.thickness_clamp = 1.0
    return sol


def shorten(ob, rig, skirt, top, bottom, new_bottom, keep=0.04):
    """Shorten a hanging garment (kilt) built for hem `bottom`: vertices below `top - keep` and the skirt-bone tails
    are pulled toward the waist so the hem ends at `new_bottom`."""
    z0 = top - keep
    k = max(0.2, (z0 - new_bottom) / max(z0 - bottom, 1e-3))
    for v in ob.data.vertices:
        if v.co.z < z0:
            v.co.z = z0 - (z0 - v.co.z) * k
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for n in skirt:
        eb = rig.data.edit_bones[n]
        eb.tail.z = z0 - (z0 - eb.tail.z) * k
        if eb.head.z < z0:
            eb.head.z = z0 - (z0 - eb.head.z) * k
    bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = prev
    return k


def dress(body):
    """Garment by spec / kind: women's sheath dress, men's kilt (base costume), children's short kilt, or none."""
    sp = body["spec"]
    garment = _opt(sp, "garment") or "kilt"
    i = sp.get("tone", 0)
    if garment == "none":
        return {}
    if garment == "dress":
        ob, skirt, col = sheath_dress(body, i)
        return dict(skirt=skirt, colliders=col, clothes=[ob], dress=ob)
    out = BASE.dress(dict(body, spec=dict(sp, tone=i)))
    if garment == "short_kilt":
        rig = body["rig"]
        hips = AG.bone(rig, "Hips", "mixamorig:Hips").head_local
        knee = rig.data.bones[AG.bone_name(rig, "LeftLeg")].head_local
        top, bottom = hips.z + 0.07, out.get("hem_z", hips.z - 0.44)
        shorten(out["kilt"], rig, out["skirt"], top, bottom, max(bottom, knee.z + 0.3 * (hips.z - knee.z)))
        sol = out["kilt"].modifiers.get("cloth")
        if sol is not None:
            safe_solidify(sol, sol.thickness)
    return out


def signature(spec, seed=0):
    """The base costume's look signature, with this kit's head and garment defaults (women, children, elders)."""
    sp = dict(spec, head=_opt(spec, "head") or "shaved")
    g = _opt(spec, "garment") or "kilt"
    return BASE.signature(sp, seed) if g == "kilt" else f"{BASE.signature(sp, seed)}:{g}"


DRESS_BAKE = dict(stiffness=150.0, damping=9.0, margin=0.02, project=True, hang=0.8)   # long skirts: stiffer than a kilt


def bake(body, rig, act, frames, walker):
    """Kilts: the base costume's bake. Dresses: the same solver, stiffer (their skirt bones are twice a kilt's
    length, so the base settings let the hem swing ~0.5 m)."""
    if not body.get("dress"):
        return BASE.bake(body, rig, act, frames, walker)
    from worldkit import mocap
    wind = (0.0, 0.8, 0.0) if walker else (0.0, 0.0, 0.0)
    return mocap.bake_skirt(rig, act, body["skirt"], AG.bone_name(rig, "Hips"), body["colliders"], frames, wind=wind,
                            **DRESS_BAKE)


# ---------------------------------------------------------------- props
def prop_mesh(kind, length=None):
    if kind == "basket":           # shallow woven basket (carried on the head or at the hip)
        me = bpy.data.meshes.get("prop_basket")
        if me:
            return me
        me = AG.lathe("prop_basket", [(0.0, 0.0), (0.13, 0.0), (0.17, 0.05), (0.19, 0.11), (0.185, 0.115), (0.16, 0.06),
                                      (0.0, 0.02)], 24, AG.plain_material("reed_weave", (0.45, 0.33, 0.17), 0.8, grain=0.5))
        return me
    if kind == "bread_mould":      # bedja: conical clay bread pot
        return AG.lathe("prop_bread_mould", [(0.0, -0.22), (0.03, -0.21), (0.08, -0.08), (0.11, 0.0), (0.105, 0.01),
                                             (0.0, 0.0)], 18, BASE.clay_material())
    return BASE.prop_mesh(kind, length)
