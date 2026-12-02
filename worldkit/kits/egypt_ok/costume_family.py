"""Old Kingdom Egypt (c. 2560 BCE) families for worldkit.agents / worldkit.characters: women, children and elders.

    from worldkit import agents as AG
    from worldkit.kits.egypt_ok import costume_family as FAM
    BODIES = FAM.bodies("woman", 4, seed=1) + FAM.bodies("child", 3, seed=2) + FAM.bodies("elder_man", 2, seed=3)
    AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume_family", cache=..., version="fam1")
    # or one hero: worldkit.characters.cast("human", FAM.spec("woman", 7), costume=FAM)

A costume plugin with the same hooks as worldkit.kits.egypt_ok.costume (skin, prepare, head, dress, bake,
prop_mesh, prop_grip); men's kilts, heads and tools are delegated to it, so the two mix in one library. The garments are
worldkit.garments patterns with this kit's values (dress_params, the base costume's kilt_params).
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
from worldkit import garments as G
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
    """A copy of hair material `m` greyed by `amount` (0..1) (garments.grey_material)."""
    return G.grey_material(m, amount, GREY)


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
    sh = rig.data.bones[AG.bone_name(rig, "LeftArm")].head_local.copy()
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


# ---------------------------------------------------------------- garments (worldkit.garments, Egypt values)
DRESS_BAKE = dict(stiffness=150.0, damping=9.0, margin=0.02, hang=0.8, wind=0.8)   # long skirts: stiffer than a kilt


def _leg_colliders(body, pad=0.012, q=0.9):
    """Leg capsules (bone_a, bone_b, radius) from the body flesh around each leg bone (cloth collisions)."""
    return G.leg_colliders(G.fit(body), pad=pad, q=q)


def dress_params(sp, i):
    """The garments "dress" parameters of a linen sheath dress: from the armpits (dress_top "armpit") or under the
    bust ("bust") to mid-calf (hem "calf") or the ankles ("ankle"), two shoulder straps, linen i."""
    return dict(top="bust" if _opt(sp, "dress_top") == "bust" else "armpit",
                hem="ankle" if _opt(sp, "hem") == "ankle" else "calf", flare=0.03, ease=(0.012, 0.014),
                bones=N_DRESS, variant=i, material=BASE.linen_spec(i), **DRESS_BAKE)


def sheath_dress(body, i):
    """Linen sheath dress (garments "dress"; library unit garment/egypt_dress_<hash>). Above the hips it follows
    the body; below, it hangs from N_DRESS skirt bones (sway and leg collisions baked by bake()).
    Returns (object, skirt bones, colliders)."""
    g = G.make("dress", body, prefix="egypt_dress", **dress_params(body["spec"], i))
    return g["objects"][0], g["sway"]["bones"], g["sway"]["colliders"]


safe_solidify = G.safe_solidify


def shorten(ob, rig, skirt, top, bottom, new_bottom, keep=0.04):
    """Shorten a hanging garment (kilt) built for hem `bottom` (garments.shorten): the hem ends at `new_bottom`."""
    g = dict(objects=[ob], sway=dict(bones=skirt), top_z=top, hem_z=bottom)
    return G.shorten(g, new_bottom, rig=rig, keep=keep)


def dress(body):
    """Garment by spec / kind: women's sheath dress, men's kilt (base costume), children's short kilt, or none."""
    sp = body["spec"]
    garment = _opt(sp, "garment") or "kilt"
    i = sp.get("tone", 0)
    if garment == "none":
        return {}
    if garment == "dress":
        g = G.make("dress", body, prefix="egypt_dress", **dress_params(sp, i))
        return dict(G.result([g]), dress=g["objects"][0])
    out = BASE.dress(dict(body, spec=dict(sp, tone=i)))
    if garment == "short_kilt":                          # children: the kilt pulled up to mid-thigh
        rig = body["rig"]
        hips = AG.bone(rig, "Hips", "mixamorig:Hips").head_local.copy()
        knee = rig.data.bones[AG.bone_name(rig, "LeftLeg")].head_local.copy()
        g = out["kilt_garment"]
        G.shorten(g, max(g["hem_z"], knee.z + 0.3 * (hips.z - knee.z)), rig=rig)
        out["hem_z"] = g["hem_z"]
    return out


def signature(spec, seed=0):
    """The base costume's look signature, with this kit's head and garment defaults (women, children, elders)."""
    sp = dict(spec, head=_opt(spec, "head") or "shaved")
    g = _opt(spec, "garment") or "kilt"
    return BASE.signature(sp, seed) if g == "kilt" else f"{BASE.signature(sp, seed)}:{g}"


def bake(body, rig, act, frames, walker):
    """Every garment's sway (garments.bake): kilts with the base costume's settings, dresses stiffer (DRESS_BAKE:
    their skirt bones are twice a kilt's length, so the kilt settings let the hem swing ~0.5 m)."""
    return G.bake(body, rig, act, frames, walker)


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


def prop_grip(kind, length=None):
    """Where a hand holds a prop (base costume's GRIPS; the basket by its rim)."""
    if kind == "basket":
        return (0.0, 0.115, 0.19)
    if kind == "bread_mould":
        return (-0.22, 0.0, 0.11)
    return BASE.prop_grip(kind, length)
