"""Old Kingdom Egypt (c. 2560 BCE) look for worldkit.agents: a costume plugin, made of worldkit.garments parameters.

    from worldkit import agents as AG
    AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume", ...)

Body spec keys read here (on top of the generic MakeHuman ones): head ("shaved", "crop", "cloth", "wig"; other kits
add styles to HEAD_STYLES), tone (index in TONES, also picks the kilt's linen in LINEN), kilt_length (m, else one of
KILT_LENGTHS by seed), pleated (else by seed). signature(spec, seed): the look agents keeps apart between neighbours. Prop meshes: mallet, chisel, lever, fulcrum, staff, brush,
pot, sack, jar (see worldkit.agents for how each is held).

The garments, skin and hair are the engine's (worldkit.garments); this kit only holds the era's parameters:
  - Skin: garments.skin_material with MakeHuman's photographic dark-skin textures (young / middle-aged / old)
    recoloured into an Egyptian palette (TONES), with subsurface scattering, pores, sweat sheen and dust on the
    legs and feet; tone, sweat and dust also vary per *instance*: two instances of one body never look identical.
  - Heads: shaved (stubble), cropped hair, a linen headcloth with a back flap (garments "headcloth"), or a short
    round wig (officials); garments.head_shell fitted to each head and skinned to it.
  - Kilts (shendyt): garments "kilt" (wrap_skirt) in unbleached linen (LINEN) wrapped close (KILT_FLARE), mid-thigh
    to above the knee (KILT_LENGTHS), an overlapping (pleated or plain) front panel, a rolled belt and a knot with
    hanging ties; it hangs from N_SKIRT skirt bones whose fall from the belt (HANG), sway and leg collisions are
    simulated once per motion and keyed into the action (garments.bake): the cloth moves at no render cost.
  - Hand tools: a one-piece wooden mallet, a copper chisel, wooden levers and staffs, a reed brush with a pot
    of red ochre, a grain sack of coarse sack cloth (garments "sackcloth", tied neck), a clay jar. prop_grip(kind)
    gives where a hand holds each (agents tags the prop; peopleqa hand_prop_detached checks the hand stays on it).
Material names keep the v5 suffixes (skin5_, linen5_, hair5_, wood5, copper5, ochre5, jar_clay) so caches
built before the split still match; garment units go to the library as garment/egypt_kilt_<hash> and
garment/egypt_headcloth_<hash>.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

from worldkit import agents as AG
from worldkit import garments as G

N_SKIRT = 16                                             # skirt bones around the kilt
LEG_Q = 0.7                                              # leg capsule radius: this quantile of the thigh/shin flesh
MARGIN = 0.03                                            # kilt collision offset (m) on top of the capsules
# Egyptian skin tones (linear RGB): light olive-brown to deep red-brown
TONES = [(0.36, 0.21, 0.12), (0.30, 0.17, 0.095), (0.42, 0.26, 0.15), (0.25, 0.14, 0.08), (0.33, 0.19, 0.11),
         (0.28, 0.155, 0.085), (0.39, 0.23, 0.13), (0.22, 0.12, 0.07), (0.35, 0.20, 0.10), (0.31, 0.18, 0.12)]
# unbleached and sun-worn linen (linear RGB): oatmeal to grey-beige, never paper white (sRGB ~0.70-0.84)
LINEN = [(0.58, 0.51, 0.39), (0.50, 0.44, 0.33), (0.64, 0.58, 0.46), (0.45, 0.40, 0.31), (0.55, 0.50, 0.41)]
KILT_FLARE = 0.022                                       # hem flare (m) over the hips' width: a wrap, not a bell
KILT_EASE = (0.012, 0.016)                               # ease (m) over the body, x and y
KILT_LENGTHS = (0.34, 0.38, 0.42)                        # hem below the hips joint (m): mid-thigh to above the knee
KILT_TOP = 0.07                                          # rolled belt above the hips joint (m)
HANG = 0.8                                               # garments sway hang: linen falls from the belt
KILT_SWAY = dict(stiffness=80.0, damping=5.5, wind=1.3)  # + margin=MARGIN, hang=HANG
SKIN_TEX = G.skin_textures("male", "darkskinned")       # by MPFB age (0.5 = 25 y, 0.7 = 51 y)
DUST = G.DIRT
# skin sheen: matte, sun-dried skin with a faint sweat sheen (a strong clear coat reads as wet plastic)
SKIN_ROUGH, SKIN_SWEAT_ROUGH, SKIN_COAT = 0.58, 0.10, 0.15
HAIRLINE = G.HAIRLINES                                   # the engine's tables: kits add styles to them
SHELL_OFFSET = G.SHELL_OFFSET

_n, _mix, _math, _attr, _uv, _bump = AG.node, AG.mix, AG.fmath, AG.attr, AG.uv, AG.bump


# ---------------------------------------------------------------- materials (engine presets, Egypt values)
def skin_material(key, age, tone, stubble, textures=None):
    """Photographic MakeHuman skin recoloured to `tone` (garments.skin_material, Egypt sheen and dust).
    textures: ((max age, MPFB skin file), ...) to use instead of SKIN_TEX (e.g. the female set)."""
    return G.skin_material(f"skin5_{key}", age, tone, stubble, textures=textures or SKIN_TEX, dust=DUST,
                           rough=SKIN_ROUGH, sweat_rough=SKIN_SWEAT_ROUGH, coat=SKIN_COAT)


def linen_spec(i, belt=False):
    """The garments material spec of linen i (LINEN palette): unbleached, dirt toward the hem."""
    return dict(preset="linen", color=LINEN[i % len(LINEN)], trim=belt, dirt_color=DUST,
                name=f"linen5_{i}{'_belt' if belt else ''}")


def linen_material(i, belt=False):
    """Linen: weave in UV space, vertical creases, dirt toward the hem ("ag_hem" attribute), tint per instance."""
    return G.cloth_material(linen_spec(i, belt))


def hair_material(style):
    return G.hair_material(style, name=f"hair5_{style}")



# ---------------------------------------------------------------- costume hooks: skin
def skin(name, spec):
    return skin_material(name, spec["age"], TONES[spec["tone"]], spec.get("head") == "shaved")


def prepare(body):
    """Per-vertex masks for the skin shader (garments.skin_masks): dust (feet, shins, hands), sweat (chest, back,
    shoulders, forehead), scalp (stubble region above the cropped hairline)."""
    G.skin_masks(body, hairline=HAIRLINE["crop"])


# ---------------------------------------------------------------- costume hooks: head
def head_shell(body, rig, style, c, ez, hv, kd, gname, name):
    """Cropped hair, a linen headcloth or a short round wig fitted to this head (garments.head_shell; the
    headcloth in linen 2)."""
    ctx = dict(mesh=body, rig=rig, center=c, eye_z=ez, hv=hv, kd=kd, gname=gname, name=name)
    return G.head_shell(ctx, style, material=_shell_material(style, name))


def _shell_material(style, name):
    if style != "cloth":
        return hair_material(style)
    tail = name.split("_")[-1]
    return linen_material(int(tail) + 2 if tail.isdigit() else 2)


def _shell(body):
    return head_shell(body["mesh"], body["rig"], body["spec"]["head"], body["center"], body["eye_z"], body["hv"],
                      body["kd"], body["gname"], body["name"])


def headcloth(body):
    """The linen headcloth with a back flap (garments "headcloth"; library unit garment/egypt_headcloth_*)."""
    return G.make("headcloth", body, prefix="egypt_headcloth",
                  material=linen_spec(int(body["name"].split("_")[-1]) + 2 if body["name"].split("_")[-1].isdigit()
                                      else 2))["objects"][0]


# head style -> builder(body) -> object or None. Other kits add styles: HEAD_STYLES["wig_long"] = my_builder
# (a new head_shell style also needs HAIRLINE[style] and SHELL_OFFSET[style]).
HEAD_STYLES = {"shaved": lambda body: None, "crop": _shell, "cloth": headcloth, "wig": _shell}


def head(body):
    return HEAD_STYLES[body["spec"].get("head", "shaved")](body)


# ---------------------------------------------------------------- costume hooks: kilt
def kilt_params(i, pleated=True, length=0.44, flare=None):
    """The garments "kilt" parameters of a shendyt in linen i: hem `length` m below the hips joint (0.44: knee
    length on a man), pleated front panel or plain, `flare` m wider than the hips at the hem (KILT_FLARE)."""
    return dict(hem=length, top=KILT_TOP, pleats="front" if pleated else "none", flare=KILT_FLARE if flare is None else flare,
                ease=KILT_EASE, bones=N_SKIRT, leg_q=LEG_Q, variant=i, material=linen_spec(i), trim=linen_spec(i, True),
                margin=MARGIN, hang=HANG, **KILT_SWAY)


def kilt_garment(body, i, pleated=True, length=0.44, flare=None):
    """The kilt as a garments.make Garment (library unit garment/egypt_kilt_<hash>)."""
    return G.make("kilt", body, prefix="egypt_kilt", **kilt_params(i, pleated, length, flare))


def kilt(rig, body, i, kd, gname, dom, pleated=True, length=0.44, flare=None):
    """Wrapped linen kilt (garments "kilt") hanging from N_SKIRT skirt bones (added to the rig) + rolled belt, knot
    and ties. Returns (kilt object, skirt bone names, collider capsules)."""
    g = kilt_garment(dict(mesh=body, rig=rig, kd=kd, gname=gname, dom=dom, name=rig.name), i, pleated, length, flare)
    return g["objects"][0], g["sway"]["bones"], g["sway"]["colliders"]


def kilt_variant(spec, seed):
    """(length m, pleated) of a body's kilt: spec "kilt_length" / "pleated", else from the seed (KILT_LENGTHS,
    pleated front for two seeds in three), so neighbours do not wear the same kilt."""
    length = spec.get("kilt_length", KILT_LENGTHS[(seed // 3) % len(KILT_LENGTHS)])
    return length, spec.get("pleated", seed % 3 != 1)


def dress(body):
    """The kilt (its linen from the body's tone index; length and pleats from kilt_variant()). The returned dict
    (garments.result: skirt, colliders, clothes, sways) also gives the kilt object ("kilt"), its Garment
    ("kilt_garment") and the hem height (armature space) as "hem_z"."""
    length, pleated = kilt_variant(body["spec"], body["seed"])
    g = kilt_garment(body, body["spec"]["tone"], pleated, length)
    return dict(G.result([g]), kilt=g["objects"][0], kilt_garment=g, hem_z=g["hem_z"])


def signature(spec, seed=0):
    """What a viewer tells people apart by at a glance: the head's silhouette (HEAD_LOOK: cropped hair and a
    shaved scalp read alike) and the skin tone class (TONE_CLASSES on its brightest channel: dark, medium,
    light). agents tags each agent with it (col["sig"]) and never places equal signatures side by side (the kilt
    variant, kilt_variant(), varies on top of it)."""
    tone = spec.get("tone")
    v = max(TONES[tone]) if isinstance(tone, int) and 0 <= tone < len(TONES) else None
    cls = "?" if v is None else next((n for lim, n in TONE_CLASSES if v < lim), TONE_CLASSES[-1][1])
    head = spec.get("head", "shaved")
    return f"{HEAD_LOOK.get(head, head)}:{cls}"


HEAD_LOOK = {"crop": "bare", "shaved": "bare"}           # head styles that read the same from a few metres
TONE_CLASSES = ((0.28, "dark"), (0.345, "medium"), (9.0, "light"))


def bake(body, rig, act, frames, walker):
    """Cloth sway and leg collisions of every garment (garments.bake: simulated once over the cycle and keyed into
    the action, MARGIN outside the leg capsules, every keyed frame pushed out again; the drag of walking when
    `walker`)."""
    return G.bake(body, rig, act, frames, walker)


# ---------------------------------------------------------------- hand props: materials
def wood_material():
    m = bpy.data.materials.get("wood5")
    if m:
        return m
    m, nt, b = AG.new_mat("wood5")
    tc = _n(nt, "ShaderNodeTexCoord")
    mp = _n(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 0.08)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    wv = _n(nt, "ShaderNodeTexWave", wave_type="RINGS", rings_direction="Z")
    wv.inputs["Scale"].default_value = 60.0
    wv.inputs["Distortion"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    col = _mix(nt, (0.30, 0.18, 0.09), (0.46, 0.31, 0.17), wv.outputs["Fac"])
    nt.links.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.62
    nt.links.new(_bump(nt, wv.outputs["Fac"], 0.25, 0.001), b.inputs["Normal"])
    return m


def copper_material():
    m = bpy.data.materials.get("copper5")
    if m:
        return m
    m, nt, b = AG.new_mat("copper5")
    nz = _n(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 60.0
    nz.inputs["Detail"].default_value = 6.0
    pat = _math(nt, "GREATER_THAN", nz.outputs["Fac"], 0.58)
    nt.links.new(_mix(nt, (0.93, 0.60, 0.48), (0.20, 0.22, 0.15), _math(nt, "MULTIPLY", pat, 0.7)), b.inputs["Base Color"])
    nt.links.new(_math(nt, "MULTIPLY_ADD", pat, 0.35, 0.32), b.inputs["Roughness"])
    nt.links.new(_math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", pat, 0.6)), b.inputs["Metallic"])
    nt.links.new(_bump(nt, nz.outputs["Fac"], 0.2, 0.0008), b.inputs["Normal"])
    return m


def clay_material():
    return AG.plain_material("jar_clay", (0.42, 0.20, 0.10), 0.7, grain=0.2)


def ochre_material():
    return AG.plain_material("ochre5", (0.36, 0.06, 0.025), 0.45, grain=0.1)


def sack_material():
    """Grain sack: garments "sackcloth" (coarse, dark tan, matte; preview audit AQBC-24: a linen sack read as a white
    plastic cylinder in the sun)."""
    return G.cloth_material(dict(preset="sackcloth", name="sack5"))


def cord_material():
    return AG.plain_material("sack_cord5", (0.20, 0.14, 0.075), 0.92, grain=0.3)


def sack_mesh(name, mat, length=0.58, girth=0.13, seed=5):
    """A full grain sack slung over a shoulder: long axis Y, a heavy belly sagging at both ends (it drapes over the
    shoulder), flatter underneath, lumpy, the neck gathered and tied with a cord near +Y and a tuft of cloth past
    the tie. UVs in metres (the weave reads at its real size). Origin at the shoulder contact."""
    rnd = random.Random(seed)
    ph = [rnd.uniform(0, 6.3) for _ in range(3)]
    NS, NR = 18, 26
    y0 = -0.47 * length
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for j in range(NR + 1):
        t = j / NR
        y = y0 + length * t
        if t < 0.80:                                                      # the belly, rounded at the bottom end
            r = girth * math.sin(math.pi * (0.08 + 0.72 * t / 0.80)) ** 0.45
        elif t < 0.90:                                                    # gathered toward the tie
            r = girth * (0.79 - 0.59 * (t - 0.80) / 0.10)
        else:                                                             # the tuft past the cord
            r = girth * (0.20 + 0.25 * (t - 0.90) / 0.10)
        r = max(r, 0.012)
        sag = -1.1 * (y - 0.03) ** 2                                      # both ends hang lower than the shoulder
        ring = []
        for k in range(NS):
            a = 2 * math.pi * k / NS
            ca, sa = math.cos(a), math.sin(a)
            lump = 1.0 + 0.07 * math.sin(3 * a + ph[0] + 9 * t) * math.sin(11 * t + ph[1]) + 0.04 * math.sin(5 * a + ph[2])
            rz = r * (0.82 if sa > 0 else 0.62)                           # settled: flatter underneath
            ring.append(bm.verts.new((r * ca * lump, y, sag + rz * sa * lump)))
        rings.append(ring)
    for j in range(NR):
        a, b = rings[j], rings[j + 1]
        for k in range(NS):
            f = bm.faces.new((a[k], a[(k + 1) % NS], b[(k + 1) % NS], b[k]))
            f.smooth = True
            for lp, (kk, jj) in zip(f.loops, ((k, j), (k + 1, j), (k + 1, j + 1), (k, j + 1))):
                lp[uvl].uv = (2 * math.pi * girth * kk / NS, y0 + length * jj / NR)
    bm.faces.new(rings[0][::-1]).smooth = True
    bm.faces.new(rings[-1]).smooth = True
    yt = y0 + length * 0.88                                               # the tie: a cord ring around the neck
    zt = -1.1 * (yt - 0.03) ** 2
    rt = girth * 0.25
    cord = []
    for k in range(NS):
        a = 2 * math.pi * k / NS
        cord.append([bm.verts.new((math.cos(a) * (rt + 0.008 * math.cos(b_)), yt + 0.008 * math.sin(b_),
                                   zt + math.sin(a) * (rt + 0.008 * math.cos(b_)) * 0.75))
                     for b_ in (2 * math.pi * i / 6 for i in range(6))])
    cord_faces = []
    for k in range(NS):
        a, b = cord[k], cord[(k + 1) % NS]
        for i in range(6):
            cord_faces.append(bm.faces.new((a[i], b[i], b[(i + 1) % 6], a[(i + 1) % 6])))
    for f in cord_faces:
        f.material_index = 1
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    me.materials.append(cord_material())
    return me


# where a hand holds each prop (worldkit.agents tags it, worldkit.peopleqa hand_prop_detached checks it): the grip
# segment along the mesh's local Z (z0, z1) and its radius
GRIPS = {"mallet": (-0.075, 0.06, 0.016), "chisel": (-0.08, 0.075, 0.009), "brush": (-0.09, 0.09, 0.005),
         "pot": (-0.03, 0.006, 0.055), "jar": (0.0, 0.33, 0.13)}


def prop_grip(kind, length=None):
    """(z0, z1, radius) of the part of prop `kind` a hand may hold (worldkit.agents hook); None: not hand-held.
    lever / staff: `length` is the prop_mesh length (the pole runs from -length to its top)."""
    if kind == "lever":
        L = length or 1.8
        return (-min(0.9, L - 0.3), 0.32, 0.036)
    if kind == "staff":
        L = length or 1.0
        return (-L, 0.755, 0.02)
    return GRIPS.get(kind)




# ---------------------------------------------------------------- costume hooks: hand props
def prop_mesh(kind, length=None):
    if kind == "mallet":     # Old Kingdom mason's mallet: one piece of wood, club-shaped head
        return AG.lathe("prop_mallet", [(0.0, -0.075), (0.013, -0.075), (0.015, -0.06), (0.014, 0.02), (0.016, 0.085),
                                        (0.03, 0.1), (0.042, 0.15), (0.047, 0.2), (0.044, 0.235), (0.03, 0.25), (0.0, 0.252)],
                        18, wood_material())
    if kind == "chisel":     # copper bar, square-ish, flat edge at the bottom (-Z)
        return AG.lathe("prop_chisel", [(0.0, 0.075), (0.007, 0.073), (0.008, 0.06), (0.0075, -0.08), (0.006, -0.13),
                                        (0.0025, -0.152), (0.0, -0.155)], 4, copper_material())
    if kind == "lever":      # wooden pole: grip at the origin, pushed end +Z, tip -Z
        L = length or 1.8
        return AG.lathe(f"prop_lever_{int(L * 100)}", [(0.0, 0.32), (0.03, 0.315), (0.034, 0.2), (0.036, -0.5),
                                                       (0.033, -L + 0.25), (0.024, -L + 0.03), (0.0, -L)], 10, wood_material())
    if kind == "staff":
        L = length or 1.0
        return AG.lathe(f"prop_staff_{int(L * 100)}", [(0.0, -L), (0.013, -L + 0.01), (0.016, -0.2), (0.017, 0.62),
                                                       (0.024, 0.68), (0.026, 0.72), (0.018, 0.75), (0.0, 0.755)], 10, wood_material())
    if kind == "brush":      # reed pen-brush: thin stem, frayed red tip at +Z
        me = bpy.data.meshes.get("prop_brush")
        if me:
            return me
        me = AG.lathe("prop_brush", [(0.0, -0.09), (0.0035, -0.088), (0.004, 0.09), (0.0045, 0.105), (0.003, 0.125), (0.0, 0.13)],
                      8, wood_material())
        me.materials.append(ochre_material())
        for p in me.polygons:
            if p.center.z > 0.095:
                p.material_index = 1
        return me
    if kind == "pot":        # small clay pot held by its rim, red ochre inside
        me = bpy.data.meshes.get("prop_pot")
        if me:
            return me
        me = AG.lathe("prop_pot", [(0.0, -0.085), (0.03, -0.085), (0.05, -0.06), (0.055, -0.03), (0.045, 0.0), (0.047, 0.006),
                                   (0.04, 0.006), (0.04, -0.012), (0.0, -0.012)], 18, clay_material())
        me.materials.append(ochre_material())
        for p in me.polygons:
            if p.center.z < -0.005 and abs(p.normal.z) > 0.9 and p.center.z > -0.02:
                p.material_index = 1
        return me
    if kind == "sack":       # grain sack of coarse sack cloth: a full belly, a gathered neck tied with cord
        me = bpy.data.meshes.get("prop_sack")
        if me:
            return me
        me = sack_mesh("prop_sack", sack_material())
        return me
    if kind == "fulcrum":    # squared timber block a lever rests on (top at `length` m), weathered, rope-worn
        H = round(length or 0.22, 3)
        name = f"prop_fulcrum_{int(H * 1000)}"
        me = bpy.data.meshes.get(name)
        if me:
            return me
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.34, v.co.y * 0.2, (v.co.z + 0.5) * H))
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.012, segments=2, affect="EDGES")
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(wood_material())
        return me
    if kind == "jar":
        prof = [(0.0, 0.0), (0.07, 0.0), (0.12, 0.08), (0.13, 0.16), (0.09, 0.26), (0.05, 0.3), (0.06, 0.33), (0.0, 0.33)]
        return AG.lathe("prop_jar", prof, 20, clay_material())
    raise KeyError(kind)
