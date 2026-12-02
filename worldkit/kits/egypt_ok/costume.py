"""Old Kingdom Egypt (c. 2560 BCE) look for worldkit.agents: a costume plugin.

    from worldkit import agents as AG
    AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume", ...)

Body spec keys read here (on top of the generic MakeHuman ones): head ("shaved", "crop", "cloth", "wig"; other kits
add styles to HEAD_STYLES), tone (index in TONES, also picks the kilt's linen in LINEN), kilt_length (m, else one of
KILT_LENGTHS by seed), pleated (else by seed). signature(spec, seed): the look agents keeps apart between neighbours. Prop meshes: mallet, chisel, lever, fulcrum, staff, brush,
pot, sack, jar (see worldkit.agents for how each is held).

  - Skin: MakeHuman's photographic dark-skin textures (young / middle-aged / old) recoloured into an Egyptian
    palette, with subsurface scattering, pores, sweat sheen (chest, back, shoulders, forehead) and dust on the
    legs and feet. Tone, sweat and dust also vary per *instance* (Object Info random): two instances of one
    body never look identical.
  - Heads: shaved (stubble), cropped hair, a linen headcloth with a back flap, or a short round wig
    (officials); geometry fitted to each head and skinned to it.
  - Kilts (shendyt): unbleached linen wrapped close (KILT_FLARE), mid-thigh to above the knee (KILT_LENGTHS),
    an overlapping (pleated or plain) front panel, a rolled belt and a knot with hanging ties. The kilt hangs
    from N_SKIRT skirt bones whose fall from the belt (HANG), sway and leg collisions are simulated once per
    motion and keyed into the action (worldkit.mocap.bake_skirt): the cloth moves at no render cost.
  - Hand tools: a one-piece wooden mallet, a copper chisel, wooden levers and staffs, a reed brush with a pot
    of red ochre, a linen grain sack, a clay jar.
Material names keep the v5 suffixes (skin5_, linen5_, hair5_, wood5, copper5, ochre5, jar_clay) so caches
built before the split still match.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

from worldkit import agents as AG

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
HANG = 0.8                                               # mocap.bake_skirt hang: linen falls from the belt
SKIN_TEX = ((0.5, "young_darkskinned_male_diffuse.png"), (0.64, "middleage_darkskinned_male_diffuse.png"),
            (9.0, "old_darkskinned_male_diffuse.png"))                     # by MPFB age (0.5 = 25 y, 0.7 = 51 y)
DUST = (0.40, 0.31, 0.21)
# skin sheen: matte, sun-dried skin with a faint sweat sheen (a strong clear coat reads as wet plastic)
SKIN_ROUGH, SKIN_SWEAT_ROUGH, SKIN_COAT = 0.58, 0.10, 0.15
HAIRLINE = {"crop": [(0, 0.072), (40, 0.066), (70, 0.046), (95, 0.034), (130, 0.0), (180, -0.055)],
            "shaved": [(0, 0.072), (40, 0.066), (70, 0.046), (95, 0.034), (130, 0.0), (180, -0.055)],
            "cloth": [(0, 0.060), (40, 0.055), (75, 0.030), (95, 0.022), (130, -0.020), (180, -0.060)],
            "wig": [(0, 0.058), (35, 0.050), (60, 0.026), (75, -0.030), (95, -0.065), (140, -0.085), (180, -0.095)]}

_n, _mix, _math, _attr, _uv, _bump = AG.node, AG.mix, AG.fmath, AG.attr, AG.uv, AG.bump


# ---------------------------------------------------------------- materials
_TEX_V = {}


def _skin_texture(age, textures=None):
    AS = AG.mpfb()["AS"]
    fn = next(f for a, f in (textures or SKIN_TEX) if age <= a)
    path = AS.find_asset_absolute_path(fn, "skins")
    if not path:                                         # MakeHuman skins01 pack missing: procedural skin only
        AG.log(f"skin texture {fn} not found (MPFB skins pack missing): flat tone")
        return None
    img = bpy.data.images.load(path, check_existing=True)
    if img.name not in _TEX_V:                           # mean HSV value of the skin area (linear), to calibrate tones
        import numpy as np
        px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(-1, 4)[::7]
        px = px[px[:, 3] > 0.5][:, :3]
        lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
        _TEX_V[img.name] = float(lin.max(axis=1).mean())
    return img


def skin_material(key, age, tone, stubble, textures=None):
    """Photographic MakeHuman skin recoloured to `tone`, with SSS, pores, sweat, dust and (shaved heads) stubble.
    textures: ((max age, MPFB skin file), ...) to use instead of SKIN_TEX (e.g. the female set)."""
    name = f"skin5_{key}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    img = _skin_texture(age, textures)
    m, nt, b = AG.new_mat(name)
    uv = _uv(nt)
    r_tone, r_dust, r_sweat = AG.instance_random(nt)
    if img is not None:
        tex = _n(nt, "ShaderNodeTexImage", image=img)
        nt.links.new(uv, tex.inputs["Vector"])
        col = _mix(nt, tex.outputs["Color"], tuple(tone), 1.0, "COLOR")    # texture detail, our hue and saturation
        k = max(tone) / max(_TEX_V[img.name], 1e-3)
    else:
        col, k = _mix(nt, tuple(tone), tuple(tone), 0.0), 1.0
    vm = _n(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(col, vm.inputs[0])
    nt.links.new(_math(nt, "MULTIPLY_ADD", r_tone, 0.26 * k, 0.87 * k), vm.inputs["Scale"])   # +-13 % per instance
    hs = _n(nt, "ShaderNodeHueSaturation")
    nt.links.new(vm.outputs[0], hs.inputs["Color"])
    nt.links.new(_math(nt, "MULTIPLY_ADD", r_sweat, 0.024, 0.488), hs.inputs["Hue"])
    nt.links.new(_math(nt, "MULTIPLY_ADD", r_dust, 0.18, 0.91), hs.inputs["Saturation"])
    base = hs.outputs["Color"]
    if stubble:                                                          # shaved scalp: dark stubble
        base = _mix(nt, base, (0.03, 0.024, 0.02), _math(nt, "MULTIPLY", _attr(nt, "ag_scalp"), 0.55))
    # dust: legs and feet (and hands), patchy, amount per instance
    nz = _n(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 18.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(uv, nz.inputs["Vector"])
    lvl = _math(nt, "MULTIPLY", _attr(nt, "ag_dust"), _math(nt, "MULTIPLY_ADD", r_dust, 0.8, 0.2))
    mr = _n(nt, "ShaderNodeMapRange", clamp=True)
    nt.links.new(_math(nt, "SUBTRACT", _math(nt, "MULTIPLY", lvl, 1.7), _math(nt, "MULTIPLY", nz.outputs["Fac"], 0.7)), mr.inputs["Value"])
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.35, 0.6
    dust = mr.outputs["Result"]
    base = _mix(nt, base, DUST, _math(nt, "MULTIPLY", dust, 0.75))
    nt.links.new(base, b.inputs["Base Color"])
    # sweat: a clear coat with droplets on chest, back, shoulders, forehead
    sweat = _math(nt, "MULTIPLY", _attr(nt, "ag_sweat"), _math(nt, "MULTIPLY_ADD", r_sweat, 0.85, 0.15))
    rough = _math(nt, "ADD", _math(nt, "MULTIPLY", sweat, -SKIN_SWEAT_ROUGH), _math(nt, "MULTIPLY_ADD", dust, 0.3, SKIN_ROUGH))
    nt.links.new(rough, b.inputs["Roughness"])
    nt.links.new(_math(nt, "MULTIPLY", sweat, SKIN_COAT), b.inputs["Coat Weight"])
    b.inputs["Coat Roughness"].default_value = 0.32
    b.inputs["Subsurface Weight"].default_value = 0.3
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.42, 0.24)
    b.inputs["Subsurface Scale"].default_value = 0.009
    b.inputs["Specular IOR Level"].default_value = 0.38
    # pores (pits) + fine grain, in UV space so the pattern stays on the skin when it deforms
    vo = _n(nt, "ShaderNodeTexVoronoi", feature="F1")
    vo.inputs["Scale"].default_value = 1400.0
    nt.links.new(uv, vo.inputs["Vector"])
    gr = _n(nt, "ShaderNodeTexNoise")
    gr.inputs["Scale"].default_value = 700.0
    nt.links.new(uv, gr.inputs["Vector"])
    h = _math(nt, "ADD", _math(nt, "POWER", vo.outputs["Distance"], 0.5), _math(nt, "MULTIPLY", gr.outputs["Fac"], 0.5))
    if stubble:
        h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", _attr(nt, "ag_scalp"), _math(nt, "MULTIPLY", gr.outputs["Fac"], 1.5)))
    nrm = _bump(nt, h, 0.14, 0.0005)
    nt.links.new(nrm, b.inputs["Normal"])
    drop = _n(nt, "ShaderNodeTexVoronoi", feature="F1")
    drop.inputs["Scale"].default_value = 260.0
    nt.links.new(uv, drop.inputs["Vector"])
    dh = _math(nt, "LESS_THAN", drop.outputs["Distance"], 0.18)
    nt.links.new(_bump(nt, dh, 0.35, 0.0008, nrm), b.inputs["Coat Normal"])
    return m


def linen_material(i, belt=False):
    """Linen: weave in UV space, vertical creases, dirt toward the hem ("ag_hem" attribute), tint per instance."""
    name = f"linen5_{i}{'_belt' if belt else ''}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    rgb = LINEN[i % len(LINEN)]
    if belt:
        rgb = tuple(c * 0.86 for c in rgb)
    m, nt, b = AG.new_mat(name)
    r_tint, r_dirt, _ = AG.instance_random(nt)
    uv = _uv(nt)
    base = _mix(nt, tuple(rgb), (rgb[0] * 0.93, rgb[1] * 0.9, rgb[2] * 0.84), r_tint)   # warm / cool, per instance
    hem = _attr(nt, "ag_hem")
    nz = _n(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 5.0
    nt.links.new(uv, nz.inputs["Vector"])
    dirt = _math(nt, "MULTIPLY", _math(nt, "POWER", hem, 2.2), _math(nt, "MULTIPLY_ADD", r_dirt, 0.7, 0.2))
    dirt = _math(nt, "MULTIPLY", dirt, _math(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 1.2, 0.4), clamp=True)
    base = _mix(nt, base, DUST, dirt)
    stain = _math(nt, "MULTIPLY", _math(nt, "POWER", _math(nt, "SUBTRACT", 1.0, hem, clamp=True), 8.0), 0.18)
    base = _mix(nt, base, (rgb[0] * 0.7, rgb[1] * 0.64, rgb[2] * 0.52), stain)
    nt.links.new(base, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.86
    b.inputs["Sheen Weight"].default_value = 0.5
    b.inputs["Subsurface Weight"].default_value = 0.12                  # thin linen lets some light through
    b.inputs["Subsurface Radius"].default_value = (1.0, 1.0, 0.9)
    b.inputs["Subsurface Scale"].default_value = 0.004
    # weave (UV in metres: ~1.4 mm threads) + creases running down the cloth
    wa = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    wb = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    for w in (wa, wb):
        w.inputs["Scale"].default_value = 450.0 if not belt else 260.0
        nt.links.new(uv, w.inputs["Vector"])
    cr = _n(nt, "ShaderNodeTexNoise")
    cr.inputs["Scale"].default_value = 6.0
    cr.inputs["Detail"].default_value = 4.0
    nt.links.new(_uv(nt, (14.0, 1.6, 1.0)), cr.inputs["Vector"])
    h = _math(nt, "ADD", _math(nt, "MULTIPLY", wa.outputs["Fac"], wb.outputs["Fac"]), _math(nt, "MULTIPLY", cr.outputs["Fac"], 2.5))
    if belt:
        tw = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL")
        tw.inputs["Scale"].default_value = 40.0
        nt.links.new(uv, tw.inputs["Vector"])
        h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", tw.outputs["Fac"], 2.0))
    nt.links.new(_bump(nt, h, 0.18, 0.0012), b.inputs["Normal"])
    return m


def hair_material(style):
    name = f"hair5_{style}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m, nt, b = AG.new_mat(name)
    wig = style == "wig"
    b.inputs["Base Color"].default_value = (0.010, 0.008, 0.007, 1) if wig else (0.018, 0.014, 0.011, 1)
    b.inputs["Roughness"].default_value = 0.42 if wig else 0.58
    b.inputs["Sheen Weight"].default_value = 0.5 if wig else 0.35
    b.inputs["Sheen Tint"].default_value = (0.35, 0.3, 0.27, 1)
    if wig:                                                              # tiers of small curls
        vo = _n(nt, "ShaderNodeTexVoronoi", feature="F1")
        vo.inputs["Scale"].default_value = 70.0
        nt.links.new(_uv(nt, (1.0, 1.0, 1.0)), vo.inputs["Vector"])
        h = _math(nt, "POWER", vo.outputs["Distance"], 0.6)
        nt.links.new(_bump(nt, h, 0.7, 0.004), b.inputs["Normal"])
    else:                                                                # short hair grain along the scalp
        nz = _n(nt, "ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 30.0
        nz.inputs["Detail"].default_value = 8.0
        nt.links.new(_uv(nt, (12.0, 90.0, 1.0)), nz.inputs["Vector"])
        nt.links.new(_bump(nt, nz.outputs["Fac"], 0.6, 0.002), b.inputs["Normal"])
    return m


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


# ---------------------------------------------------------------- costume hooks: skin
def skin(name, spec):
    return skin_material(name, spec["age"], TONES[spec["tone"]], spec.get("head") == "shaved")


def _az(v, c):
    """Azimuth (deg, 0 = the face, MPFB faces -Y) of v around the vertical axis through c."""
    return math.degrees(math.atan2(v.x - c.x, -(v.y - c.y)))


def _profile(pts, a):
    a = abs(a)
    for (a0, z0), (a1, z1) in zip(pts[:-1], pts[1:]):
        if a <= a1:
            return z0 + (z1 - z0) * (a - a0) / max(a1 - a0, 1e-6)
    return pts[-1][1]


def prepare(body):
    """Per-vertex masks for the skin shader: dust (feet, shins, hands), sweat (chest, back, shoulders, forehead),
    scalp (stubble region)."""
    me = body["mesh"]
    c, ez = body["center"], body["eye_z"]
    dust, sweat, scalp = [], [], []
    prof = HAIRLINE["crop"]
    for v, g in zip(me.data.vertices, body["dom"]):
        co = v.co
        d = max(0.0, min(1.0, (0.62 - co.z) / 0.5)) ** 1.3
        if "Hand" in g or "Finger" in g or "Thumb" in g:
            d = max(d, 0.45)
        dust.append(d)
        s = 0.12
        if g.endswith(("Spine1", "Spine2", "Spine", "Neck", "Neck1")) or "Shoulder" in g:
            s = 0.85
        elif g.endswith("Arm"):
            s = 0.45
        sc = 0.0
        if g.endswith("Head"):
            zh = ez + _profile(prof, _az(co, c))
            sc = max(0.0, min(1.0, (co.z - zh) / 0.012 + 0.5))
            if co.y < c.y - 0.03 and ez + 0.02 < co.z < ez + 0.085:
                s = 1.0                                                    # forehead
        sweat.append(s)
        scalp.append(sc)
    for name, vals in (("ag_dust", dust), ("ag_sweat", sweat), ("ag_scalp", scalp)):
        a = me.data.attributes.get(name) or me.data.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", vals)


# ---------------------------------------------------------------- costume hooks: head
def head_shell(body, rig, style, c, ez, hv, kd, gname, name):
    """Cropped hair, a linen headcloth or a short round wig fitted to this head: a lat-long shell around the head
    centre whose radius follows the head (binned max radius, ears smoothed over for wigs), cut at a hairline that
    depends on the style; skinned like the nearest body vertices."""
    NA, NE = 96, 48
    bins = [[[] for _ in range(NE)] for _ in range(NA)]
    for v in hv:
        d = v - c
        r = d.length
        if r < 1e-4:
            continue
        a = math.radians(_az(v, c)) % (2 * math.pi)
        e = math.asin(max(-1.0, min(1.0, d.z / r)))
        i, j = int(a / (2 * math.pi) * NA) % NA, min(NE - 1, int((e + math.pi / 2) / math.pi * NE))
        bins[i][j].append(r)
    q = 1.0 if style == "wig" else 0.85                                  # hair may hug small bumps; a wig covers all
    rad = [[sorted(b)[min(len(b) - 1, int(len(b) * q))] if b else 0.0 for b in col] for col in bins]
    for _ in range(6):                                                    # fill empty bins
        for i in range(NA):
            for j in range(NE):
                if rad[i][j] == 0.0:
                    nb = [rad[(i + di) % NA][jj] for di in (-1, 0, 1) for jj in (j - 1, j, j + 1) if 0 <= jj < NE]
                    nb = [x for x in nb if x > 0]
                    if nb:
                        rad[i][j] = sum(nb) / len(nb)
    spread = 2 if style == "wig" else 0
    if spread:                                                            # wigs ride over the ears
        rad = [[max(rad[(i + di) % NA][jj] for di in range(-spread, spread + 1) for jj in range(max(0, j - 1), min(NE, j + 2)))
                for j in range(NE)] for i in range(NA)]
    rad = [[(rad[i][j] * 2 + rad[(i + 1) % NA][j] + rad[(i - 1) % NA][j]) / 4 for j in range(NE)] for i in range(NA)]

    def R(a, e):
        x = (a % (2 * math.pi)) / (2 * math.pi) * NA - 0.5
        y = (e + math.pi / 2) / math.pi * NE - 0.5
        i0, j0 = math.floor(x), max(0, min(NE - 2, math.floor(y)))
        fx, fy = x - i0, max(0.0, min(1.0, y - j0))
        i0 %= NA
        i1 = (i0 + 1) % NA
        return ((rad[i0][j0] * (1 - fx) + rad[i1][j0] * fx) * (1 - fy) + (rad[i0][j0 + 1] * (1 - fx) + rad[i1][j0 + 1] * fx) * fy)

    def U(a, e):
        return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))

    off = SHELL_OFFSET[style]
    prof = HAIRLINE[style]
    NAZ, K = 64, 10
    rnd = random.Random(name)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    cols = []
    for ia in range(NAZ):
        a = 2 * math.pi * ia / NAZ
        zt = ez + _profile(prof, math.degrees(a if a <= math.pi else a - 2 * math.pi))
        e0 = math.radians(-80)
        while e0 < math.radians(80) and c.z + R(a, e0) * math.sin(e0) < zt:
            e0 += math.radians(1.0)
        col = []
        for k in range(K + 1):
            t = k / K
            e = e0 + (math.radians(86) - e0) * t
            o = off
            if style == "crop" and k == 0:
                o *= 0.4                                               # the hairline hugs the skin
            if style == "wig":
                o += 0.0035 * (0.5 + 0.5 * math.cos(2 * math.pi * (R(a, e) * math.sin(e)) / 0.024)) * (1 - t * 0.6)
            if style == "cloth":
                o += 0.002 * math.sin(5 * a + rnd.random()) * (1 - t)
                if k <= 1:
                    o += 0.0035                                        # rolled edge over the brow
            col.append(bm.verts.new(c + U(a, e) * (R(a, e) + o)))
        cols.append(col)
    pole = bm.verts.new(c + Vector((0, 0, R(0.0, math.radians(89)) + off)))
    faces = []
    for ia in range(NAZ):
        a, b = cols[ia], cols[(ia + 1) % NAZ]
        for k in range(K):
            faces.append((bm.faces.new((a[k], b[k], b[k + 1], a[k + 1])), ia, k))
        faces.append((bm.faces.new((a[K], b[K], pole)), ia, K))
    if style == "cloth":                                                  # flap hanging over the nape
        back = [ia for ia in range(NAZ) if abs(math.degrees(2 * math.pi * ia / NAZ) - 180) < 52]
        flap = {}
        for ia in back:
            a = 2 * math.pi * ia / NAZ
            p0 = cols[ia][0].co
            outw = Vector((math.sin(a), -math.cos(a), 0))
            flap[ia] = [cols[ia][0]] + [bm.verts.new(p0 + Vector((0, 0, -0.045 * s)) + outw * (0.006 * s))
                                        for s in (1, 2, 3)]
        for ia in back:
            if (ia + 1) % NAZ in flap:
                a, b = flap[ia], flap[(ia + 1) % NAZ]
                for s in range(3):
                    faces.append((bm.faces.new((a[s + 1], b[s + 1], b[s], a[s])), ia, -1 - s))
    if style == "wig":                                                    # thickness: inner layer + rim
        inner = [[bm.verts.new(c + (v.co - c) * ((v.co - c).length - 0.013) / (v.co - c).length) for v in col[:2]] for col in cols]
        for ia in range(NAZ):
            j = (ia + 1) % NAZ
            faces.append((bm.faces.new((cols[j][0], cols[ia][0], inner[ia][0], inner[j][0])), ia, -1))
            faces.append((bm.faces.new((inner[j][0], inner[ia][0], inner[ia][1], inner[j][1])), ia, -2))
    for f, ia, k in faces:
        for lp in f.loops:
            co = lp.vert.co - c
            lp[uvl].uv = ((math.atan2(co.x, -co.y) / (2 * math.pi)) * 2.2, co.z * 6.0 + 1.0)
        f.smooth = True
    me = bpy.data.meshes.new(f"head_{name}_{style}")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(me.name, me)
    for cl in body.users_collection:
        cl.objects.link(ob)
    me.materials.append(hair_material(style) if style != "cloth" else linen_material(int(name.split("_")[-1]) + 2 if name.split("_")[-1].isdigit() else 2))
    AG.copy_weights(me, ob, body, rig, kd, gname)
    return ob


def _shell(body):
    return head_shell(body["mesh"], body["rig"], body["spec"]["head"], body["center"], body["eye_z"], body["hv"],
                      body["kd"], body["gname"], body["name"])


SHELL_OFFSET = {"crop": 0.0026, "cloth": 0.0075, "wig": 0.019}          # shell distance off the scalp (m)
# head style -> builder(body) -> object or None. Other kits add styles: HEAD_STYLES["wig_long"] = my_builder
# (a new head_shell style also needs HAIRLINE[style] and SHELL_OFFSET[style]).
HEAD_STYLES = {"shaved": lambda body: None, "crop": _shell, "cloth": _shell, "wig": _shell}


def head(body):
    return HEAD_STYLES[body["spec"].get("head", "shaved")](body)


# ---------------------------------------------------------------- costume hooks: kilt
def _kilt_bone(name):
    n = name.lower()
    return any(k in n for k in ("hips", "spine", "upleg", "leg", "pelvis", "lowerback")) and \
        not any(k in n for k in ("arm", "hand", "shoulder", "finger", "thumb", "clavicle", "foot", "toe"))


def kilt(rig, body, i, kd, gname, dom, pleated=True, length=0.44, flare=None):
    """Wrapped linen kilt hanging from N_SKIRT skirt bones (added to the rig) + rolled belt, knot and ties; the hem
    `length` m below the hips joint (0.44: knee length on a man; shorter for a child's kilt), `flare` m wider than
    the hips at the hem (KILT_FLARE).
    Returns (kilt object, skirt bone names, collider capsules)."""
    from worldkit import mocap
    flare = KILT_FLARE if flare is None else flare
    hips_b = AG.bone(rig, "Hips", "mixamorig:Hips")
    hips = hips_b.head_local
    lower = [v.co.copy() for v, g in zip(body.data.vertices, dom) if g and _kilt_bone(g)] or [v.co.copy() for v in body.data.vertices]
    # measure on the hips and legs only: in the A-pose rest the hands hang at hip height
    top, bottom = hips.z + 0.07, hips.z - length
    RINGS, SEGS = 14, 96

    def ring(z, t):
        band = [co for co in lower if abs(co.z - z) < 0.035 and abs(co.x - hips.x) < 0.32]
        cx = sum(co.x for co in band) / len(band) if band else hips.x
        cy = sum(co.y for co in band) / len(band) if band else hips.y
        rx = max((abs(co.x - cx) for co in band), default=0.17) + KILT_EASE[0] + flare * t
        ry = max((abs(co.y - cy) for co in band), default=0.12) + KILT_EASE[1] + flare * 0.8 * t
        return cx, cy, rx, ry

    meas = [ring(top + (bottom - top) * r / (RINGS - 1), r / (RINGS - 1)) for r in range(RINGS)]
    # rings must not get narrower going down (the cloth falls straight past the buttocks)
    for r in range(1, RINGS):
        cx, cy, rx, ry = meas[r]
        meas[r] = (cx, cy, max(rx, meas[r - 1][2]), max(ry, meas[r - 1][3]))
    # skirt bones: from just under the belt to the hem
    z1 = top + (bottom - top) / (RINGS - 1)
    heads, tails = [], []
    for j in range(N_SKIRT):
        a = 2 * math.pi * j / N_SKIRT - math.pi / 2
        cx, cy, rx, ry = meas[1]
        heads.append((cx + rx * math.cos(a), cy + ry * math.sin(a), z1))
        cx, cy, rx, ry = meas[-1]
        tails.append((cx + rx * math.cos(a), cy + ry * math.sin(a), bottom))
    skirt = mocap.add_skirt_bones(rig, hips_b.name, heads, tails, prefix="skirt")
    rnd = random.Random(i * 31 + 7)
    wrap0 = -math.pi / 2 + rnd.uniform(0.25, 0.6) * rnd.choice((-1, 1))   # edge of the outer wrap, near the front
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    ang_l = bm.verts.layers.float.new("ag_ang")                           # ring angle: which skirt bones carry it
    grid = []
    for r in range(RINGS):
        t = r / (RINGS - 1)
        z = top + (bottom - top) * t
        cx, cy, rx, ry = meas[r]
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            front = math.cos(a + math.pi / 2)                      # 1 at the front (-Y)
            d = 0.0
            if pleated and front > 0.25:                          # sharp accordion pleats on the front panel
                tri = abs(((a * 30 / (2 * math.pi)) % 1.0) - 0.5) * 2
                d += (0.004 + 0.011 * t) * (tri - 0.5) * min(1.0, (front - 0.25) * 4)
            d += 0.006 * t * math.sin(5 * a + i) + 0.004 * t * math.sin(9 * a + 2 * i)   # soft drape folds
            rel = (a - (wrap0 + 0.25 * t) + math.pi) % (2 * math.pi) - math.pi
            if 0.0 <= rel <= 1.7:
                d += 0.0045                                       # the overlapping outer layer
            v = bm.verts.new((cx + (rx + d) * math.cos(a), cy + (ry + d) * math.sin(a), z))
            v[hem_l] = t
            v[ang_l] = a
            row.append(v)
        grid.append(row)
    faces = []
    for r in range(RINGS - 1):
        for s in range(SEGS):
            f = bm.faces.new((grid[r][s], grid[r][(s + 1) % SEGS], grid[r + 1][(s + 1) % SEGS], grid[r + 1][s]))
            faces.append((f, 0))
    # rolled belt
    cx, cy, rx, ry = meas[0]
    belt = []
    for dz, dr in ((0.012, 0.003), (0.004, 0.0085), (-0.016, 0.0095), (-0.03, 0.0085), (-0.038, 0.003)):
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            v = bm.verts.new((cx + (rx + dr) * math.cos(a), cy + (ry + dr) * math.sin(a), top + dz))
            v[hem_l] = -0.2
            row.append(v)
        belt.append(row)
    for r in range(len(belt) - 1):
        for s in range(SEGS):
            faces.append((bm.faces.new((belt[r][s], belt[r][(s + 1) % SEGS], belt[r + 1][(s + 1) % SEGS], belt[r + 1][s])), 1))
    # knot and two hanging ties at the front
    ka = wrap0
    kp = Vector((cx + (rx + 0.012) * math.cos(ka), cy + (ry + 0.012) * math.sin(ka), top - 0.012))
    kn = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.017)["verts"]
    for v in kn:
        v.co = kp + Vector((v.co.x * 1.2, v.co.y * 0.8, v.co.z))
        v[hem_l] = -0.2
    knot_faces = {f for v in kn for f in v.link_faces}
    faces += [(f, 1) for f in knot_faces]
    outw = Vector((math.cos(ka), math.sin(ka), 0))
    side = Vector((-math.sin(ka), math.cos(ka), 0))
    for k, sgn in enumerate((-1, 1)):
        ln = 0.13 + 0.03 * k
        col = []
        for st in range(5):
            u = st / 4
            p = kp + side * (sgn * 0.012 + sgn * 0.01 * u) + outw * (0.006 + 0.01 * u) + Vector((0, 0, -ln * u))
            row = [bm.verts.new(p - side * 0.011), bm.verts.new(p + side * 0.011)]
            for v in row:
                v[hem_l] = u * 0.3
                v[ang_l] = ka
            col.append(row)
        for st in range(4):
            faces.append((bm.faces.new((col[st][0], col[st][1], col[st + 1][1], col[st + 1][0])), 1))
    for f, mi in faces:
        f.material_index = mi
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            ang = math.atan2(co.y - hips.y, co.x - hips.x)
            lp[uvl].uv = (ang * 0.2, co.z)                       # metres around and down: the weave keeps its size
    me = bpy.data.meshes.new(f"kilt_{rig.name}")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(f"kilt_{rig.name}", me)
    for cl in body.users_collection:
        cl.objects.link(ob)
    me.materials.append(linen_material(i))
    me.materials.append(linen_material(i, belt=True))
    # weights: the belt line follows the body; going down, the cloth hangs from the skirt bones
    AG.copy_weights(me, ob, body, rig, kd, gname, k=6, only=_kilt_bone)
    hem_a = me.attributes["ag_hem"].data
    ang_a = [x.value for x in me.attributes["ag_ang"].data]
    sk_groups = [ob.vertex_groups.new(name=n) for n in skirt]
    for v in me.vertices:
        t = hem_a[v.index].value
        wp = AG.smoothstep((t - 0.04) / 0.22) if t >= 0 else 0.0
        if wp <= 0.0:
            continue
        for g in v.groups:
            g.weight *= (1.0 - wp)
        x = ((ang_a[v.index] + math.pi / 2) % (2 * math.pi)) / (2 * math.pi) * N_SKIRT
        j0 = int(x) % N_SKIRT
        f = x - int(x)
        sk_groups[j0].add([v.index], wp * (1 - f), "REPLACE")
        sk_groups[(j0 + 1) % N_SKIRT].add([v.index], wp * f, "REPLACE")
    me.attributes.remove(me.attributes["ag_ang"])
    ob.parent = rig
    mod = ob.modifiers.new("arm", "ARMATURE")
    mod.object = rig
    sol = ob.modifiers.new("cloth", "SOLIDIFY")
    sol.thickness = 0.004
    sol.offset = 1.0
    sol.use_even_offset = False                           # even offset spikes where baked cloth folds sharply
    sol.thickness_clamp = 1.0
    # leg capsules for the cloth: radius from the body around each bone
    colliders = []
    for side in ("Left", "Right"):
        for a, b, pad in (("UpLeg", "Leg", 0.012), ("Leg", "Foot", 0.01)):
            ba, bb = AG.bone_name(rig, side + a), AG.bone_name(rig, side + b)
            A, Bp = rig.data.bones[ba].head_local, rig.data.bones[bb].head_local
            ab = Bp - A
            ds = []
            for co, g in zip((v.co for v in body.data.vertices), dom):
                t = (co - A).dot(ab) / ab.length_squared
                if g == ba and 0.45 < t < 0.95:                  # the leg itself, not the buttock / hip flesh
                    ds.append((co - (A + ab * t)).length)
            ds.sort()
            r = ds[int(len(ds) * LEG_Q)] if ds else 0.06
            colliders.append((ba, bb, r + pad))
    return ob, skirt, colliders


def kilt_variant(spec, seed):
    """(length m, pleated) of a body's kilt: spec "kilt_length" / "pleated", else from the seed (KILT_LENGTHS,
    pleated front for two seeds in three), so neighbours do not wear the same kilt."""
    length = spec.get("kilt_length", KILT_LENGTHS[(seed // 3) % len(KILT_LENGTHS)])
    return length, spec.get("pleated", seed % 3 != 1)


def dress(body):
    """The kilt (its linen from the body's tone index; length and pleats from kilt_variant()). The returned dict
    also gives the hem height (armature space) as "hem_z"."""
    length, pleated = kilt_variant(body["spec"], body["seed"])
    ob, skirt, colliders = kilt(body["rig"], body["mesh"], body["spec"]["tone"], body["kd"], body["gname"],
                                body["dom"], pleated=pleated, length=length)
    hips = AG.bone(body["rig"], "Hips", "mixamorig:Hips").head_local
    return dict(skirt=skirt, colliders=colliders, clothes=[ob], kilt=ob, hem_z=hips.z - length)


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
    """Kilt sway and leg collisions, simulated once over the cycle and keyed into the action (solved MARGIN
    outside the leg capsules, then every keyed frame pushed out again: no hem sinks into a thigh on deep
    strides)."""
    from worldkit import mocap
    wind = (0.0, 1.3, 0.0) if walker else (0.0, 0.0, 0.0)               # walking forward (-Y): air drag to +Y
    return mocap.bake_skirt(rig, act, body["skirt"], AG.bone_name(rig, "Hips"), body["colliders"], frames, wind=wind,
                            stiffness=80.0, damping=5.5, margin=MARGIN, project=True, hang=HANG)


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
    if kind == "sack":       # linen sack of grain, lumpy
        me = bpy.data.meshes.get("prop_sack")
        if me:
            return me
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0)
        rnd = random.Random(5)
        ph = [rnd.uniform(0, 6) for _ in range(3)]
        for v in bm.verts:
            x, y, z = v.co
            v.co = Vector((x * 0.13, y * 0.25, z * 0.11 * (1 - 0.25 * max(0.0, -z))))
            v.co *= 1.0 + 0.06 * math.sin(7 * x + ph[0]) * math.sin(5 * y + ph[1]) + 0.04 * math.sin(9 * z + ph[2])
        for f in bm.faces:
            f.smooth = True
        me = bpy.data.meshes.new("prop_sack")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(linen_material(3))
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
