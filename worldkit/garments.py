"""Garments fitted to any MPFB / agents body: wrap skirts, tunics, dresses and robes, cloaks, headcloths, hoods,
turbans, belts and loincloths, with cloth sway baked at build time and generic cloth / skin / hair materials.

    from worldkit import garments as G
    g = G.make("wrap_skirt", body, hem="above_knee", pleats="front", material=dict(preset="linen", dye="madder"))
    G.make("tunic", body, sleeves="elbow", material=dict(preset="wool", dye="woad", weathering=0.7))
    G.make("cloak", body, hem="knee", material="wool")          # layered over what the body already wears
    G.bake(body, rig, action, frames, walker=True)              # every swinging garment, keyed into the action
    plugin = G.costume(outfit=[("tunic", {}), ("belt", {}), ("cloak", dict(hem="calf"))])   # an agents costume

`body` is a worldkit.agents body dict (agents.build_body: mesh, rig, dom, kd, ...) or an MPFB body mesh (its
armature: `rig` or the mesh's parent). make(kind, body, rig, **params) validates the params (validate()), measures
the body (measure(): waist, hips, chest, shoulders, leg / torso / arm lengths, landmarks), builds the garment around
the body and the garments it already wears (layers), skins it like the body, and registers the pattern as the
library unit garment/<name> (worldkit.library; the unit holds the kind and params: any body re-fits it).

Kinds (ALIASES give other defaults: kilt, shendyt, skirt -> wrap_skirt; tunic, robe -> dress; cape -> cloak;
sash -> belt; veil -> hood):
    wrap_skirt  rings around the hips and legs + rolled belt, knot and ties; pleats front/all/none; hangs from
                `bones` skirt bones (sway and leg collisions baked)
    dress       top armpit / bust (straps) or shoulders (a shell offset from the body, with sleeves none / cap /
                elbow / wrist / fraction); below the hips the skirt hangs from skirt bones; tunic and robe
    cloak       an open arc over the shoulders around the back (`wrap`), hanging from cloak bones on the chest
                bone (torso, arm and leg colliders), optional clasp cord across the chest
    headcloth   a head shell with a rolled brow edge and a back flap (head_shell style "cloth")
    hood        a head shell with a face opening and a cowl over the neck and shoulders
    turban      a crown shell and `wraps` tilted bands, rigid on the head bone
    belt        a rolled band at the waist or hips with a knot and two ties (sash: wider, long ties)
    loincloth   a band at the hips and front / back flaps on flap bones (baked)
Each returns a Garment dict: objects, sway (skirt bones, root, colliders, bake settings) or None, hem_z, name.
Objects carry wk_garment (kind), wk_garment_unit, wk_anchor_bone / wk_anchor (rest anchor in that bone's space) and
wk_anchor_t, plus the "ag_hem" point attribute (<0 belt / anchor, 0..1 down the cloth): worldkit.peopleqa checks
garment-body intersection and garment drift / tilt from them.

Materials: cloth_material(dict(preset, color, tone, dye, dye_strength, weathering, trim, name)) with PRESETS linen,
wool, leather, cotton, silk and natural DYES (madder, indigo, woad, weld, saffron, walnut, kermes, murex, black...);
weathering 0..1 (0.5: normal wear, dirt toward the hem; above: sun-faded); skin_material (MPFB photographic skin
recoloured to a tone, SSS, pores, sweat, dust, stubble), skin_masks(body) (the vertex masks it reads),
hair_material, grey_material.
Pure helpers (no Blender, tested in tests/test_garments.py): validate, resolve_material, measure, fit_ring,
hem_height, ring_bone, capsule_depth, tilt_deg, drift, unit_name, register.
"""
import hashlib
import json
import math
import os
import random

try:                                                     # the pure part works without Blender (pytest)
    import bmesh
    import bpy
    from mathutils import Vector
except ImportError:                                      # pragma: no cover
    bmesh = bpy = Vector = None

LICENCE = "CC0 (procedural: worldkit.garments)"

# ---------------------------------------------------------------- materials: presets and dyes (pure data)
DIRT = (0.40, 0.31, 0.21)                                # dust / earth toward the hem (linear RGB)
PRESETS = {
    # color: undyed fibre (linear RGB); warm: the per-instance warm/cool tint; weave: thread bands per UV metre
    # (0: none, grain instead); crease: vertical creases in the bump; dirt: hem dirt (per instance random a, b)
    "linen":   dict(color=(0.58, 0.51, 0.39), warm=(0.93, 0.9, 0.84), rough=0.86, sheen=0.5, sheen_rough=None,
                    sss=0.12, weave=450.0, weave_trim=260.0, crease=2.5, bump=0.18, grain=0.0, aniso=0.0, coat=0.0),
    "wool":    dict(color=(0.46, 0.41, 0.33), warm=(0.95, 0.92, 0.88), rough=0.95, sheen=0.85, sheen_rough=0.55,
                    sss=0.05, weave=180.0, weave_trim=110.0, crease=1.2, bump=0.32, grain=0.0, aniso=0.0, coat=0.0),
    "leather": dict(color=(0.24, 0.14, 0.075), warm=(0.95, 0.9, 0.85), rough=0.55, sheen=0.0, sheen_rough=None,
                    sss=0.0, weave=0.0, weave_trim=0.0, crease=0.8, bump=0.22, grain=300.0, aniso=0.0, coat=0.12),
    "cotton":  dict(color=(0.74, 0.71, 0.64), warm=(0.95, 0.93, 0.9), rough=0.9, sheen=0.35, sheen_rough=None,
                    sss=0.1, weave=620.0, weave_trim=320.0, crease=2.0, bump=0.14, grain=0.0, aniso=0.0, coat=0.0),
    "silk":    dict(color=(0.70, 0.62, 0.50), warm=(0.97, 0.95, 0.92), rough=0.32, sheen=0.3, sheen_rough=None,
                    sss=0.15, weave=1200.0, weave_trim=700.0, crease=1.5, bump=0.05, grain=0.0, aniso=0.6, coat=0.0),
    # coarse sack cloth (grain sacks, bags: hessian, palm fibre, halfa grass): loose heavy weave, dark tan, fully
    # matte; never a bleached linen (a pale smooth sack in the sun reads as a white plastic cylinder)
    "sackcloth": dict(color=(0.29, 0.22, 0.14), warm=(0.94, 0.9, 0.84), rough=0.97, sheen=0.25, sheen_rough=0.7,
                      sss=0.0, weave=95.0, weave_trim=60.0, crease=1.8, bump=0.45, grain=0.0, aniso=0.0, coat=0.0),
}
DYES = {   # natural dyes, linear RGB of a full-strength dye on undyed cloth
    "undyed": None, "madder": (0.42, 0.07, 0.045), "kermes": (0.45, 0.03, 0.05), "indigo": (0.04, 0.07, 0.2),
    "woad": (0.11, 0.18, 0.3), "weld": (0.6, 0.5, 0.12), "saffron": (0.68, 0.36, 0.06), "walnut": (0.17, 0.1, 0.055),
    "green": (0.13, 0.21, 0.08), "murex": (0.22, 0.04, 0.16), "black": (0.025, 0.024, 0.026),
    "ochre": (0.45, 0.25, 0.08), "white": (0.8, 0.78, 0.72),
}
KIND_MATERIAL = {"wrap_skirt": "linen", "dress": "linen", "cloak": "wool", "headcloth": "linen", "hood": "wool",
                 "turban": "cotton", "belt": "leather", "loincloth": "linen"}


def _lerp3(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def resolve_material(spec=None, kind=None, **kw):
    """A material spec (None, a preset name or a dict) -> every value the cloth shader needs:
    preset, color (after dye, tone and fading), warm, rough, sheen, sss, weave, crease, bump, grain, aniso, coat,
    dirt (a, b: hem dirt = r * a + b per instance), stain, trim, dirt_color, name.
    dict keys: preset, color (rgb: the undyed cloth), dye (DYES name or rgb), dye_strength (0..1), tone (-1..1:
    darker .. lighter), weathering (0..1; 0.5 normal: dirt at the hem, above: sun-faded too), trim (belts and rolled
    edges: coarser twisted weave, 14 % darker), name (material name; default from the values)."""
    if spec is None:
        spec = {}
    elif isinstance(spec, str):
        spec = dict(preset=spec)
    else:
        spec = dict(spec)
    spec.update(kw)
    preset = spec.get("preset") or KIND_MATERIAL.get(kind, "linen")
    if preset not in PRESETS:
        raise ValueError(f"garments: unknown material preset {preset!r} ({', '.join(PRESETS)})")
    unknown = set(spec) - {"preset", "color", "dye", "dye_strength", "tone", "weathering", "trim", "name", "dirt_color"}
    if unknown:
        raise ValueError(f"garments: unknown material keys {sorted(unknown)}")
    P = PRESETS[preset]
    color = tuple(float(c) for c in (spec.get("color") or P["color"]))
    if len(color) != 3 or not all(0.0 <= c <= 1.0 for c in color):
        raise ValueError(f"garments: material color must be 3 values in 0..1, got {color}")
    dye = spec.get("dye")
    if dye is not None and dye != "undyed":
        rgb = DYES.get(dye) if isinstance(dye, str) else tuple(dye)
        if rgb is None or (isinstance(dye, str) and dye not in DYES):
            raise ValueError(f"garments: unknown dye {dye!r} ({', '.join(DYES)})")
        s = float(spec.get("dye_strength", 1.0))
        if not 0.0 <= s <= 1.0:
            raise ValueError("garments: dye_strength must be in 0..1")
        color = _lerp3(color, rgb, s)
    tone = float(spec.get("tone", 0.0))
    if not -1.0 <= tone <= 1.0:
        raise ValueError("garments: tone must be in -1..1")
    if tone:
        color = tuple(min(1.0, c * (1.0 + 0.3 * tone)) for c in color)
    w = float(spec.get("weathering", 0.5))
    if not 0.0 <= w <= 1.0:
        raise ValueError("garments: weathering must be in 0..1")
    fade = max(0.0, w - 0.5) * 0.6                       # sun-faded toward a pale grey of the same lightness
    if fade:
        lum = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
        color = _lerp3(color, (min(1.0, lum * 1.25),) * 3, fade)
    trim = bool(spec.get("trim", False))
    if trim:
        color = tuple(c * 0.86 for c in color)
    out = dict(preset=preset, color=color, warm=P["warm"], rough=P["rough"], sheen=P["sheen"], sheen_rough=P["sheen_rough"],
               sss=P["sss"], weave=P["weave_trim"] if trim else P["weave"], crease=P["crease"], bump=P["bump"],
               grain=P["grain"], aniso=P["aniso"], coat=P["coat"], dirt=(1.4 * w, 0.4 * w), stain=0.36 * w,
               trim=trim, dirt_color=tuple(spec.get("dirt_color") or DIRT))
    out["name"] = spec.get("name") or f"cloth_{preset}_{_digest(out)[:8]}"
    return out


# ---------------------------------------------------------------- params: schema and validation (pure)
LANDMARKS = ("hip", "thigh", "above_knee", "knee", "calf", "ankle", "floor")
SLEEVES = {"none": 0.0, "cap": 0.2, "elbow": 0.5, "forearm": 0.75, "wrist": 0.97}
_COMMON = dict(label=(None, ("str",)), variant=(0, ("int", 0, 10 ** 9)), material=(None, ("material",)))


def _sway_params(stiffness=80.0, damping=5.5, margin=0.03, hang=0.8, wind=1.3, gravity=0.35):
    """Bake settings of a swinging garment (worldkit.mocap.bake_skirt): spring stiffness and damping, collision
    margin off the capsules, hang (0 rigid on the root bone .. 1 plumb), wind = drag of walking (m/s2), gravity."""
    return dict(stiffness=(stiffness, ("num", 1.0, 2000.0)), damping=(damping, ("num", 0.0, 200.0)),
                margin=(margin, ("num", 0.0, 0.2)), hang=(hang, ("num", 0.0, 1.0)), wind=(wind, ("num", 0.0, 20.0)),
                gravity=(gravity, ("num", 0.0, 2.0)))


_SWAY = _sway_params()
SCHEMA = {
    "wrap_skirt": dict(_COMMON, **_SWAY, label=("wrapskirt", ("str",)), hem=("above_knee", ("hem",)),
                       top=(None, ("opt", 0.0, 0.4)), pleats=("front", ("choice", ("front", "all", "none"))),
                       pleat_count=(30, ("int", 4, 400)), pleat_depth=(1.0, ("num", 0.0, 4.0)),
                       flare=(0.022, ("num", 0.0, 0.6)), ease=((0.012, 0.016), ("pair", 0.0, 0.3)),
                       drape=(1.0, ("num", 0.0, 5.0)), wrap=(1.7, ("num", 0.0, 6.3)), belt=(True, ("bool",)),
                       knot=(True, ("bool",)), ties=(0.13, ("num", 0.0, 1.5)), bones=(16, ("int", 4, 64)),
                       rings=(14, ("int", 4, 80)), segs=(96, ("int", 16, 384)), leg_q=(0.7, ("num", 0.05, 1.0)),
                       trim=(None, ("material",))),
    "dress": dict(_COMMON, **_sway_params(150.0, 9.0, 0.02, 0.8, 0.8), label=("dress", ("str",)), top=("armpit", ("choice", ("armpit", "bust", "shoulders"))),
                  top_drop=(None, ("opt", 0.0, 0.5)), hem=("calf", ("hem",)), flare=(0.03, ("num", 0.0, 0.8)),
                  ease=((0.012, 0.014), ("pair", 0.0, 0.3)), straps=(True, ("bool",)), strap_width=(0.018, ("num", 0.005, 0.1)),
                  sleeves=("none", ("sleeve",)), sleeve_flare=(0.0, ("num", 0.0, 0.2)), neckline=(0.05, ("num", 0.0, 0.3)),
                  shell_offset=(0.007, ("num", 0.002, 0.05)), waist=(None, ("opt", -0.3, 0.6)),
                  folds=(1.0, ("num", 0.0, 5.0)), bones=(12, ("int", 4, 64)), rings=(22, ("int", 4, 80)),
                  segs=(72, ("int", 16, 384)), leg_q=(0.9, ("num", 0.05, 1.0))),
    "cloak": dict(_COMMON, **_sway_params(60.0, 4.5, 0.025, 0.85, 1.6), label=("cloak", ("str",)), hem=("knee", ("hem",)), wrap=(0.55, ("num", 0.2, 0.95)),
                  top=(None, ("opt", 0.0, 0.2)), offset=(0.02, ("num", 0.004, 0.1)), flare=(0.06, ("num", 0.01, 0.6)),
                  arm_room=(0.1, ("num", 0.0, 0.4)), clasp=(True, ("bool",)), bones=(12, ("int", 3, 48)),
                  rows=(24, ("int", 6, 80)), segs=(48, ("int", 8, 256)), leg_q=(0.9, ("num", 0.05, 1.0)),
                  trim=(None, ("material",))),
    "headcloth": dict(_COMMON, label=("headcloth", ("str",)), style=("cloth", ("str",)), offset=(None, ("opt", 0.0, 0.1)),
                      hairline=(None, ("profile",))),
    "hood": dict(_COMMON, label=("hood", ("str",)), offset=(0.02, ("num", 0.004, 0.1)), cowl=(0.12, ("num", 0.0, 0.5)),
                 cowl_flare=(0.04, ("num", 0.0, 0.3)), peak=(0.03, ("num", 0.0, 0.2)), hairline=(None, ("profile",))),
    "turban": dict(_COMMON, label=("turban", ("str",)), wraps=(6, ("int", 1, 20)), height=(0.085, ("num", 0.02, 0.3)),
                   thickness=(0.026, ("num", 0.005, 0.1)), tilt=(9.0, ("num", 0.0, 40.0)), offset=(0.012, ("num", 0.0, 0.08)),
                   tail=(0.0, ("num", 0.0, 0.6)), hairline=(None, ("profile",))),
    "belt": dict(_COMMON, label=("belt", ("str",)), at=("hips", ("at",)), width=(0.035, ("num", 0.005, 0.3)),
                 thickness=(0.009, ("num", 0.002, 0.05)), ease=(0.012, ("num", 0.0, 0.1)), knot=(True, ("bool",)),
                 knot_angle=(None, ("opt", -7.0, 7.0)), knot_size=(0.017, ("num", 0.0, 0.08)), ties=(0.13, ("num", 0.0, 1.0)),
                 tie_width=(0.022, ("num", 0.005, 0.15)), segs=(96, ("int", 16, 384))),
    "loincloth": dict(_COMMON, **_sway_params(90.0, 6.0, 0.015, 0.85, 1.0),
                      label=("loincloth", ("str",)), top=(0.03, ("num", -0.1, 0.3)), band=(0.03, ("num", 0.005, 0.2)),
                      front=(0.22, ("num", 0.0, 0.9)), back=(0.18, ("num", 0.0, 0.9)), width=(0.6, ("num", 0.1, 1.5)),
                      offset=(0.01, ("num", 0.002, 0.08)), leg_q=(0.9, ("num", 0.05, 1.0)), segs=(64, ("int", 16, 256))),
}
ALIASES = {
    "kilt": ("wrap_skirt", dict(label="kilt")), "shendyt": ("wrap_skirt", dict(label="kilt")),
    "skirt": ("wrap_skirt", dict(label="skirt", pleats="none", hem="calf", wrap=0.9)),
    "tunic": ("dress", dict(label="tunic", top="shoulders", sleeves="elbow", hem="above_knee", flare=0.05, straps=False,
                            stiffness=110.0, damping=7.0, wind=1.0)),
    "robe": ("dress", dict(label="robe", top="shoulders", sleeves="wrist", sleeve_flare=0.03, hem="ankle", flare=0.1,
                           straps=False, stiffness=130.0, damping=8.0, wind=0.9)),
    "cape": ("cloak", dict(label="cape", hem="hip", wrap=0.5)),
    "sash": ("belt", dict(label="sash", width=0.07, thickness=0.012, ties=0.35, tie_width=0.05, knot_size=0.024,
                          material="cotton")),
    "veil": ("hood", dict(label="veil", offset=0.008, cowl=0.22, cowl_flare=0.08, peak=0.0, material="linen")),
}
KINDS = tuple(SCHEMA) + tuple(ALIASES)


def _check(kind, key, val, rule):
    t = rule[0]
    bad = ValueError(f"garments: {kind}.{key}={val!r} is not a valid {t}" + (f" {rule[1:]}" if len(rule) > 1 else ""))
    if t == "str":
        if val is not None and not isinstance(val, str):
            raise bad
        if isinstance(val, str) and ("/" in val or "@" in val or not val):
            raise bad
        return val
    if t == "bool":
        if not isinstance(val, bool):
            raise bad
        return val
    if t in ("num", "int", "opt"):
        if val is None and t == "opt":
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not rule[1] <= val <= rule[2]:
            raise bad
        if t == "int" and int(val) != val:
            raise bad
        return int(val) if t == "int" else float(val)
    if t == "choice":
        if val not in rule[1]:
            raise bad
        return val
    if t == "pair":
        if not isinstance(val, (list, tuple)) or len(val) != 2 or not all(
                isinstance(x, (int, float)) and rule[1] <= x <= rule[2] for x in val):
            raise bad
        return (float(val[0]), float(val[1]))
    if t == "hem":                                   # a landmark, or metres below the hips joint
        if isinstance(val, str):
            if val not in LANDMARKS:
                raise ValueError(f"garments: {kind}.{key}={val!r}: landmarks are {', '.join(LANDMARKS)} "
                                 "(or metres below the hips joint)")
            return val
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.02 <= val <= 1.6:
            raise bad
        return float(val)
    if t == "at":                                    # waist / hips, or metres above the hips joint
        if val in ("waist", "hips"):
            return val
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not -0.3 <= val <= 0.6:
            raise bad
        return float(val)
    if t == "sleeve":
        if isinstance(val, str):
            if val not in SLEEVES:
                raise ValueError(f"garments: {kind}.{key}={val!r}: sleeves are {', '.join(SLEEVES)} or a fraction 0..1")
            return val
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= val <= 1.0:
            raise bad
        return float(val)
    if t == "profile":                               # a HAIRLINES name or [(azimuth deg, dz m), ...]
        if val is None or isinstance(val, str):
            return val
        if not isinstance(val, (list, tuple)) or len(val) < 2:
            raise bad
        return [(float(a), float(z)) for a, z in val]
    if t == "material":
        if val is None:
            return None
        resolve_material(val, kind=kind)             # raises on a bad preset / dye / range
        return dict(preset=val) if isinstance(val, str) else dict(val)
    raise bad


def validate(kind, params=None):
    """(base kind, full params): defaults filled in (aliases first), unknown keys and out-of-range values refused
    (ValueError)."""
    params = dict(params or {})
    if kind in ALIASES:
        base, extra = ALIASES[kind]
        params = dict(extra, **params)
    elif kind in SCHEMA:
        base = kind
    else:
        raise ValueError(f"garments: unknown kind {kind!r} ({', '.join(KINDS)})")
    sch = SCHEMA[base]
    unknown = set(params) - set(sch)
    if unknown:
        raise ValueError(f"garments: {kind} has no parameter(s) {sorted(unknown)} (known: {', '.join(sorted(sch))})")
    out = {}
    for key, (default, rule) in sch.items():
        out[key] = _check(kind, key, params.get(key, default), rule)
    if base == "dress" and out["top"] != "shoulders" and _sleeve_frac(out["sleeves"]) > 0:
        raise ValueError(f"garments: {kind}: sleeves need top='shoulders' (got top={out['top']!r})")
    if out.get("label") is None:
        out["label"] = base.replace("_", "")
    if "_" in out["label"]:
        raise ValueError(f"garments: {kind}.label must not contain '_' (got {out['label']!r})")
    return base, out


def _sleeve_frac(s):
    return SLEEVES[s] if isinstance(s, str) else float(s)


# ---------------------------------------------------------------- measurements (pure)
ARM_WORDS = ("arm", "hand", "finger", "thumb")
LEG_WORDS = ("upleg", "leg", "foot", "toe")


def torso_bone(name):
    """A bone that moves the torso (not an arm, hand or finger)."""
    n = (name or "").lower()
    return bool(n) and not any(k in n for k in ARM_WORDS)


def upper_bone(name):
    """Spine, neck, shoulders (clavicles): what a cloak's yoke rests on (no head, arms or legs)."""
    n = (name or "").lower()
    return torso_bone(name) and not any(k in n for k in ("upleg", "leg", "foot", "toe", "head"))


def lower_bone(name):
    """Hips, spine and legs (the bones a skirt is fitted on), not arms, shoulders, feet."""
    n = (name or "").lower()
    return any(k in n for k in ("hips", "spine", "upleg", "leg", "pelvis", "lowerback")) and \
        not any(k in n for k in ("arm", "hand", "shoulder", "finger", "thumb", "clavicle", "foot", "toe"))


def fit_ring(points, z, band=0.035, cx0=0.0, max_dx=0.32, default=(0.17, 0.12), cy0=0.0):
    """Body cross-section at height z: (cx, cy, half-width, half-depth) of the points (indexable x, y, z) within
    `band` of z and `max_dx` of cx0 (arms hanging beside the hips stay out); (cx0, cy0) and the `default` half
    sizes when no point is in the band."""
    sel = [p for p in points if abs(p[2] - z) < band and abs(p[0] - cx0) < max_dx]
    cx = sum(p[0] for p in sel) / len(sel) if sel else cx0
    cy = sum(p[1] for p in sel) / len(sel) if sel else cy0
    rx = max((abs(p[0] - cx) for p in sel), default=default[0])
    ry = max((abs(p[1] - cy) for p in sel), default=default[1])
    return cx, cy, rx, ry


def ellipse_perimeter(rx, ry):
    """Ramanujan's approximation (girth of a fitted cross-section)."""
    h = ((rx - ry) / (rx + ry)) ** 2 if rx + ry > 0 else 0.0
    return math.pi * (rx + ry) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def monotone(rings, mask=None):
    """Rings (cx, cy, rx, ry) top to bottom that never get narrower going down (cloth falls straight past the
    buttocks): ring r takes the max of its size and ring r-1's where mask[r] (default: all but the first)."""
    out = list(rings)
    for r in range(1, len(out)):
        if mask is not None and not mask[r]:
            continue
        cx, cy, rx, ry = out[r]
        out[r] = (cx, cy, max(rx, out[r - 1][2]), max(ry, out[r - 1][3]))
    return out


def _dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def measure(points, joints, step=0.02):
    """Body measurements (m, armature space, z up) from points [(x, y, z, bone name)] and joints {hips, chest, neck,
    head, lshoulder, rshoulder, lelbow, lwrist, knee, ankle: (x, y, z)}:
    hips_z, knee_z, ankle_z, neck_z, shoulder_z, height, leg (hips to ankle), torso (hips to neck), arm (shoulder
    to wrist), shoulders (joint span) and shoulder_width (flesh), waist_z (narrowest torso section between the
    hips and the chest), waist / hips / chest girths and their half widths / depths (waist_w, waist_d...)."""
    J = joints
    hz, nz = J["hips"][2], J["neck"][2]
    torso_pts = [p for p in points if torso_bone(p[3])]
    m = dict(hips_z=hz, knee_z=J["knee"][2], ankle_z=J["ankle"][2], neck_z=nz,
             shoulder_z=(J["lshoulder"][2] + J["rshoulder"][2]) / 2, leg=hz - J["ankle"][2], torso=nz - hz,
             arm=_dist(J["lshoulder"], J["lelbow"]) + _dist(J["lelbow"], J["lwrist"]),
             shoulders=_dist(J["lshoulder"], J["rshoulder"]),
             height=(max(p[2] for p in points) - min(p[2] for p in points)) if points else 0.0)
    cx0 = J["hips"][0]
    best = None
    z = hz + 0.15 * m["torso"]
    while z <= hz + 0.6 * m["torso"]:
        cx, cy, rx, ry = fit_ring(torso_pts, z, band=0.015, cx0=cx0, max_dx=0.3)
        g = ellipse_perimeter(rx, ry)
        if best is None or g < best[0]:
            best = (g, z, rx, ry)
        z += step
    if best is None:
        best = (0.0, hz + 0.3 * m["torso"], 0.0, 0.0)
    m.update(waist=best[0], waist_z=best[1], waist_w=best[2], waist_d=best[3])
    hip = None
    z = hz - 0.12 * m["leg"]
    while z <= hz + 0.1 * m["torso"]:
        cx, cy, rx, ry = fit_ring(torso_pts, z, band=0.015, cx0=cx0, max_dx=0.3)
        g = ellipse_perimeter(rx, ry)
        if hip is None or g > hip[0]:
            hip = (g, z, rx, ry)
        z += step
    m.update(hips=hip[0], hips_at=hip[1], hips_w=hip[2], hips_d=hip[3])
    cz = m["shoulder_z"] - 0.18 * m["torso"]
    cx, cy, rx, ry = fit_ring(torso_pts, cz, band=0.015, cx0=cx0, max_dx=0.25)
    m.update(chest=ellipse_perimeter(rx, ry), chest_z=cz, chest_w=rx, chest_d=ry)
    band = [p for p in points if abs(p[2] - m["shoulder_z"]) < 0.04]
    m["shoulder_width"] = (max(p[0] for p in band) - min(p[0] for p in band)) if band else m["shoulders"]
    return m


def hem_height(meas, hem):
    """Hem height (armature z) of a landmark name (LANDMARKS) or of a float: metres below the hips joint."""
    hz, kz, az = meas["hips_z"], meas["knee_z"], meas["ankle_z"]
    if not isinstance(hem, str):
        return hz - hem
    return {"hip": hz - 0.25 * (hz - kz), "thigh": hz - 0.6 * (hz - kz), "above_knee": kz + 0.12 * (hz - kz),
            "knee": kz - 0.03, "calf": (kz + az) / 2, "ankle": az + 0.07, "floor": az + 0.02}[hem]


def ring_bone(angle, n):
    """Skirt bones j0, j1 (n around the ring, bone 0 at the front -Y) carrying a vertex at ring angle `angle`
    (rad, atan2 of y, x), and the share f of j1."""
    x = ((angle + math.pi / 2) % (2 * math.pi)) / (2 * math.pi) * n
    j0 = int(x) % n
    return j0, (j0 + 1) % n, x - int(x)


def arc_bone(u, n):
    """Bones j0, j1 of an open arc of n bones carrying a vertex at arc coordinate u (0..1), share f of j1."""
    x = max(0.0, min(1.0, u)) * (n - 1)
    j0 = min(int(x), n - 2) if n > 1 else 0
    return j0, min(j0 + 1, n - 1), x - j0


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- check math (pure; used by worldkit.peopleqa)
def capsule_depth(x, a, b, r, skip=0.0):
    """How deep point x is inside the capsule from a to b of radius r (<= 0: outside); the first `skip` of the
    segment does not count (a hip joint deep inside the pelvis)."""
    ab = [b[i] - a[i] for i in range(3)]
    L2 = sum(c * c for c in ab)
    t = sum((x[i] - a[i]) * ab[i] for i in range(3)) / max(L2, 1e-12)
    if t < skip:
        return -1.0
    t = min(1.0, max(0.0, t))
    c = [a[i] + ab[i] * t for i in range(3)]
    return r - _dist(x, c)


def tilt_deg(top, bottom):
    """Degrees between the axis bottom -> top and the vertical (0: hanging plumb)."""
    ax = [top[i] - bottom[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in ax))
    if n < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, ax[2] / n))))


def drift(rest, now):
    """Distance between a garment anchor at rest and now, both in the anchor bone's space (m)."""
    return _dist(rest, now)


# ---------------------------------------------------------------- hand props (pure: agents placement, peopleqa guards)
GRIP_TOL = 0.06          # m between a palm and the surface of the prop it holds (peopleqa hand_prop_detached)
STAFF_LEAN = 25.0        # deg off vertical: a planted staff leaning more is held by a gesturing hand
STAFF_TOP = 0.32         # m of staff above the farthest palm (an official's staff reaches the shoulder)


def seg_dist(p, a, b):
    """Distance from point p to the segment a-b (3-tuples)."""
    ab = [b[i] - a[i] for i in range(3)]
    L2 = sum(c * c for c in ab)
    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, sum((p[i] - a[i]) * ab[i] for i in range(3)) / L2))
    return _dist(p, [a[i] + ab[i] * t for i in range(3)])


def grip_gap(palm, p0, p1, radius=0.0):
    """How far (m) a palm is from the surface of the prop it should hold, the prop's grip being the segment p0-p1
    of `radius` (0: the palm touches it or closes around it)."""
    return max(0.0, seg_dist(palm, p0, p1) - radius)


def staff_plan(palm_track, side=1.0, out=0.10, ahead=0.06, top=STAFF_TOP, ground=0.0):
    """A staff planted on the ground beside the hand that holds it, from that palm's positions over the motion
    (armature space, the rig facing -Y; side +1 when the hand is on the +X side): dict(foot, length, lean, slide).
    foot: under the mean palm, `out` m outward and `ahead` m forward, on `ground` (fixed: the staff does not walk);
    length: the farthest palm from the foot + `top` (the hand never runs off the staff's end); lean: the largest
    angle (deg) of foot -> palm off vertical (> STAFF_LEAN: the hand gestures, the staff would swing like a pole);
    slide: how far (m) the hand slides along the staff over the motion."""
    pts = [tuple(float(c) for c in q) for q in palm_track]
    if not pts:
        raise ValueError("staff_plan: empty palm track")
    n = len(pts)
    m = [sum(q[i] for q in pts) / n for i in range(3)]
    foot = (m[0] + (1.0 if side >= 0 else -1.0) * out, m[1] - ahead, ground)
    ds = [_dist(q, foot) for q in pts]
    lean = max(tilt_deg(q, foot) for q in pts)
    return dict(foot=foot, length=max(ds) + top, lean=lean, slide=max(ds) - min(ds))


def staff_hand(leans, want="Left", limit=STAFF_LEAN):
    """Which hand holds a planted staff: `want` ("Left" / "Right"), unless it gestures (lean > limit) and the other
    hand is calmer; "auto": the calmer hand. leans: {"Left": deg, "Right": deg} (staff_plan lean)."""
    other = {"Left": "Right", "Right": "Left"}
    if want not in other:
        return min(sorted(leans), key=lambda k: leans[k])
    o = other[want]
    if leans.get(want, 0.0) > limit and o in leans and leans[o] < leans[want]:
        return o
    return want


# ---------------------------------------------------------------- library units (pure)
def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, float):
        return round(v, 6)
    return v


def _digest(v):
    return hashlib.sha1(json.dumps(_plain(v), sort_keys=True).encode()).hexdigest()


def unit_name(kind, params, prefix=None):
    """garment unit name: <prefix or label>_<8 hex of the params> (the same pattern always gets the same name)."""
    return f"{prefix or params.get('label') or kind}_{_digest(dict(kind=kind, params=params))[:8]}"


_REGISTERED = {}


def register(kind, name, params, tags=(), note=""):
    """Record the garment pattern as the library unit garment/<name> (worldkit.library): kind + params, the
    procedural source and the licence. Idempotent: the same name with the same params adds no version.
    WORLDKIT_GARMENT_LIBRARY=0 turns registration off. Returns the library Item, or None (off / failed)."""
    if os.environ.get("WORLDKIT_GARMENT_LIBRARY", "1") in ("0", "false", "no"):
        return None
    from . import library as L
    payload = dict(kind=kind, params=_plain(params))
    key = (L.ROOT, name)
    if _REGISTERED.get(key) == payload:
        return L.get(f"garment/{name}")
    try:
        it = L.get(f"garment/{name}")
        if it.get("params") == payload:
            _REGISTERED[key] = payload
            return it
    except KeyError:
        pass
    it = L.add("garment", name, tags=["garment", kind, params.get("label") or kind] + list(tags), licence=LICENCE,
               source=dict(code="worldkit.garments.make", kind=kind), params=payload,
               note=note or f"{kind} pattern: worldkit.garments.make({kind!r}, body, **params) fits it to any body")
    _REGISTERED[key] = payload
    return it


# ================================================================ Blender
def log(*a):
    print("GARMENTS", *a, flush=True)


def _AG():
    from . import agents
    return agents


def _bn(rig, *names):
    """First of `names` the rig has (cmu_mb or mixamorig:), or None."""
    for n in names:
        for m in (n, "mixamorig:" + n):
            if m in rig.data.bones:
                return m
    return None


def chest_bone(rig):
    return _bn(rig, "Spine2", "Spine1", "Spine")


def joints(rig):
    """Rest joint positions (armature space) measure() needs."""
    B = rig.data.bones

    def h(*n):
        b = _bn(rig, *n)
        return tuple(B[b].head_local) if b else None

    J = dict(hips=h("Hips"), chest=h("Spine2", "Spine1", "Spine"), neck=h("Neck"), head=h("Head"),
             lshoulder=h("LeftArm"), rshoulder=h("RightArm"), lelbow=h("LeftForeArm"), lwrist=h("LeftHand"),
             knee=h("LeftLeg"), ankle=h("LeftFoot"))
    missing = [k for k, v in J.items() if v is None]
    if missing:
        raise KeyError(f"garments: rig {rig.name} lacks bones for {missing}")
    return J


def fit(body, rig=None):
    """The fitting context of a body: an agents body dict (completed in place: dom, kd, gname, meas, worn) or a
    body mesh (its rig: `rig` or the mesh's parent)."""
    AG = _AG()
    if isinstance(body, dict):
        b = body
        if rig is not None and b.get("rig") is None:
            b["rig"] = rig
    else:
        rig = rig or body.parent
        b = dict(mesh=body, rig=rig, spec={}, seed=0, name=body.name, parts=[])
    mesh, rig = b["mesh"], b["rig"]
    if rig is None:
        raise ValueError("garments: the body has no armature (pass rig=)")
    b.setdefault("name", mesh.name)
    b.setdefault("spec", {})
    b.setdefault("seed", 0)
    if b.get("dom") is None:
        b["dom"] = AG.dominant_bones(mesh, rig)
    if b.get("kd") is None or b.get("gname") is None:
        b["kd"], b["gname"] = AG._body_kd(mesh)
    if b.get("meas") is None:
        b["meas"] = measure([(v.co.x, v.co.y, v.co.z, g) for v, g in zip(mesh.data.vertices, b["dom"])], joints(rig))
    b.setdefault("worn", [])
    return b


def _head(ctx):
    if ctx.get("center") is None or ctx.get("hv") is None:
        dom, hv, c, ez = _AG()._head_info(ctx["mesh"], ctx["rig"], ctx.get("parts") or [])
        ctx.update(hv=hv, center=c, eye_z=ez)
    return ctx["center"], ctx["eye_z"], ctx["hv"]


def _body_points(ctx, keep=None, worn=True):
    """Rest points (Vector, bone) of the body (bone filter `keep`) + the body-region garments already worn."""
    out = [(v.co, g) for v, g in zip(ctx["mesh"].data.vertices, ctx["dom"]) if keep is None or keep(g)]
    if worn:
        for g in ctx.get("worn", ()):
            if g.get("region") == "body":
                for ob in g["objects"]:
                    out += [(v.co, "garment") for v in ob.data.vertices]
    return out


def _bvh_rest(ctx, worn=True):
    """BVH trees of the body at rest (and of the body garments already worn, their faces turned to face away
    from the body axis, whatever their winding), cached per number of worn garments."""
    from mathutils.bvhtree import BVHTree
    key = (len(ctx.get("worn", ())) if worn else -1)
    cache = ctx.setdefault("_bvh", {})
    if key in cache:
        return cache[key]
    me = ctx["mesh"].data
    out = [BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [list(p.vertices) for p in me.polygons])]
    if worn:
        m = ctx["meas"]
        hx, hy = ctx["rig"].data.bones[_bn(ctx["rig"], "Hips")].head_local.copy().xy
        z0, z1 = m["hips_z"] - 0.1, m["neck_z"] - 0.08
        for g in ctx.get("worn", ()):
            if g.get("region") != "body":
                continue
            for ob in g["objects"]:
                d = ob.data
                if not d.polygons:
                    continue
                polys = []
                for poly in d.polygons:
                    c = poly.center
                    ref = Vector((hx, hy, min(max(c.z, z0), z1)))
                    vs = list(poly.vertices)
                    polys.append(vs if poly.normal.dot(c - ref) >= 0 else vs[::-1])
                out.append(BVHTree.FromPolygons([v.co.copy() for v in d.vertices], polys))
    cache[key] = out
    return out


def clear_of(co, trees, gap):
    """`co` pushed out of every tree's surface to at least `gap` (outside: the side the face normal points to)."""
    q = co.copy()
    for t in trees:
        for _ in range(2):
            loc, nrm, _i, dist = t.find_nearest(q)
            if loc is None:
                break
            side = (q - loc).dot(nrm)
            if side >= gap or (side > 0 and dist > gap * 3):
                break
            q = loc + nrm * gap
    return q


# ---------------------------------------------------------------- materials (Blender)
def cloth_material(spec=None, kind=None, **kw):
    """A cloth material from resolve_material(spec): weave (or leather grain) in UV metres, creases running down
    the cloth, dirt toward the hem ("ag_hem" attribute) and a warm / cool tint per instance (Object Info random).
    Reused when a material of that name exists."""
    AG = _AG()
    r = resolve_material(spec, kind=kind, **kw)
    name = r["name"]
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    _n, _mix, _math, _attr, _uv, _bump = AG.node, AG.mix, AG.fmath, AG.attr, AG.uv, AG.bump
    rgb = r["color"]
    m, nt, b = AG.new_mat(name)
    r_tint, r_dirt, _ = AG.instance_random(nt)
    uv = _uv(nt)
    w = r["warm"]
    base = _mix(nt, tuple(rgb), (rgb[0] * w[0], rgb[1] * w[1], rgb[2] * w[2]), r_tint)   # warm / cool, per instance
    hem = _attr(nt, "ag_hem")
    nz = _n(nt, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 5.0
    nt.links.new(uv, nz.inputs["Vector"])
    dirt = _math(nt, "MULTIPLY", _math(nt, "POWER", hem, 2.2), _math(nt, "MULTIPLY_ADD", r_dirt, r["dirt"][0], r["dirt"][1]))
    dirt = _math(nt, "MULTIPLY", dirt, _math(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 1.2, 0.4), clamp=True)
    base = _mix(nt, base, r["dirt_color"], dirt)
    stain = _math(nt, "MULTIPLY", _math(nt, "POWER", _math(nt, "SUBTRACT", 1.0, hem, clamp=True), 8.0), r["stain"])
    base = _mix(nt, base, (rgb[0] * 0.7, rgb[1] * 0.64, rgb[2] * 0.52), stain)
    nt.links.new(base, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = r["rough"]
    b.inputs["Sheen Weight"].default_value = r["sheen"]
    b.inputs["Subsurface Weight"].default_value = r["sss"]              # thin cloth lets some light through
    b.inputs["Subsurface Radius"].default_value = (1.0, 1.0, 0.9)
    b.inputs["Subsurface Scale"].default_value = 0.004
    cr = None
    if r["weave"]:                                                       # threads (UV in metres) + creases
        wa = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
        wb = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
        for wv in (wa, wb):
            wv.inputs["Scale"].default_value = r["weave"]
            nt.links.new(uv, wv.inputs["Vector"])
        cr = _n(nt, "ShaderNodeTexNoise")
        cr.inputs["Scale"].default_value = 6.0
        cr.inputs["Detail"].default_value = 4.0
        nt.links.new(_uv(nt, (14.0, 1.6, 1.0)), cr.inputs["Vector"])
        h = _math(nt, "ADD", _math(nt, "MULTIPLY", wa.outputs["Fac"], wb.outputs["Fac"]),
                  _math(nt, "MULTIPLY", cr.outputs["Fac"], r["crease"]))
    else:                                                                # leather: pebbled grain + creases
        gr = _n(nt, "ShaderNodeTexVoronoi", feature="F1")
        gr.inputs["Scale"].default_value = r["grain"]
        nt.links.new(uv, gr.inputs["Vector"])
        cr = _n(nt, "ShaderNodeTexNoise")
        cr.inputs["Scale"].default_value = 6.0
        cr.inputs["Detail"].default_value = 4.0
        nt.links.new(_uv(nt, (14.0, 1.6, 1.0)), cr.inputs["Vector"])
        h = _math(nt, "ADD", _math(nt, "POWER", gr.outputs["Distance"], 0.5), _math(nt, "MULTIPLY", cr.outputs["Fac"], r["crease"]))
    if r["trim"]:
        tw = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL")
        tw.inputs["Scale"].default_value = 40.0
        nt.links.new(uv, tw.inputs["Vector"])
        h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", tw.outputs["Fac"], 2.0))
    nt.links.new(_bump(nt, h, r["bump"], 0.0012), b.inputs["Normal"])
    if r["sheen_rough"] is not None and "Sheen Roughness" in b.inputs:
        b.inputs["Sheen Roughness"].default_value = r["sheen_rough"]
    if r["aniso"] and "Anisotropic" in b.inputs:
        b.inputs["Anisotropic"].default_value = r["aniso"]
    if r["coat"]:
        b.inputs["Coat Weight"].default_value = r["coat"]
        b.inputs["Coat Roughness"].default_value = 0.45
    return m


def skin_textures(gender="male", family="darkskinned"):
    """((max MPFB age, MPFB skin file), ...): young / middle-aged / old textures of one MakeHuman skin family."""
    g = "female" if str(gender).startswith("f") else "male"
    return ((0.5, f"young_{family}_{g}_diffuse.png"), (0.64, f"middleage_{family}_{g}_diffuse.png"),
            (9.0, f"old_{family}_{g}_diffuse.png"))


_TEX_V = {}


def _skin_texture(age, textures):
    AS = _AG().mpfb()["AS"]
    fn = next(f for a, f in textures if age <= a)
    path = AS.find_asset_absolute_path(fn, "skins")
    if not path:                                         # MakeHuman skins01 pack missing: procedural skin only
        log(f"skin texture {fn} not found (MPFB skins pack missing): flat tone")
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


def skin_material(name, age, tone, stubble=False, textures=None, dust=DIRT, rough=0.58, sweat_rough=0.10, coat=0.15):
    """Photographic MakeHuman skin (textures: skin_textures(), by age) recoloured to `tone` (linear RGB), with
    SSS, pores, sweat (clear coat), dust and (shaved heads) stubble, all varying per instance. Reads the vertex
    masks of skin_masks(). rough: matte sun-dried skin (a strong coat reads as wet plastic)."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    AG = _AG()
    _n, _mix, _math, _attr, _uv, _bump = AG.node, AG.mix, AG.fmath, AG.attr, AG.uv, AG.bump
    img = _skin_texture(age, textures or skin_textures())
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
    nz = _n(nt, "ShaderNodeTexNoise")                                    # dust: legs, feet, hands; patchy
    nz.inputs["Scale"].default_value = 18.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(uv, nz.inputs["Vector"])
    lvl = _math(nt, "MULTIPLY", _attr(nt, "ag_dust"), _math(nt, "MULTIPLY_ADD", r_dust, 0.8, 0.2))
    mr = _n(nt, "ShaderNodeMapRange", clamp=True)
    nt.links.new(_math(nt, "SUBTRACT", _math(nt, "MULTIPLY", lvl, 1.7), _math(nt, "MULTIPLY", nz.outputs["Fac"], 0.7)), mr.inputs["Value"])
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.35, 0.6
    dst = mr.outputs["Result"]
    base = _mix(nt, base, dust, _math(nt, "MULTIPLY", dst, 0.75))
    nt.links.new(base, b.inputs["Base Color"])
    sweat = _math(nt, "MULTIPLY", _attr(nt, "ag_sweat"), _math(nt, "MULTIPLY_ADD", r_sweat, 0.85, 0.15))
    rgh = _math(nt, "ADD", _math(nt, "MULTIPLY", sweat, -sweat_rough), _math(nt, "MULTIPLY_ADD", dst, 0.3, rough))
    nt.links.new(rgh, b.inputs["Roughness"])
    nt.links.new(_math(nt, "MULTIPLY", sweat, coat), b.inputs["Coat Weight"])
    b.inputs["Coat Roughness"].default_value = 0.32
    b.inputs["Subsurface Weight"].default_value = 0.3
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.42, 0.24)
    b.inputs["Subsurface Scale"].default_value = 0.009
    b.inputs["Specular IOR Level"].default_value = 0.38
    vo = _n(nt, "ShaderNodeTexVoronoi", feature="F1")                    # pores + grain, in UV space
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


def _az(v, c):
    """Azimuth (deg, 0 = the face, MPFB faces -Y) of v around the vertical axis through c."""
    return math.degrees(math.atan2(v.x - c.x, -(v.y - c.y)))


def _profile(pts, a):
    a = abs(a)
    for (a0, z0), (a1, z1) in zip(pts[:-1], pts[1:]):
        if a <= a1:
            return z0 + (z1 - z0) * (a - a0) / max(a1 - a0, 1e-6)
    return pts[-1][1]


def skin_masks(body, hairline=None, dust_top=0.62):
    """Per-vertex masks the skin shader reads: ag_dust (feet, shins, hands), ag_sweat (chest, back, shoulders,
    forehead), ag_scalp (above the `hairline` profile: stubble)."""
    me = body["mesh"]
    c, ez = body["center"], body["eye_z"]
    dom = body.get("dom") or _AG().dominant_bones(me, body["rig"])
    dust, sweat, scalp = [], [], []
    prof = hairline or HAIRLINES["crop"]
    for v, g in zip(me.data.vertices, dom):
        co = v.co
        d = max(0.0, min(1.0, (dust_top - co.z) / 0.5)) ** 1.3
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


HAIR_COLOR = {"wig": (0.010, 0.008, 0.007), "default": (0.018, 0.014, 0.011)}
GREY = (0.33, 0.31, 0.29)


def hair_material(style, color=None, name=None):
    """Hair: "wig" = tiers of small curls (bump), else short hair grain along the scalp; near-black by default."""
    name = name or f"hair_{style}" + (f"_{_digest(color)[:6]}" if color else "")
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    AG = _AG()
    _n, _math, _uv, _bump = AG.node, AG.fmath, AG.uv, AG.bump
    m, nt, b = AG.new_mat(name)
    wig = style == "wig"
    col = tuple(color) if color else HAIR_COLOR["wig" if wig else "default"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = 0.42 if wig else 0.58
    b.inputs["Sheen Weight"].default_value = 0.5 if wig else 0.35
    b.inputs["Sheen Tint"].default_value = (0.35, 0.3, 0.27, 1)
    if wig:
        vo = _n(nt, "ShaderNodeTexVoronoi", feature="F1")
        vo.inputs["Scale"].default_value = 70.0
        nt.links.new(_uv(nt, (1.0, 1.0, 1.0)), vo.inputs["Vector"])
        h = _math(nt, "POWER", vo.outputs["Distance"], 0.6)
        nt.links.new(_bump(nt, h, 0.7, 0.004), b.inputs["Normal"])
    else:
        nz = _n(nt, "ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 30.0
        nz.inputs["Detail"].default_value = 8.0
        nt.links.new(_uv(nt, (12.0, 90.0, 1.0)), nz.inputs["Vector"])
        nt.links.new(_bump(nt, nz.outputs["Fac"], 0.6, 0.002), b.inputs["Normal"])
    return m


def grey_material(m, amount, grey=GREY):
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
        b.inputs["Base Color"].default_value = tuple(c[i] + (grey[i] - c[i]) * amount for i in range(3)) + (1.0,)
        b.inputs["Roughness"].default_value = min(0.75, b.inputs["Roughness"].default_value + 0.12 * amount)
    return g


# ---------------------------------------------------------------- geometry helpers
def safe_solidify(sol, thickness):
    """Cloth thickness without spikes: even-thickness solidify shoots vertices metres away where swaying cloth folds
    sharply (measured: 28 m on one frame of a baked dress), so no even offset and a clamped offset."""
    sol.thickness, sol.offset = thickness, 1.0
    sol.use_even_offset = False
    sol.thickness_clamp = 1.0
    return sol


def _object(name, bm, ctx, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for cl in ctx["mesh"].users_collection:
        cl.objects.link(ob)
    for m in mats:
        me.materials.append(m)
    return ob


def _rig_it(ob, ctx, thickness=0.004):
    ob.parent = ctx["rig"]
    ob.modifiers.new("arm", "ARMATURE").object = ctx["rig"]
    if thickness:
        safe_solidify(ob.modifiers.new("cloth", "SOLIDIFY"), thickness)
    return ob


def _copy_weights(ob, ctx, k=6, only=None):
    AG = _AG()
    AG.copy_weights(ob.data, ob, ctx["mesh"], ctx["rig"], ctx["kd"], ctx["gname"], k=k, only=only)


def _rigid(ob, bone):
    g = ob.vertex_groups.new(name=bone)
    g.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")


def _hang_weights(ob, bones, wp_of, where):
    """Blend vertices onto hanging bones: wp_of(vertex index) -> share on the bones (the body weights keep the
    rest), where(vertex index) -> (j0, j1, f)."""
    groups = [ob.vertex_groups.new(name=n) for n in bones]
    for v in ob.data.vertices:
        wp = wp_of(v.index)
        if wp <= 0.0:
            continue
        for g in v.groups:
            g.weight *= (1.0 - wp)
        j0, j1, f = where(v.index)
        groups[j0].add([v.index], wp * (1 - f), "REPLACE")
        if j1 != j0:
            groups[j1].add([v.index], wp * f, "REPLACE")


def _attr_values(me, name):
    a = me.attributes.get(name)
    return [x.value for x in a.data] if a is not None else None


def leg_colliders(ctx, pad=0.012, q=0.9, pads=None):
    """Leg capsules (bone_a, bone_b, radius) from the body flesh around each thigh and shin: the `q` quantile of
    the distances of the leg's own vertices (45-95 % along the bone) + pad (pads: (thigh pad, shin pad))."""
    AG = _AG()
    rig, me, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    out = []
    for side in ("Left", "Right"):
        for k, (a, b) in enumerate((("UpLeg", "Leg"), ("Leg", "Foot"))):
            ba, bb = AG.bone_name(rig, side + a), AG.bone_name(rig, side + b)
            A, Bp = rig.data.bones[ba].head_local.copy(), rig.data.bones[bb].head_local.copy()
            ab = Bp - A
            ds = sorted((v.co - (A + ab * ((v.co - A).dot(ab) / ab.length_squared))).length
                        for v, g in zip(me.data.vertices, dom)
                        if g == ba and 0.45 < (v.co - A).dot(ab) / ab.length_squared < 0.95)
            out.append((ba, bb, (ds[int(len(ds) * q)] if ds else 0.06) + (pads[k] if pads else pad)))
    return out


def _capsule(ctx, a, b, keep, q=0.9, pad=0.01, behind=False):
    """Capsule (a, b, r) around bones a -> b from the body vertices `keep` selects (behind: only those behind the
    segment, +Y: a back collider)."""
    rig, me, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    A, Bp = rig.data.bones[a].head_local.copy(), rig.data.bones[b].head_local.copy()
    ab = Bp - A
    ds = []
    for v, g in zip(me.data.vertices, dom):
        if not keep(g):
            continue
        t = (v.co - A).dot(ab) / ab.length_squared
        if not 0.1 < t < 0.95:
            continue
        p = A + ab * t
        if behind and v.co.y < p.y:
            continue
        ds.append((v.co - p).length)
    ds.sort()
    return (a, b, (ds[int(len(ds) * q)] if ds else 0.08) + pad)


def arm_colliders(ctx, q=0.9, pad=0.01):
    AG = _AG()
    rig = ctx["rig"]
    out = []
    for side in ("Left", "Right"):
        for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand")):
            ba, bb = AG.bone_name(rig, side + a), AG.bone_name(rig, side + b)
            out.append(_capsule(ctx, ba, bb, lambda g, ba=ba: g == ba, q, pad))
    return out


def anchor_choice(doms, n_max=64):
    """(bone, [vertex indices]) of an anchor region: the bone that dominates most candidate vertices and up to
    n_max of the vertices it dominates (evenly spread). doms: [(vertex index, dominant bone or None)]."""
    count = {}
    for _i, b in doms:
        if b:
            count[b] = count.get(b, 0) + 1
    if not count:
        return None, []
    bone = max(sorted(count), key=lambda b: count[b])
    idx = [i for i, b in doms if b == bone]
    step = max(1, len(idx) // n_max)
    return bone, idx[::step][:n_max]


def _tag(g, ctx):
    """Garment tags read by worldkit.peopleqa: kind, unit, and the anchor: among the anchor-region vertices (ag_hem
    <= anchor_t: belt, yoke, crown) the bone dominating most of them, up to 64 of the vertices it dominates
    (wk_anchor_idx) and their rest centroid in that bone's space (wk_anchor)."""
    rig = ctx["rig"]
    for ob in g["objects"]:
        ob["wk_garment"] = g["kind"]
        ob["wk_garment_unit"] = f"garment/{g['name']}"
        ob["wk_hang"] = bool(g.get("sway"))
        hem = _attr_values(ob.data, "ag_hem")
        t = g.get("anchor_t", 0.0)
        names = {vg.index: vg.name for vg in ob.vertex_groups if vg.name in rig.data.bones}
        doms = []
        for v in ob.data.vertices:
            if hem is not None and hem[v.index] > t:
                continue
            ws = [(x.weight, names[x.group]) for x in v.groups if x.group in names and x.weight > 0]
            doms.append((v.index, max(ws)[1] if ws else None))
        bone, idx = anchor_choice(doms)
        if bone is None:
            continue
        c = sum((ob.data.vertices[i].co for i in idx), Vector()) / len(idx)
        ob["wk_anchor_bone"] = bone
        ob["wk_anchor"] = list(rig.data.bones[bone].matrix_local.inverted() @ c)
        ob["wk_anchor_idx"] = idx
        ob["wk_anchor_t"] = float(t)


def _garment(kind, objects, ctx, anchor, sway=None, region="body", hem_z=None, anchor_t=0.0, **extra):
    return dict(kind=kind, objects=objects, sway=sway, region=region, anchor=anchor, anchor_t=anchor_t, hem_z=hem_z,
                rig=ctx["rig"].name, **extra)


def _materials(kind, p):
    main = p["material"] if p["material"] is not None else KIND_MATERIAL[kind]
    trim = p.get("trim")
    if trim is None:
        trim = dict(main, trim=True) if isinstance(main, dict) else dict(preset=main, trim=True)
        trim.pop("name", None)
        if isinstance(main, dict) and main.get("name"):
            trim["name"] = main["name"] + "_trim"
    return cloth_material(main, kind=kind), cloth_material(trim, kind=kind)


def _sway(ctx, bones, root, colliders, p, closed=True):
    return dict(bones=list(bones), root=root, colliders=list(colliders), closed=closed,
                bake=dict(stiffness=p["stiffness"], damping=p["damping"], margin=p["margin"], hang=p["hang"],
                          gravity=p["gravity"]), wind=p["wind"])


# ---------------------------------------------------------------- wrap skirt (kilt)
def _wrap_skirt(ctx, p):
    from . import mocap
    AG = _AG()
    rig, body, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    meas = ctx["meas"]
    i = p["variant"]
    flare, ease, n_b = p["flare"], p["ease"], p["bones"]
    hips_b = AG.bone(rig, "Hips", "mixamorig:Hips")
    hips, hips_name = hips_b.head_local.copy(), hips_b.name   # no Bone / bone Vector is used after add_skirt_bones
    lower = [v.co.copy() for v, g in zip(body.data.vertices, dom) if g and lower_bone(g)] or \
        [v.co.copy() for v in body.data.vertices]
    lower += [co for co, g in _body_points(ctx, keep=lambda g: False)]        # garments already worn under it
    top = hips.z + (p["top"] if p["top"] is not None else 0.13 * meas["torso"])
    bottom = hem_height(meas, p["hem"]) if isinstance(p["hem"], str) else hips.z - p["hem"]
    RINGS, SEGS = p["rings"], p["segs"]

    def ring(z, t):
        cx, cy, rx, ry = fit_ring(lower, z, 0.035, hips.x, 0.32, (0.17, 0.12), hips.y)
        return cx, cy, rx + ease[0] + flare * t, ry + ease[1] + flare * 0.8 * t

    meas_r = monotone([ring(top + (bottom - top) * r / (RINGS - 1), r / (RINGS - 1)) for r in range(RINGS)])
    z1 = top + (bottom - top) / (RINGS - 1)                               # skirt bones: under the belt to the hem
    heads, tails = [], []
    for j in range(n_b):
        a = 2 * math.pi * j / n_b - math.pi / 2
        cx, cy, rx, ry = meas_r[1]
        heads.append((cx + rx * math.cos(a), cy + ry * math.sin(a), z1))
        cx, cy, rx, ry = meas_r[-1]
        tails.append((cx + rx * math.cos(a), cy + ry * math.sin(a), bottom))
    skirt = mocap.add_skirt_bones(rig, hips_name, heads, tails, prefix="skirt" if not ctx.get("_skirts") else
                                  f"skirt{len(ctx['_skirts'])}_")
    ctx.setdefault("_skirts", []).append(skirt)
    rnd = random.Random(i * 31 + 7)
    wrap0 = -math.pi / 2 + rnd.uniform(0.25, 0.6) * rnd.choice((-1, 1))   # edge of the outer wrap, near the front
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    ang_l = bm.verts.layers.float.new("ag_ang")                           # ring angle: which skirt bones carry it
    pd, pc, drape = p["pleat_depth"], p["pleat_count"], p["drape"]
    grid = []
    for r in range(RINGS):
        t = r / (RINGS - 1)
        z = top + (bottom - top) * t
        cx, cy, rx, ry = meas_r[r]
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            front = math.cos(a + math.pi / 2)                      # 1 at the front (-Y)
            d = 0.0
            if p["pleats"] != "none" and (p["pleats"] == "all" or front > 0.25):   # sharp accordion pleats
                tri = abs(((a * pc / (2 * math.pi)) % 1.0) - 0.5) * 2
                d += (0.004 + 0.011 * t) * pd * (tri - 0.5) * (1.0 if p["pleats"] == "all" else min(1.0, (front - 0.25) * 4))
            d += (0.006 * t * math.sin(5 * a + i) + 0.004 * t * math.sin(9 * a + 2 * i)) * drape   # soft drape folds
            rel = (a - (wrap0 + 0.25 * t) + math.pi) % (2 * math.pi) - math.pi
            if p["wrap"] and 0.0 <= rel <= p["wrap"]:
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
    cx, cy, rx, ry = meas_r[0]
    if p["belt"]:                                                         # rolled belt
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
    if p["knot"]:                                                         # knot and two hanging ties at the front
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
        if p["ties"] > 0:
            for k, sgn in enumerate((-1, 1)):
                ln = p["ties"] + 0.03 * k
                col = []
                for st in range(5):
                    u = st / 4
                    q = kp + side * (sgn * 0.012 + sgn * 0.01 * u) + outw * (0.006 + 0.01 * u) + Vector((0, 0, -ln * u))
                    row = [bm.verts.new(q - side * 0.011), bm.verts.new(q + side * 0.011)]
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
    ob = _object(f"{p['label']}_{rig.name}", bm, ctx, _materials("wrap_skirt", p))
    me = ob.data
    _copy_weights(ob, ctx, k=6, only=lower_bone)                 # the belt line follows the body
    hem_a = _attr_values(me, "ag_hem")
    ang_a = _attr_values(me, "ag_ang")
    _hang_weights(ob, skirt, lambda vi: smoothstep((hem_a[vi] - 0.04) / 0.22) if hem_a[vi] >= 0 else 0.0,
                  lambda vi: ring_bone(ang_a[vi], n_b))
    me.attributes.remove(me.attributes["ag_ang"])
    _rig_it(ob, ctx, 0.004)
    cols = leg_colliders(ctx, q=p["leg_q"], pads=(0.012, 0.01))
    return _garment("wrap_skirt", [ob], ctx, hips_name, _sway(ctx, skirt, AG.bone_name(rig, "Hips"), cols, p),
                    hem_z=bottom, anchor_t=0.0, top_z=top, colliders=cols)


# ---------------------------------------------------------------- dress / tunic / robe
def _arm_param(co, sh, el, wr):
    """Position of `co` along the arm chain shoulder -> elbow -> wrist, 0..1 of its length."""
    L1, L2 = (el - sh).length, (wr - el).length
    t1 = max(0.0, min(1.0, (co - sh).dot(el - sh) / max((el - sh).length_squared, 1e-9)))
    t2 = max(0.0, min(1.0, (co - el).dot(wr - el) / max((wr - el).length_squared, 1e-9)))
    if t1 < 1.0 or t2 <= 0.0:
        return t1 * L1 / (L1 + L2)
    return (L1 + t2 * L2) / (L1 + L2)


def _shell(ctx, p, z_cut, label):
    """The upper part of a shoulder-topped garment: the body's own surface over the torso and the sleeves,
    offset outward (more toward a flared sleeve end), smoothed (no anatomy shows through) and pushed clear of
    the body and the garments under it; skinned exactly like the body vertices it came from."""
    AG = _AG()
    rig, me, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    B = rig.data.bones
    neck = B[AG.bone_name(rig, "Neck")].head_local.copy()
    frac = _sleeve_frac(p["sleeves"])
    arms = {}
    for side in ("Left", "Right"):
        arms[side] = tuple(B[AG.bone_name(rig, side + n)].head_local.copy() for n in ("Arm", "ForeArm", "Hand"))
    keep, s_of = {}, {}
    for v, g in zip(me.data.vertices, dom):
        n = g.lower()
        if not g or "head" in n or "neck" in n or any(k in n for k in ("hand", "finger", "thumb", "foot", "toe")):
            continue
        co = v.co
        if "arm" in n:                                      # upper arm and forearm: the sleeve
            side = "Left" if g.startswith(("Left", "mixamorig:Left")) else "Right"
            s = _arm_param(co, *arms[side])
            if frac <= 0.0 or s > frac:
                continue
            s_of[v.index] = s / max(frac, 1e-6)
        elif any(k in n for k in ("upleg", "leg")) or co.z < z_cut:
            if co.z < z_cut:
                continue
        front = max(0.0, min(1.0, -(co.y - neck.y) / 0.08))
        if co.z > neck.z - 0.01 - p["neckline"] * front:       # neckline: lower in front
            continue
        keep[v.index] = True
    bm = bmesh.new()
    vmap = {}
    hem_l = bm.verts.layers.float.new("ag_hem")
    for idx in keep:
        v = me.data.vertices[idx]
        off = p["shell_offset"] + p["sleeve_flare"] * s_of.get(idx, 0.0)
        nv = bm.verts.new(v.co + v.normal * off)
        nv[hem_l] = -0.1
        vmap[idx] = nv
    for poly in me.data.polygons:
        if all(i in vmap for i in poly.vertices):
            try:
                bm.faces.new([vmap[i] for i in poly.vertices])
            except ValueError:
                pass
    loose = [v for v in bm.verts if not v.link_faces]
    for v in loose:
        src = next(k for k, x in vmap.items() if x is v)
        del vmap[src]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    for _ in range(2):                                           # Laplacian smoothing (no nipples, navel, ribs)
        new = {}
        for v in bm.verts:
            nb = [e.other_vert(v).co for e in v.link_edges]
            if nb and not v.is_boundary:
                new[v] = v.co * 0.5 + (sum(nb, Vector()) / len(nb)) * 0.5
        for v, co in new.items():
            v.co = co
    trees = _bvh_rest(ctx)
    for v in bm.verts:
        v.co = clear_of(v.co, trees, p["shell_offset"] * 0.8)
    for f in bm.faces:
        f.smooth = True
    uvl = bm.loops.layers.uv.new("UVMap")
    c0 = B[AG.bone_name(rig, "Hips")].head_local.copy()
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = (math.atan2(co.y - c0.y, co.x - c0.x) * 0.2, co.z)
    src = {nv: idx for idx, nv in vmap.items()}
    order = [src[v] for v in bm.verts]                           # bm vertex i <- body vertex order[i]
    ob = _object(f"{label}shell_{rig.name}", bm, ctx, [])
    gname = ctx["gname"]
    groups = {}
    for i, bi in enumerate(order):
        for g in me.data.vertices[bi].groups:
            n = gname.get(g.group, "")
            if n in rig.data.bones:
                if n not in groups:
                    groups[n] = ob.vertex_groups.new(name=n)
                groups[n].add([i], g.weight, "REPLACE")
    return ob


def _dress(ctx, p):
    from . import mocap
    AG = _AG()
    rig, me, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    meas = ctx["meas"]
    i = p["variant"]
    n_b = p["bones"]
    B = rig.data.bones
    hips_b = AG.bone(rig, "Hips", "mixamorig:Hips")
    hips, hips_name = hips_b.head_local.copy(), hips_b.name   # no Bone / bone Vector is used after add_skirt_bones
    sh = B[AG.bone_name(rig, "LeftArm")].head_local.copy()
    shoulders = p["top"] == "shoulders"
    if shoulders:                                         # the tube starts at the waist, under the shell's edge
        top = hips.z + (p["waist"] if p["waist"] is not None else 0.22 * meas["torso"])
    else:
        drop = p["top_drop"] if p["top_drop"] is not None else (0.085 if p["top"] != "bust" else 0.16)
        top = sh.z - drop * (sh.z / 1.4)
    hem = hem_height(meas, p["hem"])
    cloth = [v.co.copy() for v, g in zip(me.data.vertices, dom) if g and torso_bone(g)]
    cloth += [co for co, g in _body_points(ctx, keep=lambda g: False)]
    RINGS, SEGS = p["rings"], p["segs"]
    ex, ey = p["ease"]
    fl = p["flare"]

    def ring(z, below):
        cx, cy, rx, ry = fit_ring(cloth, z, 0.03, hips.x, 0.3, (0.15, 0.11), hips.y)
        return cx, cy, rx + ex + fl * below, ry + ey + fl * below

    zs = [top + (hem - top) * r / (RINGS - 1) for r in range(RINGS)]
    meas_r = [ring(z, max(0.0, (hips.z - z) / max(hips.z - hem, 1e-3))) for z in zs]
    meas_r = monotone(meas_r, [z < hips.z for z in zs])          # below the hips the cloth falls straight
    r_hip = min(range(RINGS), key=lambda r: abs(zs[r] - (hips.z - 0.05)))
    swings = hem < hips.z - 0.12
    skirt = []
    if swings:
        heads, tails = [], []
        for j in range(n_b):
            a = 2 * math.pi * j / n_b - math.pi / 2
            cx, cy, rx, ry = meas_r[r_hip]
            heads.append((cx + rx * math.cos(a), cy + ry * math.sin(a), zs[r_hip]))
            cx, cy, rx, ry = meas_r[-1]
            tails.append((cx + rx * math.cos(a), cy + ry * math.sin(a), hem))
        skirt = mocap.add_skirt_bones(rig, hips_name, heads, tails, prefix="dress" if not ctx.get("_dresses") else
                                      f"dress{len(ctx['_dresses'])}_")
        ctx.setdefault("_dresses", []).append(skirt)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    ang_l = bm.verts.layers.float.new("ag_ang")
    rnd = random.Random(i * 17 + 3)
    grid = []
    for r, z in enumerate(zs):
        cx, cy, rx, ry = meas_r[r]
        t = r / (RINGS - 1)
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            d = (0.004 * t * math.sin(6 * a + rnd.random()) + 0.003 * t * math.sin(11 * a + i)) * p["folds"]  # soft folds
            v = bm.verts.new((cx + (rx + d) * math.cos(a), cy + (ry + d) * math.sin(a), z))
            v[hem_l] = t
            v[ang_l] = a
            row.append(v)
        grid.append(row)
    for r in range(RINGS - 1):
        for s in range(SEGS):
            bm.faces.new((grid[r][s], grid[r][(s + 1) % SEGS], grid[r + 1][(s + 1) % SEGS], grid[r + 1][s]))
    if p["straps"] and not shoulders:                     # from the front top edge over each shoulder to the back
        cx, cy, rx, ry = meas_r[0]
        for sgn in (1, -1):
            x = cx + sgn * min(rx * 0.45, abs(sh.x - cx) * 0.55)
            over = Vector((x, sh.y, sh.z + 0.03))
            pf, pb = Vector((x, cy - ry, top)), Vector((x, cy + ry, top))
            path = [pf.lerp(over, t / 5) for t in range(5)] + [over.lerp(pb, t / 5) for t in range(6)]
            rows = []
            for q in path:
                co, idx, _ = ctx["kd"].find(q)
                n = me.data.vertices[idx].normal
                qq = co + n * 0.007 if (q - co).length < 0.08 else q
                row = [bm.verts.new(qq + Vector((sgn * k * p["strap_width"], 0, 0))) for k in (-1, 1)]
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
    mat = cloth_material(p["material"] if p["material"] is not None else "linen", kind="dress")
    ob = _object(f"{p['label']}_{rig.name}", bm, ctx, [mat])
    mesh = ob.data
    _copy_weights(ob, ctx, k=6, only=torso_bone)
    hem_a = _attr_values(mesh, "ag_hem")
    ang_a = _attr_values(mesh, "ag_ang")
    if swings:
        t_hip = (top - zs[r_hip]) / max(top - hem, 1e-3)
        _hang_weights(ob, skirt, lambda vi: smoothstep((hem_a[vi] - t_hip) / 0.2) if hem_a[vi] >= 0 else 0.0,
                      lambda vi: ring_bone(ang_a[vi], n_b))
    mesh.attributes.remove(mesh.attributes["ag_ang"])
    if shoulders:                                         # join the shoulder shell (torso + sleeves) on top
        shell = _shell(ctx, p, top - 0.06, p["label"])
        shell.data.materials.append(mat)
        objs = [ob, shell]
        with bpy.context.temp_override(active_object=ob, object=ob, selected_objects=objs, selected_editable_objects=objs):
            bpy.ops.object.join()
    _rig_it(ob, ctx, 0.003)
    cols = leg_colliders(ctx, q=p["leg_q"], pad=0.012)
    sway = _sway(ctx, skirt, AG.bone_name(rig, "Hips"), cols, p) if swings else None
    return _garment("dress", [ob], ctx, chest_bone(rig), sway, hem_z=hem,
                    anchor_t=-0.05 if shoulders else 0.0, top_z=top, colliders=cols if swings else [])


# ---------------------------------------------------------------- cloak / cape
def _cloak(ctx, p):
    from . import mocap
    AG = _AG()
    rig, me, dom = ctx["rig"], ctx["mesh"], ctx["dom"]
    meas = ctx["meas"]
    B = rig.data.bones
    neck = B[AG.bone_name(rig, "Neck")].head_local.copy()
    hips = B[AG.bone_name(rig, "Hips")].head_local.copy()
    lsh, rsh = B[AG.bone_name(rig, "LeftArm")].head_local.copy(), B[AG.bone_name(rig, "RightArm")].head_local.copy()
    sh_z = (lsh.z + rsh.z) / 2
    sh_half = abs(lsh.x - rsh.x) / 2
    top_z = neck.z - (p["top"] if p["top"] is not None else 0.03)
    hem_z = hem_height(meas, p["hem"])
    chest = [v.co for v, g in zip(me.data.vertices, dom) if g and torso_bone(g) and abs(v.co.z - (sh_z - 0.12)) < 0.03]
    cx = hips.x
    cy = sum(c.y for c in chest) / len(chest) if chest else neck.y
    pts = [(co, g) for co, g in _body_points(ctx) if co.z <= top_z + 0.03 and not str(g).endswith("Head")
           and not any(k in str(g) for k in ("Hand", "Finger", "Thumb"))]
    NB, R = 72, p["rows"]
    zs = [top_z - (top_z - hem_z) * (r / (R - 1)) ** 1.6 for r in range(R)]       # dense rows over the shoulders
    cap = sh_half + p["arm_room"]
    hull = []
    for r, z in enumerate(zs):
        bins = [0.0] * NB
        for co, g in pts:
            if abs(co.z - z) > 0.025:
                continue
            dx, dy = co.x - cx, co.y - cy
            rr = math.hypot(dx, dy)
            if "Arm" in str(g):
                rr = min(rr, cap)
            b = int(((math.atan2(dx, dy) + math.pi) / (2 * math.pi)) * NB) % NB
            bins[b] = max(bins[b], rr)
        for _ in range(8):
            for b in range(NB):
                if bins[b] == 0.0:
                    nb = [x for x in (bins[b - 1], bins[(b + 1) % NB]) if x > 0]
                    if nb:
                        bins[b] = sum(nb) / len(nb)
        bins = [max(bins[b], (bins[b - 1] + 2 * bins[b] + bins[(b + 1) % NB]) / 4) for b in range(NB)]
        if r:
            bins = [max(bins[b], hull[-1][b]) for b in range(NB)]          # the cloth falls, never tucks in
        hull.append(bins)

    def radius(r, phi):
        x = (phi + math.pi) / (2 * math.pi) * NB - 0.5
        b0 = math.floor(x)
        f = x - b0
        return hull[r][b0 % NB] * (1 - f) + hull[r][(b0 + 1) % NB] * f

    S = p["segs"] + 1
    phis = [-p["wrap"] * math.pi + 2 * p["wrap"] * math.pi * s / (S - 1) for s in range(S)]   # 0 = the back (+Y)
    r_head = next((r for r, z in enumerate(zs) if z <= sh_z - 0.02), 1)
    span = max(top_z - hem_z, 1e-3)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    u_l = bm.verts.layers.float.new("ag_u")
    rnd = random.Random(p["variant"] * 13 + 5)
    ph = rnd.uniform(0, 6.28)
    grid = []
    for r, z in enumerate(zs):
        t = (top_z - z) / span
        drop = max(0.0, (zs[r_head] - z) / max(zs[r_head] - hem_z, 1e-3))
        row = []
        for s, phi in enumerate(phis):
            rad = radius(r, phi) + p["offset"] + p["flare"] * drop + 0.006 * drop * math.sin(7 * phi + ph)
            v = bm.verts.new((cx + math.sin(phi) * rad, cy + math.cos(phi) * rad, z))
            v[hem_l] = t
            v[u_l] = s / (S - 1)
            row.append(v)
        grid.append(row)
    for r in range(R - 1):
        for s in range(S - 1):
            bm.faces.new((grid[r][s], grid[r + 1][s], grid[r + 1][s + 1], grid[r][s + 1]))
    trees = _bvh_rest(ctx)
    for r in range(r_head + 1):                                   # the yoke rests on the shoulders, never in them
        for v in grid[r]:
            v.co = clear_of(v.co, trees, p["offset"] * 0.8)
    clasp = []
    if p["clasp"]:                                                # a cord between the two front corners
        a_, b_ = grid[0][0].co.copy(), grid[0][-1].co.copy()
        mid = (a_ + b_) / 2 + Vector((0, -0.12, -0.06))
        path = [a_.lerp(mid, t / 5) for t in range(5)] + [mid.lerp(b_, t / 5) for t in range(6)]
        rows = []
        for q in path:
            q = clear_of(q, trees, 0.012)
            rows.append([bm.verts.new(q + Vector(d)) for d in ((0, 0, 0.005), (0, -0.005, 0), (0, 0, -0.005), (0, 0.005, 0))])
        for x, y in zip(rows[:-1], rows[1:]):
            for k in range(4):
                f = bm.faces.new((x[k], x[(k + 1) % 4], y[(k + 1) % 4], y[k]))
                f.material_index = 1
                clasp.append(f)
        for row in rows:
            for v in row:
                v[hem_l] = -0.1
                v[u_l] = 0.5
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = (math.atan2(co.x - cx, co.y - cy) * 0.25, co.z)
    n_b = p["bones"]
    heads, tails = [], []
    for j in range(n_b):
        s = round(j / max(n_b - 1, 1) * (S - 1))
        heads.append(tuple(grid[r_head][s].co))
        tails.append(tuple(grid[-1][s].co))
    root = chest_bone(rig)
    bones = mocap.add_skirt_bones(rig, root, heads, tails, prefix="cloak" if not ctx.get("_cloaks") else
                                  f"cloak{len(ctx['_cloaks'])}_")
    ctx.setdefault("_cloaks", []).append(bones)
    ob = _object(f"{p['label']}_{rig.name}", bm, ctx, list(_materials("cloak", p)))
    me2 = ob.data
    _copy_weights(ob, ctx, k=6, only=upper_bone)
    hem_a = _attr_values(me2, "ag_hem")
    u_a = _attr_values(me2, "ag_u")
    t_head = (top_z - zs[r_head]) / span
    _hang_weights(ob, bones, lambda vi: smoothstep((hem_a[vi] - t_head) / 0.12) if hem_a[vi] >= 0 else 0.0,
                  lambda vi: arc_bone(u_a[vi], n_b))
    me2.attributes.remove(me2.attributes["ag_u"])
    _rig_it(ob, ctx, 0.004)
    torso = _capsule(ctx, AG.bone_name(rig, "Hips"), AG.bone_name(rig, "Neck"), torso_bone, q=0.9, pad=0.01, behind=True)
    cols = [torso] + arm_colliders(ctx) + leg_colliders(ctx, q=p["leg_q"], pad=0.012)
    return _garment("cloak", [ob], ctx, root, _sway(ctx, bones, root, cols, p, closed=False), hem_z=hem_z,
                    anchor_t=t_head * 0.5, top_z=top_z, colliders=cols)


# ---------------------------------------------------------------- head shells: hair, headcloth, hood, turban
HAIRLINES = {   # (azimuth deg from the face, height m above the eyes) of a shell's lower edge
    "crop": [(0, 0.072), (40, 0.066), (70, 0.046), (95, 0.034), (130, 0.0), (180, -0.055)],
    "shaved": [(0, 0.072), (40, 0.066), (70, 0.046), (95, 0.034), (130, 0.0), (180, -0.055)],
    "cloth": [(0, 0.060), (40, 0.055), (75, 0.030), (95, 0.022), (130, -0.020), (180, -0.060)],
    "wig": [(0, 0.058), (35, 0.050), (60, 0.026), (75, -0.030), (95, -0.065), (140, -0.085), (180, -0.095)],
    "hood": [(0, 0.075), (35, 0.06), (65, -0.04), (95, -0.11), (130, -0.13), (180, -0.13)],
    "turban": [(0, 0.045), (60, 0.04), (100, 0.025), (140, 0.0), (180, -0.015)],
    "cap": [(0, 0.06), (60, 0.05), (100, 0.03), (180, -0.02)],
}
SHELL_OFFSET = {"crop": 0.0026, "cloth": 0.0075, "wig": 0.019, "hood": 0.02, "turban": 0.012, "cap": 0.006}
# per style: q (bin quantile: hair may hug small bumps, a wig covers all), spread (bins over the ears), hug (the
# lower edge's offset share), wave / roll (cloth), flap (rows of a back flap), tiers / inner (wig)
SHELL_STYLE = {"crop": dict(hug=0.4), "cloth": dict(wave=0.002, roll=0.0035, flap=3),
               "wig": dict(q=1.0, spread=2, tiers=0.0035, inner=0.013), "hood": dict(q=1.0, spread=2),
               "turban": dict(q=1.0, spread=2), "cap": dict(q=1.0, spread=1)}


def _head_radius(hv, c, q, spread):
    """R(a, e): the head's radius around c (azimuth a from the face, elevation e), binned and smoothed."""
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
    rad = [[sorted(b)[min(len(b) - 1, int(len(b) * q))] if b else 0.0 for b in col] for col in bins]
    for _ in range(6):                                                    # fill empty bins
        for i in range(NA):
            for j in range(NE):
                if rad[i][j] == 0.0:
                    nb = [rad[(i + di) % NA][jj] for di in (-1, 0, 1) for jj in (j - 1, j, j + 1) if 0 <= jj < NE]
                    nb = [x for x in nb if x > 0]
                    if nb:
                        rad[i][j] = sum(nb) / len(nb)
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
    return R


def _U(a, e):
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))


def head_shell(ctx, style, material=None, offset=None, hairline=None, name=None, extend=None, link=True, weights=True,
               hem=False):
    """Cropped hair, a headcloth, a wig, a hood or a turban crown fitted to this head: a lat-long shell around the
    head centre whose radius follows the head (binned radius, SHELL_STYLE q / spread), cut at the `hairline`
    profile (HAIRLINES[style] by default), `offset` off the scalp (SHELL_OFFSET[style]); skinned like the nearest
    body vertices. extend(bm, cols, R, c, ez) -> [(face, ia, k)]: adds geometry (a cowl) before UVs; hem=True gives
    the bmesh an "ag_hem" vertex layer first (a layer added later would invalidate the vertices). Returns the object."""
    c, ez, hv = _head(ctx)
    st = dict(q=0.85, spread=0, hug=1.0, wave=0.0, roll=0.0, flap=0, tiers=0.0, inner=0.0)
    st.update(SHELL_STYLE.get(style, {}))
    R = _head_radius(hv, c, st["q"], st["spread"])
    off = offset if offset is not None else SHELL_OFFSET[style]
    prof = HAIRLINES[hairline] if isinstance(hairline, str) else (hairline or HAIRLINES[style])
    name = name or ctx["name"]
    NAZ, K = 64, 10
    rnd = random.Random(name)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    if hem:
        bm.verts.layers.float.new("ag_hem")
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
            if st["hug"] != 1.0 and k == 0:
                o *= st["hug"]                                         # the hairline hugs the skin
            if st["tiers"]:
                o += st["tiers"] * (0.5 + 0.5 * math.cos(2 * math.pi * (R(a, e) * math.sin(e)) / 0.024)) * (1 - t * 0.6)
            if st["wave"]:
                o += st["wave"] * math.sin(5 * a + rnd.random()) * (1 - t)
                if k <= 1 and st["roll"]:
                    o += st["roll"]                                    # rolled edge over the brow
            col.append(bm.verts.new(c + _U(a, e) * (R(a, e) + o)))
        cols.append(col)
    pole = bm.verts.new(c + Vector((0, 0, R(0.0, math.radians(89)) + off)))
    faces = []
    for ia in range(NAZ):
        a, b = cols[ia], cols[(ia + 1) % NAZ]
        for k in range(K):
            faces.append((bm.faces.new((a[k], b[k], b[k + 1], a[k + 1])), ia, k))
        faces.append((bm.faces.new((a[K], b[K], pole)), ia, K))
    if st["flap"]:                                                        # flap lying over the nape
        # the cloth lies on the neck and the top of the back (each row on the body surface, `off` out, skinned like
        # the body under it), its hem rounded toward the sides: never a stiff plate standing off the neck that
        # swings with the head like a bib or a towel (preview audit DEFG-18; peopleqa garment_standoff)
        back = [ia for ia in range(NAZ) if abs(math.degrees(2 * math.pi * ia / NAZ) - 180) < 52]
        try:
            skin_tree = _bvh_rest(ctx, worn=False)[0]
        except Exception:                                                 # noqa: BLE001  (no body mesh: plain drop)
            skin_tree = None
        flap = {}
        for ia in back:
            a = 2 * math.pi * ia / NAZ
            p0 = cols[ia][0].co.copy()
            outw = Vector((math.sin(a), -math.cos(a), 0))
            side = abs(math.degrees(a) - 180) / 52.0                       # 0 at the spine, 1 at the flap's edge
            drop = 0.045 * (1.0 - 0.45 * side * side) * (1.0 + 0.08 * (rnd.random() - 0.5))
            row = [cols[ia][0]]
            for s in range(1, st["flap"] + 1):
                p = p0 + Vector((0, 0, -drop * s)) + outw * (0.006 * s)
                if skin_tree is not None:
                    loc, nrm, _i, d = skin_tree.find_nearest(p)
                    if loc is not None and d < 0.08:
                        if nrm.dot(outw) < 0:
                            nrm = -nrm
                        p = loc + nrm * (off + 0.002 * s)
                row.append(bm.verts.new(p))
            flap[ia] = row
        for ia in back:
            if (ia + 1) % NAZ in flap:
                a, b = flap[ia], flap[(ia + 1) % NAZ]
                for s in range(st["flap"]):
                    faces.append((bm.faces.new((a[s + 1], b[s + 1], b[s], a[s])), ia, -1 - s))
    if st["inner"]:                                                       # thickness: inner layer + rim
        inner = [[bm.verts.new(c + (v.co - c) * ((v.co - c).length - st["inner"]) / (v.co - c).length) for v in col[:2]]
                 for col in cols]
        for ia in range(NAZ):
            j = (ia + 1) % NAZ
            faces.append((bm.faces.new((cols[j][0], cols[ia][0], inner[ia][0], inner[j][0])), ia, -1))
            faces.append((bm.faces.new((inner[j][0], inner[ia][0], inner[ia][1], inner[j][1])), ia, -2))
    if extend is not None:
        faces += extend(bm, cols, R, c, ez)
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
    if link:
        for cl in ctx["mesh"].users_collection:
            cl.objects.link(ob)
    me.materials.append(material if material is not None else hair_material(style))
    if weights:
        _AG().copy_weights(me, ob, ctx["mesh"], ctx["rig"], ctx["kd"], ctx["gname"])
    return ob


def _headcloth(ctx, p):
    mat = cloth_material(p["material"] if p["material"] is not None else "linen", kind="headcloth")
    style = p["style"]
    ob = head_shell(ctx, style, material=mat, offset=p["offset"], hairline=p["hairline"])
    _rig_it(ob, ctx, 0.0)                     # deforms on its own (a costume head hook may join it into the eyes)
    return _garment("headcloth", [ob], ctx, _AG().bone_name(ctx["rig"], "Head"), region="head", anchor_t=9.0)


def _hull_levels(ctx, c, zs, keep, NB=64, band=0.02):
    """Outer radius of the body (and worn body garments) around the vertical axis through c, per azimuth bin
    (a = 0 at the face, -Y), at each height of zs (points within `band`): {z: [NB radii]} in one pass."""
    levels = {z: [0.0] * NB for z in zs}
    lo, hi = min(zs) - band, max(zs) + band
    for co, g in _body_points(ctx):
        if not lo <= co.z <= hi or not keep(str(g)):
            continue
        dx, dy = co.x - c.x, co.y - c.y
        b = int(((math.atan2(dx, -dy)) % (2 * math.pi)) / (2 * math.pi) * NB) % NB
        r = math.hypot(dx, dy)
        for z, bins in levels.items():
            if abs(co.z - z) <= band and r > bins[b]:
                bins[b] = r
    for bins in levels.values():
        for _ in range(8):
            for b in range(NB):
                if bins[b] == 0.0:
                    nb = [x for x in (bins[b - 1], bins[(b + 1) % NB]) if x > 0]
                    if nb:
                        bins[b] = sum(nb) / len(nb)
    return levels


def _hood(ctx, p):
    AG = _AG()
    rig = ctx["rig"]
    c, ez, hv = _head(ctx)
    sh = rig.data.bones[AG.bone_name(rig, "LeftArm")].head_local.copy()
    z_end = sh.z + 0.02 - p["cowl"] * 0.5
    z_chin = ez - 0.12
    keep = lambda g: not any(k in g for k in ("Hand", "Finger", "Thumb"))   # noqa: E731  (the cowl clears the jaw)
    ROWS = 6

    def cowl(bm, cols, R, c_, ez_):
        if p["cowl"] <= 0:
            return []
        hem_l = bm.verts.layers.float.get("ag_hem")
        NAZ = len(cols)
        top = max(z_chin, max(col[0].co.z for col in cols))
        LV = [z_end + (top - z_end) * k / 15 for k in range(16)]   # hull levels, nearest one used
        hull = _hull_levels(ctx, c, LV, keep)

        def bins_at(z):
            return hull[min(LV, key=lambda q: abs(q - z))]

        start = []
        for ia in range(NAZ):
            v0 = cols[ia][0]
            if v0.co.z <= z_chin + 0.03:
                start.append(v0)                                   # sides and back: the cowl continues the shell
            else:
                a = 2 * math.pi * ia / NAZ                         # the face opening: the cowl starts under the chin
                bins = bins_at(z_chin)
                rr = bins[int(a / (2 * math.pi) * len(bins)) % len(bins)] + p["offset"]
                start.append(bm.verts.new((c.x + math.sin(a) * rr, c.y - math.cos(a) * rr, z_chin)))
        out = []
        cols2 = []
        for ia in range(NAZ):
            a = 2 * math.pi * ia / NAZ
            col = [start[ia]]
            prev = math.hypot(start[ia].co.x - c.x, start[ia].co.y - c.y)
            z0 = start[ia].co.z
            for s in range(1, ROWS + 1):
                z = z0 + (z_end - z0) * s / ROWS
                bins = bins_at(z)
                rr = max(prev, bins[int(a / (2 * math.pi) * len(bins)) % len(bins)] + p["offset"]) + p["cowl_flare"] / ROWS
                prev = rr
                col.append(bm.verts.new((c.x + math.sin(a) * rr, c.y - math.cos(a) * rr, z)))
            cols2.append(col)
        for ia in range(NAZ):
            for s, v in enumerate(cols2[ia]):
                if hem_l is not None and s:
                    v[hem_l] = s / ROWS
        for ia in range(NAZ):
            a_, b_ = cols2[ia], cols2[(ia + 1) % NAZ]
            for s in range(ROWS):
                out.append((bm.faces.new((a_[s + 1], b_[s + 1], b_[s], a_[s])), ia, -10 - s))
        return out

    mat = cloth_material(p["material"] if p["material"] is not None else "wool", kind="hood")

    def extend(bm, cols, R, c_, ez_):
        if p["peak"]:                                              # a soft point at the back of the crown
            for ia, col in enumerate(cols):
                a = 2 * math.pi * ia / len(cols)
                w = max(0.0, math.cos(a - math.pi)) ** 4
                for k, v in enumerate(col[-4:]):
                    v.co += (v.co - c).normalized() * p["peak"] * w * (k + 1) / 4
        out = cowl(bm, cols, R, c_, ez_)
        trees = _bvh_rest(ctx)                                     # the shell's nape and the cowl never in the neck
        for v in bm.verts:
            v.co = clear_of(v.co, trees, p["offset"] * 0.6)
        return out

    ob = head_shell(ctx, "hood", material=mat, offset=p["offset"], hairline=p["hairline"] or "hood",
                    name=f"{ctx['name']}_{p['label']}", extend=extend, weights=False, hem=True)
    _copy_weights(ob, ctx, k=6, only=lambda n: torso_bone(n) and not any(k in n.lower() for k in ("upleg", "leg", "foot")))
    _rig_it(ob, ctx, 0.003)
    return _garment("hood", [ob], ctx, AG.bone_name(rig, "Head"), region="head", anchor_t=0.0)


def _turban(ctx, p):
    AG = _AG()
    rig = ctx["rig"]
    c, ez, hv = _head(ctx)
    mat = cloth_material(p["material"] if p["material"] is not None else "cotton", kind="turban")
    prof = HAIRLINES[p["hairline"]] if isinstance(p["hairline"], str) else (p["hairline"] or HAIRLINES["turban"])
    rnd = random.Random(p["variant"] * 7 + 1)
    th, H, W = p["thickness"], p["height"], p["wraps"]

    def bands(bm, cols, R, c_, ez_):
        out = []
        NAZ, SEC = 64, 8
        for k in range(W):
            sgn = 1 if k % 2 == 0 else -1
            tilt = math.radians(p["tilt"]) * sgn
            ph = rnd.uniform(0, 2 * math.pi)
            rings = []
            for ia in range(NAZ):
                a = 2 * math.pi * ia / NAZ
                z = ez + _profile(prof, math.degrees(a if a <= math.pi else a - 2 * math.pi)) + th * 0.5 + \
                    k * (H - th) / max(W - 1, 1) + math.sin(a + ph) * math.tan(tilt) * 0.09
                e = math.asin(max(-0.99, min(0.99, (z - c.z) / max(R(a, 0.0), 1e-3))))
                for _ in range(2):
                    e = math.asin(max(-0.99, min(0.99, (z - c.z) / max(R(a, e), 1e-3))))
                rad = R(a, e) + p["offset"] + th * 0.5 + 0.003 * k
                pc = c + _U(a, e) * rad
                n = _U(a, e)
                tng = Vector((math.cos(a), math.sin(a), 0))
                bnm = tng.cross(n).normalized()
                rings.append([bm.verts.new(pc + n * (th * 0.5 * math.cos(2 * math.pi * q / SEC)) +
                                           bnm * (th * 0.35 * math.sin(2 * math.pi * q / SEC))) for q in range(SEC)])
            for ia in range(NAZ):
                x, y = rings[ia], rings[(ia + 1) % NAZ]
                for q in range(SEC):
                    out.append((bm.faces.new((x[q], x[(q + 1) % SEC], y[(q + 1) % SEC], y[q])), ia, -20 - k))
        if p["tail"] > 0:                                          # a loose end falling at the back
            a = math.pi
            top = c + _U(a, math.radians(-10)) * (R(a, math.radians(-10)) + p["offset"] + th)
            prev = None
            for s in range(7):
                q = top + Vector((0.01 * s, 0.012 * s, -p["tail"] * s / 6))
                row = [bm.verts.new(q + Vector((dx, 0, 0))) for dx in (-0.04, 0.04)]
                if prev:
                    out.append((bm.faces.new((prev[0], prev[1], row[1], row[0])), 0, -40))
                prev = row
        return out

    ob = head_shell(ctx, "turban", material=mat, offset=p["offset"], hairline=prof, name=f"{ctx['name']}_{p['label']}",
                    extend=bands, weights=False)
    head = AG.bone_name(rig, "Head")
    _rigid(ob, head)
    _rig_it(ob, ctx, 0.0)
    return _garment("turban", [ob], ctx, head, region="head", anchor_t=9.0)


# ---------------------------------------------------------------- belt / sash
def _belt(ctx, p):
    AG = _AG()
    rig = ctx["rig"]
    meas = ctx["meas"]
    hips = AG.bone(rig, "Hips", "mixamorig:Hips").head_local.copy()
    if p["at"] == "waist":
        z = meas["waist_z"]
    elif p["at"] == "hips":
        z = hips.z + 0.13 * meas["torso"]
    else:
        z = hips.z + p["at"]
    pts = [co for co, g in _body_points(ctx, keep=lambda g: bool(g) and torso_bone(g))]
    cx, cy, rx, ry = fit_ring(pts, z, 0.02, hips.x, 0.32, (0.15, 0.11), hips.y)
    rx, ry = rx + p["ease"], ry + p["ease"]
    w, th = p["width"] / 0.035, p["thickness"] / 0.009
    SEGS = p["segs"]
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    rows = []
    for dz, dr in ((0.012, 0.003), (0.004, 0.0085), (-0.016, 0.0095), (-0.03, 0.0085), (-0.038, 0.003)):
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            v = bm.verts.new((cx + (rx + dr * th) * math.cos(a), cy + (ry + dr * th) * math.sin(a), z + (dz + 0.013) * w))
            v[hem_l] = -0.2
            row.append(v)
        rows.append(row)
    for r in range(len(rows) - 1):
        for s in range(SEGS):
            bm.faces.new((rows[r][s], rows[r][(s + 1) % SEGS], rows[r + 1][(s + 1) % SEGS], rows[r + 1][s]))
    rnd = random.Random(p["variant"] * 19 + 11)
    ka = p["knot_angle"] if p["knot_angle"] is not None else -math.pi / 2 + rnd.uniform(0.25, 0.7) * rnd.choice((-1, 1))
    trees = _bvh_rest(ctx)
    if p["knot"] and p["knot_size"] > 0:
        kp = Vector((cx + (rx + 0.012 * th) * math.cos(ka), cy + (ry + 0.012 * th) * math.sin(ka), z))
        for v in bmesh.ops.create_icosphere(bm, subdivisions=2, radius=p["knot_size"])["verts"]:
            v.co = kp + Vector((v.co.x * 1.2, v.co.y * 0.8, v.co.z))
            v[hem_l] = -0.2
        outw = Vector((math.cos(ka), math.sin(ka), 0))
        side = Vector((-math.sin(ka), math.cos(ka), 0))
        if p["ties"] > 0:
            for k, sgn in enumerate((-1, 1)):
                ln = p["ties"] * (1.0 + 0.2 * k)
                col = []
                for st in range(7):
                    u = st / 6
                    q = kp + side * (sgn * 0.012 + sgn * 0.01 * u) + outw * 0.01 + Vector((0, 0, -ln * u))
                    q = clear_of(q, trees, 0.012)                  # the tie lies on the body or the cloth below
                    row = [bm.verts.new(q - side * p["tie_width"] / 2), bm.verts.new(q + side * p["tie_width"] / 2)]
                    for v in row:
                        v[hem_l] = u * 0.3
                    col.append(row)
                for st in range(6):
                    bm.faces.new((col[st][0], col[st][1], col[st + 1][1], col[st + 1][0]))
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = (math.atan2(co.y - hips.y, co.x - hips.x) * 0.2, co.z)
    mat = cloth_material(p["material"] if p["material"] is not None else "leather", kind="belt")
    ob = _object(f"{p['label']}_{rig.name}", bm, ctx, [mat])
    _copy_weights(ob, ctx, k=6, only=lower_bone)
    _rig_it(ob, ctx, 0.0)
    return _garment("belt", [ob], ctx, AG.bone_name(rig, "Hips"), anchor_t=-0.1, top_z=z)


# ---------------------------------------------------------------- loincloth
def _loincloth(ctx, p):
    from . import mocap
    AG = _AG()
    rig = ctx["rig"]
    hips_b = AG.bone(rig, "Hips", "mixamorig:Hips")
    hips, hips_name = hips_b.head_local.copy(), hips_b.name   # no Bone / bone Vector is used after add_skirt_bones
    top = hips.z + p["top"]
    pts = [co for co, g in _body_points(ctx, keep=lambda g: bool(g) and lower_bone(g))]
    cx, cy, rx, ry = fit_ring(pts, top, 0.02, hips.x, 0.32, (0.15, 0.11), hips.y)
    rx, ry = rx + p["offset"], ry + p["offset"]
    SEGS = p["segs"]
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    hem_l = bm.verts.layers.float.new("ag_hem")
    u_l = bm.verts.layers.float.new("ag_u")
    band = []
    for dz in (0.0, -p["band"]):
        row = []
        for s in range(SEGS):
            a = 2 * math.pi * s / SEGS - math.pi
            v = bm.verts.new((cx + rx * math.cos(a), cy + ry * math.sin(a), top + dz))
            v[hem_l] = -0.2
            v[u_l] = 0.5
            row.append(v)
        band.append(row)
    for s in range(SEGS):
        bm.faces.new((band[0][s], band[0][(s + 1) % SEGS], band[1][(s + 1) % SEGS], band[1][s]))
    half = p["width"] * rx * 0.5
    COLS, ROWS = 7, 8
    flaps = []
    for sgn, length in ((-1, p["front"]), (1, p["back"])):           # -1: the front (-Y), +1: the back
        if length <= 0:
            continue
        z0 = top - p["band"]
        grid = []
        prev = [None] * COLS
        for r in range(ROWS + 1):
            z = z0 - length * r / ROWS
            row = []
            for k in range(COLS):
                x = cx - half + 2 * half * k / (COLS - 1)
                near = [co.y for co in pts if abs(co.x - x) < 0.025 and abs(co.z - z) < 0.025]
                y = (min(near) if sgn < 0 else max(near)) if near else None
                y = (y + sgn * p["offset"]) if y is not None else prev[k]
                if y is None:
                    y = cy + sgn * ry
                if prev[k] is not None:
                    y = min(y, prev[k]) if sgn < 0 else max(y, prev[k])   # falls straight, never tucks in
                prev[k] = y
                v = bm.verts.new((x, y, z))
                v[hem_l] = r / ROWS
                v[u_l] = k / (COLS - 1)
                row.append(v)
            grid.append(row)
        for r in range(ROWS):
            for k in range(COLS - 1):
                if sgn < 0:
                    bm.faces.new((grid[r][k], grid[r][k + 1], grid[r + 1][k + 1], grid[r + 1][k]))
                else:
                    bm.faces.new((grid[r][k + 1], grid[r][k], grid[r + 1][k], grid[r + 1][k + 1]))
        flaps.append((sgn, grid))
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = (math.atan2(co.y - hips.y, co.x - hips.x) * 0.2, co.z)
    sways, side_of = [], {}
    for sgn, grid in flaps:
        heads = [tuple(grid[1][k].co) for k in (0, COLS // 2, COLS - 1)]
        tails = [tuple(grid[-1][k].co) for k in (0, COLS // 2, COLS - 1)]
        nm = "lfront" if sgn < 0 else "lback"
        bones = mocap.add_skirt_bones(rig, hips_name, heads, tails, prefix=nm)
        sways.append(_sway(ctx, bones, AG.bone_name(rig, "Hips"), [], p, closed=False))
        side_of[sgn] = bones
    mat = cloth_material(p["material"] if p["material"] is not None else "linen", kind="loincloth")
    ob = _object(f"{p['label']}_{rig.name}", bm, ctx, [mat])
    me2 = ob.data
    _copy_weights(ob, ctx, k=6, only=lower_bone)
    hem_a = _attr_values(me2, "ag_hem")
    u_a = _attr_values(me2, "ag_u")
    yc = cy
    for sgn, bones in side_of.items():
        _hang_weights(ob, bones,
                      lambda vi, sgn=sgn: smoothstep((hem_a[vi] - 0.05) / 0.3) if hem_a[vi] >= 0 and
                      (me2.vertices[vi].co.y - yc) * sgn > 0 else 0.0,
                      lambda vi: arc_bone(u_a[vi], 3))
    me2.attributes.remove(me2.attributes["ag_u"])
    _rig_it(ob, ctx, 0.003)
    cols = leg_colliders(ctx, q=p["leg_q"], pad=0.012)
    for sw in sways:
        sw["colliders"] = cols
    sway = sways[0] if sways else None
    return _garment("loincloth", [ob], ctx, hips_name, sway, hem_z=top - p["band"] - max(p["front"], p["back"]),
                    anchor_t=-0.1, extra_sways=sways[1:], colliders=cols)


BUILDERS = {"wrap_skirt": _wrap_skirt, "dress": _dress, "cloak": _cloak, "headcloth": _headcloth, "hood": _hood,
            "turban": _turban, "belt": _belt, "loincloth": _loincloth}


# ---------------------------------------------------------------- API
def make(kind, body, rig=None, name=None, prefix=None, register_unit=True, tags=(), **params):
    """Fit one garment of `kind` (KINDS) to `body` (an agents body dict or a body mesh; `rig`: its armature) over
    what it already wears. Returns the Garment dict (objects, sway, hem_z, name, ...) and registers the pattern as
    the library unit garment/<name> (name: `name`, else <prefix or label>_<params hash>)."""
    base, p = validate(kind, params)
    ctx = fit(body, rig)
    g = BUILDERS[base](ctx, p)
    g.update(kind=base, alias=kind, params=p, name=name or unit_name(base, p, prefix))
    _tag(g, ctx)
    ctx["worn"].append(g)
    if register_unit:
        try:
            register(base, g["name"], p, tags=tags)
        except Exception as e:                              # noqa: BLE001  (a read-only library: keep building)
            log(f"library unit garment/{g['name']} skipped ({type(e).__name__}: {e})")
    return g


def sways(garments):
    """Every swinging part of these garments (skirt / cloak / flap bones with their bake settings)."""
    out = []
    for g in garments:
        for sw in [g.get("sway")] + list(g.get("extra_sways") or ()):
            if sw:
                out.append(sw)
    return out


def result(garments):
    """The agents dress-hook dict for these garments: skirt (every hanging bone), colliders (union), clothes,
    sways, garments."""
    sw = sways(garments)
    cols = []
    for s in sw:
        for c in s["colliders"]:
            if c not in cols:
                cols.append(c)
    return dict(skirt=[b for s in sw for b in s["bones"]], colliders=cols,
                clothes=[o for g in garments for o in g["objects"]],
                sways=sw, garments=list(garments))


def wear(body, outfit, rig=None, prefix=None):
    """Make every (kind, params) (or dict(kind=..., **params)) of `outfit` in order (inner layers first) and return
    result(): ready for an agents dress hook (body.update(...))."""
    out = []
    for item in outfit:
        if isinstance(item, dict):
            item = dict(item)
            kind = item.pop("kind")
            params = item
        else:
            kind, params = item[0], dict(item[1] if len(item) > 1 else {})
        out.append(make(kind, body, rig, prefix=prefix, **params))
    return result(out)


def bake(body, rig, action, frames, walker=False, wind=None):
    """Bake every sway of the body's garments (body["sways"]) into `action` (worldkit.mocap.bake_skirt: hanging,
    collisions on the sway's capsules, looped): wind = the drag of walking forward (m/s², default each garment's
    `wind` param) when `walker`. Returns merged stats (max_swing, mean_swing, max_depth, p95_depth) or None."""
    from . import mocap
    stats = None
    for sw in body.get("sways") or ():
        wv = (wind if wind is not None else sw["wind"]) if walker else 0.0
        kw = dict(sw["bake"])
        if not sw.get("closed", True):
            kw["closed"] = False
        st = mocap.bake_skirt(rig, action, sw["bones"], sw["root"], sw["colliders"], frames, wind=(0.0, wv, 0.0),
                              project=True, **kw)
        if stats is None:
            stats = dict(st)
        else:
            for k in ("max_swing", "max_depth", "p95_depth"):
                stats[k] = max(stats[k], st[k])
            stats["mean_swing"] = (stats["mean_swing"] + st["mean_swing"]) / 2
    return stats


def shorten(g, new_hem, rig=None, keep=0.04):
    """Shorten a hanging garment (a wrap skirt built for its hem) after the fact: vertices below `top - keep` and the
    skirt-bone tails are pulled toward the waist so the hem ends at `new_hem` (armature z). Returns the factor."""
    ob = g["objects"][0]
    rig = rig or ob.parent
    top, bottom = g["top_z"], g["hem_z"]
    skirt = g["sway"]["bones"] if g.get("sway") else []
    z0 = top - keep
    k = max(0.2, (z0 - new_hem) / max(z0 - bottom, 1e-3))
    for v in ob.data.vertices:
        if v.co.z < z0:
            v.co.z = z0 - (z0 - v.co.z) * k
    if skirt:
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
    g["hem_z"] = z0 - (z0 - bottom) * k
    sol = ob.modifiers.get("cloth")
    if sol is not None:
        safe_solidify(sol, sol.thickness)
    return k


class costume:                                           # noqa: N801  (a plug-in object, used like a module)
    """An agents / characters costume plug-in from data: costume(outfit=[(kind, params), ...] or callable(body) ->
    outfit, skin=callable(name, spec) or None (MakeHuman skin by spec: tone (linear RGB), family, gender),
    hair="crop" (head_shell style or None), props=callable(kind, length) or None, label="" (signature prefix)).
    Hooks: skin, prepare, head, dress, bake, prop_mesh, signature (see worldkit.agents)."""

    def __init__(self, outfit, skin=None, hair="crop", props=None, label=""):
        self.outfit, self._skin, self.hair, self._props, self.label = outfit, skin, hair, props, label
        if props is not None:
            self.prop_mesh = props

    def skin(self, name, spec):
        if self._skin is not None:
            return self._skin(name, spec)
        tone = tuple(spec.get("tone_rgb") or (0.45, 0.3, 0.22))
        return skin_material(f"skin_{name}", spec["age"], tone, spec.get("hair", self.hair) is None,
                             skin_textures("female" if spec.get("gender", 1.0) < 0.5 else "male",
                                           spec.get("skin_family", "lightskinned")))

    def prepare(self, body):
        skin_masks(body)

    def head(self, body):
        style = body["spec"].get("hair", self.hair)
        if not style or style == "shaved":
            return None
        ctx = fit(body)
        return head_shell(ctx, style, material=hair_material(style, color=body["spec"].get("hair_rgb")))

    def dress(self, body):
        outfit = self.outfit(body) if callable(self.outfit) else self.outfit
        return wear(body, outfit)

    def bake(self, body, rig, action, frames, walker):
        return bake(body, rig, action, frames, walker)

    def signature(self, spec, seed=0):
        outfit = self.outfit if not callable(self.outfit) else ()
        first = outfit[0] if outfit else ("?",)
        k = first.get("kind") if isinstance(first, dict) else first[0]
        return f"{self.label}{spec.get('hair', self.hair)}:{k}:{spec.get('tone_class', '?')}"
