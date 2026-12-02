"""Ready outfits for worldkit.garments: medieval Europe, Mamluk Cairo, antiquity. Parameters only: the engine fits,
skins and bakes them on any body, so a new era is a table, not new cloth code.

    from worldkit import agents as AG, garments as G
    from worldkit.kits import common_garments as CG
    AG.load_or_build(ROLES, BODIES, costume=CG.costume("medieval_traveller"), cache=..., version="v1")
    G.wear(body, CG.outfit("medieval_peasant", seed=3))            # one body, by hand
    CG.costume({"man": "medieval_traveller", "woman": "medieval_woman"})   # by body kind (spec "kind")

OUTFITS: name -> [(garment kind, params), ...], inner layers first. A material's dye "@<palette>" is drawn from
PALETTES by the seed (each body gets its own colours, deterministically); weathering is jittered the same way.
Body spec keys read by costume(): kind (worldkit.characters PRESETS: man, woman, boy...), tone (index in the
kit's SKIN_TONES list), hair (a garments.head_shell style: crop, wig; None: shaved).
"""
import random

from worldkit import garments as G

PALETTES = {
    "medieval": ["undyed", "woad", "madder", "walnut", "weld", "green", "undyed", "walnut"],
    "medieval_rich": ["kermes", "indigo", "murex", "green", "saffron"],
    "mamluk": ["indigo", "white", "undyed", "madder", "saffron", "indigo"],
    "roman": ["white", "undyed", "madder", "ochre"],
}
OUTFITS = {
    "medieval_peasant": [
        ("tunic", dict(hem="above_knee", sleeves="wrist", material=dict(preset="wool", dye="@medieval", weathering=0.75))),
        ("belt", dict(at="waist", material=dict(preset="leather", dye="walnut"))),
        ("hood", dict(material=dict(preset="wool", dye="@medieval", weathering=0.7))),
    ],
    "medieval_traveller": [
        ("tunic", dict(hem="above_knee", sleeves="wrist", material=dict(preset="wool", dye="@medieval", weathering=0.6))),
        ("belt", dict(at="waist", material=dict(preset="leather"))),
        ("cloak", dict(hem="knee", wrap=0.6, material=dict(preset="wool", dye="@medieval", tone=-0.3, weathering=0.7),
                       trim=dict(preset="leather", dye="walnut"))),
        ("hood", dict(material=dict(preset="wool", dye="@medieval", tone=-0.3, weathering=0.7))),
    ],
    "medieval_woman": [
        ("robe", dict(hem="ankle", sleeves="wrist", material=dict(preset="wool", dye="@medieval", weathering=0.55))),
        ("sash", dict(at="waist", ties=0.3, material=dict(preset="linen", dye="@medieval_rich"))),
        ("veil", dict(material=dict(preset="linen", dye="white", weathering=0.4))),
    ],
    "medieval_child": [
        ("tunic", dict(hem="knee", sleeves="elbow", material=dict(preset="wool", dye="@medieval", weathering=0.8))),
        ("belt", dict(at="waist", width=0.025, ties=0.08, material="leather")),
    ],
    "mamluk_cairo": [
        ("robe", dict(hem="ankle", sleeves="wrist", sleeve_flare=0.05, material=dict(preset="cotton", dye="@mamluk"))),
        ("sash", dict(at="waist", material=dict(preset="silk", dye="madder"))),
        ("turban", dict(wraps=6, material=dict(preset="cotton", dye="white", weathering=0.4))),
    ],
    "roman_tunic": [
        ("tunic", dict(hem="knee", sleeves="cap", material=dict(preset="linen", dye="@roman"))),
        ("belt", dict(at="waist", material="leather")),
        ("cape", dict(material=dict(preset="wool", dye="madder"))),
    ],
    "loincloth": [
        ("loincloth", dict(material=dict(preset="linen", weathering=0.8))),
    ],
}
SKIN_TONES = [(0.62, 0.43, 0.33), (0.55, 0.37, 0.27), (0.48, 0.31, 0.22), (0.42, 0.27, 0.18), (0.36, 0.22, 0.14),
              (0.68, 0.49, 0.39), (0.30, 0.18, 0.11)]


def outfit(name, seed=0, **over):
    """The outfit `name` for one body (seeded dyes and weathering). over: {kind: params} merged into that kind's
    params (e.g. cloak=dict(hem="calf"))."""
    out = []
    for k, (kind, params) in enumerate(OUTFITS[name]):
        rnd = random.Random(f"{name}:{seed}:{k}")
        p = {}
        for key, val in params.items():
            if key in ("material", "trim") and isinstance(val, dict):
                val = dict(val)
                dye = val.get("dye")
                if isinstance(dye, str) and dye.startswith("@"):
                    val["dye"] = rnd.choice(PALETTES[dye[1:]])
                if "weathering" in val:
                    val["weathering"] = max(0.0, min(1.0, val["weathering"] + rnd.uniform(-0.1, 0.1)))
            p[key] = val
        p.update(over.get(kind, {}))
        p.setdefault("variant", seed * 10 + k)
        out.append((kind, p))
    return out


def _skin(name, spec):
    tone = SKIN_TONES[spec.get("tone", random.Random(name).randrange(len(SKIN_TONES))) % len(SKIN_TONES)]
    fam = spec.get("skin_family") or ("darkskinned" if max(tone) < 0.4 else "lightskinned")
    gender = "female" if spec.get("gender", 1.0) < 0.5 else "male"
    return G.skin_material(f"skin_cg_{name}", spec["age"], tone, spec.get("hair", "crop") in (None, "shaved"),
                           textures=G.skin_textures(gender, fam))


def costume(which, hair="crop"):
    """An agents / characters costume plug-in (garments.costume) dressing each body in an outfit: `which` is an
    OUTFITS name, or {body kind: outfit name} (spec "kind"; "*" = any other)."""
    def pick(body):
        sp = body["spec"]
        name = which if isinstance(which, str) else which.get(sp.get("kind"), which.get("*"))
        return outfit(name, body.get("seed", 0)) if name else []

    label = which if isinstance(which, str) else "mix"
    return G.costume(outfit=pick, skin=_skin, hair=hair, label=f"{label}:")
