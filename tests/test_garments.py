"""worldkit.garments, pure parts (no Blender): params validation, material presets, body measurements, fitting
math, check math (peopleqa guards) and library registration; the kit outfits validate."""
import importlib
import math

import pytest

from worldkit import garments as G
from worldkit.kits import common_garments as CG


# ------------------------------------------------------------------ params
def test_validate_fills_defaults_and_aliases():
    base, p = G.validate("wrap_skirt")
    assert base == "wrap_skirt" and p["label"] == "wrapskirt" and p["pleats"] == "front" and p["bones"] == 16
    assert set(p) == set(G.SCHEMA["wrap_skirt"])
    base, p = G.validate("kilt", dict(hem=0.38, pleats="none"))
    assert base == "wrap_skirt" and p["label"] == "kilt" and p["hem"] == 0.38 and p["pleats"] == "none"
    base, p = G.validate("robe")
    assert base == "dress" and p["top"] == "shoulders" and p["sleeves"] == "wrist" and p["hem"] == "ankle"
    base, p = G.validate("robe", dict(sleeves=0.3, hem="calf"))
    assert p["sleeves"] == 0.3 and p["hem"] == "calf" and p["label"] == "robe"
    assert G.validate("cape")[1]["hem"] == "hip" and G.validate("sash")[1]["width"] == 0.07
    assert G.validate("dress")[1]["stiffness"] == 150.0          # long skirts: stiffer than a kilt
    for kind in G.KINDS:
        base, p = G.validate(kind)
        assert base in G.SCHEMA and "_" not in p["label"]


@pytest.mark.parametrize("kind,params", [
    ("trousers", {}),                                            # unknown kind
    ("kilt", dict(lenght=0.4)),                                  # unknown parameter
    ("kilt", dict(hem="shin")),                                  # unknown landmark
    ("kilt", dict(hem=3.0)),                                     # out of range
    ("kilt", dict(bones=2)),
    ("kilt", dict(pleats="some")),
    ("kilt", dict(belt="yes")),
    ("kilt", dict(ease=(0.01,))),
    ("dress", dict(sleeves="elbow")),                            # sleeves need a shoulder-topped garment
    ("dress", dict(sleeves="long")),
    ("cloak", dict(wrap=1.5)),
    ("belt", dict(at="chest")),
    ("kilt", dict(label="my_kilt")),                             # labels name meshes: no "_"
    ("kilt", dict(material="velvet")),                           # unknown preset
    ("kilt", dict(material=dict(preset="wool", dye="purple"))),  # unknown dye
    ("kilt", dict(material=dict(preset="wool", weathering=2))),
    ("kilt", dict(variant=1.5)),
])
def test_validate_refuses(kind, params):
    with pytest.raises(ValueError):
        G.validate(kind, params)


# ------------------------------------------------------------------ materials
def test_presets_and_dyes_are_complete():
    keys = set(G.PRESETS["linen"])
    for name, p in G.PRESETS.items():
        assert set(p) == keys, name
        assert all(0.0 <= c <= 1.0 for c in p["color"])
    for kind, preset in G.KIND_MATERIAL.items():
        assert kind in G.SCHEMA and preset in G.PRESETS
    for name, rgb in G.DYES.items():
        assert rgb is None or (len(rgb) == 3 and all(0.0 <= c <= 1.0 for c in rgb)), name


def test_linen_keeps_the_egypt_kit_values():
    """The Egypt kit's linen (v5) is the linen preset at default wear: identical shader constants."""
    r = G.resolve_material(dict(preset="linen", color=(0.58, 0.51, 0.39), name="linen5_0"))
    assert r["name"] == "linen5_0" and r["color"] == (0.58, 0.51, 0.39)
    assert r["dirt"] == (0.7, 0.2) and r["stain"] == 0.18 and r["weave"] == 450.0 and r["crease"] == 2.5
    assert (r["rough"], r["sheen"], r["sss"], r["bump"]) == (0.86, 0.5, 0.12, 0.18)
    belt = G.resolve_material(dict(preset="linen", color=(0.58, 0.51, 0.39), trim=True))
    assert belt["weave"] == 260.0 and belt["trim"]
    assert belt["color"] == pytest.approx(tuple(c * 0.86 for c in (0.58, 0.51, 0.39)))


def test_dye_tone_weathering():
    base = G.resolve_material("wool")
    assert base["preset"] == "wool" and base["color"] == G.PRESETS["wool"]["color"]
    red = G.resolve_material(dict(preset="wool", dye="madder"))
    assert red["color"] == pytest.approx(G.DYES["madder"])
    half = G.resolve_material(dict(preset="wool", dye="madder", dye_strength=0.5))
    assert base["color"][0] > half["color"][0] > red["color"][0] or half["color"][1] > red["color"][1]
    light = G.resolve_material(dict(preset="wool", tone=0.5))
    assert all(a > b for a, b in zip(light["color"], base["color"]))
    worn = G.resolve_material(dict(preset="wool", dye="indigo", weathering=1.0))
    fresh = G.resolve_material(dict(preset="wool", dye="indigo", weathering=0.5))
    sat = lambda c: max(c) - min(c)                                              # noqa: E731
    assert sat(worn["color"]) < sat(fresh["color"]) and worn["dirt"][0] > fresh["dirt"][0]
    assert G.resolve_material(None, kind="belt")["preset"] == "leather"
    a, b = G.resolve_material(dict(preset="silk", dye="kermes")), G.resolve_material(dict(preset="silk", dye="kermes"))
    assert a["name"] == b["name"] != G.resolve_material(dict(preset="silk", dye="indigo"))["name"]


# ------------------------------------------------------------------ measurements
def _body(waist_r=0.12, hip_r=0.17, chest_r=0.16):
    """A synthetic standing body (z up): torso rings (narrow at the waist), two legs, arms hanging out."""
    pts = []
    hz, nz = 1.0, 1.5
    for k in range(60):
        z = 0.95 + k * 0.01
        u = (z - hz) / (nz - hz)                                  # 0 hips .. 1 neck
        r = hip_r + (waist_r - hip_r) * min(1.0, max(0.0, u / 0.35)) if u < 0.35 else \
            waist_r + (chest_r - waist_r) * min(1.0, (u - 0.35) / 0.4)
        for a in range(36):
            t = 2 * math.pi * a / 36
            pts.append((r * math.cos(t), 0.7 * r * math.sin(t), z, "Spine" if z > hz else "Hips"))
    for side in (-1, 1):
        for k in range(90):
            z = 0.05 + k * 0.01
            for a in range(12):
                t = 2 * math.pi * a / 12
                pts.append((side * 0.09 + 0.06 * math.cos(t), 0.06 * math.sin(t), z, "LeftUpLeg"))
        for k in range(50):
            pts.append((side * (0.2 + k * 0.004), 0.0, 1.42 - k * 0.012, "LeftArm"))
    J = dict(hips=(0, 0, hz), chest=(0, 0, 1.25), neck=(0, 0, nz), head=(0, 0, 1.6), lshoulder=(0.18, 0, 1.42),
             rshoulder=(-0.18, 0, 1.42), lelbow=(0.3, 0, 1.15), lwrist=(0.38, 0, 0.9), knee=(0.09, 0, 0.52),
             ankle=(0.09, 0, 0.08))
    return pts, J


def test_measure_synthetic_body():
    pts, J = _body()
    m = G.measure(pts, J)
    assert m["leg"] == pytest.approx(0.92) and m["torso"] == pytest.approx(0.5)
    assert m["arm"] == pytest.approx(math.dist(J["lshoulder"], J["lelbow"]) + math.dist(J["lelbow"], J["lwrist"]))
    assert 1.12 <= m["waist_z"] <= 1.22                           # the narrowest torso ring
    assert m["waist"] == pytest.approx(G.ellipse_perimeter(0.12, 0.084), rel=0.05)
    assert m["hips"] > m["waist"] and m["chest"] > m["waist"]     # the arms never widen the torso girths
    assert m["shoulders"] == pytest.approx(0.36)
    wide = G.measure(*_body(waist_r=0.16))
    assert wide["waist"] > m["waist"]
    hems = [G.hem_height(m, h) for h in G.LANDMARKS]
    assert hems == sorted(hems, reverse=True) and hems[0] < m["hips_z"] and hems[-1] > m["ankle_z"]
    assert G.hem_height(m, 0.4) == pytest.approx(m["hips_z"] - 0.4)


def test_fit_ring_monotone_and_perimeter():
    ring = [(0.1 * math.cos(t / 10), 0.5 + 0.06 * math.sin(t / 10), 1.0) for t in range(63)]
    cx, cy, rx, ry = G.fit_ring(ring + [(0.5, 0.5, 1.0)], 1.0, cx0=0.0, max_dx=0.3)   # the far point is an arm
    assert abs(cx) < 0.01 and cy == pytest.approx(0.5, abs=0.01) and rx == pytest.approx(0.1, abs=0.002)
    assert G.fit_ring(ring, 2.0, cx0=0.3, cy0=0.2, default=(0.15, 0.11)) == (0.3, 0.2, 0.15, 0.11)
    rings = G.monotone([(0, 0, 0.2, 0.1), (0, 0, 0.15, 0.12), (0, 0, 0.1, 0.05)])
    assert [r[2] for r in rings] == [0.2, 0.2, 0.2] and [r[3] for r in rings] == [0.1, 0.12, 0.12]
    masked = G.monotone([(0, 0, 0.2, 0.1), (0, 0, 0.15, 0.12)], [False, False])
    assert masked[1][2] == 0.15
    assert G.ellipse_perimeter(0.1, 0.1) == pytest.approx(2 * math.pi * 0.1)
    assert G.ellipse_perimeter(0.0, 0.0) == 0.0


def test_bone_blending():
    j0, j1, f = G.ring_bone(-math.pi / 2, 16)                     # the front (-Y) is bone 0
    assert (j0, j1) == (0, 1) and f == pytest.approx(0.0)
    j0, j1, f = G.ring_bone(-math.pi / 2 - 1e-6, 16)              # wraps around to the last bone
    assert j0 == 15 and j1 == 0 and f == pytest.approx(1.0, abs=1e-4)
    for a in (-3.0, -1.0, 0.0, 1.0, 3.1):
        j0, j1, f = G.ring_bone(a, 12)
        assert 0 <= j0 < 12 and j1 == (j0 + 1) % 12 and 0.0 <= f < 1.0
    assert G.arc_bone(0.0, 5) == (0, 1, 0.0) and G.arc_bone(1.0, 5) == (3, 4, 1.0)
    j0, j1, f = G.arc_bone(0.5, 3)
    assert (j0, j1) == (1, 2) and f == pytest.approx(0.0)
    assert G.smoothstep(-1) == 0.0 and G.smoothstep(2) == 1.0 and G.smoothstep(0.5) == 0.5


# ------------------------------------------------------------------ check math (peopleqa guards)
def test_capsule_depth_tilt_drift():
    a, b = (0, 0, 1), (0, 0, 0)
    assert G.capsule_depth((0.02, 0, 0.5), a, b, 0.06) == pytest.approx(0.04)
    assert G.capsule_depth((0.1, 0, 0.5), a, b, 0.06) < 0
    assert G.capsule_depth((0.0, 0, 0.95), a, b, 0.06, skip=0.15) == -1.0      # the hip joint end does not count
    assert G.capsule_depth((0.0, 0, -0.03), a, b, 0.06) == pytest.approx(0.03)  # past the end: the round cap
    assert G.tilt_deg((0, 0, 1), (0, 0, 0)) == pytest.approx(0.0)
    assert G.tilt_deg((1, 0, 1), (0, 0, 0)) == pytest.approx(45.0)
    assert G.tilt_deg((1, 0, 0), (0, 0, 0)) == pytest.approx(90.0)
    assert G.tilt_deg((0, 0, 0), (0, 0, 0)) == 0.0
    assert G.drift((0, 0, 0), (0.03, 0.04, 0)) == pytest.approx(0.05)


# ------------------------------------------------------------------ library units
@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(tmp_path / "lib"))
    monkeypatch.delenv("WORLDKIT_GARMENT_LIBRARY", raising=False)
    import worldkit.library as L
    G._REGISTERED.clear()
    return importlib.reload(L)


def test_unit_names_are_stable():
    _, p = G.validate("kilt", dict(hem=0.38))
    _, q = G.validate("kilt", dict(hem=0.38))
    _, r = G.validate("kilt", dict(hem=0.42))
    assert G.unit_name("wrap_skirt", p) == G.unit_name("wrap_skirt", q) != G.unit_name("wrap_skirt", r)
    assert G.unit_name("wrap_skirt", p).startswith("kilt_")
    assert G.unit_name("wrap_skirt", p, prefix="egypt_kilt").startswith("egypt_kilt_")


def test_register_is_idempotent_and_versioned(lib, monkeypatch):
    _, p = G.validate("cloak", dict(hem="calf", material=dict(preset="wool", dye="woad")))
    name = G.unit_name("cloak", p)
    it = G.register("cloak", name, p)
    assert it.id == f"garment/{name}" and it["version"] == 1 and it["licence_class"] == "commercial"
    assert it["params"]["kind"] == "cloak" and it["params"]["params"]["hem"] == "calf"
    assert "cloak" in it["tags"] and it["source"]["code"] == "worldkit.garments.make"
    G._REGISTERED.clear()                                         # a new process: reads the library
    assert G.register("cloak", name, p)["version"] == 1
    _, p2 = G.validate("cloak", dict(hem="ankle"))
    assert G.register("cloak", name, p2)["version"] == 2          # same name, new pattern: a new version
    assert [i.id for i in lib.search(kind="garment")] == [f"garment/{name}"]
    monkeypatch.setenv("WORLDKIT_GARMENT_LIBRARY", "0")
    assert G.register("cloak", "other", p) is None


# ------------------------------------------------------------------ kits: data only
def test_common_outfits_validate_and_are_seeded():
    for name in CG.OUTFITS:
        for seed in (0, 1, 7):
            for kind, params in CG.outfit(name, seed):
                G.validate(kind, params)                         # every kit outfit is a valid pattern
    assert CG.outfit("medieval_traveller", 3) == CG.outfit("medieval_traveller", 3)
    dyes = {CG.outfit("medieval_traveller", s)[0][1]["material"]["dye"] for s in range(12)}
    assert len(dyes) > 2 and not any(d.startswith("@") for d in dyes)
    over = CG.outfit("medieval_traveller", 1, cloak=dict(hem="calf"))
    assert dict(over)["cloak"]["hem"] == "calf"


def test_egypt_kit_values_validate():
    """The Egypt kit's kilt / dress / headcloth values (costume.kilt_params, costume_family.dress_params: those
    modules need Blender) as plain data."""
    linen = dict(preset="linen", color=(0.58, 0.51, 0.39), trim=False, dirt_color=G.DIRT, name="linen5_0")
    for length, pleats in ((0.34, "front"), (0.42, "none")):
        G.validate("kilt", dict(hem=length, top=0.07, pleats=pleats, flare=0.022, ease=(0.012, 0.016), bones=16, leg_q=0.7,
                                variant=3, material=linen, trim=dict(linen, trim=True, name="linen5_0_belt"),
                                margin=0.03, hang=0.8, stiffness=80.0, damping=5.5, wind=1.3))
    for top, hem in (("armpit", "calf"), ("bust", "ankle")):
        G.validate("dress", dict(top=top, hem=hem, flare=0.03, ease=(0.012, 0.014), bones=12, variant=2, material=linen,
                                 stiffness=150.0, damping=9.0, margin=0.02, hang=0.8, wind=0.8))
    G.validate("headcloth", dict(material=linen))


def test_no_live_bone_vectors_in_garment_code():
    """Guard: a bone's head_local / tail_local is a live view of Blender memory, which entering edit mode (adding
    skirt / cloak bones) reallocates; read after that, it is garbage (the v8 sheath dress straps were placed from
    such a stale shoulder position). Garment code copies every bone vector it keeps."""
    import os
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = []
    for rel in ("worldkit/garments.py", "worldkit/kits/egypt_ok/costume.py", "worldkit/kits/egypt_ok/costume_family.py",
                "worldkit/kits/common_garments.py"):
        for n, line in enumerate(open(os.path.join(root, rel)), 1):
            for m in re.finditer(r"\.(head_local|tail_local)\b(?!\.copy\(\))", line):
                if not re.search(r"tuple\([^()]*\.%s\)" % m.group(1), line):
                    bad.append(f"{rel}:{n}: {line.strip()}")
    assert not bad, "bone vectors kept without .copy():\n" + "\n".join(bad)


def test_anchor_is_one_bones_region():
    """The drift guard follows the vertices one bone dominates (a belt on LowerBack, not the hips under it)."""
    doms = [(i, "LowerBack") for i in range(200)] + [(200 + i, "Hips") for i in range(50)] + [(300, None)]
    bone, idx = G.anchor_choice(doms)
    assert bone == "LowerBack" and len(idx) <= 64 and all(i < 200 for i in idx) and idx == sorted(set(idx))
    assert G.anchor_choice([(0, None)]) == (None, [])
    assert G.anchor_choice([(0, "B"), (1, "A")])[0] == "A"       # ties: deterministic
