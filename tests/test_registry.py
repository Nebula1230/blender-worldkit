import sys

import pytest

from worldkit import registry as R
from worldkit.registry import P


@R.register("testns.thing", params={"n": P("int", 3, range=(0, 10)), "mode": P("str", "a", choices=("a", "b")),
                                    "pos": P("vec3", doc="where"), "tags": P("list", [], items="str")},
            cost="free", licence="MIT", doc="A test plug-in.")
def _thing(ctx, n, mode, pos, tags):
    return n


def test_defaults_and_required():
    out, probs, _ = R.validate("testns.thing", {"pos": [0, 0, 1]})
    assert probs == []
    assert out == {"pos": [0, 0, 1], "n": 3, "mode": "a", "tags": []}
    _, probs, _ = R.validate("testns.thing", {})
    assert any("missing required parameter 'pos'" in m for _, m in probs)


def test_type_range_choice_errors_name_the_path():
    _, probs, _ = R.validate("testns.thing", {"pos": [0, 0], "n": 11, "mode": "c", "tags": [1]}, ("shots", 0, "steps", 2))
    msgs = {p[-1]: m for p, m in probs}
    assert "expected vec3" in msgs["pos"]
    assert "out of range" in msgs["n"]
    assert "not one of" in msgs["mode"]
    assert "tags[0]: expected str" in msgs["tags"]
    assert all(p[:4] == ("shots", 0, "steps", 2) for p, _ in probs)


def test_unknown_parameter_suggests():
    _, probs, _ = R.validate("testns.thing", {"pos": [0, 0, 0], "mdoe": "a"})
    assert "did you mean 'mode'" in probs[0][1]


def test_unknown_plugin_suggests():
    with pytest.raises(KeyError, match="testns.thing"):
        R.get("testns.thnig")


def test_runtime_refs_pass_any_type():
    _, probs, _ = R.validate("testns.thing", {"pos": "@wall.hero", "n": "@count"})
    assert probs == []


def test_bad_registration():
    with pytest.raises(ValueError):
        R.register("NoNamespace")(lambda ctx: 0)
    with pytest.raises(ValueError):
        R.register("testns.x", cost="expensive")(lambda ctx: 0)
    with pytest.raises(ValueError):
        R.register("testns.thing")(lambda ctx: 0)          # same name, other function


@pytest.mark.parametrize("lic,cls", [
    ("CC0", "commercial"), ("procedural + CC0 (Poly Haven textures)", "commercial"), ("MIT", "commercial"),
    ("CC0/CC-BY (filtered)", "commercial"), ("Apache-2.0", "commercial"), ("public domain (NASA SRTM)", "commercial"),
    ("non-commercial: nvdiffrast", "noncommercial"), ("non-commercial: SMPL/AMASS", "noncommercial"),
    ("CC BY-NC 4.0", "noncommercial"), ("cc-by-nc", "noncommercial"), ("", "unknown"), (None, "unknown"),
    ("some licence", "unknown"), ("MIT + mystery", "unknown")])
def test_licence_class(lic, cls):
    assert R.licence_class(lic) == cls


def test_engine_and_kit_plugins_load_without_blender(registry):
    names = registry.names()
    for n in ("terrain.landforms", "terrain.dem", "sky.photo", "atmosphere.preset", "water.river", "water.wake",
              "biome.grove", "biome.cover", "camps.clutter", "camps.features", "fauna.flock", "scatter.layer",
              "instancing.cells", "hero.make", "hero.adopt", "hero.swap", "hero.point", "hero.finish", "decal.mark",
              "lighting.card", "finish.look", "polyhaven.material", "assets.model", "gen3d.model", "museum.photos",
              "volumes.haze_box", "camera.keys", "camera.follow", "egypt_ok.block", "egypt_ok.crew_mark",
              "medieval_cairo.wall", "sound.cue", "overlay.ring", "music.pad"):
        assert n in names, n
    assert "bpy" not in sys.modules
    for p in registry.plugins():
        assert p.doc, p.name
        assert p.licence, p.name


def test_per_use_licence(registry):
    g = registry.get("gen3d.model")
    assert registry.licence_class(g.licence_of({"export": "vertex-colors"})) == "commercial"
    assert registry.licence_class(g.licence_of({"export": "textured-noncommercial"})) == "noncommercial"
    assert g.ai
