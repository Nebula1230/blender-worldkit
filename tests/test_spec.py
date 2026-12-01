import pytest

from worldkit.spec import compile as C
from worldkit.spec import load as L

BASE = """
meta: {name: t, fps: 30}
kits: [medieval_cairo]
heroes:
  block: {from: "@wall.hero", mark: {strokes: decal.sample_mark}}
worlds:
  street:
    sky: noon
    steps:
      - {use: core.plane, id: ground, size: 50}
      - {use: medieval_cairo.wall, id: wall, length: 10}
shots:
  - id: A
    dur: 3
    world: street
    hero: block
    camera: {keys: [[0, [0, -10, 2], [0, 0, 2], 35], [3, [0, -6, 2], [0, 0, 2], 40]]}
"""


def check(spec_file, text, **files):
    return C.check(spec_file(text, **files))


def errors(res):
    return "\n".join(res.errors())


def test_base_spec_is_valid(spec_file, registry):
    res = check(spec_file, BASE)
    assert res.ok, res.report()
    s = res.data["shots"][0]
    assert s["span"] == [0.0, 3.0] and s["frames"] == [0, 89]
    assert [st["id"] for st in s["steps"]] == ["medieval_cairo.configure", "ground", "wall", "hero.block", "hero.block.finish"] \
        or [st["id"] for st in s["steps"]] == ["ground", "wall", "hero.block", "hero.block.finish"]
    assert s["config"]["sky"] == "noon"
    assert s["camera"][0]["use"] == "camera.keys"


def test_typos_are_errors_with_line_and_path(spec_file, registry):
    text = BASE.replace("length: 10", "lenght: 10").replace("dur: 3", "dur: 3\n    skyy: noon")
    res = check(spec_file, text)
    e = errors(res)
    assert "video.yaml:11: worlds.street.steps[1].lenght: unknown parameter 'lenght' for medieval_cairo.wall " \
           "(did you mean 'length'?)" in e
    assert "shots[0].skyy: unknown key 'skyy' in shot (did you mean 'sky'?)" in e
    assert "video.yaml:15: shots[0].skyy" in e


def test_unknown_plugin_and_section(spec_file, registry):
    res = check(spec_file, BASE.replace("core.plane", "core.plnae") + "\nrendr: {}\n")
    e = errors(res)
    assert "unknown plug-in 'core.plnae' (did you mean core.plane" in e
    assert "unknown section 'rendr' (did you mean 'render'?)" in e


def test_wrong_type_and_range(spec_file, registry):
    res = check(spec_file, BASE.replace("size: 50", "size: big").replace("fps: 30", "fps: 500"))
    e = errors(res)
    assert "core.plane: size: expected float, got 'big'" in e
    assert "meta.fps: fps: 500 is out of range" in e


def test_refs_resolve(spec_file, registry):
    text = BASE + """
vars: {z: 2.5}
  """
    text = text.replace("[0, 0, 2], 35]", "[0, 0, $vars.z], 35]")
    res = check(spec_file, text)
    assert res.ok, res.report()
    k0 = res.data["shots"][0]["camera"][0]["params"]["keys"][0]
    assert k0[2] == [0, 0, 2.5]


def test_world_step_ref_and_hero_ref(spec_file, registry):
    text = BASE + """
  - id: B
    dur: 2
    hero: $hero.block
    steps: [$world.street.wall]
    camera: {keys: [[0, [0, -10, 2], [0, 0, 2], 35]]}
"""
    res = check(spec_file, text)
    assert res.ok, res.report()
    b = res.data["shots"][1]
    assert [st["use"] for st in b["steps"]][-3:] == ["medieval_cairo.wall", "hero.adopt", "hero.finish"]
    assert b["span"] == [3.0, 5.0]


def test_bad_ref(spec_file, registry):
    res = check(spec_file, BASE.replace("world: street", "world: $world.nowhere"))
    assert "$world.nowhere: worlds has no 'nowhere' (has: street)" in errors(res)


def test_runtime_ref_must_exist_and_run_earlier(spec_file, registry):
    text = BASE.replace('from: "@wall.hero"', 'from: "@wal.hero"')
    assert "unknown result @wal.hero (did you mean @wall?)" in errors(check(spec_file, text))
    text = BASE.replace("      - {use: core.plane, id: ground, size: 50}\n", "") + \
        '    steps: [{use: water.river, target: "@later", stage: shot}, {use: core.plane, id: later}]\n'
    assert "@later is not built yet here" in errors(check(spec_file, text))


def test_unknown_hero_and_missing_camera(spec_file, registry):
    text = BASE.replace("hero: block", "hero: blok")
    assert "unknown hero 'blok' (did you mean 'block'?)" in errors(check(spec_file, text))
    text = BASE.replace("    camera: {keys", "    #camera: {keys")
    assert "shot A: no camera" in errors(check(spec_file, text))


def test_yaml_boolean_key_is_caught(spec_file, registry):
    with pytest.raises(L.LoadError, match="reads as a boolean"):
        check(spec_file, BASE + "    cards: [{kind: kicker, on: mark}]\n")


def test_includes_merge(spec_file, registry, tmp_path):
    (tmp_path / "common.yaml").write_text("meta: {name: base, fps: 24}\nassets: {use: personal}\n")
    p = spec_file("include: [common.yaml]\n" + BASE.replace("meta: {name: t, fps: 30}", "meta: {name: t}"))
    res = C.check(p)
    assert res.ok, res.report()
    assert res.data["meta"]["fps"] == 24 and res.data["meta"]["name"] == "t"
    assert res.data["assets"]["use"] == "personal"


# ---------------------------------------------------------------- licences, both directions
NC_PLUGINS = """
from worldkit.registry import P, register
@register("{ns}.body", params={{"n": P("int", 1)}}, licence="non-commercial: SMPL/AMASS", doc="A body model.")
def body(ctx, n):
    return n
"""


def _nc_spec(use, ns):
    return BASE.replace("meta: {name: t, fps: 30}", f"meta: {{name: t, fps: 30}}\nassets: {{use: {use}}}") \
        .replace("      - {use: core.plane", f"      - {{use: {ns}.body}}\n      - {{use: core.plane")


def test_commercial_refuses_noncommercial_plugin(spec_file, registry):
    res = check(spec_file, _nc_spec("commercial", "nccom"), plugins__py=NC_PLUGINS.format(ns="nccom"))
    e = errors(res)
    assert "nccom.body: licence 'non-commercial: SMPL/AMASS' is noncommercial: not allowed with assets.use: commercial" in e


def test_default_use_is_commercial(spec_file, registry):
    text = BASE.replace("      - {use: core.plane", "      - {use: ncdef.body}\n      - {use: core.plane")
    res = check(spec_file, text, plugins__py=NC_PLUGINS.format(ns="ncdef"))
    assert res.data["assets"]["use"] == "commercial"
    assert "not allowed with assets.use: commercial" in errors(res)


def test_personal_allows_it_and_sets_env(spec_file, registry, tmp_path):
    p = spec_file(_nc_spec("personal", "ncper"), plugins__py=NC_PLUGINS.format(ns="ncper"))
    res, paths = C.compile_spec(p)
    assert res.ok, res.report()
    import json
    job = json.load(open(paths["job.json"]))
    assert job["env"]["WORLDKIT_ALLOW_NONCOMMERCIAL"] == "1"
    credits = open(paths["CREDITS.spec.md"]).read()
    assert "ncper.body" in credits and "**NON-COMMERCIAL**" in credits
    assert "plugins.py" in job["bundle"]["files"]


def test_commercial_job_has_no_noncommercial_env(spec_file, registry):
    res, paths = C.compile_spec(spec_file(BASE))
    import json
    assert "WORLDKIT_ALLOW_NONCOMMERCIAL" not in json.load(open(paths["job.json"]))["env"]


def test_unknown_asset_licence_and_ai(spec_file, registry):
    text = BASE + """
assets:
  items:
    - {name: statue, licence: "CC BY-NC 4.0"}
    - {name: jar, licence: "?"}
    - {name: ai_jar, licence: MIT, ai: true}
"""
    e = errors(check(spec_file, text))
    assert "asset 'statue': licence 'CC BY-NC 4.0' is noncommercial" in e
    assert "asset 'jar': licence '?' is unknown" in e
    assert "asset 'ai_jar' is AI-generated: set assets.ai: true" in e
    ok = check(spec_file, text.replace("items:", "use: personal\n  ai: true\n  items:"))
    assert ok.ok, ok.report()


def test_gen3d_licence_depends_on_export(spec_file, registry):
    text = BASE.replace("meta: {name: t, fps: 30}", "meta: {name: t, fps: 30}\nassets: {ai: true}") \
        .replace("      - {use: core.plane", "      - {use: gen3d.model, name: jar, export: EXPORT}\n      - {use: core.plane")
    assert check(spec_file, text.replace("EXPORT", "vertex-colors")).ok
    assert "gen3d.model: licence 'non-commercial: nvdiffrast" in errors(check(spec_file, text.replace("EXPORT", "textured-noncommercial")))
