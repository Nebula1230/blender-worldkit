import importlib.util
import json
import os
import shutil

import pytest

from worldkit.spec import catalogue, compile as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(REPO, "examples", "specs", "demo_cairo.yaml")


def _mod(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def demo(tmp_path, registry):
    src = tmp_path / "video.yaml"
    shutil.copy(DEMO, src)
    res, paths = C.compile_spec(str(src))
    assert res.ok, res.report()
    return res, paths, tmp_path


def test_outputs_written(demo):
    _, paths, _ = demo
    assert set(paths) == {"video.resolved.json", "job.json", "reel.json", "video_scene.py", "CREDITS.spec.md"}


def test_job_json_shape(demo):
    res, paths, _ = demo
    job = json.load(open(paths["job.json"]))
    assert job["name"] == "demo_cairo" and job["out"] == "out/demo_cairo"
    assert job["quality"] == {"preview": "gpu_preview", "final": "gpu_final"}
    assert [s["id"] for s in job["shots"]] == ["A", "B", "C"]
    for s, r in zip(job["shots"], res.data["shots"]):
        assert s["scene"] == "video_scene.py" and s["args"][:2] == ["--seg", s["id"]]
        f0, f1 = map(int, s["frames"].split("-"))
        assert (f0, f1) == (round(r["span"][0] * 30), round(r["span"][1] * 30) - 1)
    assert job["shots"][2]["frames"] == "228-347"          # C overlaps B by its 0.4 s flash
    b = job["bundle"]
    assert {"video.yaml", "video.resolved.json", "job.json", "reel.json", "video_scene.py"} <= set(b["files"])
    assert b["prefix"] == "demo_cairo" and b["out"].endswith(".tar.gz")
    assert job["env"] == {"WORLDKIT_ALLOW_LICENSES": "cc0"}


def test_reel_json_is_a_post_kit_spec(demo, monkeypatch):
    _, paths, _ = demo
    reelspec = _mod("post/reelspec.py", "reelspec_t")
    S = reelspec.Spec(paths["reel.json"])
    assert S.fps == 30 and S.size == (1080, 1920) and S.name == "demo_cairo"
    assert [s["seg"] for s in S.segs] == ["A", "B", "C"]
    assert S.segs[1]["out"] == {"type": "flash", "dur": 0.4}
    durs = {s["id"]: s["dur"] for s in S.shots}
    assert abs(sum(durs.values()) - 11.6) < 1e-6
    starts, t = {}, 0.0
    for s in S.shots:
        starts[s["id"]] = t
        t += s["dur"]
    r = json.load(open(paths["reel.json"]))
    for cue in r["sound"]["cues"]:
        for k in ("at", "from", "to"):
            if k in cue:
                reelspec.when(cue[k], starts, durs, t)       # every compiled time expression parses
    assert reelspec.when("B+0.6", starts, durs, t) == pytest.approx(4.6)
    assert r["shots"][2]["voice"][2] == {"emphasis": ["Great"]}
    assert [c["type"] for c in r["overlay"]["components"]] == ["shot_title", "captions", "label", "ring"]


def test_resolved_spec_is_what_blender_reads(demo):
    _, paths, _ = demo
    d = json.load(open(paths["video.resolved.json"]))
    sh = d["shots"][0]
    assert [st["stage"] for st in sh["steps"]] == ["setup", "shot", "shot", "shot", "shot", "after_camera"]
    assert sh["steps"][3]["params"]["origin"] == [-6.6, 0, 0]
    assert sh["camera"][0]["params"]["keys"][0][2] == [0, 0, 2.5]      # $vars.hero_z
    assert d["shots"][1]["camera"][1]["use"] == "camera.path"
    assert "def build(quality, args)" in open(paths["video_scene.py"]).read()


def test_extra_formats(tmp_path, registry):
    text = open(DEMO).read().replace('    - {id: reel, aspect: "9:16"}',
                                     '    - {id: reel, aspect: "9:16"}\n    - {id: youtube, aspect: "16:9"}')
    p = tmp_path / "video.yaml"
    p.write_text(text)
    res, paths = C.compile_spec(str(p))
    assert res.ok, res.report()
    y = json.load(open(paths["reel.youtube.json"]))
    assert y["size"] == [1920, 1080] and y["out_dir"].endswith("post_youtube")
    assert "reel.youtube.json" in json.load(open(paths["job.json"]))["bundle"]["files"]


def test_make_bundle_lists_a_tmp_tree(demo):
    _, paths, root = demo
    (root / "assets" / "models" / "a").mkdir(parents=True)
    (root / "assets" / "models" / "a" / "info.json").write_text('{"license": "cc0"}')
    (root / "assets" / "models" / "a" / "m.glb").write_text("x")
    (root / "assets" / "models" / "b").mkdir(parents=True)
    (root / "assets" / "models" / "b" / "info.json").write_text('{"license": "by-nc"}')
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "x.pyc").write_text("x")
    job = json.load(open(paths["job.json"]))
    job["bundle"]["licensed"] = {"assets/models": ["cc0"]}
    job["bundle"]["files"].append("*.py")
    json.dump(job, open(paths["job.json"], "w"))
    mb = _mod("scripts/make_bundle.py", "make_bundle_t")
    target, items, private = mb.collect(paths["job.json"])
    arcs = sorted(a for _, a in items)
    assert "demo_cairo/video.resolved.json" in arcs and "demo_cairo/video_scene.py" in arcs
    assert "demo_cairo/assets/models/a/m.glb" in arcs
    assert not any("/b/" in a for a in arcs) and not any("__pycache__" in a for a in arcs)
    assert target.endswith("out_build/demo_cairo_gpu_bundle.tar.gz") and private is False


def test_fingerprint_diff():
    from worldkit import fingerprint
    a = {"objects": 10, "mesh_faces": 100, "frames": [0, 119, 1], "tracks_sha": None, "types": {"MESH": 8, "LIGHT": 2},
         "materials": ["stone"], "collections": {"props": 4}, "camera": {"0": [0, 0, 0, 0, 1, 0, 35]}}
    assert fingerprint.diff(a, json.loads(json.dumps(a))) == []
    b = json.loads(json.dumps(a))
    b["objects"], b["types"]["MESH"] = 11, 9
    b["materials"].append("mortar")
    b["camera"]["0"][0] = 0.01
    d = fingerprint.diff(a, b)
    assert "objects: 10 -> 11" in d and "type MESH: 8 -> 9" in d
    assert any(x.startswith("materials only before: []; only after: ['mortar']") for x in d)
    assert any(x.startswith("camera @0") for x in d)
    b["camera"]["0"][0] = 0.0005                          # under the 1 mm tolerance
    assert not any(x.startswith("camera") for x in fingerprint.diff(a, b))


def test_catalogue_lists_every_plugin(registry):
    md = catalogue.markdown()
    for n in registry.names():
        assert f"### {n}" in md, n
    assert "```yaml" in md and "medieval_cairo.wall" in md


def test_project_object_matches_the_shot_contract(demo):
    from worldkit.spec import project
    _, paths, _ = demo
    P = project.make(paths["video.resolved.json"])
    assert P.FPS == 30 and list(P.SPANS) == ["A", "B", "C"] and P.SPANS["C"] == (7.6, 11.6)
    assert set(P.SHOTS) == {"A", "B", "C"} and all(callable(f) for f in P.SHOTS.values())
    assert P.CONFIG["A"]["sky"] == "golden_hour" and P.CONFIG["C"]["frame_window"] == [8.0, 11.6]
    for hook in ("setup", "after_shot", "after_camera", "ground", "water", "detail", "scatter", "preset", "atmosphere"):
        assert callable(getattr(P, hook)), hook
    assert getattr(P, "camera", None) is None             # worldkit.shot's default camera stage animates the keys
    assert P.PIPELINE["stages"][0] == "setup"


def test_new_video_reel_template_unchanged(tmp_path):
    import subprocess
    import sys
    subprocess.check_call([sys.executable, os.path.join(REPO, "scripts", "new_video.py"), "v", "--template", "reel",
                           "--shots", "2", "--seconds", "2", "--dir", str(tmp_path)])
    assert {"scene.py", "job.json", "reel.json", "SCENARIO.md", "README.md"} <= set(os.listdir(tmp_path / "v"))


def test_build_credits_label_noncommercial_and_ai(monkeypatch):
    import sys
    import types
    from worldkit.spec import project
    lines = []
    fake = types.ModuleType("worldkit.assets")
    fake.credit = lines.append
    monkeypatch.setitem(sys.modules, "worldkit.assets", fake)
    import worldkit
    monkeypatch.setattr(worldkit, "assets", fake, raising=False)
    P = project.SpecProject({"meta": {"fps": 30}, "shots": [], "licences": [
        {"kind": "plug-in", "name": "a.b", "licence": "non-commercial: SMPL", "class": "noncommercial", "ai": False},
        {"kind": "plug-in", "name": "gen3d.model", "licence": "MIT", "class": "commercial", "ai": True},
        {"kind": "plug-in", "name": "core.plane", "licence": "procedural", "class": "commercial", "ai": False}]})
    P._credits(None)
    assert lines == ["NON-COMMERCIAL (personal use only): plug-in a.b (non-commercial: SMPL)",
                     "AI-generated: plug-in gen3d.model (MIT)"]


def _with_render(tmp_path, extra):
    text = open(DEMO).read().replace("  quality: {preview: gpu_preview, final: gpu_final}",
                                     "  quality: {preview: gpu_preview, final: gpu_final}\n" + extra)
    p = tmp_path / "video.yaml"
    p.write_text(text)
    res, paths = C.compile_spec(str(p))
    assert res.ok, res.report()
    return json.load(open(paths["job.json"]))


def test_realism_after_renders_the_final_as_its_guide(tmp_path, registry):
    """The realism pass redraws the final at 720x1280: its frames render at gpu_guide (2026-12-04: a gpu_final night
    cost $3.49 for frames it redrew); the budget goes to cloud.py."""
    job = _with_render(tmp_path, '  after: "python3 {repo}/post/realism.py auto {out}"\n  budget: 2.5\n')
    assert job["quality"]["final"] == "gpu_guide" and job["budget"] == 2.5
    assert "final_without_realism" not in job


def test_final_without_realism_keeps_the_heavy_final(tmp_path, registry):
    job = _with_render(tmp_path, '  after: "python3 {repo}/post/realism.py auto {out}"\n'
                                 '  final_without_realism: true\n')
    assert job["quality"]["final"] == "gpu_final" and job["final_without_realism"] is True
