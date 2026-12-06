"""The asset modeling stage outside Blender: list validation, approval lock, CLI checks, job/cloud wiring."""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))


def test_validate_asset_list(registry):
    from worldkit import modeling as M
    good = {"block": dict(plugin="egypt_ok.block", size=[1.3, 1.0, 0.85], role="hero", params={"chisel": True}),
            "sledge": dict(plugin="egypt_ok.sledge", dims=[4.6, 1.5, 1.4])}
    assert M.validate(good) == []
    bad = {"a": dict(plugin="egypt_ok.block", role="giant"),                       # builder without size, bad role
           "b": dict(plugin="nope.thing"), "c": dict(plugin="egypt_ok.sledge", params={"facnig": 1.0}),
           "d": dict(plugin="egypt_ok.crew_mark"), "e": dict(plugin="egypt_ok.sledge", dims=[1, 2]),
           "f": dict(plugin="egypt_ok.sledge", enhance={"bevvel": 1}), "g": {"size": [1, 1, 1]}}
    text = "\n".join(M.validate(bad))
    for frag in ("a: role 'giant'", "a: builder egypt_ok.block needs a size", "b: no plug-in 'nope.thing'",
                 "facnig", "d: egypt_ok.crew_mark is a strokes", "e: dims must be 3", "f: unknown enhance key",
                 "g: needs a 'plugin'"):
        assert frag in text, frag


def test_texel_need_and_roles():
    from worldkit import modeling as M
    assert M.texel_need({"role": "hero"}, [1.3, 1.0, 0.85]) == 1600 / 1.3
    assert M.texel_need({"screen_px": 300}, [2.0, 1.0, 0.5]) == 150
    assert M.role_of({}) == M.ROLES["prop"]


def test_approve_pins_versions(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(tmp_path / "lib"))
    import importlib
    from worldkit import library as lib
    importlib.reload(lib)
    from worldkit import modeling as M
    f = tmp_path / "unit.blend"
    f.write_bytes(b"x")
    lib.add("model", "jar", files=[str(f)], params={"qa_verdict": "ok"})
    lib.add("model", "jar", files=[str(f)], params={"qa_verdict": "warn"})
    lock = M.approve(str(tmp_path), ["jar"])
    assert lock["jar"]["ref"] == "model/jar@2" and lock["jar"]["qa"] == "warn"
    lock = M.approve(str(tmp_path), ["model/jar@1"])
    assert M.read_lock(str(tmp_path))["jar"]["ref"] == "model/jar@1"
    importlib.reload(lib)


def test_cli_check_reads_a_py_list_without_blender(tmp_path):
    src = tmp_path / "assets.py"
    src.write_text("import bpy  # Blender-only modules are fine: the table is read as a literal\n"
                   "ASSETS = {'block': {'plugin': 'egypt_ok.block', 'size': [1.3, 1.0, 0.85], 'role': 'hero'}}\n")
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "assets.py"), "check", str(src)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "1 asset(s) OK" in r.stdout, r.stdout + r.stderr


def test_job_and_cloud_know_the_assets_mode():
    import cloud
    assert cloud.MODES["assets"] == ["--assets"]
    src = open(os.path.join(REPO, "scripts", "job.py")).read()
    assert "def run_assets(" in src and '"--assets" in args' in src


def test_sheet_parts_balance_the_heavy_sets(tmp_path):
    import assets as A
    rep = {"room": {"entry": {"role": "set", "review_frame": [0, 200]}}, "hall": {"entry": {"role": "set"}},
           "books": {"entry": {"role": "prop"}}, "crane": {"entry": {"role": "hero"}},
           "portal": {"entry": {"role": "prop"}}, "broken": {"entry": {}, "error": "x"}}
    (tmp_path / "assets.json").write_text(json.dumps(rep))
    parts = A.sheet_parts(str(tmp_path), None, 3)
    assert len(parts) == 3 and parts[0] == ["room"]                 # the heaviest set alone
    assert sorted(sum(parts, [])) == ["books", "crane", "hall", "portal", "room"]
    assert "broken" not in sum(parts, [])
    assert A.sheet_parts(str(tmp_path), {"crane"}, 3) == [["crane"]]
    assert len(A.sheet_parts(str(tmp_path), None, 1)) == 1


def test_run_sheet_merges_the_workers(tmp_path, monkeypatch):
    """Parallel workers write views_<i>.json / views_flat_<i>.json; the parent merges them into the files the
    contact sheet and the run's results read."""
    import assets as A
    rep = {n: {"entry": {"role": "set" if n == "room" else "prop"}} for n in ("room", "books", "crane")}
    (tmp_path / "assets.json").write_text(json.dumps(rep))

    class Fake:
        def __init__(self, cmd, stdout=None, stderr=None):
            i = cmd[cmd.index("--part") + 1]
            names = cmd[cmd.index("--only") + 1].split(",")
            (tmp_path / f"views_{i}.json").write_text(json.dumps({n: [f"{n}.png"] for n in names}))
            (tmp_path / f"views_flat_{i}.json").write_text(json.dumps({"crane.png": 0.001} if "crane" in names else {}))
            assert "--dry" not in cmd and "sheet" in cmd

        def wait(self):
            return 0
    monkeypatch.setattr(A.subprocess, "Popen", Fake)
    monkeypatch.setenv("WORLDKIT_GPU_MACHINE", "1")
    assert A.run_sheet(str(tmp_path), None, 3) == 0
    views = json.loads((tmp_path / "views.json").read_text())
    assert sorted(views) == ["books", "crane", "room"]
    assert json.loads((tmp_path / "views_flat.json").read_text()) == {"crane.png": 0.001}
    assert not list(tmp_path.glob("views_[0-9]*.json"))


def test_sheet_renders_on_the_gpu():
    """The review sheet put Cycles' preferences on OptiX but left scene.cycles.device on CPU: every view rendered
    on the rented machine's CPU (12 s a book, 90 s a room on an RTX 4090, 2026-12-06). The sheet entry sets the
    scene's device and every render loop asserts it."""
    src = open(os.path.join(REPO, "worldkit", "modeling.py")).read()
    assert "gpu.use_gpu(bpy.context.scene)" in src and "gpu.assert_on_gpu(sc)" in src
    g = open(os.path.join(REPO, "worldkit", "gpu.py")).read()
    assert 'sc.cycles.device = "GPU" if info else "CPU"' in g
    # every engine module that renders sets the scene's device (render.device / finish presets / gpu.use_gpu)
    for dp, _, fs in os.walk(os.path.join(REPO, "worldkit")):
        for f in fs:
            if f.endswith(".py") and "examples" not in dp:
                t = open(os.path.join(dp, f)).read()
                if "ops.render.render(" in t:
                    assert any(k in t for k in ("use_gpu(", "assert_on_gpu(", "def device(")), f


def test_wet_names_are_words():
    src = open(os.path.join(REPO, "worldkit", "worldqa.py")).read()
    ns = {}
    exec(src[src.index("def is_wet_name"):src.index("def wet_materials")], ns)
    f = ns["is_wet_name"]
    assert f("wet_floor") and f("Wet Sand") and f("river_wet.001") and f("wet")
    assert not f("WetFloorSign_01") and not f("sweater") and not f("Wetland")


def _stamp(**kw):
    s = {"engine": {"commit": "e1", "dirty": False}, "project": {"commit": "p1", "dirty": False},
         "assets": ["crane", "room"], "built": ["crane", "room"], "only": None, "external": []}
    s.update(kw)
    return s


def test_prebuilt_problems_keep_the_run_reproducible():
    """A laptop build stands in for the machine's (no ~40 s CPU rebuild on a paid GPU, 2026-12-06) only when it is
    what the launch commits make: same commits, clean, packed, every asked asset built."""
    import assets as A
    assert A.prebuilt_problems(_stamp(), "e1", "p1") == []
    assert A.prebuilt_problems(_stamp(only=["room"], built=["room"]), "e1", "p1", ["room"]) == []
    cases = {"no BUILD.json": A.prebuilt_problems(None, "e1", "p1"),
             "engine built at": A.prebuilt_problems(_stamp(), "e2", "p1"),
             "project had uncommitted": A.prebuilt_problems(_stamp(project={"commit": "p1", "dirty": True}), "e1", "p1"),
             "outside the .blend": A.prebuilt_problems(_stamp(external=["/home/x/tex.jpg"]), "e1", "p1"),
             "not built": A.prebuilt_problems(_stamp(built=["crane"]), "e1", "p1", ["room"]),
             "asks for every asset": A.prebuilt_problems(_stamp(only=["room"], built=["room"]), "e1", "p1")}
    for frag, probs in cases.items():
        assert any(frag in p for p in probs), (frag, probs)


def test_prebuilt_plan_lands_where_the_job_reads(tmp_path, monkeypatch):
    """cloud.py puts the build at runs/<run>/out/<manifest out>/assets: the machine pulls runs/<run>/out to its
    output root and job.py --assets reads <out root>/<out>/assets."""
    import assets as A
    import cloud
    for f in A.PREBUILT_FILES:
        (tmp_path / f).write_text("{}")
    (tmp_path / "BUILD.json").write_text(json.dumps(_stamp()))
    parts, files = cloud.prebuilt_plan({"name": "loop_room"}, str(tmp_path), "e1", "p1", ["--only", "crane,room"])
    assert parts == ["out", "loop_room", "assets"] and len(files) == len(A.PREBUILT_FILES)
    src = open(os.path.join(REPO, "scripts", "job.py")).read()
    assert 'aout = os.path.join(out, "assets")' in src and 'm.get("out", os.path.join("out", m.get("name", "job")))' in src
    import pytest
    with pytest.raises(SystemExit):
        cloud.prebuilt_plan({"name": "x"}, str(tmp_path), "e2", "p1", [])            # other commit: refused
    with pytest.raises(SystemExit):
        cloud.prebuilt_plan({"name": "x", "out": "/abs"}, str(tmp_path), "e1", "p1", [])


def test_job_rechecks_the_prebuilt_on_the_machine(tmp_path):
    """job.py --assets --prebuilt checks the stamp against the machine's checkouts before rendering anything."""
    import job
    def head(d):
        return subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    proj = tmp_path / "proj"
    proj.mkdir()
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / "job.json").write_text("{}")
    subprocess.run(["git", "-C", str(proj), "add", "."], check=True)
    subprocess.run(["git", "-C", str(proj), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
                   check=True)
    aout = tmp_path / "assets"
    aout.mkdir()
    import assets as A
    for f in A.PREBUILT_FILES:
        (aout / f).write_text("{}")
    good = _stamp(engine={"commit": head(REPO), "dirty": False}, project={"commit": head(str(proj)), "dirty": False})
    (aout / "BUILD.json").write_text(json.dumps(good))
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 0
    (aout / "BUILD.json").write_text(json.dumps(dict(good, project={"commit": "old", "dirty": False})))
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 2
    (aout / "BUILD.json").write_text(json.dumps(good))
    os.remove(aout / "assets.blend")
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 2


def test_gpu_utilization_summary():
    from worldkit import gpu
    s = gpu.summarize_utilization(["0, 300", "95, 2100", "100, 2200", "garbage", "40, 1800"])
    assert s == {"mean": 58.8, "busy": 0.5, "peak": 100.0, "mem_peak_mib": 2200.0, "samples": 4}
    assert gpu.summarize_utilization([]) == {}
    with gpu.Utilization() as u:                       # no GPU here: an empty summary, never an error
        pass
    assert isinstance(u.summary, dict)


def test_set_reviews_render_the_delivery_frame():
    """Set reviews render 1080 px wide (9:16) and finely sampled: at 720 px / 64 samples the GPU idled (2026-12-06)."""
    from worldkit import modeling as M
    assert M.SET_REVIEW[0] >= 1080 and M.SET_REVIEW[1] >= 256 and M.REVIEW == (720, 64)
