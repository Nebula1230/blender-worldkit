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
