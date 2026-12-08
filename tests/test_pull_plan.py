"""A paid GPU machine downloads only what its run reads (2026-12-08: every run pulled the whole data folder, 9.3 GB,
the project inputs and the whole model cache, an upscale bench of seeded frames included).
worldkit/datadeps.py records what a build reads; cloud.py data_plan / model_plan / seed_files decide the pulls;
cloud_boot.sh pulls them."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "post"))
import cloud as C  # noqa: E402
from worldkit import config, datadeps as D  # noqa: E402


# ------------------------------------------------------------------ what a build reads
def test_units_widen_paths_to_assets_and_keep_listed_folders_whole():
    assert D.unit("library/model/chair_01/v3/chair.glb") == "library/model/chair_01/v3"
    assert D.unit("polyhaven/marble_01/4k/marble_01_diff_4k.jpg") == "polyhaven/marble_01"
    assert D.unit("library/index.json") == "library/index.json"
    got = D.units({"library/model/chair_01/v3/a.glb", "polyhaven/marble_01/1k/x.jpg", "polyhaven/oak/files.json",
                   "library/index.json"}, listed={"library/model/chair_01", "polyhaven"})
    assert got == ["library/index.json", "library/model/chair_01/*/item.json", "library/model/chair_01/v3",
                   "polyhaven"]                                          # polyhaven listed: kept whole


def test_recording_sees_opens_listings_and_existence_probes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "library" / "model" / "chair" / "v1").mkdir(parents=True)
    (data / "library" / "model" / "chair" / "v1" / "item.json").write_text("{}")
    (data / "polyhaven" / "oak").mkdir(parents=True)
    (data / "sfx" / "rain").mkdir(parents=True)
    monkeypatch.setattr(config, "DATA", str(data))
    exists0 = os.path.exists
    D.start()
    try:
        open(data / "library" / "model" / "chair" / "v1" / "item.json").read()
        os.listdir(data / "polyhaven" / "oak")
        assert not os.path.exists(data / "polyhaven" / "missing_asset" / "x.jpg")   # a fallback probe
        os.path.isdir(data / "sfx" / "rain")
        os.path.exists(tmp_path / "elsewhere")                                       # not data: not recorded
    finally:
        rec = D.stop()
    assert os.path.exists is exists0                                                 # unwrapped again
    assert rec["units"] == ["library/model/chair/v1/item.json", "polyhaven/missing_asset", "polyhaven/oak", "sfx/rain"]
    assert rec["missing"] == ["polyhaven/missing_asset/x.jpg"]
    os.path.exists(data / "sfx")                                                     # after stop: nothing recorded
    assert D._state["paths"] == {"library/model/chair/v1/item.json", "polyhaven/missing_asset/x.jpg", "sfx/rain"}


def test_a_partial_machine_stops_a_build_that_reaches_outside_its_plan(tmp_path, monkeypatch):
    plan = tmp_path / "plan"
    plan.write_text("library/model/chair\npolyhaven/oak\n")
    rec = {"missing": ["library/model/chair/v2/item.json"], "listed": ["polyhaven/oak"]}
    assert D.gaps(rec, ["library/model/chair", "polyhaven/oak"]) == []        # missing upstream too: optional
    monkeypatch.setenv("WORLDKIT_DATA_PARTIAL", "1")
    monkeypatch.setenv("WORLDKIT_DATA_PLAN", str(plan))
    D.check_partial(rec)                                                       # inside the plan: goes on
    with pytest.raises(SystemExit) as e:
        D.check_partial({"missing": ["polyhaven/marble/1k/x.jpg"], "listed": ["library/model"]})
    assert e.value.code == 75
    monkeypatch.delenv("WORLDKIT_DATA_PARTIAL")
    D.check_partial({"missing": ["polyhaven/marble/1k/x.jpg"]})                # a full pull: never stops


def test_render_build_records_its_data_and_checks_the_plan():
    src = open(os.path.join(ROOT, "worldkit", "render.py")).read()
    body = src[src.index("def build(scene_path, out, quality, args):"):src.index("def device(")]
    assert body.index("datadeps.start()") < body.index('step("scene"')
    assert body.index("datadeps.check_partial(deps)") < body.index("save_as_mainfile")   # before saving
    assert '"data_inputs": deps["units"]' in body


# ------------------------------------------------------------------ what launch pulls
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _project(tmp_path, monkeypatch, record=True, versions=None):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "scene.py").write_text("x = 1\n")
    m = {"name": "loop", "shots": [{"id": "A", "scene": "scene.py"}]}
    (proj / "job.json").write_text(json.dumps(m))
    sd = proj / "out" / "loop" / "preview" / "A"
    sd.mkdir(parents=True)
    import buildkey
    machine_top = "/workspace/project"                    # a record fetched from the GPU machine
    meta = {"build_inputs": {"files": {f"{machine_top}/scene.py": buildkey.file_hash(str(proj / "scene.py"))},
                             "commits": {machine_top: "abc"}, "env": {"WORLDKIT_ASSET_VERSIONS": versions}}}
    if record:
        meta["data_inputs"] = ["library/model/chair", "polyhaven/oak"]
    (sd / "scene.json").write_text(json.dumps(meta))
    monkeypatch.setattr(C, "repo_state", lambda p: {"top": str(proj)})
    monkeypatch.delenv("WORLDKIT_OUT_ROOT", raising=False)
    return m, str(proj / "job.json"), proj


def test_data_plan_after_steps_and_laptop_builds_pull_nothing(tmp_path, monkeypatch):
    m, job, _ = _project(tmp_path, monkeypatch)
    assert C.data_plan(m, job, "final", ["--final", "--after-only"], {})[:2] == ([], False)
    assert C.data_plan(m, job, "assets", ["--assets", "--prebuilt"], {})[:2] == ([], False)
    assert C.data_plan(m, job, "assets", ["--assets"], {})[:2] == (None, True)       # not recorded there yet


def test_data_plan_uses_a_fresh_local_record_and_refuses_a_stale_one(tmp_path, monkeypatch):
    m, job, proj = _project(tmp_path, monkeypatch)
    plan, inputs, why = C.data_plan(m, job, "final", ["--final"], {})               # final falls back to preview's
    assert plan == ["library/model/chair", "polyhaven/oak"] and inputs and "local builds" in why
    assert C.data_plan(m, job, "final", ["--final"], {"WORLDKIT_ASSET_VERSIONS": "latest"})[0] is None
    (proj / "scene.py").write_text("x = 2\n")                                         # the scene changed since
    plan, _, why = C.data_plan(m, job, "final", ["--final"], {})
    assert plan is None and "scene.py changed" in why


def test_data_plan_without_a_record_pulls_everything(tmp_path, monkeypatch):
    m, job, _ = _project(tmp_path, monkeypatch, record=False)
    plan, inputs, why = C.data_plan(m, job, "preview", ["--preview"], {})
    assert plan is None and inputs and "no data record" in why


def test_model_plan_pulls_only_what_the_after_step_loads(tmp_path):
    import realism
    import upscale
    spec = tmp_path / "reel.json"
    spec.write_text(json.dumps({"name": "x"}))
    job = str(tmp_path / "job.json")
    up = "python3 {repo}/post/upscale.py auto {out} --spec {project}/reel.json --shots A"
    m = {"name": "x", "shots": []}
    files, _ = C.model_plan(m, job, "final", ["--after-only", "--after", up], {"WORLDKIT_UPSCALE_BENCH": "3b,7b"})
    assert files == [upscale.VAE, upscale.MODELS["3b"], upscale.MODELS["7b"]]
    assert C.model_plan(m, job, "final", ["--after", up], {})[0] == []               # the spec does not opt in
    spec.write_text(json.dumps({"upscale": {"model": "7b-sharp"}}))
    assert C.model_plan(m, job, "final", ["--after", up], {})[0] == [upscale.VAE, upscale.MODELS["7b-sharp"]]
    both = dict(m, after="python3 {repo}/post/realism.py auto {out} && " + up)
    files, _ = C.model_plan(both, job, "final", [], {})
    assert files[:2] == [realism.CLIP, realism.VAE] and upscale.VAE in files and len(files) == len(set(files))
    assert C.model_plan(both, job, "preview", [], {})[0] == []                       # the after step is final only
    assert C.model_plan(both, job, "final", ["--no-after"], {})[0] == []
    assert C.model_plan(dict(m, gpu_tasks=[{"id": "t"}]), job, "final", [], {})[0] is None
    assert C.model_plan(dict(m, after="python3 tools/comfy_thing.py"), job, "final", [], {})[0] is None


def test_seed_frames_keep_the_window_and_every_other_file(tmp_path):
    d = tmp_path / "final" / "A"
    (d / "frames").mkdir(parents=True)
    for f in range(0, 10):
        (d / "frames" / f"f_{f:04d}.png").write_text("x")
    (d / "scene.json").write_text("{}")
    files = C.seed_files(str(tmp_path / "final"), "2-4")
    assert files == ["A/frames/f_0002.png", "A/frames/f_0003.png", "A/frames/f_0004.png", "A/scene.json"]
    assert len(C.seed_files(str(tmp_path / "final"))) == 11


def test_upscale_bench_prices_the_whole_shot_from_a_seeded_window(tmp_path):
    import upscale
    (tmp_path / "scene.json").write_text(json.dumps({"frame_start": 0, "frame_end": 1679, "frame_step": 1}))
    assert upscale.film_frames(str(tmp_path), 121) == 1680
    assert upscale.film_frames(str(tmp_path / "nope"), 121) == 121


# ------------------------------------------------------------------ what the machine does with it
def _boot_part(start, end):
    text = open(os.path.join(ROOT, "scripts", "cloud_boot.sh")).read()
    return text[text.index(start):text.index(end, text.index(start)) + len(end)]


def test_boot_writes_the_plans_from_run_json(tmp_path):
    py = _boot_part("import json, re, shlex, sys", "print(\"JOB_ARGS=(")
    py = py[:py.rindex("\n")]
    run = tmp_path / "run.json"
    d = {"engine": {"dir": "e", "branch": "b", "commit": "c"}, "project": {"dir": "p", "branch": "b", "commit": "c"},
         "job": "j.json", "data_prefix": "d", "inputs_prefix": "i", "inputs_root": ".", "max_hours": 2,
         "mode": "final", "job_args": ["--final", "--after-only"], "data": [], "inputs": False,
         "models": ["seedvr2_ema_vae_fp16.safetensors"]}
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert f"DATA_PLAN={run}.data" in out and "INPUTS=''" in out and f"MODELS_PLAN={run}.models" in out
    assert open(f"{run}.data").read() == "" and open(f"{run}.models").read() == "seedvr2_ema_vae_fp16.safetensors\n"
    for k in ("data", "inputs", "models"):
        d.pop(k)
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert "DATA_PLAN=''" in out and "INPUTS=1" in out and "MODELS_PLAN=''" in out     # an older run: everything


def test_boot_pulls_the_plan_and_retries_with_everything_on_a_gap():
    sh = open(os.path.join(ROOT, "scripts", "cloud_boot.sh")).read()
    pull = sh[sh.index("# ---- data and inputs"):sh.index("models_in\n", sh.index("# ---- data and inputs"))]
    assert "--filter-from" in pull and "WORLDKIT_DATA_PARTIAL=1" in pull and 'if [[ -n "$INPUTS" ]]' in pull
    tail = sh[sh.index("run_job()"):]
    assert 'grep -rqs "DATA MISSING"' in tail and tail.index("pull_data_all") < tail.rindex("run_job")
    models = sh[sh.index("models_in() {"):sh.index("models_out() {")]
    assert "MODELS_PLAN" in models and "the run loads no model" in models


def test_a_library_version_is_its_own_unit_and_listing_versions_brings_their_descriptions():
    """2026-12-08: the loop room's 8 room units held 12-14 versions each (6.4 GB) for one approved version each."""
    paths = {"library/model/zone0/v12/scene.blend", "library/model/zone0/v1/item.json",
             "library/model/zone0/v12/item.json"}
    got = D.units(paths, listed=["library/model/zone0"])
    assert got == ["library/model/zone0/*/item.json", "library/model/zone0/v12"]
    assert D.covered("library/model/zone0/v3/item.json", got) and not D.covered("library/model/zone0/v3/a.blend", got)
    assert D.covered("library/model/zone0", got)                          # the listing itself is covered
    assert D.merge(got, ["polyhaven/oak"], ["library/model/zone0/v12"]) == got + ["polyhaven/oak"]   # no re-mapping


def test_probing_a_library_item_folder_brings_its_descriptions_not_its_versions():
    """library._versions checks isdir(item) before listing it: the real loop room build recorded the 8 room folders
    themselves, and the plan pulled every version again."""
    assert D.unit("library/model/zone0") == "library/model/zone0/*/item.json"
    assert D.units({"library/model/zone0", "library/model/zone0/v12/scene.blend"}) == \
        ["library/model/zone0/*/item.json", "library/model/zone0/v12"]


def test_results_leave_the_seeded_files_out(tmp_path, monkeypatch):
    """2026-12-08: the upscale bench packed the 1680 seeded frames (6 GB) with its 3 bench windows."""
    import tarfile
    import results
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "job.json").write_text(json.dumps({"name": "loop", "out": "out/loop", "shots": []}))
    root = tmp_path / "w_out"
    fr = root / "out" / "loop" / "final" / "A" / "frames"
    fr.mkdir(parents=True)
    for f in range(3):
        (fr / f"f_{f:04d}.png").write_text("seed")
    new = root / "out" / "loop" / "final" / "A" / "upscale_bench"
    new.mkdir()
    (new / "compare.png").write_text("new")
    seeded = tmp_path / "seeded.txt"
    seeded.write_text("".join(f"out/loop/final/A/frames/f_{f:04d}.png\n" for f in range(3)))
    monkeypatch.setenv("WORLDKIT_SEEDED", str(seeded))
    arc = results.pack(str(proj / "job.json"), "final", out_root=str(root))
    names = tarfile.open(arc).getnames()
    assert any(n.endswith("upscale_bench/compare.png") for n in names)
    assert not any("frames/f_" in n for n in names)
    monkeypatch.delenv("WORLDKIT_SEEDED")
    arc = results.pack(str(proj / "job.json"), "final", out_root=str(root))
    assert sum("frames/f_" in n for n in tarfile.open(arc).getnames()) == 3          # no seed: everything


def test_seeding_records_what_it_put_there(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_CLOUD_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.delenv("WORLDKIT_OUT_ROOT", raising=False)
    try:
        st = C.Store(C.store_conf())
    except SystemExit:
        pytest.skip("no rclone here")
    proj = tmp_path / "proj"
    final = proj / "out" / "loop" / "final"
    (final / "A" / "frames").mkdir(parents=True)
    for f in range(5):
        (final / "A" / "frames" / f"f_{f:04d}.png").write_text("x")
    (proj / "job.json").write_text("{}")
    C.seed_outputs(st, "up", [str(final)], job_path=str(proj / "job.json"), frames="1-2")
    runs = tmp_path / "store" / "worldkit" / "runs" / "up"
    assert (runs / "seeded.txt").read_text() == \
        "out/loop/final/A/frames/f_0001.png\nout/loop/final/A/frames/f_0002.png\n"
    assert sorted(p.name for p in (runs / "out" / "out" / "loop" / "final" / "A" / "frames").iterdir()) == \
        ["f_0001.png", "f_0002.png"]
