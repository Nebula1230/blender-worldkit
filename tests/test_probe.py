"""Measure before paying for a final (2026-12-04: a final estimated at ~5 h / $2 ran 7.9 h for 395 of 1080 frames:
the noise ladder took shots B and C to 2-4x the samples, 2-7 min a frame). job.py --probe renders 2 frames from the
middle of each shot at final quality, one render at a time, no side tasks, no "after"; scripts/costplan.py turns the
frame records into the hours and dollars the final still needs."""
import json
import os
import stat
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import costplan  # noqa: E402
import job  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("WORLDKIT_", "WK_")):
            monkeypatch.delenv(k, raising=False)


def probe_frames(fs, fe, every):
    fn = subprocess.run(["sed", "-n", "/^probe_frames()/,/^}/p", os.path.join(REPO, "scripts", "render_scene.sh")],
                        capture_output=True, text=True, check=True).stdout
    return subprocess.run(["bash", "-c", fn + f"\nprobe_frames {fs} {fe} {every}"], capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.mark.parametrize("fs, fe, every, want", [
    (780, 1109, 2, "944,946"),         # shot D of the pyramid: the middle, on the final's grid
    (0, 119, 2, "58,60"),
    (10, 12, 2, "10,12"),
    (0, 1, 1, "0,1"),
    (5, 5, 2, "5"),                    # a one-frame shot: that frame only
    (0, 2, 2, "0,2"),
])
def test_probe_frames_are_the_middle_of_the_shot_on_the_final_grid(fs, fe, every, want):
    assert probe_frames(fs, fe, every) == want
    for f in want.split(","):
        assert (int(f) - fs) % every == 0 and fs <= int(f) <= fe


def _shot_dir(root, sid, recs, frames_on_disk=(), peak_mb=None, status_mb=None):
    d = root / sid
    (d / "queue").mkdir(parents=True)
    (d / "frames").mkdir()
    (d / "scene.json").write_text(json.dumps({"frame_start": 0, "frame_end": 20,
                                              "pattern": str(d / "frames" / "f_####")}))
    (d / "queue" / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for f in frames_on_disk:
        (d / "frames" / f"f_{f:04d}.png").write_bytes(b"png")
    if peak_mb:
        (d / "workers.json").write_text(json.dumps({"peak_mb": peak_mb}))
    if status_mb:
        (d / "queue" / "status.json").write_text(json.dumps({"peak_mb": status_mb}))
    return d


def test_costplan_uses_the_steady_frames_at_the_rung_the_shot_settled_on(tmp_path):
    _shot_dir(tmp_path, "B", [
        {"frame": 0, "first": True, "total_s": 300, "noise_rung": 2},      # load + ladder passes: not the cost
        {"frame": 2, "first": False, "total_s": 40, "noise_rung": 2},
        {"frame": 4, "first": False, "total_s": 120, "noise_rung": 3},     # the rung it settled on
        {"frame": 6, "first": False, "total_s": 130, "noise_rung": 3},
    ], peak_mb=17000)
    m = {"shots": [{"id": "B", "frames": "0-20"}]}
    p = costplan.plan(m, [str(tmp_path)], every=2, price=0.5)
    r = p["rows"][0]
    assert (r["want"], r["done"], r["left"]) == (11, 4, 7)
    assert r["sec"] == 125 and r["rung"] == 3 and r["vram_mb"] == 17000
    assert r["hours"] == round(7 * 125 / 3600, 2) and p["cost"] == round(7 * 125 / 3600 * 0.5, 2)


def test_costplan_first_frame_only_is_an_upper_bound_and_unmeasured_shots_are_named(tmp_path):
    _shot_dir(tmp_path, "D", [{"frame": 10, "first": True, "total_s": 90, "noise_rung": 1}], status_mb=9000)
    m = {"shots": [{"id": "D", "frames": "0-20"}, {"id": "E", "frames": "0-9"}]}
    p = costplan.plan(m, [str(tmp_path)], every=2)
    d, e = p["rows"]
    assert d["sec"] == 90 and "upper bound" in d["basis"] and d["vram_mb"] == 9000   # a shot still rendering
    assert e["sec"] is None and e["left"] == 5 and p["unknown"] == ["E"]
    text = costplan.markdown(p)
    assert "not measured yet (not counted): E" in text and "$" not in text.split("**")[1]   # no price: no dollars


def test_costplan_adds_up_the_runs_and_the_frames_on_disk(tmp_path):
    night, probe = tmp_path / "night", tmp_path / "probe"
    _shot_dir(night, "C", [{"frame": f, "first": f == 0, "total_s": 400, "noise_rung": 1} for f in (0, 2, 4)])
    _shot_dir(probe, "C", [], frames_on_disk=(6, 8))
    p = costplan.plan({"shots": [{"id": "C", "frames": "0-20"}]}, [str(night), str(probe)], every=2)
    assert p["rows"][0]["done"] == 5 and p["rows"][0]["left"] == 6 and p["rows"][0]["sec"] == 400


def test_costplan_times_the_frames_left_with_the_newest_run(tmp_path):
    """2026-12-04: C rendered 50 frames at gpu_final (418 s each), then a guide probe measured 30 s: the frames left
    are guide frames, so they cost 30 s, and the night's frames still count as done."""
    night, probe = tmp_path / "night", tmp_path / "probe"
    _shot_dir(night, "C", [{"frame": f, "first": f == 0, "total_s": 418, "noise_rung": 1} for f in (0, 2, 4)])
    _shot_dir(probe, "C", [{"frame": 10, "first": True, "total_s": 55, "noise_rung": 0},
                           {"frame": 12, "first": False, "total_s": 30, "noise_rung": 0}])
    r = costplan.plan({"shots": [{"id": "C", "frames": "0-20"}]}, [str(night), str(probe)], every=2)["rows"][0]
    assert (r["done"], r["left"], r["sec"]) == (5, 6, 30)


FAKE_RENDER = r"""#!/usr/bin/env bash
# stands in for render_scene.sh: records its arguments, "renders" the probe's frames
OUT=""; PROBE=0; BUILD=0
for ((i=1; i<=$#; i++)); do
  a="${!i}"; n=$((i+1))
  [[ "$a" == --out ]] && OUT="${!n}"
  [[ "$a" == --probe ]] && PROBE=1
  [[ "$a" == --build-only ]] && BUILD=1
done
mkdir -p "$OUT/queue" "$OUT/frames"
echo "$*" >> "$OUT/args.txt"
echo '{"frame_start": 0, "frame_end": 20, "pattern": "'"$OUT"'/frames/f_####"}' > "$OUT/scene.json"
[[ $BUILD == 1 ]] && exit 0
if [[ $PROBE == 1 ]]; then
  echo '{"frame": 10, "first": true, "total_s": 90, "noise_rung": 1}' >> "$OUT/queue/frames.jsonl"
  echo '{"frame": 12, "first": false, "total_s": 36, "noise_rung": 1}' >> "$OUT/queue/frames.jsonl"
  echo png > "$OUT/frames/f_0010.png"; echo png > "$OUT/frames/f_0012.png"
fi
echo '{"peak_mb": 12000}' > "$OUT/workers.json"
"""


def test_job_probe_measures_alone_and_writes_the_cost(tmp_path, monkeypatch):
    repo = tmp_path / "engine"
    (repo / "scripts").mkdir(parents=True)
    fake = repo / "scripts" / "render_scene.sh"
    fake.write_text(FAKE_RENDER)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "scene.py").write_text("")
    out = tmp_path / "out"
    man = proj / "job.json"
    man.write_text(json.dumps({
        "name": "t", "out": str(out), "quality": {"final": "gpu_final"},
        "shots": [{"id": "A", "scene": "scene.py", "frames": "0-20"}, {"id": "B", "scene": "scene.py", "frames": "0-20"}],
        "gpu_tasks": [{"id": "side", "cmd": f"touch {tmp_path}/TASK_RAN", "vram_gb": 1}],
        "after": f"touch {tmp_path}/AFTER_RAN"}))
    monkeypatch.setattr(job, "REPO", str(repo))
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    monkeypatch.setenv("WK_PRICE", "0.5")
    monkeypatch.setattr(sys, "argv", ["job.py", str(man), "--probe", "--every", "2"])
    with pytest.raises(SystemExit) as ex:
        job.main()
    assert ex.value.code == 0
    for sid in "AB":
        render = [ln for ln in (out / "final" / sid / "args.txt").read_text().splitlines() if "--build-only" not in ln]
        assert len(render) == 1 and "--probe" in render[0] and "--jobs 1" in render[0] and "--every 2" in render[0]
    assert not (tmp_path / "TASK_RAN").exists() and not (tmp_path / "AFTER_RAN").exists()
    probe = (out / "final" / "PROBE.md").read_text()
    assert "| A | 11 | 2 | 9 | 36 | 1 | 11.7 GB |" in probe and "$0.09 at $0.5/h" in probe
    assert "Cost of the final render" in (out / "final" / "JOB_REPORT.md").read_text()


def test_probe_is_a_final(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["job.py", str(tmp_path / "none.json"), "--probe", "--look"])
    with pytest.raises(SystemExit) as ex:
        job.main()
    assert "--probe works on the final" in str(ex.value.code)


def _job(tmp_path, monkeypatch, *flags):
    """job.py in-process on a stand-in render_scene.sh; returns (exit code, out dir)."""
    repo = tmp_path / "engine"
    (repo / "scripts").mkdir(parents=True)
    fake = repo / "scripts" / "render_scene.sh"
    fake.write_text(FAKE_RENDER)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "scene.py").write_text("")
    out = tmp_path / "out"
    man = proj / "job.json"
    man.write_text(json.dumps({
        "name": "t", "out": str(out), "quality": {"final": "gpu_final"},
        "shots": [{"id": "A", "scene": "scene.py", "frames": "0-20"}],
        "after": f"touch {tmp_path}/AFTER_RAN"}))
    monkeypatch.setattr(job, "REPO", str(repo))
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    monkeypatch.setattr(sys, "argv", ["job.py", str(man), *flags])
    with pytest.raises(SystemExit) as ex:
        job.main()
    return ex.value.code, out


def test_no_after_renders_without_the_after_step(tmp_path, monkeypatch):
    """The render run on the render image: the realism pass ("after") runs later on the ai image."""
    code, out = _job(tmp_path, monkeypatch, "--no-after")
    assert code == 0 and (out / "final" / "A" / "args.txt").exists() and not (tmp_path / "AFTER_RAN").exists()


def test_after_only_runs_the_after_step_and_renders_nothing(tmp_path, monkeypatch):
    """The realism run: frames come from earlier runs (cloud.py launch --seed); a build would drop them."""
    code, out = _job(tmp_path, monkeypatch, "--after-only")
    assert code == 0 and (tmp_path / "AFTER_RAN").exists() and not (out / "final" / "A").exists()


@pytest.mark.parametrize("flags", [("--after-only", "--no-after"), ("--after-only", "--probe"),
                                   ("--after-only", "--look")])
def test_after_only_conflicts(tmp_path, monkeypatch, flags):
    code, _ = _job(tmp_path, monkeypatch, *flags)
    assert "--after-only" in str(code)


def test_after_only_passes_the_shots_chosen(tmp_path, monkeypatch):
    """The realism pass starts on the finished shots while others still render: {only} in "after" = --only's shots."""
    repo = tmp_path / "engine"
    (repo / "scripts").mkdir(parents=True)
    proj = tmp_path / "proj"
    proj.mkdir()
    man = proj / "job.json"
    man.write_text(json.dumps({
        "name": "t", "out": str(tmp_path / "out"), "quality": {"final": "gpu_final"},
        "shots": [{"id": s, "scene": "scene.py", "frames": "0-20"} for s in "ABC"],
        "after": f"echo 'shots={{only}}' > {tmp_path}/AFTER"}))
    monkeypatch.setattr(job, "REPO", str(repo))
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    for flags, want in ((["--only", "C,A"], "shots=A,C"), ([], "shots=")):
        monkeypatch.setattr(sys, "argv", ["job.py", str(man), "--after-only", *flags])
        with pytest.raises(SystemExit) as ex:
            job.main()
        assert ex.value.code == 0 and (tmp_path / "AFTER").read_text().strip() == want


def test_after_option_replaces_the_manifests_after_step(tmp_path, monkeypatch):
    """2026-12-04: the upscale bench ran the manifest's whole after chain (realism first: 1.2 h and a 33 GB model
    download for frames already made); --after runs this command instead, with the same placeholders."""
    repo = tmp_path / "engine"
    (repo / "scripts").mkdir(parents=True)
    proj = tmp_path / "proj"
    proj.mkdir()
    man = proj / "job.json"
    man.write_text(json.dumps({
        "name": "t", "out": str(tmp_path / "out"), "quality": {"final": "gpu_final"},
        "shots": [{"id": s, "scene": "scene.py", "frames": "0-20"} for s in "AB"],
        "after": f"echo manifest > {tmp_path}/AFTER"}))
    monkeypatch.setattr(job, "REPO", str(repo))
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    monkeypatch.setattr(sys, "argv", ["job.py", str(man), "--after-only", "--only", "B",
                                      "--after", f"echo 'mine {{only}}' > {tmp_path}/AFTER"])
    with pytest.raises(SystemExit) as ex:
        job.main()
    assert ex.value.code == 0 and (tmp_path / "AFTER").read_text().strip() == "mine B"


def test_side_tasks_skip_when_their_outputs_exist(tmp_path):
    """2026-12-04: the 3D-model task ran on both realism machines of the same video."""
    (tmp_path / "photos").mkdir()
    for n in ("jar", "bowl"):
        (tmp_path / "photos" / f"{n}.jpg").write_bytes(b"jpg")
    each = {"creates": {"for_each": "photos/*.jpg", "path": "models/{stem}/model.glb"}}
    assert not job.task_outputs_ready(each, str(tmp_path))
    (tmp_path / "models" / "jar").mkdir(parents=True)
    (tmp_path / "models" / "jar" / "model.glb").write_bytes(b"glb")
    assert not job.task_outputs_ready(each, str(tmp_path))                     # one model of two
    (tmp_path / "models" / "bowl").mkdir()
    (tmp_path / "models" / "bowl" / "model.glb").write_bytes(b"glb")
    assert job.task_outputs_ready(each, str(tmp_path))
    assert job.task_outputs_ready({"creates": ["models/*/model.glb"]}, str(tmp_path))
    assert not job.task_outputs_ready({"creates": "none/*.glb"}, str(tmp_path))
    assert not job.task_outputs_ready({}, str(tmp_path))                        # no "creates": it runs
    (tmp_path / "models" / "bowl" / "model.glb").write_bytes(b"")
    assert not job.task_outputs_ready(each, str(tmp_path))                     # an empty file is not an output


def test_after_only_and_skip_task_start_no_side_task(tmp_path, monkeypatch):
    code, _ = _job_tasks(tmp_path, monkeypatch)
    assert code == 0 and (tmp_path / "TASK_RAN").exists()                    # a plain final runs it
    code, _ = _job_tasks(tmp_path, monkeypatch, "--after-only")
    assert code == 0 and not (tmp_path / "TASK_RAN").exists() and (tmp_path / "AFTER_RAN").exists()
    code, _ = _job_tasks(tmp_path, monkeypatch, "--skip-task", "side")
    assert code == 0 and not (tmp_path / "TASK_RAN").exists()


def _job_tasks(tmp_path, monkeypatch, *flags):
    for f in ("TASK_RAN", "AFTER_RAN"):
        (tmp_path / f).unlink(missing_ok=True)
    repo = tmp_path / "engine"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    fake = repo / "scripts" / "render_scene.sh"
    fake.write_text(FAKE_RENDER)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    (proj / "scene.py").write_text("")
    man = proj / "job.json"
    man.write_text(json.dumps({
        "name": "t", "out": str(tmp_path / "out"), "quality": {"final": "gpu_final"},
        "shots": [{"id": "A", "scene": "scene.py", "frames": "0-20"}],
        "gpu_tasks": [{"id": "side", "cmd": f"touch {tmp_path}/TASK_RAN", "vram_gb": 1}],
        "after": f"touch {tmp_path}/AFTER_RAN"}))
    monkeypatch.setattr(job, "REPO", str(repo))
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    monkeypatch.setattr(sys, "argv", ["job.py", str(man), *flags])
    with pytest.raises(SystemExit) as ex:
        job.main()
    return ex.value.code, tmp_path / "out"


def test_final_quality_follows_the_realism_pass():
    """2026-12-04: the night final rendered gpu_final (1080, 4k, 256-512 spp) frames the realism pass redraws at 720."""
    m = {"quality": {"final": "gpu_guide"}, "after": "python3 {repo}/post/realism.py auto {out}"}
    shots = [{"id": "A", "quality": {"final": "gpu_max"}}, {"id": "B"}]
    assert job.realism_quality_errors(m, shots, "final") == ["A: gpu_max"]
    assert job.realism_quality_errors(m, shots, "final", "gpu_guide") == []         # --quality wins
    assert job.realism_quality_errors(m, shots, "preview") == []
    assert job.realism_quality_errors(dict(m, final_without_realism=True), shots, "final") == []
    assert job.realism_quality_errors({"after": "reelpost.py"}, shots, "final") == []  # no realism: any quality
    assert job.realism_quality_errors({"after": m["after"]}, [{"id": "C"}], "final") == ["C: gpu_final"]


def test_job_refuses_a_heavy_final_before_realism(tmp_path, monkeypatch):
    code, out = _job(tmp_path, monkeypatch)                          # _job's manifest: gpu_final, after = touch
    assert code == 0
    man = tmp_path / "proj" / "job.json"
    m = json.loads(man.read_text())
    m["after"] = "python3 {repo}/post/realism.py auto {out}"
    man.write_text(json.dumps(m))
    monkeypatch.setattr(sys, "argv", ["job.py", str(man)])
    with pytest.raises(SystemExit) as ex:
        job.main()
    assert "A: gpu_final" in str(ex.value.code) and "gpu_guide" in str(ex.value.code)
