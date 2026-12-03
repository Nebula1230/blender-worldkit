"""scripts/job.py scheduling rules found on the 2026-12-03 preview (8 cores, 29 GB, one L4): builds sized by their
measured RAM peak (not the render's RAM estimate), and render slots that grow only when a render can use them."""
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import job  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("WORLDKIT_"):
            monkeypatch.delenv(k, raising=False)


def _shot(tmp_path, sid, meta=None):
    out = tmp_path / sid
    out.mkdir()
    if meta is not None:
        (out / "scene.json").write_text(json.dumps(meta))
    return (sid, "gpu_preview", ["render_scene.sh", "x.py", "--out", str(out), "--jobs", "auto"])


def test_build_peak_comes_from_the_measured_build_rss_not_the_render_estimate(tmp_path):
    sid, _, cmd = _shot(tmp_path, "E", {"build_rss_mb": 5188, "ram_estimate_mb": 10024})
    peak = job.build_peak_gb(cmd[cmd.index("--out") + 1])
    assert 6.5 < peak < 7.0                     # 1.25 x 5.07 GB + 0.5, not the 9.8 GB render estimate


def test_build_peak_defaults_to_6_gb_and_follows_the_env(tmp_path, monkeypatch):
    _, _, cmd = _shot(tmp_path, "N")
    out = cmd[cmd.index("--out") + 1]
    assert job.build_peak_gb(out) == 6.0
    monkeypatch.setenv("WORLDKIT_BUILD_RAM_GB", "9")
    assert job.build_peak_gb(out) == 9.0


def test_build_peak_has_a_floor(tmp_path):
    _, _, cmd = _shot(tmp_path, "J", {"build_rss_mb": 300})
    assert job.build_peak_gb(cmd[cmd.index("--out") + 1]) == 2.0


def test_no_render_slot_growth_while_every_queued_shot_is_building(tmp_path):
    cmds = [_shot(tmp_path, "A"), _shot(tmp_path, "B")]
    assert not job.render_work_waiting([0, 1], {"A": object()}, cmds, [])


def test_render_slot_growth_when_a_queued_shot_is_built(tmp_path):
    cmds = [_shot(tmp_path, "A"), _shot(tmp_path, "B", {"frame_start": 0})]
    assert job.render_work_waiting([0, 1], {}, cmds, [])


def test_a_shot_whose_build_still_runs_is_not_ready_even_with_an_old_scene_json(tmp_path):
    cmds = [_shot(tmp_path, "A", {"frame_start": 0})]
    assert not job.render_work_waiting([0], {"A": object()}, cmds, [])


def test_render_slot_growth_when_a_running_shot_has_unclaimed_frames(tmp_path):
    sid, _, cmd = _shot(tmp_path, "C")
    out = cmd[cmd.index("--out") + 1]
    os.makedirs(os.path.join(out, "queue"))
    r = {"out": out, "t": 100.0}
    with open(os.path.join(out, "queue", "status.json"), "w") as fh:
        json.dump({"t": 200.0, "unclaimed": 3, "workers": []}, fh)
    assert job.render_work_waiting([], {}, [], [r])
    with open(os.path.join(out, "queue", "status.json"), "w") as fh:
        json.dump({"t": 200.0, "unclaimed": 0, "workers": []}, fh)
    assert not job.render_work_waiting([], {}, [], [r])
