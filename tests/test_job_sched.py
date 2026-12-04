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


def test_run_util_summary_and_lines():
    import gpuplan
    rows = [{"t": 1000.0 + 2 * i, "util": u, "mem": 0, "card": 0} for i, u in enumerate([0] * 70 + [90] * 30)]
    s = gpuplan.run_util_summary(rows)
    assert abs(s["mean"] - 27.0) < 1e-9 and abs(s["idle_share"] - 0.7) < 1e-9 and abs(s["busy_share"] - 0.3) < 1e-9
    L = "\n".join(gpuplan.run_util_lines(rows, target=70))
    assert "under target" in L and "--build-only" in L
    busy = [{"t": 1000.0 + 2 * i, "util": 85.0, "mem": 0, "card": 0} for i in range(50)]
    assert "on target" in "\n".join(gpuplan.run_util_lines(busy, target=70))
    assert gpuplan.run_util_lines([]) == []


def test_builds_start_longest_first(tmp_path):
    cmds = [_shot(tmp_path, "A"), _shot(tmp_path, "B"), _shot(tmp_path, "C"), _shot(tmp_path, "D")]
    shots = [{"id": "A", "weight": "light"}, {"id": "B", "build_min": 18}, {"id": "C", "weight": "heavy"},
             {"id": "D"}]
    # the shortest first (light 4: the GPU starts early), then 18 min, heavy 15, default 7
    assert job.longest_first(cmds, shots) == [0, 1, 2, 3]
    cmds2 = cmds + [_shot(tmp_path, "E")]
    shots2 = shots + [{"id": "E", "build_min": 2}]
    assert job.longest_first(cmds2, shots2) == [4, 1, 2, 3, 0]


def test_a_measured_build_beats_the_labels(tmp_path):
    cmds = [_shot(tmp_path, "A", {"build_steps": {"scene": 2000.0}}), _shot(tmp_path, "B")]
    shots = [{"id": "A", "weight": "light"}, {"id": "B", "weight": "heavy"}]
    assert job.longest_first(cmds, shots) == [0, 1]
    assert job.build_cost_s({}, cmds[1][2][3]) == 420.0


def test_learned_values_reach_the_shot():
    env = job.shot_environment({"id": "B", "noise_rung": 2}, {"X": "1"})
    assert env["WORLDKIT_NOISE_START"] == "2" and env["X"] == "1"
    assert "WORLDKIT_NOISE_START" not in job.shot_environment({"id": "A"}, {"X": "1"})


def test_learned_build_ram_is_used_before_any_build(tmp_path):
    sid, _, cmd = _shot(tmp_path, "N")
    assert job.build_peak_gb(cmd[cmd.index("--out") + 1], {"build_ram_gb": 4.5}) == 4.5


def test_renders_first_build_watchdog():
    pending = ["C", "E"]
    assert job.build_to_stop(pending, low=True, starved=False, now=10.0, last_stop=9.0) == "E"      # RAM floor
    assert job.build_to_stop(pending, low=False, starved=True, now=100.0, last_stop=0.0) == "E"     # render waits
    assert job.build_to_stop(pending, low=False, starved=True, now=30.0, last_stop=0.0) is None     # once a minute
    assert job.build_to_stop(pending, low=False, starved=False, now=100.0, last_stop=0.0) is None
    assert job.build_to_stop([], low=True, starved=True, now=100.0, last_stop=0.0) is None


def test_no_render_slot_growth_while_memory_holds_the_work(tmp_path):
    """2026-12-04: E, F and G built and waiting with "does not fit yet" on a full card; the slot count climbed to 92."""
    cmds = [_shot(tmp_path, "E", {"frame_start": 0}), _shot(tmp_path, "F", {"frame_start": 0})]
    held = {"E": "does not fit yet", "F": "waits for RAM"}
    assert not job.render_work_waiting([0, 1], {}, cmds, [], held)
    assert job.render_work_waiting([0, 1], {}, cmds, [], {"E": "does not fit yet"})      # F fits: a slot helps
    sid, _, cmd = _shot(tmp_path, "C")
    out = cmd[cmd.index("--out") + 1]
    os.makedirs(os.path.join(out, "queue"))
    r = {"out": out, "t": 100.0, "slots": [0], "need": 9000}
    with open(os.path.join(out, "queue", "status.json"), "w") as fh:
        json.dump({"t": 200.0, "unclaimed": 40, "peak_mb": 7000, "workers": [{"card": 0}]}, fh)
    assert not job.render_work_waiting([], {}, [], [r], {}, {0: 3000})        # its render needs 7 GB, 3 GB free
    assert job.render_work_waiting([], {}, [], [r], {}, {0: 8000})
