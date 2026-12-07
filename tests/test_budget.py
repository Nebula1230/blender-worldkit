"""The run's projected cost against its budget, checked on the rented machine (scripts/budget.py). 2026-12-04: a final
ran 7.9 h and $3.49 for frames the realism pass redrew, with nothing said while it ran."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import budget  # noqa: E402

NOW = 1_800_000_000.0

REALISM_LOG = """\
[realism] model choice for 9 chunk(s) on NVIDIA GeForce RTX 4090 (24 GB), budget 6 h:
[realism]    wan21-vace-14b-fp8   offload + lightx2v: ~3.8 h   <- chosen
[realism]    wan21-vace-1.3b      : ~0.6 h
[realism] calibrating NVIDIA GeForce RTX 4090: one chunk of shot D with wan21-vace-14b-fp8
[realism] D chunk 1/1: frames 0-80 (81 at 16 fps) queued as f93a2016
[realism] calibrated: 447 s per chunk, speed 2.013 x H100
[realism] model choice for 9 chunk(s) on NVIDIA GeForce RTX 4090 (24 GB), budget 6 h:
[realism]    wan21-vace-14b-fp8   offload + lightx2v: ~1.1 h   <- chosen
[realism]    wan21-vace-1.3b      : ~0.2 h
[realism] shot D: /workspace/out/out/pyramid/final/D
[realism] D chunk 2/3: frames 73-153 (81 at 16 fps) queued as 09bfb8e1
[realism] D chunk 3/3: frames 146-226 (81 at 16 fps) queued as 1a2b3c4d
"""


def _shot(root, sid, recs, on_disk=()):
    d = root / sid
    (d / "queue").mkdir(parents=True)
    (d / "frames").mkdir()
    (d / "scene.json").write_text(json.dumps({"pattern": str(d / "frames" / "f_####")}))
    (d / "queue" / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for f in on_disk:
        (d / "frames" / f"f_{f:04d}.png").write_bytes(b"png")


def _rec(f, total, t_end, first=False):
    return {"frame": f, "first": first, "total_s": total, "t0": t_end - total, "noise_rung": 0}


def test_render_left_divides_by_the_renders_running_at_once(tmp_path):
    # F: 3 renders at once, 60 s a frame: in the last 20 min 60 frames finished = 3600 s of frame time = 3 at once
    recs = [_rec(f, 60.0, NOW - 1200 + 20 * i) for i, f in enumerate(range(0, 120, 2))]
    _shot(tmp_path, "F", recs)
    m = {"shots": [{"id": "F", "frames": "0-299"}, {"id": "G", "frames": "300-399"}]}
    h, left, unknown = budget.render_left(str(tmp_path), m, every=2, now=NOW)
    assert left == (150 - 60) + 50 and unknown == ["G"]           # G not measured: it takes F's mean
    assert abs(h / ((140 * 60 / 3) / 3600) - 1) < 0.05          # the frame on the window edge is clipped


def test_render_left_counts_frames_on_disk_and_only(tmp_path):
    _shot(tmp_path, "A", [_rec(0, 30.0, NOW - 10, first=True), _rec(2, 30.0, NOW - 5)], on_disk=(4, 6))
    m = {"shots": [{"id": "A", "frames": "0-9"}, {"id": "B", "frames": "10-19"}]}
    h, left, unknown = budget.render_left(str(tmp_path), m, every=2, only={"A"}, now=NOW)
    assert left == 1 and unknown == [] and h > 0                  # 0, 2, 4, 6 done: 8 left


def test_realism_left_reads_the_last_plan_and_the_chunks_sent():
    # the plan after calibration: 9 chunks ~1.1 h; 2 sent since (the 2nd still running): 8 of 9 left
    assert abs(budget.realism_left(REALISM_LOG) - 1.1 * 8 / 9) < 1e-9
    assert budget.realism_left("no realism here") is None
    first = "\n".join(REALISM_LOG.splitlines()[:3])
    assert abs(budget.realism_left(first) - 3.8) < 1e-9          # planned, nothing sent yet


def test_active_hours_skip_a_pause():
    st = {}
    t = NOW
    for _ in range(4):                                            # 4 checks 5 min apart: 15 min
        budget.active_hours(st, t, 300)
        t += 300
    assert abs(st["active_s"] - 900) < 1e-9
    budget.active_hours(st, t + 3 * 3600, 300)                    # a bid machine paused 3 h: one tick, not 3 h
    assert abs(st["active_s"] - 1200) < 1e-9


def test_check_warns_once_at_80_and_at_100(tmp_path):
    recs = [_rec(f, 60.0, NOW - 1200 + 20 * i) for i, f in enumerate(range(0, 120, 2))]
    _shot(tmp_path, "F", recs)
    m = {"shots": [{"id": "F", "frames": "0-299"}]}
    st = {}
    text, warn = budget.check(str(tmp_path), m, 0.5, 5.0, st, now=NOW, every=2)
    assert warn == [] and "of $5 projected" in text
    text, warn = budget.check(str(tmp_path), m, 0.5, 0.5, st, now=NOW + 300, every=2, log_text=REALISM_LOG)
    assert [w.split(":")[0] for w in warn] == ["BUDGET 80 %", "BUDGET 100 %"] and "realism 1.0 h" in text
    assert budget.check(str(tmp_path), m, 0.5, 0.5, st, now=NOW + 600, every=2)[1] == []   # each level once


def test_cli_writes_state_and_mails_the_warning(tmp_path):
    out_root = tmp_path / "out"
    _shot(out_root / "proj" / "final", "F", [_rec(0, 600.0, NOW, first=True)])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"out": "proj", "shots": [{"id": "F", "frames": "0-299"}]}))
    sent = tmp_path / "sent.txt"
    mail = tmp_path / "mail.py"
    mail.write_text(f"import sys\nopen({str(sent)!r}, 'a').write(sys.argv[1] + '\\n' + sys.stdin.read())\n")
    state = tmp_path / "state.json"
    args = ["check", "--out-root", str(out_root), "--mode", "final", "--job", str(job), "--price", "0.5",
            "--budget", "1", "--state", str(state), "--every", "2", "--mail", str(mail), "--run", "r1"]
    assert budget.main(args) == 0
    assert json.load(open(state))["warned"] == ["80", "100"]     # 149 frames x 600 s: far over $1
    txt = sent.read_text()
    assert "[worldkit] BUDGET 80 % r1" in txt and "cloud.py stop r1" in txt
    budget.main(args)
    assert sent.read_text() == txt                               # no second email for the same levels


def test_after_only_runs_count_no_render(tmp_path):
    _shot(tmp_path, "F", [_rec(f, 60.0, NOW - 100) for f in range(0, 300, 2)])
    m = {"shots": [{"id": "F", "frames": "0-299"}]}
    text, _ = budget.check(str(tmp_path), m, 0.5, 5.0, {}, now=NOW, log_text=REALISM_LOG)   # no --every: step 1
    assert "150 frame(s)" in text
    text, _ = budget.check(str(tmp_path), m, 0.5, 5.0, {}, now=NOW, log_text=REALISM_LOG, render=False)
    assert "0 frame(s)" in text and "realism 1.0 h" in text


def test_each_mode_counts_the_frames_it_renders(tmp_path):
    # 2026-12-07: a 3-frame preview (preview_every 560) was projected at all 1680 frames of the final and emailed
    # "BUDGET 80 %: $1.88 of $2" for an $0.08 run
    _shot(tmp_path, "A", [_rec(0, 60.0, NOW - 100, first=True)])
    m = {"preview_every": 560, "look_every": 24, "shots": [{"id": "A", "frames": "0-1679"}]}
    count = {mode: budget.render_left(str(tmp_path), m, now=NOW, mode=mode)[1]
             for mode in ("preview", "look", "final", "probe")}
    assert count == {"preview": 2, "look": 69, "final": 1679, "probe": 2}      # frame 0 is done in each
    assert budget.render_left(str(tmp_path), {"shots": m["shots"]}, now=NOW, mode="preview")[1] == 140 - 1
    assert budget.render_left(str(tmp_path), m, every=840, now=NOW, mode="preview")[1] == 1        # --every wins
    text, warn = budget.check(str(tmp_path), m, 0.33, 2.0, {}, now=NOW, mode="preview")
    assert "2 frame(s)" in text and warn == []


def test_the_asset_stage_counts_no_shot_frames(tmp_path):
    _shot(tmp_path, "A", [])
    m = {"shots": [{"id": "A", "frames": "0-1679"}]}
    text, warn = budget.check(str(tmp_path), m, 0.33, 2.0, {}, now=NOW, mode="assets")
    assert "0 frame(s)" in text and warn == []


def test_the_cli_passes_the_mode(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(budget, "check", lambda *a, **k: (seen.update(k), ("ok", []))[1])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"out": "o", "shots": []}))
    budget.main(["check", "--out-root", str(tmp_path), "--mode", "preview", "--job", str(job), "--price", "0.3",
                 "--budget", "2", "--state", str(tmp_path / "s.json")])
    assert seen["mode"] == "preview"


def test_probe_frames_match_render_scene(tmp_path):
    # the probe's frames are picked by render_scene.sh; the budget counts them with costplan.probe_frames
    import subprocess
    import costplan
    src = open(os.path.join(REPO, "scripts", "render_scene.sh")).read()
    fn = src[src.index("probe_frames() {"):]
    fn = fn[:fn.index("\n}\n") + 3]
    for fs, fe, step in ((0, 1679, 1), (0, 1679, 560), (10, 10, 1), (0, 9, 2), (5, 6, 4), (100, 399, 7), (0, 1, 1)):
        out = subprocess.run(["bash", "-c", fn + f"probe_frames {fs} {fe} {step}"], capture_output=True, text=True,
                             check=True).stdout.strip()
        assert {int(x) for x in out.split(",")} == costplan.probe_frames(fs, fe, step), (fs, fe, step, out)
