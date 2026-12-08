"""cloud.py launch ranks render machines on the run's measured work (costplan.measured_work, cloud.offer_hours).
2026-12-07: a 70 s final was rented on one RTX 4080 that fits one render, with the cost estimated for "1 h"; it would
have taken 18 h. The same job then ran 1.5 h on 4 x RTX 4090 (2 renders per card)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import cloud as C  # noqa: E402
import costplan  # noqa: E402

CARD = "NVIDIA GeForce RTX 4090"
GPU_4080 = {"id": 1, "gpu_name": "RTX 4080", "gpu_ram": 16376, "num_gpus": 1, "cpu_cores_effective": 16,
            "cpu_ram": 64000, "dph_total": 0.2}
GPU_4X4090 = {"id": 2, "gpu_name": "RTX 4090", "gpu_ram": 24564, "num_gpus": 4, "cpu_cores_effective": 64,
              "cpu_ram": 256000, "dph_total": 1.6}
GPU_3060 = {"id": 3, "gpu_name": "RTX 4060 Ti", "gpu_ram": 8192, "num_gpus": 1, "cpu_cores_effective": 16,
            "cpu_ram": 64000, "dph_total": 0.05}


def _shot(final, sid="A", frames=1680, trace=12.75, total=25.73, need=9048):
    sd = final / sid
    (sd / "queue").mkdir(parents=True)
    meta = {"frame_start": 0, "frame_end": frames - 1, "quality": "gpu_fast", "res": [1080, 1920],
            "vram_measured_mb": need, "vram_measured": {"gpu": CARD}}
    (sd / "scene.json").write_text(json.dumps(meta))
    recs = [{"frame": 0, "first": True, "total_s": 18.0, "trace_s": 11.6}] + \
        [{"frame": f, "total_s": total, "trace_s": trace} for f in range(1, 9)]
    (sd / "queue" / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def _job(tmp_path, shots=("A",)):
    m = {"name": "loop", "shots": [{"id": s} for s in shots]}
    (tmp_path / "job.json").write_text(json.dumps(m))
    return m


def test_measured_work_reads_the_phases_memory_and_card(tmp_path):
    final = tmp_path / "out" / "loop" / "final"
    _shot(final)
    w = costplan.measured_work(_job(tmp_path), [str(final)])
    assert w["frames"] == 1680                                    # a new run renders every wanted frame
    assert w["gpu_s"] == pytest.approx(1680 * 12.75)              # steady frames only (the first one dropped)
    assert w["cpu_s"] == pytest.approx(1680 * (25.73 - 12.75))
    assert w["need_mb"] == 9048 and w["card"] == CARD and w["quality"] == "gpu_fast"
    half = costplan.measured_work(_job(tmp_path), [str(final)], every=2)
    assert half["frames"] == 840
    assert costplan.measured_work(_job(tmp_path, ("B",)), [str(final)]) is None    # nothing measured


def test_unmeasured_shots_count_at_the_mean(tmp_path):
    final = tmp_path / "out" / "loop" / "final"
    _shot(final, "A", frames=100)
    (final / "B").mkdir()
    (final / "B" / "scene.json").write_text(json.dumps({"frame_start": 0, "frame_end": 99}))
    w = costplan.measured_work(_job(tmp_path, ("A", "B")), [str(final)])
    assert w["frames"] == 200 and w["unknown"] == ["B"] and w["measured"] == ["A"]
    assert w["gpu_s"] == pytest.approx(200 * 12.75)
    assert costplan.measured_work(_job(tmp_path, ("A", "B")), [str(final)], only={"B"}) is None


def test_offer_hours_fit_renders_per_card_and_split_over_cards():
    w = {"frames": 1680, "gpu_s": 1680 * 12.75, "cpu_s": 1680 * 12.98, "need_mb": 9048, "card": CARD}
    h, k = C.offer_hours(w, GPU_4X4090)
    assert k == 2 and h == pytest.approx(1680 * 12.87 / 4 / 3600, rel=0.01)      # ~1.5 h, measured 1.5 h
    h1, k1 = C.offer_hours(w, GPU_4080)
    assert k1 == 1 and h1 == pytest.approx(1680 * (12.75 / 0.7 + 12.98) / 3600, rel=0.01)   # ~14.6 h
    assert C.offer_hours(w, GPU_3060) == (None, 0)                               # 8 GB: one render does not fit
    nomem = dict(w, need_mb=None)
    assert C.offer_hours(nomem, GPU_3060)[0] is not None                         # unknown memory: not filtered


def test_measured_offers_rank_the_whole_run_and_drop_what_cannot_finish(capsys):
    w = {"frames": 1680, "gpu_s": 1680 * 12.75, "cpu_s": 1680 * 12.98, "need_mb": 9048, "card": CARD,
         "quality": "gpu_fast", "unknown": []}
    keep, speed, hours = C.measured_offers(w, [GPU_4080, GPU_4X4090, GPU_3060], max_hours=24)
    assert [o["id"] for o in keep] == [1, 2] and hours == 1.0                    # the 4060 Ti cannot hold a render
    best = C.rank(keep, hours, 0, 0, 0, speed=speed)[0]
    assert best["id"] == 2                       # $1.6/h x 1.5 h < $0.2/h x 14.6 h: the dear machine is cheaper
    keep, _s, _h = C.measured_offers(w, [GPU_4080, GPU_4X4090], max_hours=12)
    assert [o["id"] for o in keep] == [2]                                        # 14.6 h > 80 % of 12 h
    with pytest.raises(SystemExit):
        C.measured_offers(w, [GPU_4080], max_hours=4)
    with pytest.raises(SystemExit):
        C.measured_offers(w, [GPU_3060], max_hours=24)
    assert "measured work: 1680 frames" in capsys.readouterr().out


def test_launch_work_reads_the_job_args_and_the_local_outputs(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLDKIT_OUT_ROOT", raising=False)
    _shot(tmp_path / "out" / "loop" / "final")
    m = _job(tmp_path)
    job = str(tmp_path / "job.json")
    w = C.launch_work(m, job, "final", ["--final", "--pack", "--every", "2", "--quality", "gpu_final"])
    assert w["frames"] == 840 and "gpu_fast" in w["warning"] and "gpu_final" in w["warning"]
    assert "warning" not in C.launch_work(m, job, "final", ["--quality", "gpu_fast"])
    assert C.launch_work(m, job, "preview", []) is None                         # previews measured on their own
    assert C.launch_work(m, job, "probe", []) is None and C.launch_work(m, job, "assets", []) is None


def test_launch_uses_the_measured_work():
    src = open(os.path.join(ROOT, "scripts", "cloud.py")).read()
    body = src[src.index("def cmd_launch(a):"):src.index("def launch_docker(")]
    assert "launch_work(m, job_local, mode, job_args)" in body and "measured_offers(measured, offers" in body
    assert "== this run: ~" in body
