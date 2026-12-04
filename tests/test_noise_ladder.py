"""The render workers' noise ladder (worldkit/render.py + worldkit.imagestats.noise_ladder) and its REPORT lines:
a frame the denoiser left speckled is rendered again a rung cleaner, later frames keep the rung (2026-12-03 preview:
4-20 % salt-and-pepper on Q B E F J), and a run of clean frames brings a costly rung back down (2026-12-04 final: one
speckled frame kept shot B at 4x samples for 118 frames)."""
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from worldkit import imagestats  # noqa: E402
import gpuplan  # noqa: E402


def _run(values, state, limit=0.5, rungs=3, **kw):
    seq = iter(values)
    renders, applied = [], []
    out = imagestats.noise_ladder(lambda: renders.append(1), lambda: next(seq),
                                  lambda r: applied.append(r) or f"rung {r}", state, limit, rungs, log=lambda m: None,
                                  **kw)
    return out, len(renders), applied


def test_a_clean_frame_renders_once():
    st = {"rung": 0}
    out, n, applied = _run([0.1], st)
    assert n == 1 and not applied and out == {"speckle": 0.1, "speckle_first": 0.1, "noise_rung": 0,
                                              "noise_climbs": 0, "noise_ladder": 2}


def test_a_speckled_frame_climbs_until_clean_and_the_rung_is_kept():
    st = {"rung": 0}
    out, n, applied = _run([6.0, 2.0, 0.3], st)
    assert n == 3 and applied == [1, 2] and out["speckle"] == 0.3 and out["speckle_first"] == 6.0
    assert st["rung"] == 2 and out["noise_climbs"] == 2
    out2, n2, applied2 = _run([0.2], st)                       # the next frame starts at rung 2
    assert n2 == 1 and not applied2 and out2["noise_rung"] == 2


def test_the_ladder_stops_at_the_last_rung():
    st = {"rung": 0}
    out, n, applied = _run([8.0, 7.0, 6.0, 5.0], st, rungs=3)
    assert n == 4 and applied == [1, 2, 3] and out["speckle"] == 5.0


def test_a_costly_rung_steps_down_after_clean_frames():
    st = {"rung": 0}
    _run([3.0, 2.0, 0.3], st)                                   # climbs to rung 2 (samples)
    for _ in range(3):
        out, n, applied = _run([0.2], st)
        assert n == 1 and not applied and st["rung"] == 2       # clean, not yet enough of them
    out, n, applied = _run([0.2], st)                           # the 4th clean frame
    assert out["noise_rung"] == 2 and applied == [1] and st["rung"] == 1   # the next frame starts at rung 1
    out, n, applied = _run([0.1], st)
    assert n == 1 and out["noise_rung"] == 1 and st["rung"] == 1          # rung 1 (despeckle, ~free) stays


def test_a_step_down_that_does_not_hold_waits_twice_as_long():
    st = {"rung": 0}
    _run([3.0, 2.0, 0.3], st)
    for _ in range(4):
        _run([0.2], st)
    assert st["rung"] == 1
    out, n, applied = _run([0.9, 0.3], st)                      # rung 1 is not enough: back to 2
    assert applied == [2] and st["rung"] == 2 and st["need"] == 8
    for _ in range(7):
        _run([0.2], st)
    assert st["rung"] == 2
    _run([0.2], st)
    assert st["rung"] == 1


def test_the_cap_holds_the_ladder_at_despeckle():
    st = {"rung": 0}
    out, n, applied = _run([6.0, 2.0], st, rungs=1)             # a guide: rung 1 only, no extra samples
    assert applied == [1] and n == 2 and out["noise_rung"] == 1 and out["speckle"] == 2.0


def test_an_unreadable_frame_is_not_retried():
    out, n, applied = _run([None], {"rung": 0})
    assert out == {} and n == 1 and not applied


def test_report_lines_version_2():
    recs = [{"frame": 1, "speckle": 0.2, "speckle_first": 5.0, "noise_rung": 1, "noise_climbs": 1, "noise_ladder": 2},
            {"frame": 2, "speckle": 0.2, "speckle_first": 0.2, "noise_rung": 1, "noise_climbs": 0, "noise_ladder": 2},
            {"frame": 3, "speckle": 0.1, "speckle_first": 0.1, "noise_rung": 0, "noise_climbs": 0, "noise_ladder": 2}]
    L = "\n".join(gpuplan.noise_lines(recs, limit=0.5))
    assert "1 frame(s) rendered again, up to rung 1 (1 despeckle" in L and "rung 0: 1, rung 1: 2" in L


def test_report_lines():
    recs = [{"frame": 1, "speckle": 0.2, "speckle_first": 5.0, "noise_rung": 2},
            {"frame": 2, "speckle": 0.9, "speckle_first": 0.9, "noise_rung": 3}]
    L = "\n".join(gpuplan.noise_lines(recs, limit=0.5))
    assert "rendered again, up to rung 3" in L and "still speckled" in L and "frames 2" in L
    assert gpuplan.noise_lines([{"frame": 1}]) == []


def test_speckle_measure_sees_salt():
    r = np.random.default_rng(0)
    img = np.full((200, 120, 3), 120.0)
    m = r.random((200, 120)) < 0.05
    img[m] = 250.0
    b, d = imagestats.speckle(img)
    assert 4.0 < b < 6.0 and d < 0.1                           # a normal pixel ringed by salt reads dark
