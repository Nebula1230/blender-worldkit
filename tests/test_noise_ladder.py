"""The render workers' noise ladder (worldkit/render.py + worldkit.imagestats.noise_ladder) and its REPORT lines:
a frame the denoiser left speckled is rendered again a rung cleaner, later frames keep the rung (2026-12-03 preview:
4-20 % salt-and-pepper on Q B E F J)."""
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from worldkit import imagestats  # noqa: E402
import gpuplan  # noqa: E402


def _run(values, state, limit=0.5, rungs=3):
    seq = iter(values)
    renders, applied = [], []
    out = imagestats.noise_ladder(lambda: renders.append(1), lambda: next(seq),
                                  lambda r: applied.append(r) or f"rung {r}", state, limit, rungs, log=lambda m: None)
    return out, len(renders), applied


def test_a_clean_frame_renders_once():
    st = {"rung": 0}
    out, n, applied = _run([0.1], st)
    assert n == 1 and not applied and out == {"speckle": 0.1, "speckle_first": 0.1, "noise_rung": 0}


def test_a_speckled_frame_climbs_until_clean_and_the_rung_is_kept():
    st = {"rung": 0}
    out, n, applied = _run([6.0, 2.0, 0.3], st)
    assert n == 3 and applied == [1, 2] and out["speckle"] == 0.3 and out["speckle_first"] == 6.0
    assert st["rung"] == 2
    out2, n2, applied2 = _run([0.2], st)                       # the next frame starts at rung 2
    assert n2 == 1 and not applied2 and out2["noise_rung"] == 2


def test_the_ladder_stops_at_the_last_rung():
    st = {"rung": 0}
    out, n, applied = _run([8.0, 7.0, 6.0, 5.0], st, rungs=3)
    assert n == 4 and applied == [1, 2, 3] and out["speckle"] == 5.0


def test_an_unreadable_frame_is_not_retried():
    out, n, applied = _run([None], {"rung": 0})
    assert out == {} and n == 1 and not applied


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
