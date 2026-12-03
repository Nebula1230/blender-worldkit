"""worldkit.lightmodel on a synthetic pyramid: a sun that lights both visible faces alike reads flat; best_azimuth
finds a lit face and a shaded one (2026-12-03: shot H's casing, one flat grey-white plane)."""
import math
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from worldkit import lightmodel as LM  # noqa: E402


def pyramid(half=115.0, height=146.6):
    """Four faces of a square pyramid (normals out), areas, centres."""
    slope = math.atan2(height, half)
    out = []
    for az in (0.0, 90.0, 180.0, 270.0):                   # face normals' horizontal direction (sky convention)
        a = math.radians(az)
        n = np.array([math.sin(a) * math.sin(slope), math.cos(a) * math.sin(slope), math.cos(slope)])
        c = np.array([math.sin(a) * half / 3, math.cos(a) * half / 3, height / 3])
        out.append((n, 2 * half * math.hypot(half, height) / 2, c))
    return LM.groups_from([g[0] for g in out], [g[1] for g in out], [g[2] for g in out])


EYES = [np.array([300.0 + 10 * k, -300.0 + 5 * k, 40.0]) for k in range(10)]   # south-east, sees the S and E faces


def test_groups_cluster_by_direction():
    g = LM.groups_from([(0, 0, 1), (0, 0.01, 1), (1, 0, 0)], [1.0, 2.0, 5.0], [(0, 0, 0)] * 3)
    assert len(g) == 2 and abs(g[0][1] - 5.0) < 1e-9 and abs(g[1][1] - 3.0) < 1e-9


def test_a_sun_between_the_two_visible_faces_is_flat():
    rep = LM.contrast(pyramid(), EYES, 135.0, 40.0)        # sun right on the edge between the S and E faces
    assert rep["ratio"] < LM.FLAT and rep["share2"] > 0.15


def test_best_azimuth_models_the_subject():
    g = pyramid()
    az = LM.best_azimuth(g, EYES, 40.0, current=135.0)
    rep = LM.contrast(g, EYES, az, 40.0)
    assert LM.WANT[0] <= rep["ratio"] <= LM.WANT[1] + 0.3
    assert rep["main"] >= LM.MIN_MAIN                       # the most visible face is lit, not in shade


def test_sun_direction_matches_worldkit_sky():
    d = LM.sun_dir(90.0, 0.0)
    assert abs(d[0] - 1.0) < 1e-9 and abs(d[1]) < 1e-9     # az 90 = +X, as worldkit.sky's sun lamp


def test_nothing_seen_is_none():
    assert LM.contrast(pyramid(), [np.array([0.0, 0.0, -1000.0])], 90.0, 40.0) is None
