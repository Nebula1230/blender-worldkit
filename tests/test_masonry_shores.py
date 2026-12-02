"""Guards for the 2026-12-02 preview audit rows closed in masonry, shores, haul tracks and roofs, pure Python (no
Blender): reeds only on real banks (AQBC-59), a quay with no overhanging rim (AQBC-63), haul roads painted into the
ground (DEFG-21/43; worldqa ground_decal), used gallery roofs (DEFG-42), a wall with no ruler top (DEFG-29),
mastabas laid in courses (HIJ-08)."""
import math
import random

import pytest

from worldkit import camps
from worldkit import shores as SH
from worldkit import terrain as T
from worldkit import worldqa as WQ
from worldkit.kits.egypt_ok import masonry as MS

HARBOUR, CANAL, NILE = (310.0, 450.0, -70.0, 70.0), (450.0, 1600.0, -22.0, 22.0), (1600.0, 2300.0, -4000.0, 4000.0)
DIMS = [(1.1, 1.0, 0.85), (1.3, 1.0, 0.85), (1.6, 1.05, 0.9)]


# ---------------------------------------------------------------- shores (AQBC-59)
def test_bank_runs_skip_where_water_continues():
    rects = [HARBOUR, CANAL, NILE]
    runs = SH.bank_runs(rects)
    for (i, ax, ay, bx, by, nx, ny) in runs:
        for u in (0.05, 0.5, 0.95):
            x, y = ax + (bx - ax) * u, ay + (by - ay) * u
            assert not SH.inside(x + nx * 1.5, y + ny * 1.5, rects, skip=i)
    # the harbour's east edge is a bank only north and south of the canal mouth
    east = sorted((ay, by) for (i, ax, ay, bx, by, nx, ny) in runs if i == 0 and nx == 1)
    assert all(max(a, b) <= -22.0 + 1.0 or min(a, b) >= 22.0 - 1.0 for a, b in east)
    assert not any(i == 1 and nx == -1 for (i, _ax, _ay, _bx, _by, nx, _ny) in runs)     # the canal's mouth: no bank


def test_reeds_never_in_open_water_or_at_a_mouth():
    rects = [HARBOUR, CANAL, NILE]
    by = SH.reeds_by_rect(rects, [0, 1, 2], seed=99)
    pts = [p for i in sorted(by) for p in by[i]]
    assert len(pts) > 500
    for i, ps in by.items():
        for p in ps:
            assert not SH.inside(p[0], p[1], rects, skip=i)                  # never in another surface's water
            x0, x1, y0, y1 = rects[i]
            d = min(abs(p[0] - x0), abs(p[0] - x1), abs(p[1] - y0), abs(p[1] - y1))
            assert d <= 2.6 + 1e-6                                           # at an edge, never mid-water
    assert not [p for p in pts if 447.0 < p[0] < 453.0 and -21.0 < p[1] < 21.0]
    assert SH.reeds(rects, [0, 1, 2], seed=99) == pts                        # deterministic


# ---------------------------------------------------------------- quay (AQBC-63)
def _corners(p, dims):
    x, y, _z, _rx, _ry, h, sx, sy, _sz, vi = p
    L, D, _H = dims[vi]
    c, s = math.cos(h), math.sin(h)
    return [(x + c * a - s * b, y + s * a + c * b) for a in (-L * sx / 2, L * sx / 2) for b in (-D * sy / 2, D * sy / 2)]


@pytest.mark.parametrize("water", MS.WATER_SIDES)
def test_quay_stones_stay_inside_and_paving_stops_at_the_coping(water):
    x0, x1, y0, y1, z0, z1 = 304.0, 310.0, -70.0, 70.0, 0.0, 1.6
    lay = MS.quay_layout(x0, x1, y0, y1, z0, z1, DIMS, water=water, seed=31)
    tol = 0.05
    for kind, pts in lay.items():
        assert pts, kind
        for p in pts:
            for cx, cy in _corners(p, DIMS):
                assert x0 - tol <= cx <= x1 + tol and y0 - tol <= cy <= y1 + tol, (kind, p)
    face = {"+x": lambda x, y: x1 - x, "-x": lambda x, y: x - x0, "+y": lambda x, y: y1 - y, "-y": lambda x, y: y - y0}[water]
    for p in lay["paving"]:                                                  # never past the coping: no rim
        assert min(face(cx, cy) for cx, cy in _corners(p, DIMS)) >= 1.0 - tol
    tops = [p[2] + p[8] * DIMS[p[9]][2] for p in lay["coping"]]
    assert max(tops) - min(tops) > 0.03 and abs(max(tops) - z1) < 0.1      # uneven, at the quay's top
    assert max(p[2] for p in lay["wet"]) < min(p[2] for p in lay["face"])   # the waterline course is the lowest


# ---------------------------------------------------------------- wall (DEFG-29) and mastabas (HIJ-08)
def test_wall_segments_cover_the_wall_and_never_rule_its_top():
    segs = MS.wall_segments(200.0, 9.8, seed=172, gate=(120.0, 2.4, 7.0))
    assert segs[0][0] == 0.0 and abs(segs[-1][1] - 200.0) < 1e-6
    for (a0, a1, t0), (b0, b1, t1) in zip(segs, segs[1:]):
        assert abs(t0 - t1) >= 0.12 - 1e-9
        assert abs(a1 - b0) < 1e-6 or (a1 <= 118.8 + 1e-6 and b0 >= 121.2 - 1e-6)   # contiguous except the gate
    assert all(8.9 - 0.3 <= t <= 9.8 for _a, _b, t in segs)
    assert not any(a < 120.0 < b for a, b, _t in segs)


def test_mastaba_courses_step_in():
    cs = MS.mastaba_courses(5.5)
    assert len(cs) >= 8 and abs(cs[-1][1] - 5.5) < 1e-9
    for (z0, z1, i0, i1), nxt in zip(cs, cs[1:]):
        assert z1 > z0 and i1 > i0 and nxt[2] > i1 - 1e-9                    # batter + a visible step per course


# ---------------------------------------------------------------- haul tracks (DEFG-21, DEFG-43)
def test_track_mask_widths_and_accumulation():
    pytest.importorskip("numpy")
    paths = [[(0.0, 0.0), (100.0, 0.0)], ([(0.0, 40.0), (100.0, 40.0)], 14.0), {"pts": [(50.0, -30.0), (50.0, -80.0)], "width": 4.0}]
    norm = T.track_paths(paths, width=7.0)
    assert [t["width"] for t in norm] == [7.0, 14.0, 4.0]
    m = T.track_mask(norm, cell=0.5)
    rgba, x0, y0, c = m["rgba"], m["x0"], m["y0"], m["cell"]

    def at(x, y):
        return rgba[int((y - y0) / c), int((x - x0) / c), 0]
    assert at(50, 0) > 0.99 and at(50, 40) > 0.99 and at(50, -55) > 0.99
    assert at(50, 6.0) < 0.01                       # 7 m road: nothing 6 m off its axis
    assert at(50, 40 + 6.0) > 0.5                   # 14 m road: still on it 6 m off
    assert at(53.0, -55) < 0.01                     # 4 m road: off it at 3 m
    assert m["wref"] == 14.0
    assert T.track_mask([], 7.0) is None
    assert T.track_paths([[(0, 0)]]) == []          # a single point is no road


def test_ground_decal_predicate():
    assert WQ.decal_like(2800.0, 0.0, 1.0, 0.5)                 # a 7 m x 400 m road sheet in its own material
    assert not WQ.decal_like(2800.0, 0.0, 1.0, 100.0)           # the ground's own material (a ground patch)
    assert not WQ.decal_like(2800.0, 1.4, 1.0, 0.5)             # a slab, not a sheet
    assert not WQ.decal_like(2800.0, 0.1, 0.6, 0.5)             # a box (side faces)
    assert not WQ.decal_like(80.0, 0.0, 1.0, 0.5)               # a small mat
    assert not WQ.decal_like(1.6e9, 0.0, 1.0, 0.5)              # the whole ground plane


# ---------------------------------------------------------------- used roofs (DEFG-42)
def test_roof_clutter_scales_with_area_and_stays_inside():
    K = {"mat": [0], "jar": [1, 2], "basket": [3], "bowl": [4], "brush": [5], "mould": [6], "coil": [7], "shelter": [8, 9]}
    small = camps.roof((0.0, 6.0, 0.0, 8.0), 3.55, random.Random(1), K)
    long_ = camps.roof((0.0, 4.8, 0.0, 34.0), 3.55, random.Random(1), K)
    assert 1 <= len(small) < len(long_)
    assert len(long_) >= int(4.8 * 34.0 * camps.ROOF_DENSITY)
    assert any(p[9] in K["shelter"] for p in long_)                         # a sun shelter on a long roof
    for p in long_:
        assert -1e-6 <= p[0] <= 4.8 and -1e-6 <= p[1] <= 34.0 and p[2] == 3.55
    assert camps.roof((0.0, 1.0, 0.0, 1.0), 3.0, random.Random(1), K) == []   # no room inside the parapet
