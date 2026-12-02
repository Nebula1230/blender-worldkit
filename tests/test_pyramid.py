"""worldkit.kits.egypt_ok.pyramid layout (no Blender): one course table for every stage, real proportions, no
slivers, no overlaps, pinned hero course, hero slot left empty and placed on the casing line."""
import math

from worldkit.kits.egypt_ok import pyramid as PY

KHUFU = PY.Spec(base=230.33, apex=146.6, today=138.5, seed=2560, pins=[(123.1, 0.85)])


def test_proportions():
    assert abs(KHUFU.slope_deg - 51.84) < 0.05
    assert abs(KHUFU.w(0) * 2 - 230.33) < 1e-6 and abs(KHUFU.w(KHUFU.apex)) < 1e-9


def test_course_table_shared_and_sane():
    t = KHUFU.courses()
    assert t == PY.Spec(base=230.33, apex=146.6, seed=2560, pins=[(123.1, 0.85)]).courses()    # deterministic
    z = 0.0
    for z0, h in t:                                       # contiguous, no thin or huge course
        assert abs(z0 - z) < 1e-6
        assert 0.42 <= h <= 1.42 * 1.13 + 0.45
        z += h
    assert abs(z - (KHUFU.apex - KHUFU.capstone)) < 1e-6
    assert 180 <= len(t) <= 230                           # Giza: ~203 courses (210 with the lost top)
    assert any(abs(z0 - 123.1) < 1e-6 and abs(h - 0.85) < 1e-6 for z0, h in t)   # the hero's course
    lo = [h for z0, h in t if z0 < 20]
    hi = [h for z0, h in t if z0 > 120]
    assert sum(lo) / len(lo) > sum(hi) / len(hi) + 0.4   # thick low, thin high


def test_ring_no_slivers_no_overlaps():
    rows, ruin = [], []
    for i in range(0, len(KHUFU.courses()), 7):
        rows += PY.ring_layout(KHUFU, i)
        ruin += PY.ring_layout(KHUFU, i, inset=1.2, today=True)
    for r in (rows, ruin):
        st = PY.check_layout(r)
        assert st["n"] > 1000 and st["slivers"] == 0 and st["overlaps"] == 0
    rows += ruin
    for (s, x, y, z, rz, L, D, H, sb) in rows:            # every block on its course, length near nominal
        assert 0.8 * (1.2 + 0.6 * H) * 0.85 < L < 1.25 * (1.2 + 0.6 * H) * 1.15
    pts = PY._pts(rows)
    for p in pts:
        assert p[3] == 0.0 and p[4] == 0.0                # no tilt
        assert 0.78 < p[6] < 1.25 and 0.9 < p[8] < 1.13   # shapes scaled a little only (no slabs, no pebbles)


def test_ring_on_the_plane():
    i, z0, h = KHUFU.course_at(60.0)
    for (s, x, y, z, rz, L, D, H, sb) in PY.ring_layout(KHUFU, i):
        if s in (0, 2):                                   # the block's outer face (its side axis)
            outer = abs(y) + D / 2 + sb
        else:
            outer = abs(x) + D / 2 + sb
        assert abs(outer - KHUFU.w(z0 + h)) < 1e-6


def test_fill_platform():
    i, z0, h = KHUFU.course_at(95.0)
    f = PY.fill_layout(KHUFU, i)
    st = PY.check_layout(f)
    assert st["n"] > 100 and st["slivers"] == 0
    for p in PY._pts(f):
        assert 0.7 < p[7] < 1.31


def test_hero_slot():
    sl = PY.Slot("-Y", 3.0, 123.5, size=(1.3, 1.0, 0.85))
    (x, y, z), rz = PY.slot_place(KHUFU, sl)
    assert abs(z - 123.1) < 1e-6 and rz == 0.0 and abs(x - 3.0) < 1e-9
    assert abs((y - 0.5) + KHUFU.w(123.1 + 0.85)) < 1e-6  # outer face on the casing line
    i, _, _ = KHUFU.course_at(123.5)
    ring = PY.ring_layout(KHUFU, i, slots=[sl])
    south = [r for r in ring if r[0] == 0 and r[6] == PY.DEPTH]
    assert not any(abs(r[1] - 3.0) < (r[5] + 1.3) / 2 for r in south)    # the place is empty
    gaps = sorted(abs(r[1] - 3.0) - r[5] / 2 - 0.65 for r in south)[:2]
    assert all(abs(g - PY.JOINT) < 1e-6 for g in gaps)                   # laid tight around it, one joint
    back = [r for r in ring if r[0] == 0 and r[6] < PY.DEPTH]
    assert len(back) == 1 and abs(back[0][1] - 3.0) < 1e-9               # a backer fills the ring behind it
    assert abs((back[0][2] - back[0][6] / 2) - (y + 0.5 + PY.JOINT)) < 1e-6
    assert PY.check_layout(south)["overlaps"] == 0 and PY.check_layout(south)["slivers"] == 0


def test_stages_share_courses():
    a = PY.Spec(base=230.33, apex=146.6, seed=2560, pins=[(123.1, 0.85)])
    b = PY.Spec(base=230.33, apex=146.6, seed=2560, pins=[(123.1, 0.85)])
    assert a.courses()[:100] == b.courses()[:100]
    assert math.isclose(sum(h for _, h in a.courses()), a.apex - a.capstone)
