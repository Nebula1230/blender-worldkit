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


# ---------------------------------------------------------------- audit rows (2026-12-02): DEFG-28 39 50 53, HIJ-13 21 23
G_SPEC = PY.Spec(base=230.33, apex=146.6, today=138.5, seed=2560, pins=[(135.15, 0.85)])


def _covered(spans, a0, a1):
    """[a0, a1] inside the union of spans (along ranges)."""
    a = a0
    for sa, sb in sorted(spans):
        if sa <= a + 1e-9 < sb:
            a = sb
    return a >= a1 - 1e-9


def test_joints_backed_not_slots():
    """DEFG-53: every joint between laid ring blocks shows mortar JOINT_BACK deep (a skin behind the whole ring,
    only the hero's slot left open), never the 1.35 m slot down to the core that rendered as a dark trench."""
    sl = PY.Slot("-Y", 3.0, 135.55, size=(1.3, 1.0, 0.85)).resolve(G_SPEC)
    for z in (40.0, 95.0, 135.5):
        i, z0, h = G_SPEC.course_at(z)
        w = G_SPEC.w(z0 + h)
        wc = w - PY.DEPTH + 0.03
        b = PY.course_backing(G_SPEC, i, w, wc, slots=[sl])
        assert b["recess"] == PY.JOINT_BACK and b["outer"] > wc
        ring = PY.ring_layout(G_SPEC, i, slots=[sl])
        for s in range(4):
            spans = [(a0, a1) for (ss, a0, a1) in b["skins"] if ss == s]
            lim = b["outer"] if s in (0, 2) else wc
            holes = [(sl.along - 0.66, sl.along + 0.66)] if (s == 0 and abs(sl.z0 - z0) < 0.05) else []
            pieces = [(-lim, lim)]
            for ha, hb in holes:
                pieces = [(-lim, ha), (hb, lim)]
            for pa, pb in pieces:
                assert _covered(spans, pa, pb), (z, s, pa, pb)
            for (ss, x, y, zz, rz, L, D, H, sb) in ring:      # each block's joint lies over a skin
                if ss == s and D == PY.DEPTH:
                    c = x if s in (0,) else (y if s == 1 else (-x if s == 2 else -y))
                    if not holes or abs(c - sl.along) > L / 2 + 0.65 + 0.05:      # (the socket's own edges excepted)
                        assert _covered(spans, max(-lim, c - L / 2 - PY.JOINT), min(lim, c + L / 2 + PY.JOINT))
        assert PY.JOINT_BACK + 0.5 + 0.012 < 0.5 + 0.04     # hero.socket_gap's recess tolerance: joints stay tight


def test_ruin_holes_backed_and_arrises_eroded():
    """HIJ-21/23: today's missing stones show a stone face RUIN_RECESS behind (a cavity, never a black void);
    the arrises are eroded back 0.6-4 m, ragged from course to course, more at the summit edge."""
    ruin = PY.Stage.today_of(G_SPEC)
    assert ruin.today
    eros = {k: [PY.corner_erosion(G_SPEC, z, k) for z in range(5, 125, 3)] for k in range(4)}
    for k, es in eros.items():
        assert min(es) >= 0.6 and max(es) <= 4.0 + 1e-6
        assert max(es) - min(es) > 1.0                     # ragged, not a straight chamfer
        assert sum(abs(a - b) > 0.05 for a, b in zip(es, es[1:])) > len(es) // 2
    assert eros[0] != eros[1]                              # each corner its own
    assert PY.corner_erosion(G_SPEC, G_SPEC.ruin_top() - 1.0, 0) > 4.0     # the broken summit edge
    n_holes = n_sunk = 0
    for z in (30.0, 70.0, 110.0, 135.0):
        i, z0, h = G_SPEC.course_at(z)
        w = G_SPEC.w(z0 + h) - G_SPEC.today_inset
        wc = w - PY.DEPTH + 0.03
        ring = PY.ring_layout(G_SPEC, i, inset=G_SPEC.today_inset, today=True)
        b = PY.course_backing(G_SPEC, i, w, wc, today=True)
        assert b["recess"] == PY.RUIN_RECESS
        for s in range(4):
            lim = b["outer"] if s in (0, 2) else wc
            a0 = max(-lim, -(w - b["erosion"][PY.corner_of(s, -1.0)]))
            a1 = min(lim, w - b["erosion"][PY.corner_of(s, 1.0)])
            if a1 > a0:
                assert _covered([(p, q) for (ss, p, q) in b["skins"] if ss == s], a0, a1)   # every hole has a back
        for k in range(4):                                 # the eroded corners: the core is cut back too
            if b["erosion"][k] > w - wc:
                assert b["cuts"][k] > 0
        for (s, x, y, zz, rz, L, D, H, sb) in ring:
            c = x if s == 0 else (y if s == 1 else (-x if s == 2 else -y))
            assert abs(c) + L / 2 <= w - PY.corner_erosion(G_SPEC, z0, PY.corner_of(s, c)) + 1e-6
            n_sunk += sb > 0.2
        n_holes += 1
    assert n_sunk > 0
    poly = PY.chamfer_rect(-10, 10, -10, 10, (2.0, 0.0, 3.0, 0.0))
    assert len(poly) == 6 and (-8.0, -10.0) in [(round(x, 6), round(y, 6)) for x, y in poly]


def test_missing_in_patches():
    """HIJ-21: missing stones come in patches (value noise), not a uniform sprinkle."""
    ps = [PY.missing_chance(G_SPEC, 0, a, 60.0, 0.04) for a in range(-60, 60)]
    assert max(ps) > 3 * (sum(ps) / len(ps)) * 0.5 and min(ps) < 0.02
    assert PY.missing_chance(G_SPEC, 0, 0.0, G_SPEC.ruin_top() - 0.5, 0.04) > 0.25     # the summit's top courses


def test_pyramidion_on_complete():
    """HIJ-13: a complete pyramid gets its pyramidion as its own stone; the dressed casing stops under it."""
    assert "capstone" in PY.parts(G_SPEC, PY.Stage.complete())
    assert "casing" in PY.parts(G_SPEC, PY.Stage.complete())
    assert "capstone" not in PY.parts(G_SPEC, PY.Stage(reached=95.0))
    assert "capstone" not in PY.parts(G_SPEC, PY.Stage.today_of(G_SPEC))
    full = sum(h for _, h in G_SPEC.courses())
    assert abs(PY.laid_top(G_SPEC, None) - full) < 1e-6 and abs(full + G_SPEC.capstone - G_SPEC.apex) < 1e-6
    assert abs(PY.laid_top(G_SPEC, 136.0) - 136.0) < 1e-6


def test_ramp_foot_sunk_and_skirted():
    """DEFG-28: the ramp's fill carries on under the ground past its foot (it crosses the terrain at its own
    angle, never coplanar), and a spoil skirt heaps against the wall ends, low on the sledge lane, buried at its rim."""
    for H in (12.0, 95.0, 136.0):
        P = PY.RampPlan(G_SPEC, H)
        assert P.z(P.y0) == 0.0 and P.z(P.y0 + P.toe + 1.0) == -P.sink
        assert math.degrees(math.atan(P.slope)) > 10.0
        assert P.skirt_z(P.hw + 1.0, P.y0 + 0.8) > 0.35                     # heaped against the wall end
        assert P.skirt_z(0.0, P.y0 + 0.8) < 0.12                             # low on the lane
        for x in (-P.hw - 7.0, P.hw + 7.0):
            assert P.skirt_z(x, P.y0 + 0.8) < -P.sink * 0.9                  # buried at its rim
        assert P.skirt_z(0.0, P.y0 + 7.5) < -P.sink * 0.9


def test_ramp_nothing_above_the_platform():
    """DEFG-39/50: the wall crest tapers to the fill at the top and the posts stop short of it, at every height."""
    for H in (5.0, 12.0, 40.0, 95.0, 136.0):
        P = PY.RampPlan(G_SPEC, H)
        assert P.max_top() <= H + 1e-6, H
        assert P.crest_at(P.y1) == 0.0


def test_ramp_timber_period():
    """DEFG-50: posts in irregular rows (not a picket balustrade), sleepers laid in pieces, weathered grey-brown."""
    P = PY.RampPlan(G_SPEC, 136.0)
    for s in (-1, 1):
        ys = [y for y, _, _ in P.posts(s)]
        gaps = [b - a for a, b in zip(ys, ys[1:])]
        mean = sum(gaps) / len(gaps)
        sd = (sum((g - mean) ** 2 for g in gaps) / len(gaps)) ** 0.5
        assert sd / mean > 0.2 and min(ys) >= P.y1 + P.clear_top
    pieces = P.sleepers()
    assert all(b - a < 4.0 for _, a, b in pieces) and len(pieces) > 100
    assert PY.saturation(PY.WEATHERED_TINT) < 0.25


def test_timelapse_ramp_never_leads():
    """DEFG-39: in a timelapse the ramp is keyed with the courses (step keys, the same times): it never stands
    above the laid top, and ramp_frame puts its top on the face at that height."""
    z_tops = [40.0 + 4.0 * k for k in range(25)]
    keys = PY.growth_keys(z_tops, 95.0, 41.0, 49.0)
    assert keys[0] == (41.0, 92.0) and abs(keys[-1][0] - 49.0) < 1e-9 and keys[-1][1] == 136.0
    ts = [41.0 + 0.01 * k for k in range(1000)]
    assert PY.ramp_lead(keys, keys, ts) <= 1e-9
    linear = [(41.0, 95.0), (49.0, 136.0)]                                   # the old keying: linear ramp scale
    lin = [(41.0 + (49.0 - 41.0) * k / 100, 95.0 + 41.0 * k / 100) for k in range(101)]
    assert PY.ramp_lead(keys, lin, ts) > 0.5 and linear
    for h in (95.0, 120.0):
        ly, sy, sz = PY.ramp_frame(G_SPEC, 136.0, h, at_y=0.0)
        y1, y0 = PY.ramp_ends(G_SPEC, 136.0)
        y1h, y0h = PY.ramp_ends(G_SPEC, h)
        assert abs(ly + sy * y1 - y1h) < 1e-6 and abs(ly + sy * y0 - y0h) < 1e-6 and abs(sz * 136.0 - h) < 1e-9
