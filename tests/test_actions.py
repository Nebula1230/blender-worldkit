"""Scripted actions, pure parts (no Blender): the pour geometry (stream arc, vessel lean, palm side), its timing
(reel.json cues, tilt keys, wet trail) and the actor_unseen verdict (preview audit DEFG-03: nobody was seen pouring
water in front of the sledge while the narration said so)."""
import json
import math

import pytest

from worldkit import actions as A


def test_cue_reads_shot_starts(tmp_path):
    spec = {"shots": [{"id": "land", "dur": 3.0}, {"id": "wetsand", "dur": 8.0}, {"id": "multiply", "dur": 4.0}]}
    p = tmp_path / "reel.json"
    p.write_text(json.dumps(spec))
    assert A.cue(str(p), "wetsand") == pytest.approx(3.0)
    assert A.cue(spec, "wetsand+0.2") == pytest.approx(3.2)
    assert A.cue(spec, "wetsand.end-0.5") == pytest.approx(10.5)
    assert A.cue(spec, 7.25) == pytest.approx(7.25)
    with pytest.raises(ValueError):
        A.cue(spec, "nosuchshot")


def test_stream_falls_from_lip_to_target():
    lip, tgt = (0.0, 0.0, 0.9), (0.0, 0.3, 0.0)
    pts = A.stream_points(lip, tgt, n=7)
    assert pts[0] == pytest.approx(lip) and pts[-1] == pytest.approx(tgt)
    zs = [p[2] for p in pts]
    assert all(a > b for a, b in zip(zs, zs[1:]))                       # always falling
    drops = [a - b for a, b in zip(zs, zs[1:])]
    assert all(b > a for a, b in zip(drops, drops[1:]))                 # faster and faster: gravity, not a ruler line
    ys = [p[1] for p in pts]
    assert all(b > a for a, b in zip(ys, ys[1:]))                       # carried forward to the target
    assert A.fall_time(lip, tgt) == pytest.approx(math.sqrt(2 * 0.9 / A.G))


def test_vessel_leans_toward_target():
    for d in ((0.0, 1.0), (1.0, 0.0), (-0.6, 0.8), (0.3, -0.2)):
        for tilt in (8.0, 90.0, 105.0):
            m = A.mouth_dir(d, tilt)
            L = math.hypot(*d)
            assert math.hypot(*m) == pytest.approx(1.0)
            assert m[2] == pytest.approx(math.cos(math.radians(tilt)))
            # the mouth leans toward the target, never sideways
            assert (m[0] * d[0] + m[1] * d[1]) / L == pytest.approx(math.sin(math.radians(tilt)))
            rx, ry, rz = A.lean(d, tilt)
            # Euler XYZ (rx, 0, rz) applied to +Z: Rz(rz) @ Rx(rx) @ (0, 0, 1)
            v = (0.0, -math.sin(rx), math.cos(rx))
            w = (v[0] * math.cos(rz) - v[1] * math.sin(rz), v[0] * math.sin(rz) + v[1] * math.cos(rz), v[2])
            assert w == pytest.approx(m, abs=1e-9)
            ax = A.side_axis(d)
            assert ax[0] * d[0] + ax[1] * d[1] == pytest.approx(0.0, abs=1e-9)      # lateral, horizontal
    assert A.mouth_dir((0.0, 1.0), 105.0)[2] < 0.0                      # a pouring vessel's mouth points down


def test_vessel_sits_outward_of_the_palm():
    # an actor at the origin, its left hand 0.28 m to its left (-X), pouring forward (+Y): the vessel goes further left
    d = (0.0, 1.0)
    s = A.palm_side((0.0, 0.0), (-0.28, 0.03), d)
    ax = A.side_axis(d)
    assert s * ax[0] < 0.0
    assert A.palm_side((0.0, 0.0), (0.28, 0.03), d) * ax[0] > 0.0      # right hand: further right
    jar = [(r * math.cos(a), r * math.sin(a), z) for r, z in ((0.13, 0.16), (0.09, 0.26), (0.05, 0.3))
           for a in (0.0, 1.0, 2.0)]
    assert A.radius_at(jar, 0.28) == pytest.approx(0.09)               # the neck, where the hand holds it
    assert A.radius_at(jar, 0.6) == 0.0


def test_tilt_keys_pour_from_t0_to_t1():
    k = A.tilt_keys(29.0, 37.0, 105.0, rest=8.0, ramp=0.5)
    assert k == [(28.5, 8.0), (29.0, 105.0), (37.0, 105.0), (37.5, 8.0)]


def test_wet_trail_follows_the_carried_target():
    pts = [(0.0, 0.0), (-0.45, 0.05), (-0.9, 0.1), (-1.35, 0.15)]       # a sledge nose at 0.45 m/s
    d, keys = A.trail_keys(pts, [870, 900, 930, 960], min_len=0.3, back=0.4)
    assert math.hypot(*d) == pytest.approx(1.0) and d[0] < 0
    lens = [L for _, L in keys]
    assert lens[0] == pytest.approx(0.7)                                # a puddle where the pour starts
    assert lens[-1] == pytest.approx(0.4 + math.hypot(1.35, 0.15))     # reaches the target's last place
    assert all(b >= a for a, b in zip(lens, lens[1:]))
    d0, k0 = A.trail_keys([(1.0, 1.0)] * 3, [0, 1, 2])                 # a still target: a fixed wet patch
    assert d0 == (0.0, 1.0) and all(L == pytest.approx(0.3) for _, L in k0)


def _s(frame, in_frame=True, rendered=True, height=0.2):
    return dict(frame=frame, in_frame=in_frame, rendered=rendered, height=height)


def test_actor_verdict_flags_an_unseen_actor():
    ok, share, bad, why = A.actor_verdict([_s(f) for f in range(6)])
    assert ok and share == 1.0 and not bad
    # DEFG-03: the pourer not rendered (or nowhere) while the line plays
    ok, share, bad, why = A.actor_verdict([_s(f, rendered=False) for f in range(6)])
    assert not ok and share == 0.0 and why == "not rendered" and bad == list(range(6))
    ok, _, bad, why = A.actor_verdict([_s(0), _s(1), _s(2, in_frame=False), _s(3, in_frame=False), _s(4, in_frame=False)])
    assert not ok and why == "out of frame" and bad == [2, 3, 4]
    ok, _, _, why = A.actor_verdict([_s(f, height=0.02) for f in range(4)])
    assert not ok and why == "too small"
    ok, share, _, _ = A.actor_verdict([_s(0), _s(1), _s(2), _s(3), _s(4, in_frame=False)])
    assert ok and share == pytest.approx(0.8)                           # briefly cut: still read
    assert A.actor_verdict([]) == (True, 1.0, [], "")
