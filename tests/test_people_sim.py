"""Pure-Python people simulation: crowdsim, behaviour, motionbank, motionqa (no Blender, no numpy)."""
import math
import random
import time

import pytest

from worldkit import behaviour as BH
from worldkit import crowdsim as CS
from worldkit import motionbank as MB
from worldkit import motionqa as QA


# ------------------------------------------------------------------ crowdsim

def _swap_agents():
    a = [dict(id=f"e{i}", pos=(0, i * 1.0), goals=[(20, i * 1.0)], speed=1.3) for i in range(5)]
    b = [dict(id=f"w{i}", pos=(20, i * 1.0 + 0.3), goals=[(0, i * 1.0 + 0.3)], speed=1.2) for i in range(5)]
    return a + b


def test_crowdsim_no_overlaps_and_reaches_goals():
    agents = _swap_agents()
    tr = CS.simulate(agents, frames=900, fps=30, seed=1)
    assert set(tr) == {a["id"] for a in agents}
    assert all(len(t) == 900 for t in tr.values())
    assert QA.overlaps(tr, radius=0.3) == 0
    for a in agents:
        x, y, h, v = tr[a["id"]][-1]
        assert math.dist((x, y), a["goals"][-1]) < 0.6
        assert v == 0.0                                         # stopped at the last goal


def test_crowdsim_heading_turns_smoothly_and_speed_bounded():
    tr = CS.simulate(_swap_agents(), frames=600, fps=30, max_turn_deg_s=90.0)
    for t in tr.values():
        for f in range(1, len(t)):
            assert abs(CS._wrap(t[f][2] - t[f - 1][2])) <= math.radians(90.0) / 30 + 1e-9
            assert 0.0 <= t[f][3] <= 1.3 + 1e-9


def test_crowdsim_obstacle_avoidance():
    box, circle = (8, -2, 12, 2), ((10, 6), 1.5)
    tr = CS.simulate([dict(id="a", pos=(0, 0), goals=[(20, 0)], speed=1.3),
                      dict(id="b", pos=(0, 6), goals=[(20, 6)], speed=1.3)],
                     obstacles=[box, circle], frames=900, fps=30)
    obs = CS._Obstacles([box, circle])
    for t in tr.values():
        for x, y, *_ in t:
            assert min(obs.closest(k, x, y)[0] for k in (("b", 0), ("c", 0))) >= 0.3 - 1e-6
    assert math.dist(tr["a"][-1][:2], (20, 0)) < 0.6
    assert math.dist(tr["b"][-1][:2], (20, 6)) < 0.6


def test_crowdsim_loop_wait_start_frame():
    tr = CS.simulate([dict(id="l", pos=(0, 0), goals=[(5, 0), (0, 0)], speed=1.0, loop=True, wait=1.0),
                      dict(id="s", pos=(0, 5), goals=[(5, 5)], speed=1.0, start_frame=60)], frames=600, fps=30)
    xs = [s[0] for s in tr["l"]]
    assert max(xs) > 4.5
    assert sum(1 for s in tr["l"] if s[3] == 0.0) >= 30                 # waited at the goals
    assert any(s[0] > 4.5 for s in tr["l"][300:])                     # still looping later on
    assert all(s[:2] == tr["s"][0][:2] for s in tr["s"][:60])         # stands still before start_frame
    assert math.dist(tr["s"][-1][:2], (5, 5)) < 0.6


def test_crowdsim_deterministic():
    rng = random.Random(4)
    agents = [dict(id=i, pos=(rng.uniform(0, 12), rng.uniform(0, 12)),
                   goals=[(rng.uniform(0, 12), rng.uniform(0, 12))], speed=1.2, loop=True) for i in range(30)]
    a = CS.simulate(agents, obstacles=[(5, 5, 7, 7)], frames=120, seed=3)
    b = CS.simulate(agents, obstacles=[(5, 5, 7, 7)], frames=120, seed=3)
    assert a == b


def test_crowdsim_perf_smoke():
    rng = random.Random(1)
    pos = []
    while len(pos) < 100:
        p = (rng.uniform(0, 25), rng.uniform(0, 25))
        if all(math.dist(p, q) > 0.7 for q in pos):
            pos.append(p)
    agents = [dict(id=i, pos=pos[i], goals=[(rng.uniform(0, 25), rng.uniform(0, 25)) for _ in range(3)],
                   speed=rng.uniform(1.0, 1.5), loop=True, wait=rng.choice((0, 1))) for i in range(100)]
    t0 = time.perf_counter()
    tr = CS.simulate(agents, obstacles=[(10, 10, 13, 13), ((19, 6), 2.0)], frames=150, fps=30)
    assert time.perf_counter() - t0 < 3.0
    assert QA.overlaps(tr) == 0


def test_lean_sign_and_clamp():
    # a left (counter-clockwise) circle at 1.5 m/s, radius 2 m
    fps, w = 30, 1.5 / 2.0
    tr = [(0, 0, k * w / fps, 1.5) for k in range(90)]
    bank = CS.lean(tr, fps, max_deg=8.0)
    assert len(bank) == 90 and all(0 < b <= 8.0 for b in bank)
    straight = CS.lean([(k * 0.05, 0, 0.0, 1.5) for k in range(30)], fps)
    assert all(abs(b) < 1e-9 for b in straight)


# ------------------------------------------------------------------ behaviour

SPEC = {"start": "walk", "blend": 0.4,
        "states": {"walk": {"clips": ["motion/walk_a", "motion/walk_b"], "dur": [4, 8], "loop": True},
                   "stop": {"clips": ["motion/stop"], "dur": [1, 2]},
                   "look_around": {"clips": ["motion/look"], "dur": [2, 3]}},
        "next": {"walk": {"stop": 0.6, "walk": 0.4}, "stop": {"look_around": 1.0}, "look_around": {"walk": 1.0}}}


@pytest.mark.parametrize("seed", range(6))
def test_behaviour_covers_and_overlaps(seed):
    segs = BH.Behaviour(SPEC, seed=seed).sequence(60.0)
    assert segs[0].start == 0.0 and segs[0].blend_in == 0.0
    assert segs[-1].end == pytest.approx(60.0) and segs[-1].blend_out == 0.0
    for a, b in zip(segs, segs[1:]):
        assert b.start == pytest.approx(a.end - a.blend_out)
        assert a.blend_out == pytest.approx(b.blend_in) and 0 < b.blend_in <= 0.4 + 1e-9
        if a.state == b.state == "walk":
            assert a.clip != b.clip                                   # no repeated clip when there is a choice
    for s in segs[:-1]:
        lo, hi = BH._dur(SPEC["states"][s.state])
        assert lo - 1e-9 <= s.dur <= hi + 1e-9
    assert {s.state for s in segs} >= {"walk", "stop", "look_around"}


def test_behaviour_deterministic():
    a = BH.Behaviour(SPEC, seed=7).sequence(40.0)
    assert a == BH.Behaviour(SPEC, seed=7).sequence(40.0)
    assert a != BH.Behaviour(SPEC, seed=8).sequence(40.0)


def test_behaviour_validate_errors():
    bad = {"start": "run", "states": {"walk": {"clips": [], "dur": [3, 1]}},
           "next": {"walk": {"walk": 0.5, "fly": 0.3}, "swim": {"walk": 1.0}}}
    errs = " | ".join(BH.validate(bad))
    for frag in ("start state 'run'", "no clips", "bad dur", "unknown state 'fly'", "unknown state 'swim'",
                 "sum to 0.800"):
        assert frag in errs
    with pytest.raises(ValueError):
        BH.Behaviour(bad)
    assert BH.validate(SPEC) == []


def test_behaviour_presets_valid():
    assert set(BH.PRESETS) >= {"wander", "worker_cycle", "haul", "stand_chat"}
    for name, spec in BH.PRESETS.items():
        assert BH.validate(spec) == [], name
        assert all(c.startswith("tag:") for st in spec["states"].values() for c in st["clips"])
        assert BH.Behaviour(spec, seed=1).sequence(30.0)[-1].end == pytest.approx(30.0)


def _gait(n, period=30, phase=0):
    """(left_down, right_down) per frame of a walk: each foot down ~60 % of the cycle, double support."""
    out = []
    for k in range(n):
        p = (k + phase) % period
        out.append((p < 18, p >= 15 or p < 3))
    return out


@pytest.mark.parametrize("phase", [0, 4, 10, 13])
def test_transition_offset_matches_phase(phase):
    tail = _gait(12, phase=phase)
    assert BH.transition_offset(tail, _gait(60), fps=30, search_s=0.5) == phase
    assert BH.transition_offset([], _gait(60), fps=30) == 0


# ------------------------------------------------------------------ motionbank

def _crowd(n=60, side=10.0, seed=0):
    rng = random.Random(seed)
    return {f"p{i}": (rng.uniform(0, side), rng.uniform(0, side)) for i in range(n)}


def test_motionbank_assign_no_twins_and_deterministic():
    pos = _crowd()
    bank = MB.Bank("walk", ["motion/walk_a", "motion/walk_b", "motion/walk_c"])
    a = MB.assign(pos, bank, seed=1, radius=3.0, phases=8)
    assert set(a) == set(pos)
    assert all(c in bank.refs and 0.0 <= p < 1.0 for c, p in a.values())
    assert QA.twins(a, pos, radius=3.0, phase_tol=0.05) == 0
    assert a == MB.assign(dict(reversed(list(pos.items()))), bank, seed=1)    # dict order does not matter
    assert len({c for c, _ in a.values()}) == 3


def test_motionbank_single_clip_backward_compatible():
    b = MB.bank_from({"clip": "07_01"})
    assert b.refs == ["07_01"] and len(b) == 1
    assert MB.bank_from("07_01").refs == ["07_01"]
    a = MB.assign({"a": (0, 0), "b": (1, 0)}, b)
    assert {c for c, _ in a.values()} == {"07_01"}
    assert QA.twins(a, {"a": (0, 0), "b": (1, 0)}) == 0                # different phase buckets


def test_motionbank_bank_from_tags_and_resolve():
    lib = {("walk",): ["motion/walk_a", "motion/walk_b"], ("walk", "tired"): ["motion/walk_tired"]}
    search = lambda tags: lib.get(tuple(tags), [])                           # noqa: E731
    b = MB.bank_from({"clips": ["motion/walk_a", "motion/x"], "tags": ["walk"], "weights": [3.0, 1.0]},
                     search=search, role="walk")
    assert b.refs == ["motion/walk_a", "motion/x", "motion/walk_b"]
    assert b.weights == pytest.approx([3 / 6, 1 / 6, 2 / 6])                 # tag hits get the mean weight
    spec = MB.resolve_spec(BH.PRESETS["wander"], search=search, fallback={"tag:idle": "motion/stand"})
    assert spec["states"]["walk"]["clips"] == ["motion/walk_a", "motion/walk_b"]
    assert spec["states"]["idle"]["clips"] == ["motion/stand"]
    assert spec["states"]["stop"]["clips"] == ["tag:stop"]                  # no motion yet: kept as a query
    assert BH.validate(spec) == []


def test_motionbank_accept_and_variants():
    ok, why = MB.accept({"skate_cm_s": 1.0, "penetration_cm": 0.5})
    assert ok and why == []
    ok, why = MB.accept({"skate_cm_s": 5.0, "penetration_cm": 3.0})
    assert not ok and len(why) == 2
    p = MB.variant_prompts("walk", "a person walks forward", n=15, seed=2)
    assert len(p) == 15 and len(set(p)) == 15 and all(x.startswith("a person walks forward, ") for x in p)
    assert p == MB.variant_prompts("walk", "a person walks forward", n=15, seed=2)
    t = MB.variant_task("walk", "a person walks forward", n=3, out_dir="/data/motions")
    assert t["id"] == "motiongen_walk" and t["vram_gb"] == 8
    assert t["cmd"].count("scripts/motiongen.sh") == 3 and "walk_v03" in t["cmd"] and "--seconds 5" in t["cmd"]


# ------------------------------------------------------------------ motionqa

def _foot(fps=30, slide_cm_s=0.0, n=60):
    """A foot planted for frames 0-29 (sliding at slide_cm_s along x) then swinging 15 cm up and forward."""
    pts, x = [], 0.0
    for k in range(n):
        if k < 30:
            x += slide_cm_s / 100.0 / fps
            pts.append((x, 0.1, 0.0))
        else:
            s = (k - 30) / 30.0                                       # eased swing: lifts off, lands softly
            pts.append((x + 1.4 * s * s * (3 - 2 * s), 0.1, 0.15 * math.sin(math.pi * s)))
    return pts


def test_motionqa_contacts_and_skate():
    planted = _foot()
    c = QA.foot_contacts(planted, 30)
    assert all(c[1:29]) and not any(c[35:55])
    st = QA.clip_stats(planted, planted, 30)
    assert st["skate_cm_s"] < 3.0 and st["penetration_cm"] == 0.0
    assert 0.4 < st["contact_ratio_l"] < 0.6
    slid = QA.clip_stats(_foot(slide_cm_s=20.0), planted, 30)
    assert slid["skate_cm_s"] > 15.0
    sunk = QA.clip_stats([(x, y, z - 0.03) for x, y, z in planted], planted, 30)
    assert sunk["penetration_cm"] == pytest.approx(3.0)
    hill = QA.clip_stats(planted, planted, 30, ground=lambda x, y: 0.05)
    assert hill["penetration_cm"] == pytest.approx(5.0)
    rep = QA.report(clips={"good": st, "slid": slid}, overlaps=0, twins=1)
    fails = QA.check(rep)
    assert any("slid/skate_cm_s" in f for f in fails) and any(f.startswith("twins") for f in fails)
    assert not any("good" in f for f in fails)
    assert rep["worst"]["skate_cm_s"] == slid["skate_cm_s"]
    assert QA.check(rep, limits={"skate_cm_s": 100, "twins": 5}) == []


def test_motionqa_overlaps_and_twins_counts():
    tr = {"a": [(0, 0), (0, 0)], "b": [(0.5, 0), (2, 0)], "c": [(5, 5), (2.45, 0)], "d": [(9, 9), (9, 9)]}
    assert QA.overlaps(tr, radius=0.3) == 2                               # a-b at frame 0, b-c at frame 1
    assert QA.overlaps(tr, radius={"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2}) == 0
    asg = {"a": ("w", 0.10), "b": ("w", 0.12), "c": ("w", 0.98), "d": ("w", 0.1), "e": ("x", 0.1)}
    pos = {"a": (0, 0), "b": (1, 0), "c": (2, 0), "d": (20, 0), "e": (0.5, 0)}
    assert QA.twins(asg, pos, radius=3.0, phase_tol=0.05) == 1            # a-b; a-c 0.12 apart; d far; e other clip
    assert QA.twins(asg, pos, radius=3.0, phase_tol=0.2) == 3             # + a-c (cyclic), b-c


# ------------------------------------------------------------------ converging streams

def test_streams_converge_and_are_not_a_grid():
    goal = (0.0, 290.0)
    src = [(-250.0, 520.0), (150.0, 290.0), (260.0, 480.0), (-60.0, 560.0)]
    u = CS.streams(goal, src, spacing=14.0, seed=4)
    assert len(u) > 40
    for x, y, h, k in u:                                   # everyone heads (roughly) toward the goal
        to = math.atan2(goal[1] - y, goal[0] - x)
        assert abs((h - to + math.pi) % (2 * math.pi) - math.pi) < math.radians(60)
    for i, a in enumerate(u):                              # merging streams keep units apart
        for b in u[i + 1:]:
            assert math.dist(a[:2], b[:2]) >= 7.0 - 1e-6
    # not a parade ground: headings differ between streams, spacing is irregular
    assert len({round(h, 1) for _, _, h, _ in u}) > 10
    assert CS.streams(goal, src, spacing=14.0, seed=4) == u            # deterministic
    assert all(not (-50 < x < 50 and 250 < y < 330) for x, y, _, _ in
               CS.streams(goal, src, spacing=14.0, seed=4, avoid=lambda x, y: -50 < x < 50 and 250 < y < 330))
