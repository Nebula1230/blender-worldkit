"""Hand props and fitted cloth, pure parts (no Blender): the grip math behind peopleqa hand_prop_detached, the planted
staff (worldkit.agents staff mode: garments.staff_plan / staff_hand) and the sack cloth preset (preview audit AQBC-24,
DEFG-15, DEFG-18)."""
import math

import pytest

from worldkit import garments as G


def test_seg_dist_and_grip_gap():
    a, b = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    assert G.seg_dist((0.3, 0.0, 0.5), a, b) == pytest.approx(0.3)
    assert G.seg_dist((0.0, 0.0, 1.4), a, b) == pytest.approx(0.4)          # past the end: to the end point
    assert G.seg_dist((0.0, 0.4, -0.3), a, a) == pytest.approx(0.5)         # a degenerate segment is a point
    assert G.grip_gap((0.02, 0.0, 0.5), a, b, radius=0.02) == 0.0           # the palm closes on a 2 cm staff
    assert G.grip_gap((0.15, 0.0, 0.5), a, b, radius=0.02) == pytest.approx(0.13)
    assert G.grip_gap((0.15, 0.0, 0.5), a, b, radius=0.02) > G.GRIP_TOL     # a staff floating beside the hand


def _track(points):
    return [tuple(p) for p in points]


def test_staff_plan_planted_beside_a_calm_hand():
    # a standing overseer's left palm (+X), swaying a few cm around (0.25, -0.05, 0.95)
    pts = _track((0.25 + 0.02 * math.sin(k), -0.05 + 0.02 * math.cos(k), 0.95 + 0.03 * math.sin(2 * k)) for k in range(24))
    plan = G.staff_plan(pts, side=1.0)
    fx, fy, fz = plan["foot"]
    assert fz == 0.0 and fx > 0.25 and fy < -0.05                          # on the ground, outward and ahead
    far = max(math.dist(p, plan["foot"]) for p in pts)
    assert plan["length"] == pytest.approx(far + G.STAFF_TOP)               # the hand never runs off the top
    assert plan["lean"] < 12.0 and plan["slide"] < 0.12
    # every palm sample lies on the staff's axis below its top: the grip gap is zero by construction
    for p in pts:
        d = [p[i] - plan["foot"][i] for i in range(3)]
        n = math.sqrt(sum(c * c for c in d))
        top = tuple(plan["foot"][i] + d[i] / n * plan["length"] for i in range(3))
        assert G.grip_gap(p, plan["foot"], top, 0.02) == 0.0


def test_staff_plan_mirrors_for_the_right_hand_and_rejects_empty():
    pts = _track([(-0.25, -0.05, 0.95)] * 3)
    assert G.staff_plan(pts, side=-1.0)["foot"][0] < -0.25
    with pytest.raises(ValueError):
        G.staff_plan([])


def test_staff_moves_off_a_gesturing_hand():
    # the arm rises from the side to point ahead at shoulder height (DEFG-15: an arm held out through the staff)
    pointing = _track((0.25 + 0.45 * k / 10, -0.05 - 0.55 * k / 10, 0.95 + 0.45 * k / 10) for k in range(11))
    calm = _track([(-0.25, -0.05, 0.95)] * 11)
    lp, rp = G.staff_plan(pointing, side=1.0), G.staff_plan(calm, side=-1.0)
    assert lp["lean"] > G.STAFF_LEAN > rp["lean"]
    leans = {"Left": lp["lean"], "Right": rp["lean"]}
    assert G.staff_hand(leans, "Left") == "Right"                           # the gesturing hand hands it over
    assert G.staff_hand(leans, "Right") == "Right"
    assert G.staff_hand(leans, "auto") == "Right"
    assert G.staff_hand({"Left": 10.0, "Right": 5.0}, "Left") == "Left"     # a calm listed hand keeps it
    assert G.staff_hand({"Left": 40.0, "Right": 50.0}, "Left") == "Left"    # the other is no calmer


def test_sackcloth_is_coarse_dark_and_matte():
    r = G.resolve_material(dict(preset="sackcloth", name="sack5"))
    lin = G.resolve_material("linen")
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]          # noqa: E731
    assert lum(r["color"]) < 0.7 * lum(lin["color"])                        # never a pale linen sack
    assert r["rough"] >= 0.95 and r["coat"] == 0.0
    assert 0 < r["weave"] < lin["weave"] / 3                                 # a coarse, visible weave
    assert set(G.PRESETS["sackcloth"]) == set(G.PRESETS["linen"])
