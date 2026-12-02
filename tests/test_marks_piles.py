"""Hand-painted marks and stone yards (no Blender): the crew mark is a quick gang name (real signs, broad brush, no
ruled cartouche or guide line), a revealed mark is not painted before its shot opens, and stockpiles are rows of
piles (no overlaps, no columns, upper blocks over two lower ones)."""
import math

from worldkit import decal, hero
from worldkit.kits.egypt_ok import marks
from worldkit.kits.egypt_ok import stone

HERO_FACE_W = 1.118                                   # decal.on_face width on a 1.3 x 1.0 x 0.85 block's -Y face


def test_crew_mark_is_handmade_and_broad():
    for gang in marks.GANGS:
        for seed in (4, 7, 11):
            S = marks.crew_mark(gang, seed=seed)
            assert decal.handmade_issues(S) == [], (gang, seed)
            assert decal.stroke_m(S, (1024, 512), HERO_FACE_W) >= hero.MIN_STROKE_M
            for pts, _w in S:                         # inside the image
                assert all(0 <= x <= 1024 and 0 <= y <= 512 for x, y in pts)
    assert marks.crew_mark() == marks.crew_mark()     # deterministic


def test_every_sign_is_a_named_sign():
    for codes in marks.GANGS.values():
        assert all(c in marks.SIGNS for c in codes)


def test_ruled_marks_are_flagged():
    ruled = [decal.rounded_rect(420.0, 990.0, 95.0, 415.0, 120.0, w=13), decal.line([(30, 476), (1000, 468)], 9)]
    kinds = sorted(k for k, _i, _v in decal.handmade_issues(ruled))
    assert kinds == ["ruled_frame", "ruled_line"]
    assert decal.stroke_m(ruled, (1024, 512), HERO_FACE_W) < hero.MIN_STROKE_M     # the old 1 cm lines


def test_reveal_share():
    assert decal.reveal_share(3.0, None) == 1.0
    assert decal.reveal_share(4.0, (3.8, 5.7)) < hero.REVEAL_OPEN
    assert decal.reveal_share(6.0, (3.8, 5.7)) == 1.0


def test_same_look():
    assert hero.same_look((0.58, 0.54, 0.47), (0.60, 0.55, 0.48))
    assert not hero.same_look((0.58, 0.54, 0.47), (0.40, 0.345, 0.27))
    assert not hero.same_look((0.58, 0.54, 0.47), (0.58, 0.50, 0.38))


DIMS = [(1.1, 1.0, 0.85)] * 2 + [(1.3, 1.0, 0.85)] * 2 + [(1.6, 1.05, 0.9)] * 2 + [(1.3, 1.0, 0.85), (1.6, 1.05, 0.9)]


def test_pile_plan_is_a_yard():
    for region in ((-70.0, -50.0, 6.0, 22.0), (-40, 90, 45, 170), (125, 240, -60, 60), (0, 12, 0, 60)):
        for seed in (1, 23, 33, 61):
            plan = stone.pile_plan(30, region, DIMS, seed=seed)
            st = stone.check_piles(plan, DIMS)
            assert st == dict(overlaps=0, columns=0, unsupported=0, pile_overlaps=0), (region, seed, st)
            assert plan["piles"] and len(plan["piles"]) <= 30
            h0 = plan["piles"][0][2]
            for p in plan["piles"]:                   # one heading for the yard: rows, not an explosion
                d = (p[2] - h0) % math.pi
                assert min(d, math.pi - d) <= 0.1
            x0, x1, y0, y1 = region
            for b in plan["blocks"]:
                assert x0 - 1.0 <= b[0] <= x1 + 1.0 and y0 - 1.0 <= b[1] <= y1 + 1.0
                assert b[10] in (0, 1)
    assert stone.pile_plan(30, (0, 50, 0, 50), DIMS, seed=3) == stone.pile_plan(30, (0, 50, 0, 50), DIMS, seed=3)
