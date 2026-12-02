"""worldkit.hero / worldkit.decal identity guards without Blender: mark readability after wear, and one hero
looking the same in every shot (size, material, albedo, mark)."""
from worldkit import decal, hero

TURA = (0.58, 0.54, 0.47)


def mat(opacity=0.93, wear=0.0, colour=decal.OCHRE):
    return {"wk_opacity": opacity, "wk_wear": wear, "wk_colour": colour}


def test_fresh_mark_reads():
    assert decal.contrast(mat(), TURA) > 0.55


def test_worn_mark_too_faint_is_caught():
    assert decal.contrast(mat(opacity=0.6, wear=0.62), TURA) < hero.MIN_CONTRAST       # the J preview mark
    assert decal.contrast(mat(opacity=0.9, wear=0.25), TURA) > hero.MIN_CONTRAST       # aged, still readable


def test_survival_monotonic():
    v = [decal.survival(w / 10) for w in range(11)]
    assert v[0] == 1.0 and all(a >= b for a, b in zip(v, v[1:])) and v[-1] < 0.05


def _sig(size=(1.3, 1.0, 0.85), mats=("tura_hero_chisel",), alb=TURA, c=0.6):
    return {"hero_block": dict(size=list(size), materials=list(mats), albedo=alb, mark_contrast=c, object="hero_block")}


def test_drift_clean():
    assert hero.drift({"A": _sig(), "Q": _sig(), "J": _sig(mats=("tura_hero",), c=0.4)}) == []


def test_drift_catches_each_kind():
    kinds = {r["kind"] for r in hero.drift({"A": _sig(), "B": _sig(size=(1.1, 1.0, 0.85)),
                                            "Q": _sig(mats=("tura_inst_chisel",)), "J": _sig(alb=(0.62, 0.42, 0.36)),
                                            "G": _sig(c=None)})}
    assert kinds == {"hero_drift_size", "hero_drift_material", "hero_drift_albedo", "hero_drift_mark"}
