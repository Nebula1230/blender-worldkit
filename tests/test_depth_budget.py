"""worldkit.passes.depth_range: a bounded ray budget whose rays, cut anywhere, still cover the whole shot and the
whole frame (2026-12-03: 1728 Scene.ray_cast calls over tens of thousands of instances took 75 s per shot)."""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _passes():
    """worldkit.passes imported over stand-in bpy/mathutils modules, which are removed again at once so no other
    test sees them (modules that detect Blender by importing bpy must keep failing to import it)."""
    saved = {k: sys.modules.get(k) for k in ("bpy", "mathutils", "worldkit.passes")}
    sys.modules["bpy"] = types.ModuleType("bpy")
    mu = types.ModuleType("mathutils")
    mu.Vector = tuple
    sys.modules["mathutils"] = mu
    sys.modules.pop("worldkit.passes", None)
    try:
        import importlib
        return importlib.import_module("worldkit.passes")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_ray_order_is_every_cell_once_and_deterministic():
    p = _passes()
    a, b = p.ray_order(8, (6, 10)), p.ray_order(8, (6, 10))
    assert a == b and len(a) == len(set(a)) == 8 * 6 * 10


def test_the_first_rays_already_cover_every_frame_and_every_part_of_the_frame():
    p = _passes()
    first = p.ray_order(8, (6, 10))[:40]                   # min_rays: what a time budget always keeps
    assert len({k for k, _, _ in first}) == 8              # every sampled frame
    assert {i < 3 for _, i, _ in first} == {True, False}   # left and right halves
    assert {j < 5 for _, _, j in first} == {True, False}   # top and bottom halves


def test_default_budget_is_bounded():
    p = _passes()
    import inspect
    sig = inspect.signature(p.depth_range)
    n = sig.parameters["samples"].default * sig.parameters["grid"].default[0] * sig.parameters["grid"].default[1]
    assert n <= 600                                        # was 12 x 9 x 16 = 1728
    assert sig.parameters["min_rays"].default <= 60
