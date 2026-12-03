"""Preview qualities cap textures (finish.TEXTURE_LIMIT, Cycles Simplify at render time): 4k textures in a 540 px
preview made each render worker take 18-19 GB of a 22 GB L4, one worker at a time, GPU 5-29 % busy (2026-12-03)."""
import ast
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _limits():
    tree = ast.parse(open(os.path.join(REPO, "worldkit", "finish.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TEXTURE_LIMIT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("finish.TEXTURE_LIMIT missing")


def test_previews_are_capped_and_finals_are_not():
    lim = _limits()
    assert int(lim["gpu_preview"]) <= 2048 and int(lim["preview"]) <= 2048
    assert not any(q in lim for q in ("gpu_final", "gpu_max", "gpu_hero", "gpu_fast", "final"))


def test_reused_builds_reapply_the_cap_at_render_time():
    src = open(os.path.join(REPO, "worldkit", "render.py"), encoding="utf-8").read()
    body = src[src.index("def render_quality("):src.index("\ndef ", src.index("def render_quality(") + 10)]
    assert "texture_limit(" in body
