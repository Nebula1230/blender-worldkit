"""The engine builds primitives through worldkit.prims (data API), never bpy.ops.mesh.primitive_*: an operator updates
the whole view layer on every call, so in a big scene a few hundred of them cost minutes (2026-12-03 preview: 1669 s
of view-layer updates over 10 shots, mostly boats.cyl)."""
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED = ("worldkit/examples/",)                     # stand-alone demo scenes, never inside a build loop


def test_no_primitive_operators_in_the_engine():
    bad = []
    for dp, _, fs in os.walk(os.path.join(REPO, "worldkit")):
        for f in fs:
            if not f.endswith(".py"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, REPO)
            if rel.startswith(ALLOWED):
                continue
            for n, line in enumerate(open(p, encoding="utf-8"), 1):
                if re.search(r"bpy\.ops\.mesh\.primitive_\w+_add", line) and not line.lstrip().startswith("#"):
                    bad.append(f"{rel}:{n}: {line.strip()[:80]}")
    assert not bad, "use worldkit.prims (cylinder/cone/uv_sphere/cube) instead of:\n" + "\n".join(bad)


def test_no_holes_fill_outside_prims():
    """bmesh.ops.holes_fill fills nothing in Blender 4.5 (fracture shells, open chipped blocks): prims.fill_holes."""
    import re
    bad = []
    for dp, _, fs in os.walk(os.path.join(REPO, "worldkit")):
        for f in fs:
            if f.endswith(".py") and f != "prims.py":
                for n, line in enumerate(open(os.path.join(dp, f), encoding="utf-8"), 1):
                    if re.search(r"bmesh\.ops\.holes_fill\(", line):
                        bad.append(f"{f}:{n}")
    assert not bad, "use worldkit.prims.fill_holes: " + ", ".join(bad)
