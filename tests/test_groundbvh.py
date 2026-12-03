"""Scene-wide BVHs go through worldkit.groundbvh (numpy, one triangulation per distinct mesh, bounded by region):
the per-vertex Python builders made 18-38 min checks per crowded shot and an OOM kill (2026-12-03)."""
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# per-body / per-garment trees (a few thousand vertices each, cached per mesh): not scene-wide
ALLOWED = {"worldkit/groundbvh.py", "worldkit/peopleqa.py", "worldkit/garments.py"}


def test_scene_wide_bvhs_use_groundbvh():
    bad = []
    for dp, _, fs in os.walk(os.path.join(REPO, "worldkit")):
        for f in fs:
            if not f.endswith(".py"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, REPO)
            if rel in ALLOWED or rel.startswith("worldkit/examples/"):
                continue
            for n, line in enumerate(open(p, encoding="utf-8"), 1):
                if re.search(r"BVHTree\.From(Polygons|BMesh|Object)\(", line) and not line.lstrip().startswith("#"):
                    bad.append(f"{rel}:{n}: {line.strip()[:90]}")
    assert not bad, "build scene BVHs with worldkit.groundbvh (build / of_objects / tree):\n" + "\n".join(bad)


def test_groundbvh_never_builds_python_vertex_lists():
    src = open(os.path.join(REPO, "worldkit", "groundbvh.py"), encoding="utf-8").read()
    assert "for v in me.vertices" not in src and "foreach_get" in src
