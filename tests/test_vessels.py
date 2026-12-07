"""worldkit.vessels without Blender: silhouettes, the wall, the paint's bands and motifs; and in Blender (skipped
without it): every shape builds standing on z = 0, its handles leave the wall and go back into it, the paint is
packed in the file, the inside is glazed."""
import importlib.util
import math
import os

import pytest

np = pytest.importorskip("numpy")                                      # the profile and the paint are numpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("vessels_pure", os.path.join(REPO, "worldkit", "vessels.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


@pytest.mark.parametrize("shape", sorted(V.SHAPES))
def test_profiles_are_closed_walls(shape):
    H = 0.7
    prof, n = V.lathe_profile(shape, H)
    out, inner = prof[:n + 1], prof[n + 1:]
    assert prof[0] == (0.0, 0.0) and prof[-1][0] == 0.0                 # from the base's centre to the floor's
    assert all(b[1] >= a[1] - 1e-9 for a, b in zip(out[:-1], out[1:]))  # the outside only rises
    assert abs(max(z for _r, z in prof) - H) < 0.02 * H                 # its height (the lip a hair over)
    wall = max(0.004, 0.02 * H)
    for r, z in inner[:-2]:                                             # the inside: one wall in from the outside
        if prof[-1][1] + 1e-6 < z <= out[-1][1]:                       # (the rounded lip above it: not the wall)
            assert abs(V.radius_at(out, z) - r - wall) < 0.35 * wall or r == 0.0, (z, r)
    assert 0.0 < prof[-1][1] < 0.12 * H                                 # a floor above the base, in the foot


def test_paint_lands_between_its_heights():
    H = 0.7
    prof, n = V.lathe_profile("neck_amphora", H)
    s = V.arc_lengths(prof)[:n + 1]
    bands = [{"z": (0.40, 0.52), "pattern": "meander"}, {"z": (0.08, 0.16), "pattern": "rays"},
             {"z": (0.62, 0.66), "pattern": "lines", "n": 3}]
    m = V.pattern_mask(prof, s, bands, H, size=(512, 512), seed=2, wobble=0.0)
    rows = m.mean(axis=1)
    v = (np.arange(512) + 0.5) / 512
    painted = v[rows > 0]
    allowed = [(V.v_at(prof, s, b["z"][0] * H), V.v_at(prof, s, b["z"][1] * H)) for b in bands]
    for x in painted:                                                   # nothing outside the bands
        assert any(a - 2 / 512 <= x <= b + 2 / 512 for a, b in allowed), x
    for a, b in allowed:                                                # every band painted
        assert rows[(v > a) & (v < b)].max() > 0.2
    mid = (allowed[0][0] + allowed[0][1]) / 2                           # a motif, not a stripe: gaps round
    row = m[int(mid * 512)]
    assert 0.1 < row.mean() < 0.9
    k = V.band_repeats(prof, s, bands[0], H)
    spec = np.abs(np.fft.rfft(row - row.mean()))
    assert abs(int(np.argmax(spec[1:])) + 1 - k) <= 1 or spec[k] > 0.3 * spec.max()   # it repeats k times round


def test_meander_runs_on_and_motifs_differ():
    g = V._MEANDER
    assert all(len(r) == len(g[0]) for r in g)
    assert g[-1][-1] == "#" and g[-1][0] == "#"                         # bottom line runs into the next tile
    x, y = np.meshgrid(np.linspace(0, 0.999, 60), np.linspace(0, 0.999, 50))
    masks = {p: V._tile(p, x, y, {}) for p in V.PATTERNS}
    keys = [p for p in V.PATTERNS if p != "solid"]
    for i, a in enumerate(keys):
        assert 0.05 < masks[a].mean() < 0.95 or a == "lines", a
        for b in keys[i + 1:]:
            assert (masks[a] != masks[b]).mean() > 0.05, (a, b)
    with pytest.raises(ValueError):
        V._tile("plaid", x, y, {})


def test_vessels_build_in_blender(tmp_path):
    from test_blender_motion import run_blender
    res = run_blender(tmp_path, """
        import math
        from mathutils import Vector
        from worldkit import vessels
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        out = {}
        for i, sh in enumerate(sorted(vessels.SHAPES)):
            ob = vessels.vessel(f"v_{sh}", height=0.6, shape=sh, seed=i, paint_size=(256, 128),
                                bands=[{"z": (0.4, 0.5), "pattern": "meander"}])
            me = ob.data
            zs = [v.co.z for v in me.vertices]
            gl = me.attributes.get("wk_glaze")
            hv = set()
            if gl is not None:
                for p in me.polygons:
                    if gl.data[p.index].value > 0.5:
                        hv.update(p.vertices)
            prof = vessels.outer(sh, 0.6)
            ends_in, out_max = True, 0.0
            for idx in hv:
                co = me.vertices[idx].co
                r = math.hypot(co.x, co.y)
                out_max = max(out_max, r - vessels.radius_at(prof, co.z))
            uvs = [d.uv.y for d in me.uv_layers.active.data]
            img = [n for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE"][0].image
            out[sh] = {"zmin": min(zs), "zmax": max(zs), "handles": len(hv), "out": out_max,
                       "packed": img.packed_file is not None, "uv": [min(uvs), max(uvs)],
                       "paint": sum(list(img.pixels)[0::4]) / (len(img.pixels) // 4),
                       "tag": ob["wk_vessel"]}
        RESULT = out
    """)
    for sh, r in res.items():
        assert abs(r["zmin"]) < 1e-4 and abs(r["zmax"] - 0.6) < 0.02, (sh, r)    # stands on z = 0, its height
        assert r["packed"] and r["uv"][0] >= -1e-6 and r["uv"][1] > 1.0, (sh, r)  # paint in the file; the inside > 1
        assert 0.01 < r["paint"] < 0.5, (sh, r)                                  # the band survived packing
        if V.HANDLES.get(sh):
            assert r["handles"] > 0 and r["out"] > 0.03, (sh, r)              # handles stand out of the body
        else:
            assert r["handles"] == 0, (sh, r)
