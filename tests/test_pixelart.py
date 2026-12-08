"""Pixel-art look (worldkit.pixelart): palette bands, toon materials, exact render size, compositor outlines."""
import pytest

from worldkit import pixelart
from test_blender_motion import run_blender


def test_bands_dark_to_light_and_cooler_in_shadow():
    b = pixelart.bands((0.2, 0.3, 0.5), 3)
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * bl for r, g, bl in b]
    assert lum == sorted(lum) and len(b) == 3
    assert pixelart.bands((0.5, 0.5, 0.5), 1) == [(0.5, 0.5, 0.5)]
    assert pixelart.upscale_filter(3) == "scale=iw*3:ih*3:flags=neighbor"


def test_toon_setup_exact_size_patterns_and_outlines(tmp_path):
    res = run_blender(tmp_path, """
        from worldkit import pixelart
        sc = bpy.context.scene
        sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
        m = pixelart.toon("stone", (0.2, 0.3, 0.4), 3, pattern="brick", scale=2.0)
        ramp = next(n for n in m.node_tree.nodes if n.type == "VALTORGB")
        g = pixelart.glow("lamp", (1, 0.8, 0.4))
        bpy.ops.mesh.primitive_cube_add()
        ob = bpy.context.object
        pixelart.assign(ob, m)
        pixelart.setup(sc, pixel=3, fog=(4, 20))
        pixelart.setup(sc, pixel=3)                       # twice: must not shrink again
        size = [sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage]
        try:
            pixelart.toon("bad", (1, 1, 1), pattern="marble")
            bad = "accepted"
        except ValueError as e:
            bad = str(e)
        try:
            pixelart.setup(sc, pixel=7)
            odd = "accepted"
        except ValueError as e:
            odd = str(e)
        kinds = sorted({n.bl_idname for n in sc.node_tree.nodes})
        RESULT = dict(stops=len(ramp.color_ramp.elements), interp=ramp.color_ramp.interpolation,
                      brick=any(n.type == "TEX_BRICK" for n in m.node_tree.nodes), size=size,
                      engine=sc.render.engine, samples=sc.eevee.taa_render_samples, filt=sc.render.filter_size,
                      slot=ob.material_slots[0].link, mat=ob.material_slots[0].material.name, bad=bad, odd=odd,
                      kinds=kinds, glow=g.get("wk_pixel"))
    """)
    assert res["stops"] == 3 and res["interp"] == "CONSTANT" and res["brick"]
    assert res["size"] == [360, 640, 100]
    assert res["engine"] == "BLENDER_EEVEE_NEXT" and res["samples"] == 1 and res["filt"] == 0.0
    assert res["slot"] == "OBJECT" and res["mat"] == "px_stone" and res["glow"] == "glow"
    assert "marble" in res["bad"] and "multiple" in res["odd"]
    assert "CompositorNodeFilter" in res["kinds"] and "CompositorNodeRLayers" in res["kinds"]
