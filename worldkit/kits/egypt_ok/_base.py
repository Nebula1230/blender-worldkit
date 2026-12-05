"""Shared state and small generic helpers of the egypt_ok kit (no project imports).

CONFIG holds the hooks a project may set with egypt_ok.configure(); VSETS and FOOTPRINTS are the shared
instance libraries and keep-out rectangles: a project that aliases them (``VSETS = egypt_ok.VSETS``) sees the
same objects the kit fills.
"""
import os
import random
import zlib

import bpy

CONFIG = {
    "pbr": None,              # callable(name, tex, tile, tint=, tint_mix=, bright=, rough_add=) -> material; None = pbr_default
    "polyhaven_dir": None,    # folder of <tex>/<tex>_<map>_<res>.jpg texture sets for pbr_default; None = worldkit.polyhaven cache
    "tex_res": "2k",          # texture resolution for pbr_default
    "sketchfab_props": None,  # [(kind, uid, kwargs)] for props(); None = proplib.SKETCHFAB_PROPS
    "gen3d_props": None,      # [(kind, name, kwargs)] for props(); None = proplib.GEN3D_PROPS
    "agents": None,           # callable() -> animated-agents module (LIB dict, person(kind, loc, facing, seed=, parent=)) or None
    "person": None,           # callable(kind, loc, facing, seed) -> object: a posed person when no agents (rowers, crew)
    "boat_base": None,        # callable(name, loc, heading, L=, cargo=, crew=, sail=False, seed=, white=) -> root; None = boats.hull
}
VSETS = {}                    # name -> instance collection (and "props_kinds": kind -> indices); built once per scene
FOOTPRINTS = []               # (x0, x1, y0, y1): scatter_place() keeps instances out of these (monuments, walls)


def configure(**kw):
    """Set kit hooks (see CONFIG). Unknown keys raise; values left out keep their current setting."""
    for k, v in kw.items():
        if k not in CONFIG:
            raise KeyError(f"egypt_ok.configure: unknown option {k!r} (known: {sorted(CONFIG)})")
        CONFIG[k] = v
    return CONFIG


def log(*a):
    print("STAGE egypt_ok", *a, flush=True)


def rng(key):
    return random.Random(zlib.crc32(key.encode()))


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def mesh_obj(name, bm, mat=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


def add_box(bm, x0, x1, y0, y1, z0, z1):
    """A closed box, faces wound outward (the asset stage caught the old winding: every box's normals pointed
    inside, the boat's deck and cabin among them; bump, displacement and backface effects read them)."""
    vs = [bm.verts.new((x, y, z)) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    for f in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
        bm.faces.new([vs[i] for i in f])


def mat_basic(name, rgb, rough=0.6, sss=0.0, sss_rgb=(0.9, 0.5, 0.35), sheen=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = sss_rgb
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
    return m


def mat_varied(name, rgb, rough=0.6, var=0.3, scale=6.0, sss=0.0, sss_rgb=(0.9, 0.5, 0.35)):
    """A colour that varies across the surface (noise in object space, +-var in tone, a little in hue): plants,
    reed, cloth, anything one flat colour would make read as plastic (asset QA uniform_albedo)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = mat_basic(name, rgb, rough, sss=sss, sss_rgb=sss_rgb)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    lo = tuple(max(0.0, c * (1 - var)) for c in rgb)
    hi = tuple(min(1.0, c * (1 + var) + 0.02 * var) for c in rgb)
    ramp.color_ramp.elements[0].color = (*lo, 1)
    ramp.color_ramp.elements[1].color = (*hi, 1)
    L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    hsv = N.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.5
    L.new(ramp.outputs["Color"], hsv.inputs["Color"])
    nz2 = N.new("ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = scale * 0.37
    L.new(tc.outputs["Object"], nz2.inputs["Vector"])
    hue = N.new("ShaderNodeMapRange")
    hue.inputs["To Min"].default_value, hue.inputs["To Max"].default_value = 0.48, 0.52
    L.new(nz2.outputs["Fac"], hue.inputs["Value"])
    L.new(hue.outputs["Result"], hsv.inputs["Hue"])
    L.new(hsv.outputs["Color"], b.inputs["Base Color"])
    return m


def mat_bumped(name, rgb, rough=0.6, bump=0.0):
    """A plain material with a fine noise bump (fired clay, plaster)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    if bump:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 180.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def emission(name, rgb, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*rgb, 1)
    e.inputs["Strength"].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


def rope(name, points, radius=0.018):
    """A poly-curve rope through `points`, bevelled round, ends capped, in twisted fibre (materials.rope_fibre)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, q in zip(sp.points, points):
        p.co = (*q, 1)
    o = link(bpy.data.objects.new(name, cu))
    from .materials import rope_fibre
    o.data.materials.append(rope_fibre())
    return o


# ---------------------------------------------------------------- texture materials
def pbr(name, tex, tile, tint=(1, 1, 1), tint_mix=0.0, bright=1.0, rough_add=0.0):
    """A box-projected Poly Haven texture material, through the project's hook when one is configured."""
    f = CONFIG["pbr"] or pbr_default
    return f(name, tex, tile, tint=tint, tint_mix=tint_mix, bright=bright, rough_add=rough_add)


def _maps(tex):
    """{diff, rough, nor_gl} paths of a texture set: CONFIG polyhaven_dir first, else the worldkit.polyhaven cache."""
    res = CONFIG["tex_res"]
    d = CONFIG["polyhaven_dir"]
    if d:
        out = {}
        for kind in ("diff", "rough", "nor_gl"):
            for r in (res, "2k"):
                p = os.path.join(d, tex, f"{tex}_{kind}_{r}.jpg")
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    out[kind] = p
                    break
        if len(out) == 3:
            return out
    from worldkit import polyhaven as ph
    m = ph.maps(tex, res)
    return {"diff": m.get("Diffuse"), "rough": m.get("Rough"), "nor_gl": m.get("nor_gl")}


def pbr_default(name, tex, tile_m, tint=(1, 1, 1), tint_mix=0.0, bright=1.0, rough_add=0.0):
    """Poly Haven PBR set, box-projected in object space at real-world size `tile_m`. A "shade" attribute (per
    face, or per instance through the kit's _per_instance) moves the texture window and scales the tone, so
    neighbouring blocks never repeat; without the attribute the material is plain."""
    paths = _maps(tex)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile_m,) * 3
    sh = N.new("ShaderNodeAttribute")
    sh.attribute_name = "shade"
    off = N.new("ShaderNodeVectorMath")
    off.operation = "MULTIPLY"
    off.inputs[1].default_value = (53.0 * tile_m, 31.0 * tile_m, 71.0 * tile_m)
    L.new(sh.outputs["Fac"], off.inputs[0])
    addv = N.new("ShaderNodeVectorMath")
    addv.operation = "ADD"
    L.new(tc.outputs["Object"], addv.inputs[0])
    L.new(off.outputs["Vector"], addv.inputs[1])
    L.new(addv.outputs["Vector"], mp.inputs["Vector"])

    def img(kind, colour):
        n = N.new("ShaderNodeTexImage")
        if paths.get(kind):
            n.image = bpy.data.images.load(paths[kind], check_existing=True)
            n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        n.projection = "BOX"
        n.projection_blend = 0.25
        L.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n
    col = img("diff", True).outputs["Color"]
    if tint_mix > 0 or bright != 1.0:
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = tint_mix
        L.new(col, mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        hsv = N.new("ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = bright
        L.new(mix.outputs[2], hsv.inputs["Color"])
        col = hsv.outputs["Color"]
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "shade"
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    L.new(col, mul.inputs[6])
    gt = N.new("ShaderNodeMath")                    # shade 0 (attribute absent) -> 1
    gt.operation = "COMPARE"
    gt.inputs[1].default_value = 0.0
    gt.inputs[2].default_value = 0.001
    L.new(at.outputs["Fac"], gt.inputs[0])
    mx = N.new("ShaderNodeMath")
    mx.operation = "ADD"
    L.new(at.outputs["Fac"], mx.inputs[0])
    L.new(gt.outputs[0], mx.inputs[1])
    cmb = N.new("ShaderNodeCombineColor")
    for ch in ("Red", "Green", "Blue"):
        L.new(mx.outputs[0], cmb.inputs[ch])
    L.new(cmb.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], bsdf.inputs["Base Color"])
    r = img("rough", False)
    if rough_add:
        ad = N.new("ShaderNodeMath")
        ad.operation = "ADD"
        ad.inputs[1].default_value = rough_add
        L.new(r.outputs["Color"], ad.inputs[0])
        L.new(ad.outputs[0], bsdf.inputs["Roughness"])
    else:
        L.new(r.outputs["Color"], bsdf.inputs["Roughness"])
    nm = N.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.8
    L.new(img("nor_gl", False).outputs["Color"], nm.inputs["Color"])
    L.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m
