"""Headless Poly Haven loader (CC0): models, HDRIs and PBR materials, cached on disk.

The polyhaven-* skills drive a live Blender through MCP; this is the scripted equivalent
for `blender -b` world builds. Files land in <WORLDKIT_POLYHAVEN>/<id>/<res>/ (config.py).

    from worldkit import polyhaven as ph
    rocks = ph.model_collection(["rock_moss_set_01", "boulder_01"], "Rocks")
    ph.world_hdri("kloppenheim_06_puresky", strength=1.0)
    ground.data.materials.append(ph.material("aerial_sand", scale=8))
"""
import json
import os
import urllib.request

import bpy

from . import config

ROOT = config.POLYHAVEN
API = "https://api.polyhaven.com"
UA = {"User-Agent": "worldkit-blender/1.0"}


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def _fetch(url, dest):
    if not os.path.exists(dest) or os.path.getsize(dest) == 0:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print("GET", os.path.relpath(dest, ROOT), flush=True)
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            fh.write(_get(url))
        os.replace(tmp, dest)
    return dest


def files(asset_id):
    cache = os.path.join(ROOT, asset_id, "files.json")
    if os.path.exists(cache):
        with open(cache) as fh:
            return json.load(fh)
    data = json.loads(_get(f"{API}/files/{asset_id}"))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w") as fh:
        json.dump(data, fh)
    return data


def search(kind="models", categories=None):
    """Asset ids of a type ('hdris', 'textures', 'models'), optionally filtered by category."""
    url = f"{API}/assets?t={kind}" + (f"&c={categories}" if categories else "")
    return sorted(json.loads(_get(url)).keys())


def model(asset_id, res="1k", collection=None):
    """Import a Poly Haven model (glTF); returns the list of imported objects (hidden-safe)."""
    entry = files(asset_id)["gltf"][res]["gltf"]
    base = os.path.join(ROOT, asset_id, res)
    path = _fetch(entry["url"], os.path.join(base, os.path.basename(entry["url"])))
    for rel, inc in entry.get("include", {}).items():
        _fetch(inc["url"], os.path.join(base, rel))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    if collection is not None:
        for o in new:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            collection.objects.link(o)
    return new


def decimate(obj, max_polys):
    """Collapse-decimate a mesh in place down to about max_polys faces (scans are 5k-100k)."""
    n = len(obj.data.polygons)
    if obj.type != "MESH" or n <= max_polys:
        return n
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    m = obj.modifiers.new("lod", "DECIMATE")
    m.ratio = max_polys / n
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=m.name)
    return len(obj.data.polygons)


def model_collection(asset_ids, name, res="1k", parent=None, hide=True, max_polys=None):
    """Import several models into one collection, each mesh at the origin — ready to be the
    instance source of a scatter layer. The collection is excluded from render if hide.

    max_polys: decimate each mesh to about this many faces. Use it for anything scattered by
    the hundreds: Poly Haven scans are 5k-100k faces each, and 1,900 scattered stones made a
    22 s/frame preview (vs 2.4 s without scatter). ~300-1500 is plenty beyond a few metres.
    """
    col = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(col)
    for aid in asset_ids:
        for o in model(aid, res, col):
            if o.parent is None:
                o.location = (0, 0, 0)
            if max_polys and o.type == "MESH":
                decimate(o, max_polys)
    if hide:
        col.hide_render = True
        col.hide_viewport = True
    return col


def world_hdri(asset_id, res="2k", strength=1.0, rotation_z=0.0):
    url = files(asset_id)["hdri"][res]["hdr"]["url"]
    path = _fetch(url, os.path.join(ROOT, asset_id, res, os.path.basename(url)))
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = rotation_z
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(path, check_existing=True)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


_MAPS = {"diff": "Diffuse", "rough": "Rough", "nor_gl": "nor_gl", "disp": "Displacement", "arm": "arm"}


def material(asset_id, res="1k", scale=1.0, displacement=0.0):
    """PBR material from a Poly Haven texture set (diffuse, roughness, GL normal, displacement)."""
    name = f"ph_{asset_id}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    f = files(asset_id)
    imgs = {}
    for key in ("Diffuse", "Rough", "nor_gl", "Displacement"):
        if key in f and res in f[key]:
            fmt = "jpg" if "jpg" in f[key][res] else next(iter(f[key][res]))
            url = f[key][res][fmt]["url"]
            imgs[key] = _fetch(url, os.path.join(ROOT, asset_id, res, os.path.basename(url)))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    def tex(key, color):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(imgs[key], check_existing=True)
        if not color:
            n.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n

    if "Diffuse" in imgs:
        nt.links.new(tex("Diffuse", True).outputs["Color"], bsdf.inputs["Base Color"])
    if "Rough" in imgs:
        nt.links.new(tex("Rough", False).outputs["Color"], bsdf.inputs["Roughness"])
    if "nor_gl" in imgs:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex("nor_gl", False).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if displacement and "Displacement" in imgs:
        d = nt.nodes.new("ShaderNodeDisplacement")
        d.inputs["Scale"].default_value = displacement
        nt.links.new(tex("Displacement", False).outputs["Color"], d.inputs["Height"])
        nt.links.new(d.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
        mat.displacement_method = "BOTH"
    return mat


def maps(asset_id, res="2k"):
    """Local paths of a texture set's maps: {"Diffuse", "Rough", "nor_gl", "Displacement"} (downloaded once)."""
    f = files(asset_id)
    out = {}
    for key in ("Diffuse", "Rough", "nor_gl", "Displacement"):
        if key in f:
            r = res if res in f[key] else ("2k" if "2k" in f[key] else next(iter(f[key])))
            fmt = "jpg" if "jpg" in f[key][r] else next(iter(f[key][r]))
            url = f[key][r][fmt]["url"]
            out[key] = _fetch(url, os.path.join(ROOT, asset_id, r, os.path.basename(url)))
    return out


def box_layer(nt, asset_id, tile, res="2k", tint=(1, 1, 1), tint_mix=0.0, bright=1.0, sat=1.0, rough_add=0.0,
              nor_strength=0.8, coord=None):
    """Texture nodes for one Poly Haven set, box-projected in object space at `tile` metres (no UVs needed).
    Returns (color socket, roughness socket, normal socket)."""
    N, L = nt.nodes, nt.links
    m = maps(asset_id, res)
    if coord is None:
        coord = N.new("ShaderNodeTexCoord").outputs["Object"]
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0 / tile,) * 3
    L.new(coord, mp.inputs["Vector"])

    def img(key, colour):
        n = N.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(m[key], check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        n.projection = "BOX"
        n.projection_blend = 0.3
        L.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n
    col = img("Diffuse", True).outputs["Color"]
    if tint_mix or bright != 1.0 or sat != 1.0:
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = tint_mix
        L.new(col, mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        hsv = N.new("ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = bright
        hsv.inputs["Saturation"].default_value = sat
        L.new(mix.outputs[2], hsv.inputs["Color"])
        col = hsv.outputs["Color"]
    rough = img("Rough", False).outputs["Color"] if "Rough" in m else None
    if rough is not None and rough_add:
        ad = N.new("ShaderNodeMath")
        ad.operation = "ADD"
        ad.use_clamp = True
        ad.inputs[1].default_value = rough_add
        L.new(rough, ad.inputs[0])
        rough = ad.outputs[0]
    nor = None
    if "nor_gl" in m:
        nm = N.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nor_strength
        L.new(img("nor_gl", False).outputs["Color"], nm.inputs["Color"])
        nor = nm.outputs["Normal"]
    return col, rough, nor


def box_material(name, asset_id, tile=1.0, res="2k", **kw):
    """A complete box-projected PBR material (for procedural meshes without UVs)."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    col, rough, nor = box_layer(nt, asset_id, tile, res, **kw)
    nt.links.new(col, b.inputs["Base Color"])
    if rough is not None:
        nt.links.new(rough, b.inputs["Roughness"])
    if nor is not None:
        nt.links.new(nor, b.inputs["Normal"])
    return mat
