"""Headless Poly Haven loader (CC0): models, HDRIs and PBR materials, cached on disk.

The polyhaven-* skills drive a live Blender through MCP; this is the scripted equivalent
for `blender -b` world builds. Files land in <WORLDKIT_POLYHAVEN>/<id>/<res>/ (config.py).

    from worldkit import polyhaven as ph
    rocks = ph.model_collection(["rock_moss_set_01", "boulder_01"], "Rocks")
    ph.world_hdri("kloppenheim_06_puresky", strength=1.0)
    ground.data.materials.append(ph.material("aerial_sand", scale=8))
    shelf = ph.place("wooden_bookshelf_worn", (x, y, 0), (0, 0, yaw), expect=(1.37, 0.58, 2.06))  # shared mesh
    clock = ph.place("vintage_grandfather_clock_01", loc, merge=False)   # an empty + one child per part (hands)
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


def hdri(asset_id, res="1k"):
    """Path of a sky (equirectangular .hdr) at `res`: the local copy when there is one (no network: a build on a
    machine without access still finds it), else fetched."""
    local = os.path.join(ROOT, asset_id, res, f"{asset_id}_{res}.hdr")
    if os.path.exists(local) and os.path.getsize(local) > 0:
        return local
    url = files(asset_id)["hdri"][res]["hdr"]["url"]
    return _fetch(url, os.path.join(ROOT, asset_id, res, os.path.basename(url)))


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


# keys a texture set may publish a map under, first found wins (church_bricks_02 has its colour only as
# "diff_png": a plain grey brick wall was built in its place, 2026-12-06)
MAP_KEYS = {"Diffuse": ("Diffuse", "diff_png", "Color", "albedo"), "Rough": ("Rough", "rough_png"),
            "nor_gl": ("nor_gl",), "Displacement": ("Displacement", "disp_png")}


def maps(asset_id, res="2k"):
    """Local paths of a texture set's maps: {"Diffuse", "Rough", "nor_gl", "Displacement"} (downloaded once), each
    read under any of its MAP_KEYS. Raises KeyError when the set has no colour map at all (never a silent grey)."""
    f = files(asset_id)
    out = {}
    for want, keys in MAP_KEYS.items():
        key = next((k for k in keys if k in f), None)
        if key is not None:
            r = res if res in f[key] else ("2k" if "2k" in f[key] else next(iter(f[key])))
            fmt = "jpg" if "jpg" in f[key][r] else next(iter(f[key][r]))
            url = f[key][r][fmt]["url"]
            out[want] = _fetch(url, os.path.join(ROOT, asset_id, r, os.path.basename(url)))
    if "Diffuse" not in out:
        raise KeyError(f"{asset_id}: no colour map among {sorted(f)}")
    return out


def box_layer(nt, asset_id, tile, res="2k", tint=(1, 1, 1), tint_mix=0.0, bright=1.0, sat=1.0, rough_add=0.0,
              nor_strength=0.8, coord=None, wet=None):
    """Texture nodes for one Poly Haven set, box-projected in object space at `tile` metres (no UVs needed).
    `wet` = (z, fade[, dark, roughness]): below world height z (blended over +-fade m) the surface is soaked,
    darker (colour x dark, 0.45) and glossier (roughness 0.12): a tide mark, the foot of a wall in water.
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
    if wet:
        wz, fade = float(wet[0]), max(1e-3, float(wet[1]))
        dark = float(wet[2]) if len(wet) > 2 else 0.45
        wr = float(wet[3]) if len(wet) > 3 else 0.12
        geo = N.new("ShaderNodeNewGeometry")
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(geo.outputs["Position"], sep.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")                  # 0 above the band, 1 below it
        mr.clamp = True
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = wz + fade, wz - fade
        L.new(sep.outputs["Z"], mr.inputs["Value"])
        dk = N.new("ShaderNodeMix")
        dk.data_type, dk.blend_type = "RGBA", "MULTIPLY"
        L.new(mr.outputs["Result"], dk.inputs["Factor"])
        L.new(col, dk.inputs[6])
        dk.inputs[7].default_value = (dark, dark, dark, 1)
        col = dk.outputs[2]
        rr = N.new("ShaderNodeMix")
        rr.data_type = "FLOAT"
        L.new(mr.outputs["Result"], rr.inputs["Factor"])
        if rough is not None:
            L.new(rough, rr.inputs[2])
        else:
            rr.inputs[2].default_value = 0.6
        rr.inputs[3].default_value = wr
        rough = rr.outputs[0]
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


# ------------------------------------------------------------------ placing scanned models (shared meshes)
_PROTO = {}


def prototype(asset_id, res="1k", max_polys=None):
    """{part name: (mesh, matrix)} of a Poly Haven model, imported once per build: each part's mesh in its own
    frame (its pivot: a clock hand turns about its spindle) and its matrix in the asset frame (as the scan was
    authored: real-world scale, Z up). The imported objects are removed; every copy made by `place` shares these
    meshes (one GPU mesh, any number of copies)."""
    key = (asset_id, res, max_polys)
    got = _PROTO.get(key)
    if got and all(me.name in bpy.data.meshes for me, _ in got.values()):
        return got
    objs = model(asset_id, res)
    bpy.context.view_layer.update()
    parts = {}
    for o in objs:
        if o.type != "MESH":
            continue
        if max_polys:
            decimate(o, max_polys)
        me = o.data.copy()
        me.name = f"ph_{asset_id}_{o.name}"
        parts[o.name] = (me, o.matrix_world.copy())
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    _PROTO[key] = parts
    return parts


def _bounds(parts):
    lo, hi = [1e9] * 3, [-1e9] * 3
    for me, mw in parts:
        for v in me.vertices:
            c = mw @ v.co
            for i in range(3):
                lo[i], hi[i] = min(lo[i], c[i]), max(hi[i], c[i])
    return lo, hi


def dims(asset_id, res="1k", parts=None):
    """Size (x, y, z) in metres of a model (or of the named parts)."""
    proto = prototype(asset_id, res)
    lo, hi = _bounds([pm for n, pm in proto.items() if parts is None or n in parts])
    return tuple(hi[i] - lo[i] for i in range(3))


def _merged(asset_id, proto, names, offset):
    """One mesh joining the named parts (their matrices baked, materials merged, indices remapped), moved by
    -offset (grounded), made once and shared by every copy of that selection."""
    import bmesh
    from mathutils import Matrix
    key = (tuple(names), tuple(round(c, 6) for c in offset))
    mname = f"ph_{asset_id}_{names[0] if len(names) == 1 else 'set'}_{abs(hash(key)) % 10 ** 8}"
    me = bpy.data.meshes.get(mname)
    if me is not None:
        return me
    bm = bmesh.new()
    mats = []
    for n in names:
        src, mw = proto[n]
        remap = []
        for m in src.materials:
            if m not in mats:
                mats.append(m)
            remap.append(mats.index(m))
        before_v, before_f = len(bm.verts), len(bm.faces)
        bm.from_mesh(src)                                # appends to what bm already holds
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bmesh.ops.transform(bm, matrix=Matrix.Translation(-offset) @ mw, verts=bm.verts[before_v:])
        for f in bm.faces[before_f:]:
            if remap:
                f.material_index = remap[min(f.material_index, len(remap) - 1)]
    me = bpy.data.meshes.new(mname)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    return me


def place(asset_id, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=1.0, collection=None, name=None,
          res="1k", max_polys=None, parts=None, merge=True, ground=True, height=None, expect=None, tol=0.25,
          log=print):
    """A copy of a Poly Haven model at `location` / `rotation` (Euler, radians), sharing its meshes with every other
    copy. Returns the object, or None (logged "skipped") when the model can't be fetched.

    parts: only these part names (e.g. one candleholder of a set). merge: one object (parts joined once, shared);
    else an empty with one child per part (parts move on their own: books of a set, a clock's hands).
    ground: the selection's bottom centre sits at `location`. height: uniform scale to this height (overrides
    scale). expect: the size (x, y, z) the scene was designed for; a model off by more than `tol` (relative) on any
    axis is logged, so a wrong unit or a different asset version shows up at build time, not in the frames."""
    from mathutils import Euler, Vector
    try:
        proto = prototype(asset_id, res, max_polys)
    except Exception as e:                                       # noqa: BLE001 (offline: the build goes on)
        log(f"polyhaven.place: {asset_id} skipped ({e})")
        return None
    names = [n for n in proto if parts is None or n in parts]
    if not names:
        log(f"polyhaven.place: {asset_id} has no part {parts}, skipped")
        return None
    lo, hi = _bounds([proto[n] for n in names])
    size = [hi[i] - lo[i] for i in range(3)]
    if expect is not None:
        off = [i for i in range(3) if expect[i] and abs(size[i] - expect[i]) > tol * expect[i]]
        if off:
            log(f"polyhaven.place: {asset_id} measures {tuple(round(s, 3) for s in size)}, designed for "
                f"{tuple(expect)} (axes {off})")
    if height:
        scale = height / max(1e-6, size[2])
    offset = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])) if ground else Vector()
    col = collection or bpy.context.collection
    name = name or asset_id
    if merge:                                     # one shared mesh, grounded once: the object turns freely later
        root = bpy.data.objects.new(name, _merged(asset_id, proto, names, offset))
        col.objects.link(root)
    else:
        root = bpy.data.objects.new(name, None)
        root.empty_display_size = max(size) / 2
        col.objects.link(root)
        from mathutils import Matrix
        for n in names:                                          # each part keeps its pivot (hands, doors)
            me, mw = proto[n]
            ch = bpy.data.objects.new(f"{name}_{n}", me)
            col.objects.link(ch)
            ch.parent = root
            ch.matrix_parent_inverse = Matrix()
            ch.matrix_basis = Matrix.Translation(-offset) @ mw
            ch["wk_part"] = n
            ch["wk_polyhaven"] = asset_id
    root.rotation_mode = "XYZ"
    root.rotation_euler = Euler(rotation, "XYZ")
    root.scale = (scale, scale, scale)
    root.location = Vector(location)
    root["wk_polyhaven"] = asset_id
    return root
