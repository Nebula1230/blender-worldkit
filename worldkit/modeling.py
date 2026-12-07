"""The asset modeling stage: every object a video shows is modeled on its own, deepened, checked, reviewed and
approved BEFORE the shots use it (shots used to build their objects inline, and nothing looked at an object on its
own until the GPU preview: the pyramid's plain blocks read as a video game).

    # a video's asset list (a project module's ASSETS dict, or a JSON file of the same shape)
    ASSETS = {
        "sledge": dict(plugin="egypt_ok.sledge", params={"block_size": [1.3, 1.0, 0.85]}, dims=[4.6, 1.5, 1.4],
                       role="hero"),
        "jar":    dict(plugin="egypt_ok.jar", size=[0.4, 0.4, 0.6], role="prop", tags=["clay"]),
    }
    # stage (headless Blender; scripts/assets.py and job.py --assets drive it):
    blender -b --python worldkit/modeling.py -- build ASSETS_SRC OUT [--only a,b]   # model + deepen + QA + library
    blender -b --python worldkit/modeling.py -- sheet OUT [--only a,b]              # turntable views (GPU)
    python3 scripts/assets.py approve --job job.json sledge,jar                      # -> <project>/assets.lock.json
    # in a shot:
    from worldkit import modeling
    ob = modeling.place("jar", (x, y, 0), yaw=0.3)        # an instance of the approved unit (or built live)
    modeling.apply_lod(scene)                              # render.py does it on gpu builds

A set seen from inside (a room, a corridor) brings cameras tagged "wk_review_cam": the review renders through them
(9:16) instead of orbiting the outside.

An asset entry: plugin (a registered plug-in: kind "builder" gets `size`, kind "step" its params), params, size
(builders), dims (expected real size [x, y, z] m, for the scale check; default: size), role (hero | prop | set |
background: polygon budget and expected on-screen size), screen_px (largest on-screen height, px of 1920; default
by role), enhance (dict overriding ENHANCE), tags, review_frame (the frame a set is reviewed at, e.g. when it
transforms; a list reviews it at each: its peak and at rest). A plugins.py next to the asset list is loaded: the video's own plug-ins.

Deepening (generic, each step skips what it cannot improve): inside-out solids turned the right way out; smooth
shading by angle on faceted meshes; a bevel on
hard edges of hard-surface meshes (razor edges are the first CG tell); "wk_wear" (convex edges) and "wk_cavity"
(creases) point attributes, read by the asset's materials (lighter worn edges, darker dirt in creases: a mesh
without the attributes renders as before); LOD copies (LOD_RATIOS) for distant use.
QA (numbers, no render): scale vs dims, triangles vs the role's budget, inverted closed meshes, open meshes, razor
edges left, flat materials on large areas, missing / placeholder images, texture density vs on-screen size.
"""
import json
import math
import os
import sys
import time

ROLES = {   # triangle budget (LOD0) and expected largest on-screen height (px of a 1920-high frame)
    "hero": {"tris": 1_500_000, "screen_px": 1600},
    "set": {"tris": 800_000, "screen_px": 1400},
    "prop": {"tris": 150_000, "screen_px": 600},
    "background": {"tris": 40_000, "screen_px": 150},
}
ENHANCE = {"smooth": True, "smooth_angle": 35.0, "bevel": "auto", "bevel_angle": 40.0, "bevel_frac": 0.006,
           "bevel_min": 0.002, "bevel_max": 0.025, "wear": True, "edge_lighten": 0.12, "cavity_darken": 0.35,
           "lods": True}
LOD_RATIOS = (0.25, 0.08)
LOD_PX = (400.0, 120.0)          # on-screen height (px of 1920) under which a placed asset uses LOD1, LOD2
HARD_DEG = 75.0                  # dihedral angle of a razor edge (a bevelled edge splits into gentler ones)
MAX_BEVEL_FACES = 200_000        # scans / sculpts: no bevel
LOCK = "assets.lock.json"
PREFIX = "AS_"                   # asset collections


def log(*a):
    print("[modeling]", *a, flush=True)


# ------------------------------------------------------------------ the asset list (pure Python)
def load_assets(src):
    """{name: entry} from a project module (its ASSETS), a .py path or a .json file."""
    if isinstance(src, dict):
        return dict(src)
    if hasattr(src, "ASSETS"):
        return dict(src.ASSETS)
    if str(src).endswith(".json"):
        return json.load(open(src))
    import importlib.util
    spec = importlib.util.spec_from_file_location("wk_assets_src", src)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
    spec.loader.exec_module(mod)
    if not hasattr(mod, "ASSETS"):
        raise SystemExit(f"{src}: no ASSETS table")
    return dict(mod.ASSETS)


def project_plugins(src):
    """[the plugins.py next to an asset list] when there is one: the video's own plug-ins (its props and sets)."""
    if not isinstance(src, str):
        return []
    p = os.path.join(os.path.dirname(os.path.abspath(src)), "plugins.py")
    return [p] if os.path.exists(p) else []


def role_of(entry):
    return ROLES.get(entry.get("role", "prop"), ROLES["prop"])


def validate(assets, registry=None):
    """Problems of an asset list (strings): unknown plug-ins, bad params, roles, dims."""
    from . import registry as R
    reg = registry or R
    errs = []
    for name, e in assets.items():
        if not isinstance(e, dict) or "plugin" not in e:
            errs.append(f"{name}: needs a 'plugin'")
            continue
        unknown = set(e) - {"plugin", "params", "size", "dims", "role", "screen_px", "enhance", "tags", "note",
                            "review_frame"}
        errs += [f"{name}: unknown key {k!r}" for k in sorted(unknown)]
        if e.get("role", "prop") not in ROLES:
            errs.append(f"{name}: role {e.get('role')!r} (one of {', '.join(ROLES)})")
        if not reg.exists(e["plugin"]):
            errs.append(f"{name}: no plug-in {e['plugin']!r} (load its kit)")
            continue
        p = reg.get(e["plugin"])
        if p.kind not in ("builder", "step"):
            errs.append(f"{name}: {e['plugin']} is a {p.kind}, not a builder or step")
        if p.kind == "builder" and not e.get("size"):
            errs.append(f"{name}: builder {e['plugin']} needs a size [x, y, z]")
        _, perr, _w = reg.validate(e["plugin"], dict(e.get("params") or {}))
        errs += [f"{name}: {m}" for _p, m in perr]
        for k in ("size", "dims"):
            v = e.get(k)
            if v is not None and (len(v) != 3 or min(v) <= 0):
                errs.append(f"{name}: {k} must be 3 positive numbers")
        for k in set(e.get("enhance") or {}) - set(ENHANCE):
            errs.append(f"{name}: unknown enhance key {k!r}")
    return errs


def lock_path(project_dir):
    return os.path.join(project_dir, LOCK)


def read_lock(project_dir):
    try:
        return json.load(open(lock_path(project_dir)))
    except (OSError, ValueError):
        return {}


def approve(project_dir, refs, note=""):
    """Pin library units (model/<name>@v or <name>: the latest version) as the video's approved assets."""
    from . import library as lib
    lock = read_lock(project_dir)
    for ref in refs:
        r = ref if ref.startswith("model/") else f"model/{ref}"
        it = lib.get(r)
        lock[it["name"]] = {"ref": f"model/{it['name']}@{it['version']}", "approved": time.strftime("%Y-%m-%d %H:%M"),
                            "qa": (it.get("params") or {}).get("qa_verdict"), "note": note}
    with open(lock_path(project_dir), "w") as fh:
        json.dump(lock, fh, indent=1, sort_keys=True)
    return lock


def texel_need(entry, dims):
    """Texture pixels per metre the asset needs at its largest on-screen size (its height fills screen_px)."""
    px = entry.get("screen_px") or role_of(entry)["screen_px"]
    return px / max(1e-3, max(dims))


# ------------------------------------------------------------------ building (Blender)
class AssetCtx:
    """The context a plug-in gets when an asset is built on its own (no shot)."""

    def __init__(self, name):
        self.name, self.keys, self.results, self.heroes, self.cfg = name, None, {}, {}, {}
        self.span, self.fps, self.quality, self.seg, self.step = (0.0, 1.0), 30, "asset", None, {"id": name}
        self.step_id = name

    @property
    def scene(self):
        import bpy
        return bpy.context.scene

    def log(self, *a):
        log(f"[{self.name}]", *a)

    def rng(self, seed=0):
        import random
        return random.Random(seed)

    def obj(self, v):
        import bpy
        if v is None or isinstance(v, bpy.types.Object):
            return v
        if isinstance(v, dict):
            for k in ("object", "hero", "root"):
                if k in v:
                    return self.obj(v[k])
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], bpy.types.Object):
            return v[0]
        return bpy.data.objects.get(v) if isinstance(v, str) else None


def build(name, entry):
    """Run the asset's plug-in in the current scene; every object it made goes into collection AS_<name>."""
    import bpy
    from . import registry as R
    p = R.get(entry["plugin"])
    params, errs, _w = R.validate(entry["plugin"], dict(entry.get("params") or {}))
    if errs:
        raise ValueError(f"{name}: " + "; ".join(m for _p, m in errs))
    before = set(bpy.data.objects)
    ctx = AssetCtx(name)
    if p.kind == "builder":
        res = p.fn(ctx, tuple(entry["size"]), **params)
    else:
        res = p.fn(ctx, **params)
    made = [o for o in bpy.data.objects if o not in before]
    roots = result_objects(res)
    if not roots:                                   # nothing returned: everything the call made
        log(f"{name}: {entry['plugin']} returned no object: the asset is every object it made ({len(made)})")
        roots = made
    members = []
    for o in roots:                                 # the result and its children; kit caches and prototypes made on
        for x in [o] + list(o.children_recursive):  # the side stay where the kit keeps them
            if x not in members:
                members.append(x)
    col = bpy.data.collections.new(f"{PREFIX}{name}")
    bpy.context.scene.collection.children.link(col)
    madeset = set(made)
    for o in members:
        if o in madeset:                             # made by this call: moved into the asset
            for c in list(o.users_collection):
                c.objects.unlink(o)
        if o.name not in col.objects:
            col.objects.link(o)
    col["wk_asset"] = name
    col["wk_plugin"] = entry["plugin"]
    log(f"{name}: {len(members)} object(s) from {entry['plugin']} ({len(made) - len(madeset & set(members))} kit "
        f"helper(s) left out)")
    return col


def result_objects(res):
    """The Blender objects of a plug-in result: an object, a collection's objects, a hero (.obj), or any nesting
    of lists, tuples and dicts of them."""
    import bpy
    out = []

    def walk(v, depth=0):
        if depth > 4 or v is None:
            return
        if isinstance(v, bpy.types.Object):
            out.append(v)
        elif isinstance(v, bpy.types.Collection):
            out.extend(v.all_objects)
        elif hasattr(v, "obj") and isinstance(getattr(v, "obj"), bpy.types.Object):
            out.append(v.obj)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x, depth + 1)
        elif isinstance(v, (list, tuple, set)):
            for x in v:
                walk(x, depth + 1)
    walk(res)
    seen, uniq = set(), []
    for o in out:
        if o.name not in seen:
            seen.add(o.name)
            uniq.append(o)
    return uniq


def _meshes(col):
    return [o for o in col.all_objects if o.type == "MESH" and o.data is not None and len(o.data.polygons)]


def bounds(col):
    """World (min, max) corners of the collection's meshes."""
    from mathutils import Vector
    lo, hi = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
    for o in _meshes(col):
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


def _edge_geometry(me):
    """numpy arrays: per edge (signed dihedral angle deg: + convex, - concave; NaN for boundary/non-manifold), edge
    length; per vertex positions."""
    import numpy as np
    nv, ne, nf = len(me.vertices), len(me.edges), len(me.polygons)
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(nv, 3)
    ev = np.empty(ne * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(ne, 2)
    fn = np.empty(nf * 3, np.float64)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(nf, 3)
    fc = np.empty(nf * 3, np.float64)
    me.polygons.foreach_get("center", fc)
    fc = fc.reshape(nf, 3)
    faces_of = [[] for _ in range(ne)]
    key_to_edge = {tuple(sorted(e)): i for i, e in enumerate(ev.tolist())}
    for p in me.polygons:
        for k in p.edge_keys:
            i = key_to_edge.get(k)
            if i is not None:
                faces_of[i].append(p.index)
    ang = np.full(ne, np.nan)
    for i, fs in enumerate(faces_of):
        if len(fs) != 2:
            continue
        a, b = fs
        c = float(np.clip(np.dot(fn[a], fn[b]), -1.0, 1.0))
        d = math.degrees(math.acos(c))
        convex = np.dot(fc[b] - fc[a], fn[a]) < 0
        ang[i] = d if convex else -d
    length = np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)
    return ang, length, ev, co, faces_of


MIN_EDGE_FRAC = 0.01     # razor edges shorter than this share of the mesh's size are too small to read


def hard_share(me, hard_deg=HARD_DEG, min_frac=MIN_EDGE_FRAC):
    """Share of the edge length that is a razor edge (dihedral above hard_deg), counting only edges at least
    min_frac of the mesh's largest dimension long (a rope's end caps and folded corners are not what reads)."""
    import numpy as np
    ang, length, ev, co, _ = _edge_geometry(me)
    if not len(length):
        return 0.0
    size = float((co.max(0) - co.min(0)).max()) if len(co) else 0.0
    keep = length >= min_frac * size
    tot = float(length[keep].sum()) or 1.0
    return float(length[keep & (np.nan_to_num(np.abs(ang)) > hard_deg)].sum()) / tot


def signed_volume(me):
    """Signed volume of a mesh (m3, object space): negative for a closed mesh whose normals point inside."""
    vol = 0.0
    for p in me.polygons:
        vs = [me.vertices[i].co for i in p.vertices]
        for k in range(1, len(vs) - 1):
            vol += vs[0].dot(vs[k].cross(vs[k + 1])) / 6.0
    return vol


def closed_volume(me):
    """(signed volume, closed faces) of the closed parts of a mesh only (connected components whose every edge has
    exactly two faces): a fracture piece is a closed core under an open scan skin, whose open faces make the whole
    mesh's signed volume meaningless (one read -0.003 m3 and failed as inverted, 2026-12-07)."""
    from collections import defaultdict
    edge_faces = defaultdict(list)
    for p in me.polygons:
        for ek in p.edge_keys:
            edge_faces[ek].append(p.index)
    parent = list(range(len(me.polygons)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for fs in edge_faces.values():
        for f in fs[1:]:
            a, b = find(fs[0]), find(f)
            if a != b:
                parent[a] = b
    bad = {find(fs[0]) for fs in edge_faces.values() if len(fs) != 2}
    vol, n = 0.0, 0
    for p in me.polygons:
        if find(p.index) in bad:
            continue
        n += 1
        vs = [me.vertices[i].co for i in p.vertices]
        for k in range(1, len(vs) - 1):
            vol += vs[0].dot(vs[k].cross(vs[k + 1])) / 6.0
    return vol, n


def open_share(me):
    """Share of edges that are open or non-manifold (not exactly two faces)."""
    import numpy as np
    ang, *_ = _edge_geometry(me)
    return float(np.isnan(ang).sum()) / max(1, len(ang))


def fix_normals(ob):
    """A closed mesh wound inside out (negative signed volume) gets its faces reversed. Returns True when fixed.
    An enclosure (tagged wk_enclosure: a room shell, a corridor the camera travels inside) faces in on purpose."""
    import bmesh
    me = ob.data
    if ob.get("wk_enclosure"):
        return False
    if len(me.polygons) < 4 or open_share(me) > 0.05 or signed_volume(me) >= 0:
        return False
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return True


def smooth(ob, angle_deg):
    """Smooth shading with sharp edges above angle_deg, for a mesh that is entirely flat shaded."""
    me = ob.data
    if any(p.use_smooth for p in me.polygons):
        return False
    me.shade_smooth()
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(angle_deg))
    return True


def bevel(ob, cfg, size):
    """Bevel the hard edges of a hard-surface mesh (applied into its data). Skips: meshes with deformers or geometry
    nodes, scans/sculpts (MAX_BEVEL_FACES), meshes with no razor edges, meshes already bevelled."""
    import bpy
    me = ob.data
    if any(m.type in ("ARMATURE", "NODES", "BEVEL", "SUBSURF", "MULTIRES") for m in ob.modifiers):
        return False
    if me.shape_keys is not None or me.get("wk_bevelled") or me.get("wk_folded"):   # keys lost; own bevel; creases
        return False
    if len(me.polygons) > MAX_BEVEL_FACES or hard_share(me) < 0.05:
        return False
    w = max(cfg["bevel_min"], min(cfg["bevel_max"], cfg["bevel_frac"] * min(size)))
    m = ob.modifiers.new("wk_bevel", "BEVEL")
    m.width, m.segments, m.limit_method = w, 2, "ANGLE"
    m.angle_limit = math.radians(cfg["bevel_angle"])
    m.use_clamp_overlap, m.harden_normals = True, False
    m.profile = 0.6
    # apply ours alone, into the base mesh; the object's other modifiers stay on top of the bevelled base
    dg = bpy.context.evaluated_depsgraph_get()
    keep = [mm for mm in ob.modifiers if mm.name != m.name]      # (Blender wrappers: never compare with `is`)
    states = [(mm, mm.show_viewport) for mm in keep]
    for mm in keep:
        mm.show_viewport = False                        # evaluate the bevel alone on the base mesh
    dg.update()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    for mm, v in states:
        mm.show_viewport = v
    ob.modifiers.remove(ob.modifiers[m.name])
    old = ob.data
    new.name = old.name
    new["wk_bevelled"] = True
    old.user_remap(new)                                  # every object sharing the mesh gets the bevelled one
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return True


def wear_attributes(ob):
    """Point attributes "wk_wear" (0..1, convex edges: where use rubs paint and stone) and "wk_cavity" (0..1,
    creases: where dirt and shadow sit), from the dihedral angles around each vertex, softened once."""
    import numpy as np
    me = ob.data
    ang, length, ev, co, _ = _edge_geometry(me)
    nv = len(me.vertices)
    wear, cav = np.zeros(nv), np.zeros(nv)
    a = np.nan_to_num(ang)
    vx = np.clip(a / 90.0, 0, 1)
    cc = np.clip(-a / 90.0, 0, 1)
    for k in (0, 1):
        np.maximum.at(wear, ev[:, k], vx)
        np.maximum.at(cav, ev[:, k], cc)
    nb_w, nb_c, cnt = np.zeros(nv), np.zeros(nv), np.zeros(nv)        # one smoothing pass over neighbours
    for k, j in ((0, 1), (1, 0)):
        np.add.at(nb_w, ev[:, k], wear[ev[:, j]])
        np.add.at(nb_c, ev[:, k], cav[ev[:, j]])
        np.add.at(cnt, ev[:, k], 1)
    cnt = np.maximum(cnt, 1)
    wear = 0.5 * wear + 0.5 * nb_w / cnt
    cav = 0.5 * cav + 0.5 * nb_c / cnt
    for nm, vals in (("wk_wear", wear), ("wk_cavity", cav)):
        at = me.attributes.get(nm) or me.attributes.new(nm, "FLOAT", "POINT")
        at.data.foreach_set("value", vals.astype(np.float32))
    return float(wear.mean()), float(cav.mean())


def wear_material(mat, edge_lighten, cavity_darken):
    """Read wk_wear / wk_cavity in `mat`: Base Color lightened on worn edges, darkened in creases, rougher in
    creases. Idempotent (tagged); a mesh without the attributes renders exactly as before (attributes read 0)."""
    if mat is None or not mat.use_nodes or mat.get("wk_wear_nodes"):
        return False
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False
    N, L = nt.nodes, nt.links
    wa, ca = N.new("ShaderNodeAttribute"), N.new("ShaderNodeAttribute")
    wa.attribute_type = ca.attribute_type = "GEOMETRY"
    wa.attribute_name, ca.attribute_name = "wk_wear", "wk_cavity"
    base_in = bsdf.inputs["Base Color"]
    src = base_in.links[0].from_socket if base_in.is_linked else None
    lighten = N.new("ShaderNodeMix")
    lighten.data_type, lighten.blend_type = "RGBA", "SCREEN"
    darken = N.new("ShaderNodeMix")
    darken.data_type, darken.blend_type = "RGBA", "MULTIPLY"
    fw, fc = N.new("ShaderNodeMath"), N.new("ShaderNodeMath")
    fw.operation = fc.operation = "MULTIPLY"
    fw.inputs[1].default_value, fc.inputs[1].default_value = edge_lighten, cavity_darken
    L.new(wa.outputs["Fac"], fw.inputs[0])
    L.new(ca.outputs["Fac"], fc.inputs[0])
    L.new(fw.outputs[0], lighten.inputs["Factor"])
    if src is not None:
        L.new(src, lighten.inputs["A"])
    else:
        lighten.inputs["A"].default_value = base_in.default_value
    lighten.inputs["B"].default_value = (1.0, 1.0, 1.0, 1.0)
    L.new(lighten.outputs["Result"], darken.inputs["A"])
    darken.inputs["B"].default_value = (0.25, 0.22, 0.2, 1.0)
    L.new(fc.outputs[0], darken.inputs["Factor"])
    L.new(darken.outputs["Result"], base_in)
    rough = bsdf.inputs["Roughness"]
    if not rough.is_linked:
        add = N.new("ShaderNodeMath")
        add.operation, add.use_clamp = "MULTIPLY_ADD", True
        L.new(ca.outputs["Fac"], add.inputs[0])
        add.inputs[1].default_value = 0.3
        add.inputs[2].default_value = rough.default_value
        L.new(add.outputs[0], rough)
    for n in nt.nodes:
        if n in (wa, ca, lighten, darken, fw, fc) or (n.type == "MATH" and n.operation == "MULTIPLY_ADD" and
                                                       any(lk.from_node == ca for lk in n.inputs[0].links)):
            n.label = "wk_wear"
    mat["wk_wear_nodes"] = True
    return True


def make_lods(col, ratios=LOD_RATIOS):
    """Collections <col>~L25, <col>~L8: copies of col's meshes decimated (shared data per mesh and ratio), other
    objects linked as they are. Returns the LOD collections."""
    import bpy
    out = []
    for r in ratios:
        tag = f"~L{int(round(r * 100))}"
        lc = bpy.data.collections.get(col.name + tag) or bpy.data.collections.new(col.name + tag)
        for k in col.keys():
            lc[k] = col[k]
        lc["wk_lod"], lc["wk_lod_of"] = r, col.name
        for o in col.objects:
            if o.type == "MESH" and o.data is not None and len(o.data.polygons) > 64:
                me = bpy.data.meshes.get(o.data.name + tag)
                if me is None:
                    tmp = bpy.data.objects.new("_wk_lod", o.data)
                    bpy.context.scene.collection.objects.link(tmp)
                    d = tmp.modifiers.new("d", "DECIMATE")
                    d.ratio = r
                    dg = bpy.context.evaluated_depsgraph_get()
                    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True,
                                                         depsgraph=dg)
                    me.name = o.data.name + tag
                    bpy.data.objects.remove(tmp, do_unlink=True)
                lo = o.copy()
                lo.data = me
                lo.name = o.name + tag
                lc.objects.link(lo)
            else:
                lc.objects.link(o)
        out.append(lc)
    return out


def enhance(col, entry):
    """The deepening passes on an asset collection; returns what was done (for the report)."""
    cfg = dict(ENHANCE, **(entry.get("enhance") or {}))
    lo, hi = bounds(col)
    size = tuple(max(1e-3, h - l) for l, h in zip(lo, hi))
    done = {"normals": [], "smoothed": 0, "bevelled": 0, "wear": 0, "materials": 0}
    seen = set()
    for o in _meshes(col):
        if o.data.name in seen:                             # a shared mesh (books, cases) is deepened once
            continue
        seen.add(o.data.name)
        # the bevel follows the piece's own size: in a set, a 3 cm book must not get the room's 2.5 cm bevel
        size = tuple(max(1e-3, d) for d in o.dimensions) if len(col.all_objects) > 1 else size
        if fix_normals(o):                                  # inside-out solids first (bevel and wear read normals)
            done["normals"].append(o.name)
        if cfg["smooth"] and smooth(o, cfg["smooth_angle"]):
            done["smoothed"] += 1
        hard_surface = len(o.data.polygons) <= MAX_BEVEL_FACES
        if cfg["bevel"] and (cfg["bevel"] != "auto" or hard_surface) and bevel(o, cfg, size):
            done["bevelled"] += 1
        if cfg["wear"] and len(o.data.vertices) <= 2_000_000:
            wear_attributes(o)
            done["wear"] += 1
            for ms in o.material_slots:
                if wear_material(ms.material, cfg["edge_lighten"], cfg["cavity_darken"]):
                    done["materials"] += 1
    if cfg["lods"]:
        done["lods"] = [c.name for c in make_lods(col)]
    return done


# ------------------------------------------------------------------ QA (numbers)
def _images(mat):
    if mat is None or not mat.use_nodes:
        return []
    out = []
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            out.append(n.image)
        if n.type == "GROUP" and n.node_tree is not None:
            out += [m.image for m in n.node_tree.nodes if m.type == "TEX_IMAGE" and m.image is not None]
    return out


def _uv_images(mat):
    """Image texture nodes that read UV coordinates (vector input unlinked, or fed by a UV Map node or the Texture
    Coordinate node's UV output, possibly through a Mapping node); box / object / generated mapping needs no UVs."""
    if mat is None or not mat.use_nodes:
        return []
    out = []
    for n in mat.node_tree.nodes:
        if n.type != "TEX_IMAGE" or n.image is None:
            continue
        v = n.inputs.get("Vector")
        if v is None or not v.is_linked:
            if n.projection != "BOX":
                out.append(n.image)
            continue
        lk = v.links[0]
        while lk.from_node.type == "MAPPING" and lk.from_node.inputs["Vector"].is_linked:
            lk = lk.from_node.inputs["Vector"].links[0]
        if lk.from_node.type == "UVMAP" or (lk.from_node.type == "TEX_COORD" and lk.from_socket.name == "UV"):
            out.append(n.image)
    return out


def _flat(mat):
    """A material with no texture, no bump / normal / displacement input and a constant base colour."""
    if mat is None or not mat.use_nodes:
        return True
    types = {n.type for n in mat.node_tree.nodes if n.label != "wk_wear"}     # our wear nodes add no detail
    if types & {"TEX_IMAGE", "TEX_NOISE", "TEX_VORONOI", "TEX_MUSGRAVE", "TEX_WAVE", "BUMP", "NORMAL_MAP",
                "DISPLACEMENT", "ATTRIBUTE", "TEX_GRADIENT", "TEX_MAGIC", "VALTORGB", "GROUP"}:
        return False
    return uniform_albedo(mat)


def self_evident(mat):
    """Materials whose look is light, reflection or refraction, not their colour: emissive (neon, a moon, a lamp),
    mirror-like metal, glass and water (a Principled transmission, or a Glass / Refraction shader: rain), materials tagged wk_glossy (still water, a polished floor: a mirror on
    purpose), and volumes (haze, mist: no surface at all). The flat / uniform checks leave them alone."""
    if mat is None or not mat.use_nodes:
        return False
    if mat.get("wk_glossy"):                             # a mirror on purpose: its look is reflection
        return True
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is not None and not out.inputs["Surface"].is_linked and out.inputs["Volume"].is_linked:
        return True
    b = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None:                                        # glass / refraction shaders: water in the air (rain), panes
        return any(n.type in ("EMISSION", "BSDF_GLASS", "BSDF_REFRACTION") for n in mat.node_tree.nodes)

    def val(nm):
        sk = b.inputs.get(nm)
        if sk is None:
            return 0.0
        if not sk.is_linked:
            return float(sk.default_value)
        src = sk.links[0].from_node
        if src.label == "wk_wear" and src.type == "MATH":       # our wear pass: its base value is input 2
            return float(src.inputs[2].default_value)
        return 1.0
    return (val("Emission Strength") > 0.5 or (val("Metallic") > 0.8 and val("Roughness") < 0.15)
            or val("Transmission Weight") > 0.5)


def uniform_albedo(mat):
    """True when the Base Color is one constant colour (nothing but our wear mixes feeds it): bump alone still reads
    as plastic (the pyramid's clay jars, 2026-12-05 review)."""
    if mat is None or not mat.use_nodes:
        return True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return True
    link = bsdf.inputs["Base Color"].links[0] if bsdf.inputs["Base Color"].is_linked else None
    while link is not None and link.from_node.label == "wk_wear":         # look through the wear mixes
        a = link.from_node.inputs.get("A")
        link = a.links[0] if a is not None and a.is_linked else None
    return link is None


_MEDIAN = {}


def _image_median(img):
    """Median of an image's first channel (a roughness map), sampled; cached per image."""
    import numpy as np
    if img.name in _MEDIAN:
        return _MEDIAN[img.name]
    if img.colorspace_settings.name != "Non-Color":
        img.colorspace_settings.name = "Non-Color"
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    v = float(np.median(px[0::4][::7])) if px.size else 0.5
    _MEDIAN[img.name] = v
    return v


def _socket_value(sock, depth=0):
    """The typical value reaching a float socket: its constant, an image map's median, an Add / Multiply of those,
    our wear pass's base; None when unknown (procedural)."""
    if not sock.is_linked:
        v = sock.default_value
        return float(v) if isinstance(v, float) else float(v[0])
    if depth > 6:
        return None
    n = sock.links[0].from_node
    if n.type == "TEX_IMAGE" and n.image is not None:
        return _image_median(n.image)
    if n.type == "MATH":
        if n.label == "wk_wear":
            return float(n.inputs[2].default_value)
        a, b = (_socket_value(i, depth + 1) for i in n.inputs[:2])
        if a is None or b is None:
            return None
        r = {"ADD": a + b, "MULTIPLY": a * b, "SUBTRACT": a - b, "MAXIMUM": max(a, b),
             "MINIMUM": min(a, b)}.get(n.operation)
        return None if r is None else (max(0.0, min(1.0, r)) if n.use_clamp else r)
    if n.type in ("SEPARATE_COLOR", "SEPRGB", "RGBTOBW"):
        return _socket_value(n.inputs[0], depth + 1)
    if n.type == "MAP_RANGE":
        return None
    return None


def roughness(mat):
    """The material's typical roughness (see _socket_value), None if unknown."""
    if mat is None or not mat.use_nodes:
        return None
    b = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    return None if b is None else _socket_value(b.inputs["Roughness"])


def _volume_only(mat):
    """A material with a volume and no surface (haze, mist): rays and eyes pass through it."""
    if mat is None or not mat.use_nodes:
        return False
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    return out is not None and not out.inputs["Surface"].is_linked and out.inputs["Volume"].is_linked


def review_void(col, rows=9, cols=16, far=200.0):
    """{camera: {"void": share of its view that looks into nothing, "stand_in": share that sees only a stand-in
    (wk_stand_in, e.g. interiors.vista)}} for a set's review cameras (wk_review_cam): rays through a grid of the
    frame against the set alone (`col`; the other top-level collections are disabled meanwhile, as the sheet renders
    it: another asset built into the same file, the previous zone's stand-in for its next room, stands exactly where
    this set is and failed the escher room's review cameras at 83% stand-in, 2026-12-07; skipping its hits let the
    rays slip past the set's own walls, coplanar with it, into the void) and through volumes (haze is no surface).
    A view into the void renders the world colour (the loop-room library's exit view: a flat grey frame through a
    doorway whose next room was not built, 2026-12-06); a view of mostly stand-in reviews nothing of the set (the
    same camera, 1 m from the doorway)."""
    import bpy
    sc = bpy.context.scene
    cams = [o for o in col.all_objects if o.type == "CAMERA" and o.get("wk_review_cam")]
    if not cams:
        return {}
    others = [c for c in sc.collection.children if c is not col and not c.hide_viewport]
    for c in others:
        c.hide_viewport = True
    try:
        return _review_void(sc, cams, rows, cols, far)
    finally:
        for c in others:
            c.hide_viewport = False
        bpy.context.view_layer.update()


def _review_void(sc, cams, rows, cols, far):
    import bpy
    from mathutils import Vector
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for cam in cams:
        r = sc.render
        aspect = 9 / 16 if cam.data.sensor_fit == "VERTICAL" else r.resolution_x / max(1, r.resolution_y)
        frame = cam.data.view_frame(scene=sc)                       # corners at z = -d in camera space
        xs = [v.x for v in frame]
        ys = [v.y for v in frame]
        d = -frame[0].z
        hw, hh = (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2
        if cam.data.sensor_fit == "VERTICAL":
            hw = hh * aspect
        mw = cam.matrix_world
        o = mw.translation
        miss = tot = stand = 0
        for i in range(rows):
            for j in range(cols):
                v = Vector(((2 * (i + 0.5) / rows - 1) * hw, (2 * (j + 0.5) / cols - 1) * hh, -d))
                dr = (mw.to_3x3() @ v).normalized()
                p, left, hit = o.copy(), far, False
                for _ in range(8):                                # look through volumes
                    ok, loc, _n, _i, ob, _m = sc.ray_cast(dg, p, dr, distance=left)
                    if not ok:
                        break
                    mats = [ms.material for ms in ob.material_slots] if ob else []
                    if mats and all(_volume_only(m) for m in mats):
                        left -= (loc - p).length + 1e-3
                        p = loc + dr * 1e-3
                        continue
                    hit = True
                    stand += bool(ob is not None and (ob.get("wk_stand_in") or
                                                      (ob.parent is not None and ob.parent.get("wk_stand_in"))))
                    break
                tot += 1
                miss += not hit
        out[cam.name] = {"void": miss / max(1, tot), "stand_in": stand / max(1, tot)}
    return out


def emission_white_out(col, frames=120, pct=0.85, scene=None):
    """[(material, strength, displayed saturation, is_neon)] of coloured emissive materials in `col` (a neon colour, or an
    unlinked emission colour of input saturation 0.5+, displaying 0.55+ when dim; a stained glass's palette; not a
    material tagged wk_hot, white-hot on purpose like a flame) that the camera sees washed out:
    displayed saturation under neon.MIN_SAT through the scene's own view transform (neon.saturation, OCIO) at the
    camera strength (neon.strength_path: its value, or its loop driver's `pct` percentile over one period, what
    each pulse shows, not a brief flash). The first neon tunnel passed a strength rule at 2.5..9.5 and rendered
    white (2026-12-06): the measure is the displayed colour, not a number."""
    import re
    from . import loops, neon
    out, seen, fit_cache = [], set(), {}
    for o in _meshes(col):
        for slot in o.material_slots:
            m = slot.material
            if m is None or m.name in seen or not m.use_nodes:
                continue
            seen.add(m.name)
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if b is None or m.get("wk_hot"):                           # white-hot on purpose: a flame, a filament
                continue
            ec = b.inputs["Emission Color"]
            c = m.get("wk_neon") or (None if ec.is_linked else ec.default_value[:3])
            core = float(m.get("wk_neon_core", 0.0))
            pal = [tuple(x) for x in (m.get("wk_emit_palette") or [])]      # a textured emission's colours
            if pal:                                                    # judged by its palest-turning saturated one
                cand = [x for x in pal if max(x) > 0 and 1 - min(x) / max(x) >= 0.5
                        and neon.saturation(x, 0.05, 0.0, scene) >= 0.55]
                c = min(cand, key=lambda x: fit_cache.setdefault(x, neon.fit_strength(x, scene=scene)), default=None)
            if not c or max(c) <= 0 or 1 - min(c) / max(c) < 0.5:
                continue
            if neon.saturation(c, 0.05, core, scene) < 0.55:           # pale on purpose: not a neon colour
                continue
            path = neon.strength_path(m)
            drv = m.node_tree.nodes.get(neon.DRIVE)
            if drv is not None:
                strength = drv.outputs[0].default_value
            else:
                st = b.inputs["Emission Strength"]
                if st.is_linked:
                    continue
                strength = st.default_value
            ad = m.node_tree.animation_data
            fc = next((d for d in (ad.drivers if ad else []) if d.data_path == path), None)
            per = re.search(r"\(frame-(-?\d+)\)/(\d+)\)", fc.driver.expression) if fc is not None else None
            if per:                                                    # a loop driver: one period, sampled
                start, N = int(per.group(1)), int(per.group(2))
                vals = [v for i in range(frames) if (v := loops._driver_value(fc, start + i * N / frames)) is not None]
                if vals:
                    strength = sorted(vals)[min(len(vals) - 1, int(pct * len(vals)))]
            sat = neon.saturation(c, strength, core, scene)
            if strength > 0 and sat < neon.MIN_SAT:
                out.append((m.name, strength, sat, bool(m.get("wk_neon"))))
    return out


def floor_gloss(col, min_area=3.0, max_rough=0.2):
    """[(material, upward area m2, roughness)] of large floor-like surfaces whose roughness is under max_rough: they
    mirror every light like glass (the library's parquet scan, roughness 0.1, 2026-12-06). Glass, water and metals
    (self-evident) and materials tagged wk_glossy (a wet street, a polished stage, on purpose) are left out."""
    area = {}
    for o in _meshes(col):
        if o.get("wk_stand_in"):
            continue
        n3 = o.matrix_world.to_3x3()
        sc_ = abs(o.matrix_world.determinant()) ** (2 / 3)
        for p in o.data.polygons:
            if (n3 @ p.normal).normalized().z < 0.9:
                continue
            mat = o.material_slots[p.material_index].material if o.material_slots else None
            if mat is not None:
                area[mat] = area.get(mat, 0.0) + p.area * sc_
    out = []
    for mat, a in area.items():
        if a < min_area or mat.get("wk_glossy") or self_evident(mat):
            continue
        r = roughness(mat)
        if r is not None and r < max_rough:
            out.append((mat.name, round(a, 1), round(r, 3)))
    return out


def _instanced(col):
    """Objects outside `col` that its Geometry Nodes instance (Object Info nodes): hidden prototypes count too."""
    out = {}
    for o in col.all_objects:
        for md in o.modifiers:
            if md.type != "NODES" or md.node_group is None:
                continue
            for n in md.node_group.nodes:
                if n.type == "OBJECT_INFO" and not n.inputs["Object"].is_linked:
                    ob = n.inputs["Object"].default_value
                    if ob is not None and ob.type == "MESH" and ob.name not in col.all_objects:
                        out[ob.name] = ob
    return list(out.values())


def _emits(m):
    """True when a material emits light (a Principled emission or an Emission shader, strength and colour > 0)."""
    if m is None or not m.use_nodes or m.get("wk_hot"):
        return False
    for n in m.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            st, c = n.inputs["Emission Strength"], n.inputs["Emission Color"]
        elif n.type == "EMISSION":
            st, c = n.inputs["Strength"], n.inputs["Color"]
        else:
            continue
        if (st.is_linked or st.default_value > 0) and (c.is_linked or max(c.default_value[:3]) > 0):
            return True
    return False


SPECK = 0.02                                   # m: a mesh smaller than this shows no surface, only a point of light


def emissive_specks(col, size=SPECK):
    """[(object, material)] of specks (largest dimension under `size` m, instanced ones included) that glow: dust,
    sparks or motes that emit read as snow or stars wherever the room is dark (the first cathedral review,
    2026-12-06). A speck should be lit (worldkit.interiors.dust_motes), or tagged wk_hot if it burns."""
    out = []
    for o in _meshes(col) + _instanced(col):
        if max(o.dimensions) >= size:
            continue
        for slot in o.material_slots:
            if _emits(slot.material):
                out.append((o.name, slot.material.name))
    return out


def glass_lead(col, most=0.3):
    """[(material, share)] of stained glass whose lead covers more than `most` of it (m["wk_came_cover"], from
    lookdev.stained_glass): panes shrunk to shards on black (the first cathedral review, 2026-12-06)."""
    seen = {}
    for o in _meshes(col):
        for slot in o.material_slots:
            m = slot.material
            if m is not None and m.get("wk_came_cover") is not None and m.name not in seen:
                seen[m.name] = float(m["wk_came_cover"])
    return [(n, c) for n, c in sorted(seen.items()) if c > most]


def qa(col, entry):
    """[{kind, object, value, hint, severity}] for one asset collection (LOD0)."""
    import numpy as np
    rows = []

    def add(kind, ob, value, hint, sev="warn"):
        rows.append({"kind": kind, "object": ob, "value": value, "hint": hint, "severity": sev})

    lo, hi = bounds(col)
    dims = [round(h - l, 3) for l, h in zip(lo, hi)]
    want = entry.get("dims") or entry.get("size")
    if want:
        ratio = max(d / max(1e-6, w) for d, w in zip(sorted(dims), sorted(want)))
        ratio_lo = min(d / max(1e-6, w) for d, w in zip(sorted(dims), sorted(want)))
        if ratio > 1.25 or ratio_lo < 0.8:
            add("scale", col.name, f"{dims} m vs {list(want)} m expected", "wrong real size: fix the builder's units "
                "or the asset's dims", "error")
    # the budget is what the GPU stores: a mesh shared by many copies (books, cases) is held once (instanced)
    uniq = {o.data.name: o.data for o in _meshes(col)}
    tris = sum(sum(len(p.vertices) - 2 for p in me.polygons) for me in uniq.values())
    copies = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in _meshes(col))
    budget = role_of(entry)["tris"]
    if tris > budget:
        add("polygons", col.name, f"{tris:,} triangles > {budget:,} ({entry.get('role', 'prop')})",
            "decimate / instance repeated parts / use LODs", "warn")
    elif copies > 10 * budget:
        add("polygons", col.name, f"{copies:,} triangles drawn through instances ({tris:,} stored)",
            "fine for the GPU's memory; LODs if far copies dominate", "info")
    area_by_mat = {}
    total_area = 0.0
    checked = set()
    for o in _meshes(col):
        me = o.data
        for p in me.polygons:                              # every copy counts toward the material areas
            mat = o.material_slots[p.material_index].material if o.material_slots else None
            area_by_mat[mat] = area_by_mat.get(mat, 0.0) + p.area
            total_area += p.area
        if me.name in checked:                             # a shared mesh's geometry is judged once
            continue
        checked.add(me.name)
        ang, length, ev, co, faces_of = _edge_geometry(me)
        open_share = float(np.isnan(ang).sum()) / max(1, len(ang))
        if open_share > 0.05:
            add("open_mesh", o.name, f"{open_share:.0%} of edges open or non-manifold", "fine for cards and cloth; "
                "a solid with holes shows black seams", "info")
        elif len(me.polygons) > 3 and not o.get("wk_enclosure"):   # (an enclosure faces in on purpose)
            vol, n_closed = closed_volume(me)                  # its closed parts: < 0 = inside out
            if n_closed > 3 and vol < 0:
                add("inverted", o.name, f"signed volume {vol:.3f} m3", "normals point inside: recalculate outside",
                    "error")
        hs = hard_share(me)                                # (folded paper / sheet metal: its creases are the design)
        if hs > 0.25 and len(me.polygons) <= MAX_BEVEL_FACES and not me.get("wk_folded"):
            add("razor_edges", o.name, f"{hs:.0%} of edge length is razor sharp (> {HARD_DEG:.0f} deg)",
                "bevel the hard edges (enhance bevel)", "warn")
        if not me.uv_layers and any(_uv_images(ms.material) for ms in o.material_slots):
            add("no_uv", o.name, "image textures read UV coordinates but the mesh has no UV map",
                "unwrap it, or map the textures by object / box projection", "error")
    need = texel_need(entry, dims)
    for mat, a in area_by_mat.items():
        name = mat.name if mat else "(none)"
        if total_area and a / total_area > 0.2 and _flat(mat) and not self_evident(mat):
            add("flat_material", name, f"{a / total_area:.0%} of the surface is one flat colour",
                "give it a texture or procedural detail (it reads as plastic)", "warn")
        for img in _images(mat):
            if img.source == "FILE" and not img.packed_file and not os.path.exists(bpy_abspath(img.filepath)):
                add("missing_image", name, img.filepath, "the texture file is missing", "error")
            elif any(w in img.name.lower() for w in ("checker", "uvgrid", "placeholder", "debug")) or \
                    img.generated_type in ("UV_GRID", "COLOR_GRID") and img.source == "GENERATED":
                add("placeholder", name, img.name, "a debug texture", "error")
    flagged = {r["object"] for r in rows if r["kind"] == "flat_material"}
    roots = [o for o in col.objects if o.parent is None]
    pieces = roots if len(roots) >= EACH_MIN else [None]           # a library is judged piece by piece
    for piece in pieces:
        if piece is not None and piece.type == "MESH" and max(piece.dimensions) < SPECK and not piece.children:
            continue                                               # a speck (dust) has no surface to read
        obs = _meshes(col) if piece is None else [x for x in [piece] + list(piece.children_recursive)
                                                     if x.type == "MESH" and x.data is not None]
        area, tot = {}, 0.0
        for o in obs:
            for p in o.data.polygons:
                mat = o.material_slots[p.material_index].material if o.material_slots else None
                area[mat] = area.get(mat, 0.0) + p.area
                tot += p.area
        for mat, a in area.items():
            name = mat.name if mat else "(none)"
            if tot and a / tot > 0.2 and name not in flagged and uniform_albedo(mat) and not self_evident(mat):
                flagged.add(name)
                add("uniform_albedo", piece.name if piece else name, f"{name}: one colour over {a / tot:.0%} of it",
                    "a scanned or procedural colour variation (bump alone reads as plastic)", "warn")
    dens = texel_density(col)
    for name, d in dens.items():
        if d < 0.7 * need:
            add("texture_soft", name, f"{d:.0f} px/m < {need:.0f} px/m needed at {entry.get('screen_px') or role_of(entry)['screen_px']} px on screen",
                "a larger texture or tighter UVs (it blurs up close)", "warn")
    for cam, sh in review_void(col).items():
        if sh["void"] > 0.1:
            add("review_void", cam, f"{sh['void']:.0%} of the view looks into nothing",
                "build what lies beyond (the next room) or a stand-in (worldkit.interiors.vista)", "error")
        if sh["stand_in"] > 0.6:
            add("review_stand_in", cam, f"{sh['stand_in']:.0%} of the view is a stand-in, not the set",
                "move or turn the review camera toward the set", "error")
    for name, strength, sat, is_neon in emission_white_out(col):
        add("neon_white", name, f"a coloured emission displays at {sat:.0%} saturation (strength {strength:.2f})",
            "the view transform turns it white: lower its camera strength under neon.fit_strength(colour) and light "
            "the room with spill (a flash may go white on purpose; a hot lamp may be white)",
            "error" if is_neon else "warn")
    for ob, name in emissive_specks(col):
        add("emissive_speck", ob, f"a speck under 2 cm glows ({name})",
            "glowing dust reads as snow or stars in the dark: light it (interiors.dust_motes), or tag the material "
            "wk_hot if it burns", "warn")
    for name, c in glass_lead(col):
        add("glass_lead", name, f"lead covers {c:.0%} of the glass",
            "the panes shrink to shards: thinner cames or larger panes (lookdev.stained_glass lead, cells)", "warn")
    for name, a, r in floor_gloss(col):
        add("mirror_floor", name, f"{a} m2 of floor at roughness {r}",
            "it mirrors every light like glass: raise its roughness (polyhaven rough_add) or tag the material "
            "wk_glossy if it is wet or polished on purpose", "warn")
    verdict = "fail" if any(r["severity"] == "error" for r in rows) else "warn" if any(r["severity"] == "warn" for r in rows) else "ok"
    return {"rows": rows, "dims": dims, "tris": tris, "texel_need": round(need, 1), "verdict": verdict,
            "density": {k: round(v, 1) for k, v in dens.items()}}


def bpy_abspath(p):
    import bpy
    return bpy.path.abspath(p)


def _box_density(mat):
    """px per metre of a material's box / object-projected images: image width x the Mapping node's scale (the
    projection's repeats per metre); None when it has none."""
    if mat is None or not mat.use_nodes:
        return None
    best = None
    for n in mat.node_tree.nodes:
        if n.type != "TEX_IMAGE" or n.image is None or n.image in _uv_images(mat) or not n.image.size[0]:
            continue
        k = 1.0
        v = n.inputs.get("Vector")
        if v is not None and v.is_linked and v.links[0].from_node.type == "MAPPING":
            sc = v.links[0].from_node.inputs["Scale"].default_value
            k = (abs(sc[0]) + abs(sc[1]) + abs(sc[2])) / 3.0
        d = max(n.image.size[:]) * k
        best = d if best is None else min(best, d)
    return best


def texel_density(col):
    """{material: texture px per metre}: for images mapped by UVs, the largest image width x the square root of UV
    area over world area; for box / object-projected images (no UVs needed), width x repeats per metre."""
    out = {}
    acc = {}
    for o in _meshes(col):
        for ms in o.material_slots:
            d = _box_density(ms.material)
            if d is not None and not _uv_images(ms.material):
                out[ms.material.name] = d
        me = o.data
        if not me.uv_layers:
            continue
        uv = me.uv_layers.active.data
        scale = o.matrix_world.to_scale()
        s2 = abs(scale.x * scale.y * scale.z) ** (2.0 / 3.0)
        for p in me.polygons:
            mat = o.material_slots[p.material_index].material if o.material_slots else None
            imgs = _uv_images(mat)
            if not imgs:
                continue
            pts = [uv[i].uv for i in p.loop_indices]
            a_uv = 0.0
            for k in range(1, len(pts) - 1):
                a_uv += abs((pts[k] - pts[0]).cross(pts[k + 1] - pts[0])) / 2.0
            res = max(max(i.size[:]) if i.size[0] else 0 for i in imgs)
            a = acc.setdefault(mat.name, [0.0, 0.0, res])
            a[0] += a_uv
            a[1] += p.area * s2
    for name, (a_uv, a_w, res) in acc.items():
        if a_w > 0 and res:
            out[name] = res * math.sqrt(a_uv / a_w)
    return out


# ------------------------------------------------------------------ library and use in shots
def save(name, col, entry, report):
    """The asset (LOD0 + LOD collections, materials, node groups, packed images) as library unit model/<name>."""
    import bpy
    from . import library as lib
    from . import registry as R
    cols = [col] + [bpy.data.collections[n] for n in report.get("enhance", {}).get("lods", [])]
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file and img.filepath and os.path.exists(bpy_abspath(img.filepath)):
            img.pack()
    p = R.get(entry["plugin"])
    it = lib.save_blend("model", name, cols, tags=list(entry.get("tags") or []) + [entry.get("role", "prop")],
                        licence=p.licence_of(entry.get("params") or {}),
                        source={"plugin": entry["plugin"], "params": entry.get("params") or {},
                                "size": entry.get("size"), "stage": "worldkit.modeling"},
                        params={"dims": report["qa"]["dims"], "tris": report["qa"]["tris"],
                                "qa_verdict": report["qa"]["verdict"], "role": entry.get("role", "prop"),
                                "collection": col.name, "lods": report.get("enhance", {}).get("lods", [])})
    return f"model/{it['name']}@{it['version']}"


def tag(objs, plugin):
    """Mark what a kit builder made with its plug-in name (the object and its children): the asset stage's live
    deepening finds them in any shot. Returns `objs` unchanged."""
    import bpy
    items = objs if isinstance(objs, (list, tuple)) else [objs]
    for o in items:
        if isinstance(o, bpy.types.Object):
            for x in [o] + list(o.children_recursive):
                x["wk_asset_kind"] = plugin
    return objs


def deepen_live(scene=None, src=None, project_dir=None, log_=None):
    """Shots build their objects with their own parameters (a 14 m or a 34 m boat, a block with its own marked face),
    so one approved unit cannot replace them. Instead, every mesh a kit builder made (tag()) whose plug-in has an
    approved asset in <project>/assets.lock.json gets that asset's deepening: normals, smoothing, bevels, wear.
    Shared mesh data is deepened once. Returns {plugin: meshes deepened}."""
    import bpy
    say = log_ or log
    sc = scene or bpy.context.scene
    project_dir = project_dir or os.environ.get("WORLDKIT_ASSET_DIR")
    src = src or os.environ.get("WORLDKIT_ASSET_LIST")
    lock = read_lock(project_dir) if project_dir else {}
    if not lock or not src:
        return {}
    assets = load_assets(src)
    approved = {}
    for name in lock:
        if name in assets:
            approved.setdefault(assets[name]["plugin"], assets[name])
    done, seen = {}, set()
    for o in sc.objects:
        kind = o.get("wk_asset_kind")
        if kind not in approved or o.type != "MESH" or o.data is None or o.data.name in seen:
            continue
        if o.data.users > 1 and any(m.type == "ARMATURE" for m in o.modifiers):
            continue
        seen.add(o.data.name)
        entry = approved[kind]
        cfg = dict(ENHANCE, **(entry.get("enhance") or {}))
        size = tuple(max(1e-3, d) for d in o.dimensions)
        fix_normals(o)
        if cfg["smooth"]:
            smooth(o, cfg["smooth_angle"])
        if cfg["bevel"] and len(o.data.polygons) <= MAX_BEVEL_FACES:
            bevel(o, cfg, size)
        if cfg["wear"] and len(o.data.vertices) <= 2_000_000:
            wear_attributes(o)
            for ms in o.material_slots:
                wear_material(ms.material, cfg["edge_lighten"], cfg["cavity_darken"])
        done[kind] = done.get(kind, 0) + 1
    if done:
        say(f"live deepening (approved assets): {done}")
    sc["wk_deepened"] = json.dumps(done)
    return done


_PLACED = {}


def unit_ref(name, lock, mode=None):
    """The library unit `place` shows for asset `name`: the approved one (`lock`), or with mode "latest"
    ($WORLDKIT_ASSET_VERSIONS=latest: a preview of the current work, no approval and no paid CPU rebuild on the GPU
    machine) the newest version whose QA did not fail. None when there is none (the asset is then built live)."""
    from . import library as lib
    mode = mode or os.environ.get("WORLDKIT_ASSET_VERSIONS", "approved")
    if mode not in ("approved", "latest"):
        raise ValueError(f"WORLDKIT_ASSET_VERSIONS={mode}: approved or latest")
    if mode == "latest":
        for v in reversed(lib._versions("model", name)):
            if ((lib.get(f"model/{name}@{v}").get("params") or {}).get("qa_verdict")) != "error":
                return f"model/{name}@{v}"
        return None                                      # no unit here at all: built live, never a missing pin
    ent = lock.get(name)
    if ent and not lib.exists(ent["ref"]):
        raise KeyError(f"asset {name}: approved {ent['ref']} is not in the library at {lib.ROOT} (WORLDKIT_LIBRARY / "
                       f"WORLDKIT_DATA: is the engine data there?)")
    return ent["ref"] if ent else None


def _unit_collection(name, project_dir=None):
    """The unit's collection (appended once; unit_ref picks it), or None when there is none."""
    import bpy
    from . import library as lib
    if name in _PLACED:
        return _PLACED[name]
    lock = read_lock(project_dir or os.environ.get("WORLDKIT_ASSET_DIR", os.getcwd()))
    ref = unit_ref(name, lock)
    if not ref:
        return None
    if lock.get(name, {}).get("ref") != ref:
        log(f"{name}: {ref} (WORLDKIT_ASSET_VERSIONS=latest; approved: {lock.get(name, {}).get('ref') or 'none'})")
    lib.load_blend(ref, collection=_hidden_collection())
    col = bpy.data.collections.get(f"{PREFIX}{name}")
    if col is not None:
        for c in list(bpy.context.scene.collection.children):
            if c.name.startswith(f"{PREFIX}{name}"):
                bpy.context.scene.collection.children.unlink(c)
    _PLACED[name] = col
    return col


def _hidden_collection():
    import bpy
    c = bpy.data.collections.get("_wk_assets") or bpy.data.collections.new("_wk_assets")
    return c


def place(name, loc, yaw=0.0, scale=1.0, parent=None, project_dir=None, assets=None, live_kw=None):
    """An instance of approved asset `name` at loc (an empty showing its collection; LOD by apply_lod). When the
    video has no approved version, the asset is built live from its entry in `assets` (logged) and returned."""
    import bpy
    col = _unit_collection(name, project_dir)
    if col is None:
        if not assets or name not in assets:
            raise KeyError(f"asset {name}: not approved in {LOCK} and no entry to build it live")
        log(f"{name}: not approved yet, built live (run the asset stage: job.py --assets)")
        live = build(name, assets[name])
        e = bpy.data.objects.new(f"as_{name}", None)
        bpy.context.scene.collection.objects.link(e)
        bpy.context.scene.collection.children.unlink(live)
        e.instance_type, e.instance_collection = "COLLECTION", live
    else:
        e = bpy.data.objects.new(f"as_{name}", None)
        bpy.context.scene.collection.objects.link(e)
        e.instance_type, e.instance_collection = "COLLECTION", col
    e.location, e.rotation_euler, e.scale = loc, (0.0, 0.0, yaw), (scale,) * 3
    if parent is not None:
        e.parent = parent
    return e


REVIEW_ONLY = ("wk_review_cam", "wk_stand_in")      # what an asset carries only for its own review render


def add_unit(name, project_dir=None, assets=None, drop=()):
    """Asset `name` added to the scene as real objects (its collection linked, not instanced: drivers, lights,
    volumes, loops.check and sceneqa see it as if built here), without what it carries only for its review
    (objects tagged REVIEW_ONLY, plus the project's own tags in `drop`, e.g. a prop the scene places itself).
    The unit is the approved one, or the newest with $WORLDKIT_ASSET_VERSIONS=latest (unit_ref); with none, it is
    built live from `assets` (logged), the same objects. The point: a scene made of rooms the asset stage already
    built loads them in seconds instead of rebuilding them on the render machine's CPU while its GPU waits.
    Returns the collection."""
    import bpy
    from . import library as lib
    tags = tuple(REVIEW_ONLY) + tuple(drop)
    lock = read_lock(project_dir or os.environ.get("WORLDKIT_ASSET_DIR", os.getcwd()))
    ref = unit_ref(name, lock)
    if ref:
        got = lib.load_blend(ref)
        col = next((c for c in got["collections"] if c.name.startswith(f"{PREFIX}{name}")), None)
        if col is None:
            raise KeyError(f"asset {name}: {ref} has no collection {PREFIX}{name}")
        if col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(col)
        if lock.get(name, {}).get("ref") != ref:
            log(f"{name}: {ref} (WORLDKIT_ASSET_VERSIONS=latest; approved: {lock.get(name, {}).get('ref') or 'none'})")
        else:
            log(f"{name}: approved {ref}")
    else:
        if not assets or name not in assets:
            raise KeyError(f"asset {name}: no unit (approved or built) and no entry to build it live")
        log(f"{name}: no unit yet, built live (run the asset stage: job.py --assets)")
        col = build(name, assets[name])
    gone = [o for o in col.all_objects if any(o.get(t) for t in tags)]
    for o in gone:
        bpy.data.objects.remove(o, do_unlink=True)
    if gone:
        log(f"{name}: {len(gone)} review-only object(s) left out")
    return col


def apply_lod(scene=None, px=LOD_PX, samples=6):
    """Swap placed asset instances to their LOD collections by largest on-screen height (px of 1920): below
    px[0] LOD1, below px[1] LOD2. Returns counts per level."""
    import bpy
    from . import agents
    sc = scene or bpy.context.scene
    insts = [o for o in sc.objects if o.instance_type == "COLLECTION" and o.instance_collection is not None
             and o.instance_collection.get("wk_asset") and o.instance_collection.get("wk_lod") is None]
    if not insts:
        return {}
    heights = {}
    for e in insts:
        lo, hi = bounds(e.instance_collection)
        heights[e.name] = max(0.05, hi.z - lo.z)
    hs = agents.screen_heights(sc, insts, samples=samples, height=lambda e: heights[e.name])
    per = [0, 0, 0]
    for e in insts:
        h = hs.get(e.name, 0.0)
        lvl = 0 if h >= px[0] else 1 if h >= px[1] else 2
        per[lvl] += 1
        if lvl:
            tag = f"~L{int(round(LOD_RATIOS[lvl - 1] * 100))}"
            lc = bpy.data.collections.get(e.instance_collection.name + tag)
            if lc is not None:
                e.instance_collection = lc
    log(f"asset LOD: {len(insts)} placed assets -> LOD0/1/2 {per}")
    return {"per_level": per}


# ------------------------------------------------------------------ review sheet (renders: GPU machine)
VIEWS = ((35, 15), (125, 15), (215, 15), (305, 15), (35, 55))     # azimuth, elevation (deg); + one close-up
EACH_MIN, EACH_MAX = 8, 48       # an asset of >= 8 separate pieces (a prop library): one view per piece, at most 48


def studio(scene=None):
    """A neutral studio: grey cyclorama floor, key / fill / rim area lights, a 50 mm camera. Returns the camera."""
    import bpy
    sc = scene or bpy.context.scene
    for o in [o for o in sc.objects if o.get("wk_studio")]:
        bpy.data.objects.remove(o, do_unlink=True)
    from . import prims
    fl = prims.cube("wk_studio_floor", size=1.0, location=(0.0, 0.0, -0.005))
    fl.scale = (200.0, 200.0, 0.01)
    fl["wk_studio"] = True
    m = bpy.data.materials.get("wk_studio_floor") or bpy.data.materials.new("wk_studio_floor")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.32, 0.32, 0.32, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    fl.data.materials.append(m)
    for nm, e, loc in (("key", 900, (4, -4, 6)), ("fill", 250, (-5, -2, 3)), ("rim", 600, (0, 6, 5))):
        ld = bpy.data.lights.new(f"wk_{nm}", "AREA")
        ld.energy, ld.size = e, 4.0
        lo = bpy.data.objects.new(f"wk_{nm}", ld)
        lo["wk_studio"] = True
        sc.collection.objects.link(lo)
        lo.location = loc
        c = lo.constraints.new("TRACK_TO")
        c.target = fl
    cam = bpy.data.objects.new("wk_cam", bpy.data.cameras.new("wk_cam"))
    cam["wk_studio"] = True
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.world = sc.world or bpy.data.worlds.new("wk_world")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.3
    return cam


def frame_view(scene, cam, lo, hi, az, el, closeup=False):
    """Put the camera on an orbit around the bounds so the asset fills ~80 % of a square frame."""
    from mathutils import Vector
    c = (lo + hi) / 2
    r = max(1e-3, (hi - lo).length / 2)
    fov = 2 * math.atan(cam.data.sensor_width / 2 / cam.data.lens)
    dist = r / math.sin(fov / 2) * (0.45 if closeup else 1.1)
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    target = c if not closeup else Vector((c.x + (hi.x - c.x) * 0.5, c.y + (lo.y - c.y) * 0.5, hi.z - (hi.z - lo.z) * 0.2))
    cam.location = target + d * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_start, cam.data.clip_end = dist / 100, dist * 10


def _done(path):
    """A view rendered by an earlier (interrupted) run of the same stage: a complete PNG on disk."""
    try:
        with open(path, "rb") as fh:
            fh.seek(-12, os.SEEK_END)
            return fh.read(12).endswith(b"IEND\xaeB`\x82")
    except OSError:
        return False


REVIEW = (720, 64)          # (px, samples) of a prop's square review views
SET_REVIEW = (1080, 256)    # (width px, samples) of a set's 9:16 review views: the delivery frame, finely sampled
#                             (the GPU idled through 720 px / 64 samples, 3 s a view, in a ~3 min run, 2026-12-06)


def render_views(name, out_dir, res=None, samples=None, dry=False, prefix=""):
    """Render the asset's review views into out_dir/<name>/<prefix>view_<k>.png (GPU; dry: set up only). A set
    seen from inside renders at SET_REVIEW, anything else at REVIEW (res/samples override both)."""
    import bpy
    sc = bpy.context.scene
    col = bpy.data.collections.get(f"{PREFIX}{name}")
    if col is None:
        raise KeyError(f"{name}: no collection {PREFIX}{name} in the file")
    for c in sc.collection.children:                          # only this asset visible
        c.hide_render = c is not col
    if col.name not in sc.collection.children:
        sc.collection.children.link(col)
    col.hide_render = False
    cam = studio(sc)
    r = sc.render
    r.engine = "CYCLES"
    if not dry:
        from . import gpu
        gpu.assert_on_gpu(sc)
    sw, ss = res or SET_REVIEW[0], samples or SET_REVIEW[1]
    res, samples = res or REVIEW[0], samples or REVIEW[1]
    r.resolution_x = r.resolution_y = res
    r.resolution_percentage = 100
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    r.film_transparent = False
    lo, hi = bounds(col)
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    paths = []
    rcams = sorted((o for o in col.all_objects if o.type == "CAMERA" and o.get("wk_review_cam")),
                   key=lambda o: o.name)
    if rcams:                                     # a set seen from inside: its own review cameras, 9:16
        # lit by its own lights, on its own floor: the studio's grey slab (top at z 0) z-fought the room's floor
        # (stripes) and filled every hole in it (a slotted floor's slots read as pale lids), and its 900 W key
        # lit the room from outside (the pillar tide reviews, 2026-12-07)
        for o in sc.objects:
            if o.get("wk_studio") and o.type != "CAMERA":
                o.hide_render = True
        r.resolution_x, r.resolution_y = sw, int(sw * 16 / 9)
        sc.cycles.samples = ss
        for k, c in enumerate(rcams):
            sc.camera = c
            p = os.path.join(out_dir, name, f"{prefix}view_{k:02d}.png")
            paths.append(p)
            if not dry and not _done(p):                      # resumed run: views already rendered stay
                r.filepath = p
                bpy.ops.render.render(write_still=True)
        r.resolution_x = r.resolution_y = res
        sc.cycles.samples = samples
        return paths
    roots = [o for o in col.objects if o.parent is None and (o.type == "MESH" or o.children)]
    if len(roots) >= EACH_MIN:                    # a library of pieces: one framed view per piece
        from mathutils import Vector
        for k, ob in enumerate(sorted(roots, key=lambda o: o.name)[:EACH_MAX]):
            show = {ob} | set(ob.children_recursive)
            for o in col.objects:
                o.hide_render = o not in show and o.parent is None
            pts = [x.matrix_world @ Vector(c) for x in show if x.type == "MESH" for c in x.bound_box]
            if not pts:
                continue
            plo = Vector(map(min, *pts)) if len(pts) > 1 else pts[0]
            phi = Vector(map(max, *pts)) if len(pts) > 1 else pts[0]
            frame_view(sc, cam, plo, phi, 35, 20)
            p = os.path.join(out_dir, name, f"{prefix}view_{k:02d}.png")
            paths.append(p)
            if not dry and not _done(p):                      # resumed run: views already rendered stay
                r.filepath = p
                bpy.ops.render.render(write_still=True)
        for o in col.objects:
            o.hide_render = False
        return paths
    for k, (az, el) in enumerate(list(VIEWS) + [(35, 20)]):
        frame_view(sc, cam, lo, hi, az, el, closeup=k == len(VIEWS))
        p = os.path.join(out_dir, name, f"{prefix}view_{k}.png")
        paths.append(p)
        if dry or _done(p):
            continue
        r.filepath = p
        bpy.ops.render.render(write_still=True)
    return paths


# ------------------------------------------------------------------ the stage (Blender entry points)
def stage_build(src, out, only=None):
    """Model, deepen, check and store every asset of `src`; OUT/assets.json + OUT/ASSETS.md + OUT/assets.blend."""
    import bpy
    from . import registry as R
    R.load_plugins(kits="all", paths=project_plugins(src))
    assets = load_assets(src)
    errs = validate(assets)
    if errs:
        raise SystemExit("asset list:\n  " + "\n  ".join(errs))
    os.makedirs(out, exist_ok=True)
    report = {}
    for name, entry in assets.items():
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            col = build(name, entry)
            done = enhance(col, entry)
            q = qa(col, entry)
            rep = {"entry": entry, "enhance": done, "qa": q}
            rep["ref"] = save(name, col, entry, rep)
        except Exception as e:                               # noqa: BLE001 (one broken asset never stops the stage)
            import traceback
            rep = {"entry": entry, "error": f"{type(e).__name__}: {e}", "qa": {"verdict": "fail", "rows": []},
                   "traceback": traceback.format_exc()[-2000:]}
        rep["secs"] = round(time.time() - t0, 1)
        report[name] = rep
        log(f"{name}: {rep['qa']['verdict']} ({rep.get('ref') or rep.get('error')}, {rep['secs']} s)")
    json.dump(report, open(os.path.join(out, "assets.json"), "w"), indent=1, default=str)
    with open(os.path.join(out, "ASSETS.md"), "w") as fh:
        fh.write(markdown(report))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "assets.blend"))
    json.dump(build_stamp(src, only, report), open(os.path.join(out, "BUILD.json"), "w"), indent=1)
    return report


def repo_state(path):
    """{"commit", "dirty", "tree"} of the git repo holding `path` (a project module, a file or a directory); {} when
    none. "tree" is the content of the tracked files as they are now, committed or not (git stash create: writes a
    loose object, touches neither the index nor the files), so it equals the tree of the commit that later records
    exactly these files."""
    import subprocess
    path = getattr(path, "__file__", path)                      # a project module, a path; a dict has no repo
    if not isinstance(path, (str, os.PathLike)):
        return {}
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))

    def g(*a):
        r = subprocess.run(["git", "-C", d, *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    commit = g("rev-parse", "HEAD")
    if not commit:
        return {}
    dirty = bool(g("status", "--porcelain", "--untracked-files=no"))
    snap = g("stash", "create") if dirty else ""
    tree = g("rev-parse", f"{snap or commit}^{{tree}}")
    return {"commit": commit, "dirty": dirty, **({"tree": tree} if tree else {})}


def build_stamp(src, only, report):
    """OUT/BUILD.json: what made this build (engine and project commits, uncommitted tracked changes or not, the git
    tree of the tracked files as they were, committed or not: a build made before its commit still matches it; the
    Blender version), the assets asked for and those built without error, and every file the saved .blend still
    reads from disk (unpacked images, libraries, volumes, fonts). A review run can then take a laptop build instead
    of rebuilding on the GPU machine (cloud.py launch --assets --prebuilt; scripts/assets.py prebuilt_problems)."""
    import bpy
    repo = repo_state
    external = set()
    for im in bpy.data.images:
        if im.source in {"FILE", "SEQUENCE", "MOVIE", "TILED"} and im.filepath and not im.packed_file:
            external.add(bpy.path.abspath(im.filepath))
    external |= {bpy.path.abspath(lib.filepath) for lib in bpy.data.libraries}
    external |= {bpy.path.abspath(v.filepath) for v in bpy.data.volumes if v.filepath and not v.packed_file}
    external |= {bpy.path.abspath(f.filepath) for f in bpy.data.fonts
                 if f.filepath and f.filepath != "<builtin>" and not f.packed_file}
    return {"engine": repo(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "project": repo(src),
            "blender": bpy.app.version_string, "only": sorted(only) if only else None,
            "assets": sorted(load_assets(src)), "built": sorted(n for n, r in report.items() if "error" not in r),
            "external": sorted(external)}


def markdown(report):
    L = ["# Asset stage", "", "| Asset | Verdict | Triangles | Dims (m) | Deepened | Library |", "|---|---|---|---|---|---|"]
    for n, r in report.items():
        q, d = r["qa"], r.get("enhance") or {}
        L.append(f"| {n} | {q['verdict']} | {q.get('tris', '-'):,} | {q.get('dims', '-')} | "
                 f"normals {len(d.get('normals', []))}, smooth {d.get('smoothed', 0)}, bevel {d.get('bevelled', 0)}, "
                 f"wear {d.get('wear', 0)}, "
                 f"LODs {len(d.get('lods', []))} | {r.get('ref') or r.get('error')} |"
                 if "error" not in r else f"| {n} | fail | - | - | - | {r['error']} |")
    L += ["", "## Findings", ""]
    for n, r in report.items():
        for row in r["qa"]["rows"]:
            L.append(f"- **{n}** `{row['kind']}` ({row['severity']}) {row['object']}: {row['value']}. {row['hint']}")
    L += ["", "Approve: `python3 scripts/assets.py approve --job <job.json> name,name` (or `--all-ok`)."]
    return "\n".join(L) + "\n"


def claim(queue_dir, worker):
    """The next asset of a shared review queue (scripts/assets.py sheet: one file per asset, named "<rank>_<name>",
    heaviest first), taken by moving its file into queue_dir/taken (atomic: two workers never get the same one).
    None when the queue is empty."""
    taken = os.path.join(queue_dir, "taken")
    os.makedirs(taken, exist_ok=True)
    for f in sorted(x for x in os.listdir(queue_dir) if not x.startswith(".") and x != "taken"):
        try:
            os.rename(os.path.join(queue_dir, f), os.path.join(taken, f"{f}.{worker}"))
        except FileNotFoundError:                                  # another worker took it first
            continue
        return f.split("_", 1)[1]
    return None


def stage_sheet(out, only=None, dry=False, part="", queue=None):
    """Review views of every built asset (OUT/assets.blend from stage_build). part: a parallel worker's suffix
    (scripts/assets.py sheet --jobs): it writes views_<part>.json / views_flat_<part>.json for the parent to
    merge. queue: a shared queue directory (claim): the worker renders the assets it takes, one at a time, until
    the queue is empty, so workers started later share what is left. Renders keep Cycles' persistent data: the
    next camera or frame of the same set reuses its synced scene (BVH, textures) instead of rebuilding it."""
    rep = json.load(open(os.path.join(out, "assets.json")))
    views = {}
    import bpy
    bpy.context.scene.render.use_persistent_data = True

    def todo():
        if queue:
            while (n := claim(queue, part or "0")) is not None:
                yield n, rep[n]
            return
        yield from rep.items()
    sfx = f"_{part}" if part else ""
    flat = {}

    def save():                                     # after every asset: a crash later loses only the asset it was on
        _dump_atomic(views, os.path.join(out, f"views{sfx}.json"))
        if not dry:
            _dump_atomic(flat, os.path.join(out, f"views_flat{sfx}.json"))
    for name, r in todo():
        if (only and name not in only) or "error" in r:
            continue
        rf = (r.get("entry") or {}).get("review_frame")
        frames = rf if isinstance(rf, (list, tuple)) else [rf]      # a set that transforms: its moments
        paths = []
        for f in frames:
            if f is not None:
                bpy.context.scene.frame_set(int(f))
            paths += render_views(name, os.path.join(out, "views"), dry=dry,
                                  prefix=f"f{int(f)}_" if len(frames) > 1 else "")
        views[name] = paths
        if not dry:
            for p in paths:
                s_ = flat_image(p)
                if s_ is not None and s_ < FLAT_STD:
                    flat[p] = s_
                    log(f"FLAT VIEW {p}: luminance spread {s_:.4f} (a camera inside a solid, or looking into nothing)")
        save()
    save()
    return views


def _dump_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


FLAT_STD = 0.02


def flat_image(path):
    """Standard deviation of a rendered image's luminance (0..1); None if unreadable. A review view under FLAT_STD
    shows nothing: one colour edge to edge."""
    import bpy
    import numpy as np
    if not os.path.exists(path):
        return None
    img = bpy.data.images.load(path, check_existing=False)
    try:
        px = np.empty(len(img.pixels), np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(-1, 4)[::5]
        lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
        return float(lum.std())
    finally:
        bpy.data.images.remove(img)


def main(argv):
    cmd = argv[0]
    only = None
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    if cmd == "build":
        stage_build(argv[1], argv[2], only)
    elif cmd == "sheet":
        import bpy
        from . import gpu
        out = argv[1]
        bpy.ops.wm.open_mainfile(filepath=os.path.join(out, "assets.blend"))
        dry = "--dry" in argv
        if not dry:
            gpu.use_gpu(bpy.context.scene)
        part = argv[argv.index("--part") + 1] if "--part" in argv else ""
        queue = argv[argv.index("--queue") + 1] if "--queue" in argv else None
        stage_sheet(out, only, dry=dry, part=part, queue=queue)
    else:
        raise SystemExit(f"modeling: unknown command {cmd} (build | sheet)")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worldkit import modeling as _m
    _m.main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
