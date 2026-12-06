"""World checks after a build, no render: the ground, water, vegetation and prop bugs a supervisor would circle,
caught by numbers. Called from worldkit.sceneqa.run (one line); usable alone:

    from worldkit import worldqa
    rows = worldqa.run(bpy.context.scene)                  # -> [{kind, object, frame, value, hint}, ...]
    worldqa.run(scene, add=my_add, frames=[1, 60, 120])    # sceneqa passes its own add(kind, ob, frame, value, hint)

Checks:
  placeholder_texture  debug images in use: Blender's UV/colour grids, images or materials named checker/uvgrid/
                       placeholder/debug/missing (they render as a square grid)
  flat_material        large camera-visible surfaces (> flat_area m2) whose material is one constant colour with
                       no texture, no bump (an unfinished, untextured plane: reads as plastic or a placeholder)
  fields_in_water      farmland faces (objects with 'wk_fields' or named fields*) overlapping a water surface
  water_black          a water surface whose material is near black and has no specular (renders a black ribbon)
  wake_opaque          a wake decal with no transparent mix (paints a road across the water) or not clipped to
                       its surface (reaches past the banks onto the land)
  proxy_visible        renderable proxies: names with proxy/capsule/collider/bounds/lod_box, or objects displayed
                       as bounds/wire that still render
  open_tube            meshes with small open ring ends (tube ends without caps: seen end-on they read as pipes)
  no_ground            camera rays toward the lower part of the frame that hit nothing (the world shows through:
                       a pyramid floating in a void, a sea at the horizon)
  wet_brighter         'wet' materials brighter than 0.3 linear albedo (wet ground is darker than dry)
  clone_grid           12+ identical pieces (size, material, heading) on a rigid grid with equal gaps (copy-paste)
  on_water             props, debris or plants (instances) standing on open water, away from the banks
  ground_decal         a flat open mesh sheet laid on the ground with its own material (a road, a mud patch, a
                       camp floor as a decal mesh): hard edges, its own tiled texture, floating over or buried in
                       the relief; paint it into the ground material instead (terrain.add_tracks, blend masks)
"""
import fnmatch
import math

try:                                                    # lattice_regular and the tables run without Blender
    import bpy
    from mathutils import Vector
except ImportError:                                     # pragma: no cover
    bpy = Vector = None

PLACEHOLDER = ("*checker*", "*uv_grid*", "*uvgrid*", "*color_grid*", "*placeholder*", "*debug*", "*missing*",
               "*test_grid*")
PROXY = ("*proxy*", "*capsule*", "*collider*", "*_bounds", "*lod_box*", "*bbox*")


def _visible(o):
    return not o.hide_render and getattr(o, "visible_camera", True)


def _world_bounds(o):
    cs = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return (min(c.x for c in cs), max(c.x for c in cs), min(c.y for c in cs), max(c.y for c in cs),
            min(c.z for c in cs), max(c.z for c in cs))


def _principled(m):
    if not m or not m.use_nodes or not m.node_tree:
        return None
    return next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def _is_water(o):
    if o.get("wk_river") is not None:
        return True
    m = o.active_material
    n = (m.name if m else "").lower()
    return o.type == "MESH" and not o.name.endswith(("_bank", "_wetbank", "_reeds", "_wake")) and \
        any(k in n for k in ("water", "river", "nile", "canal", "lake", "sea")) and "wake" not in n


def placeholder_textures(scene, add):
    seen = set()
    for img in bpy.data.images:
        if not img.users:
            continue
        gen = img.source == "GENERATED" and getattr(img, "generated_type", "BLANK") in ("UV_GRID", "COLOR_GRID")
        named = any(fnmatch.fnmatch(img.name.lower(), p) for p in PLACEHOLDER)
        if gen or named:
            seen.add(img.name)
            add("placeholder_texture", img.name, None, getattr(img, "generated_type", img.source),
                "a debug/placeholder image is in use: renders as a square grid")
    for m in bpy.data.materials:
        if m.users and any(fnmatch.fnmatch(m.name.lower(), p) for p in PLACEHOLDER):
            add("placeholder_texture", m.name, None, "material name", "placeholder material in use")


def flat_materials(scene, add, flat_area=400.0):
    done = set()
    for o in scene.objects:
        if o.type != "MESH" or not _visible(o) or not o.data.polygons:
            continue
        x0, x1, y0, y1, z0, z1 = _world_bounds(o)
        area = max((x1 - x0) * (y1 - y0), (x1 - x0) * (z1 - z0), (y1 - y0) * (z1 - z0))
        if area < flat_area:
            continue
        for s in o.material_slots:
            m = s.material
            b = _principled(m)
            if b is None or m.name in done:
                continue
            nodes = m.node_tree.nodes
            textured = any(n.bl_idname.startswith("ShaderNodeTex") for n in nodes)
            if b.inputs["Base Color"].is_linked or textured or b.inputs["Normal"].is_linked:
                continue
            if any(n.bl_idname in ("ShaderNodeBsdfTransparent", "ShaderNodeVolumePrincipled") for n in nodes):
                continue
            done.add(m.name)
            add("flat_material", o.name, None, f"{m.name} on {area:.0f} m2",
                "a large surface in one flat colour with no texture or bump")


def fields_in_water(scene, add, pad=0.5):
    waters = [_world_bounds(o)[:4] for o in scene.objects if _is_water(o) and _visible(o)]
    if not waters:
        return
    for o in scene.objects:
        if o.type != "MESH" or not (o.get("wk_fields") is not None or o.name.startswith("fields")):
            continue
        M = o.matrix_world
        bad, area = 0, 0.0
        for p in o.data.polygons:
            ws = [M @ o.data.vertices[i].co for i in p.vertices]
            r = (min(v.x for v in ws), max(v.x for v in ws), min(v.y for v in ws), max(v.y for v in ws))
            for w in waters:
                ox = min(r[1], w[1] - pad) - max(r[0], w[0] + pad)
                oy = min(r[3], w[3] - pad) - max(r[2], w[2] + pad)
                if ox > 0 and oy > 0:
                    bad += 1
                    area += ox * oy
                    break
        if bad:
            add("fields_in_water", o.name, None, round(area), f"{bad} field faces lie in the water ({area:.0f} m2)")


def water_materials(scene, add):
    for o in scene.objects:
        if not _is_water(o) or not _visible(o):
            continue
        m = o.active_material
        if m is None or not m.use_nodes:
            add("water_black", o.name, None, "no material", "water without a material")
            continue
        nodes = m.node_tree.nodes
        bsdfs = [n for n in nodes if n.bl_idname in ("ShaderNodeBsdfPrincipled", "ShaderNodeBsdfGlossy",
                                                      "ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction")]
        groups = [n for n in nodes if n.bl_idname == "ShaderNodeGroup"]
        if bsdfs or groups:
            spec_ok = True
            for b in bsdfs:
                if b.bl_idname == "ShaderNodeBsdfPrincipled":
                    sp = b.inputs.get("Specular IOR Level")
                    if sp is not None and not sp.is_linked and sp.default_value < 0.05 and \
                            b.inputs["IOR"].default_value < 1.05:
                        spec_ok = False
            if spec_ok:
                continue
        add("water_black", o.name, None, m.name, "water material with no reflection: renders black")
        if any(n.bl_idname in ("ShaderNodeHoldout",) for n in nodes):
            add("water_black", o.name, None, m.name, "holdout on water: renders black")


def wakes(scene, add, margin=3.0):
    surfs = [(o, _world_bounds(o)) for o in scene.objects if o.get("wk_river") is not None]
    for o in scene.objects:
        if o.get("wk_wake") is None or o.type != "MESH":
            continue
        m = o.active_material
        nodes = m.node_tree.nodes if m and m.use_nodes else []
        if not any(n.bl_idname == "ShaderNodeBsdfTransparent" for n in nodes):
            add("wake_opaque", o.name, None, m.name if m else None, "wake decal without a transparent mix: an opaque road")
        clipped = any(n.bl_idname == "ShaderNodeMapRange" and n.label == "wk_wake_clip" for n in nodes)
        if surfs and not clipped:
            w = _world_bounds(o)
            if not any(s[0] - margin <= w[0] and w[1] <= s[1] + margin and s[2] - margin <= w[2] and w[3] <= s[3] + margin
                       for _, s in surfs):
                add("wake_opaque", o.name, None, "reaches past the banks", "wake decal not clipped to its water surface")


def proxies(scene, add):
    for o in scene.objects:
        if o.type not in ("MESH", "VOLUME") or not _visible(o):
            continue
        n = o.name.lower()
        if any(fnmatch.fnmatch(n, p) for p in PROXY) or o.display_type in ("BOUNDS", "WIRE"):
            add("proxy_visible", o.name, None, o.display_type, "a proxy/stand-in object renders")


def open_tubes(scene, add, max_radius=0.35, max_meshes=4000):
    import bmesh
    seen = {}
    for o in scene.objects:
        if o.type != "MESH" or not _visible(o) or o.data in seen:
            continue
        if o.get("wk_polyhaven") or (o.parent is not None and o.parent.get("wk_polyhaven")):
            continue                                      # a scanned model: its author's topology, not ours to cap
        me = o.data
        if len(seen) >= max_meshes or len(me.vertices) > 60000 or len(me.polygons) < 8:
            continue
        seen[me] = 0
        bm = bmesh.new()
        bm.from_mesh(me)
        bnd = [e for e in bm.edges if e.is_boundary]
        if not bnd:
            bm.free()
            continue
        left, rings = set(bnd), 0
        while left:                                          # walk each boundary loop
            e = left.pop()
            loop = [e]
            v = e.verts[1]
            start = e.verts[0]
            while v is not start:
                nxt = next((x for x in v.link_edges if x in left), None)
                if nxt is None:
                    break
                left.discard(nxt)
                loop.append(nxt)
                v = nxt.other_vert(v)
            if v is not start or not 5 <= len(loop) <= 24:
                continue
            vs = list({id(x): x.co for ed in loop for x in ed.verts}.values())
            c = sum(vs, Vector()) / len(vs)
            r = [(p - c).length for p in vs]
            nrm = (vs[0] - c).cross(vs[len(vs) // 3] - c)
            if nrm.length < 1e-9 or abs(nrm.normalized().z) > 0.7:
                continue                                     # facing up/down: a jar mouth, a trunk in the ground
            if max(r) < max_radius and min(r) > 0.6 * max(r):     # a small round hole on its side: an uncapped tube end
                rings += 1
        bm.free()
        if rings:
            seen[me] = rings
            add("open_tube", o.name, None, rings, f"{rings} open tube end(s): cap them (they read as hollow pipes)")


def ground_under_camera(scene, add, frames, grid=(9, 5), band=(0.02, 0.35), min_hit=0.8):
    cam = scene.camera
    if cam is None:
        return
    from bpy_extras.object_utils import world_to_camera_view  # noqa: F401  (camera frame helpers)
    keep = scene.frame_current
    for f in frames:
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        fr = [cam.matrix_world @ v for v in cam.data.view_frame(scene=scene)]   # tr, br, bl, tl
        tr, br, bl, tl = fr
        org = cam.matrix_world.translation
        n, hit = 0, 0
        for i in range(grid[0]):
            u = (i + 0.5) / grid[0]
            for j in range(grid[1]):
                v = band[0] + (band[1] - band[0]) * (j + 0.5) / grid[1]
                bottom = bl.lerp(br, u)
                top = tl.lerp(tr, u)
                p = bottom.lerp(top, v)
                d = (p - org).normalized()
                n += 1
                ok = scene.ray_cast(dg, org, d, distance=1e6)[0]
                hit += bool(ok)
        if n and hit / n < min_hit:
            add("no_ground", cam.name, f, round(hit / n, 2),
                f"only {hit}/{n} rays to the lower {int(band[1] * 100)} % of the frame hit geometry: the world shows through")
    scene.frame_set(keep)


def is_wet_name(name):
    """A wet surface by its name: "wet" as a word ("wet_floor", "Wet Sand"), not inside another word (a
    "WetFloorSign_01" scan is a yellow sign, not wet ground: the loop-room tunnel, 2026-12-06)."""
    import re
    return re.search(r"(?:^|[^a-z])wet(?:$|[^a-z])", name.lower()) is not None


def wet_materials(scene, add, max_lum=0.3):
    try:
        from . import lookdev
    except Exception:                                   # noqa: BLE001
        return
    for m in bpy.data.materials:
        if not m.users or not (is_wet_name(m.name) or m.get("wk_wet")):
            continue
        a = lookdev.mean_albedo(m)
        if a is None:
            continue
        lum = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]
        if lum > max_lum:
            add("wet_brighter", m.name, None, round(lum, 3), "wet ground brighter than dry sand: renders as a white sheet")


def lattice_regular(points, min_n=12, cv_max=0.04):
    """(True, spacing) when 2-D points sit on a rigid grid: every nearest-neighbour distance the same (coefficient
    of variation < cv_max) and the neighbour directions on two axes only. Pure Python."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < min_n:
        return False, None
    nn, dirs = [], []
    for i, (x, y) in enumerate(pts):
        best, bd = None, 1e18
        for j, (u, v) in enumerate(pts):
            if i != j:
                d = (u - x) ** 2 + (v - y) ** 2
                if d < bd:
                    best, bd = (u - x, v - y), d
        nn.append(math.sqrt(bd))
        dirs.append(math.degrees(math.atan2(best[1], best[0])) % 90.0)
    m = sum(nn) / len(nn)
    if m <= 1e-6:
        return False, None
    cv = math.sqrt(sum((d - m) ** 2 for d in nn) / len(nn)) / m
    d0 = sorted(dirs)[len(dirs) // 2]
    aligned = sum(1 for d in dirs if min(abs(d - d0), 90.0 - abs(d - d0)) < 2.0) / len(dirs)
    return cv < cv_max and aligned > 0.9, round(m, 3)


def clone_grids(scene, add, min_n=12):
    """Copies of one thing (same size to 5 cm, same material, same heading to 1 deg) laid on a rigid grid: reads as
    copy-paste (a quarry floor of identical blocks with equal gaps). Jitter size, heading, gaps and tone."""
    groups = {}
    for o in scene.objects:
        if o.type != "MESH" or not _visible(o) or o.parent is not None or not o.data.polygons:
            continue
        d = o.dimensions
        if max(d) < 0.3 or max(d) > 20.0:
            continue
        m = o.active_material.name if o.active_material else ""
        key = (round(d.x / 0.05), round(d.y / 0.05), m, round(math.degrees(o.matrix_world.to_euler().z)) % 180)
        groups.setdefault(key, []).append(o)
    for key, obs in groups.items():
        if len(obs) < min_n:
            continue
        reg, sp = lattice_regular([o.matrix_world.translation[:2] for o in obs], min_n=min_n)
        if reg:
            add("clone_grid", obs[0].name, None, len(obs), f"{len(obs)} identical {key[2] or 'plain'} pieces on a "
                f"rigid {sp:.2f} m grid: copy-paste look (jitter size, heading, gaps, tone)")


def on_water(scene, add, inset=3.0, classes=("props", "vegetation", None, "other"), cap=400000):
    """Instances (props, debris, plants: depsgraph instances) standing on a water surface away from its banks
    (`inset` m inside on four sides): reeds floating mid-basin, rocks on the river."""
    waters = [o for o in scene.objects if _is_water(o) and _visible(o) and o.type == "MESH"]
    if not waters:
        return
    from . import groundbvh
    boxes = [_world_bounds(w) for w in waters]
    bvh, _ = groundbvh.of_objects(waters)                 # numpy: no Python object per vertex
    if bvh is None:
        return
    try:
        from . import passes
        cls = passes.class_of
    except Exception:                                     # noqa: BLE001
        cls = lambda o: None                              # noqa: E731
    down = Vector((0, 0, -1))
    hits, seen = {}, 0
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()            # (was an undefined name: the check never ran)
    for inst in dg.object_instances:
        if not inst.is_instance:
            continue
        seen += 1
        if seen > cap:
            break
        par = inst.parent.original if inst.parent else None
        ob = inst.object.original
        if par is not None and (_is_water(par) or cls(par) in ("people", "ground")):
            continue                                      # (a reed instancer named after its canal still counts)
        if cls(ob) not in classes and cls(par) not in classes:
            continue
        p = inst.matrix_world.translation
        if not any(b[0] < p.x < b[1] and b[2] < p.y < b[3] and b[4] - 2 < p.z < b[5] + 1 for b in boxes):
            continue                                      # (the rays below test the inset over every surface)
        ok = True
        for dx, dy in ((0, 0), (inset, 0), (-inset, 0), (0, inset), (0, -inset)):
            h = bvh.ray_cast(Vector((p.x + dx, p.y + dy, p.z + 1.5)), down, 3.5)
            if h[0] is None or h[0].z < p.z - 0.6:
                ok = False
                break
        if ok:
            k = par.name if par is not None else ob.name
            hits[k] = hits.get(k, 0) + 1
    for k, n in sorted(hits.items(), key=lambda kv: -kv[1])[:12]:
        add("on_water", k, None, n, f"{n} instances stand on open water (> {inset:.0f} m from the banks): mask the "
            "scatter with the water (biome.water_rects / a water-free emitter)")


DECAL_SKIP = ("*_bank", "*_wetbank", "*_wake", "*_reeds", "fields*")


def decal_like(area, thick, flat_frac, shared_ratio, min_area=150.0, max_thick=0.3, max_area=2e5):
    """True for a ground decal mesh: a sheet (every face facing up: flat_frac >= 0.98) of `area` m2 between
    min_area and max_area (a whole ground plane is not a decal), at most max_thick m thick, whose material no
    much larger ground surface shares (shared_ratio: the largest other user's area / this one's, < 4)."""
    return min_area <= area <= max_area and thick <= max_thick and flat_frac >= 0.98 and shared_ratio < 4.0


def ground_decals(scene, add, min_area=150.0, max_thick=0.3):
    """Flat open sheets on the ground with their own material: haul roads, mud patches, camp floors laid as mesh
    decals read as floor tiles or tarmac (hard edges, their own texture scale, no blend into the ground).
    Skipped: water and what is parented to it, banks, wakes, fields, objects tagged wk_decal_ok, and pieces of the
    ground itself (their material is shared by a surface over 4x larger). Not skipped by name: a road decal
    called track_quarry is still a decal (the class rules call *road* and *quarry* ground)."""
    rows, users = [], {}
    for o in scene.objects:
        if o.type != "MESH" or not _visible(o) or not o.data.polygons:
            continue
        sc = o.matrix_world.to_scale()
        area = sum(p.area for p in o.data.polygons) * abs(sc.x * sc.y)
        for s in o.material_slots:
            if s.material:
                users.setdefault(s.material.name, []).append((o.name, area))
        rows.append((o, area))
    for o, area in rows:
        if area < min_area or o.get("wk_decal_ok") or o.get("wk_fields") is not None or _is_water(o):
            continue
        if any(fnmatch.fnmatch(o.name, p) for p in DECAL_SKIP) or (o.parent is not None and _is_water(o.parent)):
            continue
        x0, x1, y0, y1, z0, z1 = _world_bounds(o)
        nz = [(o.matrix_world.to_3x3() @ p.normal).normalized().z for p in o.data.polygons]
        flat = sum(1 for z in nz if z > 0.9) / len(nz)
        mats = [s.material.name for s in o.material_slots if s.material]
        shared = max([a for m in mats for n, a in users.get(m, ()) if n != o.name] + [0.0]) / max(area, 1e-6)
        if decal_like(area, z1 - z0, flat, shared, min_area, max_thick):
            add("ground_decal", o.name, None, round(area), f"a {area:.0f} m2 flat mesh sheet on the ground in "
                f"{'/'.join(mats) or 'no material'}: reads as tiles or tarmac (hard edges, no blend); paint it into "
                "the ground material (terrain.add_tracks, blend masks) or tag it wk_decal_ok")


CHECKS = (placeholder_textures, flat_materials, fields_in_water, water_materials, wakes, proxies, open_tubes,
          wet_materials, clone_grids, on_water, ground_decals)


def run(scene=None, add=None, frames=None, log=print):
    """Run every check; `add(kind, object, frame, value, hint)` collects issues (default: a list returned)."""
    sc = scene or bpy.context.scene
    rows = []
    if add is None:
        def add(kind, ob, frame, value, hint):
            rows.append(dict(kind=kind, object=ob, frame=frame, value=value, hint=hint))
    f0, f1 = sc.frame_start, sc.frame_end
    frames = frames or sorted({f0, (f0 + f1) // 2, f1})
    for chk in CHECKS:
        try:
            chk(sc, add)
        except Exception as e:                          # noqa: BLE001   a check must never break a build
            if log:
                log(f"worldqa {chk.__name__} skipped ({type(e).__name__}: {e})")
    try:
        ground_under_camera(sc, add, frames)
    except Exception as e:                              # noqa: BLE001
        if log:
            log(f"worldqa ground_under_camera skipped ({type(e).__name__}: {e})")
    return rows
