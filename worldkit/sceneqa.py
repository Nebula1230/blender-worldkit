"""Scene checks after every build, no render: the bugs a supervisor would circle at dailies, caught by numbers.

    from worldkit import sceneqa
    rep = sceneqa.run(bpy.context.scene, frames=None)     # -> {"issues": [...], "counts": {...}}
    sceneqa.write(out_dir, rep)                           # OUT/sceneqa.json (+ a summary line in the build log)

Checks (each issue: kind, object, frame, value, hint):
  floating / sunk   people and props (unparented collection instances and meshes classed people/props/hero)
                    whose base is more than `tol_m` above or below the ground under them (ground = objects classed
                    ground or monument, one BVH), sampled at the first, middle and last frame
  missing_image     image textures whose file is missing or unreadable (they render pink)
  plain_material    visible meshes with no material, or a Principled BSDF left at Blender's default grey/white
                    with nothing linked to Base Color (an unfinished placeholder)
  emissive_visible  emissive materials on camera-visible objects (lamps, glows, light cards left visible)
  camera_inside     the camera inside a solid object's bounds (near-plane cuts) or inside a dense volume
                    (a white-out), sampled frames
Classes come from worldkit.passes: the scene's assigned class ids when the class pass ran, else class_of().
Run by worldkit.render's build step (WORLDKIT_SCENEQA=0 turns it off).
"""
import json
import os

import bpy
from mathutils import Vector

PEOPLE_LIKE = ("people", "props", "hero")
GROUND_LIKE = ("ground", "monument")


def _classifier(scene):
    names = scene.get("wk_class_names")
    if names:
        names = list(names)
        return lambda ob: names[ob.pass_index] if 0 <= ob.pass_index < len(names) else None
    try:
        from . import passes
        return lambda ob: passes.class_of(ob)
    except Exception:                                    # noqa: BLE001
        return lambda ob: None


def _ground_bvh(objs):
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys = [], []
    for o in objs:
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            continue
        if me is None:
            continue
        M = ev.matrix_world
        base = len(verts)
        verts += [M @ v.co for v in me.vertices]
        polys += [[base + i for i in p.vertices] for p in me.polygons]
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys) if polys else None


def _bottom(ob, M):
    """World point under the object's bounds centre at its lowest corner height."""
    pts = [M @ Vector(c) for c in ob.bound_box]
    c = sum(pts, Vector()) / 8.0
    return Vector((c.x, c.y, min(p.z for p in pts)))


def _base_of(e):
    """(bounds object, matrix) for an instancer empty: the union bounds of its instanced collection's meshes."""
    col = e.instance_collection
    lo, hi = None, None
    for o in col.all_objects:
        if o.type != "MESH":
            continue
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            lo = p.copy() if lo is None else Vector(map(min, lo, p))
            hi = p.copy() if hi is None else Vector(map(max, hi, p))
    return lo, hi


def _is_default_grey(m):
    if not m or not m.use_nodes or not m.node_tree:
        return False
    b = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if b is None or b.inputs["Base Color"].is_linked:
        return False
    c = tuple(b.inputs["Base Color"].default_value)[:3]
    return all(abs(x - 0.8) < 0.02 for x in c) or all(x > 0.95 for x in c)


def _emissive(m):
    if not m or not m.use_nodes or not m.node_tree:
        return 0.0
    best = 0.0
    for n in m.node_tree.nodes:
        if n.bl_idname == "ShaderNodeEmission":
            s = n.inputs["Strength"]
            best = max(best, 1.0 if s.is_linked else s.default_value)
        elif n.bl_idname == "ShaderNodeBsdfPrincipled" and "Emission Strength" in n.inputs:
            st = n.inputs["Emission Strength"]
            col = n.inputs["Emission Color"]
            lit = col.is_linked or max(tuple(col.default_value)[:3]) > 0.0
            if lit:
                best = max(best, 1.0 if st.is_linked else st.default_value)
    return best


def run(scene=None, frames=None, tol_m=0.3, max_rows=60, log=print):
    sc = scene or bpy.context.scene
    cls = _classifier(sc)
    issues = []

    def add(kind, ob, frame, value, hint):
        issues.append(dict(kind=kind, object=ob, frame=frame, value=value, hint=hint))

    # materials and images: no frame needed
    for img in bpy.data.images:
        if img.source == "FILE" and img.users and img.filepath:
            p = bpy.path.abspath(img.filepath)
            if not img.packed_file and not os.path.exists(p):
                add("missing_image", img.name, None, p, "texture file not found: renders pink")
    seen_plain, seen_emit = set(), set()
    for o in sc.objects:
        if o.type != "MESH" or o.hide_render or not getattr(o, "visible_camera", True):
            continue
        ms = [s.material for s in o.material_slots if s.material]
        if not ms and o.data and len(o.data.polygons) > 0 and not o.name.startswith(("atmos", "WK_", "wk_")):
            add("plain_material", o.name, None, "no material", "renders Blender's default grey")
        for m in ms:
            if m.name not in seen_plain and _is_default_grey(m):
                seen_plain.add(m.name)
                add("plain_material", o.name, None, m.name, "Principled left at default grey/white, nothing linked")
            e = _emissive(m)
            if e > 0.5 and m.name not in seen_emit:
                seen_emit.add(m.name)
                add("emissive_visible", o.name, None, f"{m.name} strength {e:.1f}", "a glow the camera sees")
    # geometry over the shot's frames
    f0, f1 = sc.frame_start, sc.frame_end
    frames = frames or sorted({f0, (f0 + f1) // 2, f1})
    keep = sc.frame_current
    ground = [o for o in sc.objects if o.type == "MESH" and cls(o) in GROUND_LIKE]
    movers = [o for o in sc.objects if o.parent is None and cls(o) in PEOPLE_LIKE
              and (o.type == "MESH" or (o.type == "EMPTY" and o.instance_collection))]
    cam = sc.camera
    for f in frames:
        sc.frame_set(f)
        bvh = _ground_bvh(ground) if ground else None
        if bvh is not None:
            for o in movers:
                if o.type == "EMPTY":
                    lo, hi = _base_of(o)
                    if lo is None:
                        continue
                    M = o.matrix_world
                    pts = [M @ Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
                    c = sum(pts, Vector()) / 8.0
                    base = Vector((c.x, c.y, min(p.z for p in pts)))
                else:
                    base = _bottom(o, o.matrix_world)
                hit = bvh.ray_cast(Vector((base.x, base.y, base.z + 50.0)), Vector((0, 0, -1)))
                if hit[0] is None:
                    continue
                gap = base.z - hit[0].z
                if gap > tol_m:
                    add("floating", o.name, f, round(gap, 2), f"{cls(o)} {gap:.2f} m above the ground")
                elif gap < -tol_m:
                    add("sunk", o.name, f, round(gap, 2), f"{cls(o)} {-gap:.2f} m below the ground")
        if cam is not None:
            cp = cam.matrix_world.translation
            for o in sc.objects:
                if o.type not in ("MESH", "VOLUME") or o.hide_render:
                    continue
                pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
                lo = Vector(map(min, *pts)) if len(pts) > 1 else None
                hi = Vector(map(max, *pts)) if len(pts) > 1 else None
                if lo is None or not all(lo[i] <= cp[i] <= hi[i] for i in range(3)):
                    continue
                vol = o.type == "VOLUME" or any(s.material and s.material.node_tree and any(
                    n.bl_idname.startswith("ShaderNodeVolume") for n in s.material.node_tree.nodes)
                    for s in o.material_slots)
                if vol:
                    add("camera_inside", o.name, f, "volume", "camera inside a volume: haze/white-out risk")
                elif max(hi - lo) < 50.0 and cls(o) not in ("ground", "sky", "water"):
                    add("camera_inside", o.name, f, "solid", "camera inside the object's bounds: near-plane cut")
    sc.frame_set(keep)
    # one row per (kind, object): worst value, first frame
    merged = {}
    for it in issues:
        k = (it["kind"], it["object"])
        if k not in merged or (isinstance(it["value"], float) and abs(it["value"]) > abs(merged[k]["value"] or 0)):
            merged[k] = it
    rows = list(merged.values())
    counts = {}
    for it in rows:
        counts[it["kind"]] = counts.get(it["kind"], 0) + 1
    if log:
        log("sceneqa: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "clean")
            + (f" (frames {frames})" if rows else ""))
        for it in rows[:max_rows]:
            log(f"  sceneqa {it['kind']:16} {it['object']} @ {it['frame']}: {it['hint']}")
    return {"frames": frames, "counts": counts, "issues": rows}


def write(out_dir, rep):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "sceneqa.json")
    with open(p, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    return p
