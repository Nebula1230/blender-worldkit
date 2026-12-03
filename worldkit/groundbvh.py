"""One BVH of what people and props stand on: ground / monument objects AND the geometry they instance (course
blocks, tiles), built in numpy and bounded, so a scene with tens of thousands of instances checks in seconds.

    from worldkit import groundbvh
    bvh = groundbvh.build(objs, region=(x0, x1, y0, y1), skip=lambda ob: cls(ob) == "vegetation")

The old builder made one Python Vector per vertex of every instance and of the displaced terrain, at every call
(2026-12-03: 18-38 min per crowded shot after the build on the L4, and a 7 GB laptop build killed by the OOM killer
in shot B's lens check). Here:
  - each distinct instanced mesh is triangulated once (numpy foreach_get), then moved per instance (one matrix
    product);
  - instances too small to stand on (footprint < `min_area` m^2: chips, pebbles) and those `skip(ob)` names
    (vegetation, people) are left out;
  - `region` (x0, x1, y0, y1): only the instances, and the triangles of the objects, that reach into it;
  - `max_tris`: a hard cap; past it the farthest instances from the region's centre are dropped (logged);
  - results are cached for the current frame within a session (clear() between scene edits; sceneqa.run and
    shot.lens_physics clear it), so sceneqa's frames reuse the static ground.
"""
import bpy
import numpy as np

_CACHE = {}
STATS = {}


def clear():
    _CACHE.clear()


def _tris(me):
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    tr = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tr)
    return co.reshape(-1, 3), tr.reshape(-1, 3)


def _moves(o):
    while o is not None:
        if o.animation_data is not None and (o.animation_data.action is not None or o.animation_data.drivers):
            return True
        o = o.parent
    return False


def _world(co, M):
    return co @ M[:3, :3].T + M[:3, 3]


def _box(lo, hi, M):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float64)
    w = _world(c, M)
    return w.min(0), w.max(0)


def _overlaps(lo, hi, region):
    return region is None or not (hi[0] < region[0] or lo[0] > region[1] or hi[1] < region[2] or lo[1] > region[3])


def collect(objs, region=None, min_area=0.25, skip=None, max_tris=6_000_000, depsgraph=None, instances=True):
    """(vertices float64 Nx3, triangles int32 Mx3) of the objects and (instances=True) their instances (see the
    module doc)."""
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    names = {o.name for o in objs}
    meshes, parts = {}, []                                # parts: (distance to the region centre, verts, tris)
    rc = None if region is None else np.array([(region[0] + region[1]) / 2, (region[2] + region[3]) / 2])
    n_inst = n_small = n_out = n_skip = 0
    for inst in (dg.object_instances if instances else ()):
        if not inst.is_instance or inst.parent is None or inst.parent.original.name not in names:
            continue
        ob = inst.object
        if ob.type != "MESH":
            continue
        if skip is not None and skip(ob.original):
            n_skip += 1
            continue
        key = (ob.original.name, ob.data.as_pointer() if ob.data is not None else 0)
        if key not in meshes:
            try:
                me = ob.to_mesh()
            except RuntimeError:
                me = None
            if me is None:
                meshes[key] = None
                continue
            co, tr = _tris(me)
            ob.to_mesh_clear()
            meshes[key] = (co, tr, co.min(0), co.max(0)) if len(tr) else None
        m = meshes[key]
        if m is None:
            continue
        co, tr, lo, hi = m
        M = np.array(inst.matrix_world, np.float64)
        wlo, whi = _box(lo, hi, M)
        if (whi[0] - wlo[0]) * (whi[1] - wlo[1]) < min_area:
            n_small += 1
            continue
        if not _overlaps(wlo, whi, region):
            n_out += 1
            continue
        d = 0.0 if rc is None else float(np.hypot(*((wlo[:2] + whi[:2]) / 2 - rc)))
        parts.append((d, _world(co, M), tr))
        n_inst += 1
    for o in objs:                                        # the objects themselves (terrain, monument shells)
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            me = None
        if me is None:
            continue
        co, tr = _tris(me)
        ev.to_mesh_clear()
        if not len(tr):
            continue
        w = _world(co, np.array(ev.matrix_world, np.float64))
        if region is not None:                            # only the triangles that reach into the region
            tv = w[tr]
            keep = (tv[:, :, 0].max(1) >= region[0]) & (tv[:, :, 0].min(1) <= region[1]) & \
                   (tv[:, :, 1].max(1) >= region[2]) & (tv[:, :, 1].min(1) <= region[3])
            tr = tr[keep]
            if not len(tr):
                continue
        parts.append((-1.0, w, tr))                       # the objects always stay
    parts.sort(key=lambda p: p[0])
    V, T, base, nt, dropped = [], [], 0, 0, 0
    for d, w, tr in parts:
        if max_tris and nt + len(tr) > max_tris and d >= 0:
            dropped += 1
            continue
        V.append(w)
        T.append(tr + base)
        base += len(w)
        nt += len(tr)
    STATS.update(instances=n_inst, small=n_small, outside=n_out, skipped=n_skip, dropped=dropped, tris=nt,
                 meshes=len(meshes))
    if not T:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32)
    return np.concatenate(V), np.concatenate(T)


def tree(v, t):
    """BVHTree of numpy vertices / triangles (None when empty)."""
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True) if len(t) else None


def of_objects(objs, region=None):
    """(BVHTree or None, vertices) of these objects' evaluated meshes only (no instances, no cache): water
    surfaces, solids, a terrain. The numpy path every engine BVH uses (tests/test_groundbvh.py forbids the
    per-vertex Python one)."""
    v, t = collect(list(objs), region=region, instances=False, max_tris=None)
    return tree(v, t), v


def build(objs, region=None, min_area=0.25, skip=None, max_tris=6_000_000, cache=True, instances=True):
    """mathutils BVHTree of collect(...), or None when there is nothing. Cached per (objects, region, frame when
    one of them moves) until clear()."""
    from mathutils.bvhtree import BVHTree
    if not objs:
        return None
    sc = bpy.context.scene
    key = (frozenset(o.name for o in objs), None if region is None else tuple(round(x, 2) for x in region),
           min_area, max_tris, sc.frame_current if any(_moves(o) for o in objs) else None,
           None if skip is None else id(skip), instances)
    if cache and key in _CACHE:
        return _CACHE[key]
    v, t = collect(objs, region, min_area, skip, max_tris, instances=instances)
    bvh = tree(v, t)
    if cache:
        _CACHE[key] = bvh
    return bvh
