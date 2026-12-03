"""GPU-friendly instancing for any scene: thousands of copies of a few source objects for almost no memory.

    from worldkit import instancing as inst
    col = inst.variants("palms", [obj_a, obj_b, obj_c])          # source objects (not linked to the scene)
    inst.place("grove", col, [(x, y, z, rx, ry, rz, sx, sy, sz, idx), ...])
    inst.place_cells("crops", col, pts, cell=60)                    # one object per 60 m cell (snapping/culling)

A geometry-nodes Instance on Points reads per-point attributes rot/scl/idx from a vertex-only mesh and picks
the variant by index (Collection Info, children sorted by name: variants() names them in order). Static: the
GPU builds the instance BVH once and nothing is re-evaluated per frame.
"""
import math

import bpy
import numpy as np


def variants(name, objs):
    """A collection (not linked to the scene) of source objects, named in index order."""
    col = bpy.data.collections.new(name)
    for i, o in enumerate(objs):
        o.name = f"{name}_{i:03d}"
        o["detailed"] = 1
        col.objects.link(o)
    return col


def group(col):
    name = "inst_" + col.name
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    def named(dt, nm):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dt
        n.inputs["Name"].default_value = nm
        return n.outputs["Attribute"]
    m2p = N.new("GeometryNodeMeshToPoints")
    L.new(gi.outputs[0], m2p.inputs["Mesh"])
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    L.new(m2p.outputs["Points"], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True
    L.new(named("INT", "idx"), iop.inputs["Instance Index"])
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(named("FLOAT_VECTOR", "rot"), e2r.inputs["Euler"])
    L.new(e2r.outputs["Rotation"], iop.inputs["Rotation"])
    L.new(named("FLOAT_VECTOR", "scl"), iop.inputs["Scale"])
    L.new(iop.outputs["Instances"], go.inputs[0])
    return ng


def place(name, col, pts, location=(0.0, 0.0, 0.0), parent=None):
    """pts: (x, y, z, rx, ry, rz, sx, sy, sz, idx) in the object's local space."""
    me = bpy.data.meshes.new(name)
    n = len(pts)
    if n:
        a = np.asarray(pts, dtype=np.float64)
        me.vertices.add(n)
        me.vertices.foreach_set("co", a[:, 0:3].astype(np.float32).ravel())
        me.attributes.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a[:, 3:6].astype(np.float32).ravel())
        me.attributes.new("scl", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a[:, 6:9].astype(np.float32).ravel())
        me.attributes.new("idx", "INT", "POINT").data.foreach_set("value", a[:, 9].astype(np.int32))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["detailed"] = 1
    ob.location = location
    if parent is not None:
        ob.parent = parent
    if n:
        ob.modifiers.new("instances", "NODES").node_group = group(col)
    return ob


def place_cells(name, col, pts, cell=60.0, keep_out=()):
    """Split pts into cell objects (each located at its centre) so each can be snapped or culled on its own.
    keep_out: (x0, x1, y0, y1) rectangles where nothing is placed."""
    groups = {}
    for p in pts:
        if any(r[0] < p[0] < r[1] and r[2] < p[1] < r[3] for r in keep_out):
            continue
        groups.setdefault((math.floor(p[0] / cell), math.floor(p[1] / cell)), []).append(p)
    out = []
    for (i, j), g in groups.items():
        cx = sum(p[0] for p in g) / len(g)
        cy = sum(p[1] for p in g) / len(g)
        out.append(place(f"{name}_{i}_{j}", col, [(p[0] - cx, p[1] - cy, *p[2:]) for p in g], location=(cx, cy, 0.0)))
    return out


def group_with_base(col):
    """Like group(), but keeps the object's own mesh: points flagged is_pt become instances, the rest stays."""
    name = "inst_" + col.name
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    def named(dt, nm):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dt
        n.inputs["Name"].default_value = nm
        return n.outputs["Attribute"]
    isp = named("BOOLEAN", "is_pt")
    m2p = N.new("GeometryNodeMeshToPoints")
    L.new(gi.outputs[0], m2p.inputs["Mesh"])
    L.new(isp, m2p.inputs["Selection"])
    dele = N.new("GeometryNodeDeleteGeometry")
    dele.domain = "POINT"
    L.new(gi.outputs[0], dele.inputs["Geometry"])
    L.new(isp, dele.inputs["Selection"])
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    L.new(m2p.outputs["Points"], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True
    L.new(named("INT", "idx"), iop.inputs["Instance Index"])
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(named("FLOAT_VECTOR", "rot"), e2r.inputs["Euler"])
    L.new(e2r.outputs["Rotation"], iop.inputs["Rotation"])
    L.new(named("FLOAT_VECTOR", "scl"), iop.inputs["Scale"])
    j = N.new("GeometryNodeJoinGeometry")
    L.new(iop.outputs["Instances"], j.inputs[0])
    L.new(dele.outputs[0], j.inputs[0])
    L.new(j.outputs[0], go.inputs[0])
    return ng


def instancer(name, col, pts, bm=None, mats=(), parent=None, location=(0.0, 0.0, 0.0)):
    """One object holding a real mesh (`bm`, optional: a ramp, a deck) plus instances of col's objects at pts
    (x, y, z, rx, ry, rz, sx, sy, sz, idx) in its local space; e.g. a ramp with its timbers in one object."""
    me = bpy.data.meshes.new(name)
    if bm is not None:
        bm.to_mesh(me)
        bm.free()
    nb = len(me.vertices)
    n = len(pts)
    if n:
        a = np.asarray(pts, dtype=np.float64)
        co = np.zeros((nb + n) * 3, dtype=np.float32)
        if nb:
            base = np.zeros(nb * 3, dtype=np.float32)
            me.vertices.foreach_get("co", base)
            co[:nb * 3] = base
        me.vertices.add(n)
        co[nb * 3:] = a[:, 0:3].astype(np.float32).ravel()
        me.vertices.foreach_set("co", co)
        tot = nb + n
        isp = np.zeros(tot, dtype=bool)
        isp[nb:] = True
        rot = np.zeros((tot, 3), dtype=np.float32)
        rot[nb:] = a[:, 3:6]
        scl = np.ones((tot, 3), dtype=np.float32)
        scl[nb:] = a[:, 6:9]
        idx = np.zeros(tot, dtype=np.int32)
        idx[nb:] = a[:, 9].astype(np.int32)
        me.attributes.new("is_pt", "BOOLEAN", "POINT").data.foreach_set("value", isp)
        me.attributes.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rot.ravel())
        me.attributes.new("scl", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", scl.ravel())
        me.attributes.new("idx", "INT", "POINT").data.foreach_set("value", idx)
    me.update()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["detailed"] = 1
    ob.location = location
    if parent is not None:
        ob.parent = parent
    if n:
        ob.modifiers.new("instances", "NODES").node_group = group_with_base(col)
    return ob


def instancer_cells(name, col, pts, cell=60.0, keep_out=()):
    """instancer() split into cell objects at their centres (each can be dropped onto terrain on its own)."""
    groups = {}
    for p in pts:
        if any(r[0] < p[0] < r[1] and r[2] < p[1] < r[3] for r in keep_out):
            continue
        groups.setdefault((math.floor(p[0] / cell), math.floor(p[1] / cell)), []).append(p)
    out = []
    for (i, j), g in groups.items():
        cx = sum(p[0] for p in g) / len(g)
        cy = sum(p[1] for p in g) / len(g)
        loc = [(p[0] - cx, p[1] - cy, *p[2:]) for p in g]
        out.append(instancer(f"{name}_{i}_{j}", col, loc, location=(cx, cy, 0.0)))
    return out


# ---------------------------------------------------------------- points back onto a ground that changed after them
def point_instancers(scene=None):
    """Unparented objects of place() / instancer() whose instances stand on the world: their point vertices
    (all vertices of a vertex-only mesh, the is_pt ones of an instancer with a mesh)."""
    sc = scene or bpy.context.scene
    out = []
    for o in sc.objects:
        if o.type != "MESH" or o.parent is not None or o.hide_render or "idx" not in o.data.attributes:
            continue
        if not any(m.type == "NODES" and m.node_group and m.node_group.name.startswith("inst_") for m in o.modifiers):
            continue
        out.append(o)
    return out


def _point_mask(me):
    n = len(me.vertices)
    if "is_pt" in me.attributes:
        m = np.zeros(n, dtype=bool)
        me.attributes["is_pt"].data.foreach_get("value", m)
        return m
    return np.ones(n, dtype=bool) if not me.polygons else np.zeros(n, dtype=bool)


def drop_points(objs, ground, up=2.0, reach=6.0, max_shift=3.0):
    """Put each instance point back on the surface under it (a prop placed at z = 0 before the terrain got its
    relief: a log floating over a dip, a jar sunk into a bump). ground: a BVHTree or objects (any solids: a quay or
    a deck counts as support). The point keeps its own height above the support it was built on (a stacked block
    stays stacked): its original local z is stored once (attribute z0), so a second call is idempotent. A support
    farther than max_shift m away is left alone (a point on purpose on a roof). Returns the number of points moved."""
    from mathutils import Vector
    if not isinstance(ground, (list, tuple)):
        bvh = ground
    else:
        from . import groundbvh                          # numpy, only the supports' triangles near the points
        bvh, _ = groundbvh.of_objects(ground, region=points_region(objs, pad=reach + max_shift))
    if bvh is None:
        return 0
    moved = 0
    down = Vector((0.0, 0.0, -1.0))
    for o in objs:
        me = o.data
        n = len(me.vertices)
        mask = _point_mask(me)
        if not n or not mask.any():
            continue
        co = np.zeros(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        if "z0" in me.attributes:
            z0 = np.zeros(n, dtype=np.float32)
            me.attributes["z0"].data.foreach_get("value", z0)
        else:
            z0 = co[:, 2].copy()
            me.attributes.new("z0", "FLOAT", "POINT").data.foreach_set("value", z0)
        M = o.matrix_world
        Mi = M.inverted()
        base = M.translation.z                                  # the level the points were built on (z = 0 local)
        for i in np.nonzero(mask)[0]:
            w = M @ Vector((float(co[i, 0]), float(co[i, 1]), 0.0))
            hit = bvh.ray_cast(Vector((w.x, w.y, base + up)), down, up + reach)
            if hit[0] is None or abs(hit[0].z - base) > max_shift:
                continue
            target = Mi @ Vector((w.x, w.y, hit[0].z))
            nz = target.z + float(z0[i])
            if abs(nz - co[i, 2]) > 1e-4:
                co[i, 2] = nz
                moved += 1
        me.vertices.foreach_set("co", co.ravel())
        me.update()
    return moved


def supports(scene=None, classify=None, skip=("people", "vegetation", "water", "sky")):
    """The meshes instances may stand on: every rendered mesh with faces that is not a point instancer, people,
    vegetation, water, sky or a volume (atmosphere boxes)."""
    sc = scene or bpy.context.scene
    if classify is None:
        from . import passes
        classify = passes.class_of
    pts = set(point_instancers(sc))
    out = []
    for o in sc.objects:
        if o.type != "MESH" or o.hide_render or o in pts or not o.data.polygons:
            continue
        if o.name.startswith(("atmos", "dust", "WK_", "wk_", "scatter_")) or classify(o) in skip:
            continue
        if any(s.material and s.material.node_tree and any(n.bl_idname.startswith("ShaderNodeVolume")
                                                            for n in s.material.node_tree.nodes)
               for s in o.material_slots):
            continue
        out.append(o)
    return out


def points_region(objs, pad=8.0):
    """(x0, x1, y0, y1) around the points of these point instancers (world, +pad m), None without points: where a
    ground BVH must reach to test them (worldkit.groundbvh region)."""
    xs, ys = [], []
    for o in objs:
        me = o.data
        n = len(me.vertices)
        if not n:
            continue
        co = np.zeros(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3).astype(np.float64)
        M = np.array(o.matrix_world, np.float64)
        w = co @ M[:3, :3].T + M[:3, 3]
        xs += [w[:, 0].min(), w[:, 0].max()]
        ys += [w[:, 1].min(), w[:, 1].max()]
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad) if xs else None


def point_gaps(objs, bvh, sample=400, up=2.0, reach=6.0):
    """{object name: (points tested, floating, sunk, worst gap m)} for point instancers: each sampled point's
    height over the first surface under it (> 0 floating, < 0 inside a solid seen from above)."""
    from mathutils import Vector
    down = Vector((0.0, 0.0, -1.0))
    out = {}
    for o in objs:
        me = o.data
        n = len(me.vertices)
        mask = _point_mask(me)
        idx = np.nonzero(mask)[0]
        if not len(idx):
            continue
        idx = idx[::max(1, len(idx) // sample)]
        co = np.zeros(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        z0 = None
        if "z0" in me.attributes:
            z0 = np.zeros(n, dtype=np.float32)
            me.attributes["z0"].data.foreach_get("value", z0)
        M = o.matrix_world
        fl = sk = 0
        worst = 0.0
        for i in idx:
            off = float(z0[i]) if z0 is not None else 0.0     # the point's own height above its support
            p = M @ Vector((float(co[i, 0]), float(co[i, 1]), float(co[i, 2]) - off))
            hit = bvh.ray_cast(p + Vector((0, 0, up)), down, up + reach)
            if hit[0] is None:
                continue
            gap = p.z - hit[0].z
            if gap > 0.3:
                fl += 1
            elif gap < -0.3:
                sk += 1
            if abs(gap) > abs(worst):
                worst = gap
        out[o.name] = (len(idx), fl, sk, round(worst, 2))
    return out


def near_camera_points(objs, eyes, radius=2.5):
    """{object name: [point indices]} of instance points closer than `radius` m to any camera position in `eyes`
    (a list of world points: the camera path sampled over the shot)."""
    if not eyes:
        return {}
    E = np.asarray([tuple(e) for e in eyes], dtype=np.float64)
    lo, hi = E.min(axis=0) - radius, E.max(axis=0) + radius
    out = {}
    for o in objs:
        me = o.data
        n = len(me.vertices)
        mask = _point_mask(me)
        if not n or not mask.any():
            continue
        co = np.zeros(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        M = np.asarray(o.matrix_world, dtype=np.float64)
        W = co.reshape(n, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        shown = np.ones(n, dtype=bool)
        if "scl" in me.attributes:                       # points already hidden (scale 0) do not count
            sc3 = np.zeros(n * 3, dtype=np.float32)
            me.attributes["scl"].data.foreach_get("vector", sc3)
            shown = np.abs(sc3.reshape(n, 3)).max(axis=1) > 1e-6
        cand = np.nonzero(mask & shown & np.all(W > lo, axis=1) & np.all(W < hi, axis=1))[0]
        hit = [int(i) for i in cand if np.min(np.linalg.norm(E - W[i], axis=1)) < radius]
        if hit:
            out[o.name] = hit
    return out


def clear_near_camera(scene=None, radius=3.0, step=5, log=print):
    """Hide the scattered props (instance points) the camera passes within `radius` m of: a basket or a jar 1-3 m
    from the lens is an out-of-focus blob in the frame corner, never a readable prop. The point's scale is set to 0
    (attribute scl), so indices and seeds of the rest stay. worldkit.shot runs it after the camera (cfg
    "clear_near_props": metres, 0 turns it off). Returns the number of points hidden."""
    from . import track
    sc = scene or bpy.context.scene
    cam = sc.camera
    if cam is None:
        return 0
    eyes = [track.camera_at(cam, f)[0].translation.copy() for f in range(sc.frame_start, sc.frame_end + 1, max(1, step))]
    hits = near_camera_points(point_instancers(sc), eyes, radius)
    n = 0
    for name, idx in hits.items():
        me = sc.objects[name].data
        if "scl" not in me.attributes:
            continue
        scl = np.zeros(len(me.vertices) * 3, dtype=np.float32)
        me.attributes["scl"].data.foreach_get("vector", scl)
        scl = scl.reshape(-1, 3)
        scl[idx] = 0.0
        me.attributes["scl"].data.foreach_set("vector", scl.ravel())
        me.update()
        n += len(idx)
    if n and log:
        log(f"[instancing] {n} props within {radius:.1f} m of the camera path hidden ({len(hits)} instancers)")
    return n
