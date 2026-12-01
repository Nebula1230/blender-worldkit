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
