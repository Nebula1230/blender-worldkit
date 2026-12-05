"""Primitive meshes through the data API (bmesh), never bpy.ops.mesh.primitive_*.

Every operator call updates the whole view layer, so its cost grows with the scene: late in a build, with tens of
thousands of objects, the oars, beams and lintels of one town cost minutes (2026-12-03 preview: 1669 s of view-layer
updates over 10 shots, most of it from boats.cyl). These build the same geometry (centred like the operators, UVs
included) in microseconds and link the object to `collection` (default: the active collection, as an operator does).

    from worldkit import prims
    prims.cylinder("oar", p0, p1, 0.04, wood)                 # from p0 to p1
    prims.cone("mould", 0.16, 0.08, 0.28, location=(x, y, z), mat=clay)
    prims.uv_sphere("oven", 0.8, location=(x, y, 0), segments=20, rings=10, mat=clay)
    prims.cube("crate", 0.5, location=(x, y, 0.25))

tests/test_prims.py forbids bpy.ops.mesh.primitive_* in the engine (worldkit/, examples excepted).
"""
import bmesh
import bpy
from mathutils import Matrix, Vector


def _finish(name, bm, mat=None, collection=None, location=None, rotation=None, parent=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(ob)
    if location is not None:
        ob.location = Vector(location)
    if rotation is not None:
        if len(rotation) == 4:
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = rotation
        else:
            ob.rotation_euler = rotation
    if mat is not None:
        me.materials.append(mat)
    if parent is not None:
        ob.parent = parent
    return ob


def fill_holes(bm, edges=None):
    """Close the holes bounded by `edges` (default: every boundary edge of bm) with faces; returns the new faces.
    bmesh.ops.holes_fill fills nothing in Blender 4.5 (found 2026-12-05: fracture pieces stayed open shells, the
    chipped stone blocks kept their holes); edgeloop_fill closes each loop, contextual_create what is left."""
    edges = [e for e in (edges if edges is not None else bm.edges) if e.is_valid and e.is_boundary]
    if not edges:
        return []
    faces = []
    try:
        faces += bmesh.ops.edgeloop_fill(bm, edges=edges).get("faces", [])
    except Exception:                                    # noqa: BLE001 (loops that cross: fall through)
        pass
    left = [e for e in edges if e.is_valid and e.is_boundary]
    if left:
        try:
            faces += bmesh.ops.contextual_create(bm, geom=left).get("faces", [])
        except Exception:                                # noqa: BLE001
            pass
    return faces


def _bm_uv():
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    return bm


def cone_mesh(bm, r1, r2, depth, segments=32, matrix=None):
    """Add a capped cone / cylinder along Z, centred on its middle (as primitive_cone_add), to `bm`."""
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r1, radius2=r2,
                          depth=depth, matrix=matrix or Matrix(), calc_uvs=True)
    return bm


def cone(name, r1, r2, depth, location=(0, 0, 0), rotation=None, segments=32, mat=None, collection=None,
         parent=None):
    return _finish(name, cone_mesh(_bm_uv(), r1, r2, depth, segments), mat, collection, location, rotation, parent)


def cylinder(name, p0, p1, r, mat=None, parent=None, verts=10, collection=None):
    """A capped cylinder from p0 to p1 (radius r, `verts` sides), its origin at the middle, its local Z along
    p1 - p0 (quaternion rotation), like primitive_cylinder_add placed and turned by hand."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    return _finish(name, cone_mesh(_bm_uv(), r, r, d.length, verts), mat, collection, (p0 + p1) / 2,
                   d.to_track_quat("Z", "Y"), parent)


def uv_sphere(name, radius, location=(0, 0, 0), segments=32, rings=16, mat=None, collection=None, parent=None):
    bm = _bm_uv()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius, calc_uvs=True)
    return _finish(name, bm, mat, collection, location, None, parent)


def cube(name, size=1.0, location=(0, 0, 0), mat=None, collection=None, parent=None):
    bm = _bm_uv()
    bmesh.ops.create_cube(bm, size=size, calc_uvs=True)
    return _finish(name, bm, mat, collection, location, None, parent)
