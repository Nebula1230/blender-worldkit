"""Fracture a mesh into Voronoi pieces, once, at build time (no add-on: Cell Fracture is an extension that may not be
installed, and a rigid-body simulation would run per frame on the CPU). Pieces are closed meshes; their cut faces get
the object's second material slot (`inside`), so marble shows its veins inside, stone its fresh core.

    from worldkit import fracture
    pieces = fracture.voronoi(obj, n=60, seed=3, inside=mat)   # the original is hidden; pieces at their rest place
    for p in pieces: p["wk_rest"], p["wk_centroid"]            # rest location and the piece's centre (to animate)

Each cell is the mesh cut by the bisector planes toward its nearest seeds (`neighbours`, 16: farther ones never cut a
cell of a convex-ish solid), the cut holes filled. A source open at its base (a scan) is closed first, or its pieces
would be thin shells; every piece is turned the right way out by its signed volume.
"""
import random


def voronoi(obj, n=40, seed=0, inside=None, neighbours=16, collection=None, keep_original=False):
    """Voronoi pieces of `obj` (a mesh), as new objects at the original's transform. Seeds are random points inside
    the mesh (rejection by ray parity). Returns the pieces (empty cells dropped)."""
    import bmesh
    import bpy
    from mathutils import Vector
    rnd = random.Random(seed)
    me = obj.data
    bm0 = bmesh.new()
    bm0.from_mesh(me)
    from .prims import fill_holes
    fill_holes(bm0)                                 # a scan open at its base: closed first, or its pieces are shells
    bmesh.ops.remove_doubles(bm0, verts=bm0.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm0, faces=bm0.faces)
    bm0.normal_update()
    from . import groundbvh
    import numpy as np
    bm0.verts.index_update()
    tris = np.array([[lp.vert.index for lp in t] for t in bm0.calc_loop_triangles()], np.int64)
    tree = groundbvh.tree(np.array([tuple(v.co) for v in bm0.verts], np.float64), tris)
    lo = Vector([min(v.co[i] for v in bm0.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm0.verts) for i in range(3)])

    def inside_mesh(p):
        hits, o, d = 0, p.copy(), Vector((0.31, 0.53, 0.79)).normalized()
        while True:
            loc, _n, _i, _dist = tree.ray_cast(o, d)
            if loc is None:
                return hits % 2 == 1
            hits += 1
            o = loc + d * 1e-5

    seeds, tries = [], 0
    while len(seeds) < n and tries < n * 200:
        tries += 1
        p = Vector([rnd.uniform(lo[i], hi[i]) for i in range(3)])
        if inside_mesh(p):
            seeds.append(p)
    if inside is not None and inside.name not in [m.name for m in me.materials if m]:
        me.materials.append(inside)
    inside_idx = next((i for i, m in enumerate(me.materials) if m is inside), len(me.materials) - 1) \
        if inside is not None else 0
    col = collection or (obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection)
    pieces = []
    for i, s in enumerate(seeds):
        bm = bm0.copy()
        near = sorted((t for j, t in enumerate(seeds) if j != i), key=lambda t: (t - s).length)[:neighbours]
        for t in near:
            nrm = (t - s).normalized()
            mid = (s + t) * 0.5
            res = bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=mid,
                                         plane_no=nrm, clear_outer=True)
            cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
            if not bm.faces:
                break
            if cut:
                for f in fill_holes(bm, cut):
                    f.material_index = inside_idx
        if len(bm.faces) < 4:
            bm.free()
            continue
        for f in fill_holes(bm):                                # a cut whose fill failed: close what is left
            f.material_index = inside_idx
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        vol = sum(f.verts[0].co.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0
                  for f in bm.faces for k in range(1, len(f.verts) - 1))
        if vol < 0:                                  # recalc can pick inside-out on a sliver: the volume decides
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        c = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
        for v in bm.verts:
            v.co -= c                                    # origin at the piece's centre (it turns about itself)
        pm = bpy.data.meshes.new(f"{obj.name}_piece{i:03d}")
        bm.to_mesh(pm)
        bm.free()
        for m in me.materials:
            pm.materials.append(m)
        po = bpy.data.objects.new(pm.name, pm)
        col.objects.link(po)
        po.matrix_world = obj.matrix_world.copy()
        po.location = obj.matrix_world @ c
        po["wk_centroid"] = list(c)
        po["wk_rest"] = list(po.location)
        pieces.append(po)
    bm0.free()
    if not keep_original:
        obj.hide_render = obj.hide_viewport = True
    return pieces
