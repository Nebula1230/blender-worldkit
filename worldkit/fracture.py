"""Fracture a mesh into Voronoi pieces, once, at build time (no add-on: Cell Fracture is an extension that may not be
installed, and a rigid-body simulation would run per frame on the CPU). Pieces are closed meshes; their cut faces get
the object's second material slot (`inside`), so marble shows its veins inside, stone its fresh core. `burst` then
blows them apart and back with drivers of a loop window (periodic, no simulation), keeping a camera's path clear.

    from worldkit import fracture
    pieces = fracture.voronoi(obj, n=60, seed=3, inside=mat)   # the original is hidden; pieces at their rest place
    for p in pieces: p["wk_rest"], p["wk_centroid"]            # rest location and the piece's centre (to animate)
    fracture.burst(pieces, N, gate=loops.window(c, w, 1), crack_gate=loops.window(c, 1.6 * w, 1),
                   clear=[(a, b, 0.6)], limit=lambda q, r: room.clamp(q, y=(-1 + r, 1 - r)))
    fracture.seam_glow(mat, N, f"{crack}*(1-{gate})")          # the cracks glow before the pieces fly

Each cell is the mesh cut by the bisector planes toward its nearest seeds (`neighbours`, 16: farther ones never cut a
cell of a convex-ish solid), the cut holes filled. A source that is not watertight (a scan: open at its base, its
chains and folds separate overlapping shells) is first replaced by a solid copy (`solid`: voxels the scan encloses,
meshed, its UVs and materials transferred back), or its pieces are hollow eggshells (the gothic statue: 0.05 m3 of
pieces from a 0.17 m3 figure, 2026-12-07); every piece is turned the right way out by its signed volume.
"""
import random


def closed(me):
    """True when the mesh `me` is watertight: every edge shared by exactly two faces."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    ok = len(bm.faces) > 0 and all(e.is_manifold and not e.is_boundary for e in bm.edges)
    bm.free()
    return ok


def solid(obj, voxel=0.025, max_polys=30000, miss=1, smooth=4, collection=None, name=None, inset=0.0, erode=0.0):
    """A watertight solid copy of `obj` (a scan: open, folded, overlapping shells), in world space: the voxels (`voxel`
    m) it encloses (at most `miss` of 10 rays from a voxel escape: a crease or a hole does not empty it), meshed
    (Geometry Nodes points -> volume -> mesh, smoothed `smooth` times, decimated to about `max_polys` faces), with the
    scan's UVs (each face mapped through the scan triangle nearest its centre: no texture smeared across a
    UV seam) and each face's material taken from the nearest scan face; `inset` m pulled in along its normals.
    erode: a morphological opening of the voxels (keep those at least `erode` m from the scan's surface, then grow
    them back by `erode`): the core keeps out of what is thinner than about 2 x erode (a chain, a crown's points, a
    finger) and is whole elsewhere, so under the scan's own skin (voronoi skin=) no voxel lump shows through a thin
    part (the hall statue's chains and crown, 2026-12-07); those parts are skin only.
    Returns the new object (the source is left as it was)."""
    import bmesh
    import bpy
    from mathutils import Vector
    dg = bpy.context.evaluated_depsgraph_get()
    src = obj.evaluated_get(dg)
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bm.transform(obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    import numpy as np
    from . import groundbvh                                 # the engine's one BVH path (tests/test_groundbvh.py)
    tree = groundbvh.tree(np.array([tuple(v.co) for v in bm.verts], np.float64),
                          np.array([[v.index for v in f.verts] for f in bm.faces], np.int64))   # index = face
    mats = [f.material_index for f in bm.faces]
    uvl = bm.loops.layers.uv.active
    tris = [([lp.vert.co.copy() for lp in f.loops], [Vector((*lp[uvl].uv, 0.0)) for lp in f.loops])
            for f in bm.faces] if uvl is not None else None
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    bm.free()
    dirs = [Vector(d).normalized() for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                                             (1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))]
    far = (hi - lo).length * 2.0
    n = [int((hi[i] - lo[i]) / voxel) + 1 for i in range(3)]
    pts = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                p = lo + Vector(((i + 0.5) * voxel, (j + 0.5) * voxel, (k + 0.5) * voxel))
                out = 0
                for d in dirs:
                    if tree.ray_cast(p, d, far)[0] is None:
                        out += 1
                        if out > miss:
                            break
                if out <= miss:
                    pts.append(p)
    if erode and pts:                                       # opening: erode, then grow back around what is left
        from mathutils.kdtree import KDTree
        deep = [p for p in pts if tree.find_nearest(p)[3] >= erode]
        kd = KDTree(len(deep))
        for i, p in enumerate(deep):
            kd.insert(p, i)
        kd.balance()
        pts = [p for p in pts if deep and kd.find(p)[2] <= erode + 1e-6]
    if not pts:
        raise ValueError(f"fracture.solid {obj.name}: it encloses no voxel of {voxel} m (erode {erode} m): too thin, "
                         f"a smaller voxel or erode")
    name = name or f"{obj.name}_solid"
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", [c for p in pts for c in p])
    ob = bpy.data.objects.new(name, me)
    (collection or (obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection)).objects.link(ob)
    ng = bpy.data.node_groups.new(f"{name}_voxels", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints")
    p2v = ng.nodes.new("GeometryNodePointsToVolume")
    v2m = ng.nodes.new("GeometryNodeVolumeToMesh")

    def sock(node, nm):                                    # by name among the shown sockets (modes hide some)
        return next(x for x in node.inputs if x.name == nm)
    p2v.resolution_mode = "VOXEL_SIZE"
    sock(p2v, "Voxel Size").default_value = voxel / 2
    sock(p2v, "Radius").default_value = voxel * 0.85
    v2m.resolution_mode = "VOXEL_SIZE"
    sock(v2m, "Voxel Size").default_value = voxel / 2
    sock(v2m, "Threshold").default_value = 0.1
    for a, b in ((gi.outputs[0], m2p.inputs[0]), (m2p.outputs[0], p2v.inputs["Points"]),
                 (p2v.outputs[0], v2m.inputs["Volume"]), (v2m.outputs[0], go.inputs[0])):
        ng.links.new(a, b)
    ob.modifiers.new("voxels", "NODES").node_group = ng
    if smooth:
        sm = ob.modifiers.new("smooth", "SMOOTH")
        sm.iterations, sm.factor = smooth, 0.5
    dg = bpy.context.evaluated_depsgraph_get()
    n0 = len(ob.evaluated_get(dg).data.polygons)
    if n0 > max_polys:
        ob.modifiers.new("decimate", "DECIMATE").ratio = max_polys / n0
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = out
    bpy.data.meshes.remove(old)
    bpy.data.node_groups.remove(ng)
    out.name = name
    if inset:
        nrm = [v.normal.copy() for v in out.vertices]
        for v, nv in zip(out.vertices, nrm):
            v.co -= nv * inset
    out.materials.clear()                                   # the volume mesh comes with one empty slot
    for m in obj.data.materials:
        out.materials.append(m)
    if len(obj.data.materials) > 1:                         # each face: the material of the nearest scan face
        idx = []
        for f in out.polygons:
            _loc, _nrm, fi, _d = tree.find_nearest(Vector(f.center))
            idx.append(mats[fi] if fi is not None else 0)
        out.polygons.foreach_set("material_index", idx)
    if tris:                                                # UVs: each corner from the nearest scan triangle
        from mathutils.geometry import barycentric_transform
        uv = out.uv_layers.new(name="UVMap").data
        for f in out.polygons:
            cf = Vector(f.center)
            _l, _n, fi, _d = tree.find_nearest(cf)          # one scan triangle per face: no smear across a seam
            (a, b, c), (ua, ub, uc) = tris[fi]
            for li in f.loop_indices:
                pos = out.vertices[out.loops[li].vertex_index].co
                pos = cf + (pos - cf) * 0.999
                w = barycentric_transform(pos, a, b, c, ua, ub, uc)
                uv[li].uv = (w.x, w.y)
    for f in out.polygons:
        f.use_smooth = True
    return ob


def _islands(bm):
    """The faces of `bm` grouped by connection through shared edges."""
    seen, out = set(), []
    for f0 in bm.faces:
        if f0 in seen:
            continue
        isl, stack = [], [f0]
        seen.add(f0)
        while stack:
            f = stack.pop()
            isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g not in seen:
                        seen.add(g)
                        stack.append(g)
        out.append(isl)
    return out


def voronoi(obj, n=40, seed=0, inside=None, neighbours=16, collection=None, keep_original=False, solidify="auto",
            voxel=0.025, max_polys=30000, skin=True):
    """Voronoi pieces of `obj` (a mesh), as new objects at the original's transform. Seeds are random points inside
    the mesh (rejection by ray parity). solidify: "auto" cuts a solid copy (`solid`, `voxel`, `max_polys`) when
    `obj` is not watertight (closed), True always, False never. skin (with a solid copy): each piece also takes the
    scan's own surface cut by the same cell, over a core 0.6 voxel inside it and opened by 1.5 voxel (`solid`
    erode: parts thinner than 3 voxels are skin only, no lump through a chain), so a piece shows the scan's detail and texture, not the
    voxel copy's softened one (the hall's first statue read melted, 2026-12-07); its cut faces are the core's. A
    cell with skin but no core is a skin-only piece. Each piece: wk_volume (its core's), wk_skin_area. Returns the
    pieces (empty cells dropped)."""
    import bmesh
    import bpy
    from mathutils import Vector
    rnd = random.Random(seed)
    source = obj
    bm_skin = None
    if solidify is True or (solidify == "auto" and not closed(obj.data)):
        obj = solid(obj, voxel=voxel, max_polys=max_polys, collection=collection,
                    inset=0.6 * voxel if skin else 0.0, erode=1.5 * voxel if skin else 0.0)
        obj.hide_render = obj.hide_viewport = True
        if not keep_original:
            source.hide_render = source.hide_viewport = True
        if skin:                                        # the scan's surface, in the solid's (world) space
            bm_skin = bmesh.new()
            bm_skin.from_mesh(source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
            bm_skin.transform(source.matrix_world @ obj.matrix_world.inverted())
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
        planes = [((s + t) * 0.5, (t - s).normalized()) for t in near]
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
            if bm_skin is None:
                bm.free()
                continue
            bm.clear()                                          # no core here: the skin alone (a thin part's)
        for f in fill_holes(bm):                                # a cut whose fill failed: close what is left
            f.material_index = inside_idx
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        vol = 0.0
        for isl in _islands(bm):                     # each island by its own volume (a cell can hold two: a sliver
            v_i = sum(f.verts[0].co.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0   # wound inside out
                      for f in isl for k in range(1, len(f.verts) - 1))                  # under a bigger one)
            if abs(v_i) < 1e-7:                      # dust (under 0.1 cm3): dropped
                bmesh.ops.delete(bm, geom=isl, context="FACES")
                continue
            if v_i < 0:                              # recalc can pick inside-out on a sliver: the volume decides
                bmesh.ops.reverse_faces(bm, faces=isl)
            vol += abs(v_i)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        if len(bm.faces) < 4 and bm_skin is None:
            bm.free()
            continue
        skin_area = 0.0
        if bm_skin is not None:                          # the scan's own surface in this cell, over the core
            sk = bm_skin.copy()
            for co, no in planes:
                bmesh.ops.bisect_plane(sk, geom=list(sk.verts) + list(sk.edges) + list(sk.faces), plane_co=co,
                                       plane_no=no, clear_outer=True)
                if not sk.faces:
                    break
            if sk.faces:
                skin_area = sum(f.calc_area() for f in sk.faces)
                tmp = bpy.data.meshes.new("_skin_tmp")
                sk.to_mesh(tmp)
                for lay in tmp.uv_layers[:1]:
                    lay.name = "UVMap"                   # one UV map with the core's
                bm.from_mesh(tmp)
                bpy.data.meshes.remove(tmp)
            sk.free()
        if len(bm.faces) < 4:                                    # neither core nor skin in this cell
            bm.free()
            continue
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
        po["wk_volume"] = abs(vol)
        po["wk_skin_area"] = skin_area
        pieces.append(po)
    bm0.free()
    if bm_skin is not None:
        bm_skin.free()
    if obj is not source:                                   # the solid copy has done its work: no hidden helper
        me_s = obj.data                                     # left in the scene (sceneqa took it for ground)
        bpy.data.objects.remove(obj, do_unlink=True)
        if me_s.users == 0:
            bpy.data.meshes.remove(me_s)
    elif not keep_original:
        obj.hide_render = obj.hide_viewport = True
    return pieces


def _radius(ob):
    """The distance from a piece's origin (its centre) to its farthest vertex, in world units."""
    sc = max(abs(x) for x in ob.scale)
    return sc * max((v.co.length for v in ob.data.vertices), default=0.0)


def _tube_hit(q, r, tubes):
    """The first tube (a, b, radius) that a ball at q of radius r enters, as (axis point, need), else None."""
    for a, b, rad in tubes:
        ab = b - a
        t = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, (q - a).dot(ab) / ab.length_squared))
        c = a + ab * t
        if (q - c).length < rad + r:
            return c, rad + r, ab
    return None


def clear_of(q, r, tubes, limit=None, tries=16):
    """`q` moved the least distance so a ball of radius `r` there stays out of every tube (a, b, radius) and within
    `limit` (callable(q, r) -> q: the room). Candidates: out of the tube it enters, radially and around its axis.
    Returns q itself when it is already clear."""
    import math
    from mathutils import Matrix, Vector
    q = limit(q, r) if limit else q
    hit = _tube_hit(q, r, tubes)
    if hit is None:
        return q
    best = None
    for _ in range(3):                                   # leaving one tube may land in another
        c, need, ab = hit
        axis = ab.normalized() if ab.length > 1e-9 else Vector((0, 0, 1))
        off = q - c
        off -= axis * off.dot(axis)
        if off.length < 1e-6:
            off = Vector((0, 0, 1)) - axis * axis.z
            if off.length < 1e-6:
                off = Vector((1, 0, 0))
        off.normalize()
        for i in range(tries):
            d = Matrix.Rotation(2 * math.pi * i / tries, 3, axis) @ off
            cand = c + d * need * 1.02                       # same place along the axis, out of it
            cand = limit(cand, r) if limit else cand
            if _tube_hit(cand, r, tubes) is None:
                dist = (cand - q).length
                if best is None or dist < best[0]:
                    best = (dist, cand)
        if best is not None:
            return best[1]
        q = c + off * need * 1.02
        hit = _tube_hit(q, r, tubes)
        if hit is None:
            return limit(q, r) if limit else q
    return q


def burst(pieces, N, gate, start=1, seed=0, centre=None, distance=(0.9, 2.0), lift=0.3, spin=2.5, crack=0.03,
          crack_gate=None, clear=None, limit=None, whole=None, show=0.002):
    """Blow `pieces` (voronoi) apart and back with the loop: each flies from its rest place out from `centre`
    (default their mean), `distance` m (random in the range) along its direction tilted up by `lift`, turning up to
    `spin` rad on each axis, by the driver expression `gate` (0 whole, 1 fully apart: loops.window, power 1 hangs at
    the peak). crack_gate (a wider window): first the pieces part `crack` m (the cracks open, seam_glow lights them).
    clear: tubes [(a, b, radius)] (world points) no piece may be in when fully apart (a camera flying through the
    cloud, a companion beside it); limit(q, r) -> q keeps a piece of radius r inside the room (Segment.clamp).
    whole: the intact original (voronoi keep_original=True), shown while the first gate (crack_gate, else gate) is
    at most `show`, the pieces after it (a solid cut from a scan is a little softer than the scan: the scan stays
    until the cracks open). Periodic in N (drivers of the loop phase). Returns [(piece, apart position)]."""
    import random as _random
    from mathutils import Vector
    from . import loops
    rnd = _random.Random(seed)
    rests = [Vector(p["wk_rest"]) if "wk_rest" in p else p.location.copy() for p in pieces]
    centre = Vector(centre) if centre is not None else sum(rests, Vector()) / max(1, len(rests))
    tubes = [(Vector(a), Vector(b), float(rad)) for a, b, rad in (clear or [])]
    out = []
    for pc, rest in zip(pieces, rests):
        d = rest - centre
        d = d.normalized() if d.length > 1e-4 else Vector((0, 0, 1))
        d = (d + Vector((0, 0, lift))).normalized()
        far = rest + d * rnd.uniform(*distance)
        far = clear_of(far, _radius(pc), tubes, limit)
        cr = d * crack if crack_gate else Vector()
        move = far - rest - cr                           # fully apart (both gates 1): exactly the cleared place
        for ax in range(3):
            expr = f"{rest[ax]:.4f} + {move[ax]:.4f}*{gate}"
            if crack_gate:
                expr += f" + {cr[ax]:.4f}*{crack_gate}"
            loops.driver(pc, "location", ax, N, expr, start=start)
        rot = pc.rotation_euler.copy()
        for ax in range(3):
            loops.driver(pc, "rotation_euler", ax, N, f"{rot[ax]:.4f} + {rnd.uniform(-spin, spin):.3f}*{gate}",
                         start=start)
        pc["wk_apart"] = list(far)
        out.append((pc, far))
    if whole is not None:                                # 1 once the first gate passes `show`, else 0 (no ternary)
        step = f"min(1, max(0, ({crack_gate or gate} - {show})*1000000))"
        for ob, expr in [(whole, step)] + [(pc, f"1 - {step}") for pc in pieces]:
            # the render flag only: a driven hide_viewport stops the depsgraph evaluating a hidden piece, whose
            # place then goes stale for anything reading it (the loop check, sceneqa)
            loops.driver(ob, "hide_render", None, N, expr, start=start)
    return out


def seam_glow(mat, N, expr, colour=(1.0, 0.45, 0.12), strength=8.0, start=1):
    """Make `mat` (the pieces' inside material, a Principled BSDF) glow `colour` at `strength` times the driver
    expression `expr` (e.g. the crack window minus the burst: the seams light up, then cool as the pieces fly).
    Returns the material (unchanged, logged, when it has no Principled BSDF)."""
    from . import loops
    b = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat.use_nodes else None
    if b is None:
        print(f"fracture.seam_glow: {mat.name} has no Principled BSDF, skipped")
        return mat
    b.inputs["Emission Color"].default_value = (*colour, 1)
    sock = b.inputs["Emission Strength"]
    for lk in list(sock.links):
        mat.node_tree.links.remove(lk)
    loops.driver(sock, "default_value", None, N, f"{strength:.3f}*({expr})", start=start)
    mat["wk_seam_glow"] = True
    return mat
