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
    prims.sweep("cornice", prims.section("cornice"), prims.arc_points(17.0, 0, 0.8, z=5.2), mat=oak)  # mouldings
    prims.arch_portal("door", 2.4, 3.6, 4.4, 5.5, 0.5, mat=stone, trim=marble)   # moulded arch, keystone
    prims.lathe("baluster", [(0.04, 0), (0.04, 0.06), (0.02, 0.2), (0.045, 0.45), (0.02, 0.8), (0.04, 0.85)])
    prims.pedestal("plinth", 0.5, 0.5, 1.1, mat=marble, trim=dark_marble, plaque=brass)   # a gallery pedestal
    prims.column("col", 3.0, 0.22, mat=stone, flutes=20, base=True, capital=True)   # Attic base, Doric capital
    prims.prism_bm(bm, [(x, z), ...], y0, y1)                 # a concave outline extruded (a flight's side)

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


def box_uv(bm, faces=None, scale=1.0):
    """UVs by box projection, in metres / scale: each face takes the two axes across its dominant normal axis
    (walls and blocks built from bmesh faces, which otherwise carry zero-area UVs)."""
    uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    for f in (faces if faces is not None else bm.faces):
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        u_i, v_i = [(1, 2), (0, 2), (0, 1)][ax]
        for lp in f.loops:
            lp[uv].uv = (lp.vert.co[u_i] / scale, lp.vert.co[v_i] / scale)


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


# ------------------------------------------------------------------ swept profiles (mouldings, rails, ribs)
def _frames(path, up, closed):
    """Per path point: (tangent, side, upward) and the mitre stretch across a corner (1/cos of half the turn)."""
    import math
    n = len(path)
    out = []
    prev_side = None
    per = up is not None and len(up) == n and hasattr(up[0], "__len__")      # one up vector per path point
    for i, p in enumerate(path):
        if closed:
            a, b = path[(i - 1) % n], path[(i + 1) % n]
            t_in, t_out = (p - a).normalized(), (b - p).normalized()
        else:
            t_in = (p - path[i - 1]).normalized() if i > 0 else (path[1] - p).normalized()
            t_out = (path[i + 1] - p).normalized() if i < n - 1 else t_in
        t = (t_in + t_out)
        t = t.normalized() if t.length > 1e-6 else t_out
        if up is not None:
            ui = Vector(up[i]) if per else Vector(up)
            u = ui - t * ui.dot(t)
            if u.length < 1e-6:                              # the path runs along `up` here: keep the last frame
                u = t.cross(prev_side) if prev_side is not None else t.orthogonal()
        else:                                                # parallel transport (no twist, any direction)
            if prev_side is None:
                u = Vector((0, 0, 1)) - t * t.z
                if u.length < 1e-4:
                    u = t.orthogonal()
            else:
                s = prev_side - t * prev_side.dot(t)
                u = t.cross(s) if s.length > 1e-6 else t.orthogonal()      # then u x t == s: no twist
        u.normalize()
        side = u.cross(t).normalized()
        prev_side = side
        turn = t_in.angle(t_out) if (t_in.length and t_out.length) else 0.0
        bis = (t_out - t_in)
        bis = bis.normalized() if bis.length > 1e-6 else None
        out.append((t, side, u, bis, 1.0 / max(0.2, math.cos(turn / 2))))
    return out


def sweep_bm(bm, profile, path, up=(0.0, 0.0, 1.0), closed=False, closed_profile=True, caps=True, mat_index=0,
             smooth_angle=35.0):
    """Add to `bm` the 2D `profile` [(u, v)] swept along `path` [3D points]: u across (to the path's left), v up
    (`up`, default world Z; a list of one vector per path point, e.g. a surface's normals for a rib that must hang
    off a vault; None = parallel transport for paths that turn vertical). Corners are
    mitred (the section stretched across the turn, so a cornice keeps its depth round a corner). UVs: u along the
    path (metres), v along the profile. Returns the new faces."""
    import math
    path = [Vector(p) for p in path]
    prof = [(float(a), float(b)) for a, b in profile]
    uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    rings = []
    for p, (t, side, u, bis, k) in zip(path, _frames(path, up, closed)):
        ring = []
        for a, b in prof:
            o = side * a + u * b
            if bis is not None and k != 1.0:
                o = o + bis * (o.dot(bis) * (k - 1.0))
            ring.append(bm.verts.new(p + o))
        rings.append(ring)
    # u coordinate along the path, v along the profile
    su = [0.0]
    for a, b in zip(path[:-1], path[1:]):
        su.append(su[-1] + (b - a).length)
    if closed:
        su.append(su[-1] + (path[0] - path[-1]).length)
    sv = [0.0]
    for a, b in zip(prof[:-1], prof[1:]):
        sv.append(sv[-1] + math.dist(a, b))
    if closed_profile:
        sv.append(sv[-1] + math.dist(prof[-1], prof[0]))
    m = len(prof)
    faces = []
    segs = len(path) if closed else len(path) - 1
    jn = m if closed_profile else m - 1
    for i in range(segs):
        ra, rb = rings[i], rings[(i + 1) % len(path)]
        for j in range(jn):
            j2 = (j + 1) % m
            f = bm.faces.new((ra[j], rb[j], rb[j2], ra[j2]))
            f.material_index = mat_index
            for lp, (uu, vv) in zip(f.loops, ((su[i], sv[j]), (su[i + 1], sv[j]), (su[i + 1], sv[j + 1]),
                                             (su[i], sv[j + 1]))):
                lp[uv].uv = (uu, vv)
            faces.append(f)
    if caps and closed_profile and not closed:
        for ring in (list(reversed(rings[0])), rings[-1]):
            try:
                f = bm.faces.new(ring)
                f.material_index = mat_index
                f.normal_update()
                box_uv(bm, [f])
                faces.append(f)
            except ValueError:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    cos_a = math.cos(math.radians(smooth_angle))
    for f in faces:
        f.smooth = True
    for e in {e for f in faces for e in f.edges}:
        lf = e.link_faces
        if len(lf) == 2 and lf[0].normal.dot(lf[1].normal) < cos_a:
            e.smooth = False                                     # crisp arrises, soft curves
    return faces


def sweep(name, profile, path, mat=None, collection=None, up=(0.0, 0.0, 1.0), closed=False, closed_profile=True,
          caps=True, location=None, parent=None):
    """A moulding, rail, cornice or rib: `profile` swept along `path` (see sweep_bm), as a new object."""
    bm = bmesh.new()
    sweep_bm(bm, profile, path, up, closed, closed_profile, caps)
    return _finish(name, bm, mat, collection, location, None, parent)


# a few classic sections (u across, v up), metres; scale them with `section(profile, k)`
PROFILES = {
    "cornice": [(0.0, 0.0), (0.03, 0.0), (0.03, 0.04), (0.06, 0.07), (0.11, 0.1), (0.14, 0.14), (0.16, 0.14),
                (0.16, 0.2), (0.2, 0.22), (0.2, 0.26), (0.0, 0.26)],
    "architrave": [(0.0, -0.01), (0.0, 0.05), (0.04, 0.06), (0.08, 0.06), (0.1, 0.08), (0.2, 0.08), (0.22, 0.05),
                   (0.26, 0.04), (0.28, 0.02), (0.28, -0.01)],
    "rail": [(-0.035, 0.0), (0.035, 0.0), (0.04, 0.03), (0.03, 0.05), (0.0, 0.06), (-0.03, 0.05), (-0.04, 0.03)],
    "rib": [(-0.09, 0.0), (0.09, 0.0), (0.09, 0.08), (0.05, 0.13), (0.02, 0.2), (-0.02, 0.2), (-0.05, 0.13),
            (-0.09, 0.08)],
    "plinth": [(0.0, 0.0), (0.03, 0.0), (0.03, 0.12), (0.015, 0.15), (0.01, 0.17), (0.0, 0.17)],
    "beam": [(-0.12, 0.0), (0.12, 0.0), (0.12, 0.22), (-0.12, 0.22)],
}


def section(profile, k=1.0, ku=None, kv=None):
    """A profile (a name in PROFILES or points) scaled by k (or ku across, kv up)."""
    pts = PROFILES[profile] if isinstance(profile, str) else profile
    ku, kv = ku or k, kv or k
    return [(a * ku, b * kv) for a, b in pts]


def arc_points(radius, a0, a1, z=0.0, steps=24):
    """Points on a horizontal circle (centre at the origin) from angle a0 to a1 (radians)."""
    import math
    return [Vector((radius * math.cos(a0 + (a1 - a0) * i / steps), radius * math.sin(a0 + (a1 - a0) * i / steps), z))
            for i in range(steps + 1)]


def lathe_bm(bm, profile, segments=24, mat_index=0, smooth_angle=35.0):
    """Add to `bm` the solid of revolution of `profile` [(radius, z)] (bottom to top) about Z: balusters, turned
    posts, columns, candles, vases. Ends with radius > 0 are capped. UVs: u round, v along the profile."""
    import math
    uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    rings = []
    for r, z in profile:
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments),
                                    z)) for i in range(segments)])
    sv = [0.0]
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        sv.append(sv[-1] + math.hypot(r1 - r0, z1 - z0))
    faces = []
    for j in range(len(profile) - 1):
        for i in range(segments):
            i2 = (i + 1) % segments
            f = bm.faces.new((rings[j][i], rings[j][i2], rings[j + 1][i2], rings[j + 1][i]))
            for lp, (uu, vv) in zip(f.loops, ((i / segments, sv[j]), ((i + 1) / segments, sv[j]),
                                             ((i + 1) / segments, sv[j + 1]), (i / segments, sv[j + 1]))):
                lp[uv].uv = (uu, vv)
            faces.append(f)
    for ring, (r, _z) in ((rings[0], profile[0]), (rings[-1], profile[-1])):
        if r > 1e-6:
            cap = bm.faces.new(ring)
            cap.normal_update()
            box_uv(bm, [cap])
            faces.append(cap)
    bmesh.ops.remove_doubles(bm, verts=[v for r_ in rings for v in r_], dist=1e-6)   # radius-0 tips
    faces = [f for f in faces if f.is_valid]
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    cos_a = math.cos(math.radians(smooth_angle))
    for f in faces:
        f.material_index = mat_index
        f.smooth = True
    for e in {e for f in faces for e in f.edges}:
        lf = e.link_faces
        if len(lf) == 2 and lf[0].normal.dot(lf[1].normal) < cos_a:
            e.smooth = False
    return faces


def lathe(name, profile, mat=None, collection=None, segments=24, location=None, parent=None):
    """A turned object (see lathe_bm) as a new object, its origin at z = 0 on the axis."""
    bm = bmesh.new()
    lathe_bm(bm, profile, segments)
    return _finish(name, bm, mat, collection, location, None, parent)


# ------------------------------------------------------------------ a gallery pedestal
def _slab(bm, sx, sy, z0, z1, bevel, mi, y0=0.0):
    before = set(bm.faces)
    r = bmesh.ops.create_cube(bm, size=1.0)
    vs = r["verts"]
    for v in vs:
        v.co = Vector((v.co.x * sx, v.co.y * sy + y0, z0 + (v.co.z + 0.5) * (z1 - z0)))
    if bevel:
        es = list({e for v in vs for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=es, offset=bevel, segments=2, affect="EDGES", profile=0.6, clamp_overlap=True)
    for f in bm.faces:                                     # every face made here (a bevel replaces the cube's)
        if f not in before:
            f.material_index = mi


def pedestal(name, width, depth, height, mat=None, trim=None, plaque=None, base=0.1, cap=0.07, overhang=0.035,
             collection=None, location=None):
    """A gallery pedestal: a shaft `width` x `depth` (material `mat`) on a moulded base `base` m tall, under a cap
    `cap` m tall overhanging by `overhang` (`trim`, default mat), its top at `height`; plaque: a material for a
    small label plate on the front (-Y) face. Origin at the floor centre; ob["wk_top"] = height (what stands on it
    goes there)."""
    if height <= base + cap + 0.05:
        raise ValueError(f"pedestal {name}: {height} m is no taller than its base and cap")
    o = overhang
    bm = bmesh.new()
    _slab(bm, width + 2 * o, depth + 2 * o, 0.0, base * 0.55, 0.01, 1)
    _slab(bm, width + o, depth + o, base * 0.55, base, 0.015, 1)
    _slab(bm, width, depth, base, height - cap, 0.004, 0)
    _slab(bm, width + o, depth + o, height - cap, height - cap * 0.55, 0.012, 1)
    _slab(bm, width + 2 * o, depth + 2 * o, height - cap * 0.55, height, 0.008, 1)
    if plaque is not None:
        pw, ph_ = min(0.22, width * 0.5), 0.07
        zc = height - cap - 0.16
        _slab(bm, pw, 0.006, zc - ph_ / 2, zc + ph_ / 2, 0.002, 2, y0=-depth / 2 - 0.003)
    bm.normal_update()
    box_uv(bm, None, 1.0)
    mats = [mat, trim or mat] + ([plaque] if plaque is not None else [])
    ob = _finish(name, bm, None, collection, location)
    for m in mats:
        ob.data.materials.append(m)
    ob["wk_top"] = height
    return ob


# ------------------------------------------------------------------ an arched doorway in a wall
def arch_portal(name, opening_w, opening_h, wall_w, wall_h, depth, mat=None, trim=None, collection=None,
                profile="architrave", keystone=True, imposts=True, plinths=True, segments=24):
    """A wall of `wall_w` x `wall_h` x `depth` pierced by a round-arched opening (opening_w wide, opening_h to the
    crown), its archivolt moulded on both faces, a keystone at the crown, impost blocks at the springing line and
    plinth blocks at the feet. Local frame: x across, y through the wall (faces at -depth/2 and +depth/2), z up,
    origin on the floor at the opening's centre. mat: the wall; trim: mouldings and blocks (default mat)."""
    import math
    r = opening_w / 2
    spring = max(0.05, opening_h - r)
    half_w = wall_w / 2
    # the opening's outline and the wall's outline, point for point (a ray from the arch centre pairs them)
    corner = math.atan2(wall_h - spring, half_w)
    angles = sorted({i * math.pi / segments for i in range(segments + 1)} | {corner, math.pi - corner})
    inner = [Vector((r, 0, 0)), Vector((r, 0, spring))]
    outer = [Vector((half_w, 0, 0)), Vector((half_w, 0, spring))]
    for a in angles[1:-1]:
        d = Vector((math.cos(a), 0, math.sin(a)))
        inner.append(Vector((0, 0, spring)) + d * r)
        k = min(half_w / abs(d.x) if abs(d.x) > 1e-9 else 1e9, (wall_h - spring) / d.z if d.z > 1e-9 else 1e9)
        outer.append(Vector((0, 0, spring)) + d * k)
    inner += [Vector((-r, 0, spring)), Vector((-r, 0, 0))]
    outer += [Vector((-half_w, 0, spring)), Vector((-half_w, 0, 0))]
    bm = _bm_uv()
    y0, y1 = -depth / 2, depth / 2
    vi = [[bm.verts.new(p + Vector((0, y, 0))) for p in inner] for y in (y0, y1)]
    vo = [[bm.verts.new(p + Vector((0, y, 0))) for p in outer] for y in (y0, y1)]
    n = len(inner)
    for i in range(n - 1):
        bm.faces.new((vi[0][i], vo[0][i], vo[0][i + 1], vi[0][i + 1]))      # front face
        bm.faces.new((vi[1][i], vi[1][i + 1], vo[1][i + 1], vo[1][i]))      # back face
        bm.faces.new((vi[0][i], vi[0][i + 1], vi[1][i + 1], vi[1][i]))      # the opening's reveal
        bm.faces.new((vo[0][i], vo[1][i], vo[1][i + 1], vo[0][i + 1]))      # the wall's sides and top
    for i in (0, n - 1):                                                    # the wall's feet
        bm.faces.new((vi[0][i], vi[1][i], vo[1][i], vo[0][i]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.material_index = 0
    box_uv(bm)
    ti = 1 if trim is not None else 0
    prof = section(profile) if isinstance(profile, str) else profile
    pw = max(a for a, _ in prof)
    # archivolt: the outline from the left foot round to the right foot, the profile's u pointing away from the
    # opening; on the back face the other way round (its `up` is the back face's normal)
    path = list(reversed(inner))
    for y, up, pts in ((y0, (0, -1, 0), path), (y1, (0, 1, 0), list(reversed(path)))):
        pp = [p + Vector((0, y, 0)) for p in pts]
        pp[0].z = pp[-1].z = (0.17 if plinths else 0.0)                     # the moulding stands on the plinth
        sweep_bm(bm, prof, pp, up=up, mat_index=ti)
    crown = spring + r
    if keystone:
        kh, kb, kt = min(0.6, r * 0.45), 0.28, 0.4                      # a tapered block, proud of both faces
        _block(bm, [(-kb / 2, crown - 0.06), (kb / 2, crown - 0.06), (kt / 2, crown - 0.06 + kh),
                    (-kt / 2, crown - 0.06 + kh)], depth / 2 + 0.1, ti)
    if imposts:
        for sx in (-1, 1):
            x0 = sx * r
            _block(bm, [(x0 - 0.06 * sx, spring - 0.2), (x0 + (pw + 0.06) * sx, spring - 0.2),
                        (x0 + (pw + 0.06) * sx, spring), (x0 - 0.06 * sx, spring)], depth / 2 + 0.11, ti)
    if plinths:
        for sx in (-1, 1):
            x0 = sx * r
            _block(bm, [(x0 - 0.01 * sx, 0.0), (x0 + (pw + 0.05) * sx, 0.0), (x0 + (pw + 0.05) * sx, 0.17),
                        (x0 - 0.01 * sx, 0.17)], depth / 2 + 0.1, ti)
    mats = [m for m in (mat, trim) if m is not None]
    ob = _finish(name, bm, None, collection)
    for m in mats:
        ob.data.materials.append(m)
    return ob


def _block(bm, quad_xz, half_depth, mat_index):
    """A block from a quad outline in the xz plane (counter-clockwise seen from -y), through y in +-half_depth."""
    front = [bm.verts.new((x, -half_depth, z)) for x, z in quad_xz]
    back = [bm.verts.new((x, half_depth, z)) for x, z in quad_xz]
    fs = [bm.faces.new(front), bm.faces.new(list(reversed(back)))]
    k = len(quad_xz)
    for i in range(k):
        fs.append(bm.faces.new((front[i], back[i], back[(i + 1) % k], front[(i + 1) % k])))
    bmesh.ops.recalc_face_normals(bm, faces=fs)
    for f in fs:
        f.material_index = mat_index
    box_uv(bm, fs)
    return fs


# ------------------------------------------------------------------ a classical column
def column_bm(bm, height, radius, flutes=20, flute_depth=None, base=True, capital=True, entasis=0.1, rings=14,
              per_flute=6, mat_index=0):
    """Add to `bm` a column on Z from 0 to `height`: an Attic base (square plinth, torus, scotia, torus; base=False:
    none, a shaft rising out of a slot), a shaft tapering to (1 - entasis) of `radius` at its top with `flutes`
    concave flutes (flute_depth, default radius/12; 0: smooth) that die out at both ends, and a Doric capital
    (astragal, echinus, square abacus; capital=False: none). The base and capital take 0.11 and 0.13 of the
    height at most (2.2 and 1.7 radii). Returns the new faces."""
    import math
    r0 = radius
    d = r0 / 12.0 if flute_depth is None else flute_depth
    hb = min(0.11 * height, 2.2 * r0 * 0.5) if base else 0.0
    hc = min(0.13 * height, 1.7 * r0 * 0.6) if capital else 0.0
    z0, z1 = hb, height - hc
    if z1 - z0 <= 0.05:
        raise ValueError(f"column: {height} m leaves no shaft under a {hc:.2f} m capital and a {hb:.2f} m base")
    before = set(bm.faces)
    uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    nseg = max(12, flutes * per_flute) if d > 0 else 32
    fade = min(0.08, (z1 - z0) / 6)

    def rad(z):
        t = (z - z0) / (z1 - z0)
        return r0 * (1.0 - entasis * t ** 1.5)

    grid = []
    zs = [z0 + (z1 - z0) * j / rings for j in range(rings + 1)]
    zs = sorted(set(zs + [z0 + fade, z1 - fade]))
    for z in zs:
        f_end = min(1.0, (z - z0) / fade, (z1 - z) / fade) if fade > 0 else 1.0
        row = []
        for i in range(nseg):
            a = 2 * math.pi * i / nseg
            r = rad(z)
            if d > 0:
                c = (a * flutes / (2 * math.pi)) % 1.0
                if c < 0.82:
                    r -= d * f_end * math.sin(math.pi * c / 0.82)
            row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        grid.append(row)
    circ = 2 * math.pi * r0
    for j in range(len(zs) - 1):
        for i in range(nseg):
            i2 = (i + 1) % nseg
            f = bm.faces.new((grid[j][i], grid[j][i2], grid[j + 1][i2], grid[j + 1][i]))
            f.smooth = True
            for lp, (uu, vv) in zip(f.loops, ((i / nseg, zs[j]), ((i + 1) / nseg, zs[j]), ((i + 1) / nseg, zs[j + 1]),
                                             (i / nseg, zs[j + 1]))):
                lp[uv].uv = (uu * circ, vv)
    for row in (grid[0], grid[-1]):                         # caps (hidden under the base and capital)
        f = bm.faces.new(row if row is grid[-1] else list(reversed(row)))
        box_uv(bm, [f])
    rb = rad(z0) + 0.0
    if base:
        _slab(bm, 2.3 * rb, 2.3 * rb, 0.0, 0.3 * hb, 0.006, mat_index)
        prof = [(1.08 * rb, 0.3 * hb), (1.12 * rb, 0.42 * hb), (1.08 * rb, 0.55 * hb), (0.98 * rb, 0.62 * hb),
                (0.96 * rb, 0.72 * hb), (1.02 * rb, 0.8 * hb), (1.03 * rb, 0.88 * hb), (0.99 * rb, 0.96 * hb),
                (0.97 * rb, hb + 0.002)]
        _append_lathe(bm, prof, nseg // 2 if nseg > 24 else 24)
    if capital:
        rt = rad(z1)
        prof = [(0.97 * rt, z1 - 0.002), (1.04 * rt, z1 + 0.08 * hc), (0.98 * rt, z1 + 0.16 * hc),
                (1.0 * rt, z1 + 0.2 * hc), (1.12 * rt, z1 + 0.32 * hc), (1.3 * rt, z1 + 0.48 * hc),
                (1.36 * rt, z1 + 0.6 * hc), (1.36 * rt, z1 + 0.66 * hc)]
        _append_lathe(bm, prof, nseg // 2 if nseg > 24 else 24)
        _slab(bm, 2.75 * rt, 2.75 * rt, z1 + 0.66 * hc, height, 0.006, mat_index)
    faces = [f for f in bm.faces if f not in before]
    for f in faces:
        f.material_index = mat_index
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def _append_lathe(bm, profile, segments):
    """A lathed piece appended to bm through its own bmesh (lathe_bm welds axis points, which renumbers verts)."""
    tmp = bmesh.new()
    lathe_bm(tmp, profile, segments)
    me = bpy.data.meshes.new("_lathe_tmp")
    tmp.to_mesh(me)
    tmp.free()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)


def column(name, height, radius, mat=None, collection=None, location=None, **kw):
    """A classical column (column_bm: Attic base, fluted shaft with entasis, Doric capital) as a new object, its
    origin at the foot on the axis. ob["wk_column"] = (height, radius)."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    column_bm(bm, height, radius, **kw)
    ob = _finish(name, bm, mat, collection, location)
    ob["wk_column"] = [float(height), float(radius)]
    return ob


def prism_bm(bm, outline_xz, y0, y1, mat_index=0):
    """A solid from a closed outline [(x, z)] in the xz plane (any simple polygon, concave allowed: a flight's
    side, a string), extruded through y0..y1. Returns the new faces."""
    h = (y1 - y0) / 2
    pts = list(outline_xz)
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
    if area < 0:
        pts.reverse()
    fs = _block(bm, pts, h, mat_index)
    shift = (y0 + y1) / 2
    if shift:
        bmesh.ops.translate(bm, vec=(0.0, shift, 0.0), verts=list({v for f in fs for v in f.verts}))
    return fs
