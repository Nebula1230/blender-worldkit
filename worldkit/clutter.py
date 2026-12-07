"""Themed clutter: props picked at random from a kit and set down in a room wherever they fit (any video).

    from worldkit import clutter
    kit = [{"asset": "wooden_bucket_01", "where": "wall", "weight": 2},          # against a wall, facing in
           {"asset": "WetFloorSign_01", "max": 1},                               # anywhere on the floor, any yaw
           {"asset": "wooden_bowl_01", "rise": 1.2, "max": 2},                   # on whatever is there: a crate, a table
           {"asset": "power_box_01", "where": "hang", "at": (0.9, 1.4)}]         # on a wall, 0.9-1.4 m up
    clutter.scatter(room, kit, 12, seed=3, frames=(1, 60, 120), collection=col)

Each prop is a real copy (polyhaven.place, shared meshes; or "make": a callable name -> object) set on one of the
room's surfaces (interiors.Segment.surface_matrix: the floor, or an Escher room's ceiling and walls, in that
surface's own gravity). A spot is kept only when the prop's box there
  - clears every solid thing in the room by `gap` (points sampled over their triangles, instanced ones included,
    at each of `frames`: columns sliding, doors swinging, fragments flying) and every light,
  - clears the lens lane (the camera's and the thread's path along the room), the `keep_out` boxes and the
    props already set down,
  - stays inside the room and within `s_range`,
  - stands on something ("free" and "wall"): rays down the surface's up under its footprint all land, level
    within `flat`, on faces turned up (within `slope_deg`), no higher than its `rise` (0.05: the bare surface;
    more: a step, a crate, a table top, a prop set down before it), on objects `support` accepts.
Not solid: volumes, objects tagged wk_fx (rain, dust: weather.rain, interiors.dust_motes) and their instances,
render-hidden or camera-unseen objects; the room's enclosure (wk_enclosure: its shell, a slotted deck) is no
obstacle but carries props (a slot's pit is too deep to stand in: the rays fall in).
"""
import math
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector

_FRONT = {"+x": 0.0, "+y": math.pi / 2, "-x": math.pi, "-y": -math.pi / 2}
_GEOM = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
_SURFACES = ("floor", "ceiling", "-y", "+y")


def _tagged(ob, key):
    while ob is not None:
        if ob.get(key):
            return True
        ob = ob.parent
    return False


def _volume_only(ob):
    mats = [s.material for s in getattr(ob, "material_slots", ()) if s.material]
    if not mats:
        return False
    for m in mats:
        if not m.use_nodes:
            return False
        outs = [n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL"]
        out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
        if out is None or out.inputs["Surface"].is_linked or not out.inputs["Volume"].is_linked:
            return False
    return True


def solid(ob, instanced=False):
    """Whether ob takes up room: not a volume, not an effect tagged wk_fx (or under one), and, unless it is the
    source of instances (a hidden unit), rendered and seen by the camera."""
    ob = getattr(ob, "original", ob)
    if _tagged(ob, "wk_fx") or _volume_only(ob):
        return False
    return instanced or not (ob.hide_render or not ob.visible_camera)


def _local(room, P):
    """interiors.Segment.local over an (n, 3) array of world points: (s, y, z) rows."""
    q = P - np.array(room.origin)
    if room.radius:
        a = np.arctan2(q[:, 1], q[:, 0]) - room.centre
        a = (a + math.pi) % (2 * math.pi) - math.pi
        return np.stack([a * room.radius, np.hypot(q[:, 0], q[:, 1]) - room.radius, q[:, 2]], 1)
    h = room.heading
    return np.stack([q[:, 0] * math.cos(h) + q[:, 1] * math.sin(h),
                     q[:, 0] * math.sin(h) - q[:, 1] * math.cos(h), q[:, 2]], 1)


def _surface(room, surface, L):
    """Corridor (s, y, z) rows to `surface` coordinates (s, u, h): u across it (y on the floor and the ceiling,
    z on a wall), h off it along its up (surface_matrix's)."""
    s, y, z = L[:, 0], L[:, 1], L[:, 2]
    Wh, H = room.width / 2, room.height
    if surface == "floor":
        return np.stack([s, y, z], 1)
    if surface == "ceiling":
        return np.stack([s, y, H - z], 1)
    if surface == "+y":
        return np.stack([s, z, Wh - y], 1)
    if surface == "-y":
        return np.stack([s, z, Wh + y], 1)
    raise ValueError(f"clutter: a surface is one of {_SURFACES}, not {surface!r}")


def _samples(me, step):
    """Points over a mesh's triangles (object space): its vertices, each triangle's centre and, for a triangle
    longer than `step`, a barycentric grid `step` apart (a big face is no hole)."""
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    if nt == 0:
        return np.zeros((0, 3))
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    tri = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    out = [co, (a + b + c) / 3]
    e = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)),
                   np.linalg.norm(a - c, axis=1))
    n = np.minimum(np.ceil(e / step).astype(np.int64), 64)
    for k in np.unique(n[n > 1]):
        sel = n == k
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        m = (i + j) <= k
        u, v = (i[m] / k)[None, :, None], (j[m] / k)[None, :, None]
        A, B, C = a[sel][:, None, :], b[sel][:, None, :], c[sel][:, None, :]
        out.append((A + (B - A) * u + (C - A) * v).reshape(-1, 3))
    return np.concatenate(out)


def _room_box(room, margin):
    L, Wh, H = room.length / 2 + margin, room.width / 2 + margin, room.height
    cs = np.array([list(room.frame(s, y, z)[0]) for s in np.linspace(-L, L, 13) for y in (-Wh, Wh)
                   for z in (-margin, H + margin)])
    return cs.min(0), cs.max(0)


def _moving(ob):
    """Whether ob can move during the loop: animated, driven, constrained or modified (Geometry Nodes effects), or
    under a parent that is."""
    while ob is not None:
        ad = ob.animation_data
        if (ad and (ad.action or len(ad.drivers))) or len(ob.constraints) or len(getattr(ob, "modifiers", ())):
            return True
        ob = ob.parent
    return False


def _thin(P, vox):
    """One point per `vox` cell (the cell's first point): the same obstacles in far fewer points."""
    if len(P) < 2:
        return P
    _u, idx = np.unique(np.floor(P / vox).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(idx)]


def obstacles(room, surface="floor", frames=None, step=0.1, margin=1.0, vox=0.04):
    """Points (s, u, h) in `surface` coordinates over everything solid in and around the room (its enclosure
    left out), and 7 round each light (its centre and radius), at each of `frames` (default: the current one;
    the scene goes back to it). Static things are sampled at the first frame only, what moves (animated, driven,
    constrained or modified, under such a parent, or instanced) at every frame; points are snapped to a `vox`
    grid, one per cell (dense scans over 15 frames ran a build out of memory). Returns an (n, 3) array sorted by s."""
    sc = bpy.context.scene
    f0 = sc.frame_current
    lo, hi = _room_box(room, margin)
    cache, chunks = {}, []
    for fi, f in enumerate(frames or (f0,)):
        if f != sc.frame_current:
            sc.frame_set(int(f))
        cache = {k: v for k, v in cache.items() if k[0] != "o"}          # modified geometry changes per frame
        dg = bpy.context.evaluated_depsgraph_get()
        for inst in dg.object_instances:
            ob = inst.object
            orig = ob.original
            M = np.array(inst.matrix_world)
            if fi and not inst.is_instance and not _moving(orig):
                continue                                                # static: sampled at the first frame
            if ob.type == "LIGHT" and not inst.is_instance:
                d = ob.data
                r = max(getattr(d, "size", 0.0), getattr(d, "size_y", 0.0)) / 2 if d.type == "AREA" \
                    else getattr(d, "shadow_soft_size", 0.0)
                r = max(r, 0.04)
                p = M[:3, 3]
                if (p < lo).any() or (p > hi).any():
                    continue
                chunks.append(p + np.array([(0, 0, 0), (r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r),
                                            (0, 0, -r)], dtype=np.float64))
                continue
            if ob.type not in _GEOM:
                continue
            if inst.is_instance:
                host = inst.parent.original if inst.parent else None
                if (host is not None and not solid(host)) or not solid(orig, instanced=True):
                    continue
                key = ("i", orig.name)
            else:
                if orig.get("wk_enclosure") or not solid(orig):
                    continue
                plain = orig.type == "MESH" and not orig.modifiers and not orig.data.shape_keys
                key = ("d", orig.data.name) if plain else ("o", orig.name)
            bb = np.array([list(c) for c in ob.bound_box]) @ M[:3, :3].T + M[:3, 3]
            if (bb.max(0) < lo).any() or (bb.min(0) > hi).any():
                continue
            pts = cache.get(key)
            if pts is None:
                me = ob.to_mesh()
                pts = _thin(_samples(me, step), vox / 2) if me is not None else np.zeros((0, 3))
                ob.to_mesh_clear()
                cache[key] = pts
            if len(pts):
                W = pts @ M[:3, :3].T + M[:3, 3]
                keep = np.all((W >= lo) & (W <= hi), axis=1)
                if keep.any():
                    chunks.append(_thin(W[keep], vox))
    if sc.frame_current != f0:
        sc.frame_set(f0)
    if not chunks:
        return np.zeros((0, 3))
    P = _surface(room, surface, _local(room, _thin(np.concatenate(chunks), vox)))
    return P[np.argsort(P[:, 0], kind="stable")]


def _hits(P, box, tol):
    """Whether a point of P (sorted by s) lies in box (s0, s1, u0, u1, h0, h1) above its base by more than tol."""
    s0, s1, u0, u1, h0, h1 = box
    i, j = np.searchsorted(P[:, 0], (s0, s1))
    Q = P[i:j]
    return bool(np.any((Q[:, 1] > u0) & (Q[:, 1] < u1) & (Q[:, 2] > h0 + tol) & (Q[:, 2] < h1)))


def _overlap(a, b):
    return all(a[2 * i] < b[2 * i + 1] and b[2 * i] < a[2 * i + 1] for i in range(3))


def _local_box(ob):
    """The bounding box (lo, hi) of ob and its meshes in ob's own (unscaled) space."""
    bpy.context.view_layer.update()
    inv = ob.matrix_world.inverted()
    pts = []
    for o in [ob] + list(ob.children_recursive):
        if o.type in _GEOM:
            m = inv @ o.matrix_world
            pts += [m @ Vector(c) for c in o.bound_box]
    if not pts:
        raise ValueError(f"clutter: {ob.name} has no geometry")
    s = ob.matrix_world.to_scale()
    pts = [Vector((p.x * s.x, p.y * s.y, p.z * s.z)) for p in pts]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


def _remove(ob):
    for o in [ob] + list(ob.children_recursive):
        bpy.data.objects.remove(o, do_unlink=True)


def scatter(room, kit, count, seed=0, surface="floor", s_range=None, lane=(0.8, 0.5, 2.8), keep_out=(), gap=0.08,
            flat=0.025, slope_deg=15.0, frames=None, support=None, tries=160, step=0.1, collection=None,
            prefix=None, N=None, start=1, log=print):
    """Set down `count` props drawn at random (seeded) from `kit` where each fits (see the module). Kit entries:
    "asset" (Poly Haven id; with "parts", "expect", "max_polys", "height") or "make" (name -> object), "weight"
    (1), "max" (copies at most), "where": "free" (anywhere, any yaw), "wall" (its back to a wall, facing in) or
    "hang" (on a wall at a height in "at", default (0.9, 1.8); no support), "rise" (0.05: how high a support may
    be: a step, a crate, a table), "scale" (a factor or a (lo, hi) range), "front" (its front axis, "-y"),
    "turn" (yaw jitter of a wall or hung prop, 0.25 rad; a free prop with "turn" keeps its yaw within it),
    "off" (its gap to the wall, 0.02), "slide" (how far a "wall" prop may stand out from its wall over what lines
    it: 0.35 m; an armchair before a bookcase: 0.9), "life" (a motion, life.apply: {"kind": "rock" | "sway" | "spin" | "bob" |
    "scurry", ...}; needs the loop length `N` and its `start`: the prop gets the room its motion sweeps, life.reach,
    and a scurrying one is set down along the room). lane = (half width, z0, z1): the camera's path along the room, y = 0,
    in corridor coordinates (None: no lane); keep_out: more corridor boxes ((s0, s1), (y0, y1), (z0, z1)) kept
    clear. support: a callable taking the object a ray lands on (else any solid thing or the enclosure).
    Big props go down first, then hung ones, then those that may stand on something (rise > 0.1: on what went
    down before). Returns the objects set down (ob["wk_clutter"]: the entry's "name" or asset); the others are removed
    and logged."""
    from . import life
    from . import polyhaven as ph
    if surface not in _SURFACES:
        raise ValueError(f"clutter.scatter: a surface is one of {_SURFACES}, not {surface!r}")
    for e in kit:
        if ("asset" in e) == ("make" in e):
            raise ValueError(f"clutter.scatter: a kit entry has an 'asset' or a 'make', not {e}")
        if e.get("where", "free") not in ("free", "wall", "hang"):
            raise ValueError(f"clutter.scatter: 'where' is free, wall or hang, not {e.get('where')!r}")
        if "life" in e:
            if N is None:
                raise ValueError("clutter.scatter: a kit entry with a 'life' moves in the loop: give N (and start)")
            if e["life"].get("kind") not in life.KINDS:
                raise ValueError(f"clutter.scatter: 'life' kind is one of {life.KINDS}, not {e['life'].get('kind')!r}")
    rnd = random.Random(seed)
    col = collection or bpy.context.collection
    prefix = prefix or f"{room.name}_clutter"
    picks = []
    for _ in range(count):
        pool = [e for e in kit if e.get("max") is None or sum(p is e for p in picks) < e["max"]]
        if not pool:
            break
        picks.append(rnd.choices(pool, weights=[e.get("weight", 1.0) for e in pool])[0])

    props = []
    for n, e in enumerate(picks):
        name = f"{prefix}_{e.get('name') or e.get('asset') or 'prop'}{n}"
        if "make" in e:
            ob = e["make"](name)
            if ob is not None and not ob.users_collection:
                col.objects.link(ob)
        else:
            ob = ph.place(e["asset"], collection=col, name=name, parts=e.get("parts"), expect=e.get("expect"),
                          max_polys=e.get("max_polys"), height=e.get("height"), log=log)
        if ob is None:
            continue
        sc_ = e.get("scale", 1.0)
        sc_ = rnd.uniform(*sc_) if isinstance(sc_, (tuple, list)) else sc_
        ob.matrix_world = Matrix.Translation((0.0, 0.0, -1000.0)) @ Matrix.Diagonal(
            (*(ob.scale * sc_),)).to_4x4()                          # parked far below while the spots are tried
        lo_, hi_ = _local_box(ob)
        if "life" in e:                                          # the room its motion sweeps, kept clear too
            dx, dy, dz = life.reach(e["life"], lo_, hi_)
            lo_, hi_ = lo_ - Vector((dx, dy, 0.0)), hi_ + Vector((dx, dy, dz))
        sc = ob.scale.x
        props.append((e, ob, lo_ / sc, hi_ / sc, sc))

    def order(p):
        e, _ob, lo_, hi_, sc = p
        stage = 2 if e.get("rise", 0.05) > 0.1 else (1 if e.get("where") == "hang" else 0)
        return stage, -(hi_.x - lo_.x) * (hi_.y - lo_.y) * sc * sc
    props.sort(key=order)

    P = obstacles(room, surface, frames=frames, step=step)
    Wh, H = room.width / 2, room.height
    u_lo, u_hi = (-Wh, Wh) if surface in ("floor", "ceiling") else (0.0, H)
    s_lo, s_hi = s_range or (-room.length / 2 + 0.6, room.length / 2 - 0.6)
    boxes, placed, missed = [], [], []
    cos_slope = math.cos(math.radians(slope_deg))
    sc_ = bpy.context.scene

    def frame_of(s, u, h, yaw, lo_, hi_, sc):
        cx, cy = (lo_.x + hi_.x) / 2, (lo_.y + hi_.y) / 2
        return (room.surface_matrix(surface, s, u, h) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Scale(sc, 4)
                @ Matrix.Translation((-cx, -cy, -lo_.z)))

    def corners(M, lo_, hi_):
        return np.array([list(M @ Vector((x, y, z))) for x in (lo_.x, hi_.x) for y in (lo_.y, hi_.y)
                         for z in (lo_.z, hi_.z)])

    def u_dir(s, u):
        m0 = room.surface_matrix(surface, s, u, 0.0)
        d = room.surface_matrix(surface, s, u + 0.01, 0.0).translation - m0.translation
        q = m0.to_3x3().inverted() @ d
        return math.atan2(q.y, q.x)

    def boxes_of(M, lo_, hi_):
        X = corners(M, lo_, hi_)
        C = _local(room, X)
        return _surface(room, surface, C), C

    def support_at(B, s, u, rise):
        """The height a footprint stands at (rays down its 3 x 3 grid), or None."""
        n_up = room.surface_matrix(surface, s, u, 0.0).to_3x3().col[2].normalized()
        dg = bpy.context.evaluated_depsgraph_get()
        (bs0, bu0), (bs1, bu1) = B[:, :2].min(0), B[:, :2].max(0)
        hs = []
        for fs in (0.12, 0.5, 0.88):
            for fu in (0.12, 0.5, 0.88):
                o = room.surface_matrix(surface, bs0 + (bs1 - bs0) * fs, bu0 + (bu1 - bu0) * fu, rise + 0.35)
                hit = _ray(sc_, dg, o.translation, -n_up, rise + 0.45)
                if hit is None:
                    return None
                loc, nrm, hob = hit
                if nrm.dot(n_up) < cos_slope or (support is not None and not support(hob)):
                    return None
                hs.append(float(_surface(room, surface, _local(room, np.array([list(loc)])))[0, 2]))
        if max(hs) - min(hs) > flat or min(hs) < -0.03 or max(hs) > rise + 0.005:
            return None
        return max(hs)

    def clear(B, C, edge):
        """Whether a box (surface rows B, corridor rows C) is clear: the room, the lane, keep_out, the solid
        points (by `gap`; toward its own wall by 5 mm: a skirting, a dado), the props set down before."""
        if C[:, 1].min() < -Wh - 0.01 or C[:, 1].max() > Wh + 0.01 or C[:, 2].min() < -0.03 or C[:, 2].max() > H + 0.01:
            return None
        cbox = (C[:, 0].min(), C[:, 0].max(), C[:, 1].min(), C[:, 1].max(), C[:, 2].min(), C[:, 2].max())
        if lane is not None:
            half, z0, z1 = lane
            if cbox[3] > -half and cbox[2] < half and cbox[5] > z0 and cbox[4] < z1:
                return None
        if any(_overlap(cbox, (a[0], a[1], b[0], b[1], c[0], c[1])) for a, b, c in keep_out):
            return None
        g0 = 0.005 if edge == u_lo else gap
        g1 = 0.005 if edge == u_hi else gap
        box = (B[:, 0].min() - gap, B[:, 0].max() + gap, B[:, 1].min() - g0, B[:, 1].max() + g1,
               B[:, 2].min(), B[:, 2].max() + gap)
        if _hits(P, box, 0.012):
            return None
        core = (box[0], box[1], box[2], box[3], box[4] + 0.012, box[5])
        if any(_overlap(core, b) for b in boxes):
            return None
        return box

    def hopeless(B, C, edge, rise):
        """Whether a box set down at h = 0 fails wherever its support lifts it (0..rise): the room's sides, the
        lane, keep_out, the solid points and the props down before, over the part of its height it fills at
        every lift. Cheap (numpy): the 9 support rays are cast only for spots that pass."""
        if C[:, 1].min() < -Wh - 0.01 or C[:, 1].max() > Wh + 0.01:
            return True
        cb = (C[:, 0].min(), C[:, 0].max(), C[:, 1].min(), C[:, 1].max(), C[:, 2].min() + rise, C[:, 2].max())
        if cb[4] >= cb[5]:
            return False
        if lane is not None:
            half, z0, z1 = lane
            if cb[3] > -half and cb[2] < half and cb[5] > z0 and cb[4] < z1:
                return True
        if any(_overlap(cb, (a[0], a[1], b[0], b[1], c[0], c[1])) for a, b, c in keep_out):
            return True
        g0 = 0.005 if edge == u_lo else gap
        g1 = 0.005 if edge == u_hi else gap
        box = (B[:, 0].min() - gap, B[:, 0].max() + gap, B[:, 1].min() - g0, B[:, 1].max() + g1,
               B[:, 2].min() + rise, B[:, 2].max())
        if _hits(P, box, 0.012):
            return True
        return any(_overlap((box[0], box[1], box[2], box[3], box[4] + 0.012, box[5]), b) for b in boxes)

    for n_, (e, ob, lo_, hi_, sc) in enumerate(props):
        where = e.get("where", "free")
        front = _FRONT[e.get("front", "-y")]
        turn = e.get("turn", 0.25)
        rise = e.get("rise", 0.05)
        at = e.get("at", (0.9, 1.8))
        off = e.get("off", 0.02)
        ok = None
        for _t in range(tries):
            s = rnd.uniform(s_lo, s_hi)
            edge = None
            if where == "free":
                u = rnd.uniform(u_lo, u_hi)
                yaw = rnd.uniform(-turn, turn) if "turn" in e else rnd.uniform(-math.pi, math.pi)
                if e.get("life", {}).get("kind") == "scurry":         # its run (its box's x) along the room
                    yaw = 0.0
            else:
                edge = rnd.choice((u_lo, u_hi))
                u = edge
                yaw = u_dir(s, u) + (0.0 if edge == u_lo else math.pi) - front + rnd.uniform(-turn, turn)
            h = rnd.uniform(*at) if where == "hang" else 0.0
            M = frame_of(s, u, h, yaw, lo_, hi_, sc)
            B, C = boxes_of(M, lo_, hi_)
            if where != "free":                                   # its back to the wall, `off` from it
                u += (edge + off - B[:, 1].min()) if edge == u_lo else (edge - off - B[:, 1].max())
            # a wall prop slides off its wall over what stands there (a skirting, a dado, a pipe): hung ones
            # 12 cm at most (still on the wall), standing ones 35 cm, or "slide" m (an armchair before a bookcase)
            slides = (0.0,) if where == "free" else (0.0, 0.02, 0.04, 0.07, 0.12) + (
                (0.18, 0.25, 0.35) if where == "wall" else ())
            if where == "wall" and e.get("slide", 0.35) > 0.35:
                slides += tuple(0.35 + 0.08 * (i + 1) for i in range(int((e["slide"] - 0.35) / 0.08) + 1))
            for d in slides:
                ud = u + (d if edge == u_lo else -d) if edge is not None else u
                M = frame_of(s, ud, h, yaw, lo_, hi_, sc)
                B, C = boxes_of(M, lo_, hi_)
                if B[:, 0].min() < s_lo or B[:, 0].max() > s_hi or B[:, 1].min() < u_lo + off - 1e-3 \
                        or B[:, 1].max() > u_hi - off + 1e-3:
                    break
                hh = h
                if where != "hang":
                    if hopeless(B, C, edge, rise):
                        continue
                    hh = support_at(B, s, ud, rise)
                    if hh is None:
                        continue
                    M = frame_of(s, ud, hh, yaw, lo_, hi_, sc)
                    B, C = boxes_of(M, lo_, hi_)
                box = clear(B, C, edge)
                if box is not None:
                    ok = (M, box)
                    break
            if ok is not None:
                break
        if ok is None:
            missed.append(ob.name)
            _remove(ob)
            continue
        ob.matrix_world = ok[0]
        ob["wk_clutter"] = e.get("name") or e.get("asset") or "prop"      # which kit entry: a project lights candles
        boxes.append(ok[1])
        placed.append(ob)
        if "life" in e:
            life.apply(ob, e["life"], N, start=start, seed=seed * 1009 + n_, room=room, surface=surface)
        bpy.context.view_layer.update()                          # what comes next may stand on it
    log(f"clutter {prefix}: {len(placed)}/{len(picks)} set down"
        + (f"; no room for {', '.join(missed)}" if missed else ""))
    return placed


def _ray(sc, dg, origin, direction, distance):
    """The first solid hit (location, normal, object) along a ray, through effects (haze, rain), or None."""
    o = Vector(origin)
    left = distance
    for _ in range(12):
        hit, loc, nrm, _i, ob, _m = sc.ray_cast(dg, o, direction, distance=left)
        if not hit:
            return None
        if solid(ob) or (ob.original.get("wk_enclosure")):
            return loc, nrm, ob.original
        left -= (loc - o).length + 1e-4
        if left <= 0:
            return None
        o = loc + direction * 1e-4
    return None
