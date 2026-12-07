"""Interiors dressed like real places, built from data (any video): a room frame along a straight or curved
corridor, its shell and air, wall runs of furniture, shelves filled with books, galleries with balustrades, coffered
ceilings and cornices, practical lights, and the "gravity off" lift of a surreal room.

    from worldkit import interiors as I, polyhaven as ph
    room = I.Segment(length=12.0, width=4.4, height=5.5, radius=15.3, centre=0.0)   # a 12 m arc of a ring corridor
    room.place(obj, s=2.0, y=-1.9, z=0.0, face="+y")         # s along, y across (+ = outer / right), z up
    cases = I.wall_run(room, "-y", lambda i: ph.place("wooden_bookshelf_worn"), width=1.37, depth=0.58)
    books = I.fill_shelves(cases, I.book_variants(24, seed=3), seed=4)
    I.gallery(room, "+y", z=2.25, depth=1.05, mat=oak); I.coffered_ceiling(room, mat=oak)
    I.lift(books, N=1680, window=lambda ob: loops.window(0.0, 0.5), seed=5, out=(0.3, 1.2), ceiling=5.5)
    I.vista(room, "+s", colour=(0.6, 0.72, 1.0))             # a room built alone: a lit space beyond its doorway

Conventions: an object placed by `Segment.place` has its local +X along +s and its local -Y toward +y; `face`
names the corridor direction its front (`front`, a local axis, "-y" for most Poly Haven furniture) turns to.
Everything is deterministic (seeded) and static except the drivers `lift` adds (simple expressions of the loop
phase: no Python at render time, periodic for worldkit.loops.check).
"""
import math
import random

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import prims

_AXIS_DEG = {"+x": 0.0, "+y": 90.0, "-x": 180.0, "-y": 270.0}
# corridor directions in an unturned placed object's local frame (local +X along +s, local +Y toward -y)
_CORR_DEG = {"+s": 0.0, "-y": 90.0, "-s": 180.0, "+y": 270.0}


def kelvin(t):
    """Linear RGB of a black body at t kelvin (1000-12000 K), max channel 1: 2700 K tungsten, 1900 K candle."""
    t = max(1000.0, min(12000.0, t)) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [max(0.0, min(255.0, x)) / 255.0 for x in (r, g, b)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    m = max(lin)
    return tuple(x / m for x in lin)


class Segment:
    """A room along a corridor: `length` along it, `width` across, `height`. On a ring (radius given) it is the arc
    centred on angle `centre` (radians, ring centre at `origin`); straight (radius None) it runs along `heading`
    from `origin` - length/2. +y is the outer side on a ring (the right when travelling with +s)."""

    def __init__(self, length, width, height, radius=None, centre=0.0, origin=(0.0, 0.0, 0.0), heading=0.0,
                 name="room"):
        self.length, self.width, self.height = length, width, height
        self.radius, self.centre, self.heading = radius, centre, heading
        self.origin = Vector(origin)
        self.name = name

    # ---- frame
    def frame(self, s, y=0.0, z=0.0):
        """(world position, yaw of +s) of corridor coordinates."""
        if self.radius:
            th = self.centre + s / self.radius
            r = self.radius + y
            return self.origin + Vector((r * math.cos(th), r * math.sin(th), z)), th + math.pi / 2
        h = self.heading
        d, right = Vector((math.cos(h), math.sin(h), 0.0)), Vector((math.sin(h), -math.cos(h), 0.0))
        return self.origin + d * s + right * y + Vector((0, 0, z)), h

    def scale_at(self, y):
        """Metres of wall at offset y per metre of s (a ring's outer wall is longer)."""
        return (self.radius + y) / self.radius if self.radius else 1.0

    def place(self, ob, s, y=0.0, z=0.0, face=None, front="-y", yaw=0.0, pitch=0.0, roll=0.0):
        """Put ob at (s, y, z), its `front` local axis turned to corridor direction `face` ("+y", "-y", "+s", "-s";
        None: local +X along +s), plus `yaw`."""
        p, base = self.frame(s, y, z)
        turn = math.radians(_CORR_DEG[face] - _AXIS_DEG[front]) if face else 0.0
        ob.location = p
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = Euler((pitch, roll, base + turn + yaw), "XYZ")
        return ob

    def surface_matrix(self, surface, s, u=0.0, h=0.0):
        """The world matrix of a point on one of the room's surfaces taken as a floor (an Escher room: each surface
        with its own gravity): local Z its normal into the room (that surface's up), local X along +s, local Y
        across. surface: "floor" or "ceiling" (u = y), "-y" or "+y" wall (u = z); h: off that surface along its
        normal."""
        H, Wh = self.height, self.width / 2
        if surface == "floor":
            y, z = u, h
        elif surface == "ceiling":
            y, z = u, H - h
        elif surface in ("-y", "+y"):
            sg = 1 if surface == "+y" else -1
            y, z = sg * (Wh - h), u
        else:
            raise ValueError(f"surface_matrix {self.name}: a surface is floor, ceiling, -y or +y, not {surface!r}")
        p, _ = self.frame(s, y, z)
        t = (self.frame(s + 0.01, y, z)[0] - self.frame(s - 0.01, y, z)[0]).normalized()
        if surface == "floor":
            up = Vector((0.0, 0.0, 1.0))
        elif surface == "ceiling":
            up = Vector((0.0, 0.0, -1.0))
        else:
            up = (self.frame(s, y - sg * 1.0, z)[0] - p).normalized()
        ax = up.cross(t).normalized()
        tx = ax.cross(up)
        m = Matrix((tx, ax, up)).transposed().to_4x4()
        m.translation = p
        return m

    def place_on(self, ob, surface, s, u=0.0, h=0.0, yaw=0.0):
        """Stand ob on a surface (surface_matrix): its local Z along that surface's up, local X along +s turned by
        `yaw` about that up."""
        ob.matrix_world = self.surface_matrix(surface, s, u, h) @ Matrix.Rotation(yaw, 4, "Z")
        return ob

    def place_across(self, ob, s):
        """Put an across-the-corridor piece (local X across toward +y, local Y along +s), e.g. an arch_portal."""
        p, base = self.frame(s, 0.0, 0.0)
        ob.location = p
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (0.0, 0.0, base - math.pi / 2)
        return ob

    def line(self, y, z, s0=None, s1=None, steps=None):
        """Points along the room at offset y and height z, from s0 to s1 (default the whole length)."""
        s0 = -self.length / 2 if s0 is None else s0
        s1 = self.length / 2 if s1 is None else s1
        steps = steps or (max(2, int(abs(s1 - s0) / 0.5)) if self.radius else 1)
        return [self.frame(s0 + (s1 - s0) * i / steps, y, z)[0] for i in range(steps + 1)]

    def wall_y(self, side):
        return self.width / 2 * (1 if side in ("+y", "+", 1) else -1)

    # ---- shell and air
    def shell(self, mats, steps=24, collection=None, ends="", omit=()):
        """Floor, ceiling and both walls (mats: floor, wall, ceiling), faces toward the inside; tagged wk_enclosure
        (the camera travels inside it). ends: "-", "+" or "-+" closes those ends of the room with a wall. omit:
        "floor" and/or "ceiling" left out (a slotted_deck stands in for it)."""
        for o in omit:
            if o not in ("floor", "ceiling"):
                raise ValueError(f"shell {self.name}: omit 'floor' or 'ceiling', not {o!r}")
        bm = bmesh.new()
        n = steps if self.radius else 1
        L, Wh, H = self.length, self.width / 2, self.height

        def row(y, z):
            return [bm.verts.new(self.frame(-L / 2 + L * i / n, y, z)[0]) for i in range(n + 1)]
        fi, fo, ci, co = row(-Wh, 0.0), row(Wh, 0.0), row(-Wh, H), row(Wh, H)
        for i in range(n):
            for quad, mi in (((fi[i], fo[i], fo[i + 1], fi[i + 1]), 0), ((ci[i], ci[i + 1], co[i + 1], co[i]), 2),
                             ((fi[i], fi[i + 1], ci[i + 1], ci[i]), 1), ((fo[i], co[i], co[i + 1], fo[i + 1]), 1)):
                if (mi == 0 and "floor" in omit) or (mi == 2 and "ceiling" in omit):
                    continue
                bm.faces.new(quad).material_index = mi
        if "-" in ends:
            bm.faces.new((fi[0], ci[0], co[0], fo[0])).material_index = 1
        if "+" in ends:
            bm.faces.new((fi[-1], fo[-1], co[-1], ci[-1])).material_index = 1
        bm.normal_update()
        for f in bm.faces:                                       # every face toward the room's axis
            c = f.calc_center_median()
            s = self._s_of(c)
            mid = self.frame(s, 0.0, H / 2)[0]
            if f.normal.dot(mid - c) < 0:
                f.normal_flip()
        ob = _obj(f"{self.name}_shell", bm, mats, collection)
        ob["wk_enclosure"] = True
        return ob

    def _s_of(self, p):
        q = Vector(p) - self.origin
        if self.radius:
            a = math.atan2(q.y, q.x) - self.centre
            a = (a + math.pi) % (2 * math.pi) - math.pi
            return a * self.radius
        return q.x * math.cos(self.heading) + q.y * math.sin(self.heading)

    def local(self, p):
        """(s, y, z) corridor coordinates of the world point p (the inverse of frame)."""
        q = Vector(p) - self.origin
        if self.radius:
            return self._s_of(p), math.hypot(q.x, q.y) - self.radius, q.z
        h = self.heading
        return self._s_of(p), q.x * math.sin(h) - q.y * math.cos(h), q.z

    def clamp(self, p, s=None, y=None, z=None, floors=()):
        """The world point p moved into the ranges s, y, z (each (lo, hi) or None: free): a flying piece kept in
        the room (fracture.burst limit=). floors: raised floors (s0, s1, y0, y1, top), a pedestal or a step: over
        one, z is at least its top."""
        c = list(self.local(p))
        for i, rng in enumerate((s, y, z)):
            if rng is not None:
                lo, hi = rng
                c[i] = (lo + hi) / 2 if lo > hi else min(max(c[i], lo), hi)
        for s0, s1, y0, y1, top in floors:
            if s0 <= c[0] <= s1 and y0 <= c[1] <= y1:
                c[2] = max(c[2], top)
        return self.frame(*c)[0]

    def air(self, inset=0.02, collection=None, steps=24, z0=None, z1=None, name=None):
        """A closed mesh filling the room (for volumes.haze_mesh), `inset` inside the shell; z0..z1 a slab of it
        (mist lying on water: z0 the surface, z1 its top)."""
        bm = bmesh.new()
        n = steps if self.radius else 1
        L, Wh = self.length - 2 * inset, self.width / 2 - inset
        lo = inset if z0 is None else z0
        H = self.height - inset if z1 is None else z1
        rows = [[bm.verts.new(self.frame(-L / 2 + L * i / n, y, z)[0]) for i in range(n + 1)]
                for y, z in ((-Wh, lo), (Wh, lo), (Wh, H), (-Wh, H))]
        for i in range(n):
            for j in range(4):
                a, b = rows[j], rows[(j + 1) % 4]
                bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
        bm.faces.new([r[0] for r in rows])
        bm.faces.new([r[-1] for r in reversed(rows)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return _obj(name or f"{self.name}_air", bm, [], collection)


def neighbour(room, end="+s", length=None, name=None):
    """The room continuing beyond one end of `room` (same corridor: same ring, or same straight line)."""
    length = length or room.length
    sg = 1.0 if end in ("+s", "+") else -1.0
    off = sg * (room.length + length) / 2
    if room.radius:
        return Segment(length, room.width, room.height, room.radius, room.centre + off / room.radius, room.origin,
                       name=name or f"{room.name}_next{'+' if sg > 0 else '-'}")
    d = Vector((math.cos(room.heading), math.sin(room.heading), 0.0))
    return Segment(length, room.width, room.height, None, origin=room.origin + d * off, heading=room.heading,
                   name=name or f"{room.name}_next{'+' if sg > 0 else '-'}")


def vista(room, end="+s", colour=(0.62, 0.74, 1.0), energy=90.0, length=6.0, mats=None, collection=None):
    """A stand-in for the room beyond a doorway when a room is built alone (an asset review, a test shot): the
    corridor continues `length` m past `end`, closed at its far end, in a plain material tinted `colour` and lit
    by a soft area light of that colour, so a portal frames a lit space instead of the void. Every object is
    tagged wk_stand_in (never part of a finished set: the full build has the real neighbour). Returns them."""
    from . import lookdev
    nb = neighbour(room, end, length)
    if mats is None:
        base = tuple(0.08 + 0.22 * c for c in colour)       # dim: a glow beyond the doorway, never a bright box
        m = lookdev.varied(f"{nb.name}_standin", base, 0.7, var=0.25, scale=2.0)
        mats = (m, m, m)
    sh = nb.shell(mats, collection=collection, ends="+" if end in ("+s", "+") else "-")
    ld = bpy.data.lights.new(f"{nb.name}_light", "AREA")
    ld.shape, ld.size, ld.size_y = "RECTANGLE", length * 0.7, room.width * 0.7
    ld.energy, ld.color = energy, colour
    lo = bpy.data.objects.new(ld.name, ld)
    (collection or bpy.context.collection).objects.link(lo)
    nb.place(lo, 0.0, 0.0, room.height - 0.05)                # an area light points down (-Z) by default
    for o in (sh, lo):
        o["wk_stand_in"] = True
    return [sh, lo]


def _obj(name, bm, mats, col=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    (col or bpy.context.collection).objects.link(ob)
    return ob


# ------------------------------------------------------------------ furniture along a wall
def wall_slots(room, side, width, depth, s0=None, s1=None, margin=0.6, gap=0.0):
    """Slots for units side by side against the wall on `side` ("-y" / "+y"): [(s, y of the unit's centre)],
    centred along the room. On a ring they are spaced at the tighter of the units' back and front radii, so
    neighbours never overlap. Also returns the joints' s (for pilasters): (slots, joints, step)."""
    s0 = -room.length / 2 + margin if s0 is None else s0
    s1 = room.length / 2 - margin if s1 is None else s1
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    yc = wy - sgn * (depth / 2 + 0.01)
    k = min(room.scale_at(wy), room.scale_at(wy - sgn * depth))
    step = (width + gap) / k
    n = max(0, int((s1 - s0 + 1e-6) // step))
    start = (s0 + s1) / 2 - n * step / 2
    return [(start + step * (i + 0.5), yc) for i in range(n)], [start + step * i for i in range(n + 1)], step


def wall_run(room, side, make, width, depth, s0=None, s1=None, margin=0.6, gap=0.0, front="-y", z=0.0,
             between=None, skip=()):
    """Units side by side against the wall on `side`, their backs on it and fronts to the room (wall_slots):
    make(i) returns unit i (an object at the origin, its front on local `front`; None leaves the slot empty).
    between(i): an optional piece (a pilaster, a sconce) put in front of each joint. skip: slots left empty (a
    door, a clock, a painting). Returns the units placed, each tagged wk_slot."""
    slots, joints, _step = wall_slots(room, side, width, depth, s0, s1, margin, gap)
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    face = "-y" if sgn > 0 else "+y"
    out = []
    for i, (s, yc) in enumerate(slots):
        if i in skip:
            continue
        ob = make(i)
        if ob is None:
            continue
        room.place(ob, s, yc, z, face=face, front=front)
        ob["wk_slot"] = i
        out.append(ob)
    if between is not None:
        for i, s in enumerate(joints):
            ob = between(i)
            if ob is not None:
                room.place(ob, s, wy - sgn * (depth + 0.02), z, face=face, front=front)
    return out


def wall_band(room, side, z0, z1, depth=0.03, mat=None, collection=None, s0=None, s1=None, name=None):
    """A band of panelling on the wall on `side` from height z0 to z1, `depth` proud (wainscot, dado, frieze)."""
    wy = room.wall_y(side)
    pts = room.line(wy, z0, s0, s1)
    if wy < 0:                                                  # the profile's u points to the path's left
        pts = list(reversed(pts))
    prof = [(-0.005, 0.0), (depth, 0.0), (depth, z1 - z0), (-0.005, z1 - z0)]
    return prims.sweep(name or f"{room.name}_band{'+' if wy > 0 else '-'}{z0:.1f}", prof, pts, mat=mat,
                       collection=collection)


def panel_wall(room, side, z0, z1, panel=(1.2, 0.9), gap=0.03, depth=0.04, mat=None, seam_mat=None, s0=None,
               s1=None, collection=None, name=None):
    """Cladding on the wall `side` from z0 to z1: panels about `panel` (along, up) m, `depth` proud of the wall,
    `gap` apart, each a slab following the wall (box-mapped UVs); with `seam_mat`, a strip sunk in every gap (an
    emissive seam: light lines between metal panels). Returns (panels, seams or None)."""
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    na = max(1, round((s1 - s0) / panel[0]))
    nz = max(1, round((z1 - z0) / panel[1]))
    da, dz = (s1 - s0) / na, (z1 - z0) / nz
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    yin, yout = wy - sgn * depth, wy

    def slab(sa, sb, za, zb, y_in, y_out, at_bm):
        vs = [at_bm.verts.new(room.frame(s_, y_, z_)[0]) for s_ in (sa, sb) for y_ in (y_in, y_out)
              for z_ in (za, zb)]
        quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        return [at_bm.faces.new([vs[i] for i in q]) for q in quads]
    for i in range(na):
        for j in range(nz):
            slab(s0 + i * da + gap / 2, s0 + (i + 1) * da - gap / 2,
                 z0 + j * dz + gap / 2, z0 + (j + 1) * dz - gap / 2, yin, yout, bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    prims.box_uv(bm, list(bm.faces), 1.0)
    nm = name or f"{room.name}_panels{'+' if sgn > 0 else '-'}"
    panels = _obj(nm, bm, [mat] if mat else [], collection)
    seams = None
    if seam_mat is not None:
        bm = bmesh.new()
        bm.loops.layers.uv.new("UVMap")
        w, ys = gap * 0.5, wy - sgn * depth * 0.35
        for i in range(na + 1):                                  # vertical seams at every joint
            sa = s0 + i * da
            slab(sa - w / 2, sa + w / 2, z0, z1, ys, yout, bm)
        for j in range(nz + 1):                                  # horizontal seams between rows
            zz = z0 + j * dz
            slab(s0, s1, zz - w / 2, zz + w / 2, ys, yout, bm)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        prims.box_uv(bm, list(bm.faces), 1.0)
        seams = _obj(f"{nm}_seams", bm, [seam_mat], collection)
    return panels, seams


def cable_run(room, side, z, every=1.6, sag=0.14, radius=0.012, n=3, spread=0.035, offset=0.08, mat=None, s0=None,
              s1=None, collection=None, name=None, seed=0):
    """`n` cables along the wall `side`, hung from hooks every `every` m at height z, `offset` off the wall, each
    sagging between hooks (a catenary, its own depth: no two alike), plus the hooks. Returns the object."""
    rnd = random.Random(seed)
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    spans = max(1, round((s1 - s0) / every))
    step = (s1 - s0) / spans
    prof = [(radius * math.cos(2 * math.pi * k / 8), radius * math.sin(2 * math.pi * k / 8)) for k in range(8)]
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    for c in range(n):
        y = wy - sgn * (offset + c * spread)
        dz = -c * radius * 2.2
        pts = []
        for i in range(spans):
            sg = sag * rnd.uniform(0.75, 1.3) * (1 + 0.25 * c)
            for t in range(0 if i == 0 else 1, 11):
                u = t / 10
                ch = math.cosh((u - 0.5) * 2.0)                   # a catenary, normalised to sag at mid-span
                drop = sg * (math.cosh(1.0) - ch) / (math.cosh(1.0) - 1.0)
                pts.append(room.frame(s0 + (i + u) * step, y, z + dz - drop)[0])
        prims.sweep_bm(bm, prof, pts, up=None, smooth_angle=60.0)
    for i in range(spans + 1):                                    # hooks: a bar from the wall under the cables
        p_in, _ = room.frame(s0 + i * step, wy - sgn * (offset + n * spread), z - 0.02)
        p_out, _ = room.frame(s0 + i * step, wy, z - 0.02)
        prims.sweep_bm(bm, [(-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012)], [p_out, p_in])
    nm = name or f"{room.name}_cables{'+' if sgn > 0 else '-'}"
    return _obj(nm, bm, [mat] if mat else [], collection)


def span_cables(room, spans, radius=0.01, mat=None, clear=None, inset=0.05, collection=None, name=None):
    """Cables strung across the room from wall to wall (an alley's power and phone lines): spans = (s_a, s_b, z, sag)
    each, from corridor s_a on the -y wall to s_b on the +y wall at height z, sagging `sag` m at mid-span (a
    catenary). clear: the lowest height any cable may reach (the camera's path under them), else ValueError.
    Returns the object."""
    prof = [(radius * math.cos(2 * math.pi * k / 8), radius * math.sin(2 * math.pi * k / 8)) for k in range(8)]
    ya, yb = room.wall_y("-y") + inset, room.wall_y("+y") - inset
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    for s_a, s_b, z, sag in spans:
        if clear is not None and z - sag < clear:
            raise ValueError(f"span_cables {name or room.name}: a cable at z {z} sagging {sag} m dips under {clear} m")
        pts = []
        for t in range(25):
            u = t / 24
            drop = sag * (math.cosh(1.0) - math.cosh((u - 0.5) * 2.0)) / (math.cosh(1.0) - 1.0)
            pts.append(room.frame(s_a + (s_b - s_a) * u, ya + (yb - ya) * u, z - drop)[0])
        prims.sweep_bm(bm, prof, pts, up=None, smooth_angle=60.0)
    return _obj(name or f"{room.name}_spans", bm, [mat] if mat else [], collection)


def shelf_boards(me, min_frac=0.3, top=False):
    """Board levels of a shelf mesh (in its frame): [(z of the board's top, clear height above it)], from the
    upward faces carrying at least min_frac of the largest board's area. The case's top is left out unless top."""
    ups, downs = {}, {}
    for f in me.polygons:
        z = round(f.center.z, 2)
        if f.normal.z > 0.95:
            ups[z] = ups.get(z, 0.0) + f.area
        elif f.normal.z < -0.95:
            downs[z] = downs.get(z, 0.0) + f.area
    if not ups:
        return []
    big = max(ups.values())
    levels = sorted(z for z, a in ups.items() if a >= min_frac * big)
    under = sorted(z for z, a in downs.items() if a >= min_frac * big * 0.5)
    out = []
    for i, z in enumerate(levels):
        above = [u for u in under if u > z + 0.05]
        ceiling = min(above) if above else (levels[i + 1] if i + 1 < len(levels) else None)
        if ceiling is None:
            if top:
                out.append((z, 0.45))
            continue
        out.append((z, ceiling - z))
    return out


def book_variants(n=24, seed=0, palette=None, covers=None, heights=(0.17, 0.33), name="book"):
    """n book meshes (shared by every copy): a grained leather cover (lookdev.leather), an inset page block with
    page lines, raised bands and a label on the spine (gold or blind). Spine toward local -Y, origin at the bottom
    centre; dims in me["wk_book"] = (thickness, depth, height). palette: cover colours; covers: optional {material: weight}."""
    from . import lookdev
    rnd = random.Random(seed)
    palette = palette or [(0.33, 0.06, 0.05), (0.07, 0.16, 0.1), (0.05, 0.08, 0.2), (0.42, 0.24, 0.1),
                          (0.06, 0.05, 0.05), (0.26, 0.05, 0.12), (0.5, 0.36, 0.2), (0.16, 0.2, 0.22)]
    gold = bpy.data.materials.get(f"{name}_gold") or lookdev.varied(f"{name}_gold", (0.83, 0.62, 0.3), 0.32,
                                                                     var=0.2, scale=60.0, Metallic=1.0)
    pages = _pages_material(f"{name}_pages")
    covers_m = [lookdev.leather(f"{name}_cover{i}", c) for i, c in enumerate(palette)]
    out = []
    for i in range(n):
        mname = f"{name}_v{seed}_{i}"
        me = bpy.data.meshes.get(mname)
        if me is not None:
            out.append(me)
            continue
        h = rnd.uniform(*heights)
        d = h * rnd.uniform(0.62, 0.78)
        t = rnd.choice((rnd.uniform(0.018, 0.035), rnd.uniform(0.03, 0.06), rnd.uniform(0.05, 0.085)))
        bm = bmesh.new()
        _box(bm, t, d, h, (0, 0, h / 2), bevel=min(0.004, t * 0.12), mi=0)                  # boards and spine
        _box(bm, t * 0.9, d * 0.97, h * 0.95, (0, 0.006, h / 2), bevel=0.0015, mi=1)         # page block
        bands = rnd.choice((0, 2, 3, 4, 5)) if h > 0.2 else rnd.choice((0, 2))
        trim = 2 if rnd.random() < 0.65 else 0
        for b in range(bands):
            zb = h * (0.12 + 0.76 * (b + 0.5) / bands)
            _box(bm, t * 1.02, 0.006, 0.008, (0, -d / 2 - 0.0015, zb), bevel=0.0012, mi=trim)
        if rnd.random() < 0.7:                                                                # spine label
            zl = h * rnd.uniform(0.55, 0.75)
            _box(bm, t * 0.8, 0.002, h * 0.12, (0, -d / 2 - 0.001, zl), bevel=0.0006, mi=3)
        me = bpy.data.meshes.new(mname)
        bm.to_mesh(me)
        bm.free()
        cover = covers_m[rnd.randrange(len(covers_m))]
        label = covers_m[rnd.randrange(len(covers_m))] if rnd.random() < 0.5 else gold
        for m in (cover, pages, gold, label):
            me.materials.append(m)
        me["wk_book"] = (t, d, h)
        me["wk_bevelled"] = True                     # its own 1-segment bevel: thousands of copies stay light
        out.append(me)
    return out


def _pages_material(name):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wv = nt.nodes.new("ShaderNodeTexWave")                       # page edges: fine lines through the thickness
    wv.wave_type, wv.bands_direction = "BANDS", "X"
    wv.inputs["Scale"].default_value, wv.inputs["Distortion"].default_value = 900.0, 2.0
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.42, 0.36, 0.26, 1)      # aged page edges: never paper-white under
    ramp.color_ramp.elements[1].color = (0.66, 0.59, 0.45, 1)      # a warm key (they glared on the review sheet)
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def _box(bm, sx, sy, sz, at, bevel=0.0, mi=0, segments=1):
    before = set(bm.faces)
    r = bmesh.ops.create_cube(bm, size=1.0)
    vs = r["verts"]
    for v in vs:
        v.co = Vector((v.co.x * sx + at[0], v.co.y * sy + at[1], v.co.z * sz + at[2]))
    if bevel:
        es = list({e for v in vs for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=es, offset=bevel, segments=segments, affect="EDGES", profile=0.6,
                        clamp_overlap=True)
    for f in bm.faces:
        if f not in before:
            f.material_index = mi


def book_pile(name, variants, n, rnd, collection=None):
    """n books (book_variants meshes, shared) lying flat in a pile, the biggest at the bottom, each turned a little
    on the one under it: a stack left on a floor, a table, a pew. Returns its root empty (origin at the pile's
    bottom centre, the books its children)."""
    col = collection or bpy.context.collection
    root = bpy.data.objects.new(name, None)
    col.objects.link(root)
    picks = sorted((rnd.choice(variants) for _ in range(n)), key=lambda m: -m["wk_book"][1] * m["wk_book"][2])
    z = 0.0
    for i, me in enumerate(picks):
        t, d, h = me["wk_book"]
        ob = bpy.data.objects.new(f"{name}_book{i}", me)
        col.objects.link(ob)
        ob.parent = root
        lie = Matrix.Translation((0.0, 0.0, z + t / 2)) @ Matrix.Rotation(rnd.uniform(-0.35, 0.35), 4, "Z")
        ob.matrix_basis = lie @ Matrix.Translation((-h / 2, 0.0, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
        z += t
    root["wk_book_pile"] = n
    return root


def fill_shelf(shelf, variants, rnd, boards=None, front="-y", inset=0.07, fill=0.88, lean=0.08, stacks=0.07,
               collection=None, name=None, reserve=()):
    """Fill a shelf object's boards with book objects (shared variant meshes), parented to it: runs of upright
    books, some leaning into a gap, some lying in stacks, a few gaps. Boards default to shelf_boards(shelf mesh);
    the books' spines face the shelf's `front`. reserve: [(board index, x0, x1)] kept free (a scanned set, an
    ornament). Returns the books."""
    me = shelf.data if shelf.type == "MESH" else None
    boards = boards if boards is not None else (shelf_boards(me) if me else [])
    if me is not None:
        xs = [v.co.x for v in me.vertices]
        ys = [v.co.y for v in me.vertices]
        x0, x1 = min(xs) + inset, max(xs) - inset
        yf = min(ys) if front == "-y" else max(ys)
    else:
        x0, x1, yf = -0.6, 0.6, -0.29
    turn = 0.0 if front == "-y" else math.pi
    col = collection or (shelf.users_collection[0] if shelf.users_collection else bpy.context.collection)
    name = name or shelf.name
    books = []

    def put(me_, x, z, ry=0.0, rx=0.0, yaw=0.0, depth_in=0.012):
        t, d, h = me_["wk_book"]
        ob = bpy.data.objects.new(f"{name}_b{len(books)}", me_)
        col.objects.link(ob)
        ob.parent = shelf
        sgn = 1 if front == "-y" else -1
        ob.location = (x, yf + sgn * (d / 2 + depth_in), z)
        ob.rotation_euler = (rx, ry, turn + yaw)
        books.append(ob)
        return ob
    for bi, (z, clear) in enumerate(boards):
        fit = [m for m in variants if m["wk_book"][2] < clear - 0.015]
        if not fit:
            continue
        holes = sorted((a, b) for i_, a, b in reserve if i_ == bi)
        x = x0
        while x < x1 - 0.02:
            hole = next(((a, b) for a, b in holes if a - 0.09 < x < b), None)
            if hole is not None:                                   # a reserved stretch: jump over it
                x = hole[1] + 0.005
                continue
            r = rnd.random()
            if r > fill:                                             # a gap
                x += rnd.uniform(0.04, 0.16)
                continue
            if r < stacks and x1 - x > 0.3:                          # a stack lying flat
                k = rnd.randint(2, 5)
                zz = z
                widest = 0.0
                for _ in range(k):
                    m = rnd.choice(fit)
                    t, d, h = m["wk_book"]
                    if zz + t > z + clear - 0.02:
                        break
                    # lying on its side: turned 90 deg about Y its height runs along +X from the origin
                    put(m, x, zz + t / 2, ry=math.pi / 2, yaw=rnd.uniform(-0.08, 0.08), depth_in=0.02)
                    zz += t
                    widest = max(widest, h)
                x += widest + 0.01
                continue
            m = rnd.choice(fit)
            t, d, h = m["wk_book"]
            if x + t > x1:
                break
            if r < stacks + lean and x > x0 + 0.1:                   # leaning on its neighbour
                a = rnd.uniform(0.12, 0.32)
                put(m, x + h * math.sin(a) / 2 + t / 2, z + t / 2 * math.sin(a), ry=a)   # its low corner on the board
                x += h * math.sin(a) + t + 0.01
                continue
            put(m, x + t / 2, z, yaw=rnd.uniform(-0.03, 0.03), depth_in=rnd.uniform(0.005, 0.03))
            x += t + rnd.uniform(0.0, 0.004)
    return books


def fill_shelves(shelves, variants, seed=0, **kw):
    rnd = random.Random(seed)
    out = []
    for sh in shelves:
        out += fill_shelf(sh, variants, rnd, **kw)
    return out


# ------------------------------------------------------------------ galleries, ceilings, mouldings
BALUSTER = [(0.035, 0.0), (0.035, 0.05), (0.022, 0.07), (0.02, 0.2), (0.04, 0.38), (0.042, 0.46), (0.02, 0.62),
            (0.018, 0.7), (0.03, 0.74), (0.035, 0.78)]
POST = [(0.11, 0.0), (0.11, 0.12), (0.085, 0.16), (0.075, 0.3), (0.07, 1.6), (0.08, 1.75), (0.06, 1.85),
        (0.095, 1.95), (0.11, 2.0)]


def _lathe_into(bm, profile, matrix, segments=12, mi=0):
    """Add a lathed piece to `bm`, transformed by `matrix`. Built in its own bmesh and appended: lathe_bm welds
    points on the axis, which renumbers bm.verts, so transforming bm.verts[n0:] moved earlier pieces again (wall
    shafts thrown 14 m off the wall, 2026-12-06)."""
    tmp = bmesh.new()
    prims.lathe_bm(tmp, profile, segments, mi)
    bmesh.ops.transform(tmp, matrix=matrix, verts=tmp.verts)
    me = bpy.data.meshes.new("_lathe_tmp")
    tmp.to_mesh(me)
    tmp.free()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)


def balustrade(room, y, z, s0=None, s1=None, height=0.95, step=0.2, mat=None, rail_mat=None, collection=None,
               name=None):
    """A railing at offset y, standing on height z: turned balusters every `step` m and a moulded handrail."""
    s0 = -room.length / 2 + 0.3 if s0 is None else s0
    s1 = room.length / 2 - 0.3 if s1 is None else s1
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    kz = (height - 0.08) / BALUSTER[-1][1]
    prof = [(r, zz * kz) for r, zz in BALUSTER]
    n = max(1, int(abs(s1 - s0) * room.scale_at(y) / step))
    for i in range(n + 1):
        p, _ = room.frame(s0 + (s1 - s0) * i / n, y, z)
        _lathe_into(bm, prof, Matrix.Translation(p))
    pts = room.line(y, z + height - 0.08, s0, s1)
    prims.sweep_bm(bm, prims.section("rail", 1.3), pts, mat_index=1 if rail_mat else 0)
    prims.sweep_bm(bm, prims.section("beam", ku=0.3, kv=0.25), room.line(y, z, s0, s1), mat_index=1 if rail_mat else 0)
    return _obj(name or f"{room.name}_balustrade", bm, [m for m in (mat, rail_mat) if m], collection)


def gallery(room, side, z, depth, mat=None, trim=None, posts=4, rail=True, s0=None, s1=None, collection=None):
    """A gallery along the wall on `side`: its floor slab (`depth` deep, at height z), a moulded fascia, a
    balustrade at its edge and `posts` turned posts holding it up from the floor. Returns the objects."""
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    edge = wy - sgn * depth
    s0 = -room.length / 2 + 0.05 if s0 is None else s0
    s1 = room.length / 2 - 0.05 if s1 is None else s1
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    th = 0.14
    slab = [(-depth / 2, -th), (depth / 2, -th), (depth / 2, 0.0), (-depth / 2, 0.0)]
    prims.sweep_bm(bm, slab, room.line((wy + edge) / 2, z, s0, s1))
    # the fascia: a cornice profile hanging under the slab's edge, facing the room
    # (a path along +s has its left, the profile's +u, toward -y: the room is at -sgn*y)
    cor = prims.section("cornice", 0.7)
    top = max(v for _, v in cor)
    fas = [(sgn * u, v - top - th + 0.02) for u, v in cor]
    prims.sweep_bm(bm, fas, room.line(edge, z, s0, s1), mat_index=1 if trim else 0)
    for i in range(posts):
        s = s0 + (s1 - s0) * (i + 0.5) / posts
        p, _ = room.frame(s, edge + sgn * 0.12, 0.0)
        k = (z - th) / POST[-1][1]
        _lathe_into(bm, [(r, zz * k) for r, zz in POST], Matrix.Translation(p), segments=16, mi=1 if trim else 0)
    ob = _obj(f"{room.name}_gallery{'+' if sgn > 0 else '-'}", bm, [m for m in (mat, trim) if m], collection)
    out = [ob]
    if rail:
        out.append(balustrade(room, edge + sgn * 0.06, z, s0, s1, mat=trim or mat, collection=collection,
                              name=f"{room.name}_rail{'+' if sgn > 0 else '-'}"))
    return out


def coffered_ceiling(room, every=1.5, along=(-1.1, 0.0, 1.1), depth=0.22, width=0.24, mat=None, collection=None,
                     span=None, z=None, name=None):
    """Beams across the room every `every` m and along it at offsets `along`, `depth` below the ceiling: coffers.
    span: (y0, y1) the cross beams run between (default wall to wall: the glazing bars of a laylight are a finer
    grid over its strip only); z: the height they hang from (default the ceiling)."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    H = room.height if z is None else z
    ya, yb = span if span else (-room.width / 2, room.width / 2)
    prof = [(-width / 2, -depth), (width / 2, -depth), (width / 2, 0.0), (-width / 2, 0.0)]
    n = max(1, int(room.length / every))
    for i in range(n + 1):
        s = -room.length / 2 + room.length * i / n
        a, _ = room.frame(s, ya, H)
        b, _ = room.frame(s, yb, H)
        prims.sweep_bm(bm, prof, [a, b], up=(0, 0, 1))
    for y in along:
        prims.sweep_bm(bm, [(u * 0.8, v * 0.8) for u, v in prof], room.line(y, H))
    return _obj(name or f"{room.name}_coffers", bm, [mat] if mat else [], collection)


def cornice(room, side, profile="cornice", k=1.0, mat=None, collection=None, z=None):
    """A moulding along the top of the wall on `side` (or at height z), facing the room."""
    wy = room.wall_y(side)
    sgn = 1 if wy > 0 else -1
    prof = prims.section(profile, k)
    top = max(v for _, v in prof)
    z = room.height - top if z is None else z
    pts = room.line(wy, z)
    if sgn < 0:                                                 # the profile's u points to the path's left
        pts = list(reversed(pts))
    return prims.sweep(f"{room.name}_cornice{'+' if sgn > 0 else '-'}", prof, pts, mat=mat, collection=collection)


# ------------------------------------------------------------------ vaults and windows
def arch_height(x, half, rise):
    """Height above the springing line of an arch of span 2*half and `rise` at offset x from its middle: two-centred
    pointed (gothic) when rise >= half, a segmental arc when lower (a pointed arch cannot be lower than half its
    span). 0 at |x| >= half."""
    a, h, x = float(half), float(rise), min(abs(float(x)), float(half))
    if h >= a:
        r = (a * a + h * h) / (2 * a)
        return math.sqrt(max(0.0, r * r - (x - (a - r)) ** 2))
    r = (a * a + h * h) / (2 * h)
    return max(0.0, math.sqrt(max(0.0, r * r - x * x)) - (r - h))


def _arch_normal(x, half, rise):
    """Unit (dx, dz) normal of the arch at offset x, pointing into the space under it."""
    a, h = float(half), float(rise)
    z = arch_height(x, a, h)
    sg = 1.0 if x >= 0 else -1.0
    if h >= a:
        r = (a * a + h * h) / (2 * a)
        cx, cz = sg * (a - r), 0.0                  # the centre of this half's arc (on the springing line)
    else:
        r = (a * a + h * h) / (2 * h)
        cx, cz = 0.0, h - r
    dx, dz = cx - x, cz - z
    n = math.hypot(dx, dz) or 1.0
    return dx / n, dz / n


def vault(room, spring, rise=None, bay=2.4, mat=None, rib_mat=None, rib="rib", rib_k=0.8, diagonal=True,
          ridge=True, s0=None, s1=None, collection=None, name=None, steps=24):
    """A vault over the room from wall to wall, springing at height `spring` with `rise` above it (default up to
    5 cm under the ceiling): pointed (gothic) when the rise reaches half the width, segmental when lower
    (arch_height). Its web is one surface facing down; ribs (`rib`: a prims.PROFILES name or points, scaled by
    rib_k) hang under it: transverse at every bay boundary (bays about `bay` m), diagonal across each bay
    (quadripartite) and a ridge rib along the crown. Returns {"web", "ribs", "bays": [s of the bay boundaries]}.
    The shell's ceiling stays above, hidden; close the room's ends with portals or walls."""
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    a = room.width / 2
    rise = (room.height - spring - 0.05) if rise is None else rise
    nb = max(1, round((s1 - s0) / bay))
    bays = [s0 + (s1 - s0) * i / nb for i in range(nb + 1)]
    ns = max(8, int(abs(s1 - s0) / 0.25))
    ys = [-a + 2 * a * j / steps for j in range(steps + 1)]

    def P(s, y, lift=0.0):
        return room.frame(s, y, spring + arch_height(y, a, rise) + lift)[0]

    def inward(s, y):                                          # the web's normal toward the room, in world space
        dx, dz = _arch_normal(y, a, rise)
        p0 = room.frame(s, 0.0, 0.0)[0]
        across = (room.frame(s, 1.0, 0.0)[0] - p0).normalized()
        return (across * dx + Vector((0.0, 0.0, dz))).normalized()
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    grid = [[bm.verts.new(P(s0 + (s1 - s0) * i / ns, y)) for y in ys] for i in range(ns + 1)]
    for i in range(ns):
        for j in range(steps):
            f = bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
            f.smooth = True
    bm.normal_update()
    for f in bm.faces:                                         # every face toward the room under it
        c = f.calc_center_median()
        s = room._s_of(c)
        if f.normal.dot(room.frame(s, 0.0, spring)[0] - c) < 0:
            f.normal_flip()
    prims.box_uv(bm, None, 1.0)
    web = _obj(name or f"{room.name}_vault", bm, [mat] if mat else [], collection)
    prof = prims.section(rib, rib_k)
    rb = bmesh.new()
    rb.loops.layers.uv.new("UVMap")
    for s in bays:                                             # transverse arches
        prims.sweep_bm(rb, prof, [P(s, y) for y in ys], up=[inward(s, y) for y in ys])
    if diagonal:
        for sa, sb in zip(bays[:-1], bays[1:]):
            for sg in (1, -1):
                pts, ups = [], []
                for j in range(steps + 1):
                    t = j / steps
                    s, y = sa + (sb - sa) * t, sg * (-a + 2 * a * t)
                    pts.append(P(s, y))
                    ups.append(inward(s, y))
                prims.sweep_bm(rb, prof, pts, up=ups)
    if ridge:
        line = [P(s0 + (s1 - s0) * i / ns, 0.0) for i in range(ns + 1)]
        prims.sweep_bm(rb, prof, line, up=[Vector((0.0, 0.0, -1.0))] * len(line))
    ribs = _obj(f"{web.name}_ribs", rb, [rib_mat or mat] if (rib_mat or mat) else [], collection)
    return {"web": web, "ribs": ribs, "bays": bays}


def wall_shafts(room, s_list, z1, radius=0.11, mat=None, capital=0.16, sides=("-y", "+y"), collection=None,
                name=None):
    """Engaged columns (responds) against the walls at each s of s_list, from the floor to z1 (a vault's springing):
    a round shaft half sunk in the wall, a moulded base and a capital `capital` m tall that carries the ribs."""
    r = radius
    prof = [(0.0, 0.0), (r * 1.55, 0.0), (r * 1.55, 0.08), (r * 1.3, 0.12), (r * 1.15, 0.2), (r, 0.24),
            (r, z1 - capital), (r * 1.15, z1 - capital + 0.03), (r * 1.25, z1 - capital * 0.45),
            (r * 1.6, z1 - capital * 0.25), (r * 1.6, z1), (0.0, z1)]
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    for side in sides:
        wy = room.wall_y(side)
        y = wy - (1 if wy > 0 else -1) * r * 0.45
        for s in s_list:
            p, yaw = room.frame(s, y, 0.0)
            m = Matrix.Translation(p) @ Matrix.Rotation(yaw, 4, "Z")
            _lathe_into(bm, prof, m, segments=16)
    prims.box_uv(bm, None, 1.0)
    return _obj(name or f"{room.name}_shafts", bm, [mat] if mat else [], collection)


def pilasters(room, side, s_list, z1, width=0.42, depth=0.07, base=0.3, capital=0.32, mat=None, collection=None,
              name=None):
    """Flat pilasters against the wall on `side` at each s of s_list, from the floor to z1 (under a frieze or a
    cornice): a plinth block and a moulded base `base` m tall, the shaft `width` x `depth` proud of the wall, a
    necking band, a capital spreading to an abacus `capital` m tall. One mesh, box-mapped UVs."""
    if z1 <= base + capital + 0.2:
        raise ValueError(f"pilasters {name or room.name}: z1 {z1} m leaves no shaft under a {base} + {capital} m base"
                         " and capital")
    wy = room.wall_y(side)
    sg = 1 if wy > 0 else -1
    w, d, top = width, depth, z1 - capital
    # (half width add, depth add, z0, z1, bevel): base courses, the shaft, the capital's courses
    parts = [(0.05, 0.05, 0.0, base * 0.45, 0.008), (0.03, 0.032, base * 0.45, base * 0.7, 0.02),
             (0.015, 0.016, base * 0.7, base, 0.01), (0.0, 0.0, base, top, 0.006),
             (0.012, 0.012, top, top + capital * 0.15, 0.008), (0.03, 0.028, top + capital * 0.15, top + capital * 0.7,
                                                                   0.03),
             (0.055, 0.045, top + capital * 0.7, z1, 0.008)]
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    for s_ in s_list:
        p, yaw = room.frame(s_, wy, 0.0)
        M = Matrix.Translation(p) @ Matrix.Rotation(yaw, 4, "Z")
        for hw, dd, za, zb, bev in parts:
            before = set(bm.verts)
            dep = d + dd + 0.01                               # 1 cm sunk in the wall: no gap on a curved wall
            _box(bm, w + 2 * hw, dep, zb - za, (0.0, sg * (dep / 2 - 0.01), (za + zb) / 2), bevel=bev)
            bmesh.ops.transform(bm, matrix=M, verts=[v for v in bm.verts if v not in before])
    prims.box_uv(bm, None, 1.0)
    return _obj(name or f"{room.name}_pilasters{'+' if sg > 0 else '-'}", bm, [mat] if mat else [], collection)


def stanchions(room, posts, height=0.95, sag=0.12, closed=False, mat=None, rope_mat=None, rope_radius=0.018,
               base_radius=0.15, collection=None, name=None):
    """A museum rope barrier: turned posts at (s, y) `posts` (a weighted round base, a slim post, a ball top), a
    rope hooked under each top and swagged `sag` m between consecutive posts (around the ring when `closed`).
    Returns (posts object, rope object)."""
    if len(posts) < 2:
        raise ValueError(f"stanchions {name or room.name}: a rope needs two posts, got {len(posts)}")
    h = height
    prof = [(0.0, 0.0), (base_radius, 0.0), (base_radius, 0.012), (base_radius * 0.8, 0.035), (0.045, 0.05),
            (0.022, 0.07), (0.02, h - 0.09), (0.03, h - 0.07), (0.03, h - 0.05), (0.022, h - 0.045),
            (0.04, h - 0.025), (0.042, h - 0.005), (0.03, h + 0.025), (0.0, h + 0.035)]
    bm = bmesh.new()
    for s_, y_ in posts:
        p, _ = room.frame(s_, y_, 0.0)
        _lathe_into(bm, prof, Matrix.Translation(p), segments=20)
    post_ob = _obj(name or f"{room.name}_stanchions", bm, [mat] if mat else [], collection)
    pairs = list(zip(posts[:-1], posts[1:])) + ([(posts[-1], posts[0])] if closed and len(posts) > 2 else [])
    rp = [(rope_radius * math.cos(2 * math.pi * k / 10), rope_radius * math.sin(2 * math.pi * k / 10)) for k in range(10)]
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    za = h - 0.06
    for (sa, ya), (sb, yb) in pairs:
        pts = []
        for t in range(17):
            u = t / 16
            drop = sag * (math.cosh(1.0) - math.cosh((u - 0.5) * 2.0)) / (math.cosh(1.0) - 1.0)
            pts.append(room.frame(sa + (sb - sa) * u, ya + (yb - ya) * u, za - drop)[0])
        prims.sweep_bm(bm, rp, pts, up=None, smooth_angle=60.0)
    rope_ob = _obj(f"{name or room.name + '_stanchions'}_rope", bm, [rope_mat or mat] if (rope_mat or mat) else [],
                   collection)
    return post_ob, rope_ob


def track_spots(room, spots, y=0.0, z=None, s0=None, s1=None, drop=0.6, energy=120.0, size_deg=22.0, blend=0.4,
                temperature=3200.0, back=1.0, mat=None, lens_strength=6.0, rod_every=2.0, collection=None, name=None):
    """Gallery track lighting: a rail along the room at offset y, `z` m high (default `drop` under the ceiling),
    hung on rods every `rod_every` m; a spot head on it for each of `spots`, aimed at its target and lighting it
    with a spot light (cone `size_deg`, `blend`, `energy` W, colour of `temperature` K) from the head's mouth. A
    spot: (s, y, z) the point aimed at, or a dict with "at" and any of "s" (the head's s on the rail: default the
    target's s - `back`, lighting the faces a camera travelling +s sees), "energy", "size", "blend",
    "temperature". The light is unseen by camera rays (the head's lens glows instead); lights tagged wk_fixture.
    Returns the lights."""
    H = room.height
    z = H - drop if z is None else z
    s0 = -room.length / 2 + 0.4 if s0 is None else s0
    s1 = room.length / 2 - 0.4 if s1 is None else s1
    lens_mat = bpy.data.materials.get("wk_spot_lens")
    if lens_mat is None:
        lens_mat = bpy.data.materials.new("wk_spot_lens")
        lens_mat.use_nodes = True
        b = lens_mat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (1.0, 0.95, 0.85, 1)
        b.inputs["Emission Color"].default_value = (*kelvin(temperature), 1)
        b.inputs["Emission Strength"].default_value = lens_strength
        lens_mat["wk_hot"] = True                              # a lamp's lens is white-hot (asset QA neon_white)
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    rail =[(-0.02, -0.035), (0.02, -0.035), (0.02, 0.0), (-0.02, 0.0)]
    prims.sweep_bm(bm, rail, room.line(y, z, s0, s1))
    n_rod = max(1, int(round((s1 - s0) / rod_every)))
    for i in range(n_rod + 1):
        sr = s0 + (s1 - s0) * i / n_rod
        a, _ = room.frame(sr, y, z)
        b_, _ = room.frame(sr, y, H)
        prims.cone_mesh(bm, 0.006, 0.006, H - z, segments=8,
                        matrix=Matrix.Translation((a + b_) / 2))
    lights = []
    for j, sp in enumerate(spots):
        sp = sp if isinstance(sp, dict) else {"at": sp}
        ts, ty, tz = sp["at"]
        hs = min(max(sp.get("s", ts - back), s0), s1)
        mount, _ = room.frame(hs, y, z - 0.035)
        target, _ = room.frame(ts, ty, tz)
        aim = (target - mount).normalized()
        q = aim.to_track_quat("Z", "Y")
        centre = mount + Vector((0, 0, -0.09)) + aim * 0.06
        prims.cone_mesh(bm, 0.008, 0.008, 0.09, segments=8,                     # the stem
                        matrix=Matrix.Translation(mount + Vector((0, 0, -0.045))))
        R4 = q.to_matrix().to_4x4()
        prims.cone_mesh(bm, 0.05, 0.062, 0.2, segments=20, matrix=Matrix.Translation(centre) @ R4)   # the can
        before = set(bm.faces)
        mouth = centre + aim * 0.101
        prims.cone_mesh(bm, 0.05, 0.05, 0.002, segments=20, matrix=Matrix.Translation(mouth) @ R4)   # the lens
        for f in bm.faces:
            if f not in before:
                f.material_index = 1
        ld = bpy.data.lights.new(f"{name or room.name + '_spot'}{j}", "SPOT")
        ld.energy = sp.get("energy", energy)
        ld.spot_size = math.radians(sp.get("size", size_deg))
        ld.spot_blend = sp.get("blend", blend)
        ld.color = kelvin(sp.get("temperature", temperature))
        ld.shadow_soft_size = 0.03
        lo = bpy.data.objects.new(ld.name, ld)
        (collection or bpy.context.collection).objects.link(lo)
        lo.location = mouth + aim * 0.02
        lo.rotation_mode = "QUATERNION"
        lo.rotation_quaternion = aim.to_track_quat("-Z", "Y")
        lo.visible_camera = False
        lo["wk_fixture"] = True
        lo["wk_target"] = list(target)
        lights.append(lo)
    if mat is None:
        mat = bpy.data.materials.get("wk_track_metal")
        if mat is None:
            mat = bpy.data.materials.new("wk_track_metal")
            mat.use_nodes = True
            b = mat.node_tree.nodes["Principled BSDF"]
            b.inputs["Base Color"].default_value = (0.03, 0.03, 0.032, 1)
            b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = 0.8, 0.4
    ob = _obj(name or f"{room.name}_track", bm, [mat, lens_mat], collection)
    ob["wk_fixture"] = True
    return lights


def _lancet_outline(w, z0, z_spring, rise, n=14, x0=0.0):
    """Closed outline [(x, z)] of a pointed opening of span w: sill at z0, jambs up to z_spring, then the head."""
    a = w / 2
    pts = [(x0 - a, z0), (x0 - a, z_spring)]
    for i in range(1, n):
        x = -a + 2 * a * i / n
        pts.append((x0 + x, z_spring + arch_height(x, a, rise)))
    pts += [(x0 + a, z_spring), (x0 + a, z0)]
    return pts


def lancet(room, side, s, z0, width, height, lights=2, frame=0.14, depth=0.22, mat=None, glass_mat=None,
           tracery_mat=None, bar=0.05, collection=None, name=None):
    """A gothic lancet window on the wall `side` centred at s: an opening `width` x `height` from the sill z0, its
    head an equilateral pointed arch; a stone frame `frame` m wide standing `depth` proud of the wall; glazing in
    the opening; tracery of `lights` lights (mullions, a pointed head to each light and an oculus over them) in
    bars `bar` m. No hole is cut: the glass is lit (an emissive or stained glass material) and a shaft_light
    beside it throws its beam. Returns {"stone", "glass", "tracery" (None for one light), "centre": (s, z of the
    opening's middle), "normal": "+y"/"-y" toward the room}."""
    wy = room.wall_y(side)
    sg = 1 if wy > 0 else -1
    rise = width * math.sqrt(3) / 2
    zs = z0 + height - rise
    k = room.scale_at(wy)

    def W(x, z, d):                                           # wall coords (x along the wall, z, d off it)
        return room.frame(s + x / k, wy - sg * d, z)[0]
    inner = _lancet_outline(width, z0, zs, rise)
    outer = _lancet_outline(width + 2 * frame, z0 - frame * 0.6, zs, rise + frame * 1.1)
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    rings = {}
    for key, pts, d in (("if", inner, depth), ("of", outer, depth), ("ib", inner, -0.01), ("ob", outer, -0.01)):
        rings[key] = [bm.verts.new(W(x, z, d)) for x, z in pts]
    m = len(inner)

    def band(ra, rb, closed=False):
        for i in range(m - 1 + (1 if closed else 0)):
            j = (i + 1) % m
            try:
                bm.faces.new((ra[i], ra[j], rb[j], rb[i]))
            except ValueError:
                pass
    band(rings["of"], rings["if"])                            # the frame's face
    band(rings["if"], rings["ib"])                            # the reveal
    band(rings["ob"], rings["of"])                            # the outer edge
    for ra, rb in ((rings["if"], rings["of"]), (rings["ib"], rings["ob"])):   # sill ends (open outline: close it)
        try:
            bm.faces.new((ra[-1], ra[0], rb[0], rb[-1]))
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    prims.box_uv(bm, None, 1.0)
    nm = name or f"{room.name}_lancet{'+' if sg > 0 else '-'}{s:.1f}"
    stone = _obj(nm, bm, [mat] if mat else [], collection)
    gb = bmesh.new()
    gb.loops.layers.uv.new("UVMap")
    gv = [gb.verts.new(W(x, z, 0.02)) for x, z in inner]
    f = gb.faces.new(gv)
    f.normal_update()
    if f.normal.dot(room.frame(s, 0.0, z0)[0] - gv[0].co) < 0:
        f.normal_flip()
    prims.box_uv(gb, None, 1.0)
    glass = _obj(f"{nm}_glass", gb, [glass_mat] if glass_mat else [], collection)
    tracery = None
    if lights > 1:
        tb = bmesh.new()
        tb.loops.layers.uv.new("UVMap")
        td = 0.06
        prof = [(-bar / 2, 0.0), (bar / 2, 0.0), (bar / 2, td), (-bar / 2, td)]
        ws = (width - bar * (lights - 1)) / lights
        rs = ws * math.sqrt(3) / 2
        normal = (room.frame(s, wy - sg, zs)[0] - room.frame(s, wy, zs)[0]).normalized()

        def run(pts2):
            pts = [W(x, z, 0.025) for x, z in pts2]
            prims.sweep_bm(tb, prof, pts, up=[normal] * len(pts))
        for i in range(lights - 1):                           # mullions
            x = -width / 2 + (i + 1) * (ws + bar) - bar / 2
            run([(x, z0), (x, zs)])
        for i in range(lights):                               # each light's pointed head
            xc = -width / 2 + i * (ws + bar) + ws / 2
            run([(xc + x, zs + arch_height(x, ws / 2, rs)) for x in [-ws / 2 + ws * j / 12 for j in range(13)]])
        ro = (rise - 1.7 * bar - rs) / 2                      # the oculus between the heads and the main arch
        if ro > bar:
            cz = zs + rs + 0.5 * bar + ro
            run([(ro * math.cos(t), cz + ro * math.sin(t)) for t in [2 * math.pi * j / 24 for j in range(25)]])
        prims.box_uv(tb, None, 1.0)
        tracery = _obj(f"{nm}_tracery", tb, [tracery_mat or mat] if (tracery_mat or mat) else [], collection)
    return {"stone": stone, "glass": glass, "tracery": tracery, "centre": (s, z0 + height / 2),
            "normal": "-y" if sg > 0 else "+y"}


def floor_strip(room, width, s0=None, s1=None, y=0.0, thickness=0.012, mat=None, collection=None, name=None, z=0.0):
    """A strip lying on the floor along the room (an aisle runner, a carpet, a painted line): `width` across,
    centred at offset y, `thickness` thick, from height z (a laylight under the ceiling: z = height - thickness)."""
    w = width / 2
    prof = [(-w, 0.0), (w, 0.0), (w, thickness), (-w, thickness)]
    return prims.sweep(name or f"{room.name}_strip{y:+.1f}", prof, room.line(y, z, s0, s1), mat=mat,
                       collection=collection)


def shaft_light(room, side, s, z, energy=400.0, colour=(1.0, 0.86, 0.66), pitch=35.0, skew=0.0, size=28.0,
                blend=0.35, radius=0.2, collection=None, name=None):
    """A beam into the room from a window on the wall `side` at (s, z): a spot just inside the wall aimed across
    the room, `pitch` degrees down and `skew` degrees along +s (a low sun from one side), cone `size` degrees. In a
    haze (volumes.haze_mesh) it draws the shaft and lays a bright patch on the floor. Returns the light object."""
    wy = room.wall_y(side)
    sg = 1 if wy > 0 else -1
    p, yaw = room.frame(s, wy - sg * 0.12, z)
    across = (room.frame(s, wy - sg * 1.12, z)[0] - p).normalized()
    along = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    pr, sk = math.radians(pitch), math.radians(skew)
    d = (across * math.cos(pr) * math.cos(sk) + along * math.cos(pr) * math.sin(sk)
         + Vector((0.0, 0.0, -math.sin(pr)))).normalized()
    ld = bpy.data.lights.new(name or f"{room.name}_shaft{'+' if sg > 0 else '-'}{s:.1f}", "SPOT")
    ld.energy, ld.color = energy, colour
    ld.spot_size, ld.spot_blend, ld.shadow_soft_size = math.radians(size), blend, radius
    ob = bpy.data.objects.new(ld.name, ld)
    (collection or bpy.context.collection).objects.link(ob)
    ob.location = p
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler("XYZ")
    return ob


# ------------------------------------------------------------------ light
def practical(ob, energy=60.0, temperature=2700.0, radius=0.06, part=None, offset=(0.0, 0.0, 0.0), name=None,
              N=None, start=1, seed=0, depth=0.18, material=None):
    """A point light inside a practical (a lamp, a chandelier, a candle): at the centre of `ob`'s bounds (or of its
    child / its mesh part named like `part`; or, with `material`, of the faces whose material name contains it:
    a street lamp scanned as one mesh has its bulb 3.3 m up a 3.9 m pole, not at its bounds' centre), parented so
    it follows the object; with the loop length `N`, a flame's soft flicker (loops.waver: `depth`, `seed`),
    periodic. Returns the light object."""
    target = ob
    if part:
        target = next((c for c in [ob] + list(ob.children_recursive) if part in c.name), ob)
    bpy.context.view_layer.update()
    centre = None
    if material:
        pts = []
        for o in [target] + list(target.children_recursive):
            if o.type != "MESH":
                continue
            idx = {i for i, sl in enumerate(o.material_slots) if sl.material and material in sl.material.name}
            pts += [o.matrix_world @ o.data.vertices[v].co for p in o.data.polygons if p.material_index in idx
                    for v in p.vertices]
        if not pts:
            raise ValueError(f"practical {ob.name}: no faces with a material named like {material!r}")
        centre = sum(pts, Vector()) / len(pts) + Vector(offset)
    if centre is None:
        cs = [target.matrix_world @ Vector(c) for c in target.bound_box]
        centre = sum(cs, Vector()) / 8 + Vector(offset)
    ld = bpy.data.lights.new(name or f"{ob.name}_light", "POINT")
    ld.energy, ld.shadow_soft_size, ld.color = energy, radius, kelvin(temperature)
    lo = bpy.data.objects.new(ld.name, ld)
    (ob.users_collection[0] if ob.users_collection else bpy.context.collection).objects.link(lo)
    lo.location = centre
    lo.parent = ob
    lo.matrix_parent_inverse = ob.matrix_world.inverted()
    if N is not None:
        from . import loops
        loops.driver(ld, "energy", None, N, f"{energy:.3f}*{loops.waver(seed=seed, depth=depth)}", start=start)
    return lo


def hang(room, ob, s, y, bottom, ceiling=None, chain_mat=None, radius=0.012, yaw=0.0, collection=None, name=None,
         sway=None, pivot="ceiling", N=None, start=1, gate=None, phase=0.0):
    """Hang a fixture (a chandelier, a lantern) at corridor (s, y) with its lowest point at `bottom` m, whatever
    its origin: scans differ (lantern_chandelier_01's origin is its top, Chandelier_02's its bottom; the first
    cathedral hung the second a whole height too high, into the vault, 2026-12-06). With `ceiling`, a chain of
    `radius` from its measured top up to that height. `sway` = (radians, laps per loop of `N` frames): it swings
    across the corridor about `pivot`, "ceiling" (a pendulum on its chain: chandelier, lantern) or "top" (on a
    headstock: a bell), times the driver expression `gate` if given (e.g. loops.window: only at a room's peak);
    the fixture and its chain hang from a pivot empty, never from the scan's own origin (top or bottom by scan).
    Returns {"top": z of its top, "chain": object or None, "pivot": empty or None}."""
    room.place(ob, s, y, bottom, yaw=yaw)
    bpy.context.view_layer.update()
    parts = [o for o in [ob] + list(ob.children_recursive) if o.type == "MESH" and o.data is not None]
    zs = [(o.matrix_world @ Vector(c)).z for o in parts for c in o.bound_box]
    lift = bottom - min(zs)
    ob.location.z += lift
    bpy.context.view_layer.update()
    top = max(zs) + lift
    chain = None
    if ceiling is not None and ceiling > top:
        p, _ = room.frame(s, y, top)
        chain = prims.cylinder(name or f"{ob.name}_chain", p, (p.x, p.y, ceiling), radius, chain_mat,
                               collection=collection)
    piv = None
    if sway:
        if N is None:
            raise ValueError(f"hang {ob.name}: a sway needs the loop length N")
        if pivot not in ("ceiling", "top"):
            raise ValueError(f"hang {ob.name}: pivot is 'ceiling' or 'top', not {pivot!r}")
        if pivot == "ceiling" and ceiling is None:
            raise ValueError(f"hang {ob.name}: a pendulum needs the ceiling it hangs from")
        from . import loops
        pz = ceiling if pivot == "ceiling" else top
        pp, base = room.frame(s, y, pz)
        piv = bpy.data.objects.new(f"{ob.name}_pivot", None)
        (collection or (ob.users_collection[0] if ob.users_collection else bpy.context.collection)).objects.link(piv)
        piv.location, piv.rotation_euler = pp, (0.0, 0.0, base)       # local x = +s: the swing is across the corridor
        bpy.context.view_layer.update()
        for o in (ob, chain if pivot == "ceiling" else None):
            if o is not None:
                mw = o.matrix_world.copy()
                o.parent = piv
                o.matrix_world = mw
        amp, laps = sway
        expr = f"{amp:.4f}*sin(p*{laps} + {phase:.3f})" + (f"*{gate}" if gate else "")
        loops.driver(piv, "rotation_euler", 0, N, expr, start=start)
    return {"top": top, "chain": chain, "pivot": piv}


def top_of(ob):
    """World centre of the top face of `ob`'s highest mesh part's bounds (a candle's wick, a post's cap): measured,
    whatever the scan's origin."""
    bpy.context.view_layer.update()
    parts = [o for o in [ob] + list(ob.children_recursive) if o.type == "MESH" and o.data is not None]
    if not parts:
        raise ValueError(f"top_of {ob.name}: no mesh")
    best = max(parts, key=lambda o: max((o.matrix_world @ Vector(c)).z for c in o.bound_box))
    cs = [best.matrix_world @ Vector(c) for c in best.bound_box]
    zt = max(c.z for c in cs)
    top = [c for c in cs if c.z > zt - 1e-6] or cs
    return Vector((sum(c.x for c in top) / len(top), sum(c.y for c in top) / len(top), zt))


def candle(ob, energy=5.0, temperature=1850.0, N=None, start=1, seed=0, depth=0.18, flame_on=True,
           flame_height=0.035, radius=0.02, collection=None, name=None):
    """Light a candle (a candlestick, a holder with its candles): a flame on its measured top (top_of), a warm point
    light in the flame, both following the object; with the loop length `N`, the light's soft flicker
    (loops.waver, periodic). `flame_on=False` lights a holder whose scan has its own flames. Returns
    {"flame": object or None, "light": light object, "top": Vector}."""
    nm = name or ob.name
    tip = top_of(ob)
    f = None
    if flame_on:
        f = flame(f"{nm}_flame", tip + Vector((0, 0, 0.004)), height=flame_height, temperature=temperature,
                  collection=collection)
        bpy.context.view_layer.update()
        mw = f.matrix_world.copy()
        f.parent = ob
        f.matrix_world = mw
    lo = practical(ob, energy=energy, temperature=temperature, radius=radius, name=f"{nm}_light", N=N, start=start,
                   seed=seed, depth=depth)
    bpy.context.view_layer.update()
    mw = lo.matrix_world.copy()
    mw.translation = tip + Vector((0, 0, flame_height * 0.6))
    lo.matrix_world = mw
    return {"flame": f, "light": lo, "top": tip}


def cloud_drift(light, N, laps=(3, 5), depth=0.25, sweep=0.04, seed=0.0, swell=None, start=1):
    """Clouds passing a sun beam (shaft_light): its energy dims by up to `depth` as two slow waves (`laps` per loop)
    cross, and it turns `sweep` radians about the vertical, both periodic in `N` frames; `swell` is a driver
    expression it is multiplied by (e.g. "(1 + 0.6*" + loops.window(...) + ")": brighter at a room's peak).
    `seed` sets each window's phase. Returns the light."""
    from . import loops
    a, b = laps
    e0, z0 = light.data.energy, light.rotation_euler.z
    expr = (f"{e0:.1f}*(1 - {depth:.2f}*(0.5 + 0.5*sin(p*{a} + {seed * 1.3:.2f})*sin(p*{b} + {seed * 0.7:.2f})))"
            + (f"*{swell}" if swell else ""))
    loops.driver(light.data, "energy", None, N, expr, start=start)
    loops.driver(light, "rotation_euler", 2, N, f"{z0:.5f} + {sweep:.3f}*sin(p*{a} + {seed:.2f})", start=start)
    return light


def review_cameras(room, stations=((-5.0, 1), (0.0, 1), (4.5, -1)), height=1.6, lens=24.0, collection=None,
                   name=None):
    """Cameras for an asset review of a room seen from inside (tagged wk_review_cam, rendered 9:16): one per
    (s, look) station on the corridor's centre line at `height`, looking along +s (look 1) or back (-1), as a
    camera travelling through it sees the room. Returns the cameras."""
    out = []
    nm = name or f"{room.name}_review"
    for i, (s, look) in enumerate(stations):
        cam = bpy.data.objects.new(f"{nm}{i}", bpy.data.cameras.new(f"{nm}{i}"))
        (collection or bpy.context.collection).objects.link(cam)
        cam.data.lens, cam.data.sensor_fit, cam.data.sensor_height = lens, "VERTICAL", 24.0
        p, _ = room.frame(s, 0.0, height)
        q, _ = room.frame(s + 3.0 * look, 0.0, height)
        cam.location = p
        cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
        cam["wk_review_cam"] = True
        out.append(cam)
    return out


def steps(room, side, n=3, rise=0.18, tread=0.32, top=None, s0=None, s1=None, mat=None, collection=None, name=None):
    """A flight of steps along a wall, descending from it into the room (a quay into a pool, the tiers of a bath,
    a theatre's benches): `n` steps `tread` m deep, each `rise` m below the last, the top one `top` m high (default
    n * rise) against the wall `side`, from s0 to s1. One mesh: the flight's cross-section swept along the wall."""
    wy = room.wall_y(side)
    sg = 1 if wy > 0 else -1
    top = n * rise if top is None else top
    if top - (n - 1) * rise <= 0:
        raise ValueError(f"steps {name}: {n} steps of {rise} m do not fit under {top} m")
    prof = [(wy, 0.0), (wy, top)]
    for i in range(n):
        y = wy - sg * (i + 1) * tread
        prof += [(y, top - i * rise), (y, top - (i + 1) * rise if i < n - 1 else 0.0)]
    prof = [(-y, z) for y, z in prof]                         # prims.sweep's profile x runs along the room's -y
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(prof, prof[1:] + prof[:1]))
    if area < 0:
        prof.reverse()
    return prims.sweep(name or f"{room.name}_steps{side}", prof, room.line(0.0, 0.0, s0, s1), mat=mat,
                       collection=collection)


def swing_open(leaf, angle, N, gate=None, hinge="min", start=1, collection=None):
    """Swing a leaf (a door, a gate, a shutter) open by `angle` radians about a vertical hinge at its measured edge:
    `hinge` "min" or "max" along the leaf's local X (its width), times the driver expression `gate` (e.g.
    loops.window: it opens as a camera passes and shuts again, periodic). Scans put a leaf's origin anywhere (the
    castle door's right leaf: 9 cm inside its edge), so the hinge is a pivot empty at the measured edge, a child
    of the leaf's own parent. Returns the pivot."""
    from . import loops
    if hinge not in ("min", "max"):
        raise ValueError(f"swing_open {leaf.name}: hinge is 'min' or 'max', not {hinge!r}")
    bpy.context.view_layer.update()
    cs = [Vector(c) for c in leaf.bound_box]
    x = min(c.x for c in cs) if hinge == "min" else max(c.x for c in cs)
    hp = leaf.matrix_world @ Vector((x, sum(c.y for c in cs) / 8, min(c.z for c in cs)))
    piv = bpy.data.objects.new(f"{leaf.name}_hinge", None)
    (collection or (leaf.users_collection[0] if leaf.users_collection else bpy.context.collection)).objects.link(piv)
    old = leaf.parent
    piv.matrix_world = Matrix.Translation(hp) @ leaf.matrix_world.to_quaternion().to_matrix().to_4x4()
    if old is not None:
        mw = piv.matrix_world.copy()
        piv.parent = old
        piv.matrix_world = mw
    bpy.context.view_layer.update()
    mw = leaf.matrix_world.copy()
    leaf.parent = piv
    leaf.matrix_world = mw
    z0 = piv.rotation_euler.z
    loops.driver(piv, "rotation_euler", 2, N, f"{z0:.5f} + {angle:.4f}*{gate or 1}", start=start)
    return piv


def spill(room, s, y, z, toward, energy=80.0, size=(1.2, 1.2), colour=(0.72, 0.8, 1.0), gate=None, rest=0.0,
          spread_deg=None, N=None, start=1, collection=None, name=None):
    """Light waiting behind an opening (a door, a shutter, a curtain): an area light at corridor (s, y, z) aimed at
    the corridor point `toward` (s, y, z), its power `energy` times (rest + (1 - rest)*gate) when `gate` is a driver
    expression (e.g. loops.window: it floods through as the door swings open, periodic in N). It is unseen: no
    camera or glossy rays (a bare emitter over still water read as a white card in the lake, 2026-12-06). Keep it out
    of the camera's and the hero's path (place it high, aimed down through the opening). Returns the light object."""
    from . import loops
    ld = bpy.data.lights.new(name or "spill", "AREA")
    ld.shape, ld.size, ld.size_y = "RECTANGLE", size[0], size[1]
    ld.energy, ld.color = energy, colour
    if spread_deg is not None and hasattr(ld, "spread"):
        ld.spread = math.radians(spread_deg)
    ob = bpy.data.objects.new(ld.name, ld)
    (collection or bpy.context.collection).objects.link(ob)
    p, _ = room.frame(s, y, z)
    t, _ = room.frame(*toward)
    ob.location = p
    ob.rotation_euler = (t - p).to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False
    ob.visible_glossy = False
    if gate is not None:
        if N is None:
            raise ValueError(f"spill {ld.name}: a gate needs the loop length N")
        loops.driver(ld, "energy", None, N, f"{energy:.3f}*({rest:.4f} + {1 - rest:.4f}*{gate})", start=start)
    return ob


def afloat(ob, N, start=1, seed=0, drift=0.25, bob=0.012, tilt=0.05, laps=(1, 2), bob_laps=11):
    """Float `ob` on water: it drifts on its own closed path (up to `drift` m from where it is, `laps` per loop),
    bobs `bob` m and rocks `tilt` radians, all periodic in `N` frames (drivers around its current place). Keep it
    `drift` m from anything it must not cross. Returns ob."""
    from . import loops
    r = random.Random(seed)
    ph = [r.uniform(0.0, 2 * math.pi) for _ in range(5)]
    a, b = laps
    ob.rotation_mode = "XYZ"
    x0, y0, z0 = ob.location
    rx, ry = ob.rotation_euler.x, ob.rotation_euler.y
    loops.driver(ob, "location", 0, N, f"{x0:.4f} + {drift:.3f}*sin(p*{a} + {ph[0]:.3f})", start=start)
    loops.driver(ob, "location", 1, N, f"{y0:.4f} + {drift:.3f}*sin(p*{b} + {ph[1]:.3f})", start=start)
    loops.driver(ob, "location", 2, N, f"{z0:.4f} + {bob:.4f}*sin(p*{bob_laps} + {ph[2]:.3f})", start=start)
    loops.driver(ob, "rotation_euler", 0, N, f"{rx:.4f} + {tilt:.3f}*sin(p*{bob_laps + 2} + {ph[3]:.3f})", start=start)
    loops.driver(ob, "rotation_euler", 1, N, f"{ry:.4f} + {tilt:.3f}*sin(p*{bob_laps - 3} + {ph[4]:.3f})", start=start)
    return ob


def mote_material(name="wk_mote", colour=(0.95, 0.9, 0.8)):
    """Dust: half diffuse, half translucent (bright when a beam is behind it), never emissive."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.remove(N["Principled BSDF"])
    out = N["Material Output"]
    dif, tra, mix = N.new("ShaderNodeBsdfDiffuse"), N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
    dif.inputs["Color"].default_value = tra.inputs["Color"].default_value = (*colour, 1)
    mix.inputs["Fac"].default_value = 0.5
    L.new(dif.outputs[0], mix.inputs[1])
    L.new(tra.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    return m


def dust_motes(room, N, count=2500, s0=None, s1=None, z0=0.3, z1=None, margin=0.3, radius=0.0025, drift=0.35,
               start=1, seed=0, colour=(0.95, 0.9, 0.8), clear=None, collection=None, name="dust"):
    """Dust hanging in a room: `count` specks `radius` m that stay inside s0..s1, z0..z1 and `margin` from the walls
    while each drifts up to `drift` m on its own closed path, periodic in `N` frames from `start` (Geometry Nodes on a point
    cloud, one instanced speck). Lit, never emissive (mote_material): a mote shows only where a beam or a lamp
    catches it. Glowing motes read as snow or stars in the dark (the first cathedral review, 2026-12-06; the
    asset QA emissive_speck). `clear` = (y, z, radius): a tube along the room kept free of dust wherever a mote
    drifts, the camera's path: a speck by the lens renders as a faceted ball (the second cathedral review).
    Returns the point-cloud object (its speck is a hidden child)."""
    rnd = random.Random(seed)
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    z1 = room.height - 0.5 if z1 is None else z1
    half = room.width / 2 - margin - drift                           # the bounds hold wherever a mote drifts
    if half <= 0 or z1 - z0 <= 2 * drift or s1 - s0 <= 2 * drift:
        raise ValueError(f"dust_motes {name}: the room leaves no space for a {drift} m drift")
    me = bpy.data.meshes.new(name)
    pts, tries = [], 0
    while len(pts) < count:
        tries += 1
        if tries > 50 * count:
            raise ValueError(f"dust_motes {name}: the clear tube {clear} leaves no room for {count} motes")
        sy, sz = rnd.uniform(-half, half), rnd.uniform(z0 + drift, z1 - drift)
        if clear and math.hypot(sy - clear[0], sz - clear[1]) < clear[2] + drift:
            continue
        pts.append(tuple(room.frame(rnd.uniform(s0 + drift, s1 - drift), sy, sz)[0]))
    me.vertices.add(count)
    me.vertices.foreach_set("co", [c for p in pts for c in p])
    me.attributes.new("wk_seed", "FLOAT", "POINT").data.foreach_set("value", [rnd.random() for _ in range(count)])
    me.update()
    holder = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(holder)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    speck = _obj(f"{name}_speck", bm, [mote_material(colour=colour)], collection)
    speck.location = room.frame(0.0, 0.0, (z0 + z1) / 2)[0]      # (hidden, inside the room: the bounds stay true)
    speck.hide_render = speck.hide_viewport = True
    speck["wk_fx"] = True
    ng = bpy.data.node_groups.new(f"{name}_drift", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_, l_ = ng.nodes, ng.links
    gi, go = n_.new("NodeGroupInput"), n_.new("NodeGroupOutput")

    def op(kind, a, b):
        m = n_.new("ShaderNodeMath")
        m.operation = kind
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                l_.new(v, m.inputs[i])
        return m.outputs[0]

    st = n_.new("GeometryNodeInputSceneTime")
    t = op("MULTIPLY", op("SUBTRACT", st.outputs["Frame"], float(start)), 2 * math.pi / N)    # one lap per loop
    sd = n_.new("GeometryNodeInputNamedAttribute")
    sd.data_type = "FLOAT"
    sd.inputs["Name"].default_value = "wk_seed"
    off = n_.new("ShaderNodeCombineXYZ")
    for (laps, ph, fn), axis in zip(((1, 6.28, "SINE"), (2, 3.0, "COSINE"), (1, 1.0, "SINE")), "XYZ"):
        arg = op("ADD", op("MULTIPLY", t, float(laps)), op("MULTIPLY", sd.outputs["Attribute"], ph))
        l_.new(op("MULTIPLY", op(fn, arg, None), drift / math.sqrt(3)), off.inputs[axis])   # |offset| <= drift
    sp = n_.new("GeometryNodeSetPosition")
    l_.new(gi.outputs[0], sp.inputs["Geometry"])
    l_.new(off.outputs[0], sp.inputs["Offset"])
    oi = n_.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = speck
    oi.inputs["As Instance"].default_value = True
    oi.transform_space = "ORIGINAL"
    iop = n_.new("GeometryNodeInstanceOnPoints")
    l_.new(sp.outputs[0], iop.inputs["Points"])
    l_.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    l_.new(iop.outputs[0], go.inputs[0])
    holder.modifiers.new("drift", "NODES").node_group = ng
    holder["wk_fx"] = True                                     # an effect, not a thing (clutter)
    return holder


def flame(name, location, height=0.035, temperature=1850.0, strength=6.0, collection=None):
    """A candle flame: a small teardrop (tip up, base at `location`) of warm emissive light, one shared material per
    temperature, casting no shadow. Light it with a `practical` (and loops.waver on its energy). Returns it."""
    h = height
    prof = [(0.0, 0.0), (h * 0.16, h * 0.1), (h * 0.24, h * 0.3), (h * 0.19, h * 0.58), (h * 0.08, h * 0.86),
            (0.0, h)]
    mname = f"wk_flame_{int(temperature)}"
    m = bpy.data.materials.get(mname)
    if m is None:
        m = bpy.data.materials.new(mname)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1)
        b.inputs["Emission Color"].default_value = (*kelvin(temperature), 1)
        b.inputs["Emission Strength"].default_value = strength
        m["wk_hot"] = True                                     # a flame's core is white-hot (asset QA neon_white)
    bm = bmesh.new()
    prims.lathe_bm(bm, prof, segments=10)
    ob = _obj(name, bm, [m], collection)
    ob.location = Vector(location)
    ob.visible_shadow = False
    return ob


def dress(room, items, collection=None, prefix=None, log=print):
    """Place a table of scanned props (polyhaven.place, shared meshes) in the room. items: dicts with "asset", "s",
    "y" (or "wall": "+y"/"-y" with "off", the prop's depth off that wall), optional "z", "face" (corridor direction
    its front turns to; default toward the room's axis for a wall prop), "front" (its front axis, default "-y"),
    "yaw", "scale", "on" (the name of a placed item it stands on: z = that item's top), "expect" (dims for the size
    check), "parts" (the mesh parts to take from a set scan: one can of a pair, the rusted variant). Returns
    {name: object} (a missing scan is skipped and logged)."""
    from . import polyhaven as ph
    out = {}
    for n, it in enumerate(items):
        name = it.get("name") or f"{prefix or room.name}_{it['asset']}{n}"
        kw = {"parts": it["parts"]} if it.get("parts") else {}
        ob = ph.place(it["asset"], collection=collection, scale=it.get("scale", 1.0), name=name,
                      expect=it.get("expect"), log=log, **kw)
        if ob is None:
            continue
        if "wall" in it:
            wy = room.wall_y(it["wall"])
            y = wy - (1 if wy > 0 else -1) * it.get("off", 0.25)
            face = it.get("face") or ("-y" if wy > 0 else "+y")
        else:
            y, face = it.get("y", 0.0), it.get("face")
        z = it.get("z", 0.0)
        if it.get("on") in out:
            bpy.context.view_layer.update()
            base = out[it["on"]]
            objs = [base] + [c for c in base.children_recursive if c.type == "MESH"]
            z = max((o.matrix_world @ Vector(c)).z for o in objs if o.type == "MESH" for c in o.bound_box)
        room.place(ob, it["s"], y, z, face=face, front=it.get("front", "-y"), yaw=it.get("yaw", 0.0))
        out[it.get("name") or name] = ob
    return out


def glow(ob, strength=5.0, N=None, expr=None, start=1, own=False, match=None, temperature=2700.0):
    """Light a model's own emissive materials (scanned lamps ship their glass with an emission texture at strength 0):
    every material of `ob` (and its child meshes) whose Emission Color is textured or a set colour gets `strength`,
    times the loop expression `expr` when given (e.g. loops.flicker). match: also light the materials whose name
    contains one of these words (a scan's "bulb" or "candle" left with no emission: Chandelier_02's bulbs are
    plain white), in an emission of `temperature` K. own=True first gives this object its own copies (object-level
    slots), so one fixture of a shared mesh can flicker alone. Returns the materials lit."""
    from . import loops
    obs = [o for o in [ob] + list(ob.children_recursive) if o.type == "MESH"]
    lit = []
    for o in obs:
        for slot in o.material_slots:
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if b is None:
                continue
            ec = b.inputs["Emission Color"]
            cv = ec.default_value[:3]                         # (Blender's default is white at strength 0: not lit)
            named = bool(match) and any(w.lower() in m.name.lower() for w in match)
            if not named and not ec.is_linked and (max(cv) < 1e-3 or min(cv) > 0.999):
                continue
            if own:
                m = m.copy()
                m.name = f"{ob.name}_{slot.material.name}"
                slot.link = "OBJECT"
                slot.material = m
                b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            if named and not b.inputs["Emission Color"].is_linked:
                b.inputs["Emission Color"].default_value = (*kelvin(temperature), 1)
                b.inputs["Base Color"].default_value = (*kelvin(temperature), 1)   # lit glass, not default grey
                m["wk_hot"] = True                             # a bulb is white-hot (asset QA neon_white)
            b.inputs["Emission Strength"].default_value = strength
            if expr is not None and N:
                loops.driver(m.node_tree, f'nodes["{b.name}"].inputs["Emission Strength"].default_value', None, N,
                             f"{strength:.3f}*{expr}", start)
            lit.append(m)
    return lit


# ------------------------------------------------------------------ gravity off
def lift(objs, N, window, start=1, seed=0, height=(0.3, 1.8), tumble=1.0, bob=0.05, laps=(30, 60), share=1.0,
         out=(0.0, 0.0), direction=(0.0, -1.0, 0.0), ceiling=None, margin=0.35):
    """Surreal levitation, periodic in N: each object (a share of them) rises by a random height while `window`
    (a driver expression of the loop phase p, 0..1, or a callable(obj) -> expression, e.g. delayed by height)
    is up, turns over by up to `tumble` rad and bobs `bob` m at `laps` cycles per loop. Values are relative to the
    object's own (local) transform, so books parented to a shelf float out of it.
    out: a random distance (min, max) each object first slides along `direction` (in its parent's frame: (0, -1, 0)
    is out of the front of a case placed with front "-y") before it rises, so things leave their shelf instead of
    rising through the boards above. ceiling: world height nothing rises above (less `margin`): a high shelf's
    books stop under the ceiling instead of piling into it. Returns the objects driven."""
    from . import loops
    rnd = random.Random(seed)
    if ceiling is not None:
        bpy.context.view_layer.update()
    dvec = Vector(direction).normalized() if any(direction) else Vector()
    drove = []
    for ob in objs:
        if rnd.random() > share:
            continue
        w = window(ob) if callable(window) else window
        hgt = rnd.uniform(*height)
        k = rnd.randint(*laps)
        ph_ = rnd.uniform(0, 6.283)
        d = rnd.uniform(*out)
        if ceiling is not None:
            room = ceiling - margin - ob.matrix_world.translation.z - bob
            hgt = max(0.0, min(hgt, room))
        z0 = ob.location.z
        loops.driver(ob, "location", 2, N, f"{z0:.4f} + ({w})*({hgt:.3f} + {bob:.3f}*sin(p*{k} + {ph_:.3f}))", start)
        if d > 0 and dvec.length:
            for ax in (0, 1):
                if abs(dvec[ax]) > 1e-6:                          # out first: done by half the window
                    loops.driver(ob, "location", ax, N,
                                 f"{ob.location[ax]:.4f} + min(1, 2*({w}))*{d * dvec[ax]:.3f}", start)
        for ax in (0, 1):
            r0 = ob.rotation_euler[ax]
            loops.driver(ob, "rotation_euler", ax, N, f"{r0:.4f} + ({w})*{rnd.uniform(-tumble, tumble):.3f}", start)
        drove.append(ob)
    return drove


def flutter(objs, N, window, start=1, seed=0, radius=(0.4, 1.4), height=(0.6, 2.4), laps=(2, 5), spin=(3, 9)):
    """Loose papers or leaves taken by an eddy, periodic in N: while `window` (expression of p, 0..1, or
    callable(obj)) is up, each object rises by a random height and circles its rest point (radius, laps per loop,
    integer: periodic), spinning `spin` turns per loop; at 0 it lies where it was placed. Returns the objects."""
    from . import loops
    rnd = random.Random(seed)
    for ob in objs:
        w = window(ob) if callable(window) else window
        r, hgt = rnd.uniform(*radius), rnd.uniform(*height)
        k, sp, ph_ = rnd.randint(*laps) * rnd.choice((-1, 1)), rnd.randint(*spin), rnd.uniform(0, 6.283)
        x0, y0, z0 = ob.location
        loops.driver(ob, "location", 0, N, f"{x0:.4f} + ({w})*{r:.3f}*(cos(p*{k} + {ph_:.3f}) - cos({ph_:.3f}))",
                     start)
        loops.driver(ob, "location", 1, N, f"{y0:.4f} + ({w})*{r:.3f}*(sin(p*{k} + {ph_:.3f}) - sin({ph_:.3f}))",
                     start)
        loops.driver(ob, "location", 2, N, f"{z0:.4f} + ({w})*({hgt:.3f} + 0.15*sin(p*{3 * abs(k)} + {ph_:.3f}))",
                     start)
        for ax, a in ((0, 0.8), (1, 0.6), (2, 1.0)):
            r0 = ob.rotation_euler[ax]
            loops.driver(ob, "rotation_euler", ax, N, f"{r0:.4f} + ({w})*{a:.2f}*sin(p*{sp + ax} + {ph_ + ax:.3f})",
                         start)
    return objs


# ------------------------------------------------------------------ rooms whose surfaces are floors (Escher)
def on_surface(room, objs, surface, s, u=0.0, h=0.0, yaw=0.0, turn=0.0, gate=None, N=None, start=1,
               collection=None, name=None):
    """A set piece standing on one of the room's surfaces with its own gravity (a flight up a wall, a landing on
    the ceiling): `objs`, built around the origin with local Z up, become children of a turntable on
    room.surface_matrix(surface, s, u, h), turned `yaw` about that surface's up. With `turn` (radians) and a
    driver expression `gate` (loops.window) it stands turned by turn * (1 - gate) and locks into place as the
    gate opens (periodic in N). On a ring's outer wall (concave: a flat piece's ends sink into it, 3 cm for a
    1.8 m flight, 2026-12-07) the frame stands off the wall by the sag under the pieces' farthest corner from
    the pivot, whatever the turn (tt["wk_lift"]). Returns the turntable empty (its parent is the surface frame)."""
    from . import loops
    col = collection or bpy.context.collection
    name = name or f"{room.name}_{surface}_set"
    lift = 0.0
    if room.radius and surface == "+y":
        bpy.context.view_layer.update()                        # children's matrices (a door's leaf)
        reach = 0.0
        for o in objs:                                         # corners in the set's own frame (built at the origin)
            m = o.matrix_basis if o.parent is None else o.matrix_world
            parts = [o] + [c for c in o.children_recursive if c.type == "MESH"]
            for q in parts:
                mq = m if q is o else m @ (o.matrix_world.inverted() @ q.matrix_world)
                if q.type != "MESH":
                    continue
                for c in q.bound_box:
                    v = mq @ Vector(c)
                    reach = max(reach, math.hypot(v.x, v.y))
        lift = reach * reach / (2 * (room.radius + room.width / 2)) + 0.005
    base = bpy.data.objects.new(f"{name}_frame", None)
    col.objects.link(base)
    base.matrix_world = room.surface_matrix(surface, s, u, h + lift)
    tt = bpy.data.objects.new(name, None)
    col.objects.link(tt)
    tt.parent = base
    tt.rotation_mode = "XYZ"
    tt.rotation_euler = (0.0, 0.0, yaw)
    for o in objs:
        o.parent = tt
        o.matrix_parent_inverse = Matrix()
    tt["wk_surface"] = surface
    tt["wk_lift"] = lift
    if gate and turn:
        if N is None:
            raise ValueError(f"on_surface {name}: a gate needs the loop length N")
        loops.driver(tt, "rotation_euler", 2, N, f"{yaw:.5f} + {turn:.5f}*(1 - {gate})", start=start)
    return tt


def stair(name, steps=8, rise=0.17, going=0.28, width=1.0, landing=1.0, nosing=0.025, waist=0.16, string=0.05,
          rails="both", rail_height=0.9, per_tread=2, mat=None, trim=None, rail_mat=None, collection=None):
    """A real flight with its landing, built at the origin climbing along +X: `steps` risers of `rise` m (the last
    one up to the landing, `landing` m deep, at steps * rise), treads `going` m deep with a `nosing`, a sloped
    soffit `waist` m under the pitch, a closed string (`string` m thick) along each side, and on the `rails`
    sides ("both", "-y", "+y" or "") a balustrade: turned balusters (`per_tread` a tread), newel posts at the
    foot, the landing and its end, a moulded handrail `rail_height` m over the nosings. Origin at the foot of the
    first riser on the centre line, local Z up. Materials: mat (the flight's mass), trim (treads, strings,
    newels), rail_mat (balusters, handrail). ob["wk_stair"] = {top, length, width}."""
    if steps < 2 or rise <= 0 or going <= 0:
        raise ValueError(f"stair {name}: at least 2 steps of positive rise and going")
    if rails not in ("both", "-y", "+y", ""):
        raise ValueError(f"stair {name}: rails is 'both', '-y', '+y' or '', not {rails!r}")
    top = steps * rise
    xl = (steps - 1) * going                                  # the landing's front (the last riser)
    xe = xl + landing
    m = rise / going
    ca = math.cos(math.atan(m))
    zb = top - waist                                          # the landing's underside
    off = waist / ca
    if zb <= 0:
        raise ValueError(f"stair {name}: a {waist} m waist is deeper than the {top:.2f} m flight")
    x1 = (zb - rise + off) / m                                # where the soffit meets the landing's underside
    tail = [(0.0, rise - off)] if rise - off > 0 else [((off - rise) / m, 0.0)]
    out = [(0.0, 0.0)]
    for i in range(steps):
        out += [(i * going, (i + 1) * rise), ((i + 1) * going if i < steps - 1 else xe, (i + 1) * rise)]
    out += [(xe, zb), (x1, zb)] + tail
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    w2 = width / 2
    prims.prism_bm(bm, out, -w2, w2, 0)
    ti = 1 if trim else 0
    ri = (2 if trim else 1) if rail_mat else ti
    th = 0.035
    for i in range(steps - 1):                                # treads, proud of the mass, with their nosing
        z = (i + 1) * rise
        prims.prism_bm(bm, [(i * going - nosing, z - th + 0.012), ((i + 1) * going, z - th + 0.012),
                            ((i + 1) * going, z + 0.012), (i * going - nosing, z + 0.012)], -w2, w2, ti)
    prims.prism_bm(bm, [(xl - nosing, top - th + 0.012), (xe, top - th + 0.012), (xe, top + 0.012),
                        (xl - nosing, top + 0.012)], -w2, w2, ti)
    c = 0.08                                                  # the string stands this far over the nosings

    def z_string(x):
        return (rise + x * m if x < xl else top) + c

    def z_rail(x):
        return (rise + x * m if x < xl else top) + rail_height

    sides = {"both": (-1, 1), "-y": (-1,), "+y": (1,), "": ()}[rails]
    for sg in (-1, 1):
        y0, y1 = sorted((sg * w2, sg * (w2 + string)))
        prims.prism_bm(bm, [(0.0, 0.0), (0.0, z_string(0.0)), (xl, top + c), (xe, top + c), (xe, zb), (x1, zb)]
                       + tail, y0, y1, ti)
    for sg in sides:
        y = sg * (w2 + string / 2)
        xs = [i * going + going * (k + 0.5) / per_tread for i in range(steps - 1) for k in range(per_tread)]
        n_l = max(1, int((landing - 0.2) / (going / per_tread)))
        xs += [xl + 0.1 + (landing - 0.2) * (k + 0.5) / n_l for k in range(n_l)]
        length = rail_height - c - 0.05
        kz = length / BALUSTER[-1][1]
        for x in xs:
            if abs(x - xl) < 0.06:
                continue
            _lathe_into(bm, [(r, zz * kz) for r, zz in BALUSTER], Matrix.Translation((x, y, z_string(x))), mi=ri)
        for x in (0.07, xl, xe - 0.07):                       # newels: the foot, the landing, its end
            z0 = z_string(x) if x != xl else top + c
            kp = (rail_height - c + 0.14) / POST[-1][1]
            _lathe_into(bm, [(r * 0.6, zz * kp) for r, zz in POST], Matrix.Translation((x, y, z0)), segments=16,
                        mi=ti)
        rail = [Vector((0.07, y, z_rail(0.07))), Vector((xl, y, top + rail_height)),
                Vector((xe - 0.07, y, top + rail_height))]
        prims.sweep_bm(bm, prims.section("rail", 1.2), rail, mat_index=ri)
    ob = _obj(name, bm, [x for x in (mat, trim, rail_mat) if x], collection)
    ob["wk_stair"] = {"top": top, "length": xe, "width": width + 2 * string}
    return ob


def doorway(name, width=0.9, height=2.1, jamb=0.1, depth=0.14, casing=0.09, open_deg=65.0, mat=None,
            leaf_mat=None, metal=None, beyond=None, beyond_light=None, sway=None, N=None, start=1, collection=None):
    """A free-standing door (in an Escher room it opens onto the same room): a frame (two jambs and a head,
    `jamb` m thick, `depth` m deep, a bevelled casing round both faces) on the floor, its opening `width` x
    `height` centred on the origin along X, and a panelled leaf (four raised panels a face, a knob each side)
    hung on the -X jamb, open by `open_deg` toward -Y. Returns (frame, leaf): the leaf's origin is its hinge
    (turn rotation_euler.z), parented to the frame. Materials: mat (frame), leaf_mat, metal (knobs).
    beyond: a material filling the opening (a door onto somewhere else: lookdev.sky_portal), a pane casting no
    shadow (frame["wk_beyond"]); beyond_light: {"energy", "colour", "subject", "sides"} area lights in the
    opening shining out of it, unseen (colour: the sky portal's own, else white), the energy shared between
    `sides` ("+", "-": +Y the side away from the open leaf, -Y the leaf's own side, where a light in the opening
    burns the leaf by its hinge; default both): what is beyond lights the room; "subject": the object it is there
    to light (the landing it stands on: sceneqa light_spill weighs the pools it makes against that one, not the
    far wall along its axis).
    sway: (radians, laps, phase): the open leaf stirs as in a draught, open_deg + radians * sin(laps p + phase),
    periodic in `N` frames (needed)."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    w2, d2 = width / 2, depth / 2
    for sx in (-1, 1):
        _box(bm, jamb, depth, height + jamb, (sx * (w2 + jamb / 2), 0.0, (height + jamb) / 2), bevel=0.004)
    _box(bm, width + 2 * jamb, depth, jamb, (0.0, 0.0, height + jamb / 2), bevel=0.004)
    ct = 0.022
    for sy in (-1, 1):                                       # the casing (architrave) round each face
        y = sy * (d2 + ct / 2)
        for sx in (-1, 1):
            _box(bm, casing, ct, height + casing, (sx * (w2 + casing / 2 - 0.01), y, (height + casing) / 2),
                 bevel=0.006)
        _box(bm, width + 2 * casing - 0.02, ct, casing, (0.0, y, height + casing / 2 - 0.01), bevel=0.006)
    frame = _obj(name, bm, [mat] if mat else [], collection)
    lw, lh, lt = width - 0.008, height - 0.012, 0.042
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    _box(bm, lw, lt, lh, (lw / 2, 0.0, lh / 2 + 0.006), bevel=0.003)
    mx, mz = 0.12, 0.14
    pw = (lw - 3 * mx) / 2
    ph_lo, ph_hi = 0.95 * (lh - 3 * mz) * 0.42, 0.95 * (lh - 3 * mz) * 0.58
    for sy in (-1, 1):
        for col_ in (0, 1):
            x = mx + pw / 2 + col_ * (pw + mx)
            for z0, hh in ((mz, ph_lo), (2 * mz + ph_lo, ph_hi)):
                _box(bm, pw, 0.012, hh, (x, sy * (lt / 2 + 0.004), z0 + hh / 2 + 0.006), bevel=0.005)
    ki = 1 if metal else 0
    for sy in (-1, 1):
        tmp_m = Matrix.Translation((lw - 0.07, sy * (lt / 2 + 0.006), 1.0)) @ Matrix.Rotation(
            -sy * math.pi / 2, 4, "X")
        _lathe_into(bm, [(0.018, 0.0), (0.012, 0.02), (0.01, 0.04), (0.028, 0.055), (0.03, 0.07), (0.0, 0.075)],
                    tmp_m, segments=16, mi=ki)
    leaf = _obj(f"{name}_leaf", bm, [m for m in (leaf_mat or mat, metal) if m], collection)
    leaf.parent = frame
    leaf.location = (-w2 + 0.004, 0.0, 0.0)
    leaf.rotation_euler = (0.0, 0.0, -math.radians(open_deg))
    if sway:
        from . import loops
        if N is None:
            raise ValueError(f"doorway {name}: a swaying leaf needs the loop length N")
        amp, laps, ph = sway
        if int(laps) != laps or laps == 0:
            raise ValueError(f"doorway {name}: sway laps {laps} must be a whole number (periodic)")
        if not (0 < math.radians(open_deg) - abs(amp) and math.radians(open_deg) + abs(amp) < math.pi):
            raise ValueError(f"doorway {name}: a {amp} rad sway from {open_deg} deg shuts the leaf or folds it back")
        loops.driver(leaf, "rotation_euler", 2, N, f"{-math.radians(open_deg):.5f} + {amp:.4f}*sin(p*{int(laps)} + "
                     f"{ph:.3f})", start=start)
    if beyond is not None:
        bm = bmesh.new()
        uv = bm.loops.layers.uv.new("UVMap")
        vs = [bm.verts.new(v) for v in ((-w2, 0.0, 0.0), (w2, 0.0, 0.0), (w2, 0.0, height), (-w2, 0.0, height))]
        f = bm.faces.new(vs)
        for lp, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            lp[uv].uv = t
        pane = _obj(f"{name}_beyond", bm, [beyond], collection)
        pane.parent = frame
        pane.visible_shadow = False
        frame["wk_beyond"] = pane.name
    if beyond_light:
        unknown = set(beyond_light) - {"energy", "colour", "subject", "sides"}
        if unknown:
            raise ValueError(f"doorway {name}: unknown beyond_light keys {sorted(unknown)}")
        sides = tuple(beyond_light.get("sides", ("+", "-")))
        if not sides or set(sides) - {"+", "-"} or len(set(sides)) != len(sides):
            raise ValueError(f"doorway {name}: beyond_light sides are '+' and/or '-', not {sides!r}")
        col_ = beyond_light.get("colour") or (beyond.get("wk_sky_colour") if beyond is not None else None) or (1, 1, 1)
        mx_ = max(col_)
        for sy in [1 if sd == "+" else -1 for sd in sides]:
            ld = bpy.data.lights.new(f"{name}_beyond{'+' if sy > 0 else '-'}", "AREA")
            ld.shape, ld.size, ld.size_y = "RECTANGLE", width, height
            ld.energy, ld.color = float(beyond_light["energy"]) / len(sides), tuple(c / mx_ for c in col_)
            lo = bpy.data.objects.new(ld.name, ld)
            (collection or bpy.context.collection).objects.link(lo)
            lo.parent = frame
            lo.location = (0.0, sy * 0.004, height / 2)
            lo.rotation_euler = (sy * math.pi / 2, 0.0, 0.0)        # its -Z (the way it shines) along sy * Y
            lo.visible_camera = False
            lo.visible_glossy = False
            if beyond_light.get("subject"):
                lo["worldkit_card_subject"] = str(beyond_light["subject"])
    return frame, leaf


# ------------------------------------------------------------------ slots in a floor, and what slides out of them
def _hexa(bm, pts, mi):
    """A box from 8 corners: (a0, a1, a2, a3) one end ring, (b0..b3) the other, same winding."""
    vs = [bm.verts.new(p) for p in pts]
    a, b = vs[:4], vs[4:]
    fs = [bm.faces.new(a), bm.faces.new(list(reversed(b)))]
    for i in range(4):
        fs.append(bm.faces.new((a[i], b[i], b[(i + 1) % 4], a[(i + 1) % 4])))
    bmesh.ops.recalc_face_normals(bm, faces=fs)
    for f in fs:
        f.material_index = mi
    return fs


def slotted_deck(room, holes, surface="floor", pit=0.45, kerb=0.035, max_cell=0.6, mat=None, kerb_mat=None,
                 pit_mat=None, glow_mat=None, light=None, collection=None, name=None):
    """A floor (or a ceiling) with rectangular slots: holes [(s, y, ls, ly)] (centre, size along and across), each
    lined `pit` m deep behind the surface (pit_mat) over a bottom (glow_mat: e.g. a warm emission, a furnace
    under the slots), with a metal kerb `kerb` m wide round its rim, 6 mm proud (kerb_mat). The deck is cut on
    a grid through every slot's edges, its cells at most `max_cell` m along a ring so it follows the curve. Use
    it with room.shell(omit=(surface,)). Keep the kerb matte (roughness ~0.7): a polished metal kerb mirrors the
    lit room and reads as a white ring round whatever fills the slot. light: {"energy", "temperature", "depth", "gate", "rest", "N", "start"}: a
    point light in each pit, `depth` m behind the surface (unseen by the camera), leaking out round what fills the
    slot (a glow surface alone, held under its washing-out strength, lights little), its power rest..1 with the
    driver expression `gate`; "at": "centre" (an empty slot) or "corners" (a slot something round fills, a
    column or a piston: a light at each corner, `inset` m from the liner (default 0.04), each a quarter of
    `energy`; a centre light inside the column lights nothing, sceneqa light_buried). Returns the object
    (slots: mat, kerb, pit, glow; ob["wk_slot_lights"])."""
    if surface not in ("floor", "ceiling"):
        raise ValueError(f"slotted_deck: surface is 'floor' or 'ceiling', not {surface!r}")
    H, L, Wh = room.height, room.length, room.width / 2
    sg = 1.0 if surface == "floor" else -1.0                 # the room side of the surface

    def P(s, y, d):                                          # d: behind the surface (into the pit)
        return room.frame(s, y, -d if sg > 0 else H + d)[0]
    for s, y, ls, ly in holes:
        if abs(y) + ly / 2 + kerb > Wh or abs(s) + ls / 2 + kerb > L / 2:
            raise ValueError(f"slotted_deck: the slot at ({s}, {y}) runs past the room")
    rects = [(s - ls / 2, s + ls / 2, y - ly / 2, y + ly / 2) for s, y, ls, ly in holes]
    sc = sorted({-L / 2, L / 2} | {r[0] for r in rects} | {r[1] for r in rects})
    cuts = []
    for a, b in zip(sc[:-1], sc[1:]):
        n = max(1, math.ceil((b - a) / max_cell)) if room.radius else 1
        cuts += [a + (b - a) * i / n for i in range(n)]
    cuts.append(sc[-1])
    yc = sorted({-Wh, Wh} | {r[2] for r in rects} | {r[3] for r in rects})
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    grid = [[bm.verts.new(P(s, y, 0.0)) for y in yc] for s in cuts]
    deck = []
    for i in range(len(cuts) - 1):
        for j in range(len(yc) - 1):
            cs, cy = (cuts[i] + cuts[i + 1]) / 2, (yc[j] + yc[j + 1]) / 2
            if any(r[0] < cs < r[1] and r[2] < cy < r[3] for r in rects):
                continue
            f = bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
            f.normal_update()
            if f.normal.z * sg < 0:
                f.normal_flip()
            deck.append(f)
    prims.box_uv(bm, deck)
    bmesh.ops.delete(bm, geom=[v for row in grid for v in row if not v.link_faces], context="VERTS")
    km, pm, gm = 1, 2, 3
    for s0, s1, y0, y1 in rects:
        k = kerb
        for a, b, c_, d_ in ((s0 - k, s1 + k, y0 - k, y0), (s0 - k, s1 + k, y1, y1 + k),
                             (s0 - k, s0, y0, y1), (s1, s1 + k, y0, y1)):
            ring = [(a, c_), (b, c_), (b, d_), (a, d_)]
            fs = _hexa(bm, [P(u, v, 0.0005) for u, v in ring] + [P(u, v, -0.006) for u, v in ring], km)
            eds = list({e for f in fs for e in f.edges})             # an eased edge, never a razor (asset QA)
            bmesh.ops.bevel(bm, geom=eds, offset=min(0.0015, k / 8), segments=1, affect="EDGES",
                            clamp_overlap=True)
        corners = [(s0, y0), (s1, y0), (s1, y1), (s0, y1)]
        for q in range(4):                                   # the liner, facing into the slot
            (ua, va), (ub, vb) = corners[q], corners[(q + 1) % 4]
            f = bm.faces.new((bm.verts.new(P(ua, va, 0.0)), bm.verts.new(P(ub, vb, 0.0)),
                              bm.verts.new(P(ub, vb, pit)), bm.verts.new(P(ua, va, pit))))
            f.material_index = pm
            f.normal_update()
            mid = P((s0 + s1) / 2, (y0 + y1) / 2, pit / 2)
            if f.normal.dot(mid - f.calc_center_median()) < 0:
                f.normal_flip()
        f = bm.faces.new([bm.verts.new(P(u, v, pit)) for u, v in corners])
        f.material_index = gm
        f.normal_update()
        if f.normal.z * sg < 0:
            f.normal_flip()
    mats = [mat, kerb_mat or mat, pit_mat or mat, glow_mat or pit_mat or mat]
    ob = _obj(name or f"{room.name}_{surface}_deck", bm, [m for m in mats if m] if all(mats) else
              [m for m in mats if m][:1], collection)
    ob["wk_enclosure"] = True
    ob["wk_slots"] = [list(map(float, h)) for h in holes]
    if light:
        from . import loops
        unknown = set(light) - {"energy", "temperature", "depth", "gate", "rest", "N", "start", "radius", "at",
                                "inset"}
        if unknown:
            raise ValueError(f"slotted_deck {ob.name}: unknown light keys {sorted(unknown)}")
        e, depth = float(light.get("energy", 20.0)), float(light.get("depth", min(0.15, pit / 2)))
        if not 0 < depth < pit:
            raise ValueError(f"slotted_deck {ob.name}: a slot light {depth} m deep is outside its {pit} m pit")
        gate, rest = light.get("gate"), float(light.get("rest", 0.3))
        if gate and light.get("N") is None:
            raise ValueError(f"slotted_deck {ob.name}: a gated slot light needs the loop length N")
        at, inset = light.get("at", "centre"), float(light.get("inset", 0.04))
        if at not in ("centre", "corners"):
            raise ValueError(f"slotted_deck {ob.name}: a slot light is 'centre' or 'corners', not {at!r}")
        n = 0
        for s, y, ls, ly in holes:
            if at == "corners":
                if not 0 < inset < min(ls, ly) / 2:
                    raise ValueError(f"slotted_deck {ob.name}: inset {inset} m does not fit a {ls} x {ly} m slot")
                du, dv = ls / 2 - inset, ly / 2 - inset
                spots, e1 = [(s + a * du, y + b * dv) for a in (-1, 1) for b in (-1, 1)], e / 4
                r1 = float(light.get("radius", inset / 2))
            else:
                spots, e1, r1 = [(s, y)], e, float(light.get("radius", min(ls, ly) / 4))
            for u, v in spots:
                ld = bpy.data.lights.new(f"{ob.name}_slot{n}", "POINT")
                ld.energy, ld.color = e1, kelvin(light.get("temperature", 1900.0))
                ld.shadow_soft_size = r1
                lo = bpy.data.objects.new(ld.name, ld)
                (collection or bpy.context.collection).objects.link(lo)
                lo.location = P(u, v, depth)
                lo.visible_camera = False
                lo.parent = ob
                if gate:
                    loops.driver(ld, "energy", None, light["N"], f"{e1:.3f}*({rest:.4f} + {1 - rest:.4f}*{gate})",
                                 start=light.get("start", 1))
                n += 1
        ob["wk_slot_lights"] = n
    return ob


def piston_field(room, spots, unit, N, length, travel=(0.3, 2.4), laps=4, wavelength=7.0, gate=None, rest=0.35,
                 start=1, collection=None, name="pistons"):
    """Columns (any `unit`: its foot at its origin, `length` m long up its local Z) sliding out of slots in the
    floor and the ceiling in a travelling wave, a breathing machine: spots [(s, y, surface, phase)] (surface
    "floor" or "ceiling": hanging). Each shows travel[0] + (travel[1] - travel[0]) * a * (0.5 + 0.5 sin(2 pi
    (s / wavelength - laps t) + phase)) m out of its surface, t = (frame - start) / N: `laps` whole waves a loop
    (periodic), a = rest..1 with the driver expression `gate` (the room's peak). The rest of it is behind the
    surface, in a slotted_deck's pit. Geometry Nodes on a point cloud, one instanced unit (hidden). Returns the
    holder; holder["wk_pistons"] keeps the parameters."""
    from . import loops
    if travel[1] > length:
        raise ValueError(f"piston_field {name}: travel {travel[1]} m is longer than the {length} m unit")
    pts, at_s, flip, yaw, phase = [], [], [], [], []
    for s, y, surface, ph in spots:
        if surface not in ("floor", "ceiling"):
            raise ValueError(f"piston_field {name}: a spot's surface is 'floor' or 'ceiling', not {surface!r}")
        p, yw = room.frame(s, y, 0.0 if surface == "floor" else room.height)
        pts.append(tuple(p))
        at_s.append(float(s))
        flip.append(0.0 if surface == "floor" else 1.0)
        yaw.append(float(yw))
        phase.append(float(ph))
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", [c for p in pts for c in p])
    for an, vals in (("wk_s", at_s), ("wk_flip", flip), ("wk_yaw", yaw), ("wk_phase", phase)):
        me.attributes.new(an, "FLOAT", "POINT").data.foreach_set("value", vals)
    me.update()
    holder = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(holder)
    unit.hide_render = unit.hide_viewport = True
    ng = bpy.data.node_groups.new(f"{name}_tide", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_, l_ = ng.nodes, ng.links
    gi, go = n_.new("NodeGroupInput"), n_.new("NodeGroupOutput")

    def op(kind, a, b=None):
        m = n_.new("ShaderNodeMath")
        m.operation = kind
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                l_.new(v, m.inputs[i])
        return m.outputs[0]

    def attr(nm):
        a = n_.new("GeometryNodeInputNamedAttribute")
        a.data_type = "FLOAT"
        a.inputs["Name"].default_value = nm
        return a.outputs["Attribute"]

    st = n_.new("GeometryNodeInputSceneTime")
    t = op("DIVIDE", op("SUBTRACT", st.outputs["Frame"], float(start)), float(N))
    arg = op("ADD", op("MULTIPLY", op("SUBTRACT", op("DIVIDE", attr("wk_s"), float(wavelength)),
                                      op("MULTIPLY", t, float(laps))), 2 * math.pi), attr("wk_phase"))
    wave = op("ADD", op("MULTIPLY", op("SINE", arg), 0.5), 0.5)
    amp = n_.new("ShaderNodeValue")
    amp.name = amp.label = "wk_piston_amp"
    amp.outputs[0].default_value = 1.0
    if gate:
        loops.driver(amp.outputs[0], "default_value", None, N, f"({rest:.4f} + {1 - rest:.4f}*{gate})", start=start)
    shown = op("ADD", op("MULTIPLY", op("MULTIPLY", wave, amp.outputs[0]), float(travel[1] - travel[0])),
               float(travel[0]))
    dz = op("MULTIPLY", op("SUBTRACT", shown, float(length)), op("SUBTRACT", 1.0, op("MULTIPLY", attr("wk_flip"), 2.0)))
    off = n_.new("ShaderNodeCombineXYZ")
    l_.new(dz, off.inputs["Z"])
    sp = n_.new("GeometryNodeSetPosition")
    l_.new(gi.outputs[0], sp.inputs["Geometry"])
    l_.new(off.outputs[0], sp.inputs["Offset"])
    rot = n_.new("ShaderNodeCombineXYZ")
    l_.new(op("MULTIPLY", attr("wk_flip"), math.pi), rot.inputs["X"])
    l_.new(attr("wk_yaw"), rot.inputs["Z"])
    e2r = n_.new("FunctionNodeEulerToRotation")
    l_.new(rot.outputs[0], e2r.inputs[0])
    oi = n_.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = unit
    oi.inputs["As Instance"].default_value = True
    oi.transform_space = "ORIGINAL"
    iop = n_.new("GeometryNodeInstanceOnPoints")
    l_.new(sp.outputs[0], iop.inputs["Points"])
    l_.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    l_.new(e2r.outputs[0], iop.inputs["Rotation"])
    l_.new(iop.outputs[0], go.inputs[0])
    holder.modifiers.new("tide", "NODES").node_group = ng
    holder["wk_pistons"] = {"length": float(length), "travel": list(map(float, travel)), "laps": int(laps),
                            "wavelength": float(wavelength), "rest": float(rest)}
    holder["wk_enclosure"] = True                            # the camera passes between them
    return holder


def clock_hands(clock, N, turns=None, start=1):
    """Run a scanned clock's hands (polyhaven.place(..., merge=False): one child per part, each on its own pivot):
    `turns` {name fragment: whole clockwise turns per loop of N frames, seen from the front: the side the hands
    are on} (negative: backwards; default an hour hand once
    back, the minute hand 12 times, the second hand 36), about the axis across the clock's face (its thinnest
    measured axis). A hand whose pivot is off the face's centre, or that is already turned, raises (it would
    orbit). Returns {part: hand}."""
    from . import loops
    turns = turns or {"hour": -1, "minute": -12, "second": -36}
    for frag, t in turns.items():
        if int(t) != t:
            raise ValueError(f"clock_hands {clock.name}: {frag} turns {t}: a whole number per loop (periodic)")
    kids = [c for c in clock.children if c.type == "MESH"]
    body = [c for c in kids if not any(f in c.get("wk_part", c.name) for f in turns)]
    if not body:
        raise ValueError(f"clock_hands {clock.name}: no clock body among its parts")
    cs = [Vector(c) for b in body for c in (b.matrix_basis @ Vector(x) for x in b.bound_box)]
    lo = Vector([min(c[i] for c in cs) for i in range(3)])
    hi = Vector([max(c[i] for c in cs) for i in range(3)])
    size = hi - lo
    axis = min(range(3), key=lambda i: size[i])
    mid = (lo + hi) / 2
    out = {}
    for c in kids:
        part = c.get("wk_part", c.name)
        frag = next((f for f in turns if f in part), None)
        if frag is None:
            continue
        off = [abs(c.location[i] - mid[i]) for i in range(3) if i != axis]
        if max(off) > 0.1 * max(size):
            raise ValueError(f"clock_hands {clock.name}: {part}'s pivot is {max(off):.3f} m off the face's centre")
        if any(abs(a) > 1e-3 for i, a in enumerate(c.rotation_euler) if i != axis):
            raise ValueError(f"clock_hands {clock.name}: {part} is already turned off the face's axis")
        r0 = c.rotation_euler[axis]
        front = sum((c.matrix_basis @ Vector(x))[axis] for x in c.bound_box) / 8 - mid[axis]
        sg = 1.0 if front >= 0 else -1.0                        # the hands lie in front of the face
        # clockwise seen from the front is a negative turn about the front's direction
        loops.driver(c, "rotation_euler", axis, N, f"{r0:.5f} - {sg * int(turns[frag]):.1f}*p", start=start)
        out[part] = c
    missing = [f for f in turns if not any(f in p for p in out)]
    if missing:
        raise ValueError(f"clock_hands {clock.name}: no hand for {missing}")
    return out
