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
    def shell(self, mats, steps=24, collection=None, ends=""):
        """Floor, ceiling and both walls (mats: floor, wall, ceiling), faces toward the inside; tagged wk_enclosure
        (the camera travels inside it). ends: "-", "+" or "-+" closes those ends of the room with a wall."""
        bm = bmesh.new()
        n = steps if self.radius else 1
        L, Wh, H = self.length, self.width / 2, self.height

        def row(y, z):
            return [bm.verts.new(self.frame(-L / 2 + L * i / n, y, z)[0]) for i in range(n + 1)]
        fi, fo, ci, co = row(-Wh, 0.0), row(Wh, 0.0), row(-Wh, H), row(Wh, H)
        for i in range(n):
            for quad, mi in (((fi[i], fo[i], fo[i + 1], fi[i + 1]), 0), ((ci[i], ci[i + 1], co[i + 1], co[i]), 2),
                             ((fi[i], fi[i + 1], ci[i + 1], ci[i]), 1), ((fo[i], co[i], co[i + 1], fo[i + 1]), 1)):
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

    def air(self, inset=0.02, collection=None, steps=24):
        """A closed mesh filling the room (for volumes.haze_mesh), `inset` inside the shell."""
        bm = bmesh.new()
        n = steps if self.radius else 1
        L, Wh, H = self.length - 2 * inset, self.width / 2 - inset, self.height - inset
        rows = [[bm.verts.new(self.frame(-L / 2 + L * i / n, y, z)[0]) for i in range(n + 1)]
                for y, z in ((-Wh, inset), (Wh, inset), (Wh, H), (-Wh, H))]
        for i in range(n):
            for j in range(4):
                a, b = rows[j], rows[(j + 1) % 4]
                bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
        bm.faces.new([r[0] for r in rows])
        bm.faces.new([r[-1] for r in reversed(rows)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return _obj(f"{self.name}_air", bm, [], collection)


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
    n0 = len(bm.verts)
    prims.lathe_bm(bm, profile, segments, mi)
    bm.verts.ensure_lookup_table()
    bmesh.ops.transform(bm, matrix=matrix, verts=bm.verts[n0:])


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


def coffered_ceiling(room, every=1.5, along=(-1.1, 0.0, 1.1), depth=0.22, width=0.24, mat=None, collection=None):
    """Beams across the room every `every` m and along it at offsets `along`, `depth` below the ceiling: coffers."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    H, Wh = room.height, room.width / 2
    prof = [(-width / 2, -depth), (width / 2, -depth), (width / 2, 0.0), (-width / 2, 0.0)]
    n = max(1, int(room.length / every))
    for i in range(n + 1):
        s = -room.length / 2 + room.length * i / n
        a, _ = room.frame(s, -Wh, H)
        b, _ = room.frame(s, Wh, H)
        prims.sweep_bm(bm, prof, [a, b], up=(0, 0, 1))
    for y in along:
        prims.sweep_bm(bm, [(u * 0.8, v * 0.8) for u, v in prof], room.line(y, H))
    return _obj(f"{room.name}_coffers", bm, [mat] if mat else [], collection)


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


# ------------------------------------------------------------------ light
def practical(ob, energy=60.0, temperature=2700.0, radius=0.06, part=None, offset=(0.0, 0.0, 0.0), name=None):
    """A point light inside a practical (a lamp, a chandelier, a candle): at the centre of `ob`'s bounds (or of its
    child / its mesh part named like `part`), parented so it follows the object. Returns the light object."""
    target = ob
    if part:
        target = next((c for c in [ob] + list(ob.children_recursive) if part in c.name), ob)
    bpy.context.view_layer.update()
    cs = [target.matrix_world @ Vector(c) for c in target.bound_box]
    centre = sum(cs, Vector()) / 8 + Vector(offset)
    ld = bpy.data.lights.new(name or f"{ob.name}_light", "POINT")
    ld.energy, ld.shadow_soft_size, ld.color = energy, radius, kelvin(temperature)
    lo = bpy.data.objects.new(ld.name, ld)
    (ob.users_collection[0] if ob.users_collection else bpy.context.collection).objects.link(lo)
    lo.location = centre
    lo.parent = ob
    lo.matrix_parent_inverse = ob.matrix_world.inverted()
    return lo


def dress(room, items, collection=None, prefix=None, log=print):
    """Place a table of scanned props (polyhaven.place, shared meshes) in the room. items: dicts with "asset", "s",
    "y" (or "wall": "+y"/"-y" with "off", the prop's depth off that wall), optional "z", "face" (corridor direction
    its front turns to; default toward the room's axis for a wall prop), "front" (its front axis, default "-y"),
    "yaw", "scale", "on" (the name of a placed item it stands on: z = that item's top), "expect" (dims for the size
    check). Returns {name: object} (a missing scan is skipped and logged)."""
    from . import polyhaven as ph
    out = {}
    for n, it in enumerate(items):
        name = it.get("name") or f"{prefix or room.name}_{it['asset']}{n}"
        ob = ph.place(it["asset"], collection=collection, scale=it.get("scale", 1.0), name=name,
                      expect=it.get("expect"), log=log)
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


def glow(ob, strength=5.0, N=None, expr=None, start=1, own=False):
    """Light a model's own emissive materials (scanned lamps ship their glass with an emission texture at strength 0):
    every material of `ob` (and its child meshes) whose Emission Color is textured or a set colour gets `strength`,
    times the loop expression `expr` when given (e.g. loops.flicker). own=True first gives this object its own
    copies (object-level slots), so one fixture of a shared mesh can flicker alone. Returns the materials lit."""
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
            if not ec.is_linked and (max(cv) < 1e-3 or min(cv) > 0.999):
                continue
            if own:
                m = m.copy()
                m.name = f"{ob.name}_{slot.material.name}"
                slot.link = "OBJECT"
                slot.material = m
                b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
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
