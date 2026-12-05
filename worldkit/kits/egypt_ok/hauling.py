"""The hauling sledge: two squared timber runners with upswept, capped prows, squared crossbeams lashed on
top, the block roped down over its real bounds. One design for every shot (close-ups and crowds alike).

    root = sledge("s1", (x, y, 0), facing=0.0, block_size=(1.3, 1.0, 0.85), block_mat=M_tura())
    root["front"]                       # local point where the hauling ropes attach (faces +Y)
    lash(root, block)                   # after swapping the cargo for another block: refit the ropes to it

Every part is a closed solid (no open tube ends: seen end-on an open tube reads as a drainpipe), in timber and
fibre-rope materials (materials.timber, materials.rope_fibre). After the sledges of the Lisht and Dahshur finds
and the Djehutihotep hauling scene: no rollers under a sledge on wetted ground. The load sits at z = DECK
(0.26 m) on the crossbeams.
"""
import math

import bmesh
import bpy
from mathutils import Vector

from ._base import link
from .materials import rope_fibre, timber
from .proplib import _obj
from .stone import block_obj
from worldkit.modeling import tag as _tag_asset  # noqa: E402  (asset stage: live deepening)

RUNNER_W, RUNNER_H = 0.16, 0.16                   # squared runner section (m)
BEAM_W, BEAM_H = 0.13, 0.10                       # crossbeams
DECK = RUNNER_H + BEAM_H                          # the load's underside
GAUGE = 0.42                                      # runner centre lines at +-GAUGE
ROPE_R = 0.022


def _prism(bm, pts, half_w, h, taper=None):
    """A closed squared beam along `pts` (x, y, z of its underside), width 2*half_w, height h, ends capped."""
    pts = [Vector(p) for p in pts]
    rings = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        side = t.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-4 else Vector((1, 0, 0))
        up = side.cross(t).normalized()
        k = taper(i / (len(pts) - 1)) if taper else 1.0
        rings.append([bm.verts.new(p + side * sx * half_w * k + up * sz * h * k) for sx, sz in ((-1, 0), (1, 0), (1, 1), (-1, 1))])
    for ra, rb in zip(rings[:-1], rings[1:]):
        for q in range(4):
            bm.faces.new((ra[q], ra[(q + 1) % 4], rb[(q + 1) % 4], rb[q]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))


def _round_corners(pts, r, min_turn_deg=25.0, steps=4):
    """The polyline with every turn sharper than min_turn_deg replaced by an arc of radius ~r (clamped to half of
    each neighbouring segment): a rope bends, it does not fold."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        d0, d1 = (p1 - p0), (p2 - p1)
        if d0.length < 1e-6 or d1.length < 1e-6:
            continue
        turn = d0.angle(d1)
        if math.degrees(turn) < min_turn_deg:
            out.append(p1)
            continue
        cut = min(r * math.tan(turn / 2), d0.length * 0.45, d1.length * 0.45)
        a, b = p1 - d0.normalized() * cut, p1 + d1.normalized() * cut
        for k in range(steps + 1):                       # quadratic Bezier a -> p1 -> b (tangent at both ends)
            u = k / steps
            out.append(a * (1 - u) ** 2 + p1 * 2 * u * (1 - u) + b * u * u)
    out.append(pts[-1])
    return out


def _rope_bm(bm, pts, r=ROPE_R, sides=6):
    """A rope tube along pts, both ends capped: corners rounded, ring frames carried along the rope (parallel
    transport) so the tube never twists or folds where the path turns vertical (the asset stage found the old
    sledge lashing folded at every corner: 33 % of its length razor-sharp creases)."""
    pts = _round_corners([Vector(p) for p in pts], r * 2.5)
    rings = []
    a = None
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        if a is None:
            a = t.cross(Vector((0, 0, 1)))
            if a.length < 1e-4:
                a = t.cross(Vector((1, 0, 0)))
        else:
            a = a - t * a.dot(t)                          # the previous frame, turned onto this ring's plane
            if a.length < 1e-6:
                a = t.cross(Vector((0, 0, 1))) if t.cross(Vector((0, 0, 1))).length > 1e-4 else t.cross(Vector((1, 0, 0)))
        a.normalize()
        b = t.cross(a)
        rings.append([bm.verts.new(p + (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r)
                      for k in range(sides)])
    for ra, rb in zip(rings[:-1], rings[1:]):
        for k in range(sides):
            bm.faces.new((ra[k], ra[(k + 1) % sides], rb[(k + 1) % sides], rb[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _local_bounds(root, block):
    """The block's bounds in the sledge's local frame (x0, x1, y0, y1, z0, z1)."""
    M = root.matrix_world.inverted() @ block.matrix_world
    cs = [M @ Vector(c) for c in block.bound_box]
    return (min(c.x for c in cs), max(c.x for c in cs), min(c.y for c in cs), max(c.y for c in cs),
            min(c.z for c in cs), max(c.z for c in cs))


def lash(root, block=None, size=None):
    """(Re)build the ropes that hold the load: two lashings, each from one runner up the block's side, over its
    top edges (rounded, a few cm proud of the stone, so dressed or chiselled faces never poke through) and down
    to the other runner, tied off with a hanging tail. Measured from `block` (a mesh parented to the sledge,
    e.g. after a cargo swap) or from `size` (bx, by, bz) sitting on the deck."""
    old = bpy.data.objects.get(root.name + "_ropes")
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    if block is not None:
        bpy.context.view_layer.update()
        x0, x1, y0, y1, z0, z1 = _local_bounds(root, block)
    else:
        bx, by, bz = size
        x0, x1, y0, y1, z0, z1 = -bx / 2, bx / 2, -by / 2, by / 2, DECK, DECK + bz
    off = 0.04 + ROPE_R
    bm = bmesh.new()
    for f in (0.27, 0.73):
        yy = y0 + (y1 - y0) * f
        xl, xr, zt = x0 - off, x1 + off, z1 + off
        c = 0.07                                   # the rope rounds the top edges
        pts = [(-GAUGE, yy, DECK - BEAM_H * 0.5), (xl, yy, DECK + 0.03), (xl, yy, zt - c)]
        pts += [(xl + c * (1 - math.cos(a)), yy, zt - c + c * math.sin(a)) for a in (0.5, 1.0, 1.4)]
        pts += [(0.5 * (xl + xr), yy, zt + 0.004)]
        pts += [(xr - c * (1 - math.cos(a)), yy, zt - c + c * math.sin(a)) for a in (1.4, 1.0, 0.5)]
        pts += [(xr, yy, zt - c), (xr, yy, DECK + 0.03), (GAUGE, yy, DECK - BEAM_H * 0.5)]
        _rope_bm(bm, pts)
        for s in (-1, 1):                          # tie-offs: a short tail hanging beside the runner
            _rope_bm(bm, [(s * GAUGE, yy, DECK - BEAM_H * 0.5), (s * (GAUGE + RUNNER_W * 0.5 + 0.04), yy + 0.03, RUNNER_H * 0.6),
                          (s * (GAUGE + RUNNER_W * 0.5 + 0.06), yy + 0.05, 0.05)], ROPE_R * 0.8)
    rp = link(_obj(root.name + "_ropes", bm, rope_fibre(), True))
    rp.parent = root
    return rp


def sledge(name, loc, facing=0.0, block_size=(1.3, 1.0, 0.85), block_mat=None):
    """Two squared runners with upswept, capped prows, squared crossbeams lashed on top, the block roped down.
    Faces +Y. root["front"]: where the hauling ropes attach; root["wk_sledge"]: length, deck height, gauge."""
    root = bpy.data.objects.new(name, None)
    link(root)
    wood, rope_m = timber(), rope_fibre()
    L = block_size[1] + 1.2
    for s in (-1, 1):
        bm = bmesh.new()
        pts = []
        for i in range(15):
            y = -L / 2 + L * i / 14
            u = max(0.0, (y - (L / 2 - 0.5)) / 0.5)
            pts.append((s * GAUGE, y, 0.40 * u * u))
        _prism(bm, pts, RUNNER_W / 2, RUNNER_H, taper=lambda u: 1.0 - 0.35 * max(0.0, (u - 0.75) / 0.25))
        o = link(_obj(name + f"_runner{s}", bm, wood))
        o.parent = root
    bm = bmesh.new()
    n_beams = 4 if L < 2.6 else 5
    beams_y = [-L / 2 + 0.25 + i * (L - 0.85) / (n_beams - 1) for i in range(n_beams)]
    for y in beams_y:                              # crossbeams on the runners, overhanging a little
        _prism(bm, [(-GAUGE - 0.13, y, RUNNER_H), (GAUGE + 0.13, y, RUNNER_H)], BEAM_W / 2, BEAM_H)
    cb = link(_obj(name + "_bars", bm, wood))
    cb.parent = root
    bm = bmesh.new()                               # tight wraps where each beam crosses a runner
    hx = RUNNER_W / 2 + ROPE_R * 0.7
    for y in beams_y:
        for s in (-1, 1):
            for k in range(3):
                dy = (k - 1) * 0.034
                z0, z1 = 0.025, DECK + ROPE_R * 0.7
                loop = [(s * GAUGE - hx, y + dy, z0), (s * GAUGE - hx, y + dy, z1), (s * GAUGE + hx, y + dy + 0.008, z1),
                        (s * GAUGE + hx, y + dy + 0.008, z0), (s * GAUGE - hx * 0.6, y + dy + 0.016, z0 - 0.004)]
                _rope_bm(bm, loop, ROPE_R * 0.7, 8)        # 8 sides: 5 read as a faceted bar up close (asset QA)
    la = link(_obj(name + "_lash", bm, rope_m, True))
    la.parent = root
    bx, by, bz = block_size
    blk = block_obj("Cube_" + name, -bx / 2, bx / 2, -by / 2, by / 2, DECK, DECK + bz, block_mat)
    blk.parent = root
    root.location = loc
    root.rotation_euler = (0, 0, facing)
    lash(root, size=block_size)
    root["front"] = [0, L / 2, 0.35]
    root["wk_sledge"] = dict(L=L, deck=DECK, gauge=GAUGE)
    return _tag_asset(root, "egypt_ok.sledge")
