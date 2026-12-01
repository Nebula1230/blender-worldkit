"""The hauling sledge: two rounded runners with upswept prows, lashed crossbars, a block roped down.

    root = sledge("s1", (x, y, 0), facing=0.0, block_size=(1.3, 1.0, 0.85), block_mat=M_tura())
    root["front"]                       # local point where the hauling ropes attach (faces +Y)
"""
import math

import bmesh
import bpy

from ._base import link, mat_basic
from .materials import M_bark, M_wood
from .proplib import _obj, _tube_bm
from .stone import block_obj


def sledge(name, loc, facing=0.0, block_size=(1.3, 1.0, 0.85), block_mat=None):
    """Two rounded runners with upswept prows, lashed crossbars, the block roped down. Faces +Y."""
    root = bpy.data.objects.new(name, None)
    link(root)
    bark, wood = M_bark(), M_wood()
    L = block_size[1] + 1.2
    rope_m = bpy.data.materials.get("rope") or mat_basic("rope", (0.45, 0.36, 0.22), 0.9)
    for s in (-1, 1):
        bm = bmesh.new()
        pts = []
        for i in range(13):
            y = -L / 2 + L * i / 12
            lift = max(0.0, (y - (L / 2 - 0.45)) / 0.45) ** 2 * 0.32
            pts.append((s * 0.42, y, 0.09 + lift))
        _tube_bm(bm, pts, 0.09, 8)
        o = link(_obj(name + f"_runner{s}", bm, wood, True))
        o.parent = root
    bm = bmesh.new()
    for i in range(5):
        y = -L / 2 + 0.3 + i * (L - 0.6) / 4
        _tube_bm(bm, [(-0.58, y, 0.21), (0.58, y, 0.21)], 0.055, 8)
    cb = link(_obj(name + "_bars", bm, bark, True))
    cb.parent = root
    bm = bmesh.new()                                            # lashings where bars cross the runners
    for i in range(5):
        y = -L / 2 + 0.3 + i * (L - 0.6) / 4
        for s in (-1, 1):
            ring = [(s * 0.42 + 0.13 * math.cos(a), y + 0.02 * math.sin(3 * a), 0.16 + 0.11 * math.sin(a))
                    for a in [k * 2 * math.pi / 12 for k in range(13)]]
            _tube_bm(bm, ring, 0.013, 5)
    la = link(_obj(name + "_lash", bm, rope_m, True))
    la.parent = root
    bx, by, bz = block_size
    blk = block_obj("Cube_" + name, -bx / 2, bx / 2, -by / 2, by / 2, 0.26, 0.26 + bz, block_mat)
    blk.parent = root
    bm = bmesh.new()                                            # two ropes over the block, tied to the runners
    for yy in (-by * 0.28, by * 0.28):
        _tube_bm(bm, [(-0.42, yy, 0.22), (-bx / 2 - 0.03, yy, 0.3), (-bx / 2 - 0.03, yy, 0.26 + bz),
                      (-bx / 2 + 0.05, yy, 0.29 + bz), (bx / 2 - 0.05, yy, 0.29 + bz), (bx / 2 + 0.03, yy, 0.26 + bz),
                      (bx / 2 + 0.03, yy, 0.3), (0.42, yy, 0.22)], 0.016, 6)
    rp = link(_obj(name + "_ropes", bm, rope_m, True))
    rp.parent = root
    root.location = loc
    root.rotation_euler = (0, 0, facing)
    root["front"] = [0, L / 2, 0.35]
    return root
