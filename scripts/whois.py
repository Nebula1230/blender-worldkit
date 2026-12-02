"""What is in this part of the frame? Lists the objects (instances included) whose screen bounds overlap a box,
from a built scene, without rendering: the first step to trace any bug seen in a frame back to its object and code.

    blender -b OUT/<shot>/scene.blend --python scripts/whois.py -- FRAME X0 X1 Y0 Y1 [FRAME X0 X1 Y0 Y1 ...]
        [--top 40] [--min-area 0.0] [--kind MESH,CURVE,...]

X, Y in 0..1 of the frame, Y measured from the BOTTOM (as in Blender's camera view). Per object: screen area of
its bounds, instance count, distance to the camera, dimensions, screen box, name <- instancer, materials, and its
class (worldkit.passes.class_of) when the engine is importable.
"""
import os
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from worldkit import passes as _passes
except Exception:                                    # noqa: BLE001
    _passes = None

GEOM = ("MESH", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "CURVES", "POINTCLOUD")


def boxes(argv):
    out, i = [], 0
    while i + 4 < len(argv) + 0 and not argv[i].startswith("--"):
        out.append((int(argv[i]), tuple(float(v) for v in argv[i + 1:i + 5])))
        i += 5
    return out


def opt(argv, name, default):
    return argv[argv.index(name) + 1] if name in argv else default


def scan(frame, box, top=40, min_area=0.0, kinds=GEOM):
    sc = bpy.context.scene
    cam = sc.camera
    sc.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    hits = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in kinds:
            continue
        M = inst.matrix_world
        pts = [world_to_camera_view(sc, cam, M @ Vector(c)) for c in ob.bound_box]
        front = [p for p in pts if p.z > 0]
        if not front:
            continue
        bx0, bx1 = max(0.0, min(p.x for p in front)), min(1.0, max(p.x for p in front))
        by0, by1 = max(0.0, min(p.y for p in front)), min(1.0, max(p.y for p in front))
        if bx1 <= bx0 or by1 <= by0 or bx1 < box[0] or bx0 > box[1] or by1 < box[2] or by0 > box[3]:
            continue
        orig = ob.original
        parent = inst.parent.original if inst.is_instance and inst.parent else None
        key = (orig.name, parent.name if parent else "")
        area = (bx1 - bx0) * (by1 - by0)
        h = hits.get(key)
        if h is None:
            mats = ",".join(sorted({s.material.name for s in orig.material_slots if s.material}))[:80]
            cls = ""
            if _passes is not None:
                try:
                    cls = _passes.class_of(parent or orig)
                except Exception:                    # noqa: BLE001
                    cls = ""
            hits[key] = h = dict(n=0, area=0.0, d=(M.translation - cam.matrix_world.translation).length,
                                 bb=(bx0, bx1, by0, by1), mats=mats, cls=cls,
                                 dims=tuple(round(v, 2) for v in orig.dimensions))
        h["n"] += 1
        h["area"] = max(h["area"], area)
    rows = sorted(((k, v) for k, v in hits.items() if v["area"] >= min_area), key=lambda kv: -kv[1]["area"])
    print(f"== frame {frame} box x {box[0]:.2f}-{box[1]:.2f} y {box[2]:.2f}-{box[3]:.2f}: {len(hits)} objects")
    for (name, parent), v in rows[:top]:
        bb = v["bb"]
        print(f"  {v['area']:6.3f} x{v['n']:<4} d={v['d']:7.1f} dims={v['dims']} screen=({bb[0]:.2f}-{bb[1]:.2f}, "
              f"{bb[2]:.2f}-{bb[3]:.2f}) {v['cls'] or '-':9} {name}{(' <- ' + parent) if parent else ''} [{v['mats']}]")
    return rows


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit(__doc__)
    kinds = tuple(opt(argv, "--kind", ",".join(GEOM)).split(","))
    for f, b in boxes(argv):
        scan(f, b, int(opt(argv, "--top", 40)), float(opt(argv, "--min-area", 0.0)), kinds)
