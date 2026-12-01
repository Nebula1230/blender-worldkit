"""Scene fingerprints: compare two builds of the same shot without rendering (refactors, upgrades).

    WORLDKIT_FINGERPRINT=1 blender -b --python worldkit/render.py -- build SCENE OUT QUALITY ...   -> OUT/fingerprint.json
    python3 -m worldkit.fingerprint OLD.json NEW.json          # prints the differences, exit 1 if any

A fingerprint holds: object counts by type, faces of meshes (evaluated, instances counted once), the
instancer collections and their sizes, material names, the camera every 10 frames (location, target, lens),
the frame range, and a hash of the screen tracks. Names that carry a numeric suffix (".001") are folded.
"""
import hashlib
import json
import re
import sys

_SUFFIX = re.compile(r"\.\d{3}$")


def _fold(name):
    return _SUFFIX.sub("", name)


def take(scene, step=10):
    import bpy
    from collections import Counter
    types = Counter(o.type for o in scene.objects)
    faces = sum(len(o.data.polygons) for o in scene.objects if o.type == "MESH" and o.data)
    mats = sorted({_fold(m.name) for m in bpy.data.materials if m.users})
    cols = {_fold(c.name): len(c.all_objects) for c in bpy.data.collections if c.users}
    cam = {}
    if scene.camera is not None:
        from mathutils import Vector
        from . import track
        for f in range(scene.frame_start, scene.frame_end + 1, step):
            m, lens = track.camera_at(scene.camera, f)
            fwd = m.to_3x3() @ Vector((0, 0, -1))
            cam[str(f)] = [round(v, 4) for v in (*m.translation, *fwd, lens)]
    tracks = scene.get("worldkit_tracks", "")
    return {"types": dict(sorted(types.items())), "objects": len(scene.objects), "mesh_faces": faces,
            "materials": mats, "collections": dict(sorted(cols.items())), "camera": cam,
            "frames": [scene.frame_start, scene.frame_end, scene.frame_step],
            "tracks_sha": hashlib.sha1(tracks.encode()).hexdigest() if tracks else None}


def write(out_dir, scene):
    import os
    p = os.path.join(out_dir, "fingerprint.json")
    with open(p, "w") as fh:
        json.dump(take(scene), fh, indent=1)
    return p


def diff(a, b, cam_tol=1e-3):
    out = []
    for k in ("objects", "mesh_faces", "frames", "tracks_sha"):
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k)} -> {b.get(k)}")
    for k in sorted(set(a["types"]) | set(b["types"])):
        if a["types"].get(k) != b["types"].get(k):
            out.append(f"type {k}: {a['types'].get(k)} -> {b['types'].get(k)}")
    ma, mb = set(a["materials"]), set(b["materials"])
    if ma != mb:
        out.append(f"materials only before: {sorted(ma - mb)[:12]}; only after: {sorted(mb - ma)[:12]}")
    for k in sorted(set(a["collections"]) | set(b["collections"])):
        if a["collections"].get(k) != b["collections"].get(k):
            out.append(f"collection {k}: {a['collections'].get(k)} -> {b['collections'].get(k)}")
    for f in sorted(set(a["camera"]) | set(b["camera"]), key=int):
        va, vb = a["camera"].get(f), b["camera"].get(f)
        if va is None or vb is None or max(abs(x - y) for x, y in zip(va, vb)) > cam_tol:
            out.append(f"camera @{f}: {va} -> {vb}")
            break
    return out


if __name__ == "__main__":
    A, B = (json.load(open(p)) for p in sys.argv[1:3])
    d = diff(A, B)
    print("\n".join(d) if d else "identical")
    sys.exit(1 if d else 0)
