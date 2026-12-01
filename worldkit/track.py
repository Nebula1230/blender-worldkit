"""Screen tracks: where an object (or a fixed point) appears in the frame, for every frame of the shot, so the
post-production overlay can draw a ring, a label or an arrow that sticks to it.

    from worldkit import track
    track.add(scene, "hero", obj)                 # follows the object (its parents, its animation)
    track.add(scene, "spot", (17.0, 5.0, 125.0))  # a fixed world point
    # render.build writes OUT/tracks.json:
    #   {"fps": 30, "res": [1080, 1920], "tracks": {"hero": {"radius_m": 0.9, "frames": {"120": [x, y, depth, r_px, in_view], ...}}}}
    #   x, y in 0..1 from the top-left corner of the frame (CSS convention), depth in metres, r_px = the
    #   object's bounding-sphere radius in pixels.

No frame_set: every frame is computed from the F-curves (location / rotation / scale, parents, NLA-free
animation) and the camera's Track To target, so a heavy scene costs milliseconds, not minutes. Constraints
other than the camera's Track To and drivers are ignored (keep tracked things simple: keyed objects and
their keyed parents); camera shake addons move the image a few pixels at most.
"""
import json
import os

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


def fcurves(idb):
    """The F-curves animating `idb` (an object, its data, a node tree), or None. Blender 4.4+ actions have slots:
    keying an object's data after the object puts both in one action, and the legacy `action.fcurves` only sees
    the first slot, so the camera's lens (data slot) was missed; read the channelbag of idb's own slot."""
    ad = getattr(idb, "animation_data", None)
    if not ad or not ad.action:
        return None
    slot = getattr(ad, "action_slot", None)
    if slot is not None:
        try:
            from bpy_extras import anim_utils
            cb = anim_utils.action_get_channelbag_for_slot(ad.action, slot)
            if cb is not None:
                return cb.fcurves
        except (ImportError, AttributeError):
            pass
    return ad.action.fcurves


def _fc(ob, path, i, frame, default):
    fcs = fcurves(ob)
    if fcs is not None:
        fc = fcs.find(path, index=i)
        if fc is not None:
            return fc.evaluate(frame)
    return default


def _local(ob, frame):
    loc = Vector([_fc(ob, "location", i, frame, ob.location[i]) for i in range(3)])
    sca = Vector([_fc(ob, "scale", i, frame, ob.scale[i]) for i in range(3)])
    if ob.rotation_mode == "QUATERNION":
        rot = Quaternion([_fc(ob, "rotation_quaternion", i, frame, ob.rotation_quaternion[i]) for i in range(4)]).to_matrix()
    else:
        rot = Euler([_fc(ob, "rotation_euler", i, frame, ob.rotation_euler[i]) for i in range(3)], ob.rotation_mode).to_matrix()
    return Matrix.LocRotScale(loc, rot, sca)


def matrix_at(ob, frame):
    """World matrix of `ob` at `frame` from its F-curves and its parents' (constraints ignored)."""
    m = _local(ob, frame)
    if ob.parent is not None:
        m = matrix_at(ob.parent, frame) @ ob.matrix_parent_inverse @ m
    return m


def camera_at(cam, frame):
    """Camera world matrix at `frame`, honouring a Track To constraint (track -Z, up Y), and its lens."""
    m = matrix_at(cam, frame)
    for c in cam.constraints:
        if c.type in ("TRACK_TO", "DAMPED_TRACK") and c.target is not None and not c.mute:
            eye = m.translation
            tgt = matrix_at(c.target, frame).translation
            q = (tgt - eye).to_track_quat("-Z", "Y")
            m = Matrix.LocRotScale(eye, q, Vector((1, 1, 1)))
            break
    lens = cam.data.lens
    fcs = fcurves(cam.data)
    if fcs is not None:
        fc = fcs.find("lens")
        if fc is not None:
            lens = fc.evaluate(frame)
    return m, lens


def project(scene, cam, frame, world):
    """(x, y, depth, metres_per_px_at_unit_depth) of a world point, x/y in 0..1 from the top-left."""
    m, lens = camera_at(cam, frame)
    p = m.inverted() @ Vector(world)
    depth = -p.z
    r = scene.render
    w, h = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
    d = cam.data
    fit = d.sensor_fit if d.sensor_fit != "AUTO" else ("HORIZONTAL" if w >= h else "VERTICAL")
    sensor = d.sensor_height if fit == "VERTICAL" else d.sensor_width
    span_px = h if fit == "VERTICAL" else w
    f_px = lens / sensor * span_px                      # focal length in pixels
    if depth <= 1e-6:
        return None
    x = 0.5 + (p.x * f_px / depth + d.shift_x * max(w, h)) / w
    y = 0.5 - (p.y * f_px / depth + d.shift_y * max(w, h)) / h
    return x, y, depth, f_px


def add(scene, name, target, frames=None, radius=None):
    """Record a track for `target` (an object or a world point) over `frames` (default: the scene range)."""
    cam = scene.camera
    if cam is None:
        raise RuntimeError("track: the scene has no camera")
    f0, f1 = (frames or (scene.frame_start, scene.frame_end))
    is_obj = isinstance(target, bpy.types.Object)
    if radius is None:
        if is_obj and target.type == "MESH":
            radius = max(target.dimensions) / 2
        else:
            radius = 0.5
    out = {}
    for f in range(f0, f1 + 1):
        if is_obj:
            m = matrix_at(target, f)
            centre = m @ (sum((Vector(c) for c in target.bound_box), Vector()) / 8) if target.type == "MESH" else m.translation
        else:
            centre = Vector(target)
        pr = project(scene, cam, f, centre)
        if pr is None:
            out[str(f)] = [None, None, None, 0, False]
            continue
        x, y, depth, f_px = pr
        r_px = radius * f_px / depth
        out[str(f)] = [round(x, 5), round(y, 5), round(depth, 2), round(r_px, 1), bool(0 <= x <= 1 and 0 <= y <= 1)]
    data = json.loads(scene.get("worldkit_tracks", "{}"))
    data[name] = {"radius_m": round(radius, 3), "frames": out}
    scene["worldkit_tracks"] = json.dumps(data)
    vis = [v for v in out.values() if v[4]]
    print(f"[track] {name}: {len(vis)}/{len(out)} frames in view", flush=True)
    return out


def write(out_dir, scene):
    """OUT/tracks.json (render.build calls this); None when the scene has no tracks."""
    raw = scene.get("worldkit_tracks")
    if not raw:
        return None
    path = os.path.join(out_dir, "tracks.json")
    with open(path, "w") as fh:
        json.dump({"fps": scene.render.fps, "res": [scene.render.resolution_x, scene.render.resolution_y],
                   "tracks": json.loads(raw)}, fh)
    return path


def check_in_frame(scene, name, frames=None, margin=0.08):
    """Numbers for camera validation: the share of frames where the track sits inside the safe area."""
    data = json.loads(scene.get("worldkit_tracks", "{}")).get(name, {}).get("frames", {})
    ok = n = 0
    for f, v in data.items():
        if frames and not (frames[0] <= int(f) <= frames[1]):
            continue
        n += 1
        if v[0] is not None and margin <= v[0] <= 1 - margin and margin <= v[1] <= 1 - margin:
            ok += 1
    return ok, n

