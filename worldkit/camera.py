"""Camera rig and paths for reels: a camera that looks at a target empty, moved through timed keys with a
monotone cubic (PCHIP) that never overshoots, depth of field on a focus empty or an object.

    from worldkit import camera
    cam = camera.rig(lens=24, fstop=8)                          # Cam + Target (+ Focus), vertical 9:16 sensor
    keys = [camera.key(0.0, (10, -20, 2), (0, 0, 1), 24),       # time s, camera xyz, target xyz, lens mm
            camera.key(4.0, (4, -8, 1.5), (0, 0, 0.8), 35)]
    camera.animate(keys, span=(0.0, 4.0), fps=30)               # keys every frame of the span; frame range set
    camera.focus_on(obj, fstop=4)                               # DOF on a moving object (a hero, a decal)
    camera.check(keys, ground=lambda x, y: 0.0)                 # numbers: clearance, speed, lens range

In-camera transitions: two shots that share one path (keys spanning both) and overlap by the transition's
length render the same camera through the overlap, so a wipe, a flash or a dissolve joins them seamlessly:
give both shots the same key list and their own spans.
"""
import math

import bpy
from mathutils import Vector


def key(t, cam, tgt, lens):
    """One camera key: (t, cx, cy, cz, tx, ty, tz, lens)."""
    return (float(t), *map(float, cam), *map(float, tgt), float(lens))


def rig(lens=24.0, fstop=None, clip=(0.1, 45000.0), loc=(0, -10, 2), target=(0, 0, 1), focus=None, vertical=True):
    """Camera + Target empty (Track To) + optional Focus empty for depth of field. Sensor 36 mm on the long side."""
    sc = bpy.context.scene
    cd = bpy.data.cameras.new("Cam")
    cd.lens = lens
    cd.sensor_fit = "VERTICAL" if vertical else "HORIZONTAL"
    cd.sensor_height = cd.sensor_width = 36
    cd.clip_start, cd.clip_end = clip
    cam = bpy.data.objects.new("Cam", cd)
    cam.location = loc
    sc.collection.objects.link(cam)
    tgt = bpy.data.objects.new("Target", None)
    tgt.location = target
    sc.collection.objects.link(tgt)
    c = cam.constraints.new("TRACK_TO")
    c.target = tgt
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    sc.camera = cam
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        f = bpy.data.objects.new("Focus", None)
        f.location = focus or target
        sc.collection.objects.link(f)
        cd.dof.focus_object = f
    return cam


def fov(lens, aspect=(1080, 1920), vertical=True):
    """(vertical, horizontal) field of view in degrees for a 36 mm sensor fitted on the long side."""
    w, h = aspect
    long_side = h if vertical else w
    v = 2 * math.atan(18 / lens * (h / long_side))
    hz = 2 * math.atan(18 / lens * (w / long_side))
    return math.degrees(v), math.degrees(hz)


def pchip(keys, t):
    """Monotone cubic through the keys at time t: smooth like Catmull-Rom, never swings past a key."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return keys[0][1:]
    if t >= ts[-1]:
        return keys[-1][1:]
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    out = []
    h = [ts[j + 1] - ts[j] for j in range(len(ts) - 1)]
    for c in range(1, len(keys[0])):
        ys = [k[c] for k in keys]
        dl = [(ys[j + 1] - ys[j]) / h[j] for j in range(len(h))]

        def slope(j):
            if j == 0:
                return dl[0]
            if j == len(ts) - 1:
                return dl[-1]
            a, b = dl[j - 1], dl[j]
            if a * b <= 0:
                return 0.0
            w1, w2 = 2 * h[j] + h[j - 1], h[j] + 2 * h[j - 1]
            return (w1 + w2) / (w1 / a + w2 / b)
        m0, m1 = slope(i), slope(i + 1)
        s = (t - ts[i]) / h[i]
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        out.append(h00 * ys[i] + h10 * h[i] * m0 + h01 * ys[i + 1] + h11 * h[i] * m1)
    return tuple(out)


def animate(keys, span, fps=30, cam=None, target=None, focus=None):
    """Key the camera, its target, its lens (and the focus empty, midway) on every frame of span (seconds).
    Sets the scene's frame range to the span; returns (first frame, end frame exclusive)."""
    sc = bpy.context.scene
    cam = cam or sc.camera
    tgt = target or bpy.data.objects["Target"]
    foc = focus if focus is not None else bpy.data.objects.get("Focus")
    f0, f1 = round(span[0] * fps), round(span[1] * fps)
    sc.frame_start, sc.frame_end = f0, f1 - 1
    sc.render.fps = fps
    keys = sorted(keys)
    for f in range(f0, f1):
        t = min(max(f / fps, keys[0][0]), keys[-1][0])
        v = pchip(keys, t)
        cam.location = v[0:3]
        tgt.location = v[3:6]
        cam.data.lens = v[6]
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)
        cam.data.keyframe_insert("lens", frame=f)
        if foc is not None:
            foc.location = Vector(v[0:3]).lerp(Vector(v[3:6]), 0.5)
            foc.keyframe_insert("location", frame=f)
    return f0, f1


def focus_on(obj, fstop=5.6, cam=None):
    """Depth of field locked on `obj` (it may move: the focus distance follows it)."""
    cam = cam or bpy.context.scene.camera
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = obj
    cam.data.dof.aperture_fstop = fstop
    return cam


def check(keys, ground=None, clearance=0.4, fps=30):
    """Numbers for a camera path: lowest clearance over `ground(x, y)`, top speed (m/s), lens range.
    Returns a dict and prints a one-line report; `ok` is False when the camera dips under the clearance."""
    keys = sorted(keys)
    t0, t1 = keys[0][0], keys[-1][0]
    n = max(2, int((t1 - t0) * fps))
    prev, vmax, low, lens = None, 0.0, float("inf"), []
    for i in range(n + 1):
        t = t0 + (t1 - t0) * i / n
        v = pchip(keys, t)
        p = Vector(v[0:3])
        if ground is not None:
            low = min(low, p.z - ground(p.x, p.y))
        if prev is not None:
            vmax = max(vmax, (p - prev).length * n / (t1 - t0))
        prev = p
        lens.append(v[6])
    rep = {"clearance_min": None if low == float("inf") else round(low, 2), "speed_max": round(vmax, 2),
           "lens": [round(min(lens), 1), round(max(lens), 1)],
           "ok": low == float("inf") or low >= clearance}
    print(f"[camera] clearance {rep['clearance_min']} m, top speed {rep['speed_max']} m/s, lens {rep['lens']} mm"
          + ("" if rep["ok"] else "  <-- BELOW CLEARANCE"), flush=True)
    return rep
