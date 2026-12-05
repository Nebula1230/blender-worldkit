"""Camera rig and paths for reels: a camera that looks at a target empty, moved through timed keys with a
monotone cubic (PCHIP) that never overshoots, depth of field on a focus empty or an object; on top of that, an
operator's feel (damped follow, eased stops, overshoot-settle), lens character (focus breathing, an optional
anamorphic streak) and framing numbers (is the hero inside the safe frame?).

    from worldkit import camera
    cam = camera.rig(lens=24, fstop=8)                          # Cam + Target (+ Focus), vertical 9:16 sensor
    keys = [camera.key(0.0, (10, -20, 2), (0, 0, 1), 24),       # time s, camera xyz, target xyz, lens mm
            camera.key(4.0, (4, -8, 1.5), (0, 0, 0.8), 35)]
    camera.animate(keys, span=(0.0, 4.0), fps=30)               # keys every frame of the span; frame range set
    camera.focus_on(obj, fstop=4)                               # DOF on a moving object (a hero, a decal)
    camera.check(keys, ground=lambda x, y: 0.0)                 # numbers: clearance, speed, accel, lens range

Operated moves (all return keys, so animate / check take them unchanged; a plain key list keeps its exact output):

    keys = camera.path(keys, ease=["end"], settle=[(4.0, 0.012, 0.6)], breathing=0.015)
                         # comes to rest on the last key; at 4.0 s overshoots by 1.2 % of the last leg and settles
                         # back in 0.6 s; the focal length breathes with the focus distance (applied by finalize)
    keys = camera.follow(hero_obj, (0.0, 6.0), eye=keys, screen=(0.5, 0.6), deadzone=(0.2, 0.15), stiffness=3)
                         # the designed aim, nudged by a critically damped "operator" only when the hero would
                         # leave the zone around (0.5, 0.6): it stays framed, the move stays the designed one
    keys = camera.follow(hero_obj, span, offset=(0, -8, 3), lens=35, stiffness=2.5, lead=0.3)   # a chase camera
    keys = camera.smooth(keys, span, stiffness=5, damping=0.75)    # hand keys through an underdamped rig
    rep = camera.frame_check(scene, "hero", window=(1.2, 4.0))     # share of frames inside the safe zone, thirds
    tgt, lens, ok = camera.fit(eye, [apex, corner1, quay], margin=0.08)   # aim + lens that frame these points
    tgt, lens, ok = camera.fit(eye, pts, horizon=2 / 3)            # ... with the horizon on the upper third
    keys = camera.on_horizon(keys, 2 / 3, move="eye")              # rule of thirds: raise/lower the eye (or re-aim)
    camera.finalize(scene)        # worldkit.shot calls it after after_camera: breathing, streak, framing logs

In-camera transitions: two shots that share one path (keys spanning both) and overlap by the transition's
length render the same camera through the overlap, so a wipe, a flash or a dissolve joins them seamlessly:
give both shots the same key list and their own spans.
"""
import json
import math

try:                                                  # pure helpers (paths, framing, lens maths) run without Blender
    import bpy
    from mathutils import Vector
except ImportError:                                   # pragma: no cover
    bpy = Vector = None

# Reels UI: no hero under these bands (px at 1080 x 1920): top, bottom, left, right
SAFE = (220, 420, 60, 120)
REF = (1080, 1920)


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


def pchip(keys, t, stops=None):
    """Monotone cubic through the keys at time t: smooth like Catmull-Rom, never swings past a key.
    stops: {key index: None (at rest) or a per-channel velocity}: the curve passes that key with that velocity
    (eased stops); without stops the result is the plain PCHIP."""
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
            if stops and j in stops:
                v = stops[j]
                return 0.0 if v is None else float(v[c - 1])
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


# ---------------------------------------------------------------- paths with options (eased stops, settle, lens)
class Path(list):
    """A key list that carries options: `stops` {time: None | velocity (7 channels)} and lens options
    (`breathing`, `breathing_range`, `streak`) in `opts`. Accepted wherever a key list is."""

    def __init__(self, keys=(), stops=None, **opts):
        super().__init__(keys)
        self.stops = dict(stops or {})
        self.opts = {k: v for k, v in opts.items() if v not in (None, 0, 0.0, False)}


def _stops(keys):
    """{key index: velocity or None} of a sorted key list (from a Path's stop times)."""
    st = getattr(keys, "stops", None)
    if not st:
        return None
    out = {}
    for t, v in st.items():
        for j, k in enumerate(keys):
            if abs(k[0] - t) < 1e-6:
                out[j] = v
    return out or None


def sample(keys, t):
    """The path at time t (seconds): PCHIP, honouring a Path's eased stops. Keys must be sorted by time."""
    return pchip(keys, t, _stops(keys))


def _sorted(keys):
    """Sort by time, keeping a Path's options."""
    s = sorted(keys)
    if isinstance(keys, Path):
        p = Path(s, keys.stops)
        p.opts = dict(keys.opts)
        return p
    return s


def path(keys, ease=(), settle=(), breathing=0.0, breathing_range=(1.0, 100.0), streak=None):
    """Keys with an operator's stops and lens character (returns a Path).

    ease: key times where the camera comes to rest (zero velocity, eased in and out), "start" / "end" for the
        first / last key, or {time: velocity} where a moving subject sets the velocity to land on (7 channels:
        camera xyz, target xyz, lens; e.g. a sledge's speed, so a push-in eases onto it instead of halting).
    settle: (time, overshoot, duration) per key: the camera passes the key by `overshoot` x the last leg, eases
        there, and settles back on the key `duration` s later (both new keys take the key's ease, rest by
        default; with an ease velocity the settle happens in the subject's moving frame). On the last key the
        overshoot comes `duration` s before it. A bare time = (time, 0.012, 0.6).
    breathing: lens breathing, +`breathing` focal length at `breathing_range[0]` m focus, none at the far end
        (applied by finalize() once the focus target is known).
    streak: None, or True / dict of streak() options: an anamorphic highlight streak in the compositor.
    """
    ks = sorted(tuple(float(x) for x in k) for k in keys)
    stops = dict(getattr(keys, "stops", {}) or {})
    if isinstance(ease, str):
        ease = [ease]
    items = ease.items() if isinstance(ease, dict) else [(e, None) for e in ease]
    for t, v in items:
        t = ks[0][0] if t == "start" else ks[-1][0] if t == "end" else float(t)
        stops[t] = None if v is None else tuple(float(x) for x in v)
    for s in settle:
        t, amount, dur = (float(s), 0.012, 0.6) if isinstance(s, (int, float)) else (float(s[0]), float(s[1]), float(s[2]))
        j = min(range(len(ks)), key=lambda i: abs(ks[i][0] - t))
        if j == 0:
            continue
        k, prev = ks[j], ks[j - 1]
        last = j + 1 == len(ks)
        if not last:
            dur = min(dur, 0.5 * (ks[j + 1][0] - k[0]))
        else:
            dur = min(dur, 0.5 * (k[0] - prev[0]))
        v = stops.pop(k[0], None)
        vel = v or (0.0,) * (len(k) - 1)                 # a moving subject: settle in its moving frame
        over = tuple(a + amount * (a - b) for a, b in zip(k[1:], prev[1:]))
        if last:                                          # overshoot before the end, end settled on the key
            ks[j:j + 1] = [(k[0] - dur,) + tuple(o - u * dur for o, u in zip(over, vel)), k]
            stops[k[0] - dur] = v
            stops[k[0]] = v
        else:
            ks[j:j + 1] = [(k[0],) + over, (k[0] + dur,) + tuple(a + u * dur for a, u in zip(k[1:], vel))]
            stops[k[0]] = v
            stops[k[0] + dur] = v
    return Path(ks, stops, breathing=breathing, breathing_range=tuple(breathing_range) if breathing else None,
                streak=streak)


# ---------------------------------------------------------------- small vector maths (no Blender needed)
def _v(a):
    return tuple(float(x) for x in a)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    return _mul(a, 1.0 / n) if n > 1e-12 else (0.0, 0.0, -1.0)


def _basis(eye, tgt):
    """Camera axes (x right, y up, f forward) of a Track To camera (-Z on the target, Y up)."""
    f = _unit(_sub(tgt, eye))
    up = (0.0, 0.0, 1.0)
    y = _sub(up, _mul(f, _dot(up, f)))
    if _len(y) < 1e-9:
        y = (0.0, 1.0, 0.0)
    y = _unit(y)
    x = _cross(y, _mul(f, -1.0))
    return x, y, f


def _fpx(lens, res=REF, sensor=36.0, fit="VERTICAL"):
    w, h = res
    return lens / sensor * (h if fit == "VERTICAL" else w)


def project(eye, tgt, lens, p, res=REF, sensor=36.0, fit="VERTICAL"):
    """(x, y, depth) of world point p for a camera at `eye` looking at `tgt`: x, y in 0..1 from the top-left
    (worldkit.track's convention); None behind the camera."""
    x, y, f = _basis(eye, tgt)
    d = _sub(p, eye)
    depth = _dot(d, f)
    if depth <= 1e-6:
        return None
    w, h = res
    fp = _fpx(lens, res, sensor, fit)
    return 0.5 + _dot(d, x) * fp / depth / w, 0.5 - _dot(d, y) * fp / depth / h, depth


def aim_for(eye, p, screen, lens, dist=None, res=REF, sensor=36.0, fit="VERTICAL"):
    """The target point (at `dist` from the eye, default the subject's distance) that puts world point p at
    screen position (x, y) (0..1 from the top-left) for a Track To camera at `eye`."""
    eye, p = _v(eye), _v(p)
    dist = dist or _len(_sub(p, eye))
    w, h = res
    fp = _fpx(lens, res, sensor, fit)
    ax, ay = (screen[0] - 0.5) * w / fp, -(screen[1] - 0.5) * h / fp     # tangent offsets in camera space
    d = _unit(_sub(p, eye))
    beta, alpha = math.asin(max(-1.0, min(1.0, d[2]))), math.atan2(d[1], d[0])
    n, r = math.sqrt(1 + ax * ax + ay * ay), math.sqrt(1 + ay * ay)
    # roll-free camera (heading phi, pitch theta): d.z = (ay cos(theta) + sin(theta)) / n
    theta = math.asin(max(-1.0, min(1.0, n * math.sin(beta) / r))) - math.atan2(ay, 1.0)
    phi = alpha + math.atan2(ax, math.cos(theta) - ay * math.sin(theta))
    f = (math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta))
    return _add(eye, _mul(f, dist))


# ---------------------------------------------------------------- the operator: springs, follow, smooth
def fit(eye, points, lens=None, res=REF, sensor=36.0, margin=0.1, lens_range=(14.0, 200.0), safe=None, horizon=None):
    """Aim (and, with lens=None, the focal length) so every world point is in frame from `eye`, with `margin`
    (fraction of the frame) clear on each side, or the safe bands `safe` = (top, bottom, left, right) px at `res`.
    Centres the points' angular extent. Returns (target point, lens mm, fits: bool). Pure Python: plan keys
    with it ("the harbour and the whole pyramid in one frame").
    horizon: screen height of the horizon (0 = bottom, 1 = top; 2/3 or 1/3 for the rule of thirds): the pitch
    comes from it (horizon_pitch) and the lens is the longest that still holds the points above and below."""
    if horizon is not None:
        return _fit_horizon(eye, points, lens, res, sensor, margin, lens_range, safe, horizon)
    W, H = res
    ex, ey, ez = eye
    dirs = [(p[0] - ex, p[1] - ey, p[2] - ez) for p in points]
    yaws = [math.atan2(d[1], d[0]) for d in dirs]
    y0 = yaws[0]
    yaws = [y0 + ((y - y0 + math.pi) % (2 * math.pi) - math.pi) for y in yaws]
    pit = [math.atan2(d[2], math.hypot(d[0], d[1])) for d in dirs]
    yaw = (min(yaws) + max(yaws)) / 2
    pitch = (min(pit) + max(pit)) / 2
    for _ in range(3):                                   # re-centre in the camera's own frame (tan space)
        fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
        tgt = (ex + fwd[0], ey + fwd[1], ez + fwd[2])
        R, U, F = _basis(eye, tgt)
        xs = [_dot(d, R) / max(_dot(d, F), 1e-6) for d in dirs]
        ys = [_dot(d, U) / max(_dot(d, F), 1e-6) for d in dirs]
        yaw -= math.atan((min(xs) + max(xs)) / 2)
        pitch += math.atan((min(ys) + max(ys)) / 2)
    fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    tgt = (ex + fwd[0], ey + fwd[1], ez + fwd[2])
    R, U, F = _basis(eye, tgt)
    xs = [abs(_dot(d, R)) / max(_dot(d, F), 1e-6) for d in dirs]
    ys = [abs(_dot(d, U)) / max(_dot(d, F), 1e-6) for d in dirs]
    if safe:
        top, bottom, left, right = safe
        fx, fy = 1 - 2 * max(left, right) / W, 1 - 2 * max(top, bottom) / H
    else:
        fx = fy = 1 - 2 * margin
    # tan(half FOV) = sensor/2 / lens over the long (vertical) side; the short side scales by W/H
    need = max(max(xs) / (fx * (W / H)), max(ys) / fy) * 2 / sensor      # 1 / lens needed
    best = 1.0 / max(need, 1e-9)
    if lens is None:
        lens = min(max(best, lens_range[0]), lens_range[1])
    dist = sum(math.sqrt(_dot(d, d)) for d in dirs) / len(dirs)
    return (ex + fwd[0] * dist, ey + fwd[1] * dist, ez + fwd[2] * dist), lens, lens <= best + 1e-6


# ---------------------------------------------------------------- the horizon on a third (rule of thirds)
# A level (Track To, no roll) camera puts the horizon at screen height 0.5 - tan(pitch) * lens / sensor (sensor
# over the long, vertical side). A horizon at mid-frame splits the picture in two equal halves with no anchor;
# landscapes put it on a third: 2/3 (looking down: ground, the work, the river) or 1/3 (looking up: sky, a monument).
def horizon_pitch(horizon, lens, sensor=36.0):
    """Pitch (radians, + = up) that puts the horizon at screen height `horizon` (0 = bottom, 1 = top)."""
    return math.atan((0.5 - horizon) * sensor / lens)


def horizon_height(eye, tgt, lens, sensor=36.0):
    """Screen height (0 = bottom, 1 = top) of the horizon for a camera at `eye` looking at `tgt`."""
    d = _sub(tgt, eye)
    return 0.5 - math.tan(math.atan2(d[2], math.hypot(d[0], d[1]))) * lens / sensor


def on_horizon(keys, horizon, move="aim", sensor=36.0, times=None):
    """Keys (t, eye, target, lens) reframed so the horizon sits at `horizon` (0 = bottom, 1 = top).
    move="aim": the eye stays, the aim is re-pitched (same heading, same distance): the subject moves on screen.
    move="eye": the aim stays, the eye rises or drops along its vertical so the line of sight has the pitch: the
    subject stays where it was on screen (a crane up / down). times: only the keys at these times (default all).
    A Path keeps its stops and lens options."""
    out = []
    for k in keys:
        t, e, g, ln = k[0], k[1:4], k[4:7], k[7]
        if times is not None and not any(abs(t - u) < 1e-6 for u in times):
            out.append(tuple(k))
            continue
        p = horizon_pitch(horizon, ln, sensor)
        dxy = math.hypot(g[0] - e[0], g[1] - e[1])
        if move == "eye":
            e = (e[0], e[1], g[2] - dxy * math.tan(p))
        else:
            dist = _len(_sub(g, e))
            yaw = math.atan2(g[1] - e[1], g[0] - e[0])
            g = (e[0] + dist * math.cos(p) * math.cos(yaw), e[1] + dist * math.cos(p) * math.sin(yaw),
                 e[2] + dist * math.sin(p))
        out.append(key(t, e, g, ln))
    if isinstance(keys, Path):
        res = Path(out, stops=keys.stops)
        res.opts = dict(keys.opts)
        return res
    return out


def _fit_horizon(eye, points, lens, res, sensor, margin, lens_range, safe, horizon):
    """fit() with the pitch set by the horizon: heading centred on the points, lens from the room left above and
    below the axis (the points' vertical extent is no longer centred)."""
    W, H = res
    ex, ey, ez = eye
    dirs = [(p[0] - ex, p[1] - ey, p[2] - ez) for p in points]
    yaws = [math.atan2(d[1], d[0]) for d in dirs]
    y0 = yaws[0]
    yaws = [y0 + ((y - y0 + math.pi) % (2 * math.pi) - math.pi) for y in yaws]
    yaw = (min(yaws) + max(yaws)) / 2
    if safe:
        top, bottom, left, right = safe
        fx, fy = 1 - 2 * max(left, right) / W, 1 - 2 * max(top, bottom) / H
    else:
        fx = fy = 1 - 2 * margin
    L = lens or fit(eye, points, None, res, sensor, margin, lens_range, safe)[1]
    best = L
    for _ in range(12):                                  # pitch depends on the lens, the lens on the room left
        pitch = horizon_pitch(horizon, L, sensor)
        for _ in range(3):                               # re-centre the heading in the camera's own frame
            fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
            R, U, F = _basis(eye, (ex + fwd[0], ey + fwd[1], ez + fwd[2]))
            xs = [_dot(d, R) / max(_dot(d, F), 1e-6) for d in dirs]
            yaw -= math.atan((min(xs) + max(xs)) / 2)
        fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
        R, U, F = _basis(eye, (ex + fwd[0], ey + fwd[1], ez + fwd[2]))
        if any(_dot(d, F) <= 1e-6 for d in dirs):        # a point behind the camera: no lens holds it
            best = 0.0
            break
        xs = [abs(_dot(d, R)) / _dot(d, F) for d in dirs]
        ys = [_dot(d, U) / _dot(d, F) for d in dirs]
        need = max(max(xs) / (fx * (W / H)), max(max(ys), -min(ys), 0.0) / fy) * 2 / sensor
        best = 1.0 / max(need, 1e-9)
        if lens is not None:
            break
        nl = min(max(best, lens_range[0]), lens_range[1])
        if abs(nl - L) < 1e-4:
            break
        L = nl
    pitch = horizon_pitch(horizon, L, sensor)
    fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    dist = sum(math.sqrt(_dot(d, d)) for d in dirs) / len(dirs)
    return (ex + fwd[0] * dist, ey + fwd[1] * dist, ez + fwd[2] * dist), L, L <= best * 1.002 + 1e-6


def _step(x, v, g0, g1, dt, w, z, substeps=4):
    """One time step of a second-order spring chasing a goal that moves linearly from g0 to g1."""
    x, v, hh = list(x), list(v), dt / substeps
    for s in range(1, substeps + 1):
        u = s / substeps
        for c in range(len(x)):
            g = g0[c] + (g1[c] - g0[c]) * u
            v[c] += (w * w * (g - x[c]) - 2 * z * w * v[c]) * hh
            x[c] += v[c] * hh
    return tuple(x), tuple(v)


def spring(goals, dt, stiffness=4.0, damping=1.0, v0=None):
    """Run a sequence of goal vectors (one per step of dt s) through a second-order spring: stiffness is its
    natural frequency (1/s), damping 1 = critically damped (no overshoot), < 1 overshoots then settles.
    Starts on the first goal, moving with it (no start-up jerk). Returns the smoothed sequence."""
    x = tuple(goals[0])
    if v0 is not None:
        v = tuple(v0)
    elif len(goals) > 1:
        v = tuple((b - a) / dt for a, b in zip(goals[0], goals[1]))
    else:
        v = (0.0,) * len(x)
    out = [x]
    for i in range(1, len(goals)):
        x, v = _step(x, v, goals[i - 1], goals[i], dt, stiffness, damping)
        out.append(x)
    return out


def _subject(subject, fps):
    """A function t (s) -> world xyz for an object (F-curves, parents), a point, a function or [(t, xyz)]."""
    if callable(subject):
        return lambda t: _v(subject(t))
    if hasattr(subject, "bound_box") and hasattr(subject, "matrix_world"):
        from . import track
        ob = subject
        centre = sum((Vector(c) for c in ob.bound_box), Vector()) / 8 if ob.type == "MESH" else Vector()
        return lambda t: _v(track.matrix_at(ob, t * fps) @ centre)
    if isinstance(subject, (list, tuple)) and subject and isinstance(subject[0], (tuple, list)) and len(subject[0]) == 2:
        flat = sorted((float(t), *_v(p)) for t, p in subject)
        return lambda t: _v(pchip(flat, t))
    p = _v(subject)
    return lambda t: p


def subject_at(subject, t, fps=30):
    """World position (x, y, z) at time t (s) of a follow() subject: an object (its F-curves and parents, the
    bounding-box centre of a mesh), a point, a function t -> xyz or [(t, xyz), ...]."""
    return _subject(subject, fps)(t)


def follow(subject, span, fps=30, eye=None, offset=None, lens=None, stiffness=3.0, damping=1.0, lead=0.0, lag=0.0,
           screen=None, deadzone=(0.0, 0.0), anticipate="auto", body_stiffness=None, res=REF):
    """Camera keys (one per frame of span) operated around a moving subject: a damped spring, not a lock.

    subject: an object (read from its F-curves and parents: no frame_set), a point, a function t -> xyz or
        [(t, xyz), ...].
    eye: the camera body: camera keys (a designed move: its eye, target and lens channels are used), a function
        t -> xyz, or a fixed point; None with `offset`: a chase camera, body = spring(subject) + offset.
    lens: focal length (mm), default the keys' lens or 35.
    stiffness / damping: the operator's spring (1/s; ~1.5 lazy, ~3 attentive, ~8 locked; damping 1 = critically
        damped, 0.6-0.8 a small overshoot and settle when the subject stops). The chase body uses body_stiffness
        (default 0.6 x stiffness).
    lead / lag: aim at the subject this many seconds ahead / behind along its own path.
    screen + deadzone: with designed keys, their aim is kept and only corrected when the subject would leave the
        box screen +/- deadzone (0..1 from the top-left): the correction (not the move) goes through the spring,
        `anticipate` s early ("auto" = 2 x damping / stiffness, the spring's own delay), so frames that need none
        keep the designed camera exactly. Without keys, the aim is a spring that holds while the subject stays in
        the box. Without screen, the aim is a spring on the subject.
    Returns a Path (the designed keys' lens options carry over)."""
    pos = _subject(subject, fps)
    f0, f1 = round(span[0] * fps), round(span[1] * fps)
    designed = isinstance(eye, (list, tuple)) and len(eye) > 0 and isinstance(eye[0], (tuple, list)) \
        and len(eye[0]) == 8
    ks = _sorted(eye) if designed else None
    dt = 1.0 / fps
    shift = lead - lag
    times = [f / fps for f in range(f0, f1 + 1)]
    ant = (2 * damping / stiffness if anticipate == "auto" else float(anticipate)) if designed and screen else 0.0

    def body(t):
        return _v(sample(ks, t)[0:3]) if designed else _v(eye(t)) if callable(eye) else _v(eye)

    def lens_at(t):
        return float(lens) if lens else (sample(ks, t)[6] if designed else 35.0)

    def boxed(E, g0, L, p):
        """The aim nearest to g0 (same distance) that keeps p inside the screen box."""
        dist = max(1.0, _len(_sub(g0, E)))
        pr = project(E, g0, L, p, res)
        if pr is None:
            return aim_for(E, p, screen, L, dist, res)
        cx = min(max(pr[0], screen[0] - deadzone[0]), screen[0] + deadzone[0])
        cy = min(max(pr[1], screen[1] - deadzone[1]), screen[1] + deadzone[1])
        return g0 if (cx, cy) == (pr[0], pr[1]) else aim_for(E, p, (cx, cy), L, dist, res)

    if eye is None:                                           # a chase camera: the body on a spring too
        off = _v(offset or (0.0, -8.0, 3.0))
        eyes = spring([_add(pos(t + shift), off) for t in times], dt, body_stiffness or 0.6 * stiffness, 1.0)
    else:
        eyes = [body(t) for t in times]
    lenses = [lens_at(t) for t in times]

    if designed:
        g0s = [_v(sample(ks, t)[3:6]) for t in times]
        if screen is None:                                    # the aim chases the subject
            aims = spring([pos(t + shift) for t in times], dt, stiffness, damping)
        else:                                                 # the designed aim + a sprung correction
            corr = []
            for t in times:
                ta = t + ant
                g0 = _v(sample(ks, ta)[3:6])
                corr.append(_sub(boxed(body(ta), g0, lens_at(ta), pos(ta + shift)), g0))
            if any(c != (0.0, 0.0, 0.0) for c in corr):
                corr = spring(corr, dt, stiffness, damping)
            aims = [_add(g, c) for g, c in zip(g0s, corr)]
    else:
        A = pos(times[0] + shift)
        aims = [A]
        V = _mul(_sub(pos(times[0] + shift + dt), A), fps)
        g_prev = A
        for i in range(1, len(times)):
            p = pos(times[i] + shift)
            g = p if screen is None else boxed(eyes[i], A, lenses[i], p)
            A, V = _step(A, V, g_prev, g, dt, stiffness, damping)
            g_prev = g
            aims.append(A)
    out = Path([key(t, e, a, ln) for t, e, a, ln in zip(times, eyes, aims, lenses)])
    if designed and isinstance(eye, Path):
        out.opts = dict(eye.opts)
    return out


def smooth(keys, span, fps=30, stiffness=5.0, damping=0.8, lead="auto"):
    """Hand-keyed keys run through a rig with mass: per-frame keys, slightly late into moves and (damping < 1)
    overshooting and settling where the keys stop. lead="auto" feeds the path ~2*damping/stiffness s early so a
    steady move is not delayed. Lens options of a Path carry over; its eased stops shape the input."""
    ks = _sorted(keys)
    f0, f1 = round(span[0] * fps), round(span[1] * fps)
    ld = 2 * damping / stiffness if lead == "auto" else float(lead)
    times = [f / fps for f in range(f0, f1 + 1)]
    goals = [sample(ks, min(t + ld, ks[-1][0])) for t in times]
    out = Path([(t,) + tuple(v) for t, v in zip(times, spring(goals, 1.0 / fps, stiffness, damping))])
    if isinstance(keys, Path):
        out.opts = dict(keys.opts)
    return out


# ---------------------------------------------------------------- Blender: animate, focus, numbers
def animate(keys, span, fps=30, cam=None, target=None, focus=None):
    """Key the camera, its target, its lens (and the focus empty, midway) on every frame of span (seconds).
    Sets the scene's frame range to the span; returns (first frame, end frame exclusive). A Path's eased stops
    shape the curve; its lens options (breathing, streak) are stored for finalize()."""
    sc = bpy.context.scene
    cam = cam or sc.camera
    tgt = target or bpy.data.objects["Target"]
    foc = focus if focus is not None else bpy.data.objects.get("Focus")
    f0, f1 = round(span[0] * fps), round(span[1] * fps)
    sc.frame_start, sc.frame_end = f0, f1 - 1
    sc.render.fps = fps
    opts = dict(getattr(keys, "opts", {}) or {})
    keys = _sorted(keys)
    stops = _stops(keys)
    for f in range(f0, f1):
        t = min(max(f / fps, keys[0][0]), keys[-1][0])
        v = pchip(keys, t, stops)
        cam.location = v[0:3]
        tgt.location = v[3:6]
        cam.data.lens = v[6]
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)
        cam.data.keyframe_insert("lens", frame=f)
        if foc is not None:
            foc.location = Vector(v[0:3]).lerp(Vector(v[3:6]), 0.5)
            foc.keyframe_insert("location", frame=f)
    if opts:
        sc["worldkit_camera"] = json.dumps(opts)
    elif "worldkit_camera" in sc:
        del sc["worldkit_camera"]
    return f0, f1


def focus_on(obj, fstop=5.6, cam=None):
    """Depth of field locked on `obj` (it may move: the focus distance follows it). The object is recorded as the
    shot's subject (scene["worldkit_focus"]: sceneqa checks nobody stands between it and the lens), and finalize()
    keeps the aperture physically plausible for its distance (plausible_dof)."""
    sc = bpy.context.scene
    cam = cam or sc.camera
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = obj
    cam.data.dof.aperture_fstop = fstop
    sc["worldkit_focus"] = obj.name
    return cam


# ---------------------------------------------------------------- lens physics: depth of field, motion smear
# A real lens: a wide shot focused far away is sharp from a few metres to the horizon (hyperfocal), so strong blur
# across an aerial or a landscape reads as a miniature (tilt-shift). Deep focus beyond `far` m: at most `max_px`
# of blur at infinity (px at the reference height); no lens opens wider than `min_fstop`.
DOF_RULE = dict(far=15.0, max_px=2.0, min_fstop=1.4)
# motion blur: a fast, low camera smears the near ground across the frame (also a miniature cue); the operator's
# shutter keeps the smear of the nearest ground under `max_px` (px at the reference height); 0.5 = 180 deg
# Qualities whose frames get their motion blur after the render (post/retime.py: RIFE sub-frames averaged over the
# open shutter, after any AI pass): Cycles motion blur re-evaluates the whole scene at the shutter's open and close
# times, ~37 % of a crowd frame (9 s of 27 s on shot E of the pyramid, 2026-12-04), and a guide is redrawn anyway.
def sensor_span(cam_data, w, h):
    """(sensor mm, frame span px) the way Blender maps a lens to pixels: AUTO fits sensor_width to the frame's LARGER
    side; HORIZONTAL fits sensor_width to the width, VERTICAL sensor_height to the height. focal px = lens / mm * px.
    (Four modules used sensor_height for an AUTO camera in a vertical frame: projections 1.5x off.)"""
    fit = cam_data.sensor_fit
    if fit == "AUTO":
        return cam_data.sensor_width, max(w, h)
    if fit == "VERTICAL":
        return cam_data.sensor_height, h
    return cam_data.sensor_width, w


POST_BLUR = ("gpu_preview", "gpu_guide")
SHUTTER_DEG = 180.0                     # the film look: open half of each frame


def motion_blur_mode(quality, motion_blur="auto"):
    """"render" (Cycles), "post" (synthetic shutter after the render) or "off" for a quality and a cfg value
    (True / "render", False / "off", "post", "auto" = post for POST_BLUR qualities, else render)."""
    if motion_blur in (False, "off", None):
        return "off"
    if motion_blur == "post":
        return "post"
    if motion_blur in (True, "render"):
        return "render"
    return "post" if quality in POST_BLUR else "render"


SMEAR_RULE = dict(max_px=24.0, shutter=0.5, min_shutter=0.08)


def dof_blur_px(lens_mm, fstop, focus_m, dist_m, sensor_mm=36.0, span_px=REF[1]):
    """Thin-lens blur circle (px over `span_px`, the sensor side `sensor_mm` maps to) of a point at dist_m when
    focused at focus_m. dist_m = inf gives the blur of the horizon."""
    f = lens_mm / 1000.0
    s = max(focus_m, f * 1.001)
    a = f / max(fstop, 1e-3)
    if dist_m == float("inf"):
        c = a * f / (s - f)
    else:
        d = max(dist_m, 1e-3)
        c = a * f * abs(d - s) / (d * (s - f))
    return c * 1000.0 / sensor_mm * span_px


def min_fstop(lens_mm, focus_m, rule=DOF_RULE, sensor_mm=36.0, span_px=REF[1]):
    """The smallest f-number that keeps a shot focused at focus_m physically plausible: deep focus (blur at
    infinity <= rule max_px) once focus_m >= rule far, and never wider than rule min_fstop."""
    n = rule["min_fstop"]
    if focus_m >= rule["far"]:
        f = lens_mm / 1000.0
        n = max(n, f * f / max(focus_m - f, 1e-6) * 1000.0 / sensor_mm * span_px / rule["max_px"])
    return n


def plausible_dof(scene=None, cam=None, rule=DOF_RULE, log=None):
    """Key the aperture so it never goes wider than min_fstop() for the focus distance of each frame (only when
    needed: a shot already plausible is left untouched). Returns {frame: f-number} of the frames changed."""
    sc = scene or bpy.context.scene
    cam = cam or sc.camera
    if cam is None or not cam.data.dof.use_dof:
        return {}
    from . import track
    base = cam.data.dof.aperture_fstop
    fcs = track.fcurves(cam.data)
    fc = fcs.find("dof.aperture_fstop") if fcs is not None else None
    need = {}
    for f in range(sc.frame_start, sc.frame_end + 1):
        _, lens = track.camera_at(cam, f)
        n0 = fc.evaluate(f) if fc is not None else base
        n = min_fstop(lens, _focus_distance(cam, f), rule, cam.data.sensor_height)
        if n > n0 * 1.001:
            need[f] = (n0, n)
    if need:
        for f in range(sc.frame_start, sc.frame_end + 1):
            n0 = fc.evaluate(f) if fc is not None else base
            cam.data.dof.aperture_fstop = need[f][1] if f in need else n0
            cam.data.dof.keyframe_insert("aperture_fstop", frame=f)
        cam.data.dof.aperture_fstop = base
        (log or (lambda *a: print(*a, flush=True)))(
            f"[camera] depth of field: aperture closed to f/{max(v[1] for v in need.values()):.1f} on {len(need)} "
            f"frames (focus beyond {rule['far']:.0f} m: deep focus, no miniature look)")
    return {f: v[1] for f, v in need.items()}


def _frame_ray(scene, cam, frame, u, v):
    """World ray (origin, unit direction) through the frame point (u, v) in 0..1 from the top-left."""
    from . import track
    m, lens = track.camera_at(cam, frame)
    r = scene.render
    w, h = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
    sensor, span = sensor_span(cam.data, w, h)
    f_px = lens / sensor * span
    x, y = (u - 0.5) * w / f_px, (0.5 - v) * h / f_px
    o = m.translation
    dr = (m.to_3x3() @ Vector((x, y, -1.0))).normalized()
    return o, dr


def near_points(scene, cam, frame, bvh=None, z0=0.0, uv=((0.5, 0.97), (0.1, 0.97), (0.9, 0.97), (0.5, 0.75))):
    """World points the camera sees at the given frame points (bottom of the frame first: the nearest ground):
    the first hit on `bvh` (a mathutils BVHTree of the ground), else the plane z = z0."""
    out = []
    for u, v in uv:
        o, d = _frame_ray(scene, cam, frame, u, v)
        p = None
        if bvh is not None:
            hit = bvh.ray_cast(o, d, 20000.0)
            p = hit[0]
        if p is None and d.z < -1e-4 and o.z > z0:
            p = o + d * ((z0 - o.z) / d.z)
        if p is not None:
            out.append(p)
    return out


def smear_px(scene, cam, frame, points, shutter=0.5):
    """Largest screen motion (px at the reference height) of world points during the shutter (frames)."""
    from . import track
    r = scene.render
    s = REF[1] / max(1, r.resolution_y)
    worst = 0.0
    for p in points:
        a = track.project(scene, cam, frame - shutter / 2, p)
        b = track.project(scene, cam, frame + shutter / 2, p)
        if a is None or b is None:
            continue
        dx, dy = (a[0] - b[0]) * r.resolution_x, (a[1] - b[1]) * r.resolution_y
        worst = max(worst, math.hypot(dx, dy) * s)
    return worst


def smooth_shutter(need, frames, base, ramp=8):
    """Per-frame shutter (frames of exposure) under `need` {frame: max shutter}, changing by at most
    (base - min need) / ramp per frame: the lower envelope of cones around each limited frame. The operator's
    shutter then eases down before a fast move and back after it instead of pumping between adjacent frames
    (0.13 next to 0.5 on 66 frames of the pyramid's shot E, 2026-12-04)."""
    if not need:
        return {f: base for f in frames}
    lo = min(need.values())
    slope = max(1e-6, (base - lo) / max(1, ramp))
    return {f: min([base] + [v + abs(f - g) * slope for g, v in need.items()]) for f in frames}


def shutter_at(scene, f):
    """Exposure (frames) of frame f: the keyed Cycles shutter, or the post shutter curve (wk_shutter_curve,
    degrees) when the blur is made after the render; 0 when motion blur is off."""
    mode = scene.get("wk_motion_blur", "render" if scene.render.use_motion_blur else "off")
    if mode == "off":
        return 0.0
    if mode == "post":
        curve = json.loads(scene.get("wk_shutter_curve", "{}") or "{}")
        return float(curve.get(str(f), scene.get("wk_shutter", 180.0))) / 360.0
    from . import track as _track
    fs = _track.fcurves(scene)
    fsh = fs.find("render.motion_blur_shutter") if fs is not None else None
    return fsh.evaluate(f) if fsh is not None else scene.render.motion_blur_shutter


def limit_motion_blur(scene=None, cam=None, bvh=None, z0=0.0, rule=SMEAR_RULE, log=None, ramp=8):
    """The operator's shutter: the nearest ground (bottom of the frame) never smears more than rule max_px. Frames
    that would smear more get a shorter exposure, eased over `ramp` frames (smooth_shutter, no pumping). Cycles
    blur: keys render.motion_blur_shutter; post blur (finish.motion_blur_mode "post"): writes the curve in degrees
    to scene["wk_shutter_curve"] for post/retime.py (via OUT/scene.json). Returns {frames: {f: shutter} changed,
    worst_px} (empty when the blur is off or no camera)."""
    sc = scene or bpy.context.scene
    cam = cam or sc.camera
    mode = sc.get("wk_motion_blur", "render" if sc.render.use_motion_blur else "off")
    if cam is None or mode == "off":
        return {}
    base = (sc.render.motion_blur_shutter if mode == "render" else sc.get("wk_shutter", 180.0) / 360.0) \
        or rule["shutter"]
    need, worst = {}, 0.0
    frames = range(sc.frame_start, sc.frame_end + 1)
    for f in frames:
        sm = smear_px(sc, cam, f, near_points(sc, cam, f, bvh, z0), base)
        worst = max(worst, sm)
        if sm > rule["max_px"]:
            need[f] = max(rule["min_shutter"], base * rule["max_px"] / sm)
    if need:
        curve = smooth_shutter(need, frames, base, ramp)
        changed = {f: v for f, v in curve.items() if v < base - 1e-6}
        if mode == "render":
            for f in frames:
                sc.render.motion_blur_shutter = curve[f]
                sc.render.keyframe_insert("motion_blur_shutter", frame=f)
            sc.render.motion_blur_shutter = base
        else:
            sc["wk_shutter_curve"] = json.dumps({str(f): round(v * 360.0, 1) for f, v in changed.items()})
        (log or (lambda *a: print(*a, flush=True)))(
            f"[camera] shutter ({mode} blur): {len(changed)} frames shortened, eased over {ramp} frames (down to "
            f"{min(need.values()):.2f}); near-ground smear was up to {worst:.0f} px (limit {rule['max_px']:.0f} px "
            f"at {REF[1]} px)")
        return {"frames": changed, "worst_px": round(worst, 1)}
    return {"frames": need, "worst_px": round(worst, 1)}


def _hull_points(ob):
    """A few local points on the object's silhouette: its extreme vertices along 26 directions (the corners of
    a box, the apex of a pyramid), so a subject is "whole in frame" when these are."""
    import numpy as np
    me = ob.data
    n = len(me.vertices)
    if n == 0:
        return [Vector(c) for c in ob.bound_box]
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    dirs = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]
    idx = {int(np.argmax(co @ np.array(d, np.float32))) for d in dirs}
    return [Vector(co[i].tolist()) for i in sorted(idx)]


def edge_state(box, whole=0.97, gone=0.03):
    """How a screen box (x0, x1, y0, y1, 0..1 of the frame, any origin) sits in the frame: ("in" | "cut" | "out",
    visible share of its area). A box cut by the frame edge ("cut") is a body sliced in half by the edge."""
    x0, x1, y0, y1 = box
    a = max(1e-12, (x1 - x0) * (y1 - y0))
    vx = max(0.0, min(1.0, x1) - max(0.0, x0))
    vy = max(0.0, min(1.0, y1) - max(0.0, y0))
    share = min(1.0, vx * vy / a)
    return ("in" if share >= whole else "out" if share <= gone else "cut"), round(share, 3)


EDGE_RULE = dict(min_height=0.08, cut_share=0.5, lens_near=1.5, big=0.25, min_cut_s=0.5)


def edge_verdict(rows, dt, min_height=0.08, cut_share=0.5, big=0.25, min_cut_s=0.5, **_):
    """None, "lens" or "cut" for a person's per-sample rows (_edge_rows; dt s between samples): at the lens on any
    sample; cut while >= min_height tall on more than cut_share of the samples; or cut while >= big (a close figure)
    for min_cut_s s in a row (a body sliced by the edge during a move: an unreadable tangle). Pure Python."""
    if any(r[4] == "lens" for r in rows):
        return "lens"
    if not rows:
        return None
    if sum(1 for r in rows if r[4] == "cut") > cut_share * len(rows):
        return "cut"
    run = best = 0
    for r in rows:
        run = run + 1 if (r[4] == "cut" and r[5] >= big) else 0
        best = max(best, run)
    return "cut" if best * dt >= min_cut_s - 1e-9 else None


def subjects_check(scene=None, names=(), frames=None, margin=0.0, cam=None):
    """Subjects that must stay whole in frame: for each name (an object name, an fnmatch pattern over the scene's
    unparented objects, "a*|b*" alternatives, or "@focus" for the object focus_on() locked on), the share of frames where all its bounding-box corners (all matching objects together)
    are inside the frame (`margin` = fraction of the frame kept clear), and the worst inside share of corners.
    No frame_set: computed from the F-curves. Returns {name: dict(share, worst, frames_cut)}."""
    import fnmatch
    from . import track
    sc = scene or bpy.context.scene
    cam = cam or sc.camera
    frames = list(frames or range(sc.frame_start, sc.frame_end + 1))
    out = {}
    for name in names:
        if name == "@focus":                                  # the shot's focus subject (focus_on: a hero's mark)
            name = sc.get("worldkit_focus", "") or "@focus"
        obs = []
        for alt in name.split("|"):                          # "core*|Pyramid*": the first alternative present
            obs = [o for o in sc.objects if o.name == alt] or \
                  [o for o in sc.objects if o.parent is None and fnmatch.fnmatch(o.name, alt)]
            obs = [x for o in obs for x in [o] + list(o.children_recursive)]       # a root and its parts
            obs = [o for o in obs if o.type == "MESH" and not o.hide_render and len(o.data.vertices)]
            if obs:
                break
        if not obs or cam is None:
            out[name] = dict(share=None, worst=None, frames_cut=[], objects=0)
            continue
        hull = [(o, _hull_points(o)) for o in obs]
        cut, worst, n = [], 1.0, 0
        for f in frames:
            pts = []
            for o, hp in hull:
                M = track.matrix_at(o, f)
                pts += [M @ p for p in hp]
            inside = 0
            for p in pts:
                pr = track.project(sc, cam, f, p)
                if pr is not None and margin <= pr[0] <= 1 - margin and margin <= pr[1] <= 1 - margin:
                    inside += 1
            k = inside / len(pts)
            worst = min(worst, k)
            n += 1
            if k < 1.0:
                cut.append(f)
        out[name] = dict(share=round(1 - len(cut) / max(1, n), 3), worst=round(worst, 3), frames_cut=_ranges(cut),
                         objects=len(obs))
    return out


def check(keys, ground=None, clearance=0.4, fps=30):
    """Numbers for a camera path: lowest clearance over `ground(x, y)`, top speed (m/s), top acceleration
    (m/s2: a jolt reads as a cut), lens range. Returns a dict and prints a one-line report; `ok` is False when
    the camera dips under the clearance."""
    keys = _sorted(keys)
    t0, t1 = keys[0][0], keys[-1][0]
    n = max(2, int((t1 - t0) * fps))
    stops = _stops(keys)
    prev, vprev, vmax, amax, low, lens = None, None, 0.0, 0.0, float("inf"), []
    dt = (t1 - t0) / n
    for i in range(n + 1):
        t = t0 + (t1 - t0) * i / n
        v = pchip(keys, t, stops)
        p = Vector(v[0:3])
        if ground is not None:
            low = min(low, p.z - ground(p.x, p.y))
        if prev is not None:
            vel = (p - prev) / dt
            vmax = max(vmax, vel.length)
            if vprev is not None:
                amax = max(amax, (vel - vprev).length / dt)
            vprev = vel
        prev = p
        lens.append(v[6])
    rep = {"clearance_min": None if low == float("inf") else round(low, 2), "speed_max": round(vmax, 2),
           "accel_max": round(amax, 2), "lens": [round(min(lens), 1), round(max(lens), 1)],
           "ok": low == float("inf") or low >= clearance}
    print(f"[camera] clearance {rep['clearance_min']} m, top speed {rep['speed_max']} m/s, top accel "
          f"{rep['accel_max']} m/s2, lens {rep['lens']} mm" + ("" if rep["ok"] else "  <-- BELOW CLEARANCE"), flush=True)
    return rep


def _ranges(frames):
    out, start, prev = [], None, None
    for f in sorted(frames):
        if start is None:
            start = prev = f
        elif f == prev + 1:
            prev = f
        else:
            out.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = f
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else str(start))
    return out


def framing(frames, res, rule="thirds", safe=SAFE, ref=REF, window=None, fps=30):
    """Framing numbers for one screen track ({frame: [x, y, depth, r_px, in_view]}, r_px at `res`), in px at
    `ref`: share of frames with the subject's centre inside the safe zone (`safe` = top, bottom, left, right
    bands), distance to the nearest thirds point (rule "thirds") or to the safe zone's centre (rule "center"),
    headroom (top of the subject to the top band; negative = under the UI), margin (centre to the nearest safe
    edge; negative = outside). window = (t0, t1) s."""
    W, H = ref
    top, bottom, left, right = safe
    pts = [(W / 3, H / 3), (2 * W / 3, H / 3), (W / 3, 2 * H / 3), (2 * W / 3, 2 * H / 3)] if rule == "thirds" \
        else [((left + W - right) / 2, (top + H - bottom) / 2)]
    n, inside, dist, head, margin, size, out = 0, 0, [], [], [], [], []
    for fs, v in frames.items():
        f = int(fs)
        if window and not (window[0] - 1e-6 <= f / fps <= window[1] + 1e-6):
            continue
        n += 1
        if v[0] is None or not v[4]:
            out.append(f)
            continue
        x, y, r = v[0] * W, v[1] * H, v[3] * H / res[1]
        m = min(x - left, W - right - x, y - top, H - bottom - y)
        margin.append(m)
        if m >= 0:
            inside += 1
        else:
            out.append(f)
        dist.append(min(math.hypot(x - a, y - b) for a, b in pts))
        head.append(y - r - top)
        size.append(r)

    def med(a):
        return round(sorted(a)[len(a) // 2], 1) if a else None
    return {"frames": n, "inside": inside, "share": round(inside / n, 3) if n else None,
            "rule": rule, "to_rule_px_median": med(dist), "headroom_px_min": round(min(head), 1) if head else None,
            "headroom_px_median": med(head), "margin_px_min": round(min(margin), 1) if margin else None,
            "radius_px_median": med(size), "outside": _ranges(out)}


def frame_check(scene=None, track_name="hero", rule="thirds", safe=SAFE, ref=REF, window=None, log=None):
    """framing() for a recorded screen track (worldkit.track / worldkit.hero) of the scene. safe = (top, bottom,
    left, right) px at ref (default the Reels UI bands at 1080 x 1920); window = (t0, t1) s (default the whole
    shot). Logs one line and returns the numbers."""
    sc = scene or bpy.context.scene
    data = json.loads(sc.get("worldkit_tracks", "{}")).get(track_name, {}).get("frames", {})
    rep = framing(data, (sc.render.resolution_x, sc.render.resolution_y), rule, safe, ref, window, sc.render.fps)
    rep["track"] = track_name
    if window:
        rep["window"] = list(window)
    msg = (f"[frame] {track_name}: {rep['inside']}/{rep['frames']} frames inside the safe zone"
           + (f" ({100 * rep['share']:.0f} %)" if rep["frames"] else "")
           + f", {rule} {rep['to_rule_px_median']} px, headroom min {rep['headroom_px_min']} px, margin min "
           f"{rep['margin_px_min']} px" + (f", outside {', '.join(rep['outside'][:6])}" if rep["outside"] else ""))
    (log or (lambda *a: print(*a, flush=True)))(msg)
    return rep


# ---------------------------------------------------------------- lens character
def _focus_distance(cam, frame):
    """Focus distance at `frame`: the DOF focus object's, the fixed DOF distance, or (no DOF) the Track To
    target's."""
    from . import track
    d = cam.data.dof
    ob = d.focus_object if d.use_dof else next((c.target for c in cam.constraints
                                                 if c.type in ("TRACK_TO", "DAMPED_TRACK") and c.target), None)
    if ob is None:
        return d.focus_distance
    m = track.matrix_at(ob, frame)
    p = m @ (sum((Vector(c) for c in ob.bound_box), Vector()) / 8) if ob.type == "MESH" else m.translation
    return (track.matrix_at(cam, frame).translation - p).length


def breathe(scene=None, amount=0.015, near=1.0, far=100.0, cam=None):
    """Lens breathing: the focal length grows by up to `amount` (fraction) as the focus distance comes down to
    `near` m (log scale), unchanged at `far` m and beyond. Rewrites the lens keys: call it once the focus target
    is set (finalize() does, and rescales the screen tracks already recorded). Returns {frame: factor}."""
    sc = scene or bpy.context.scene
    cam = cam or sc.camera
    from . import track
    fcs = track.fcurves(cam.data)
    fc = fcs.find("lens") if fcs is not None else None
    if fc is None:
        for f in range(sc.frame_start, sc.frame_end + 1):
            cam.data.keyframe_insert("lens", frame=f)
        fc = track.fcurves(cam.data).find("lens")
    span = math.log(far / near)
    factors = {}
    for kp in fc.keyframe_points:
        d = _focus_distance(cam, kp.co[0])
        s = 1.0 + amount * min(1.0, max(0.0, math.log(far / max(d, 1e-3)) / span))
        kp.co[1] *= s
        kp.handle_left[1] *= s
        kp.handle_right[1] *= s
        factors[int(round(kp.co[0]))] = s
    fc.update()
    if factors:
        print(f"[camera] lens breathing (up to {amount:+.1%}): focal length x{min(factors.values()):.4f} .. "
              f"x{max(factors.values()):.4f}", flush=True)
    return factors


def _rescale_tracks(scene, factors):
    """Screen tracks recorded before breathe(): a focal length x s is a zoom about the frame centre, so offsets
    from the centre and radii scale by s (exact for an unshifted camera)."""
    raw = scene.get("worldkit_tracks")
    if not raw or not factors:
        return
    data = json.loads(raw)
    for tr in data.values():
        for f, v in tr.get("frames", {}).items():
            s = factors.get(int(f))
            if s is None or v[0] is None:
                continue
            v[0], v[1], v[3] = round(0.5 + (v[0] - 0.5) * s, 5), round(0.5 + (v[1] - 0.5) * s, 5), round(v[3] * s, 1)
            v[4] = bool(0 <= v[0] <= 1 and 0 <= v[1] <= 1)
    scene["worldkit_tracks"] = json.dumps(data)


STREAK_TAG = "worldkit_streak"


def _set(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
        attr = n.lower().replace(" ", "_")
        if hasattr(node, attr):
            setattr(node, attr, value)
            return True
    return False


def remove_streak(scene=None):
    """Take out what streak() inserted, relinking its input to its outputs."""
    sc = scene or bpy.context.scene
    nt = sc.node_tree
    if nt is None:
        return
    first = next((n for n in nt.nodes if n.get(STREAK_TAG) and n.get("streak_in")), None)
    last = next((n for n in nt.nodes if n.get(STREAK_TAG) and n.get("streak_out")), None)
    src = first.inputs["Image"].links[0].from_socket if first is not None and first.inputs["Image"].links else None
    dst = [lk.to_socket for lk in last.outputs[0].links if not lk.to_node.get(STREAK_TAG)] if last is not None else []
    for n in [n for n in nt.nodes if n.get(STREAK_TAG)]:
        nt.nodes.remove(n)
    if src is not None:
        for s in dst:
            nt.links.new(src, s)


def streak(scene=None, strength=0.25, threshold=1.0, tint=(0.55, 0.72, 1.0), fade=0.95, quality="MEDIUM"):
    """Anamorphic look: horizontal streaks on the highlights (compositor Glare, 2 streaks at 0 deg; runs on the
    GPU compositor), tinted (blue, like coated anamorphic glass) and added over the image at `strength`.
    Inserted just before the Composite output, so it comes after anything already there; worldkit.atmosphere
    inserts its haze right after the render layer, so the streaks come after the haze whichever runs first.
    Calling it again replaces it."""
    sc = scene or bpy.context.scene
    sc.use_nodes = True
    nt = sc.node_tree
    remove_streak(sc)
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"), None) or nt.nodes.new("CompositorNodeRLayers")
    comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None)
    if comp is None:
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    src = comp.inputs["Image"].links[0].from_socket if comp.inputs["Image"].links else rl.outputs["Image"]
    viewers = [lk.to_socket for lk in src.links if lk.to_node.bl_idname == "CompositorNodeViewer"]
    made = []

    def new(kind, **props):
        n = nt.nodes.new(kind)
        n[STREAK_TAG] = True
        n.location = (comp.location.x - 600 + 200 * len(made), comp.location.y - 300)
        for k, v in props.items():
            setattr(n, k, v)
        made.append(n)
        return n
    g = new("CompositorNodeGlare")
    g["streak_in"] = True
    g.glare_type = "STREAKS"
    for names, val in ((("Streaks", "streaks"), 2), (("Streaks Angle", "angle_offset"), 0.0), (("Fade", "fade"), fade),
                       (("Highlights Threshold", "Threshold", "threshold"), threshold)):
        _set(g, names, val)
    if hasattr(g, "quality"):
        g.quality = quality
    nt.links.new(src, g.inputs["Image"])
    if "Glare" in g.outputs:                                  # Blender 4.5: the glare alone, tinted and added
        _set(g, ("Strength",), 1.0)
        tn = new("CompositorNodeMixRGB", blend_type="MULTIPLY")
        tn.inputs[0].default_value = 1.0
        nt.links.new(g.outputs["Glare"], tn.inputs[1])
        tn.inputs[2].default_value = (*tint, 1.0)
        out = new("CompositorNodeMixRGB", blend_type="ADD")
        out.inputs[0].default_value = strength
        nt.links.new(src, out.inputs[1])
        nt.links.new(tn.outputs[0], out.inputs[2])
    else:                                                     # older Glare: its own mix (-1 image .. 1 glare)
        _set(g, ("mix",), -1.0 + 2.0 * min(1.0, strength))
        out = g
    out["streak_out"] = True
    nt.links.new(out.outputs[0], comp.inputs["Image"])
    for s in viewers:
        nt.links.new(out.outputs[0], s)
    print(f"[camera] anamorphic streak (strength {strength}, threshold {threshold}, {len(made)} nodes)", flush=True)
    return out


def finalize(scene=None, log=None, window=None, rule="thirds", safe=SAFE):
    """After the camera is animated and the hero registered (worldkit.shot calls it after `after_camera`): apply
    the Path's lens options (breathing, streak) and log frame_check() for every recorded screen track.
    window: (t0, t1) s for the framing numbers (e.g. an overlay ring's window). Returns {track: numbers}."""
    sc = scene or bpy.context.scene
    say = log or (lambda *a: print(*a, flush=True))
    opts = json.loads(sc.get("worldkit_camera", "{}"))
    if opts.get("breathing") and sc.camera is not None:
        near, far = opts.get("breathing_range") or (1.0, 100.0)
        _rescale_tracks(sc, breathe(sc, opts["breathing"], near, far))
    if opts.get("streak"):
        streak(sc, **(opts["streak"] if isinstance(opts["streak"], dict) else {}))
    rep = {}
    for name in json.loads(sc.get("worldkit_tracks", "{}")):
        rep[name] = frame_check(sc, name, rule, safe, window=window, log=say)
    if rep:
        sc["worldkit_framing"] = json.dumps(rep)
    subj = json.loads(sc.get("worldkit_subjects", "[]") or "[]")
    if subj and sc.camera is not None:                        # subjects that must stay whole in frame
        for name, r in subjects_check(sc, subj, range(sc.frame_start, sc.frame_end + 1, 5)).items():
            say(f"[frame] subject {name}: " + ("not in the scene" if r["share"] is None else
                f"whole in frame on {100 * r['share']:.0f} % of frames (worst {100 * r['worst']:.0f} % of its "
                f"outline)" + (f", cut on {', '.join(r['frames_cut'][:6])}" if r["frames_cut"] else "")))
    return rep
