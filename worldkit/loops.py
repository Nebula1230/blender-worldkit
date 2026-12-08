"""Seamless loops: a video whose last frame runs straight into its first (Reels / TikTok auto-replay).

    from worldkit import loops
    N = 1680                                                   # frames in the loop (70 s at 24 fps)
    rig, cam = loops.ring_camera(scene, radius=15.3, frames=N, height=1.6, lens=24)   # one turn per loop
    rig, cam = loops.ring_camera(scene, 17.5, N, speed=loops.ring_speed(rooms=11),   # eases into each room, surges
                                 looks=[{"at": 0.83, "width": 0.05}])                # through its door, looks back once
    f = loops.ring_frame_at(rig, 3 / 11)                       # the frame the camera reaches room 3's centre
    loops.keys(boulder, "location", 2, [(1, 0.0), (f, 4.0)], N)  # a set piece keyed on it, repeating every N
    ph = loops.phase_driver(obj, "location", 2, N, "0.4*sin(p)")                      # any value, periodic in N
    g = loops.loop_noise(N)                                    # shader group: noise that repeats every N frames
    w = loops.window(centre=0.0, width=0.5)                   # 0..1 around phase 0 (a room's peak)
    loops.ring_follower(rig, crane, 15.3, ahead=1.6, height=1.5, N=N, bob="0.1*sin(p*35)")  # always in frame
    loops.mark(scene, N)                                       # sceneqa then proves frame start == start + N
    rows = loops.check(scene, N)                               # [(what, value at start, value at start+N)]

The rule (the engine's perfect-loop skill): frame start + N equals frame start, and only frames start .. start+N-1 are
rendered. A video whose frame N is a copy of frame 1 shows that pose twice: a hitch on every replay.
Everything that moves must be periodic in N: keyframes LINEAR with a Cycles modifier, drivers of `p` (the loop
phase, 0..2pi), noise through loop_noise (a cross-fade of two noise fields, the standard looping trick: the Ocean
modifier and plain animated noise never come back to their start).
"""
import json
import math

TAU = 2.0 * math.pi


def phase(frame, N, start=1):
    """Loop phase in radians, 0 at `start`, 2pi at start + N."""
    return TAU * ((frame - start) % N) / N


def _linear_cyclic(idb, path, index, keys):
    """Keys [(frame, value)] on idb.path[index], LINEAR, repeated forever (Cycles modifier, with offset)."""
    for f, v in keys:
        if index is None:
            setattr(idb, path, v)
            idb.keyframe_insert(path, frame=f)
        else:
            getattr(idb, path)[index] = v
            idb.keyframe_insert(path, index=index, frame=f)
    ad = idb.animation_data if hasattr(idb, "animation_data") else idb.id_data.animation_data
    for fc in ad.action.fcurves:
        if fc.data_path.endswith(path) and (index is None or fc.array_index == index):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            if not any(m.type == "CYCLES" for m in fc.modifiers):
                m = fc.modifiers.new("CYCLES")
                m.mode_before = m.mode_after = "REPEAT_OFFSET"


def _keys_cyclic(idb, path, index, keys):
    """Many keys [(frame, value)] on idb.path[index] at once (foreach_set), LINEAR, repeated with offset forever: a
    sampled curve (a speed profile integrated frame by frame) that loops. The first key goes in through
    keyframe_insert, so the action and its slot are bound to idb as Blender expects (4.4+ slotted actions)."""
    f0, v0 = keys[0]
    getattr(idb, path)[index] = v0
    idb.keyframe_insert(path, index=index, frame=f0)
    fc = next(c for c in idb.animation_data.action.fcurves if c.data_path == path and c.array_index == index)
    fc.keyframe_points.add(len(keys) - 1)
    fc.keyframe_points.foreach_set("co", [c for k in keys for c in k])
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
    fc.update()
    if not any(m.type == "CYCLES" for m in fc.modifiers):
        m = fc.modifiers.new("CYCLES")
        m.mode_before = m.mode_after = "REPEAT_OFFSET"
    return fc


def ring_speed(rooms, slow=0.45, fast=1.6, offset=0.0):
    """A breathing speed for ring_camera(speed=): `rooms` slow-downs per lap, the slowest at ring positions
    offset + k/rooms (0..1; put each room's set piece there), the fastest half-way between (the doorways). slow / fast
    are relative (only their ratio matters: ring_camera keeps one lap per loop). Returns v(u), u = loop position."""
    if not (0 < slow < fast):
        raise ValueError(f"ring_speed: need 0 < slow ({slow}) < fast ({fast})")
    c, a = (fast + slow) / 2.0, (fast - slow) / 2.0
    return lambda u: c - a * math.cos(TAU * rooms * (u - offset))


def stop(at, width, depth=0.92):
    """A speed factor that dips to 1 - depth at ring position `at` over `width` (0..1, cosine-shaped): a pause in a
    ring_camera (a look back, a held moment). Multiply it into a speed: speed=lambda u: v(u) * stop(...)(u)."""
    if not (0 < width < 1) or not (0 <= depth < 1):
        raise ValueError(f"stop: width {width} in (0, 1), depth {depth} in [0, 1)")

    def f(u):
        d = ((u - at + 0.5) % 1.0) - 0.5
        return 1.0 if abs(d) >= width / 2 else 1.0 - depth * 0.5 * (1.0 + math.cos(TAU * d / width))
    return f


def ring_angles(frames, speed, samples=16):
    """The ring angle (0..2pi) at each frame 0..frames of one lap travelled at speed v(u), u = position round the
    ring (0..1, v > 0, the speed *at that place*: slow in a room, fast in a doorway): time per step 1/v integrated
    (`samples` steps per frame), scaled so the lap takes exactly `frames` frames, then inverted frame by frame."""
    n = frames * samples
    vs = [float(speed(j / n)) for j in range(n + 1)]
    if min(vs) <= 0:
        raise ValueError("ring speed must stay > 0 (a camera that stops or reverses never closes its lap)")
    T = [0.0]
    for j in range(n):
        T.append(T[-1] + 0.5 * (1.0 / vs[j] + 1.0 / vs[j + 1]))
    scale = frames / T[-1]
    T = [t * scale for t in T]
    out, j = [], 0
    for f in range(frames + 1):
        while j < n and T[j + 1] < f:
            j += 1
        t0, t1 = T[j], T[min(j + 1, n)]
        x = 0.0 if t1 == t0 else min(1.0, max(0.0, (f - t0) / (t1 - t0)))
        out.append(TAU * (j + x) / n)
    out[0], out[-1] = 0.0, TAU
    return out


def _smooth01(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def look_yaw(u, looks):
    """Yaw (radians) added to a ring camera's view at ring position u (0..1) by its `looks` (see ring_camera)."""
    y = 0.0
    for lk in looks:
        w = float(lk["width"])
        y += TAU * float(lk.get("turns", 1.0)) * _smooth01((u - (float(lk["at"]) - w / 2)) / w)
    return y


def ring_camera(scene, radius, frames, start=1, height=1.6, lens=24.0, look_ahead_deg=12.0, tilt_deg=0.0,
                clockwise=False, name="loop", speed=None, looks=()):
    """A camera travelling once round a circle of `radius` (centre at the origin) in `frames` frames, looking along
    the corridor (a target `look_ahead_deg` further on): an empty at the centre turns 360 degrees from `start` to
    `start + frames` (cyclic), the camera and its target are its children. Returns (rig empty, camera).

    speed: v(u), u = position round the ring 0..1 (e.g. ring_speed(rooms=11)): the lap is keyed frame by frame from
    it, so the camera eases into each room and surges through its door, and still closes the lap in exactly `frames`.
    looks: [{"at": u, "width": w, "turns": 1, "hold": 0.92}]: the view turns `turns` full turns (negative = the other
    way) round the camera's own vertical axis while it crosses ring positions at-w/2 .. at+w/2 (a look back that comes
    all the way round, so the loop still closes); the travel slows to 1 - hold there (0 = no pause).
    rig["wk_ring_angles"]: the angle at each frame, for ring_frame_at() (sound marks, set pieces on the camera)."""
    import bpy
    looks = [dict(lk) for lk in looks]
    for lk in looks:
        w = float(lk["width"])
        if not (0 < lk["at"] - w / 2 and lk["at"] + w / 2 < 1):
            raise ValueError(f"look {lk}: at +- width/2 must stay inside (0, 1) (no look across the loop's seam)")
    rig = bpy.data.objects.new(f"{name}_rig", None)
    scene.collection.objects.link(rig)
    cam = bpy.data.objects.new(f"{name}_cam", bpy.data.cameras.new(f"{name}_cam"))
    scene.collection.objects.link(cam)
    tgt = bpy.data.objects.new(f"{name}_target", None)
    scene.collection.objects.link(tgt)
    sgn = -1.0 if clockwise else 1.0
    a = math.radians(look_ahead_deg) * sgn
    cam.location = (radius, 0.0, height)
    tpos = (radius * math.cos(a), radius * math.sin(a), height + math.tan(math.radians(tilt_deg)) * radius * abs(a))
    tgt.location = tpos
    for o in (cam, tgt):
        o.parent = rig
    if looks:                                       # the target rides a pivot on the camera: turning it turns the view
        piv = bpy.data.objects.new(f"{name}_look", None)
        scene.collection.objects.link(piv)
        piv.parent, piv.location, piv.rotation_mode = rig, cam.location, "XYZ"
        tgt.parent = piv
        tgt.location = (tpos[0] - radius, tpos[1], tpos[2] - height)
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    cam.data.lens = lens
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 24.0
    cam.data.clip_start, cam.data.clip_end = 0.05, 500.0
    rig.rotation_mode = "XYZ"
    holds = [stop(lk["at"], min(0.98, 1.3 * float(lk["width"])), float(lk.get("hold", 0.92)))
             for lk in looks if float(lk.get("hold", 0.92)) > 0]
    angles = None
    if speed is None and not looks:                 # constant speed: two keys (unchanged for existing videos)
        _linear_cyclic(rig, "rotation_euler", 2, [(start, 0.0), (start + frames, sgn * TAU)])
    else:
        v = speed or (lambda u: 1.0)
        vel = (lambda u: v(u) * math.prod(h(u) for h in holds)) if holds else v
        angles = ring_angles(frames, vel)
        _keys_cyclic(rig, "rotation_euler", 2, [(start + f, sgn * th) for f, th in enumerate(angles)])
        rig["wk_ring_angles"] = angles
    if looks:
        _keys_cyclic(piv, "rotation_euler", 2,
                     [(start + f, sgn * look_yaw(th / TAU, looks)) for f, th in enumerate(angles)])
    scene.camera = cam
    rig["wk_loop"] = frames
    return rig, cam


def ring_frame_at(rig, u):
    """The frame (float) at which a ring_camera rig reaches ring angle u * 2pi (u = 0..1 round the ring, e.g. a
    room's centre k / rooms): sound marks and set pieces timed on the camera when it breathes (speed=)."""
    N = int(rig["wk_loop"])
    fc = rig.animation_data.action.fcurves.find("rotation_euler", index=2)
    start = fc.keyframe_points[0].co[0]
    ang = [abs(a) for a in (rig.get("wk_ring_angles") or [])]
    target = TAU * (u % 1.0)
    if not ang:
        return start + N * (u % 1.0)
    for f in range(N):
        a0, a1 = ang[f], ang[f + 1]
        if a0 <= target <= a1:
            return start + f + (0.0 if a1 == a0 else (target - a0) / (a1 - a0))
    return start + N


def keys(idb, path, index, frame_values, N, start=1, ease=True):
    """A keyed action that repeats every N frames: [(frame, value)] on idb.path[index] (index None for a scalar),
    plus the value at `start` copied to start + N if missing, Bezier eased (ease=False: LINEAR), Cycles modifier
    REPEAT (no offset: the value comes back). A set piece timed on the camera (ring_frame_at): a boulder reaching the
    top as we pass, a branch lifting, a door opening. Refuses keys outside start .. start+N or a value that does not
    come back at start + N."""
    kv = sorted((float(f), v) for f, v in frame_values)
    if kv[0][0] < start or kv[-1][0] > start + N:
        raise ValueError(f"keys {getattr(idb, 'name', idb)}.{path}: frames must stay in {start}..{start + N}")
    first = next((v for f, v in kv if f == start), None)
    if first is None:
        raise ValueError(f"keys {getattr(idb, 'name', idb)}.{path}: give the value at the loop start ({start})")
    last = next((v for f, v in kv if f == start + N), None)
    if last is None:
        kv.append((float(start + N), first))
    elif abs(float(last) - float(first)) > TOL:
        raise ValueError(f"keys {getattr(idb, 'name', idb)}.{path}: value at {start + N} ({last}) != at {start} "
                         f"({first}): a loop must come back")
    for f, v in kv:
        if index is None:
            setattr(idb, path, v)
            idb.keyframe_insert(path, frame=f)
        else:
            getattr(idb, path)[index] = v
            idb.keyframe_insert(path, index=index, frame=f)
    act = idb.animation_data.action
    for fc in act.fcurves:
        if fc.data_path == path and (index is None or fc.array_index == index):
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER" if ease else "LINEAR"
            if not any(m.type == "CYCLES" for m in fc.modifiers):
                fc.modifiers.new("CYCLES")
            return fc
    return None


def window(centre, width, power=2, delay=0.0):
    """Driver expression (in the loop phase p) that is 0 except within +-`width` radians of phase `centre` (+delay),
    rising smoothly to 1 there: a room's transformation that peaks as a ring camera passes its centre."""
    cw = math.cos(width)
    return f"max(0, (cos(p - {centre + delay:.6f}) - {cw:.6f}) / {1 - cw:.6f})**{power}"


def ring_follower(rig, obj, radius, ahead=1.5, height=1.5, N=None, start=1, bob=None, sway=None, clockwise=False):
    """Make `obj` ride the ring camera's rig `ahead` metres in front of the camera (a companion always in frame: a
    bird, a drone, a paper crane), at `height`, facing along the path (its local +Y forward). bob / sway: drivers
    of the loop phase p for its local height / sideways offset, e.g. "0.08*sin(p*36)" (integer multiples of p keep
    the loop). Returns obj."""
    sgn = -1.0 if clockwise else 1.0
    a = sgn * ahead / radius
    obj.parent = rig
    obj.location = (radius * math.cos(a), radius * math.sin(a), height)
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (0.0, 0.0, a + (0.0 if not clockwise else math.pi))
    if N is not None and bob:
        driver(obj, "location", 2, N, f"{height:.4f} + {bob}", start)
    if N is not None and sway:                                  # sideways = radial in the rig's frame
        driver(obj, "location", 0, N, f"{radius * math.cos(a):.4f} + {math.cos(a):.5f}*({sway})", start)
        driver(obj, "location", 1, N, f"{radius * math.sin(a):.4f} + {math.sin(a):.5f}*({sway})", start)
    return obj


def driver(idb, path, index, N, expr, start=1):
    """A driver on idb.path[index] = expr, where `p` is the loop phase (0..2pi over N frames) and `frame` the frame:
    e.g. "0.4*sin(p)", "abs(sin(p*4+1.3))". Periodic by construction when expr only uses p."""
    fc = idb.driver_add(path, index) if index is not None else idb.driver_add(path)
    d = fc.driver
    d.type = "SCRIPTED"
    d.expression = loop_expr(expr, N, start)
    return fc


def loop_expr(expr, N, start=1):
    """`expr` with the loop phase p written out: a "simple expression" (sin, cos, frame...) that Blender evaluates
    without Python, so it also runs where auto-run scripts are off (background renders). Keep expr periodic in p
    (trigonometry of p), e.g. "0.4*sin(p)", "abs(sin(2*p+1.3))"."""
    import re
    return re.sub(r"\bp\b", f"(6.283185307179586*(frame-{start})/{N})", expr)


phase_driver = driver


def flicker(seed=0, depth=0.85, spikes=3, laps=(9, 31), sharp=80):
    """Expression of the loop phase p for a failing fluorescent tube: 1 most of the time, dropping by up to `depth`
    in `spikes` brief stutters per pass of each of a few integer frequencies (seeded, so every fixture differs;
    integer laps: periodic). Multiply a light's energy or an emission strength by it."""
    import random
    rnd = random.Random(seed)
    terms = [f"max(0, sin(p*{rnd.randint(*laps)} + {rnd.uniform(0, 6.283):.3f}))**{int(sharp)}"
             for _ in range(int(spikes))]
    return f"(1 - {depth:.3f}*min(1, {' + '.join(terms)}))"


def waver(seed=0, depth=0.18, laps=(11, 29)):
    """Expression of the loop phase p for a living flame (a candle, an oil lamp): between 1 - depth and 1, a soft
    beat of two integer frequencies (seeded phases, so every flame differs; integer laps: periodic). Multiply a
    light's energy by it. (flicker is a failing tube's stutter: sharp drops, not this.)"""
    import random
    r = random.Random(seed)
    a, b = laps
    return (f"(1 - {depth:.4f}*(0.5 + 0.5*sin(p*{int(a)} + {r.uniform(0, 6.283):.3f})"
            f"*sin(p*{int(b)} + {r.uniform(0, 6.283):.3f})))")


def loop_noise(N, start=1, name=None):
    """Shader node group "wk_loop_noise_<N>": inputs Vector, Scale, Detail, Roughness; outputs Fac, Color. Two 4D noise
    fields, W = t and W = t - 1 (t = loop position 0..1), cross-faded by t: equal at both ends of the loop, so the
    pattern moves and comes back exactly. Its clock is a keyed Value node (LINEAR, cyclic: 0 at start, 1 at start+N)."""
    import bpy
    name = name or f"wk_loop_noise_{N}"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    io = ng.interface
    for nm, kind, dv in (("Vector", "NodeSocketVector", None), ("Scale", "NodeSocketFloat", 5.0),
                         ("Detail", "NodeSocketFloat", 2.0), ("Roughness", "NodeSocketFloat", 0.5),
                         ("Speed", "NodeSocketFloat", 1.0)):
        s = io.new_socket(nm, in_out="INPUT", socket_type=kind)
        if dv is not None:
            s.default_value = dv
    io.new_socket("Fac", in_out="OUTPUT", socket_type="NodeSocketFloat")
    io.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    N_, L = ng.nodes, ng.links
    gi, go = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput")
    clock = N_.new("ShaderNodeValue")
    clock.name = clock.label = "wk_loop_clock"
    _linear_cyclic(clock.outputs[0], "default_value", None, [(start, 0.0), (start + N, 1.0)])
    mul = N_.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L.new(clock.outputs[0], mul.inputs[0])
    L.new(gi.outputs["Speed"], mul.inputs[1])
    sub = N_.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    L.new(mul.outputs[0], sub.inputs[0])
    L.new(gi.outputs["Speed"], sub.inputs[1])
    outs = []
    for w in (mul.outputs[0], sub.outputs[0]):
        nz = N_.new("ShaderNodeTexNoise")
        nz.noise_dimensions = "4D"
        L.new(gi.outputs["Vector"], nz.inputs["Vector"])
        L.new(gi.outputs["Scale"], nz.inputs["Scale"])
        L.new(gi.outputs["Detail"], nz.inputs["Detail"])
        L.new(gi.outputs["Roughness"], nz.inputs["Roughness"])
        L.new(w, nz.inputs["W"])
        outs.append(nz)
    for out in ("Fac", "Color"):
        mx = N_.new("ShaderNodeMix")
        mx.data_type = "FLOAT" if out == "Fac" else "RGBA"
        L.new(clock.outputs[0], mx.inputs["Factor"])
        if out == "Fac":
            L.new(outs[0].outputs["Fac"], mx.inputs["A"])
            L.new(outs[1].outputs["Fac"], mx.inputs["B"])
        else:
            L.new(outs[0].outputs["Color"], mx.inputs[6])
            L.new(outs[1].outputs["Color"], mx.inputs[7])
        L.new(mx.outputs[0] if out == "Fac" else mx.outputs[2], go.inputs[out])
    ng["wk_loop"] = N
    return ng


def mark(scene, N, start=1):
    """Declare the scene a loop of N frames from `start`: renders stop at start + N - 1, sceneqa checks it,
    scene.json carries it (post/retime.py wraps its in-betweens and shutter across the seam)."""
    scene.frame_start, scene.frame_end = start, start + N - 1
    scene["wk_loop"] = json.dumps({"frames": N, "start": start})


TOL = 1e-3          # metres / radians / units: float32 geometry-node maths is not bit-exact after a full lap


def _driver_value(fc, f):
    """A simple-expression driver of `frame` evaluated at frame f (None when it reads other variables)."""
    d = fc.driver
    if d.type != "SCRIPTED" or len(d.variables):
        return None
    env = {k: getattr(math, k) for k in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "exp", "log",
                                           "floor", "ceil", "pi", "radians", "degrees", "fmod")}
    env.update(abs=abs, min=min, max=max, pow=pow, round=round, int=int, frame=float(f))
    try:
        return float(eval(d.expression, {"__builtins__": {}}, env))
    except Exception:                                    # noqa: BLE001
        return None


def _snapshot(scene, f):
    import bpy
    scene.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for inst in dg.object_instances:
        ob = inst.object
        key = f"{inst.parent.original.name if inst.is_instance and inst.parent else ''}>{ob.original.name}"
        vals = [v for row in inst.matrix_world for v in row]
        if ob.type == "MESH" and (ob.original.modifiers or ob.original.animation_data):
            me = ob.data
            n = len(me.vertices)
            step = max(1, n // 400) if n else 1
            vals += [c for i in range(0, n, step) for c in me.vertices[i].co]
        if ob.type == "CAMERA":
            vals.append(ob.data.lens)
        out.setdefault(key, []).append(vals)
    values = {}
    for idb in (list(bpy.data.materials) + list(bpy.data.node_groups) + list(bpy.data.worlds) + list(bpy.data.lights)
                + list(bpy.data.shape_keys)):                    # shape keys: a fold, a blink, a morph
        nt = getattr(idb, "node_tree", None)
        for a in (getattr(idb, "animation_data", None), getattr(nt, "animation_data", None)):
            if a is None:
                continue
            for fc in list(a.action.fcurves if a.action else []):
                if any(m.type == "CYCLES" and m.mode_after == "REPEAT_OFFSET" for m in fc.modifiers):
                    continue                      # a clock or a turn: progresses on purpose, its effect is checked
                values[f"{idb.name}:{fc.data_path}[{fc.array_index}]"] = fc.evaluate(f)
            for fc in a.drivers:
                v = _driver_value(fc, f)
                if v is not None:
                    values[f"{idb.name}:{fc.data_path}[{fc.array_index}]"] = v
    return out, values


def _differs(a, b, tol=TOL):
    if a is None or b is None or len(a) != len(b):
        return True
    for x, y in zip(a, b):
        if len(x) != len(y) or any(abs(p - q) > tol for p, q in zip(x, y)):
            return True
    return False


def check(scene=None, N=None, start=None):
    """What differs between frame start and start + N (object and instance transforms, deforming / generated mesh
    samples, camera lens, animated material / world / light values): [] for a true loop. Restores the frame."""
    import bpy
    sc = scene or bpy.context.scene
    if N is None:
        spec = json.loads(sc.get("wk_loop", "{}") or "{}")
        N, start = spec.get("frames"), spec.get("start", 1)
        if not N:
            return []
    start = sc.frame_start if start is None else start
    keep = sc.frame_current
    a, av = _snapshot(sc, start)
    b, bv = _snapshot(sc, start + N)
    sc.frame_set(keep)
    rows = []
    for k in sorted(set(a) | set(b)):
        if _differs(a.get(k), b.get(k)):
            ma = max((abs(p - q) for x, y in zip(a.get(k) or [], b.get(k) or []) for p, q in zip(x, y)), default=None)
            rows.append((k, "missing" if k not in a else f"{len(a[k])} item(s)",
                         "missing" if k not in b else f"max difference {ma:.4g}" if ma is not None else "changed"))
    for k in sorted(set(av) | set(bv)):
        x, y = av.get(k), bv.get(k)
        if x is None or y is None or abs(x - y) > TOL:
            rows.append((k, x, y))
    return rows
