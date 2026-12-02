"""Scripted actions: one person doing one thing to a target while the narration says it, built on the agents
already in the scene, and tagged so every build checks the actor is seen while the action plays.

    from worldkit import actions, agents as AG
    t = actions.cue("reel.json", "wetsand+0.2")              # a reel.json time expression -> seconds
    pr = AG.person("stroll", loc, facing, parent=sledge_grp, speed=0.45, travel=False)   # walks with the sledge
    act = actions.pour(pr, (x, y, 0.0), t, t_end, hand="Left", vessel=jar_mesh, wet=wet_material)
    # act: {"vessel", "lip", "stream", "trail"}; pr["wk_actor"] = "pour" over [t, t_end]

pour(): a vessel follows the actor's hand (an agent's measured grip, through agents.hand_anchor; any other object:
a fixed `hold_local` point), tips toward the target at t0 and back after t1; a falling stream runs from the
vessel's lip (hooked, it follows the hand) to the target on the ground; optionally a wet trail grows on the ground
from where the pour starts to wherever the target is carried (a target given in a moving parent's space: a
sledge's nose). Nothing is simulated: constraints, hooks and keys only.

Guard (sceneqa provider, registered on import): `actor_unseen` when a tagged actor is out of frame, not rendered
or under `MIN_HEIGHT` of the frame tall on more than 40 % of its window; `action_hidden` when the action's own parts
(vessel, stream) are not rendered in the middle of the window.
"""
import json
import math
import os

try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:                                     # pure parts (tests) run without Blender
    bpy = Matrix = Vector = None

G = 9.81
MIN_HEIGHT = 0.05                                       # an actor shorter than this share of the frame does not read
MIN_SHARE = 0.6                                         # ...and must be seen on at least this share of its window
EDGE = 0.02                                             # frame margin (share of the frame) an actor must be inside


def log(*a):
    print("[actions]", *a, flush=True)


# ---------------------------------------------------------------- pure parts
def cue(spec, expr):
    """A reel.json time expression ("wetsand", "wetsand+0.2", "land.end-0.3", 12.5) -> seconds on the reel clock,
    from the spec's shot order and durations (the planned starts; post/reelspec.when semantics). `spec`: a path or
    the loaded dict."""
    d = json.load(open(spec)) if isinstance(spec, str) else spec
    starts, durs, t = {}, {}, 0.0
    for s in d["shots"]:
        starts[s["id"]], durs[s["id"]] = t, float(s["dur"])
        t += float(s["dur"])
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "post", "reelspec.py")
    sp = importlib.util.spec_from_file_location("_wk_reelspec", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.when(expr, starts, durs, t)


def stream_points(lip, target, n=7):
    """Points of water falling from `lip` onto `target` (x, y, z): it leaves the lip with the horizontal speed that
    lands it on the target and falls under gravity, so the arc steepens toward the ground (x linear, z quadratic in
    the fall time). n >= 2 points, first = lip, last = target."""
    n = max(2, int(n))
    (x0, y0, z0), (x1, y1, z1) = lip, target
    h = z0 - z1
    out = []
    for k in range(n):
        u = k / (n - 1)
        out.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, z0 - h * u * u))
    return out


def fall_time(lip, target):
    """Seconds the water takes from the lip to the target (free fall over the height difference)."""
    return math.sqrt(max(0.0, 2.0 * (lip[2] - target[2]) / G))


def lean(direction, tilt_deg):
    """Euler XYZ (radians) turning a vessel whose mouth is +Z so it leans `tilt_deg` from upright toward the
    horizontal `direction` (x, y): Rz(yaw) @ Rx(-tilt)."""
    yaw = math.atan2(-direction[0], direction[1])
    return (-math.radians(tilt_deg), 0.0, yaw)


def mouth_dir(direction, tilt_deg):
    """Unit vector of the vessel's axis (base -> mouth) after lean(direction, tilt_deg)."""
    dx, dy = direction[0], direction[1]
    L = math.hypot(dx, dy) or 1.0
    a = math.radians(tilt_deg)
    return (math.sin(a) * dx / L, math.sin(a) * dy / L, math.cos(a))


def side_axis(direction):
    """The vessel's lateral axis after lean(direction, ...): horizontal, perpendicular to `direction` (its local +X)."""
    yaw = math.atan2(-direction[0], direction[1])
    return (math.cos(yaw), math.sin(yaw), 0.0)


def radius_at(points, z, band=0.03):
    """A lathe vessel's radius at height z: the widest of its points (x, y, z) within `band` of z (0 if none)."""
    rs = [math.hypot(p[0], p[1]) for p in points if abs(p[2] - z) <= band]
    return max(rs) if rs else 0.0


def palm_side(center, hold, direction):
    """+1 / -1: which way along side_axis(direction) the vessel sits off the palm, so its axis is outward of the
    hand (away from the actor's centre line at `center`) and the vessel never runs through the body."""
    ax = side_axis(direction)
    v = (hold[0] - center[0]) * ax[0] + (hold[1] - center[1]) * ax[1]
    return 1.0 if v >= 0 else -1.0


def tilt_keys(t0, t1, tilt, rest=8.0, ramp=0.5):
    """[(time, tilt_deg)] of a vessel: carried nearly upright, tipped to `tilt` over `ramp` s ending at t0 (the
    water flows from t0), held to t1, back up over `ramp` s."""
    return [(t0 - ramp, rest), (t0, tilt), (t1, tilt), (t1 + ramp, rest)]


def trail_keys(points, times, min_len=0.3, back=0.0):
    """Wet trail lengths along the target's path: [(time, length)] from the target's start, measured along the
    start -> end direction (never shrinking, at least `min_len`), plus `back` m behind the start. points: target
    positions (x, y) at `times`. Returns (direction (x, y), keys)."""
    (x0, y0), (x1, y1) = points[0][:2], points[-1][:2]
    L = math.hypot(x1 - x0, y1 - y0)
    d = ((x1 - x0) / L, (y1 - y0) / L) if L > 1e-6 else (0.0, 1.0)
    keys, best = [], 0.0
    for p, t in zip(points, times):
        best = max(best, (p[0] - x0) * d[0] + (p[1] - y0) * d[1])
        keys.append((t, back + max(min_len, best)))
    return d, keys


def actor_verdict(samples, min_share=MIN_SHARE, min_height=MIN_HEIGHT):
    """Is an actor seen while its action plays? samples: [dict(frame, in_frame, rendered, height)] (height: share
    of the frame height). Returns
    (ok, share seen, the frames where it is not seen, why: "out of frame" | "not rendered" | "too small")."""
    if not samples:
        return True, 1.0, [], ""
    bad, why = [], {}
    for s in samples:
        if not s["rendered"]:
            w = "not rendered"
        elif not s["in_frame"]:
            w = "out of frame"
        elif s["height"] < min_height:
            w = "too small"
        else:
            continue
        bad.append(s["frame"])
        why[w] = why.get(w, 0) + 1
    share = 1.0 - len(bad) / len(samples)
    return share >= min_share, share, bad, max(why, key=why.get) if why else ""


# ---------------------------------------------------------------- Blender parts
def _local_matrix(ob):
    return Matrix.LocRotScale(ob.location, ob.rotation_euler.to_quaternion(), ob.scale)


def _link(ob, like):
    for c in (like.users_collection if like is not None else ()) or (bpy.context.scene.collection,):
        c.objects.link(ob)
    return ob


def _empty(name, parent, like, loc=(0.0, 0.0, 0.0), size=0.03):
    e = _link(bpy.data.objects.new(name, None), like)
    e.empty_display_size = size
    e.parent = parent
    e.location = loc
    return e


def _key_vis(ob, frame, visible):
    ob.hide_render = not visible
    ob.keyframe_insert("hide_render", frame=frame)


def _linear(ob):
    from . import track
    fcs = track.fcurves(ob)
    for fc in (fcs or ()):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def default_vessel():
    """A plain clay jar (base at z=0, mouth up +Z, 0.36 m): pass a period mesh instead (a kit's prop_mesh)."""
    from . import agents
    prof = [(0.0, 0.0), (0.075, 0.0), (0.13, 0.09), (0.14, 0.17), (0.10, 0.28), (0.055, 0.32), (0.065, 0.36),
            (0.0, 0.36)]
    clay = agents.plain_material("wk_jar_clay", (0.42, 0.21, 0.11), 0.7, grain=0.2)
    return agents.lathe("wk_pour_jar", prof, 20, clay)


def water_material(name="wk_water_stream"):
    """Poured water: glossy, mostly clear, a little milky so a thin stream reads against sand."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.78, 0.86, 0.9, 1.0)
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["IOR"].default_value = 1.33
    for k in ("Transmission Weight", "Transmission"):
        if k in b.inputs:
            b.inputs[k].default_value = 0.75
            break
    return m


def _hand_grip(actor, hand, hold_local):
    """(an object at the hand's grip every frame, the grip's mean position in the actor's parent space)."""
    M = _local_matrix(actor)
    col = getattr(actor, "instance_collection", None)
    if col is not None:
        from . import agents
        e, off = agents.hand_anchor(actor, hand, f"{actor.name}_pour_{hand[0].lower()}hand")
        grip = _empty(f"{e.name}_grip", e, actor, tuple(off), 0.02)
        return grip, M @ agents.grips(col)[hand]
    hl = Vector(hold_local or (0.0, 0.35, 1.0))
    grip = _empty(f"{actor.name}_pour_grip", actor, actor, tuple(hl), 0.02)
    return grip, M @ hl


def tag_actor(actor, action, f0, f1, parts=()):
    """Mark `actor` as doing `action` over frames [f0, f1] (sceneqa actor_unseen / action_hidden)."""
    actor["wk_actor"] = action
    actor["wk_actor_frames"] = [int(f0), int(f1)]
    actor["wk_action_parts"] = [p.name for p in parts if p is not None]
    for p in parts:
        if p is not None:
            p["wk_action"] = action
    return actor


def pour(actor, target, t0, t1, fps=30, hand="Right", vessel=None, vessel_height=None, hold=None, scale=1.0,
         tilt=105.0, rest_tilt=8.0, ramp=0.5, radius=0.022, water=None, n=7, wet=None, wet_width=1.0,
         wet_offset=(0.0, 0.0, 0.0), wet_back=0.0, wet_lift=0.02, wet_name=None, hold_local=None, name=None,
         label="pour"):
    """`actor` pours from a vessel onto `target` from t0 to t1 (seconds; the water lands from t0).

    target: (x, y, z) on the ground, in the actor's parent space (it moves with that parent: a sledge's nose).
    hand: the agent's hand holding the vessel ("Left" / "Right"); non-agents hold it at `hold_local` (their space).
    vessel: a bpy Mesh, base at z=0, mouth up +Z (default: default_vessel()); vessel_height: its mouth z (default:
    the mesh top); hold: the z where the hand holds it (default: 85 % of the height, the neck); scale: its size.
    tilt / rest_tilt: degrees from upright while pouring / carried; ramp: seconds to tip it.
    radius: stream radius (m); water: its material (default water_material()); n: stream points.
    wet: a ground material: a wet trail `wet_width` m wide grows from the first landing point (`wet_back` m behind
    it) to where the target is carried, its centre shifted by `wet_offset` (parent space) from the target. wet_name: its
    object name (default <name>_wet; a ground class rule may match it).
    Returns {"vessel", "lip", "stream", "trail"} and tags the actor (tag_actor)."""
    name = name or f"{actor.name}_{label}"
    parent = actor.parent
    f0, f1 = round(t0 * fps), round(t1 * fps)
    tg = Vector(target)
    grip, hold_mean = _hand_grip(actor, hand, hold_local)
    me = vessel or default_vessel()
    zs = [v.co.z for v in me.vertices] or [0.3]
    H = vessel_height if vessel_height is not None else max(zs)
    hz = hold if hold is not None else 0.85 * H
    # the vessel turns about the hand: root at the grip (copy location), leaning toward the target
    toward = (tg.x - hold_mean.x, tg.y - hold_mean.y)
    # the palm is on the vessel's side, not on its axis: the axis sits outward of the hand by the vessel's radius there
    r_hold = radius_at([tuple(v.co) for v in me.vertices], hz)
    gap = palm_side(tuple(actor.location), tuple(hold_mean), toward) * r_hold * scale
    root = _empty(f"{name}_hold", parent, actor, tuple(hold_mean), 0.05)
    c = root.constraints.new("COPY_LOCATION")
    c.target = grip
    for t, a in tilt_keys(t0, t1, tilt, rest_tilt, ramp):
        root.rotation_euler = lean(toward, a)
        root.keyframe_insert("rotation_euler", frame=round(t * fps))
    vs = _link(bpy.data.objects.new(f"{name}_vessel", me), actor)
    vs.parent = root
    vs.location = (gap, 0.0, -hz * scale)
    vs.scale = (scale,) * 3
    lip = _empty(f"{name}_lip", root, actor, (gap, 0.0, (H - hz) * scale), 0.02)
    # the stream: built at the pouring pose, every point but the landing one hooked (fading) to the lip
    m = Vector(mouth_dir(toward, tilt))
    lip0 = hold_mean + Vector(side_axis(toward)) * gap + m * ((H - hz) * scale)
    pts = stream_points(tuple(lip0), tuple(tg), n)
    cu = bpy.data.curves.new(f"{name}_stream", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for k, (p, q) in enumerate(zip(sp.points, pts)):
        p.co = (*q, 1.0)
        p.radius = 1.0 - 0.35 * k / (len(pts) - 1)      # the stream thins as it falls
    st = _link(bpy.data.objects.new(f"{name}_stream", cu), actor)
    st.parent = parent
    st.data.materials.append(water or water_material())
    follow = _empty(f"{name}_lipfollow", parent, actor, tuple(lip0), 0.02)   # the lip's position, no rotation
    cl = follow.constraints.new("COPY_LOCATION")
    cl.target = lip
    for k in range(len(pts) - 1):
        hk = st.modifiers.new(f"lip{k}", "HOOK")
        hk.object = follow
        hk.falloff_type = "NONE"
        hk.strength = 1.0 - k / (len(pts) - 1)
        hk.vertex_indices_set([k])
        hk.matrix_inverse = Matrix.Translation(-Vector(pts[0]))
    lag = fall_time(tuple(lip0), tuple(tg))
    _key_vis(st, 0, False)
    _key_vis(st, max(0, f0 - round(lag * fps)), True)       # leaves the lip so it lands at t0
    _key_vis(st, f1, False)
    trail = None
    if wet is not None:
        trail = wet_trail(wet_name or f"{name}_wet", parent, tg + Vector(wet_offset), f0, f1, wet, wet_width, wet_back,
                          wet_lift, like=actor)
    tag_actor(actor, label, f0, f1, (vs, st))
    log(f"{name}: {hand} hand, tilt {tilt:.0f} deg, lip {lip0.z:.2f} m -> target ({tg.x:.2f}, {tg.y:.2f}), "
        f"frames {f0}-{f1}{', wet trail' if trail else ''}")
    return {"vessel": vs, "lip": lip, "stream": st, "trail": trail, "hold": root}


def wet_trail(name, parent, point, f0, f1, material, width=1.0, back=0.0, lift=0.02, step=15, like=None):
    """A wet strip on the ground that starts where `point` (in `parent`'s space; parent may be None or keyed)
    is at frame f0 and grows to wherever the parent carries it (straight paths), hidden before f0."""
    from . import track
    frames = list(range(f0, f1, max(1, step))) + [f1]
    W = (lambda f: track.matrix_at(parent, f) @ Vector(point)) if parent is not None else (lambda f: Vector(point))
    ps = [W(f) for f in frames]
    d, keys = trail_keys([(p.x, p.y) for p in ps], frames, back=back)
    s = ps[0]
    me = bpy.data.meshes.new(name)
    hw = width / 2
    me.from_pydata([(-hw, 0, 0), (hw, 0, 0), (hw, 1, 0), (-hw, 1, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(material)
    ob = _link(bpy.data.objects.new(name, me), like)
    ob.location = (s.x - d[0] * back, s.y - d[1] * back, s.z + lift)
    ob.rotation_euler = (0.0, 0.0, math.atan2(-d[0], d[1]))
    for f, L in keys:
        ob.scale = (1.0, L, 1.0)
        ob.keyframe_insert("scale", frame=f)
    _linear(ob)
    _key_vis(ob, 0, False)
    _key_vis(ob, f0, True)
    return ob


# ---------------------------------------------------------------- guard (sceneqa provider)
def _rendered(ob, f):
    from . import track
    while ob is not None:
        fcs = track.fcurves(ob)
        fc = fcs.find("hide_render") if fcs is not None else None
        if (fc.evaluate(f) > 0.5) if fc is not None else ob.hide_render:
            return False
        ob = ob.parent
    return True


def qa(sc, samples=6):
    """sceneqa provider: tagged actors seen (in frame, rendered, readable) while their action plays."""
    from . import track
    cam = sc.camera
    out = []
    if cam is None:
        return out
    for ob in sc.objects:
        if not ob.get("wk_actor"):
            continue
        a0, a1 = ob["wk_actor_frames"]
        a0, a1 = max(a0, sc.frame_start), min(a1, sc.frame_end)
        if a1 < a0:
            continue
        frames = sorted({round(a0 + (a1 - a0) * k / max(1, samples - 1)) for k in range(samples)})
        rows = []
        for f in frames:
            M = track.matrix_at(ob, f)
            foot = M.translation
            h = 1.7 * max(M.to_scale())
            ends = [track.project(sc, cam, f, foot), track.project(sc, cam, f, foot + Vector((0.0, 0.0, h)))]
            inside = all(p is not None and EDGE <= p[0] <= 1 - EDGE and EDGE <= p[1] <= 1 - EDGE for p in ends)
            ht = abs(ends[0][1] - ends[1][1]) if all(p is not None for p in ends) else 0.0
            rows.append(dict(frame=f, in_frame=inside, rendered=_rendered(ob, f), height=ht))
        ok, share, bad, why = actor_verdict(rows)
        if not ok:
            out.append(dict(kind="actor_unseen", object=ob.name, frame=bad[0], value=round(share, 2),
                            hint=f"the {ob['wk_actor']} actor is {why} on {len(bad)}/{len(rows)} frames of its action "
                                 f"({', '.join(map(str, bad[:4]))}): move it toward the camera's side or reframe"))
        mid = (a0 + a1) // 2
        for pn in ob.get("wk_action_parts", []):
            p = sc.objects.get(pn)
            if p is None or not _rendered(p, mid):
                out.append(dict(kind="action_hidden", object=pn, frame=mid, value="hidden",
                                hint=f"part of {ob.name}'s {ob['wk_actor']} is missing or not rendered mid-action"))
    return out


if bpy is not None:
    from . import sceneqa as _sq
    _sq.register(qa)
