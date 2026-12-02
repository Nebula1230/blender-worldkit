"""Locomotion for crowd agents: clip sequencing, terrain-following feet, track following, hand IK. All baked.

Turns behaviour segments into crossfaded NLA strips whose feet stay planted across the seams, carries a rig or an
instance along a crowd-simulation track over a terrain, and bakes leg IK (feet on uneven ground) and arm IK (hands
on moving targets) into keyframes on top tracks. Nothing is left that needs CPU work per frame at render: no
constraints, no drivers, no temporary objects. Deterministic (no randomness at all) and generic: rigs use the cmu_mb
bone names (Hips, LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase, LeftArm, LeftForeArm, LeftHand...) or their Mixamo
"mixamorig:" twins. Rigs face -Y in their own space (MPFB), like worldkit.agents.

    from worldkit import locomotion as LO, crowdsim
    gz = LO.ground_z([terrain])                                   # callable(x, y) -> z | None, BVH built once
    speeds = LO.follow_track(inst, crowdsim.simulate(agents)[aid], fps=30, ground_fn=gz)
    segs = LO.gait_segments(speeds, 30, stride_speed=LO.clip_speed(rig, walk) * inst.scale.x,
                            walk="walk_clip", idle="idle_clip")   # or behaviour.Behaviour(spec, seed).sequence(10)
    LO.sequence_nla(rig, segs, resolve_action=lambda ref: bpy.data.actions[ref])
    LO.ground_feet(rig, gz, (1, 300), carrier=inst)               # -> {"before": {...}, "after": {...}}
    LO.hand_ik(rig, rope_left_pts, rope_right_pts, (1, 300))      # world points per frame, an object or callable

API
    sequence_nla(rig, segments, resolve_action, fps=30, contacts=None, start_frame=1) -> [NlaStrip]
    foot_contacts_from_action(rig, action, fps=30) -> {"Left": [bool], "Right": [bool]} over the action's frames
    clip_speed(rig, action, fps=30) -> m/s the clip's feet travel at (rate 1, rig scale 1)
    clip_travel(rig, frames) -> [rig-space travel speed m/frame] the sequenced clips imply (move the carrier so)
    ground_feet(rig, ground, frame_range, fps=30, max_adjust=0.25, carrier=None) -> stats before / after
    follow_track(obj, track, fps=30, ground_fn=None, lean_deg=None, start_frame=1, step=2) -> [speed m/s per frame]
    play_rate(speed, stride_speed, idle_below=0.15, warp=(0.6, 1.6)) -> clip rate (0.0: idle)
    gait_segments(speeds, fps, stride_speed, walk, idle, ...) -> [Seg] (walk runs split where the rate drifts)
    ground_z(ground_objects) -> callable(x, y) -> z | None, with .normal(x, y)
    hand_ik(rig, targets_left, targets_right, frame_range, influence=1.0, carrier=None) -> error stats (cm)
    plant_mixamo(rig, action) -> {"speed": m per frame, ...}: root planting for Mixamo walker roles

Optional helper modules (worldkit.behaviour, motionqa, crowdsim) are used when present; otherwise small built-in
equivalents run and the fallback is logged once.
"""
import math
from dataclasses import dataclass

import bpy
from mathutils import Matrix, Quaternion, Vector

TRACKS = ("loco_A", "loco_B")                    # alternating clip tracks (crossfades overlap)
ROOT_TRACK = "loco_root"                         # ADD: hips offsets keeping planted feet put across seams
GROUND_TRACK = "loco_ground"                     # REPLACE on top: baked leg IK
HANDS_TRACK = "loco_hands"                       # REPLACE on top: baked arm IK
_ANALYSIS = {}                                   # (rig data, action) -> per-action foot analysis
_PLANS = {}                                      # rig name -> sequenced plan (for clip_travel / checks)
_WARNED = set()


def log(*a):
    print("LOCOMOTION", *a, flush=True)


def _once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        log(msg)


def _opt(name):
    """An optional sibling module (behaviour, motionqa, crowdsim), or None."""
    try:
        return __import__(f"{__package__}.{name}", fromlist=[name])
    except ImportError:
        _once(name, f"{name} not available: built-in fallback used")
        return None


# ---------------------------------------------------------------- small helpers
def _bn(rig, name):
    """cmu_mb bone name -> this rig's (Mixamo prefix), or None."""
    db = rig.data.bones
    for n in (name, "mixamorig:" + name):
        if n in db:
            return n
    return None


def _leg(rig, side):
    return [_bn(rig, side + n) for n in ("UpLeg", "Leg", "Foot", "ToeBase")]


def _arm(rig, side):
    return [_bn(rig, side + n) for n in ("Arm", "ForeArm", "Hand")]


def _smooth(vals, k):
    """Centered moving average (k frames each side), floats or Vectors."""
    if k <= 0 or len(vals) < 3:
        return list(vals)
    n = len(vals)
    out = []
    for i in range(n):
        a, b = max(0, i - k), min(n, i + k + 1)
        s = vals[a]
        for v in vals[a + 1:b]:
            s = s + v
        out.append(s / (b - a))
    return out


def _fcurve(action, path, index, group=None):
    fc = action.fcurves.find(path, index=index)
    if fc is None:
        fc = action.fcurves.new(path, index=index, action_group=group or "")
    return fc


def _key(action, path, index, frames, values, group=None, interp="LINEAR"):
    """Write keys fast (replaces the fcurve's keys)."""
    fc = _fcurve(action, path, index, group)
    fc.keyframe_points.clear()
    n = len(frames)
    fc.keyframe_points.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = [float(f) for f in frames]
    co[1::2] = [float(v) for v in values]
    fc.keyframe_points.foreach_set("co", co)
    code = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}[interp]
    fc.keyframe_points.foreach_set("interpolation", [code] * n)
    fc.update()
    return fc


def _slot(strip, action):
    if hasattr(strip, "action_slot") and getattr(action, "slots", None) and strip.action_slot is None:
        strip.action_slot = action.slots[0]


def _track(rig, name):
    """A fresh NLA track `name` on top of the rig's stack (an older one of that name is removed)."""
    ad = rig.animation_data or rig.animation_data_create()
    old = ad.nla_tracks.get(name)
    if old is not None:
        ad.nla_tracks.remove(old)
    t = ad.nla_tracks.new()
    t.name = name
    return t


def _clear_pose_action(rig):
    """Drop the rig's active action when it animates bones (it would override the NLA); an object-transform action
    (follow_track's) stays."""
    ad = rig.animation_data
    if ad and ad.action and any(fc.data_path.startswith("pose.") for fc in ad.action.fcurves):
        ad.action = None


def _top_strip(rig, name, action, f0, f1, blend="REPLACE"):
    t = _track(rig, name)
    st = t.strips.new(action.name, int(f0), action)
    _slot(st, action)
    st.blend_type = blend
    st.extrapolation = "HOLD_FORWARD"
    st.action_frame_start, st.action_frame_end = f0, max(f1, f0 + 1)
    return st


def _frame3(u, n):
    """Orthonormal 3x3 with columns u, n x u, n (n made orthogonal to u)."""
    x = u.normalized()
    z = (n - x * n.dot(x))
    z = z.normalized() if z.length > 1e-9 else x.orthogonal().normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


def _rot_about(R3, p_from, p_to):
    """4x4: rotate by R3 about p_from, then move p_from to p_to."""
    return Matrix.Translation(p_to) @ R3.to_4x4() @ Matrix.Translation(-p_from)


def _two_bone(H, K, A, T, hint):
    """Two-bone IK keeping the bend plane: root H fixed, mid K, end A, target T. Returns (K', A', R_up, R_low)
    (rotations of the upper / lower bone, both 3x3) and whether T was reachable."""
    l1, l2 = (K - H).length, (A - K).length
    v = T - H
    dmax, dmin = l1 + l2 - 1e-4, abs(l1 - l2) + 1e-4
    d = v.length
    ok = dmin - 0.005 <= d <= dmax + 0.005                              # 5 mm: a straight limb is fine
    d = min(max(d, dmin), dmax)
    dirn = v.normalized() if v.length > 1e-9 else (A - H).normalized()
    pole = (K - H) - dirn * (K - H).dot(dirn)
    if pole.length < 1e-6:
        pole = hint - dirn * hint.dot(dirn)
    pole.normalize()
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    K2 = H + dirn * a + pole * h
    A2 = H + dirn * d
    n_old = (K - H).cross(A - H)
    if n_old.length < 1e-8:
        n_old = (K - H).cross(hint)
    n_new = (K2 - H).cross(A2 - H)
    if n_new.length < 1e-8:
        n_new = n_old
    R_up = _frame3(K2 - H, n_new) @ _frame3(K - H, n_old).transposed()
    R_low = _frame3(A2 - K2, n_new) @ _frame3(A - K, n_old).transposed()
    return K2, A2, R_up, R_low, ok


def _basis(rig, name, M_new, P_new):
    """Pose-basis matrix of bone `name` for armature-space matrix M_new under parent pose matrix P_new."""
    b = rig.data.bones[name]
    if b.parent is None:
        return b.matrix_local.inverted() @ M_new
    rel = b.parent.matrix_local.inverted() @ b.matrix_local
    return (P_new @ rel).inverted() @ M_new


def _sample(rigs, frames, bones, carriers=None):
    """Evaluated pose per frame: {rig name: [(world matrix, {bone: armature-space matrix})]} (frame_set pass)."""
    sc = bpy.context.scene
    keep = sc.frame_current, sc.frame_subframe
    out = {r.name: [] for r in rigs}
    for f in frames:
        sc.frame_set(int(f))
        dg = bpy.context.evaluated_depsgraph_get()
        for r in rigs:
            ev = r.evaluated_get(dg)
            W = ev.matrix_world.copy()
            c = (carriers or {}).get(r.name)
            if c is not None:
                W = c.evaluated_get(dg).matrix_world @ W
            out[r.name].append((W, {b: ev.pose.bones[b].matrix.copy() for b in bones[r.name]}))
    sc.frame_set(keep[0], subframe=keep[1])
    return out


def _bake_pose(rig, track, frames, poses, P_of):
    """Key armature-space matrices poses[i][bone] (bones' parents resolved by P_of(i, bone)) as a REPLACE strip
    on top track `track`. Every channel of the keyed bones is written, so the track fully owns them."""
    act = bpy.data.actions.new(f"{track}_{rig.name}")
    names = list(poses[0].keys())
    for name in names:
        pb = rig.pose.bones[name]
        locs, rots, prev = [], [], None
        for i in range(len(frames)):
            B = _basis(rig, name, poses[i][name], P_of(i, name))
            loc, q, _ = B.decompose()
            if prev is not None and q.dot(prev) < 0:
                q.negate()
            prev = q
            locs.append(loc)
            rots.append(q)
        g = name
        if rig.data.bones[name].parent is None or not rig.data.bones[name].use_connect:
            for k in range(3):
                _key(act, f'pose.bones["{name}"].location', k, frames, [v[k] for v in locs], g)
        if pb.rotation_mode == "QUATERNION":
            for k in range(4):
                _key(act, f'pose.bones["{name}"].rotation_quaternion', k, frames, [v[k] for v in rots], g)
        elif pb.rotation_mode == "AXIS_ANGLE":
            aa = [q.to_axis_angle() for q in rots]
            vals = [[a[1], a[0].x, a[0].y, a[0].z] for a in aa]
            for k in range(4):
                _key(act, f'pose.bones["{name}"].rotation_axis_angle', k, frames, [v[k] for v in vals], g)
        else:
            eul, prev_e = [], None
            for q in rots:
                e = q.to_euler(pb.rotation_mode, prev_e) if prev_e else q.to_euler(pb.rotation_mode)
                eul.append(e)
                prev_e = e
            for k in range(3):
                _key(act, f'pose.bones["{name}"].rotation_euler', k, frames, [v[k] for v in eul], g)
    rig.animation_data_create()
    _clear_pose_action(rig)
    return _top_strip(rig, track, act, frames[0], frames[-1])


# ---------------------------------------------------------------- contacts (motionqa or built-in)
def _contacts(pos, fps, vel_cm_s=15.0, height_cm=6.0, ground=None):
    """Contact flags of one foot track [(x, y, z) m]; the sampled point's height over the sole is taken as its
    5th-percentile height above the ground (bone heads sit above the sole)."""
    n = len(pos)
    if n == 0:
        return []
    zs = [p[2] - ((ground(p[0], p[1]) or 0.0) if ground else 0.0) for p in pos]
    z0 = sorted(zs)[max(0, n // 20)]
    qa = _opt("motionqa")
    if qa is not None:
        try:
            return list(qa.foot_contacts(pos, fps, vel_cm_s=vel_cm_s, height_cm=height_cm, ground=ground,
                                         sole_cm=z0 * 100.0))
        except Exception as e:                                         # noqa: BLE001
            _once("qa_fc", f"motionqa.foot_contacts failed ({e}): built-in used")
    out = []
    for i in range(n):
        a, b = pos[max(0, i - 1)], pos[min(n - 1, i + 1)]
        span = max(1, min(n - 1, i + 1) - max(0, i - 1))
        v = math.hypot(b[0] - a[0], b[1] - a[1]) / span * fps * 100.0
        out.append(v < vel_cm_s and (zs[i] - z0) * 100.0 < height_cm)
    return out


def _sole(T, bones):
    """The lower of the foot's ankle and ball (armature space)."""
    return min((T[b].translation for b in bones if b), key=lambda v: v.z)


def _analyse(rig, action, fps=30):
    """Per-action foot analysis (cached): range, cycle length, rig-space feet per action frame, travel per action
    frame (the residual walk's mean speed, measured from the planted feet) and contacts."""
    key = (rig.data.name, action.name, fps)
    if key in _ANALYSIS:
        return _ANALYSIS[key]
    from . import mocap
    a0, a1 = (int(round(x)) for x in action.frame_range)
    frames = list(range(a0, max(a1, a0 + 1)))
    feet = {sd: [b for b in _leg(rig, sd)[2:] if b] for sd in ("Left", "Right")}
    track = mocap.pose_track(rig, action, frames, feet["Left"] + feet["Right"])
    pts = {sd: [_sole(T, feet[sd]) for T in track] for sd in feet}
    n = len(frames)
    lap = Vector((0.0, 0.0, 0.0))
    for t in range(1, n):
        sd = min(feet, key=lambda k: pts[k][t - 1].z + pts[k][t].z)    # the lower foot carries the body
        d = pts[sd][t] - pts[sd][t - 1]
        lap -= Vector((d.x, d.y, 0.0))
    travel = lap / max(1, n - 1)
    if travel.length < 0.004:                                          # an in-place clip
        travel = Vector((0.0, 0.0, 0.0))
    con = {}
    for sd in feet:
        g = [tuple(p + travel * i) for i, p in enumerate(pts[sd])]
        con[sd] = _contacts(g, fps)
    out = dict(range=(a0, a0 + max(1, n)), L=max(1, n), feet=pts, travel=travel, contacts=con)
    _ANALYSIS[key] = out
    return out


def foot_contacts_from_action(rig, action, fps=30):
    """{"Left": [bool], "Right": [bool]}: planted feet per action frame (frame_range start onward), measured on
    `rig`'s own bones with the clip's travel added back (a residual walk's planted foot slides back in rig space)."""
    return _analyse(rig, action, fps)["contacts"]


def clip_speed(rig, action, fps=30):
    """Ground speed (m/s, rig units) the clip's planted feet imply at rate 1."""
    return _analyse(rig, action, fps)["travel"].length * fps


def _pairs(con, idx):
    return [(con["Left"][i % len(con["Left"])], con["Right"][i % len(con["Right"])]) for i in idx]


def _offset(con_a, con_b, fps, search_s):
    """Frames into clip b at which its foot contacts continue a's (behaviour.transition_offset or built-in)."""
    bh = _opt("behaviour")
    nb = len(con_b)
    if bh is not None and hasattr(bh, "transition_offset"):
        try:
            try:
                k = int(bh.transition_offset(con_a, con_b, fps, search_s=search_s, cyclic=True))
            except TypeError:
                k = int(bh.transition_offset(con_a, con_b, fps, search_s=search_s))
            return k % nb
        except Exception as e:                                         # noqa: BLE001
            _once("bh_to", f"behaviour.transition_offset failed ({e}): built-in used")
    best = (1e9, 0)
    for k in range(min(nb, max(1, int(search_s * fps) + 1))):
        miss = sum((a[0] != con_b[(k + i) % nb][0]) + (a[1] != con_b[(k + i) % nb][1]) for i, a in enumerate(con_a))
        if miss < best[0]:
            best = (miss, k)
    return best[1]


# ---------------------------------------------------------------- 1. behaviour segments -> NLA
@dataclass
class Seg:
    """A behaviour segment (same fields as behaviour.Segment, seconds) + clip playback rate."""
    state: str
    clip: object
    start: float
    end: float
    blend_in: float = 0.3
    blend_out: float = 0.3
    rate: float = 1.0
    loop: bool = True


def _foot_at(an, af):
    """Rig-space soles {side: Vector} of analysed clip `an` at fractional action frame `af` (looped)."""
    a0, L = an["range"][0], an["L"]
    x = (af - a0) % L
    i = int(x)
    t = x - i
    return {sd: an["feet"][sd][i % L].lerp(an["feet"][sd][(i + 1) % L], t) for sd in an["feet"]}


def _con_at(an, af):
    a0, L = an["range"][0], an["L"]
    i = int(round(af - a0)) % L
    return an["contacts"]["Left"][i], an["contacts"]["Right"][i]


def _replant(prev, an, af_in, rate, s, b, D, max_offset):
    """Hips offset keeping the supporting foot's ground spot through a crossfade [s, s+b]: per window frame,
    ground position = carrier travel (the clips' own, crossfaded) + blended rig-space sole + offset; the offset
    absorbs whatever the support foot (larger blended contact; none in flight) would move. Returns (end offset,
    [(frame, offset)])."""
    N = max(1, int(math.ceil(b)))
    to, ti = prev["an"]["travel"] * prev["rate"], an["travel"] * rate
    Dc = D.copy()
    R = Vector((0.0, 0.0, 0.0))
    last, keys = None, [(s, Dc.copy())]
    for i in range(N + 1):
        t = s + b * i / N
        w = (t - s) / b
        if i:
            R = R + (to * (1.0 - w) + ti * w) * (b / N)
        fo, fi = _foot_at(prev["an"], prev["af"](t)), _foot_at(an, af_in(t))
        co, ci = _con_at(prev["an"], prev["af"](t)), _con_at(an, af_in(t))
        score = {sd: (1.0 - w) * co[j] + w * ci[j] for j, sd in enumerate(("Left", "Right"))}
        sup = max(score, key=score.get) if max(score.values()) >= 0.5 else None
        G = {sd: R + fo[sd].lerp(fi[sd], w) for sd in score}
        if last is not None and sup is not None and sup == last[0]:
            d = G[sup] - last[1][sup]
            Dc = Dc - Vector((d.x, d.y, 0.0))
            if Dc.length > max_offset:
                Dc = Dc * (max_offset / Dc.length)
        last = (sup, G)
        if i:
            keys.append((t, Dc.copy()))
    return Dc, keys


def sequence_nla(rig, segments, resolve_action, fps=30, contacts=None, start_frame=1, search_s=0.5,
                 replant=True, max_offset=0.6, mute_others=True, snap_s=0.25):
    """Play `segments` (behaviour.Segment / Seg: state, clip, start, end, blend_in, blend_out in seconds from
    `start_frame`; optional .rate) on `rig` as NLA strips on two alternating tracks, crossfading over each seam.
    Each incoming clip starts at the action frame whose foot contacts continue the outgoing ones
    (transition_offset over `search_s`; among equally good entries, the one that brings the body back toward the
    carrier), each seam slides by up to `snap_s` to where an outgoing foot stays planted through the window,
    and an ADD track (ROOT_TRACK) offsets the hips (XY, keyed per window frame) so the supporting foot keeps its
    ground spot through the crossfade, assuming the carrier moves at clip_travel() (cumulative, capped at
    `max_offset` m). resolve_action(clip) -> Action (None: the segment is skipped, the previous one is held).
    contacts: {action name: {"Left": [...], "Right": [...]}} overrides the measured contacts. Existing tracks
    are muted (mute_others). The rig should be a private one (people_layers / a copied agent): library agents
    are shared by every instance. Returns the strips."""
    if not segments:
        log(f"sequence_nla {rig.name}: skipped (no segments)")
        return []
    ad = rig.animation_data or rig.animation_data_create()
    for name in TRACKS + (ROOT_TRACK,):
        t = ad.nla_tracks.get(name)
        if t is not None:
            ad.nla_tracks.remove(t)
    if mute_others:
        for t in ad.nla_tracks:
            t.mute = True
    _clear_pose_action(rig)
    tracks = []
    for name in TRACKS:
        t = ad.nla_tracks.new()
        t.name = name
        tracks.append(t)
    root = _bn(rig, "Hips")
    plan, strips = [], []
    prev = None
    D = Vector((0.0, 0.0, 0.0))
    root_keys = [(float(start_frame), D.copy())]
    for seg in segments:
        act = resolve_action(seg.clip)
        if act is None:
            log(f"sequence_nla {rig.name}: segment {seg.state} skipped (no action for {seg.clip!r})")
            if prev is not None:
                prev["end"] = start_frame + seg.end * fps
            continue
        an = dict(_analyse(rig, act, fps))
        if contacts and act.name in contacts:
            an["contacts"] = contacts[act.name]
        rate = float(getattr(seg, "rate", 1.0) or 1.0)
        t_seam = start_frame + seg.start * fps
        end = start_frame + seg.end * fps
        b = 0.0
        if prev is not None:
            b = max(getattr(seg, "blend_in", 0.0) or 0.0, getattr(prev["seg"], "blend_out", 0.0) or 0.0) * fps
            b = min(b, (t_seam - prev["seam"]) * 0.9, (end - t_seam) * 0.9)     # windows never overlap
            b = max(0.0, b)
            if b > 0 and snap_s > 0:
                # slide the seam (<= snap_s) to where one outgoing foot stays planted through the whole window
                def held(ts):
                    run = 0
                    for sd in (0, 1):
                        n = 0
                        for i in range(int(math.ceil(b)) + 1):
                            if not _con_at(prev["an"], prev["af"](ts - b + i))[sd]:
                                break
                            n += 1
                        run = max(run, n)
                    return run
                lo = prev["seam"] + b / 0.9 + 1.0
                hi = end - b / 0.9 - 1.0
                last = prev["strips"][-1]
                if abs(last.action_frame_start - prev["an"]["range"][0]) > 1e-3:
                    hi = min(hi, last.frame_end)          # a partial first piece cannot loop further
                cands = [t_seam + d for d in range(-int(snap_s * fps), int(snap_s * fps) + 1) if lo <= t_seam + d <= hi]
                if cands:
                    t_seam = max(cands, key=lambda ts: (held(ts), -abs(ts - t_seam)))
                    prev["end"] = t_seam
                    last.repeat = max(0.05, last.repeat * (t_seam - last.frame_start) / (last.frame_end - last.frame_start))
        s = t_seam - b
        a0, L = an["range"][0], an["L"]
        af_of = lambda k0, s0=s, r0=rate, b0=a0: (lambda t: b0 + k0 + (t - s0) * r0)    # noqa: E731
        k, keys = 0, []
        if prev is not None and b > 0:
            pa = prev["an"]
            con_a = [_con_at(pa, prev["af"](s + i)) for i in range(int(math.ceil(b)) + 1)]
            con_b = _pairs(an["contacts"], range(L))
            k = _offset(con_a, con_b, fps, search_s)
            if replant:
                # among entries matching the feet about as well (a static outgoing clip: any phase), take the
                # one whose replant brings the body back toward the carrier: offsets stay bounded
                span = L if pa["travel"].length == 0 else min(L, int(search_s * fps) + 1)
                miss = lambda kk: sum((a[0] != con_b[(kk + i) % L][0]) + (a[1] != con_b[(kk + i) % L][1])  # noqa: E731
                                      for i, a in enumerate(con_a))
                m0 = miss(k)
                cands = [k] + [kk for kk in range(span) if kk != k and miss(kk) <= m0 + max(1, len(con_a) // 6)]
                best = None
                for kk in cands:
                    Dk, kys = _replant(prev, an, af_of(kk), rate, s, b, D, max_offset)
                    sc_ = Dk.length + (0.0 if kk == k else 0.02)
                    if best is None or sc_ < best[0]:
                        best = (sc_, kk, Dk, kys)
                _, k, Dn, keys = best
                root_keys += keys
                cur_dD = (Dn - D).length
                D = Dn
        cur = dict(seg=seg, act=act, an=an, start=s, seam=t_seam, end=end, k=k, rate=rate, blend=b,
                   track=len(plan) % 2, af=af_of(k))
        if keys:
            cur["dD"] = cur_dD
        cur["D"] = D.copy()
        # strips: a first piece from phase k to the cycle's end, then whole cycles
        trk = tracks[cur["track"]]
        made, t0, phase = [], s, k
        while t0 < end - 1e-3:
            span = (L - phase) / rate
            # created at a whole frame after the track's last strip, then slid back onto t0 (sub-frame seams)
            st = trk.strips.new(f"{seg.state}_{len(plan)}_{len(made)}", int(math.ceil(t0)) + 1, act)
            _slot(st, act)
            st.use_auto_blend = False
            st.use_sync_length = False
            st.action_frame_start, st.action_frame_end = a0 + phase, a0 + L
            st.scale = 1.0 / rate
            st.repeat = 1.0 if phase else max(1.0, (end - t0) / span)
            if (1.0 if phase else st.repeat) * span > end - t0:
                st.repeat = max(0.05, (end - t0) / span)
            st.frame_start = t0
            st.extrapolation = "NOTHING"
            made.append(st)
            t0 = st.frame_end
            phase = 0
        if not made:
            continue
        if b > 0 and prev is not None:
            if cur["track"] == 1:                  # incoming on the upper track: it ramps in
                made[0].blend_in = min(b, made[0].frame_end - made[0].frame_start - 1e-3)
            else:                                  # incoming below: the outgoing upper strip ramps out
                last = prev["strips"][-1]
                bo = min(b, last.frame_end - last.frame_start - 1e-3)
                last.blend_out = bo
        cur["strips"] = made
        strips += made
        plan.append(cur)
        prev = cur
    if plan:
        plan[0]["strips"][0].extrapolation = "HOLD"
        plan[-1]["strips"][-1].extrapolation = "HOLD_FORWARD"
    if replant and root and len(root_keys) > 1:
        Ri = rig.data.bones[root].matrix_local.to_3x3().inverted()
        act = bpy.data.actions.new(f"{ROOT_TRACK}_{rig.name}")
        fr = [k[0] for k in root_keys]
        vals = [Ri @ k[1] for k in root_keys]
        for i in range(3):
            _key(act, f'pose.bones["{root}"].location', i, fr, [v[i] for v in vals], root)
        t = ad.nla_tracks.new()
        t.name = ROOT_TRACK
        st = t.strips.new(act.name, int(fr[0]), act)
        _slot(st, act)
        st.blend_type = "ADD"
        st.extrapolation = "HOLD"
        st.action_frame_start, st.action_frame_end = fr[0], max(fr[-1], fr[0] + 1)
    _PLANS[rig.name] = plan
    log(f"sequence_nla {rig.name}: {len(plan)} segments, {len(strips)} strips, offsets "
        f"{[p['k'] for p in plan]}, seam replants {[round(p.get('dD', 0.0) * 100, 1) for p in plan[1:]]} cm, "
        f"root offset {D.length * 100:.1f} cm")
    return strips


def clip_travel(rig, frames):
    """Rig-space ground travel (m per frame) the clips sequenced on `rig` imply at each of `frames` (crossfade
    weights applied): moving the carrier forward by this keeps the planted feet put."""
    plan = _PLANS.get(rig.name, [])
    out = []
    for f in frames:
        v, wsum = 0.0, 0.0
        for i, p in enumerate(plan):
            if not (p["start"] <= f < (p["end"] if i + 1 < len(plan) else 1e9)):
                continue
            w = 1.0
            if p["blend"] > 0 and f < p["start"] + p["blend"]:
                w = (f - p["start"]) / p["blend"]
            if i + 1 < len(plan):
                nx = plan[i + 1]
                if f >= nx["start"] and nx["blend"] > 0:
                    w = min(w, 1.0 - (f - nx["start"]) / nx["blend"])
            v += max(0.0, w) * p["an"]["travel"].length * p["rate"]
            wsum += max(0.0, w)
        out.append(v / wsum if wsum > 0 else 0.0)
    return out


# ---------------------------------------------------------------- 4. tracks
def play_rate(speed, stride_speed, idle_below=0.15, warp=(0.6, 1.6)):
    """Clip rate that matches ground `speed` (m/s) for a clip moving at `stride_speed` (m/s at rate 1), within
    `warp`; 0.0 below `idle_below` (the agent stands: an idle state)."""
    if speed < idle_below or not stride_speed:
        return 0.0
    return min(max(speed / stride_speed, warp[0]), warp[1])


def gait_segments(speeds, fps, stride_speed, walk, idle, idle_below=0.15, min_s=0.6, blend_s=0.3, rate_tol=0.12,
                  warp=(0.6, 1.6)):
    """[Seg] for a per-frame speed list (m/s, e.g. follow_track's): idle runs play `idle`, walking runs play
    `walk` at play_rate, split where the rate drifts more than `rate_tol` from the run's mean (each piece then
    plays at its own mean rate). Runs shorter than `min_s` merge into the previous one."""
    n = len(speeds)
    if n == 0:
        return []
    st = ["idle" if s < idle_below else "walk" for s in speeds]
    runs = []
    for i, s in enumerate(st):
        if runs and runs[-1][0] == s:
            runs[-1][2] = i + 1
        else:
            runs.append([s, i, i + 1])
    merged = []
    for r in runs:
        if merged and (r[2] - r[1]) < min_s * fps:
            merged[-1][2] = r[2]
        elif merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][2] - merged[0][1] < min_s * fps:
        merged[1][1] = 0
        merged.pop(0)
    out = []
    for s, a, b in merged:
        if s == "idle":
            out.append(Seg("idle", idle, a / fps, b / fps, blend_s, blend_s, 1.0))
            continue
        i0 = a
        acc = []
        for i in range(a, b):
            r = play_rate(max(speeds[i], idle_below), stride_speed, 0.0, warp)
            acc.append(r)
            m = sum(acc) / len(acc)
            if abs(r - m) > rate_tol * m and (i - i0) >= min_s * fps and (b - i) >= min_s * fps:
                out.append(Seg("walk", walk, i0 / fps, i / fps, blend_s, blend_s, sum(acc[:-1]) / (len(acc) - 1)))
                i0, acc = i, [r]
        out.append(Seg("walk", walk, i0 / fps, b / fps, blend_s, blend_s, sum(acc) / len(acc)))
    return out


def _lean(track, fps, max_deg):
    cs = _opt("crowdsim")
    if cs is not None and hasattr(cs, "lean"):
        try:
            return list(cs.lean(track, fps, max_deg=max_deg))
        except Exception as e:                                         # noqa: BLE001
            _once("cs_lean", f"crowdsim.lean failed ({e}): built-in used")
    out = []
    n = len(track)
    for i in range(n):
        a, b = track[max(0, i - 1)], track[min(n - 1, i + 1)]
        dh = math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2])) / max(1, min(n - 1, i + 1) - max(0, i - 1))
        acc = track[i][3] * dh * fps                                   # centripetal m/s^2 (+: turning left)
        out.append(max(-max_deg, min(max_deg, math.degrees(math.atan2(acc, 9.81)))))
    return _smooth(out, 3)


def follow_track(obj, track, fps=30, ground_fn=None, lean_deg=None, start_frame=1, step=2, smooth=2,
                 yaw_offset=math.pi / 2):
    """Bake crowd track [(x, y, heading rad from +X, speed m/s) per frame] onto `obj` (a rig, an empty or an agent
    instance; forward = its -Y): location (z from ground_fn, else its current z) and rotation_euler (z = heading +
    yaw_offset; y = lean into turns: crowdsim.lean when lean_deg is None (8 deg max), lean_deg max otherwise, 0
    for none). Keys every `step` frames, linear, after a `smooth`-frame moving average. Returns the per-frame
    speeds (m/s) to time-warp clips with (play_rate / gait_segments)."""
    n = len(track)
    if n == 0:
        log(f"follow_track {obj.name}: skipped (empty track)")
        return []
    z0 = obj.location.z
    xs = _smooth([float(p[0]) for p in track], smooth)
    ys = _smooth([float(p[1]) for p in track], smooth)
    hs, acc = [], 0.0
    for i, p in enumerate(track):                                      # unwrap the heading
        h = float(p[2])
        if i:
            acc += math.atan2(math.sin(h - track[i - 1][2]), math.cos(h - track[i - 1][2]))
        else:
            acc = h
        hs.append(acc)
    hs = _smooth(hs, smooth)
    lean = [0.0] * n
    if lean_deg is None or lean_deg:
        lean = _lean(track, fps, 8.0 if lean_deg is None else float(lean_deg))
    idx = list(range(0, n, max(1, step)))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    zs, last = [], z0
    for i in idx:
        z = ground_fn(xs[i], ys[i]) if ground_fn else None
        last = z if z is not None else last
        zs.append(last)
    frames = [start_frame + i for i in idx]
    obj.rotation_mode = "XYZ"
    ad = obj.animation_data or obj.animation_data_create()
    if ad.action is None:
        obj.keyframe_insert("location", frame=start_frame)
        obj.keyframe_insert("rotation_euler", frame=start_frame)
    act = ad.action
    for k, vals in enumerate(([xs[i] for i in idx], [ys[i] for i in idx], zs)):
        _key(act, "location", k, frames, vals, "Object Transforms")
    _key(act, "rotation_euler", 0, frames, [0.0] * len(idx), "Object Transforms")
    _key(act, "rotation_euler", 1, frames, [math.radians(lean[i]) for i in idx], "Object Transforms")
    _key(act, "rotation_euler", 2, frames, [hs[i] + yaw_offset for i in idx], "Object Transforms")
    return [float(p[3]) for p in track]


# ---------------------------------------------------------------- 5. ground
def ground_z(ground_objects, cache_mm=1, max_cache=400000):
    """callable(x, y) -> ground z (world) under (x, y), or None off the ground. One BVH over the evaluated meshes
    (modifiers applied) of `ground_objects` (an object or a list), built once; hits cached per `cache_mm` mm.
    The callable also has .normal(x, y) -> Vector | None. A callable passed in is returned as is."""
    if callable(ground_objects):
        return ground_objects
    from mathutils.bvhtree import BVHTree
    objs = [ground_objects] if isinstance(ground_objects, bpy.types.Object) else list(ground_objects or ())
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys, ztop = [], [], -1e9
    for o in objs:
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            continue
        if me is None:
            continue
        M = ev.matrix_world
        base = len(verts)
        for v in me.vertices:
            w = M @ v.co
            verts.append(w)
            ztop = max(ztop, w.z)
        polys += [[base + i for i in p.vertices] for p in me.polygons]
        ev.to_mesh_clear()
    if not polys:
        log("ground_z: skipped (no ground faces); every query returns None")
        fn = lambda x, y: None                                         # noqa: E731
        fn.normal = lambda x, y: None
        return fn
    bvh = BVHTree.FromPolygons(verts, polys)
    top = ztop + 10.0
    cache = {}
    q = 1000.0 / cache_mm

    def hit(x, y):
        k = (round(x * q), round(y * q))
        if k not in cache:
            if len(cache) > max_cache:
                cache.clear()
            loc, nrm, _, _ = bvh.ray_cast(Vector((x, y, top)), Vector((0.0, 0.0, -1.0)))
            cache[k] = (loc.z, nrm.copy() if nrm.z >= 0 else -nrm) if loc is not None else None
        return cache[k]

    def fn(x, y):
        h = hit(x, y)
        return h[0] if h else None

    fn.normal = lambda x, y: (hit(x, y) or (None, None))[1]
    fn.bvh = bvh
    return fn


def _normal(gfn, x, y, eps=0.08):
    if hasattr(gfn, "normal"):
        return gfn.normal(x, y)
    zx0, zx1, zy0, zy1 = gfn(x - eps, y), gfn(x + eps, y), gfn(x, y - eps), gfn(x, y + eps)
    if None in (zx0, zx1, zy0, zy1):
        return None
    return Vector((-(zx1 - zx0) / (2 * eps), -(zy1 - zy0) / (2 * eps), 1.0)).normalized()


def _plane_normal(gfn, Aw, Bw, side=0.06):
    """World ground normal under a foot: pitch from the ground under ankle `Aw` and ball `Bw`, roll from two
    points `side` m either side of the ankle (falls back to the ground's own normal)."""
    if Bw is None or (Bw - Aw).xy.length < 0.03:
        return _normal(gfn, Aw.x, Aw.y)
    u = Vector(((Bw - Aw).x, (Bw - Aw).y, 0.0))
    du = u.length
    u /= du
    lv = Vector((-u.y, u.x, 0.0))
    gA, gB = gfn(Aw.x, Aw.y), gfn(Bw.x, Bw.y)
    gl, gr = gfn(Aw.x + lv.x * side, Aw.y + lv.y * side), gfn(Aw.x - lv.x * side, Aw.y - lv.y * side)
    if None in (gA, gB, gl, gr):
        return _normal(gfn, Aw.x, Aw.y)
    su, sl = (gB - gA) / du, (gl - gr) / (2 * side)
    return Vector((-su * u.x - sl * lv.x, -su * u.y - sl * lv.y, 1.0)).normalized()


# ---------------------------------------------------------------- 3. feet on the ground
def _gaps(samples, legs, gfn, h):
    """Per frame per side: (world sole point, gap to the ground in m or None)."""
    out = []
    for W, T in samples:
        row = {}
        for sd, (_, _, fb, tb) in legs.items():
            gs = []
            for b, hb in ((fb, h[sd][0]), (tb, h[sd][1])):
                if not b:
                    continue
                p = W @ T[b].translation
                g = gfn(p.x, p.y)
                if g is not None:
                    gs.append((p.z - hb - g, p))
            row[sd] = None
            if gs:
                gap, p = min(gs, key=lambda x: x[0])
                row[sd] = (p, gap, max(x[0] for x in gs) - gap)        # spread: ankle vs ball (tilt fit)
        out.append(row)
    return out


def _gap_stats(rows, con):
    pen, flt, spr, n = [], [], [], 0
    for i, row in enumerate(rows):
        for sd in ("Left", "Right"):
            if row.get(sd) is None or not con[sd][i]:
                continue
            g = row[sd][1]
            n += 1
            pen.append(max(0.0, -g))
            flt.append(max(0.0, g))
            spr.append(row[sd][2])
    if not n:
        return {"contacts": 0}
    return {"contacts": n, "penetration_max_cm": max(pen) * 100, "penetration_mean_cm": sum(pen) / n * 100,
            "float_max_cm": max(flt) * 100, "float_mean_cm": sum(flt) / n * 100,
            "heel_toe_mean_cm": sum(spr) / n * 100}


def ground_feet(rig, ground, frame_range, fps=30, max_adjust=0.25, carrier=None, max_tilt=25.0, smooth=2):
    """Feet on uneven ground: per frame, each foot is moved vertically by how much the ground under it differs
    from the flat ground the clip was made on (rig origin height), within +-max_adjust m, the pelvis drops to the
    lower foot (smoothed), each leg is solved with two-bone IK (bend plane kept), and planted feet tilt to the
    ground normal (<= max_tilt deg). Baked as keys on a REPLACE track on top (GROUND_TRACK); no constraint is left.
    ground: objects or callable(x, y) -> z (ground_z). carrier: the object carrying the rig (an instance empty),
    when the rig itself sits at the origin. Returns {"before": stats, "after": stats} (contact frames only)."""
    f0, f1 = int(frame_range[0]), int(frame_range[1])
    frames = list(range(f0, f1 + 1))
    gfn = ground_z(ground)
    hips = _bn(rig, "Hips")
    legs = {sd: _leg(rig, sd) for sd in ("Left", "Right")}
    if not hips or any(not all(v[:3]) for v in legs.values()):
        log(f"ground_feet {rig.name}: skipped (no Hips / leg bones)")
        return {"skipped": "bones"}
    ad = rig.animation_data
    if ad and ad.nla_tracks.get(GROUND_TRACK):
        ad.nla_tracks.remove(ad.nla_tracks[GROUND_TRACK])
    bones = [hips] + [b for v in legs.values() for b in v if b]
    bones += [rig.data.bones[b].parent.name for b in (legs["Left"][0], legs["Right"][0])
              if rig.data.bones[b].parent and rig.data.bones[b].parent.name not in bones]
    car = {rig.name: carrier} if carrier is not None else None
    S = _sample([rig], frames, {rig.name: bones}, car)[rig.name]
    # contact heights of ankle and ball over flat rig ground (rig space z, x world scale)
    h = {}
    for sd, (_, _, fb, tb) in legs.items():
        hz = []
        for b in (fb, tb):
            if not b:
                hz.append(0.0)
                continue
            zs = sorted((W.to_scale().z * T[b].translation.z) for W, T in S)
            hz.append(zs[max(0, len(zs) // 20)])
        h[sd] = hz
    before = _gaps(S, legs, gfn, h)
    con = {sd: _contacts([tuple(r[sd][0]) if r[sd] else (0, 0, 0) for r in before], fps, ground=gfn)
           for sd in legs}
    # planted feet tilt to the ground plane under them (pitch from ankle to ball, roll across), weighted by a
    # smoothed stance; then the vertical correction makes the tilted foot's clearance the clip's own over flat
    # rig ground
    stance = {sd: _smooth([1.0 if c else 0.0 for c in con[sd]], 2) for sd in legs}
    tilt = {sd: [] for sd in legs}
    dz = {sd: [] for sd in legs}
    misses = 0
    I3 = Matrix.Identity(3)
    for i, ((W, T), row) in enumerate(zip(S, before)):
        s = W.to_scale().z
        Wi3 = W.to_3x3().inverted()
        origin = W.translation
        g0 = gfn(origin.x, origin.y)
        for sd, (_, _, fb, tb) in legs.items():
            if row[sd] is None or g0 is None:
                dz[sd].append(0.0)
                tilt[sd].append(I3)
                misses += 1
                continue
            A = T[fb].translation
            B = T[tb].translation if tb else None
            R = I3
            if max_tilt > 0 and stance[sd][i] > 0.01:
                nw = _plane_normal(gfn, W @ A, W @ B if B is not None else None)
                if nw is not None:
                    q = Vector((0.0, 0.0, 1.0)).rotation_difference((Wi3 @ nw).normalized())
                    if q.angle > 1e-6:
                        R = Quaternion(q.axis, min(q.angle, math.radians(max_tilt)) * stance[sd][i]).to_matrix()
            tilt[sd].append(R)
            pts = [(A, h[sd][0])] + ([(A + R @ (B - A), h[sd][1])] if B is not None else [])
            gap = None
            for p_, hh in pts:
                pw = W @ p_
                g = gfn(pw.x, pw.y)
                if g is not None and (gap is None or pw.z - hh - g < gap):
                    gap = pw.z - hh - g
            clip_gap = min(s * T[b].translation.z - hb for b, hb in ((fb, h[sd][0]), (tb, h[sd][1])) if b)
            clip_gap += origin.z - g0                                  # the carrier may float / sink itself
            d = clip_gap - (gap if gap is not None else row[sd][1])
            dz[sd].append(max(-max_adjust, min(max_adjust, d)))
    for sd in dz:
        dz[sd] = _smooth(dz[sd], smooth)
    low = [min(0.0, dz["Left"][i], dz["Right"][i]) for i in range(len(frames))]
    k = smooth + 2                                     # erode then blur: never above the lower foot's need
    pelvis = _smooth([min(low[max(0, i - k):i + k + 1]) for i in range(len(low))], k)
    poses, unreach = [], 0
    for i, (W, T) in enumerate(S):
        Wi3 = W.to_3x3().inverted()
        dp = Wi3 @ Vector((0.0, 0.0, pelvis[i]))
        P = {}
        P[hips] = Matrix.Translation(dp) @ T[hips]
        for sd, (ub, lb, fb, tb) in legs.items():
            pb = rig.data.bones[ub].parent.name
            par = Matrix.Translation(dp) @ T[pb]
            Mu, Ml, Mf = (Matrix.Translation(dp) @ T[b] for b in (ub, lb, fb))
            H, K, A = Mu.translation, Ml.translation, Mf.translation
            Tgt = A + Wi3 @ Vector((0.0, 0.0, dz[sd][i] - pelvis[i]))
            K2, A2, Ru, Rl, ok = _two_bone(H, K, A, Tgt, Vector((0.0, -1.0, 0.0)))
            unreach += not ok
            Mu2 = _rot_about(Ru, H, H) @ Mu
            Ml2 = _rot_about(Rl, K, K2) @ Ml
            Rn = tilt[sd][i]
            Mf2 = _rot_about(Rn, A, A2) @ Mf
            P[pb] = par
            P[ub], P[lb], P[fb] = Mu2, Ml2, Mf2
        poses.append(P)
    keyed = [hips] + [b for sd in legs for b in legs[sd][:3]]

    def parent_of(i, name):
        p = rig.data.bones[name].parent
        return poses[i][p.name] if p and p.name in poses[i] else Matrix.Identity(4)

    _bake_pose(rig, GROUND_TRACK, frames, [{b: P[b] for b in keyed} for P in poses], parent_of)
    S2 = _sample([rig], frames, {rig.name: bones}, car)[rig.name]
    after = _gaps(S2, legs, gfn, h)
    out = {"before": _gap_stats(before, con), "after": _gap_stats(after, con), "unreachable": unreach,
           "no_ground": misses}
    qa = _opt("motionqa")
    if qa is not None and hasattr(qa, "clip_stats"):
        try:
            for tag, rows in (("qa_before", before), ("qa_after", after)):
                lr = [[tuple(r[sd][0]) for r in rows if r[sd]] for sd in ("Left", "Right")]
                sole = min(min(sorted(p[2] - (gfn(p[0], p[1]) or 0.0) for p in pts)[len(pts) // 20] for pts in lr if pts), 0.5)
                out[tag] = qa.clip_stats(lr[0], lr[1], fps, ground=gfn, sole_cm=sole * 100.0)
        except Exception as e:                                         # noqa: BLE001
            _once("qa_cs", f"motionqa.clip_stats failed ({e})")
    b_, a_ = out["before"], out["after"]
    if b_.get("contacts"):
        log(f"ground_feet {rig.name}: penetration max {b_['penetration_max_cm']:.1f} -> "
            f"{a_['penetration_max_cm']:.1f} cm, float mean {b_['float_mean_cm']:.1f} -> {a_['float_mean_cm']:.1f} cm")
    return out


# ---------------------------------------------------------------- 6. hands on targets
def _grip(rig, side):
    """(hand bone, grip point in its rest space): agents.grip_local when it works, else the palm (hand tail)."""
    try:
        from .agents import grip_local
        return grip_local(rig, side)
    except Exception:                                                  # noqa: BLE001
        hb = _bn(rig, side + "Hand")
        b = rig.data.bones[hb]
        return hb, b.matrix_local.inverted() @ (b.head_local.lerp(b.tail_local, 0.8))


def _target_fn(t, f0):
    if t is None:
        return lambda f, dg: None
    if isinstance(t, bpy.types.Object):
        return lambda f, dg: t.evaluated_get(dg).matrix_world.translation.copy()
    if callable(t):
        return lambda f, dg: t(f)
    if isinstance(t, dict):
        return lambda f, dg: t.get(f)
    return lambda f, dg: t[f - f0] if 0 <= f - f0 < len(t) else None


def hand_ik(rig, targets_left, targets_right, frame_range, influence=1.0, carrier=None):
    """Arms reaching moving targets: per frame, two-bone IK of each arm (shoulder fixed, elbow plane kept) so the
    hand's grip point (agents.grip_local) lands on the target (world point), the hand keeping its orientation.
    targets_*: [point per frame from frame_range[0]], {frame: point}, callable(frame) -> point, an object
    (followed) or None (that arm untouched); a None point leaves that frame as is. influence blends toward the
    target. Baked on a REPLACE track on top (HANDS_TRACK). Returns {"Left"|"Right": {"before_cm", "max_cm",
    "mean_cm", "unreachable"}}."""
    f0, f1 = int(frame_range[0]), int(frame_range[1])
    frames = list(range(f0, f1 + 1))
    arms = {sd: _arm(rig, sd) for sd, t in (("Left", targets_left), ("Right", targets_right)) if t is not None}
    arms = {sd: v for sd, v in arms.items() if all(v)}
    if not arms:
        log(f"hand_ik {rig.name}: skipped (no targets / arm bones)")
        return {"skipped": "targets"}
    ad = rig.animation_data
    if ad and ad.nla_tracks.get(HANDS_TRACK):
        ad.nla_tracks.remove(ad.nla_tracks[HANDS_TRACK])
    grips = {sd: _grip(rig, sd) for sd in arms}
    bones = []
    for sd, v in arms.items():
        bones += v + [rig.data.bones[v[0]].parent.name, grips[sd][0]]
    bones = list(dict.fromkeys(bones))
    tf = {"Left": _target_fn(targets_left, f0), "Right": _target_fn(targets_right, f0)}
    sc = bpy.context.scene
    keep = sc.frame_current
    car = {rig.name: carrier} if carrier is not None else None
    S = _sample([rig], frames, {rig.name: bones}, car)[rig.name]
    tg = []
    for f in frames:                                                   # targets may be animated objects
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        tg.append({sd: tf[sd](f, dg) for sd in arms})
    sc.frame_set(keep)
    poses, unreach, before = [], {sd: 0 for sd in arms}, {sd: [] for sd in arms}
    for i, (W, T) in enumerate(S):
        Wi = W.inverted()
        P = {}
        for sd, (ab, fb, hb) in arms.items():
            gb, off = grips[sd]
            Ma, Mfa, Mh = T[ab], T[fb], T[hb]
            P[rig.data.bones[ab].parent.name] = T[rig.data.bones[ab].parent.name]
            g = T[gb] @ Vector(off)
            t = tg[i][sd]
            if t is None:
                P[ab], P[fb], P[hb] = Ma, Mfa, Mh
                continue
            t = Wi @ Vector(t)
            before[sd].append((W @ g - W @ t).length)
            S_, E, Wr = Ma.translation, Mfa.translation, Mh.translation
            want = Wr + (t - g)                                       # move the wrist so the grip lands
            want = Wr.lerp(want, influence)
            E2, W2, Ru, Rl, ok = _two_bone(S_, E, Wr, want, Vector((0.0, 1.0, -0.3)))
            unreach[sd] += not ok
            P[ab] = _rot_about(Ru, S_, S_) @ Ma
            P[fb] = _rot_about(Rl, E, E2) @ Mfa
            P[hb] = Matrix.Translation(W2 - Wr) @ Mh
        poses.append(P)
    keyed = [b for v in arms.values() for b in v]

    def parent_of(i, name):
        p = rig.data.bones[name].parent
        return poses[i][p.name] if p and p.name in poses[i] else Matrix.Identity(4)

    _bake_pose(rig, HANDS_TRACK, frames, [{b: P[b] for b in keyed} for P in poses], parent_of)
    S2 = _sample([rig], frames, {rig.name: bones}, car)[rig.name]
    out = {}
    for sd in arms:
        gb, off = grips[sd]
        err = [(W @ (T[gb] @ Vector(off)) - Vector(tg[i][sd])).length
               for i, (W, T) in enumerate(S2) if tg[i][sd] is not None]
        out[sd] = {"before_cm": max(before[sd], default=0.0) * 100, "max_cm": max(err, default=0.0) * 100,
                   "mean_cm": sum(err) / max(1, len(err)) * 100, "unreachable": unreach[sd]}
    log(f"hand_ik {rig.name}: " + ", ".join(f"{sd} {v['before_cm']:.1f} -> max {v['max_cm']:.2f} cm"
                                             for sd, v in out.items()))
    return out


# ---------------------------------------------------------------- 7. Mixamo walkers
def plant_mixamo(rig, action, close_loop=True, align=True):
    """Root planting for a Mixamo-retargeted walk (agents.retarget_fbx keys 0..L-1, one cycle): like the CMU
    walker path (mocap.plant_root), the hips keep only their periodic surge and sway and the rig must travel at
    the returned speed (m per action frame) along its -Y. close_loop: also key frame L with frame 0's values on
    every channel, so the loop [0, L] closes without a pop (an already closed loop is left as is). Returns plant_root's dict ({"speed", "heading",
    "lap"})."""
    from . import mocap
    keys = sorted({int(round(kp.co[0])) for fc in action.fcurves for kp in fc.keyframe_points})
    if len(keys) < 4:
        log(f"plant_mixamo {rig.name}: skipped (only {len(keys)} keys)")
        return {"speed": 0.0, "heading": 0.0, "lap": 0.0}
    rot = [fc for fc in action.fcurves if "rotation" in fc.data_path]
    closed = bool(rot) and all(abs(fc.evaluate(keys[0]) - fc.evaluate(keys[-1])) < 1e-3 for fc in rot)
    frames = keys[:-1] if closed else keys                 # an already closed loop: its last key is the first
    if close_loop and not closed:
        Lf = frames[-1] + (frames[1] - frames[0])
        for fc in action.fcurves:
            fc.keyframe_points.insert(Lf, fc.evaluate(frames[0]), options={"REPLACE", "FAST"})
            fc.update()
    out = mocap.plant_root(rig, action, frames, align=align)
    log(f"plant_mixamo {rig.name}: {out['speed'] * 30:.2f} m/s at 30 fps, heading {out['heading']:.1f} deg")
    return out
