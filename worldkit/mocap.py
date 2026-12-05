"""CMU BVH mocap -> MPFB `cmu_mb` rig retargeting, baked to keyframes.

The CMU (cgspeed MotionBuilder-friendly) BVH files use the exact bone names of MPFB's
`cmu_mb` rig, but the rest poses differ (BVH: T-ish pose, MPFB: A-pose) and so do the
bone rolls and proportions. Retargeting therefore works on world-space deltas:

    target_rot(f) = source_rot(f) @ source_rest_rot^-1 @ target_calib_rot

where `target_calib` is the MPFB rest skeleton swung bone by bone so every bone points
where the BVH rest bone points. Twist differences cancel out because both rest frames
are related by a constant per bone. Root translation is scaled by the leg-length ratio.

Usage inside Blender:
    from worldkit import mocap
    clip = mocap.load_clip("/path/07_01.bvh")          # sampled once, reusable
    mocap.apply_clip(rig_obj, clip, frame_start=1, speed=1.0, loop_to=240)
"""
import math
import os
import pickle

import addon_utils
import bpy
from mathutils import Matrix, Quaternion, Vector

LEG = ("LeftUpLeg", "LeftLeg", "LeftFoot")
_CLIP_CACHE = {}


def _ordered(names_to_parent):
    """Bone names, parents before children."""
    out, seen = [], set()

    def visit(n):
        if n in seen:
            return
        p = names_to_parent.get(n)
        if p:
            visit(p)
        seen.add(n)
        out.append(n)

    for n in names_to_parent:
        visit(n)
    return out


AA_SIGMA = 0.4      # scene frames: Gaussian anti-alias before decimating a faster capture (120 -> 30 fps: 1.6 samples)


def bvh_rate(path):
    """Capture rate of a BVH file (1 / its 'Frame Time'), or None."""
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                if line.strip().lower().startswith("frame time"):
                    return 1.0 / float(line.split(":")[1])
    except (OSError, ValueError, ZeroDivisionError, IndexError):
        pass
    return None


def blend_matrices(mats, weights):
    """Weighted mean of rigid transforms: translations averaged, rotations as sign-aligned quaternions (the
    normalised weighted sum: accurate for the small spreads of neighbouring samples)."""
    tot = sum(weights)
    ref = mats[max(range(len(mats)), key=lambda i: weights[i])].to_quaternion()
    q = Quaternion((0.0, 0.0, 0.0, 0.0))
    t = Vector((0.0, 0.0, 0.0))
    for M, w in zip(mats, weights):
        qi = M.to_quaternion()
        if qi.dot(ref) < 0:
            qi.negate()
        q = Quaternion((q.w + w * qi.w, q.x + w * qi.x, q.y + w * qi.y, q.z + w * qi.z))
        t += M.translation * w
    q.normalize()
    return Matrix.Translation(t / tot) @ q.to_matrix().to_4x4()


def resample_frames(times, samples, at, sigma=AA_SIGMA):
    """Per-bone matrices at times `at` from samples at `times` (both in scene frames): a Gaussian of `sigma` frames
    (anti-alias) when sigma > 0, else linear between the two neighbours."""
    import bisect
    out = []
    names = list(samples[0]) if samples else []
    for T in at:
        if sigma > 0:
            lo = bisect.bisect_left(times, T - 3 * sigma)
            hi = bisect.bisect_right(times, T + 3 * sigma)
            idx = list(range(lo, hi)) or [min(len(times) - 1, max(0, bisect.bisect_left(times, T)))]
            w = [math.exp(-0.5 * ((times[i] - T) / sigma) ** 2) for i in idx]
        else:
            j = min(len(times) - 1, max(1, bisect.bisect_left(times, T)))
            span = (times[j] - times[j - 1]) or 1.0
            u = min(1.0, max(0.0, (T - times[j - 1]) / span))
            idx, w = [j - 1, j], [1.0 - u, u]
        if len(idx) == 1 or max(w) >= 1.0 - 1e-9:
            out.append(dict(samples[idx[max(range(len(idx)), key=lambda k: w[k])]]))
            continue
        out.append({n: blend_matrices([samples[i][n] for i in idx], w) for n in names})
    return out


def load_clip(path, fps=None, cache_dir=None):
    """Import a BVH, sample every scene frame of it, delete the armature.

    Returns a dict with rest/frame matrices in the source armature space, rotated so the
    performer's left points to -X... (normalised later against each target).
    Results are cached in memory and, if cache_dir is given, pickled to disk.
    """
    scene = bpy.context.scene
    fps = fps or scene.render.fps
    key = (os.path.abspath(path), fps)
    if key in _CLIP_CACHE:
        return _CLIP_CACHE[key]
    pkl = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        pkl = os.path.join(cache_dir, f"{os.path.basename(path)}.{fps}fps.v3.pkl")
        if os.path.exists(pkl) and os.path.getmtime(pkl) > os.path.getmtime(path):
            with open(pkl, "rb") as fh:
                clip = pickle.load(fh)
            clip = _unpickle(clip)
            _CLIP_CACHE[key] = clip
            return clip

    addon_utils.enable("io_anim_bvh", default_set=True)
    # The importer must run in the active scene (it switches modes), but sampling happens in
    # a throwaway scene: frame_set on the real scene would re-evaluate every character
    # already built there (minutes per clip once a crowd exists).
    user_scene = scene
    old_fps = scene.render.fps
    scene.render.fps = fps
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(filepath=path, axis_forward="-Z", axis_up="Y", rotate_mode="NATIVE",
                            use_fps_scale=True, update_scene_fps=False, update_scene_duration=False,
                            frame_start=1, global_scale=1.0)
    scene.render.fps = old_fps
    src = [o for o in bpy.data.objects if o not in before][0]
    scene = bpy.data.scenes.new("_worldkit_bvh")
    scene.render.fps = fps
    scene.collection.objects.link(src)
    for c in list(src.users_collection):
        if c is not scene.collection:
            c.objects.unlink(src)
    scene.frame_set(1)  # creates the view layer depsgraph (None until first evaluation)
    depsgraph = scene.view_layers[0].depsgraph
    act = src.animation_data.action
    f0, f1 = (int(round(v)) for v in act.frame_range)

    parents = {b.name: (b.parent.name if b.parent else None) for b in src.data.bones}
    mw = src.matrix_world.copy()
    rest = {b.name: mw @ b.matrix_local for b in src.data.bones}
    lengths = {b.name: b.length * mw.to_scale()[0] for b in src.data.bones}
    # Sample the capture at its own rate (keys sit every fps/src_fps frames), then low-pass and resample to the
    # scene rate (resample_frames): picking every 4th sample of a 120 fps capture aliased its jitter into the
    # 30 fps motion, and a rate that does not divide 120 (25 fps) interpolated Euler keys linearly.
    src_fps = bvh_rate(path) or fps
    dt = fps / src_fps                                   # scene frames between two capture samples
    times, caps = [], []
    k = 0
    while True:
        t = f0 + k * dt
        if t > f1 + 1e-6:
            break
        scene.frame_set(int(math.floor(t)), subframe=t - math.floor(t))
        ev = src.evaluated_get(depsgraph)
        times.append(t)
        caps.append({pb.name: mw @ pb.matrix for pb in ev.pose.bones})
        k += 1
    # cgspeed CMU files carry an added T-pose as their first BVH frame; after fps scaling it
    # bleeds into the first two scene frames, so start sampling at f0 + 2.
    frames = resample_frames(times, caps, [float(f) for f in range(f0 + 2, f1 + 1)], sigma=AA_SIGMA if dt < 1 else 0.0)

    arm = src.data
    bpy.data.objects.remove(src, do_unlink=True)
    bpy.data.armatures.remove(arm)
    bpy.data.actions.remove(act)
    bpy.data.scenes.remove(scene)
    scene = user_scene

    clip = {"name": os.path.splitext(os.path.basename(path))[0], "parents": parents, "rest": rest,
            "lengths": lengths, "frames": frames, "fps": fps, "src_fps": src_fps}
    if pkl:
        with open(pkl, "wb") as fh:
            pickle.dump(_picklable(clip), fh)
    _CLIP_CACHE[key] = clip
    return clip


def _picklable(clip):
    m = lambda M: [list(r) for r in M]
    return {**clip, "rest": {k: m(v) for k, v in clip["rest"].items()},
            "frames": [{k: m(v) for k, v in fr.items()} for fr in clip["frames"]]}


def _unpickle(clip):
    return {**clip, "rest": {k: Matrix(v) for k, v in clip["rest"].items()},
            "frames": [{k: Matrix(v) for k, v in fr.items()} for fr in clip["frames"]]}


def _left_xy(heads):
    v = heads["LeftUpLeg"] - heads["RightUpLeg"]
    v.z = 0
    return v.normalized()


def _calibrate(rig, clip):
    """Per-target constants: facing fix, scale, calibrated (swung) target rest matrices."""
    bones = rig.data.bones
    t_rest = {b.name: b.matrix_local.copy() for b in bones}
    t_par = {b.name: (b.parent.name if b.parent else None) for b in bones}
    order = _ordered(t_par)

    # Facing: rotate the source about Z so its left side matches the target's.
    s_left = _left_xy({k: v.translation for k, v in clip["rest"].items()})
    t_left = _left_xy({k: v.translation for k, v in t_rest.items()})
    yaw = math.atan2(s_left.cross(t_left).z, s_left.dot(t_left))
    F = Matrix.Rotation(yaw, 4, "Z")

    s_leg = sum(clip["lengths"][n] for n in LEG)
    t_leg = sum(bones[n].length for n in LEG)
    scale = t_leg / s_leg

    s_rest = {k: F @ v for k, v in clip["rest"].items()}
    calib = {}
    for n in order:
        p = t_par[n]
        M = (calib[p] @ t_rest[p].inverted() @ t_rest[n]) if p else t_rest[n].copy()
        if p and n in s_rest and bones[n].length > 1e-4 and clip["lengths"].get(n, 0) > 1e-4:
            cur = M.col[1].xyz.normalized()
            want = s_rest[n].col[1].xyz.normalized()
            q = cur.rotation_difference(want)
            R = q.to_matrix() @ M.to_3x3()
            M = Matrix.Translation(M.translation) @ R.to_4x4()
        calib[n] = M
    return {"F": F, "scale": scale, "t_rest": t_rest, "t_par": t_par, "order": order,
            "calib": calib, "s_rest_inv": {k: v.to_3x3().inverted() for k, v in s_rest.items()}}


def _fcurve(action, path, index, group):
    try:
        return action.fcurves.new(path, index=index, action_group=group)
    except RuntimeError:
        return action.fcurves.find(path, index=index)


_CYCLE_BONES = ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot",
                "RightToeBase", "Spine", "Spine1", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                "RightShoulder", "RightArm", "RightForeArm", "RightHand")
SEAM_W = 8          # frames over which a loop's end eases into its start (seamless)


def find_cycle(clip, min_len=None):
    """(start, end) source frames of the most self-similar span: the whole body relative to the hips (so heading and
    travel don't count), plus the hips' height, compared over three-frame windows (pose AND velocity match: the old
    11-bone single-frame match left the haul crews a 14 cm hips jump and a 13.6 deg forearm snap every lap),
    searched away from the clip's ends where performers start and stop. Cached on the clip."""
    if "cycle" in clip:
        return clip["cycle"]
    import numpy as np
    frames = clip["frames"]
    n = len(frames)
    if n < 16:
        clip["cycle"] = (0, n - 1)
        return clip["cycle"]
    bones = [b for b in _CYCLE_BONES if b in frames[0]]
    Q = np.empty((n, len(bones), 4))
    hz = np.empty(n)
    for i, fr in enumerate(frames):
        hinv = fr["Hips"].to_3x3().inverted()
        for k, b in enumerate(bones):
            Q[i, k] = tuple((hinv @ fr[b].to_3x3()).to_quaternion())
        hz[i] = fr["Hips"].translation.z
    leg = sum(clip["lengths"].get(b, 0.0) for b in LEG) or 1.0
    min_len = min_len or max(12, n // 5)
    lo, hi = max(1, n // 10), n - max(1, n // 10)          # j + 1 must exist
    best = (float("inf"), 0, n - 1)

    def row(i):
        return (1.0 - np.abs(np.einsum("bk,jbk->jb", Q[i], Q))).sum(1) + 4.0 * ((hz - hz[i]) / leg) ** 2

    rows = {}
    for i in range(lo, n // 2):
        for r in (i - 1, i, i + 1):
            if r not in rows:
                rows[r] = row(r)
        rows.pop(i - 2, None)
        j = np.arange(i + min_len, hi - 1)
        if not len(j):
            continue
        d = rows[i][j] + 0.5 * (rows[i - 1][j - 1] + rows[i + 1][j + 1])
        k = int(np.argmin(d))
        if d[k] < best[0]:
            best = (float(d[k]), i, int(j[k]))
    clip["cycle"] = (best[1], best[2])
    return clip["cycle"]


def seamless(clip, c0, c1, w=None):
    """Frames c0..c1 of a loop with the last w frames eased (smoothstep, slerp) into the frames just before c0, the
    hips moved by the span's horizontal travel: the end then runs into the start with matching pose and velocity
    (no snap at the seam, whatever find_cycle could match). Cached on the clip."""
    key = ("seamless", c0, c1, w)
    cache = clip.setdefault("_views", {})
    if key in cache:
        return cache[key]
    frames = clip["frames"]
    L = c1 - c0
    w = max(0, min(w or SEAM_W, L // 4, c0))
    out = list(frames[c0:c1 + 1])
    if w >= 2:
        d = frames[c1]["Hips"].translation - frames[c0]["Hips"].translation
        travel = Vector((d.x, d.y, 0.0))
        for k in range(w):
            a = (k + 1) / (w + 1)
            a = a * a * (3 - 2 * a)
            i = L - w + k
            pre = frames[c0 - w + k]
            fr = {}
            for nme, M in out[i].items():
                P = pre[nme]
                if nme == "Hips":
                    P = Matrix.Translation(travel) @ P
                fr[nme] = blend_matrices([M, P], [1.0 - a, a])
            out[i] = fr
    cache[key] = out
    return out


FINGER_WORDS = ("Finger", "Thumb")   # CMU's finger channels are capture noise (up to 30 deg a frame, 119 deg pops)


def _is_finger(name):
    return any(w in name for w in FINGER_WORDS)


def apply_clip(rig, clip, frame_start=1, speed=1.0, loop_to=None, root_motion=True, face_forward=True,
               relax_fingers=True):
    """Bake `clip` onto MPFB armature `rig` (cmu_mb rig) as a new action.

    frame_start: scene frame where the clip begins. speed: playback rate (0.8 = slower).
    loop_to: if set, the clip is repeated (with root motion accumulated) until this frame.
    face_forward: rotate the motion so the performer starts facing the rig's -Y (MPFB front).
    root_motion: True keeps the hips travel, False pins the hips over the rig origin (in place), "residual"
    removes only the mean travel of the looped span: the hips keep their within-step surge and sway, so a rig
    moved forward at the clip's mean speed (lap_speed) plants its feet instead of sliding them.
    relax_fingers: finger and thumb bones keep their rest pose relative to the hand (the CMU finger channels are
    noise); grip roles curl them afterwards (agents._curl).
    """
    C = _calibrate(rig, clip)
    F, s, order = C["F"], C["scale"], C["order"]
    t_rest, t_par, calib, s_rest_inv = C["t_rest"], C["t_par"], C["calib"], C["s_rest_inv"]
    frames = clip["frames"]
    n_src = len(frames)

    # Heading: turn the whole motion about Z so the performer faces the rig's forward on the
    # clip's first frame — the rig object's rotation then sets the walking direction.
    FF = F
    if face_forward:
        fr0 = frames[0]
        l0 = _left_xy({k: (F @ fr0[k]).translation for k in ("LeftUpLeg", "RightUpLeg")})
        lt = _left_xy({k: t_rest[k].translation for k in ("LeftUpLeg", "RightUpLeg")})
        FF = Matrix.Rotation(math.atan2(l0.cross(lt).z, l0.dot(lt)), 4, "Z") @ F

    # Looping plays the most self-similar span [c0, c1) of the clip (see find_cycle), so laps
    # join without a pose snap; root motion advances by the hips travel of one span per lap.
    c0, c1 = (find_cycle(clip) if loop_to else (0, n_src - 1))
    span = max(1, c1 - c0)
    hips0 = (FF @ frames[c0]["Hips"]).translation
    hips_end = (FF @ frames[c1]["Hips"]).translation
    lap = Vector((hips_end.x - hips0.x, hips_end.y - hips0.y, 0)) * s
    if root_motion == "residual" and lap.length > 1e-6:      # head along the span's mean travel (rig -Y)
        FF = Matrix.Rotation(math.atan2(-lap.x, -lap.y), 4, "Z") @ FF
        hips0 = (FF @ frames[c0]["Hips"]).translation
        hips_end = (FF @ frames[c1]["Hips"]).translation
        lap = Vector((hips_end.x - hips0.x, hips_end.y - hips0.y, 0)) * s

    # a looping clip is keyed up to loop_to and no further (keys past it only cost memory: a cached agent
    # library of looping clips was 7 M keys, most of them after the loop)
    last = loop_to if loop_to else frame_start + int((n_src - 1 - c0) / speed)

    rig.animation_data_create()
    action = bpy.data.actions.new(f"{rig.name}.{clip['name']}")
    rig.animation_data.action = action
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"

    keys = {n: {"q": [], "loc": []} for n in order}
    prev_q = {}
    times = []
    view = seamless(clip, c0, c1) if loop_to else None
    for tf in range(frame_start, last + 1):
        src_f = (tf - frame_start) * speed
        laps, rem = divmod(src_f, span) if loop_to else (0, min(src_f, n_src - 1 - c0))
        i = c0 + int(rem)
        fr = view[i - c0] if view else frames[i]
        u = rem - int(rem)
        if u > 1e-6:                                     # a playback rate != 1 lands between samples: interpolate
            nxt = view[i - c0 + 1] if view else frames[min(n_src - 1, i + 1)]
            fr = {nme: blend_matrices([M, nxt[nme]], [1.0 - u, u]) for nme, M in fr.items()}
        offset = lap * laps
        P = {}
        for n in order:
            p = t_par[n]
            if n in fr and not (relax_fingers and _is_finger(n)):
                R = (FF @ fr[n]).to_3x3() @ s_rest_inv[n] @ calib[n].to_3x3()
            else:
                R = ((P[p] @ t_rest[p].inverted() @ t_rest[n]) if p else t_rest[n]).to_3x3()
            if p:
                head = (P[p] @ t_rest[p].inverted() @ t_rest[n]).translation
            else:
                h = (FF @ fr["Hips"]).translation
                if root_motion == "residual":          # within-span travel minus the span's mean travel
                    u = (i - c0 + (rem - int(rem))) / span
                    head = Vector((t_rest[n].translation.x + (h.x - hips0.x) * s - lap.x * u,
                                   t_rest[n].translation.y + (h.y - hips0.y) * s - lap.y * u, h.z * s))
                else:
                    head = Vector(((h.x - hips0.x) * s + offset.x if root_motion else t_rest[n].translation.x,
                                   (h.y - hips0.y) * s + offset.y if root_motion else t_rest[n].translation.y,
                                   h.z * s))
            P[n] = Matrix.Translation(head) @ R.to_4x4()
            parent_frame = (P[p] @ t_rest[p].inverted() @ t_rest[n]) if p else t_rest[n]
            basis = parent_frame.inverted() @ P[n]
            q = basis.to_quaternion()
            if n in prev_q and q.dot(prev_q[n]) < 0:
                q.negate()
            prev_q[n] = q
            keys[n]["q"].append(q)
            keys[n]["loc"].append(basis.translation)
        times.append(tf)

    for n in order:
        pb = rig.pose.bones[n]
        base = f'pose.bones["{n}"]'
        chans = [("rotation_quaternion", 4, keys[n]["q"])]
        if t_par[n] is None:
            chans.append(("location", 3, keys[n]["loc"]))
        for prop, width, vals in chans:
            for idx in range(width):
                fc = _fcurve(action, f"{base}.{prop}", idx, n)
                fc.keyframe_points.add(len(times))
                co = [c for t, v in zip(times, vals) for c in (t, v[idx])]
                fc.keyframe_points.foreach_set("co", co)
                fc.update()
    # Blender 4.4+ slotted actions: fcurves created through the legacy API live in a slot
    # that is not auto-assigned when the action was set before the slot existed.
    if hasattr(rig.animation_data, "action_slot") and action.slots and rig.animation_data.action_slot is None:
        rig.animation_data.action_slot = action.slots[0]
    return action


# ---------------------------------------------------------------- composing clips
# Clips are plain dicts of per-frame bone matrices (source armature space), so new motions can be made
# from existing ones before retargeting: trim a span, hold a pose, put one clip's upper body on another
# clip's legs, or pin a limb in a fixed pose (an arm holding a load on the shoulder). Only the bones'
# world rotations and the hips translation are read by apply_clip, so that is all these functions set.

def _children(parents):
    kids = {}
    for b, p in parents.items():
        kids.setdefault(p, []).append(b)
    return kids


def _subtree(parents, roots):
    kids, out, stack = _children(parents), [], list(roots)
    while stack:
        b = stack.pop()
        if b not in out:
            out.append(b)
            stack += kids.get(b, [])
    return [b for b in _ordered(parents) if b in out]


def _heading(fr):
    v = fr["LeftUpLeg"].translation - fr["RightUpLeg"].translation
    return math.atan2(v.y, v.x)


def _rot(M):
    return M.to_3x3().normalized()


def trim(clip, start, end, name=None):
    """Frames [start, end) of `clip` as a new clip (find_cycle then searches this span only)."""
    out = {k: v for k, v in clip.items() if k != "cycle"}
    out["frames"] = clip["frames"][start:end]
    out["name"] = name or f"{clip['name']}[{start}:{end}]"
    return out


def arms_up(clip, margin=0.03, spread=0.75, level=0.09):
    """Per-frame gesture flags: both hands above the head by `margin` of the performer's height (waving,
    cheering), or both arms spread level like a T (hands more than `spread` x height apart, each within
    `level` x height of its shoulder)."""
    rest = clip["rest"]
    zs = [m.translation.z for m in rest.values()]
    h = max(1e-6, max(zs) - min(zs))
    need = ("LeftHand", "RightHand", "Head")
    out = []
    for f in clip["frames"]:
        if not all(n in f for n in need):
            out.append(False)
            continue
        lh, rh = f["LeftHand"].translation, f["RightHand"].translation
        hz = f["Head"].translation.z + margin * h
        up = lh.z > hz and rh.z > hz
        t = ("LeftArm" in f and "RightArm" in f and (lh - rh).length > spread * h
             and abs(lh.z - f["LeftArm"].translation.z) < level * h and abs(rh.z - f["RightArm"].translation.z) < level * h)
        out.append(up or t)
    return out


def calm(clip, margin=0.03, pad=10, min_share=0.2):
    """The longest span of `clip` in which the hands never both go above the head nor spread level like a T (no
    waving, cheering or T-pose in a working role, arms_up()), `pad` frames clear of any gesture; the clip itself when it has none (so nothing changes for
    clips that never wave). Falls back to the whole clip when the calm span is shorter than `min_share` of it."""
    up = arms_up(clip, margin)
    if not any(up):
        return clip
    n = len(up)
    best, a = (0, 0), None
    for i, u in enumerate(up + [True]):
        if not u and a is None:
            a = i
        elif u and a is not None:
            lo, hi = (a + pad if a > 0 else a), (i - pad if i < n else i)
            if hi - lo > best[1] - best[0]:
                best = (lo, hi)
            a = None
    if best[1] - best[0] < min_share * n:
        return clip
    return trim(clip, best[0], best[1], name=f"{clip['name']}~calm[{best[0]}:{best[1]}]")


def layer(base, over, bones, base_frame=None, mode="world", name=None):
    """`base` with `bones` (and everything below them) moving like `over`.

    base_frame: hold the base at this frame (a kneeling or seated pose) and play `over` on top; the
    result then lasts as long as `over`. mode "world": the layered bones keep their world orientation
    from `over` (turned to the base's heading), e.g. a bent-over torso put on kneeling legs; "local":
    they keep their rotation relative to their parent (an arm motion on any torso).
    """
    sel = _subtree(base["parents"], bones)
    bf, of = base["frames"], over["frames"]
    n = len(of) if base_frame is not None else len(bf)
    b_rest = {k: _rot(v) for k, v in base["rest"].items()}
    o_rest_inv = {k: _rot(v).inverted() for k, v in over["rest"].items()}
    frames = []
    for i in range(n):
        B = bf[base_frame] if base_frame is not None else bf[i % len(bf)]
        O = of[i % len(of)]
        fr = dict(B)
        Rz = Matrix.Rotation(_heading(B) - _heading(O), 3, "Z")
        for b in sel:
            if b not in O or b not in b_rest:
                continue
            delta = _rot(O[b]) @ o_rest_inv[b]                    # rotation away from the over clip's rest
            if mode == "world":
                R = Rz @ delta @ b_rest[b]
            else:
                p = base["parents"][b]
                dp = _rot(O[p]) @ o_rest_inv[p]
                R = (_rot(fr[p]) @ b_rest[p].inverted()) @ (dp.inverted() @ delta) @ b_rest[b]
            fr[b] = Matrix.Translation(B[b].translation) @ R.to_4x4()
        frames.append(fr)
    return {**{k: v for k, v in base.items() if k != "cycle"}, "frames": frames,
            "name": name or f"{base['name']}+{over['name']}"}


def aim(clip, dirs, ref="Spine1", name=None):
    """`clip` with some bones held in a fixed pose relative to bone `ref` (e.g. the chest).

    dirs: {bone: (forward, left, up)} direction each bone points to, in the performer's own frame at
    rest; bones below an aimed bone keep their rest pose relative to it (open hand)."""
    rest = clip["rest"]
    R0 = {k: _rot(v) for k, v in rest.items()}
    left = _left_xy({k: v.translation for k, v in rest.items()}).to_3d()
    up = Vector((0, 0, 1))
    fwd = left.cross(up)
    aimed = {}
    for b, (f, l, u) in dirs.items():
        want = (fwd * f + left * l + up * u).normalized()
        aimed[b] = R0[b].col[1].normalized().rotation_difference(want).to_matrix() @ R0[b]
    below = [b for b in _subtree(clip["parents"], list(dirs)) if b not in dirs]
    ref_inv = R0[ref].inverted()
    frames = []
    for fr in clip["frames"]:
        out = dict(fr)
        D = _rot(fr[ref]) @ ref_inv
        for b, R in aimed.items():
            out[b] = Matrix.Translation(fr[b].translation) @ (D @ R).to_4x4()
        for b in below:
            p = clip["parents"][b]
            out[b] = Matrix.Translation(fr[b].translation) @ (_rot(out[p]) @ R0[p].inverted() @ R0[b]).to_4x4()
        frames.append(out)
    return {**{k: v for k, v in clip.items() if k != "cycle"}, "frames": frames,
            "name": name or f"{clip['name']}+aim"}


# ---------------------------------------------------------------- reading and trimming baked actions
def _channels(action):
    ch = {}
    for fc in action.fcurves:
        ch[(fc.data_path, fc.array_index)] = fc
    return ch


def pose_track(rig, action, frames, bones):
    """Armature-space pose matrices of `bones` at each of `frames`, evaluated from the fcurves of
    `action` with forward kinematics (no depsgraph, no frame_set: fast with thousands of objects).
    Returns [{bone: Matrix}] (ancestors of the asked bones are included)."""
    db = rig.data.bones
    need = set()
    for b in bones:
        bb = db[b]
        while bb:
            need.add(bb.name)
            bb = bb.parent
    order = [b for b in _ordered({b.name: (b.parent.name if b.parent else None) for b in db}) if b in need]
    ch = _channels(action)
    rest = {b: db[b].matrix_local for b in order}
    rel = {b: (rest[db[b].parent.name].inverted() @ rest[b]) if db[b].parent else rest[b] for b in order}
    static = {b: (rig.pose.bones[b].rotation_quaternion.copy(), rig.pose.bones[b].location.copy()) for b in order}
    out = []
    for f in frames:
        M = {}
        for b in order:
            q0, l0 = static[b]
            q = Quaternion([ch[(f'pose.bones["{b}"].rotation_quaternion', i)].evaluate(f)
                            if (f'pose.bones["{b}"].rotation_quaternion', i) in ch else q0[i] for i in range(4)])
            loc = Vector([ch[(f'pose.bones["{b}"].location', i)].evaluate(f)
                          if (f'pose.bones["{b}"].location', i) in ch else l0[i] for i in range(3)])
            basis = Matrix.Translation(loc) @ q.normalized().to_matrix().to_4x4()
            p = db[b].parent
            M[b] = (M[p.name] @ rel[b] if p else rest[b]) @ basis
        out.append(M)
    return out


def _turn_root(rig, action, root, angle):
    """Turn the whole baked motion `angle` radians about the armature's Z (root bone keys only)."""
    b = rig.data.bones[root]
    C = b.matrix_local.inverted() @ Matrix.Rotation(angle, 4, "Z") @ b.matrix_local
    qf = [action.fcurves.find(f'pose.bones["{root}"].rotation_quaternion', index=i) for i in range(4)]
    lf = [action.fcurves.find(f'pose.bones["{root}"].location', index=i) for i in range(3)]
    if not all(qf) or not all(lf):
        return False
    frames = sorted({kp.co[0] for fc in qf + lf for kp in fc.keyframe_points})
    new = []
    for f in frames:
        q = Quaternion([fc.evaluate(f) for fc in qf]).normalized()
        loc = Vector([fc.evaluate(f) for fc in lf])
        M = C @ (Matrix.Translation(loc) @ q.to_matrix().to_4x4())
        new.append((f, M.to_quaternion(), M.translation))
    prev = None
    for f, q, loc in new:
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        prev = q
        for i, fc in enumerate(qf):
            fc.keyframe_points.insert(f, q[i], options={"REPLACE", "FAST"})
        for i, fc in enumerate(lf):
            fc.keyframe_points.insert(f, loc[i], options={"REPLACE", "FAST"})
    for fc in qf + lf:
        fc.update()
    return True


PLANT_SOFT_M = 0.012    # metres of foot-height difference over which the support passes from one foot to the other


def plant_root(rig, action, frames, lift=0.03, align=True):
    """Foot planting for a looping walk baked on `rig`: re-derive the hips' horizontal travel from the rig's own
    feet (each frame the lower foot is the planted one and must not move over the ground), so limb proportions
    that differ from the performer's no longer make planted feet slide. The hips keep only the periodic part of
    that travel (they surge and sway around the mean); the rig must then move at the returned mean speed along
    its -Y. frames: the keyed frames of one loop (the key after the last one is the loop's start again).
    align: first turn the whole motion so the feet's travel runs exactly along -Y (no sideways slide).
    Returns {"speed": m per frame, "heading": deg between the travel and -Y (before align), "lap": m}."""
    if align:
        first = plant_root(rig, action, frames, lift, align=False)
        if abs(first["heading"]) > 0.3 and _turn_root(rig, action, "Hips" if "Hips" in rig.data.bones else "mixamorig:Hips",
                                                      -math.radians(first["heading"])):
            out = plant_root(rig, action, frames, lift, align=False)
            out["heading_fixed"] = out["heading"]
            out["heading"] = first["heading"]
            return out
        return first
    db = rig.data.bones
    root = "Hips" if "Hips" in db else "mixamorig:Hips"
    feet = {sd: [b for b in (f"{sd}Foot", f"{sd}ToeBase", f"mixamorig:{sd}Foot", f"mixamorig:{sd}ToeBase") if b in db]
            for sd in ("Left", "Right")}
    track = pose_track(rig, action, frames, [root] + feet["Left"] + feet["Right"])
    n = len(frames)
    rel, hz = [], []
    for T in track:
        H = T[root].translation
        hz.append(H.z)
        d = {}
        for sd, bs in feet.items():
            low = min((T[b].translation for b in bs), key=lambda v: v.z)
            d[sd] = (Vector((low.x - H.x, low.y - H.y, 0.0)), low.z)
        rel.append(d)
    R = [Vector((0.0, 0.0, 0.0))]
    for t in range(1, n + 1):
        a, b = rel[t - 1], rel[t % n]
        # the lower foot carries the body; a soft choice (PLANT_SOFT_M) so the hips do not jerk where the support
        # passes from one foot to the other (the hard switch put a step in the hips' travel there)
        zl, zr = a["Left"][1] + b["Left"][1], a["Right"][1] + b["Right"][1]
        wl = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, (zl - zr) / PLANT_SOFT_M))))
        dl, dr = b["Left"][0] - a["Left"][0], b["Right"][0] - a["Right"][0]
        R.append(R[-1] - (dl * wl + dr * (1.0 - wl)))
    lap = R[n]
    rest = db[root].head_local
    Ri = db[root].matrix_local.to_3x3().inverted()
    vals = {}
    for t in range(n):
        res = R[t] - lap * (t / n)                                        # periodic: zero at the loop's ends
        head = Vector((rest.x + res.x, rest.y + res.y, hz[t]))
        vals[frames[t]] = Ri @ (head - rest)
    vals[frames[-1] + (frames[1] - frames[0] if n > 1 else 1)] = vals[frames[0]]
    for idx in range(3):
        fc = action.fcurves.find(f'pose.bones["{root}"].location', index=idx)
        if fc is None:
            fc = _fcurve(action, f'pose.bones["{root}"].location', idx, root)
        for f, v in vals.items():
            fc.keyframe_points.insert(f, v[idx], options={"REPLACE", "FAST"})
        fc.update()
    return {"speed": lap.length / n, "heading": math.degrees(math.atan2(lap.x, -lap.y)), "lap": lap.length}


def prune_constant(rig, action, eps=1e-5):
    """Remove fcurves that never change (CMU finger channels, unused hip joints...) and store their value
    on `rig`'s pose instead. Copies of `rig` made afterwards carry the value. Returns removed count."""
    gone = 0
    for fc in list(action.fcurves):
        n = len(fc.keyframe_points)
        if n < 2:
            continue
        co = [0.0] * (2 * n)
        fc.keyframe_points.foreach_get("co", co)
        vals = co[1::2]
        if max(vals) - min(vals) > eps:
            continue
        path = fc.data_path
        if path.startswith("pose.bones["):
            name = path.split('"')[1]
            prop = path.rsplit(".", 1)[1]
            pb = rig.pose.bones.get(name)
            if pb is not None:
                getattr(pb, prop)[fc.array_index] = vals[0]
        action.fcurves.remove(fc)
        gone += 1
    return gone


# ---------------------------------------------------------------- baked secondary motion (skirts, kilts, robes)
# A skirt is a ring of hanging bones under the hips; a tiny position-based simulation (spring to the rigid
# pose + damping + leg collisions + inextensible panels + hem links) runs once over a clip's cycle and is
# keyed into the same action, so the cloth sways and is pushed by the legs at zero render cost.

def add_skirt_bones(rig, root, heads, tails, prefix="skirt"):
    """Add one bone per (head, tail) pair (armature space), parented to `root`. Returns their names.
    The armature must be visible and in the view layer (edit mode)."""
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    names = []
    for i, (h, t) in enumerate(zip(heads, tails)):
        b = eb.new(f"{prefix}{i:02d}")
        b.head, b.tail = Vector(h), Vector(t)
        b.roll = 0.0
        b.parent = eb[root]
        b.use_deform = True
        names.append(b.name)
    bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = prev
    for n in names:
        rig.pose.bones[n].rotation_mode = "QUATERNION"
    return names


def _closest_on_segment(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-12)))
    return a + ab * t


def _leg_gap(x, a, b, r, skip=0.15):
    """How deep point x is inside capsule (a, b, r) (<= 0: outside). The first `skip` of the segment (a hip
    joint, deep inside the pelvis) does not count: cloth over the hip is outside the body there."""
    ab = b - a
    t = (x - a).dot(ab) / max(ab.length_squared, 1e-12)
    if t < skip:
        return -1.0, None
    c = a + ab * min(1.0, t)
    d = x - c
    return r - d.length, d


SKIRT_SMOOTH = 1.0     # frames: Gaussian (wrap-around) on the baked cloth path
SKIRT_PROJECT_ROUNDS = 6   # push out of the legs / smooth rounds (the last one pushes); smoothing narrows 2.5 -> 1


def _cyclic_smooth(frames, keys, sigma):
    """Gaussian smoothing of a looped sequence of {key: Vector} (wraps around the seam)."""
    n = len(frames)
    if sigma <= 0 or n < 3:
        return frames
    r = max(1, int(math.ceil(3 * sigma)))
    w = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-r, r + 1)]
    tot = sum(w)
    out = []
    for i in range(n):
        out.append({b: sum((frames[(i + k) % n][b] * w[k + r] for k in range(-r, r + 1)), Vector((0.0, 0.0, 0.0))) / tot
                    for b in keys})
    return out


def bake_skirt(rig, action, bones, root, colliders, frames, fps=30, stiffness=90.0, damping=6.0,
               wind=(0.0, 0.0, 0.0), gravity=0.35, inward=0.03, laps=3, substeps=4, stretch=1.15, iterations=3,
               margin=0.0, project=False, hang=0.0, closed=True):
    """Simulate the skirt `bones` (children of `root`, see add_skirt_bones) over `frames` of `action`
    (one loop of a cycle) and key their rotations into `action`, looping seamlessly.

    colliders: [(bone_a, bone_b, radius)] capsules from the head of bone_a to the head of bone_b (thigh:
    ("LeftUpLeg", "LeftLeg", 0.09)). wind: constant acceleration in armature space (m/s², e.g. the drag
    of walking forward). gravity: share of g pulling the hem toward the ground when the hips tilt away
    from their rest orientation (bending over). inward: how far (m) a hem point may swing inside its rest
    position. The skeleton is interpolated between frames (substeps) so fast legs do not pass through.
    margin: collision offset (m): the solver keeps the cloth this far outside the capsules, so the cloth
    between the simulated points (panel middles, the chord between two bones) clears the legs too.
    project: after the loop is closed, push every keyed frame's panels out of the capsules once more (the
    seam correction can pull a hem back into a thigh on deep strides).
    hang: 0..1, how much each panel's rest target hangs from its head under gravity instead of following the
    hips rigidly (0: rigid on the pelvis, the old behaviour; 1: hangs plumb with its rest flare). Cloth hangs:
    when the wearer bends over, a rigid skirt sticks out behind like a bucket; 0.8 makes it fall from the
    belt as linen does.
    closed: the bones go all around (a skirt: the last one is linked to the first); False for an open arc (a
    cloak, a loincloth flap): no link, no collision check, between its two ends.
    Returns stats: hem displacement from the rigid pose ("max_swing", "mean_swing", m) and the deepest
    remaining leg penetration of the keyed cloth: lower panels (70 % down and the hem) and the hem chords
    between bones, against the leg capsules without their hip-joint end ("max_depth", and "p95_depth" over
    frames, m)."""
    db = rig.data.bones
    track = pose_track(rig, action, frames, [root] + [c[0] for c in colliders] + [c[1] for c in colliders])
    r_rest_inv = db[root].matrix_local.inverted()
    loc = {b: r_rest_inv @ db[b].matrix_local for b in bones}           # skirt bone rest, in root space
    tail0 = {b: r_rest_inv @ db[b].tail_local for b in bones}
    head0 = {b: r_rest_inv @ db[b].head_local for b in bones}
    length = {b: db[b].length for b in bones}
    out_n = {}
    for b in bones:                                                       # horizontal outward direction at rest
        v = (db[b].tail_local - db[b].head_local)
        v.z = 0
        out_n[b] = r_rest_inv.to_3x3() @ (v.normalized() if v.length > 1e-6 else Vector((0, -1, 0)))
    links = [(bones[i], bones[(i + 1) % len(bones)]) for i in range(len(bones) if closed else len(bones) - 1)]
    rest_d = {(a, c): (db[a].tail_local - db[c].tail_local).length for a, c in links}
    wind = Vector(wind)
    G = Vector((0.0, 0.0, -9.81))
    g_rest = db[root].matrix_local.to_3x3().inverted() @ G               # gravity seen from the hips at rest
    rest_dir = {b: (tail0[b] - head0[b]) for b in bones}                 # root space
    arm_dir = {b: db[b].tail_local - db[b].head_local for b in bones}    # armature space (z up)
    rest_out = {b: Vector((arm_dir[b].x, arm_dir[b].y, 0.0)).length for b in bones}
    rest_down = {b: -arm_dir[b].z for b in bones}

    def _hung(Mr, R3, b):
        """Target of panel b: its rest direction in the hips frame, blended toward hanging plumb from its head
        (keeping its rest outward flare, horizontal, away from the hips axis)."""
        head = Mr @ head0[b]
        rigid = R3 @ rest_dir[b]
        o = R3 @ out_n[b]
        o = Vector((o.x, o.y, 0.0))
        o = o.normalized() if o.length > 1e-6 else Vector((0.0, 0.0, 0.0))
        plumb = o * rest_out[b] + Vector((0.0, 0.0, -max(rest_down[b], 1e-3)))
        d = rigid.normalized().slerp(plumb.normalized(), hang) if rigid.length > 1e-6 else plumb.normalized()
        return head + d * length[b]

    n, dt = len(frames), 1.0 / fps
    h = dt / substeps
    M0 = track[0][root]
    p = {b: M0 @ tail0[b] for b in bones}
    v = {b: Vector((0, 0, 0)) for b in bones}
    rec = []
    for lap in range(laps):
        for i in range(n + (1 if lap == laps - 1 else 0)):
            A, T = track[(i - 1) % n], track[i % n]
            for s in range(substeps):
                f = (s + 1) / substeps
                Mr = A[root].lerp(T[root], f)
                R3 = Mr.to_3x3()
                caps = [(A[a].translation.lerp(T[a].translation, f), A[c].translation.lerp(T[c].translation, f), r + margin)
                        for a, c, r in colliders]
                g_acc = (G - R3 @ g_rest) * gravity
                for b in bones:
                    target = _hung(Mr, R3, b) if hang else Mr @ tail0[b]
                    acc = (target - p[b]) * stiffness - v[b] * damping + wind + g_acc
                    v[b] = v[b] + acc * h
                    p[b] = p[b] + v[b] * h
                for _it in range(iterations):
                    for a, c in links:                                   # the hem stays one piece
                        d = p[a] - p[c]
                        m = rest_d[(a, c)] * stretch
                        if d.length > m:
                            corr = d.normalized() * (d.length - m) * 0.5
                            p[a], p[c] = p[a] - corr, p[c] + corr
                    for b in bones:
                        head = Mr @ head0[b]
                        target = _hung(Mr, R3, b) if hang else Mr @ tail0[b]
                        q = p[b]
                        o = (R3 @ out_n[b]).normalized()                 # never fold inside the body
                        lim = (target - head).dot(o) - inward
                        if (q - head).dot(o) < lim:
                            q = q + o * (lim - (q - head).dot(o))
                        q = head + (q - head).normalized() * length[b]   # panels do not stretch
                        for ca, cb, r in caps:                           # pushed by the legs (last: wins)
                            for u in (0.7, 1.0):                         # along the panel, not only its hem
                                x = head + (q - head) * u
                                sp = _closest_on_segment(x, ca, cb)
                                d = x - sp
                                if d.length < r:
                                    nrm = d.normalized() if d.length > 1e-6 else o
                                    q = q + nrm * min(0.05, (r - d.length) / u)
                                    vn = v[b].dot(nrm)
                                    if vn < 0:
                                        v[b] = v[b] - nrm * vn
                        p[b] = q
                    for a, c in links:                                   # a leg cannot slip between panels
                        m = (p[a] + p[c]) * 0.5
                        for ca, cb, r in caps:
                            sp = _closest_on_segment(m, ca, cb)
                            d = m - sp
                            if d.length < r:
                                corr = (d.normalized() if d.length > 1e-6 else Vector((0, -1, 0))) * (r - d.length)
                                p[a], p[c] = p[a] + corr, p[c] + corr
            if lap == laps - 1:
                rec.append({b: T[root].inverted() @ p[b] for b in bones})    # root space: loops cleanly
    # close the loop: spread the small gap between the end of the lap and its start over the lap
    first, nxt = rec[0], rec[n]
    pls = [{b: fr[b] + (first[b] - nxt[b]) * (i / n) for b in bones} for i, fr in enumerate(rec[:n])]
    # then a light wrap-around smoothing (Gaussian, SKIRT_SMOOTH frames): the spring solver's per-frame kicks and a
    # velocity mismatch at the seam had kilts popping up to 40 deg there (agents.STATS seam guard, 2026-12-05);
    # the collision push below runs after it, so smoothing never leaves cloth inside a leg
    pls = _cyclic_smooth(pls, bones, SKIRT_SMOOTH)

    def _caps(T, extra):
        return [(T[a].translation, T[c].translation, r + extra) for a, c, r in colliders]

    def _project(pls):
        pls = list(pls)
        for i, fr in enumerate(pls):
            Mr = track[i][root]
            caps = _caps(track[i], margin)
            q = {b: Mr @ fr[b] for b in bones}
            for _it in range(6):
                for b in bones:
                    head = Mr @ head0[b]
                    for ca, cb, r in caps:
                        for u in (0.7, 1.0):
                            x = head + (q[b] - head) * u
                            gap, d = _leg_gap(x, ca, cb, r)
                            if gap > 0:
                                nrm = d.normalized() if d.length > 1e-6 else (q[b] - head).normalized()
                                q[b] = q[b] + nrm * gap / u
                    q[b] = head + (q[b] - head).normalized() * length[b]
                for a, c in links:
                    m = (q[a] + q[c]) * 0.5
                    for ca, cb, r in caps:
                        gap, d = _leg_gap(m, ca, cb, r)
                        if gap > 0:
                            corr = (d.normalized() if d.length > 1e-6 else Vector((0, -1, 0))) * gap
                            q[a], q[c] = q[a] + corr, q[c] + corr
            Mi = Mr.inverted()
            pls[i] = {b: Mi @ q[b] for b in bones}
        return pls

    if project:
        # alternate the push out of the legs with the wrap-around smoothing: a single hard push moved a hem out of a
        # thigh within one frame (40-48 deg kicks on heavier bodies); smoothing spreads the push over the
        # neighbouring frames and the last pass leaves no cloth inside a leg
        for rnd in range(SKIRT_PROJECT_ROUNDS):
            pls = _project(pls)
            if rnd < SKIRT_PROJECT_ROUNDS - 1:
                sig = SKIRT_SMOOTH * (2.5 - 1.5 * rnd / max(1, SKIRT_PROJECT_ROUNDS - 2))
                pls = _cyclic_smooth(pls, bones, sig)
    per_frame = []
    for i, fr in enumerate(pls):                                          # what is keyed: depth of the cloth
        Mr = track[i][root]
        caps = _caps(track[i], 0.0)
        q = {b: Mr @ fr[b] for b in bones}
        dmax = 0.0
        for b in bones:
            head = Mr @ head0[b]
            for u in (0.7, 1.0):
                x = head + (q[b] - head).normalized() * length[b] * u
                for ca, cb, r in caps:
                    dmax = max(dmax, _leg_gap(x, ca, cb, r)[0])
        for a, c in links:
            m = (q[a] + q[c]) * 0.5
            for ca, cb, r in caps:
                dmax = max(dmax, _leg_gap(m, ca, cb, r)[0])
        per_frame.append(dmax)
    depth = max(per_frame) if per_frame else 0.0
    p95 = sorted(per_frame)[int(0.95 * (len(per_frame) - 1))] if per_frame else 0.0
    swings = []
    keys = {b: [] for b in bones}
    for i, fr in enumerate(pls):
        for b in bones:
            pl = fr[b]
            head = head0[b]
            d = (pl - head).normalized()
            swings.append((pl - tail0[b]).length)
            # basis rotation: rest bone frame (in root space) swung so its Y axis points along d
            R = loc[b].to_3x3()
            q = R.col[1].normalized().rotation_difference(d)
            basis = (R.inverted() @ q.to_matrix() @ R).to_quaternion()
            keys[b].append(basis)
    for b in bones:
        prev = None
        qs = keys[b]
        for q in qs:
            if prev is not None and q.dot(prev) < 0:
                q.negate()
            prev = q
        for idx in range(4):
            path = f'pose.bones["{b}"].rotation_quaternion'
            old = action.fcurves.find(path, index=idx)                  # apply_clip keyed the rest pose here
            if old is not None:
                action.fcurves.remove(old)
            fc = _fcurve(action, path, idx, b)
            fc.keyframe_points.add(n + 1)
            co = []
            for i in range(n + 1):
                co += [frames[0] + i * (frames[1] - frames[0] if n > 1 else 1), qs[i % n][idx]]
            fc.keyframe_points.foreach_set("co", co)
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()
    return {"max_swing": max(swings), "mean_swing": sum(swings) / len(swings), "max_depth": depth, "p95_depth": p95}


# ---------------------------------------------------------------- loop quality
def crossfade_loop(action, f0, L, w=None):
    """Make the keyed loop f0..f0+L-1 of `action` seamless when no frames exist before its start (a Mixamo FBX
    range): the first w keys become a blend from the motion that follows the old end (keys f0+L-w+t) into the
    original start (smoothstep), the loop shortens to L - w, and a closing key at f0 + (L - w) repeats the first.
    Quaternion channels are blended sign-aligned per bone. Returns the new length (the old one when w < 2).
    The Mixamo rope loop had a 1-frame hold and a 20.7 deg forearm snap every lap (2026-12-05 audit)."""
    w = max(0, min(w or SEAM_W, (L - 2) // 3))
    if w < 2:
        return L
    Ln = L - w
    groups = {}
    for fc in action.fcurves:
        groups.setdefault(fc.data_path, {})[fc.array_index] = fc
    for path, chans in groups.items():
        width = max(chans) + 1
        vals = {}
        for idx, fc in chans.items():
            vals[idx] = [fc.evaluate(f0 + t) for t in range(L)]
        quat = path.endswith("rotation_quaternion") and width == 4 and len(chans) == 4
        new = {idx: list(v[:Ln]) for idx, v in vals.items()}
        for t in range(w):
            a = (t + 1) / (w + 1)
            a = a * a * (3 - 2 * a)
            tail = [vals[i][Ln + t] for i in range(width)] if quat else None
            head = [vals[i][t] for i in range(width)] if quat else None
            if quat and sum(x * y for x, y in zip(tail, head)) < 0:
                tail = [-x for x in tail]
            for idx in chans:
                tv = tail[idx] if quat else vals[idx][Ln + t]
                hv = head[idx] if quat else vals[idx][t]
                new[idx][t] = tv * (1.0 - a) + hv * a
        for idx, fc in chans.items():
            v = new[idx] + [new[idx][0]]                       # closing key: the loop's first pose again
            fc.keyframe_points.clear()
            fc.keyframe_points.add(len(v))
            fc.keyframe_points.foreach_set("co", [c for t, x in enumerate(v) for c in (f0 + t, x)])
            fc.update()
    return Ln


def _angle_deg(q0, q1):
    """The rotation between two orientations, the short way (q and -q are the same orientation)."""
    a = q0.rotation_difference(q1).angle
    return math.degrees(min(a, 2 * math.pi - a))


def loop_seam(rig, action, f0, L, bones=None):
    """Loop-seam quality of a keyed loop f0..f0+L (the key at f0+L = the loop's start again): per bone, the angular
    step (deg) across the seam vs the 95th percentile of its steps inside the loop, and the same for the root's
    position (m). Returns {"worst": (bone, seam, p95), "ratio": seam / max(p95, floor), "root": (seam, p95)}."""
    db = rig.data.bones
    root = "Hips" if "Hips" in db else "mixamorig:Hips"
    bones = [b for b in (bones or [b.name for b in db]) if b in db]
    tr = pose_track(rig, action, [f0 + t for t in range(L + 2)], bones)
    seam_i = L - 1                                         # step L-1 -> L (L is f0's pose again)
    worst, ratio = (None, 0.0, 0.0), 0.0
    for b in bones:
        steps = []
        for t in range(L):
            q0, q1 = tr[t][b].to_quaternion(), tr[t + 1][b].to_quaternion()
            steps.append(_angle_deg(q0, q1))
        inner = sorted(steps[:seam_i])
        p95 = inner[int(0.95 * (len(inner) - 1))] if inner else 0.0
        r = steps[seam_i] / max(p95, 1.0)
        if r > ratio:
            ratio, worst = r, (b, round(steps[seam_i], 2), round(p95, 2))
    rs = [(tr[t + 1][root].translation - tr[t][root].translation).length for t in range(L)]
    inner = sorted(rs[:seam_i])
    rp95 = inner[int(0.95 * (len(inner) - 1))] if inner else 0.0
    return {"worst": worst, "ratio": round(ratio, 2), "root": (round(rs[seam_i], 4), round(rp95, 4))}
