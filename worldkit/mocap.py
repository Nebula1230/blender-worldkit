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
        pkl = os.path.join(cache_dir, f"{os.path.basename(path)}.{fps}fps.v2.pkl")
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
    frames = []
    # cgspeed CMU files carry an added T-pose as their first BVH frame; after fps scaling it
    # bleeds into the first two scene frames, so start sampling at f0 + 2.
    for f in range(f0 + 2, f1 + 1):
        scene.frame_set(f)
        ev = src.evaluated_get(depsgraph)
        frames.append({pb.name: mw @ pb.matrix for pb in ev.pose.bones})

    arm = src.data
    bpy.data.objects.remove(src, do_unlink=True)
    bpy.data.armatures.remove(arm)
    bpy.data.actions.remove(act)
    bpy.data.scenes.remove(scene)
    scene = user_scene

    clip = {"name": os.path.splitext(os.path.basename(path))[0], "parents": parents, "rest": rest,
            "lengths": lengths, "frames": frames, "fps": fps}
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


_CYCLE_BONES = ("LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
                 "LeftArm", "LeftForeArm", "RightArm", "RightForeArm", "Spine1")


def find_cycle(clip, min_len=None):
    """(start, end) source frames of the most self-similar span: poses measured relative to
    the hips (so heading and travel don't count), searched away from the clip's ends where
    performers start and stop. Cached on the clip."""
    if "cycle" in clip:
        return clip["cycle"]
    frames = clip["frames"]
    n = len(frames)
    if n < 16:
        clip["cycle"] = (0, n - 1)
        return clip["cycle"]
    sig = []
    for fr in frames:
        hinv = fr["Hips"].to_3x3().inverted()
        sig.append([(hinv @ fr[b].to_3x3()).to_quaternion() for b in _CYCLE_BONES if b in fr])
    min_len = min_len or max(12, n // 5)
    best = (float("inf"), 0, n - 1)
    for i in range(n // 10, n // 2):
        for j in range(i + min_len, n - n // 10):
            d = sum(1.0 - abs(a.dot(b)) for a, b in zip(sig[i], sig[j]))
            if d < best[0]:
                best = (d, i, j)
    clip["cycle"] = (best[1], best[2])
    return clip["cycle"]


def apply_clip(rig, clip, frame_start=1, speed=1.0, loop_to=None, root_motion=True, face_forward=True):
    """Bake `clip` onto MPFB armature `rig` (cmu_mb rig) as a new action.

    frame_start: scene frame where the clip begins. speed: playback rate (0.8 = slower).
    loop_to: if set, the clip is repeated (with root motion accumulated) until this frame.
    face_forward: rotate the motion so the performer starts facing the rig's -Y (MPFB front).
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

    last = frame_start + int((n_src - 1 - c0) / speed)
    if loop_to:
        last = max(last, loop_to)

    rig.animation_data_create()
    action = bpy.data.actions.new(f"{rig.name}.{clip['name']}")
    rig.animation_data.action = action
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"

    keys = {n: {"q": [], "loc": []} for n in order}
    prev_q = {}
    times = []
    for tf in range(frame_start, last + 1):
        src_f = (tf - frame_start) * speed
        laps, rem = divmod(src_f, span) if loop_to else (0, min(src_f, n_src - 1 - c0))
        i = c0 + int(rem)
        fr = frames[i]
        offset = lap * laps
        P = {}
        for n in order:
            p = t_par[n]
            if n in fr:
                R = (FF @ fr[n]).to_3x3() @ s_rest_inv[n] @ calib[n].to_3x3()
            else:
                R = ((P[p] @ t_rest[p].inverted() @ t_rest[n]) if p else t_rest[n]).to_3x3()
            if p:
                head = (P[p] @ t_rest[p].inverted() @ t_rest[n]).translation
            else:
                h = (FF @ fr["Hips"]).translation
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
