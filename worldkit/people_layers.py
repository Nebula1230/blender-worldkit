"""Life layers for people near the camera: promoted private rigs with breathing, weight shift, a look-at schedule,
a procedural face and hand poses, all baked at build time as keyframes on additive (COMBINE) NLA tracks.

Crowd agents are collection instances (worldkit.agents): cheap, but every instance of an agent moves the same.
The few people the camera comes close to are *promoted* to private rigs (armature + mesh copies sharing the
mesh data, same NLA clip, parented to the instance empty so they keep its path), then layered with generic
motion: nobody near the lens breathes, looks or blinks in sync with a twin.

    from worldkit import people_layers as PL
    promoted = PL.promote(bpy.context.scene, None, camera=cam, frames=(1, 240), promote_m=25, promote_max=40)
    PL.apply_all(bpy.context.scene, promoted, poi=[altar, (4.0, 9.0, 1.6)], seed=7,
                 behaviour_states={"ag_12": [(1, "idle"), (120, "effort")]})
    PL.hand_pose(promoted[0]["rig"], "point", side="Right")        # any layer on its own, any rig
    PL.capture_reuse([r["meshes"][0] for r in promoted[:5]], "face/cheer_take2", seed=3)

Layers (each its own NLA track, replaced when called again, per-agent seed for offset, rate and influence):
    life(rig)        wk_life_breath (12-18 bpm), wk_life_sway (weight shift), wk_life_shoulders, wk_life_head:
                     shared cyclic actions (one per armature data and layer), so 40 people cost 4 x bodies actions
    look(rig, ...)   wk_look: attention schedule (targets, idle glances, camera glances), saccade-like turns then
                     holds, neck/head split, joint limits; mutes the library's fixed look variants (ag_look_*)
    hand_pose(rig)   wk_hand_L / wk_hand_R: relaxed / grip / point / open / fist finger curls
    face_life(mesh)  shape-key keys on the ARKit face units (characters.face_units): blinks, eye saccades, idle
                     mouth/brow, moods from a curve (MOODS: neutral, rest, effort, focus, smile, worry)
States (STATES: idle, walk, run, effort, rest, talk) scale the life layers through keyed strip influence and
pick the face mood; any state curve is [(frame, state name | {layer: factor})] or callable(frame).
Nothing is evaluated per frame at render time beyond NLA/shape keys: no drivers, no constraints added.
"""
import math
import random
import zlib

import bpy
from mathutils import Matrix, Quaternion, Vector

TRACKS = ("wk_life_breath", "wk_life_sway", "wk_life_shoulders", "wk_life_head")
COLLECTION = "WK_promoted"

# life layer multipliers and face mood per behaviour state (extend or override in place)
STATES = {
    "idle":   dict(breath=1.0, sway=1.0, shoulders=1.0, head=1.0, mood="neutral"),
    "walk":   dict(breath=0.6, sway=0.0, shoulders=0.4, head=0.6, mood="neutral"),
    "run":    dict(breath=1.3, sway=0.0, shoulders=0.2, head=0.3, mood="effort"),
    "effort": dict(breath=1.4, sway=0.2, shoulders=0.5, head=0.4, mood="effort"),
    "rest":   dict(breath=0.8, sway=0.6, shoulders=0.8, head=0.8, mood="rest"),
    "talk":   dict(breath=0.9, sway=0.8, shoulders=1.2, head=1.3, mood="neutral"),
}

# face moods: ARKit unit -> weight (only the units the mesh has are keyed)
MOODS = {
    "neutral": {},
    "rest":   {"eyeBlinkLeft": 0.18, "eyeBlinkRight": 0.18, "browInnerUp": 0.12, "mouthRollLower": 0.08, "jawOpen": 0.04},
    "effort": {"browDownLeft": 0.55, "browDownRight": 0.55, "eyeSquintLeft": 0.35, "eyeSquintRight": 0.35,
               "mouthPressLeft": 0.45, "mouthPressRight": 0.45, "mouthStretchLeft": 0.25, "mouthStretchRight": 0.25,
               "noseSneerLeft": 0.2, "noseSneerRight": 0.2, "cheekSquintLeft": 0.2, "cheekSquintRight": 0.2,
               "jawForward": 0.08},
    "focus":  {"browDownLeft": 0.25, "browDownRight": 0.25, "eyeSquintLeft": 0.2, "eyeSquintRight": 0.2,
               "mouthPressLeft": 0.15, "mouthPressRight": 0.15},
    "smile":  {"mouthSmileLeft": 0.45, "mouthSmileRight": 0.45, "cheekSquintLeft": 0.3, "cheekSquintRight": 0.3,
               "eyeSquintLeft": 0.15, "eyeSquintRight": 0.15},
    "worry":  {"browInnerUp": 0.45, "mouthFrownLeft": 0.25, "mouthFrownRight": 0.25, "mouthStretchLeft": 0.1,
               "mouthStretchRight": 0.1},
}

# finger curls (radians at the proximal joint) per pose
HAND_POSES = {
    "relaxed": dict(thumb=0.25, index=0.30, middle=0.38, ring=0.45, pinky=0.50),
    "grip":    dict(thumb=0.60, index=1.25, middle=1.30, ring=1.30, pinky=1.30),
    "point":   dict(thumb=0.70, index=0.05, middle=1.30, ring=1.35, pinky=1.40),
    "open":    dict(thumb=0.05, index=0.05, middle=0.05, ring=0.05, pinky=0.05),
    "fist":    dict(thumb=0.90, index=1.50, middle=1.55, ring=1.55, pinky=1.55),
}

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))   # armature space: character faces -Y, left = +X


def log(*a):
    print("[people_layers]", *a)


def _seed(seed, name):
    return (zlib.crc32(str(name).encode()) ^ (int(seed) * 2654435761)) & 0xFFFFFFFF


def _bn(rig, *names):
    """First bone of `names` the rig has (cmu_mb name, or its mixamorig: twin), else None."""
    B = rig.data.bones
    for n in names:
        for c in (n, "mixamorig:" + n):
            if c in B:
                return c
    return None


def _range(scene, frame_range):
    return frame_range or (scene.frame_start, scene.frame_end)


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _local_axis(rig, bone, axis):
    """Bone-local axis of an armature-space axis in the rest pose (pose rotations are bone-local)."""
    return (rig.data.bones[bone].matrix_local.to_3x3().inverted() @ axis).normalized()


def _slot(st, act):
    if hasattr(st, "action_slot") and act.slots and st.action_slot is None:
        st.action_slot = act.slots[0]


def _key(act, path, idx, group, frames, values):
    fc = act.fcurves.find(path, index=idx)
    if fc is None:
        fc = act.fcurves.new(path, index=idx, action_group=group)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    fc.keyframe_points.foreach_set("co", [c for f, v in zip(frames, values) for c in (f, v)])
    fc.update()
    return fc


def _key_rot(act, bone, frames, quats):
    for i in range(4):
        _key(act, f'pose.bones["{bone}"].rotation_quaternion', i, bone, frames, [q[i] for q in quats])


def _key_loc(act, bone, frames, vecs):
    for i in range(3):
        _key(act, f'pose.bones["{bone}"].location', i, bone, frames, [v[i] for v in vecs])


def _drop_tracks(rig, name):
    ad = rig.animation_data
    for t in [t for t in ad.nla_tracks if t.name == name]:
        ad.nla_tracks.remove(t)


def _track(rig, name, act, start, scale=1.0, repeat=1.0, a0=None, a1=None, influence=1.0, hold=False):
    rig.animation_data_create()
    _drop_tracks(rig, name)
    trk = rig.animation_data.nla_tracks.new()
    trk.name = name
    st = trk.strips.new(act.name, int(math.floor(start)), act)
    if a0 is not None:
        st.action_frame_start, st.action_frame_end = a0, a1
    st.blend_type = "COMBINE"
    st.extrapolation = "HOLD" if hold else "NOTHING"
    st.scale = scale
    st.repeat = repeat
    st.influence = influence
    _slot(st, act)
    return st


def _key_influence(st, frames, values):
    """Animated strip influence (baked keys on the strip's own F-curve)."""
    st.use_animated_influence = True
    for f, v in zip(frames, values):
        st.influence = v
        st.keyframe_insert("influence", frame=f)


# ---------------------------------------------------------------- base motion sampling (no frame_set)
def _base_strip(rig):
    ad = rig.animation_data
    if not ad:
        return None
    for t in ad.nla_tracks:
        if t.mute:
            continue
        for st in t.strips:
            if st.blend_type == "REPLACE" and st.action is not None and not st.mute:
                return st
    return None


def _action_frame(st, f):
    """Scene frame -> frame of the strip's action (looping strip)."""
    a0, a1 = st.action_frame_start, st.action_frame_end
    L = max(1e-6, a1 - a0)
    t = (f - st.frame_start) / max(1e-6, st.scale)
    t = min(max(t, 0.0), L * st.repeat)
    return a0 + (t % L if t < L * st.repeat else L)


def _poses(rig, frames, bones):
    """[{bone: armature-space Matrix}] of the rig's base clip at scene `frames` (rest pose without a clip)."""
    from . import mocap
    st = _base_strip(rig)
    if st is None:
        rest = {b: rig.data.bones[b].matrix_local for b in bones}
        return [rest for _ in frames]
    return mocap.pose_track(rig, st.action, [_action_frame(st, f) for f in frames], bones)


def _world(ob, f):
    from . import track
    return track.matrix_at(ob, f)


# ---------------------------------------------------------------- 1. promotion
def _agent_rig(col):
    return next((o for o in col.all_objects if o.type == "ARMATURE"), None)


def _candidates(scene):
    return [o for o in scene.objects if o.type == "EMPTY" and o.instance_type == "COLLECTION"
            and o.instance_collection is not None and _agent_rig(o.instance_collection) is not None]


def _promoted_collection(scene):
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _copy_anim(src, dst):
    """NLA tracks of src onto dst when Object.copy() did not bring them (actions shared)."""
    if not src.animation_data or (dst.animation_data and len(dst.animation_data.nla_tracks)):
        return
    dst.animation_data_create()
    dst.animation_data.action = src.animation_data.action
    for t in src.animation_data.nla_tracks:
        nt = dst.animation_data.nla_tracks.new()
        nt.name, nt.mute = t.name, t.mute
        for s in t.strips:
            ns = nt.strips.new(s.name, int(s.frame_start), s.action)
            for a in ("action_frame_start", "action_frame_end", "scale", "repeat", "blend_type", "extrapolation",
                      "influence", "mute"):
                setattr(ns, a, getattr(s, a))
            if hasattr(s, "action_slot") and s.action_slot is not None:
                ns.action_slot = s.action_slot


def _convert(e, dest):
    """Replace instance empty `e` by private copies of its agent (rig + meshes, mesh data shared), parented to it."""
    col = e.instance_collection
    off = Matrix.Translation(-Vector(col.instance_offset))
    m = {}
    for o in col.all_objects:
        c = o.copy()
        c.name = f"{e.name}_{o.name}"
        m[o] = c
        dest.objects.link(c)
    for o, c in m.items():
        _copy_anim(o, c)
        if o.parent in m:
            c.parent = m[o.parent]
        else:
            c.parent = e
            c.matrix_parent_inverse = off @ (o.matrix_parent_inverse if o.parent is not None else Matrix.Identity(4))
        for con in c.constraints:
            if getattr(con, "target", None) in m:
                con.target = m[con.target]
        for md in c.modifiers:
            if getattr(md, "object", None) in m:
                md.object = m[md.object]
    rig = m[_agent_rig(col)]
    rig.hide_viewport = False
    rig["wk_promoted"] = 1
    rig["wk_source"] = col.name
    for k in ("kind", "body", "head", "walk_speed", "look"):
        if col.get(k) is not None:
            rig["wk_" + k] = col[k]
    lib_rig = _agent_rig(col)
    for ch in e.children:                                 # hand anchors (ropes, tools) follow the private rig
        for con in ch.constraints:
            if getattr(con, "target", None) is lib_rig:
                con.target = rig
    e["wk_promoted"] = col.name
    e.instance_type = "NONE"
    meshes = [c for o, c in m.items() if c.type == "MESH"]
    meshes.sort(key=lambda o: (o.data.attributes.get("ag_dust") is None, "agbody" not in o.name, o.name))
    return rig, meshes


def promote(scene, agents=None, camera=None, frames=None, promote_m=25.0, promote_max=40, min_frames=8, seed=0,
            step=4, height=1.7, margin=0.05):
    """Promote the instanced agents the camera sees up close to private rigs. agents: instance empties (None: every
    collection instance of an agent in the scene). An agent qualifies when it is in the camera frustum (projected
    head and feet within the frame +-`margin`) and within `promote_m` metres for at least `min_frames` frames
    (sampled every `step` frames, from F-curves: no frame_set); the `promote_max` largest on screen (peak
    height / image height) are converted. Others are untouched. Returns [{name, rig, meshes, source_empty,
    screen_size, frames_visible, source}]."""
    from . import track
    cam = camera or scene.camera
    if cam is None:
        log("promote skipped: no camera")
        return []
    f0, f1 = _range(scene, frames)
    fs = list(range(f0, f1 + 1, max(1, step)))
    res_h = scene.render.resolution_y * scene.render.pixel_aspect_y
    cams = {f: track.camera_at(cam, f)[0].translation for f in fs}
    cand = [e for e in (agents if agents is not None else _candidates(scene))
            if e.instance_type == "COLLECTION" and e.instance_collection is not None]
    ranked = []
    for e in cand:
        off = Vector(e.instance_collection.instance_offset)
        vis, peak = 0, 0.0
        for f in fs:
            W = _world(e, f)
            feet, head = W @ (-off), W @ (Vector((0, 0, height)) - off)
            if (cams[f] - feet).length > promote_m:
                continue
            a, b = track.project(scene, cam, f, feet), track.project(scene, cam, f, head)
            if a is None or b is None:
                continue
            if not any(-margin <= p[0] <= 1 + margin and -margin <= p[1] <= 1 + margin for p in (a, b)):
                continue
            vis += 1
            peak = max(peak, (head - feet).length * a[3] / a[2] / res_h)
        if vis * step >= min_frames:
            ranked.append((peak, vis * step, e))
    rnd = random.Random(seed)
    ranked.sort(key=lambda r: (-round(r[0], 4), r[2].name, rnd.random()))
    dest = _promoted_collection(scene)
    out = []
    for peak, nvis, e in ranked[:promote_max]:
        src = e.instance_collection.name
        rig, meshes = _convert(e, dest)
        out.append(dict(name=e.name, rig=rig, meshes=meshes, source_empty=e, screen_size=peak, frames_visible=nvis,
                        source=src))
    log(f"promoted {len(out)} of {len(ranked)} qualifying agents ({len(cand)} instances checked)")
    return out


# ---------------------------------------------------------------- 2. life layer
def _rot(rig, bone, axis, deg):
    return Quaternion(_local_axis(rig, bone, axis), math.radians(deg))


def _life_action(rig, layer, fps):
    """Shared cyclic additive action for one armature data and one layer: (action, cycle frames)."""
    name = f"wk_life_{layer}_{rig.data.name}_{fps}"
    L = {"breath": 4.0, "sway": 8.0, "shoulders": 6.0, "head": 12.0}[layer] * fps
    act = bpy.data.actions.get(name)
    if act is not None:
        return act, L
    act = bpy.data.actions.new(name)
    act.use_fake_user = False
    frames = [i * L / 48 for i in range(49)]
    ph = [i / 48 for i in range(49)]
    tau = 2 * math.pi
    hips, lowb = _bn(rig, "Hips"), _bn(rig, "LowerBack", "Spine")
    sp, sp1 = _bn(rig, "Spine"), _bn(rig, "Spine1", "Spine2")
    neck, head = _bn(rig, "Neck"), _bn(rig, "Head")
    shl, shr = _bn(rig, "LeftShoulder"), _bn(rig, "RightShoulder")
    keyed = 0
    if layer == "breath":                                   # inhale 40 %, exhale 60 %
        s = [_smooth(p / 0.4) if p < 0.4 else 1 - _smooth((p - 0.4) / 0.6) for p in ph]
        for b, axis, deg in ((sp1, X, -1.6), (sp, X, -0.7), (neck, X, 1.0)):
            if b:
                _key_rot(act, b, frames, [_rot(rig, b, axis, deg * v) for v in s]); keyed += 1
        for b, sg in ((shl, -1.0), (shr, 1.0)):
            if b:
                _key_rot(act, b, frames, [_rot(rig, b, Y, sg * 1.3 * v) for v in s]); keyed += 1
    elif layer == "sway":                                   # weight from leg to leg, holding at each side
        w = [math.copysign(abs(math.sin(tau * p)) ** 0.6, math.sin(tau * p)) for p in ph]
        if hips:
            h = rig.data.bones[hips].head_local.z or 1.0
            R = rig.data.bones[hips].matrix_local.to_3x3().inverted()
            _key_loc(act, hips, frames, [R @ (X * 0.016 * h * v) for v in w])
            _key_rot(act, hips, frames, [_rot(rig, hips, Y, -1.6 * v) @ _rot(rig, hips, Z, 1.0 * v) for v in w])
            keyed += 1
        for b, deg in ((lowb, 1.0), (sp1 if sp1 != lowb else None, 0.6), (neck, 0.4)):
            if b:
                _key_rot(act, b, frames, [_rot(rig, b, Y, deg * v) for v in w]); keyed += 1
    elif layer == "shoulders":                              # slow rolls, the sides out of phase
        for b, sg, phase in ((shl, 1.0, 0.0), (shr, -1.0, 0.37)):
            if b:
                _key_rot(act, b, frames, [_rot(rig, b, Y, -sg * 1.0 * math.sin(tau * (p + phase)))
                                          @ _rot(rig, b, Z, sg * 1.5 * math.cos(tau * (p + phase))) for p in ph])
                keyed += 1
    elif layer == "head":                                   # micro-motion: whole cycles of 1-5 per loop
        def n(p, a, b, c, d):
            return 0.6 * math.sin(tau * (a * p) + c) + 0.4 * math.sin(tau * (b * p) + d)
        for b, g in ((head, 1.0), (neck, 0.5)):
            if b:
                _key_rot(act, b, frames, [_rot(rig, b, Z, g * 1.5 * n(p, 1, 3, 0.3, 1.9))
                                          @ _rot(rig, b, X, g * 1.0 * n(p, 2, 5, 2.1, 0.4))
                                          @ _rot(rig, b, Y, g * 0.6 * n(p, 1, 4, 4.0, 2.7)) for p in ph])
                keyed += 1
    if not keyed:
        bpy.data.actions.remove(act)
        return None, L
    return act, L


def _state_fn(curve, layer=None):
    """frame -> factor from a state curve: callable, or [(frame, state name | {layer: factor} | factor)],
    eased over 0.5 s around each change."""
    if curve is None:
        return None

    def val(v):
        if isinstance(v, str):
            v = STATES.get(v, STATES["idle"])
        if isinstance(v, dict):
            return float(v.get(layer, 1.0)) if layer else 1.0
        return float(v)
    if callable(curve):
        return lambda f: val(curve(f))
    pts = sorted((float(f), val(v)) for f, v in curve)

    def fn(f, ease=15.0):
        prev = pts[0][1]
        for i, (fk, v) in enumerate(pts):
            if f < fk - ease:
                break
            if f < fk + ease and i > 0:
                return prev + (v - prev) * _smooth((f - fk + ease) / (2 * ease))
            prev = v
        return prev
    return fn


def life(rig, seed=0, intensity=1.0, fps=30, frame_range=None, state_curve=None, layers=("breath", "sway", "shoulders", "head")):
    """Additive life on `rig`: breathing (12-18 bpm, chest + shoulders), weight shift (hips sway, spine counter),
    shoulder rolls, head micro-motion. Shared cyclic actions on COMBINE tracks wk_life_<layer>; this agent's seed
    picks its time offset, rate and influence. state_curve ([(frame, state | {layer: factor} | factor)] or
    callable(frame)) scales each layer over time (STATES: walk lowers breathing and removes the sway).
    Returns {layer: (influence, rate)}."""
    sc = bpy.context.scene
    f0, f1 = _range(sc, frame_range)
    rnd = random.Random(_seed(seed, rig.name + "life"))
    out = {}
    for layer in layers:
        act, L = _life_action(rig, layer, fps)
        if act is None:
            continue
        scale = rnd.uniform(15 / 18, 15 / 12) if layer == "breath" else rnd.uniform(0.8, 1.3)
        infl = intensity * rnd.uniform(0.7, 1.15)
        span = L * scale
        start = f0 - span - rnd.uniform(0, span)
        st = _track(rig, f"wk_life_{layer}", act, start, scale=scale, repeat=(f1 - start) / span + 1.0, a0=0.0, a1=L,
                    influence=infl)
        fn = _state_fn(state_curve, layer)
        if fn is not None:
            ks = list(range(f0, f1 + 1, 6))
            _key_influence(st, ks, [max(0.0, min(1.0, infl * fn(f))) for f in ks])
        out[layer] = (round(infl, 3), round(1.0 / scale, 3))
    return out


# ---------------------------------------------------------------- 3. look-at over time
def _target_pos(t, f, scene):
    from . import track
    if isinstance(t, str) and t == "camera":
        return track.camera_at(scene.camera, f)[0].translation if scene.camera else None
    if isinstance(t, bpy.types.Object):
        if t.type == "CAMERA":
            return track.camera_at(t, f)[0].translation
        if t.type == "ARMATURE":
            hb = _bn(t, "Head")
            if hb:
                return _world(t, f) @ t.data.bones[hb].head_local
        if t.type == "EMPTY" and t.instance_type == "COLLECTION" and t.instance_collection is not None:
            return _world(t, f) @ (Vector((0, 0, 1.6)) - Vector(t.instance_collection.instance_offset))
        return _world(t, f).translation
    return Vector(t)


def look(rig, targets, seed=0, fps=30, frame_range=None, max_yaw=70, max_pitch=25, hold=(1.5, 4.0), camera_glance=0.08,
         split=0.6, idle=0.25, camera=None, step=2):
    """Bake an attention schedule on `rig`'s neck and head (COMBINE track wk_look): seeded holds of `hold` seconds
    on targets (objects, people, points), idle glances, and now and then (`camera_glance`) the camera; the head
    keeps tracking a moving target during a hold, and turns between targets quickly (saccade-like ease, longer
    for bigger turns). The turn is measured against the clip's own chest and head motion, split `split` neck /
    1-split head and limited to +-max_yaw, -0.7 max_pitch (up) .. max_pitch (down) degrees. Mutes the library's
    fixed look variants. Returns {"yaw": (min, max), "pitch": (min, max), "holds", "camera_glances"}."""
    sc = bpy.context.scene
    f0, f1 = _range(sc, frame_range)
    cam = camera or sc.camera
    head = _bn(rig, "Head")
    necks = [b for b in (_bn(rig, "Neck"), "Neck1" if "Neck1" in rig.data.bones else None) if b]
    if head is None:
        log(f"look skipped on {rig.name}: no Head bone")
        return None
    chest = rig.data.bones[(necks or [head])[0]].parent.name
    rnd = random.Random(_seed(seed, rig.name + "look"))
    tg = [t for t in targets if t is not rig and not (isinstance(t, bpy.types.Object) and t.parent is rig)]
    fs = list(range(f0, f1 + 1, step))
    if fs[-1] != f1:
        fs.append(f1)
    P = _poses(rig, fs, [head, chest])
    W = [_world(rig, f) for f in fs]
    Rc0 = rig.data.bones[chest].matrix_local.to_3x3()
    Rh0 = rig.data.bones[head].matrix_local.to_3x3()
    fwd = Vector((0, -1, 0))

    def angles(v):
        return math.degrees(math.atan2(v.x, -v.y)), math.degrees(math.atan2(-v.z, math.hypot(v.x, v.y)))

    # the clip's own head turn relative to its chest (subtracted so the layer aims the actual head)
    anim, chest_inv, head_pos = [], [], []
    for i, M in enumerate(P):
        C = (M[chest].to_3x3() @ Rc0.inverted()).normalized()
        Ci = C.inverted()
        chest_inv.append(Ci)
        head_pos.append(M[head].translation)
        anim.append(angles(Ci @ ((M[head].to_3x3() @ Rh0.inverted()) @ fwd)))

    def wanted(spec, i):
        if spec[0] == "idle":
            return spec[1], spec[2]
        p = _target_pos(cam if spec[0] == "cam" else spec[1], fs[i], sc)
        if p is None:
            return 0.0, 0.0
        v = chest_inv[i] @ ((W[i].inverted() @ p) - head_pos[i])
        y, pt = angles(v)
        return y - anim[i][0], pt - anim[i][1]

    # schedule: (start index, spec)
    sched, i, glances = [], 0, 0
    while i < len(fs):
        r, spec = rnd.random(), None
        if cam is not None and r < camera_glance and abs(wanted(("cam",), i)[0]) <= max_yaw:
            spec, dur = ("cam",), rnd.uniform(0.6, 1.5)        # a glance at the lens, only when it is in reach
            glances += 1
        else:
            if tg and rnd.random() > idle:
                for _ in range(4):
                    t = rnd.choice(tg)
                    if abs(wanted(("obj", t), i)[0]) <= max_yaw:
                        spec = ("obj", t)
                        break
            spec = spec or ("idle", rnd.uniform(-25, 25), rnd.uniform(-5, 12))
            dur = rnd.uniform(*hold)
        sched.append((i, spec))
        i += max(1, int(round(dur * fps / step)))
    yaw, pit = [], []
    cur = (0.0, 0.0)
    k = 0
    for i in range(len(fs)):
        while k + 1 < len(sched) and sched[k + 1][0] <= i:
            k += 1
        s0, spec = sched[k]
        if i == s0:
            start = cur
        w = wanted(spec, i)
        w = (max(-max_yaw, min(max_yaw, w[0])), max(-0.7 * max_pitch, min(max_pitch, w[1])))
        T = (0.12 + abs(w[0] - start[0]) / 350.0) * fps / step
        e = _smooth((i - s0 + 1) / max(1.0, T))
        cur = (start[0] + (w[0] - start[0]) * e, start[1] + (w[1] - start[1]) * e)
        yaw.append(cur[0])
        pit.append(cur[1])
    # chain shares and keys
    share = {b: split / len(necks) for b in necks}
    share[head] = 1.0 - split if necks else 1.0
    act = bpy.data.actions.get(f"wk_look_{rig.name}") or bpy.data.actions.new(f"wk_look_{rig.name}")
    for b, s in share.items():
        up, side = _local_axis(rig, b, Z), _local_axis(rig, b, X)
        _key_rot(act, b, fs, [Quaternion(up, math.radians(y * s)) @ Quaternion(side, math.radians(p * s))
                              for y, p in zip(yaw, pit)])
    for t in rig.animation_data.nla_tracks:                 # the library's fixed look variants
        if any(s.action and s.action.name.startswith("ag_look_") for s in t.strips):
            t.mute = True
    _track(rig, "wk_look", act, f0, hold=True)
    return {"yaw": (round(min(yaw), 1), round(max(yaw), 1)), "pitch": (round(min(pit), 1), round(max(pit), 1)),
            "holds": len(sched), "camera_glances": glances}


# ---------------------------------------------------------------- 5. hand poses
def _fingers(rig, side):
    """{finger class: [bones proximal..distal]} of a cmu_mb or mixamo hand."""
    B = rig.data.bones
    s = side[0]
    if f"{side}FingerBase" in B:                            # cmu_mb: one chain stands for four fingers
        return {"all": [f"{side}FingerBase", f"{side}HandFinger1"], "thumb": [f"{s}Thumb"]}
    out = {}
    for fc, nm in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
        ch = [f"mixamorig:{side}Hand{nm}{k}" for k in (1, 2, 3) if f"mixamorig:{side}Hand{nm}{k}" in B]
        if ch:
            out[fc] = ch
    return out


def _hand_action(rig, pose, sides):
    from . import agents as AG
    curls = HAND_POSES[pose] if isinstance(pose, str) else dict(pose)
    pname = pose if isinstance(pose, str) else "custom"
    keys = {}
    for side in sides:
        fg = _fingers(rig, side)
        if not fg:
            continue
        try:
            palm_n = AG.hand_frame(rig, side)[3]
        except Exception:
            continue
        for fc, chain in fg.items():
            if fc == "all":
                c = sum(curls[k] for k in ("index", "middle", "ring", "pinky")) / 4
                amts = [c * 0.55, c]
            else:
                c = curls[fc]
                amts = [c * (0.45 if fc == "thumb" and len(chain) == 1 else 1.0), c * 0.85, c * 0.6][:len(chain)]
            for b, ang in zip(chain, amts):
                R = rig.data.bones[b].matrix_local.to_3x3()
                sgn = max((1, -1), key=lambda s_: (R @ Quaternion((1, 0, 0), s_ * 0.5).to_matrix() @ Y).dot(palm_n))
                keys[b] = Quaternion((1, 0, 0), sgn * ang)
    if not keys:
        return None
    sig = "".join("p" if q.x >= 0 else "n" for _, q in sorted(keys.items()))
    name = f"wk_hand_{pname}_{''.join(s[0] for s in sides)}_{rig.data.name}_{zlib.crc32(sig.encode()) & 0xffff:04x}"
    act = bpy.data.actions.get(name) if pname != "custom" else None
    if act is None:
        act = bpy.data.actions.new(name)
        for b, q in keys.items():
            _key_rot(act, b, [1.0, 2.0], [q, q])
    return act


def hand_pose(rig, pose="relaxed", side="both", influence=1.0, frame_range=None):
    """Finger pose layered over the clip (COMBINE tracks wk_hand_L / wk_hand_R, held over the whole range).
    pose: a HAND_POSES name or {thumb, index, middle, ring, pinky: curl radians}. cmu_mb hands have one finger
    chain, so "point" reads as a loose fist there; mixamo hands get every finger. Returns the tracks made."""
    sc = bpy.context.scene
    f0, f1 = _range(sc, frame_range)
    sides = ("Left", "Right") if side == "both" else (side,)
    made = []
    for s in sides:
        act = _hand_action(rig, pose, (s,))
        if act is None:
            log(f"hand_pose skipped on {rig.name} ({s}): no finger bones")
            continue
        _track(rig, f"wk_hand_{s[0]}", act, f0 - 10, scale=(f1 - f0 + 20), a0=1.0, a1=2.0, influence=influence, hold=True)
        made.append(f"wk_hand_{s[0]}")
    return made


def save_hand_poses_to_library(rig=None, poses=None, licence="CC0 (procedural, worldkit.people_layers)", tags=()):
    """Store each hand pose (both hands, this rig's skeleton) as a library unit motion/hand_<pose>. rig: any
    agent armature (None: the first armature of the scene with finger bones). Returns the library Items."""
    from . import library as L
    rig = rig or next((o for o in bpy.context.scene.objects if o.type == "ARMATURE" and _fingers(o, "Left")), None)
    if rig is None:
        log("save_hand_poses_to_library skipped: no armature with finger bones")
        return []
    kind = "mixamo" if any(b.name.startswith("mixamorig:") for b in rig.data.bones) else "cmu_mb"
    items = []
    for p in poses or HAND_POSES:
        act = _hand_action(rig, p, ("Left", "Right"))
        if act is None:
            continue
        items.append(L.save_blend("motion", f"hand_{p}", [act], tags=["hand", "pose", "additive", kind, p, *tags],
                                  licence=licence,
                                  source={"code": "worldkit.people_layers.hand_pose", "params": {"pose": p, "curls": HAND_POSES[p]}},
                                  params={"skeleton": kind, "blend": "COMBINE", "action": act.name}))
    log(f"saved {len(items)} hand poses ({kind}) to the library")
    return items


# ---------------------------------------------------------------- 4. procedural face
def _face_mesh(target):
    if target.type == "MESH":
        return target
    kids = [o for o in target.children if o.type == "MESH"]
    body = (next((o for o in kids if o.data.attributes.get("ag_dust") is not None), None)
            or next((o for o in kids if "agbody" in o.name), None)
            or next((o for o in kids if o.data.shape_keys and "eyeBlinkLeft" in o.data.shape_keys.key_blocks), None))
    return body


def _ensure_units(mesh):
    """ARKit face units on a private copy of the mesh data. True when the mesh has them."""
    ks = mesh.data.shape_keys
    if ks and "eyeBlinkLeft" in ks.key_blocks:
        return True
    try:
        from . import characters as CH
        if mesh.data.users > 1:
            mesh.data = mesh.data.copy()
        CH.face_units(mesh)
    except Exception as ex:
        log(f"face units skipped on {mesh.name}: {ex}")
        return False
    ks = mesh.data.shape_keys
    return bool(ks and "eyeBlinkLeft" in ks.key_blocks)


def _mood_fn(curve, ease=18.0):
    """frame -> {unit: weight} from [(frame, mood name | {unit: w})] or callable(frame) -> mood."""
    def units(m):
        return dict(MOODS.get(m, {})) if isinstance(m, str) else dict(m or {})
    if curve is None:
        return lambda f: {}
    if callable(curve):
        return lambda f: units(curve(f))
    pts = sorted((float(f), units(m)) for f, m in curve)

    def fn(f):
        prev = pts[0][1]
        for i, (fk, m) in enumerate(pts):
            if f < fk - ease:
                break
            if f < fk + ease and i > 0:
                e = _smooth((f - fk + ease) / (2 * ease))
                return {u: prev.get(u, 0.0) * (1 - e) + m.get(u, 0.0) * e for u in set(prev) | set(m)}
            prev = m
        return prev
    return fn


def face_life(rig_or_mesh, seed=0, fps=30, frame_range=None, mood_curve=None, intensity=1.0, blink=(2.0, 6.0),
              add_units=False, keep_existing=True, step=3):
    """Procedural face on the ARKit units of a body mesh (or a rig's body): blinks every `blink` seconds (~150 ms,
    some doubles, some with big eye moves), eye saccades (eyeLook* units: lids and surrounding skin; agents have no
    eye bones), idle brow/mouth drift and moods from `mood_curve` ([(frame, MOODS name | {unit: w})] or callable).
    add_units: load the units first (characters.face_units, on a private copy of the mesh data), else a mesh
    without them is skipped (returns None). keep_existing: units already keyed (a captured face) are left alone.
    Returns {"mesh", "blinks", "saccades", "units"}."""
    sc = bpy.context.scene
    f0, f1 = _range(sc, frame_range)
    mesh = _face_mesh(rig_or_mesh)
    if mesh is None or not (_ensure_units(mesh) if add_units else
                            (mesh.data.shape_keys and "eyeBlinkLeft" in mesh.data.shape_keys.key_blocks)):
        log(f"face_life skipped on {getattr(rig_or_mesh, 'name', rig_or_mesh)}: no face units")
        return None
    kb = mesh.data.shape_keys.key_blocks
    rnd = random.Random(_seed(seed, mesh.name + "face"))
    mood = _mood_fn(mood_curve)
    asym = {u: rnd.uniform(0.85, 1.15) for u in kb.keys()}
    # blink events: (start frame, dur frames)
    blinks, t = [], f0 + rnd.uniform(0, blink[1]) * fps
    while t < f1:
        d = rnd.uniform(0.13, 0.18) * fps
        blinks.append((t, d))
        if rnd.random() < 0.12:
            blinks.append((t + d + rnd.uniform(0.08, 0.15) * fps, d))
        t += rnd.uniform(*blink) * fps
    # saccades: (frame, gx, gy) gaze holds, gx > 0 to the character's left, gy > 0 up
    sacc, t, g = [], float(f0), (0.0, 0.0)
    while t < f1:
        g = (0.0, 0.0) if rnd.random() < 0.35 else (rnd.uniform(-0.55, 0.55), rnd.uniform(-0.3, 0.25))
        if sacc and abs(g[0] - sacc[-1][1]) > 0.6 and rnd.random() < 0.3:
            blinks.append((t - 0.03 * fps, 0.15 * fps))
        sacc.append((t, g[0], g[1]))
        t += rnd.uniform(0.4, 2.5) * fps
    blinks.sort()
    tr = 0.045 * fps                                         # saccade transition

    def blink_at(f):
        v = 0.0
        for b0, d in blinks:
            if b0 - 1 <= f <= b0 + d + 1:
                c = d * 0.35                                  # close fast, open slower
                v = max(v, _smooth((f - b0) / c) if f < b0 + c else 1.0 - _smooth((f - b0 - c) / (d - c)))
        return v

    def gaze_at(f):
        prev = (0.0, 0.0)
        for i, (s0, gx, gy) in enumerate(sacc):
            if f < s0:
                break
            e = _smooth((f - s0) / tr)
            cur = (prev[0] + (gx - prev[0]) * e, prev[1] + (gy - prev[1]) * e)
            prev = (gx, gy) if e >= 1 else cur
        return prev

    ph = {u: (rnd.uniform(0, 6.28), rnd.uniform(3, 9) * fps) for u in ("browInnerUp", "mouthPressLeft", "mouthPressRight",
                                                                      "mouthRollLower", "jawOpen", "mouthClose")}
    idle_amp = {"browInnerUp": 0.08, "mouthPressLeft": 0.07, "mouthPressRight": 0.07, "mouthRollLower": 0.05,
                "jawOpen": 0.02, "mouthClose": 0.03}

    def idle_at(u, f):
        if u not in ph:
            return 0.0
        a, T = ph[u]
        return idle_amp[u] * max(0.0, 0.5 + 0.5 * math.sin(2 * math.pi * f / T + a))

    eye = {"eyeLookOutLeft": lambda gx, gy: max(0.0, gx), "eyeLookInRight": lambda gx, gy: max(0.0, gx),
           "eyeLookInLeft": lambda gx, gy: max(0.0, -gx), "eyeLookOutRight": lambda gx, gy: max(0.0, -gx),
           "eyeLookUpLeft": lambda gx, gy: max(0.0, gy), "eyeLookUpRight": lambda gx, gy: max(0.0, gy),
           "eyeLookDownLeft": lambda gx, gy: max(0.0, -gy), "eyeLookDownRight": lambda gx, gy: max(0.0, -gy)}
    grid = [float(f) for f in range(f0, f1 + 1, step)]
    bl_frames = sorted({x for b0, d in blinks for x in (b0 - 1, b0, b0 + d * 0.35, b0 + d * 0.5, b0 + d, b0 + d + 1)
                        if f0 <= x <= f1})
    sc_frames = sorted({x for s0, _, _ in sacc for x in (s0, s0 + tr) if f0 <= x <= f1})
    moods = {u for m in MOODS.values() for u in m} | ({u for _, m in mood_curve if isinstance(m, dict) for u in m}
                                                      if mood_curve and not callable(mood_curve) else set())
    used = (set(eye) | {"eyeBlinkLeft", "eyeBlinkRight"} | set(ph) | moods) & set(kb.keys())
    keys = mesh.data.shape_keys
    keys.animation_data_create()
    act = keys.animation_data.action or bpy.data.actions.new(f"wk_face_{mesh.name}")
    keys.animation_data.action = act
    n = 0
    for u in sorted(used):
        dp = f'key_blocks["{u}"].value'
        fc = act.fcurves.find(dp)
        if keep_existing and fc is not None and len(fc.keyframe_points):
            continue
        if u.startswith("eyeBlink"):
            fr = sorted(set(grid) | set(bl_frames) | set(sc_frames))
        elif u in eye:
            fr = sorted(set(grid[::4]) | set(sc_frames))
        else:
            fr = grid
        vals = []
        for f in fr:
            m = mood(f).get(u, 0.0) * asym[u]
            v = m + idle_at(u, f)
            if u.startswith("eyeBlink"):
                gx, gy = gaze_at(f)
                v = max(v + 0.15 * max(0.0, -gy), blink_at(f))
            elif u in eye:
                v += eye[u](*gaze_at(f))
            vals.append(max(0.0, min(1.0, v * intensity if not u.startswith("eyeBlink") else v)))
        _key(act, dp, 0, "face", fr, vals)
        n += 1
    if hasattr(keys.animation_data, "action_slot") and act.slots and keys.animation_data.action_slot is None:
        keys.animation_data.action_slot = act.slots[0]
    return {"mesh": mesh, "blinks": len([b for b in blinks if f0 <= b[0] <= f1]), "saccades": len(sacc), "units": n}


def capture_reuse(meshes, face_unit_ref, seed=0, offsets=(0, 90), intensity_range=(0.7, 1.0), frame_start=1,
                  add_units=True):
    """Play one captured face performance (library face/<name>, a JSON path or its dict; see characters.face_keys)
    on several meshes (or rigs), each shifted by a seeded offset in `offsets` (lo, hi frames) and scaled by a
    seeded gain in `intensity_range`. Returns [{mesh, offset, gain, frames}] (None when the capture is missing)."""
    from . import agents as AG
    from . import characters as CH
    data = face_unit_ref
    if isinstance(data, str) and not data.endswith(".json"):
        data = AG.face_data(data.split("/", 1)[1] if data.startswith("face/") else data)
    if data is None:
        log(f"capture_reuse skipped: face {face_unit_ref!r} not recorded")
        return None
    rnd = random.Random(seed)
    out = []
    for target in meshes:
        mesh = _face_mesh(target)
        off, gain = rnd.randint(int(offsets[0]), int(offsets[1])), rnd.uniform(*intensity_range)
        if mesh is None or not (_ensure_units(mesh) if add_units else mesh.data.shape_keys):
            log(f"capture_reuse skipped on {getattr(target, 'name', target)}: no face units")
            continue
        r = CH.face_keys(mesh, data, frame_start=frame_start + off, gain=gain)
        out.append(dict(mesh=mesh, offset=off, gain=round(gain, 3), frames=r["frames"]))
    return out


# ---------------------------------------------------------------- 6. everything on the promoted
def _states_for(rec, behaviour_states):
    if not behaviour_states:
        return None
    if callable(behaviour_states):
        return behaviour_states(rec)
    for k in (rec["name"], rec["rig"].name, rec.get("source")):
        if k in behaviour_states:
            return behaviour_states[k]
    return None


def apply_all(scene, promoted, poi=(), seed=0, behaviour_states=None, face=True, hands="relaxed", look_people=True,
              fps=None, frame_range=None, add_face_units=True):
    """life + look + face_life (+ hand pose) on every promoted record with distinct seeds. poi: objects/points worth
    looking at (the other promoted people are added when look_people). behaviour_states: {record name | rig name
    | source collection: [(frame, state)]} or callable(record): drives the life layers (STATES) and the face mood;
    walkers without states get "walk". hands: pose for hands the role does not already grip (None: none).
    Returns [{name, life, look, face, hands}]."""
    from . import agents as AG
    fps = fps or scene.render.fps
    fr = _range(scene, frame_range)
    heads = [r["rig"] for r in promoted] if look_people else []
    out = []
    for rec in promoted:
        rig = rec["rig"]
        s = _seed(seed, rec["name"])
        states = _states_for(rec, behaviour_states)
        if states is None and rig.get("wk_walk_speed"):
            states = [(fr[0], "walk")]
        mood = None
        if callable(states):
            mood = lambda f, fn=states: (STATES.get(fn(f), {}).get("mood", "neutral") if isinstance(fn(f), str) else "neutral")
        elif states is not None:
            mood = [(f, STATES.get(st, {}).get("mood", "neutral") if isinstance(st, str) else "neutral") for f, st in states]
        r = dict(name=rec["name"])
        r["life"] = life(rig, seed=s, fps=fps, frame_range=fr, state_curve=states)
        r["look"] = look(rig, list(poi) + [h for h in heads if h is not rig], seed=s, fps=fps, frame_range=fr)
        r["face"] = face_life(rig, seed=s, fps=fps, frame_range=fr, mood_curve=mood, add_units=add_face_units) if face else None
        r["hands"] = []
        if hands:
            grip = AG.CONFIG.get("roles", {}).get(rig.get("wk_kind", ""), {}).get("grip", ()) or ()
            for side in ("Left", "Right"):
                if side not in grip:
                    r["hands"] += hand_pose(rig, hands, side=side, frame_range=fr)
        out.append(r)
    log(f"life layers on {len(out)} promoted agents")
    return out
