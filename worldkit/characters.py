"""Cast any kind of person or creature: one API over MPFB people, CC0 rigged packs, AI-made characters and
generated or captured motion, with face animation from a phone video.

    from worldkit import characters as CH
    w = CH.cast("human", CH.human_spec("woman", seed=3, age_years=30), costume="worldkit.kits.egypt_ok.costume_family")
    k = CH.cast("human", CH.human_spec("girl", seed=4, age_years=8))
    d = CH.cast("pack", dict(name="donkey"))                              # Quaternius CC0 glTF, its own clips
    a = CH.cast("ai", dict(name="ibis_01", body="quadruped", height=0.6))  # TRELLIS mesh, auto-rigged
    CH.animate(w, "07_01"); CH.animate(d, "walk"); CH.animate(a, "walk")   # CMU clip, pack clip, procedural gait
    CH.face_units(w); CH.face_keys(w, "OUT/face.json")                     # MediaPipe blendshapes -> ARKit keys
    CH.register("donkey_walk", [d], "walk", walker=True)                   # then agents.person("donkey_walk", ...)

Kinds (cast):
    human   MPFB/MakeHuman body through worldkit.agents.build_body (cmu_mb rig: every CMU clip and agents role
            works). human_spec() makes the macro spec for any person: PRESETS (man, woman, boy, girl, toddler,
            teen_*, elder_*), BUILDS (slim .. heavy, frail), ANCESTRY (MakeHuman's three-slider blends) and an
            age in years. The same spec dicts go straight into agents.load_or_build BODIES for crowds.
    pack    a rigged glTF from $WORLDKIT_CHARACTERS/<pack>/<name>.glb (default pack "quaternius", CC0, fetched by
            scripts/characters_setup.sh). Its own clips become ch.clips ("walk", "idle", "eating"...). FK humanoids
            (Mixamo-style names) are renamed to the CMU vocabulary so CMU / generated clips retarget onto them.
    ai      a TRELLIS model from $WORLDKIT_GEN3D/<name>/ (scripts/gen3d.sh, image or text): rigged.glb (UniRig,
            scripts/autorig.sh) is relabelled to canonical bones, else model.glb is auto-rigged here
            (autorig: humanoid -> CMU names, quadruped -> Front/Back UpperLeg/LowerLeg/Foot). Needs
            WORLDKIT_ALLOW_AI=1 and is listed as AI-made in OUT/CREDITS.md.
    mesh    any mesh (spec path= or object=): own scans, stand-ins; auto-rigged like "ai".

Motion (animate / load_motion): a CMU id or agents recipe, a clip dict, a pack clip name, a procedural gait
("walk", "trot", "idle") for creatures without clips, or a motion folder $WORLDKIT_MOTIONS/<name>/ (motion.bvh
with CMU or SOMA names, motion.npy joints22, motion.json mediapipe33) made by scripts/motiongen.sh (Kimodo:
commercial-safe; MDM / MoMask: non-commercial) or scripts/pose_capture.py / scripts/videomocap.sh (MediaPipe:
commercial-safe; GVHMR / WHAM: non-commercial). Non-commercial motions load only with
WORLDKIT_ALLOW_NONCOMMERCIAL=1 and are labelled in the credits.
Bone vocabulary: humanoids use MPFB cmu_mb / CMU names (Hips, LowerBack, Spine, Spine1, Neck, Head,
Left/Right Shoulder, Arm, ForeArm, Hand, UpLeg, Leg, Foot, ToeBase); quadrupeds QUAD names (see QUAD).
Characters face -Y like MPFB, so agents' default instance yaw (pi) is right for all of them.
"""
import importlib
import json
import math
import os
import random
import time

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import assets, config

ROOT = os.environ.get("WORLDKIT_CHARACTERS", os.path.join(config.DATA, "characters"))
MOTIONS = os.environ.get("WORLDKIT_MOTIONS", os.path.join(config.DATA, "motions"))
FACEUNITS = os.environ.get("WORLDKIT_FACEUNITS", os.path.join(ROOT, "packs", "faceunits01", "targets", "faceunits"))
PACK_LICENCE = {"quaternius": ("cc0", "Quaternius (quaternius.com / poly.pizza), CC0 1.0")}


def log(*a):
    print("CHARACTERS", *a, flush=True)


def noncommercial_allowed():
    return os.environ.get("WORLDKIT_ALLOW_NONCOMMERCIAL", "0") == "1"


# ---------------------------------------------------------------- people of every kind (MakeHuman macros)
AGES = ((1.0, 0.0), (11.0, 0.1875), (25.0, 0.5), (90.0, 1.0))      # MakeHuman age macro: years -> 0..1


def age_value(years):
    """MakeHuman age macro for an age in years (1 y = 0, 11 y = 0.1875, 25 y = 0.5, 90 y = 1)."""
    y = max(AGES[0][0], min(AGES[-1][0], float(years)))
    for (y0, v0), (y1, v1) in zip(AGES[:-1], AGES[1:]):
        if y <= y1:
            return v0 + (v1 - v0) * (y - y0) / (y1 - y0)
    return 1.0


def age_years(value):
    """Inverse of age_value."""
    v = max(0.0, min(1.0, float(value)))
    for (y0, v0), (y1, v1) in zip(AGES[:-1], AGES[1:]):
        if v <= v1:
            return y0 + (y1 - y0) * (v - v0) / (v1 - v0)
    return 90.0


PRESETS = {      # gender (1 male), years, muscle, weight, height, proportions, cupsize, firmness
    "man":         dict(gender=1.0, years=35, muscle=0.55, weight=0.50, height=0.50, proportions=0.55),
    "woman":       dict(gender=0.0, years=30, muscle=0.45, weight=0.50, height=0.45, proportions=0.55, cupsize=0.5, firmness=0.55),
    "teen_boy":    dict(gender=1.0, years=15, muscle=0.45, weight=0.42, height=0.50, proportions=0.50),
    "teen_girl":   dict(gender=0.0, years=15, muscle=0.40, weight=0.45, height=0.50, proportions=0.50, cupsize=0.35, firmness=0.6),
    "boy":         dict(gender=1.0, years=9, muscle=0.45, weight=0.45, height=0.50, proportions=0.50),
    "girl":        dict(gender=0.0, years=9, muscle=0.40, weight=0.45, height=0.50, proportions=0.50, cupsize=0.0, firmness=0.5),
    "child":       dict(gender=0.5, years=7, muscle=0.45, weight=0.45, height=0.50, proportions=0.50, cupsize=0.0),
    "toddler":     dict(gender=0.5, years=3, muscle=0.40, weight=0.55, height=0.50, proportions=0.50, cupsize=0.0),
    "elder_man":   dict(gender=1.0, years=72, muscle=0.35, weight=0.40, height=0.42, proportions=0.45),
    "elder_woman": dict(gender=0.0, years=70, muscle=0.30, weight=0.45, height=0.40, proportions=0.45, cupsize=0.45, firmness=0.25),
}
BUILDS = {"slim": dict(weight=-0.15, muscle=-0.05), "average": {}, "heavy": dict(weight=0.25, muscle=0.05),
          "muscular": dict(muscle=0.30, weight=-0.05), "frail": dict(weight=-0.20, muscle=-0.20), "tall": dict(height=0.25),
          "short": dict(height=-0.25)}
# MakeHuman has three ancestry sliders (African, Asian, European "caucasian"): these are coarse blends of them,
# not ethnic categories; pass a dict for anything else.
ANCESTRY = {"african": dict(african=0.9, asian=0.02, caucasian=0.08), "asian": dict(african=0.02, asian=0.9, caucasian=0.08),
            "european": dict(african=0.02, asian=0.05, caucasian=0.93),
            "north_african": dict(african=0.40, asian=0.05, caucasian=0.55),
            "south_asian": dict(african=0.15, asian=0.35, caucasian=0.50),
            "mixed": dict(african=0.34, asian=0.33, caucasian=0.33)}


def human_spec(kind="woman", seed=0, age_years=None, build=None, ancestry=None, jitter=0.06, **extra):
    """An agents/MPFB body spec for any person: a PRESETS kind, an age in years, a BUILDS name (or list), an
    ANCESTRY name or {african, asian, caucasian} dict, seeded jitter on the macros. `extra` keys (costume keys:
    tone, head, garment...) are kept. Returns a dict usable by cast("human", ...) and agents.load_or_build."""
    p = dict(PRESETS[kind])
    rnd = random.Random(f"{kind}:{seed}")
    for b in ([build] if isinstance(build, str) else (build or ())):
        for k, dv in BUILDS[b].items():
            p[k] = p.get(k, 0.5) + dv
    years = age_years if age_years is not None else p.pop("years")
    p.pop("years", None)
    spec = {}
    for k in ("gender", "muscle", "weight", "height", "proportions", "cupsize", "firmness"):
        if k in p:
            v = p[k] + (rnd.uniform(-jitter, jitter) if k != "gender" else 0.0)
            spec[k] = max(0.0, min(1.0, v))
    if isinstance(ancestry, dict):
        race = dict(ancestry)
    elif ancestry:
        race = dict(ANCESTRY[ancestry])
    else:
        race = dict(ANCESTRY[rnd.choice(sorted(ANCESTRY))])
    tot = sum(race.values()) or 1.0
    spec.update(age=age_value(years), age_years=float(years), race={k: v / tot for k, v in race.items()},
                brow=rnd.randint(1, 12), kind=kind)
    spec.update(extra)
    return spec


# ---------------------------------------------------------------- the character
class Character:
    """A cast character: kind, name, rig (armature), meshes, skeleton ("cmu" | "quadruped" | "pack"),
    clips {short name: action} (pack clips), source / licence strings, info dict (body dict for humans)."""

    def __init__(self, kind, name, rig, meshes, skeleton, source="", licence="", clips=None, **info):
        self.kind, self.name, self.rig, self.meshes = kind, name, rig, list(meshes)
        self.skeleton, self.source, self.licence = skeleton, source, licence
        self.clips = dict(clips or {})
        self.actions = {}                                 # motion key -> (action, cycle frames, m per frame)
        self.info = info

    @property
    def height(self):
        """Height of the deformed meshes at the current frame (skinned glTF meshes deform from their bind data, so
        their undeformed bounding boxes do not tell)."""
        z0, z1 = eval_z(self.meshes)
        return z1 - z0

    def __repr__(self):
        return f"<Character {self.kind}:{self.name} {self.skeleton} bones={len(self.rig.data.bones)}>"


def eval_z(meshes):
    """(zmin, zmax) in world space of the deformed meshes at the current frame and pose."""
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = float("inf"), float("-inf")
    for o in meshes:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        M = o.matrix_world
        for v in me.vertices:
            z = (M @ v.co).z
            lo, hi = min(lo, z), max(hi, z)
        ev.to_mesh_clear()
    return (lo, hi) if lo <= hi else (0.0, 0.0)


def rest_pose(rig):
    """Every pose bone back to rest (identity). glTF clips key only the channels they move: an unkeyed bone must sit
    at rest, not keep the pose of the last clip evaluated (Blender keeps it: a pack dog played "idle" lying in its
    "death" pose)."""
    for pb in rig.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def _collection(collection):
    if collection is not None:
        return collection
    col = bpy.data.collections.get("characters")
    if col is None:
        col = bpy.data.collections.new("characters")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    return col


def _move(objs, col):
    for o in objs:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)


def cast(kind, spec=None, seed=0, name=None, collection=None, costume=None, face=False):
    """Cast one character (see the module doc). spec: a dict (or a PRESETS name for humans)."""
    col = _collection(collection)
    if kind == "human":
        spec = human_spec(spec, seed) if isinstance(spec, str) else dict(spec or human_spec("woman", seed))
        return _cast_human(spec, seed, name or f"{spec.get('kind', 'human')}{seed}", col, costume, face)
    spec = dict(spec or {})
    if kind == "pack":
        return _cast_pack(spec, name or spec["name"], col)
    if kind in ("ai", "mesh"):
        return _cast_rigless(kind, spec, name or spec.get("name", "mesh"), col)
    raise ValueError(f"characters: unknown kind {kind!r} (human, pack, ai, mesh)")


def _cast_human(spec, seed, name, col, costume, face):
    from . import agents as AG
    if isinstance(costume, str):
        costume = importlib.import_module(costume)
    rig_type = spec.get("rig", "cmu_mb")
    body = AG.build_body(spec, rig_type, name, seed, col, costume)
    meshes = [body["mesh"]] + [o for o in (body.get("head"),) if o is not None] + list(body.get("clothes", ()))
    assets.credit("MakeHuman / MPFB people (MakeHuman system assets and skins, CC0)")
    ch = Character("human", name, body["rig"], meshes, "cmu" if rig_type == "cmu_mb" else rig_type,
                   source="MPFB 2 (MakeHuman)", licence="CC0 assets", body=body, spec=spec, costume=costume)
    if face:
        face_units(ch)
    return ch


# ---------------------------------------------------------------- packs (rigged glTF)
_SIDES = (("Left", "L"), ("Right", "R"))
MIXAMO = {"Hips": "Hips", "Spine": "LowerBack", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Neck", "Head": "Head"}
for _s, _ in _SIDES:
    MIXAMO.update({f"{_s}{p}": f"{_s}{p}" for p in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")})
QUATERNIUS_HUMAN = {"Hips": "Hips", "Abdomen": "LowerBack", "Torso": "Spine1", "Neck": "Neck", "Head": "Head"}
for _s, _x in _SIDES:
    QUATERNIUS_HUMAN.update({f"Shoulder.{_x}": f"{_s}Shoulder", f"UpperArm.{_x}": f"{_s}Arm", f"LowerArm.{_x}": f"{_s}ForeArm",
                             f"Palm.{_x}": f"{_s}Hand", f"UpperLeg.{_x}": f"{_s}UpLeg", f"LowerLeg.{_x}": f"{_s}Leg",
                             f"Foot.{_x}": f"{_s}Foot"})
SOMA_TO_CMU = {"Hips": "Hips", "Spine1": "LowerBack", "Spine2": "Spine", "Chest": "Spine1", "Neck1": "Neck", "Neck2": "Neck1",
               "Head": "Head"}
for _s, _ in _SIDES:
    SOMA_TO_CMU.update({f"{_s}Shoulder": f"{_s}Shoulder", f"{_s}Arm": f"{_s}Arm", f"{_s}ForeArm": f"{_s}ForeArm",
                        f"{_s}Hand": f"{_s}Hand", f"{_s}Leg": f"{_s}UpLeg", f"{_s}Shin": f"{_s}Leg", f"{_s}Foot": f"{_s}Foot",
                        f"{_s}ToeBase": f"{_s}ToeBase"})
BONE_MAPS = {"mixamo": MIXAMO, "quaternius_human": QUATERNIUS_HUMAN}
CMU_CHAIN = [("LeftFoot", "LeftLeg"), ("LeftLeg", "LeftUpLeg"), ("RightFoot", "RightLeg"), ("RightLeg", "RightUpLeg"),
             ("LeftForeArm", "LeftArm"), ("RightForeArm", "RightArm")]
# canonical quadruped bones (autorig, label_skeleton, gait); legs: upper, lower, foot
QUAD = {"root": "Hips", "spine": ["Hips", "Spine", "Chest"], "neck": "Neck", "head": "Head", "tail": ["Tail1", "Tail2"],
        "legs": {f"{e}.{x}": [f"{e}UpperLeg.{x}", f"{e}LowerLeg.{x}", f"{e}Foot.{x}"] for e in ("Front", "Back") for x in "LR"}}
# feet of known quadruped packs (walk-speed estimates): simple Quaternius animals, detailed ones, canonical
QUAD_FEET = [["FrontLeg.L", "FrontLeg.R", "BackLeg.L", "BackLeg.R"],
             ["FrontLowerLeg.L", "FrontLowerLeg.R", "BackLowerLeg.L", "BackLowerLeg.R"],
             [v[-1] for v in QUAD["legs"].values()]]


def _strip_prefix(n):
    return n.split(":", 1)[1] if ":" in n else n


def _pick_map(rig):
    """(map name, {old bone: CMU name}) when the rig is an FK humanoid of a known naming, else (None, {})."""
    names = {_strip_prefix(b.name): b.name for b in rig.data.bones}
    best = (0.0, None, {})
    for key, mp in BONE_MAPS.items():
        hit = {names[k]: v for k, v in mp.items() if k in names}
        score = len(hit) / len(mp)
        if score > best[0]:
            best = (score, key, hit)
    score, key, hit = best
    if score < 0.8:
        return None, {}
    inv = {v: k for k, v in hit.items()}
    for child, parent in CMU_CHAIN:                       # FK check: the leg / arm chains must really be chains
        if child in inv and parent in inv:
            p = rig.data.bones[inv[child]].parent
            if p is None or p.name != inv[parent]:
                log(f"{rig.name}: {key} names but {inv[child]} is not a child of {inv[parent]} (IK rig): own clips only")
                return None, {}
    return key, hit


def rename_bones(rig, mapping, actions=(), hide_others=False):
    """Rename bones (old -> new, simultaneous: swaps are safe) with their vertex groups and the fcurve paths of
    `actions` (detached from the rig while renaming). hide_others: prefix other bones whose names collide with
    the new vocabulary with "x_" (e.g. Mixamo finger names that are CMU names with another meaning)."""
    mapping = dict(mapping)
    new = set(mapping.values())
    if hide_others:
        for b in rig.data.bones:
            if b.name not in mapping and b.name in new | set(MIXAMO.values()) | {"LeftHandIndex1", "RightHandIndex1"}:
                mapping[b.name] = f"x_{b.name}"
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object is rig for m in o.modifiers)]
    if rig.animation_data:
        rig.animation_data.action = None
        for t in list(rig.animation_data.nla_tracks):
            rig.animation_data.nla_tracks.remove(t)
    for act in actions:
        for fc in _fcurves(act):
            dp = fc.data_path
            if dp.startswith('pose.bones["'):
                b = dp[12:dp.index('"]')]
                if b in mapping:
                    fc.data_path = f'pose.bones["{mapping[b]}"]' + dp[dp.index('"]') + 2:]
    before = {o.name: [g.name for g in o.vertex_groups] for o in meshes}
    tmp = {}
    for i, old in enumerate(mapping):
        if old in rig.data.bones:
            rig.data.bones[old].name = tmp.setdefault(old, f"__wk{i}")
    for old, t in tmp.items():
        rig.data.bones[t].name = mapping[old]
    for o in meshes:                                       # vertex groups by index, whatever the bone rename did
        names = before[o.name]
        for i, g in enumerate(o.vertex_groups):
            g.name = f"__vg{i}"
        for i, g in enumerate(o.vertex_groups):
            g.name = mapping.get(names[i], names[i])
    return mapping


def _fcurves(act):
    if getattr(act, "layers", None) and len(act.layers):           # Blender 4.4+ slotted actions
        out = []
        for layer in act.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", ()):
                    out.extend(bag.fcurves)
        if out:
            return out
    return list(act.fcurves)


def _import_glb(path, col):
    """Import a glTF; returns (armature or None, meshes, new actions). Empties and parents removed."""
    before_o, before_a = set(bpy.data.objects), set(bpy.data.actions)
    # TEMPERANCE: bones point at their child with real lengths (the default heuristic leaves Quaternius bones ~0.1 mm
    # long, which breaks leg-length scaling of retargeted clips)
    bpy.ops.import_scene.gltf(filepath=path, bone_heuristic="TEMPERANCE")
    new = [o for o in bpy.data.objects if o not in before_o]
    acts = [a for a in bpy.data.actions if a not in before_a]
    arm = next((o for o in new if o.type == "ARMATURE"), None)
    for o in new:
        if o.parent is not None and o.parent.type == "EMPTY":
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    drop = [o for o in new if o.type == "EMPTY"]
    if arm is not None:                                   # packs ship stray helpers (an unskinned Icosphere): drop them
        drop += [o for o in new if o.type == "MESH" and o.parent is not arm and
                 not any(m.type == "ARMATURE" and m.object is arm for m in o.modifiers)]
    new = [o for o in new if o not in drop]
    for o in drop:
        bpy.data.objects.remove(o, do_unlink=True)
    meshes = [o for o in new if o.type == "MESH"]
    _move(new, col)
    for a in acts:
        a.use_fake_user = True
    if arm is not None and arm.animation_data:
        arm.animation_data.action = None
        for t in list(arm.animation_data.nla_tracks):
            arm.animation_data.nla_tracks.remove(t)
    if arm is not None:
        rest_pose(arm)
        _z_up(arm)
    return arm, meshes, acts


def _z_up(arm):
    """Bake the armature object's rotation into its bones: the glTF importer leaves armature space Y-up (glTF) under
    a quaternion object rotation, while retargeting, gaits and speed estimates work in a Z-up armature space facing
    -Y (MPFB's convention). Pose keys are bone-relative, so clips stay valid; the scale stays on the object (location
    keys keep their units). Afterwards the object uses Euler rotation, so a facing turn about Z takes effect."""
    bpy.context.view_layer.update()
    if arm.matrix_world.to_quaternion().angle > 1e-4:
        kids = [(o, o.matrix_world.copy()) for o in arm.children]
        with bpy.context.temp_override(active_object=arm, object=arm, selected_objects=[arm],
                                       selected_editable_objects=[arm]):
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        for o, mw in kids:                                 # children keep their world placement
            o.matrix_world = mw
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (0.0, 0.0, 0.0)


def _clip_name(act):
    return act.name.split("|")[-1].split(".")[0].lower()


LR_PAIRS = (("LeftUpLeg", "RightUpLeg"), ("FrontUpperLeg.L", "FrontUpperLeg.R"), ("FrontLeg.L", "FrontLeg.R"),
            ("BackUpperLeg.L", "BackUpperLeg.R"), ("BackLeg.L", "BackLeg.R"), ("UpperLeg.L", "UpperLeg.R"))


def facing_turn(rig):
    """Degrees to turn `rig` about Z so it faces -Y (MPFB's convention, agents' instance yaw pi): its forward is
    left x up, with `left` from a left/right leg pair of its rest skeleton (Z-up armature space). Snapped to the
    nearest 90 degrees when within 10."""
    B = rig.data.bones
    pair = next(((a, b) for a, b in LR_PAIRS if a in B and b in B), None)
    if pair is None:
        return 0.0
    left = B[pair[0]].head_local - B[pair[1]].head_local
    fwd = Vector((left.y, -left.x))                       # left x up (z) in the XY plane
    if fwd.length < 1e-6:
        return 0.0
    turn = math.degrees(-math.pi / 2 - math.atan2(fwd.y, fwd.x))
    turn = (turn + 180.0) % 360.0 - 180.0
    snap = round(turn / 90.0) * 90.0
    return snap if abs(turn - snap) < 10.0 else turn


def _mesh_speed(ch, act, L, f0, duty=0.6, step=2):
    """Ground speed (m per frame) of an in-place cycle: the feet (lowest vertices at rest) slide back by one stride
    during stance, in the character's own frame."""
    import numpy as np
    sc = bpy.context.scene
    rig = ch.rig

    def local():
        """World vertex positions as (across, along the rig's Y axis, up), in metres: robust to any parenting or
        parent-inverse matrix a glTF import leaves between the mesh and its armature."""
        dg = bpy.context.evaluated_depsgraph_get()        # fetched after the action change (relations rebuilt)
        R = rig.matrix_world.to_3x3().normalized()
        ax = np.array([R.col[0][:], R.col[1][:], (0.0, 0.0, 1.0)])
        out = []
        for o in ch.meshes:
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            M = o.matrix_world
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ np.array(M.to_3x3()).T + np.array(M.translation)
            out.append(co)
            ev.to_mesh_clear()
        return np.concatenate(out) @ ax.T

    prev = sc.frame_current
    rig.animation_data_create()
    keep = rig.animation_data.action
    rig.animation_data.action = act
    if hasattr(rig.animation_data, "action_slot") and act.slots:
        rig.animation_data.action_slot = act.slots[0]
    sc.frame_set(int(f0))
    first = local()                                       # the feet: lowest vertices in the clip's own first pose
    low = first[:, 2] < first[:, 2].min() + 0.06 * (first[:, 2].max() - first[:, 2].min())
    ys = []
    for f in range(int(f0), int(f0 + L) + 1, step):
        sc.frame_set(f)
        ys.append(local()[low, 1])
    rig.animation_data.action = keep
    sc.frame_set(prev)
    ys = np.array(ys)
    return float(np.median(ys.max(0) - ys.min(0))) / max(1.0, duty * L)


def _cast_pack(spec, name, col):
    pack = spec.get("pack", "quaternius")
    path = spec.get("path") or os.path.join(ROOT, pack, f"{spec['name']}.glb")
    if not os.path.exists(path):
        raise RuntimeError(f"characters: {path} missing (run scripts/characters_setup.sh)")
    side = os.path.splitext(path)[0] + ".json"
    meta = json.load(open(side)) if os.path.exists(side) else {}
    lic, credit = PACK_LICENCE.get(pack, (meta.get("license", "unknown"), pack))
    lic = meta.get("license", lic)
    if lic not in ("cc0",) and lic not in assets.allowed():
        raise RuntimeError(f"characters: {path} licence {lic!r} not allowed in this run")
    arm, meshes, acts = _import_glb(path, col)
    if arm is None:
        raise RuntimeError(f"characters: {path} has no armature (use kind='mesh' to auto-rig it)")
    arm.name = name
    clips = {}
    for a in acts:
        clips.setdefault(_clip_name(a), a)
    key, mp = _pick_map(arm)
    skeleton = "pack"
    if key:
        rename_bones(arm, mp, acts, hide_others=True)
        skeleton = "cmu"
    elif any(all(f in arm.data.bones for f in feet) for feet in QUAD_FEET):
        skeleton = "quadruped"
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    turn = spec.get("turn")
    if turn is None:                                      # face -Y like MPFB (agents' instance yaw pi then fits)
        turn = facing_turn(arm)
    arm.rotation_euler.z += math.radians(turn)
    if spec.get("height"):
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        z0, z1 = eval_z(meshes)
        arm.data.pose_position = "POSE"
        arm.scale = tuple(c * spec["height"] / max(z1 - z0, 1e-6) for c in arm.scale)
    title = meta.get("title", spec["name"])
    assets._credit_add({"text": f"{title}: {credit}" + (f", {meta['url']}" if meta.get("url") else ""), "license": lic})
    return Character("pack", name, arm, meshes, skeleton, source=path, licence=lic, clips=clips, bone_map=key, turn=turn)


# ---------------------------------------------------------------- AI / plain meshes: auto-rigging
def _cast_rigless(kind, spec, name, col):
    from . import gen3d
    rigged = None
    inf = {}
    if kind == "ai":
        if not gen3d.allowed():
            raise RuntimeError("characters: AI characters are off for this project (WORLDKIT_ALLOW_AI=1)")
        d = os.path.join(gen3d.ROOT, spec["name"])
        inf = gen3d.info(spec["name"])
        gen3d.check_licence(inf, spec["name"])
        rp = os.path.join(d, "rigged.glb")
        if os.path.exists(rp) and spec.get("unirig", True):
            rigged = rp
        else:
            path = gen3d._model_file(d)
            if not path:
                raise RuntimeError(f"characters: {d}/model.glb missing (scripts/gen3d.sh on the GPU machine)")
    else:
        path = spec.get("path")
    body = spec.get("body", "humanoid")
    if rigged:
        arm, meshes, _ = _import_glb(rigged, col)
        label_skeleton(arm, body, front=spec.get("front", "-Y"))
        for o in meshes:
            gen3d.vertex_color_material(o)
        how = "rigged with UniRig (MIT)"
    else:
        if spec.get("object") is not None:
            ob = spec["object"]
            _move([ob], col)
        else:
            ob = assets.import_joined(path, height=spec.get("height"), max_polys=spec.get("max_polys", 40000), name=f"{name}_mesh")
            col.objects.link(ob)
            if kind == "ai":
                gen3d.vertex_color_material(ob)
        arm = autorig(ob, body, name=name, front=spec.get("front", "-Y"))
        meshes = [ob]
        how = "auto-rigged procedurally (worldkit.characters)"
    arm.name = name
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    if kind == "ai":
        assets._credit_add({"text": gen3d.credit_text(spec["name"], inf) + f", {how}", "license": "ai"})
    return Character(kind, name, arm, meshes, "cmu" if body == "humanoid" else "quadruped",
                     source=rigged or path or "object", licence="ai" if kind == "ai" else spec.get("license", "own"),
                     body_type=body, rigging=how)


def _edit_bones(rig, bones):
    """Create bones [(name, head, tail, parent)] in `rig` (edit mode, view layer)."""
    vl = bpy.context.view_layer
    prev = vl.objects.active
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    for n, h, t, p in bones:
        b = eb.new(n)
        b.head, b.tail = Vector(h), Vector(t)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0, 0, 0.01))
        b.roll = 0.0
        b.use_deform = True
        if p:
            b.parent = eb[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = prev


def _band(V, zlo, zhi, extra=None):
    import numpy as np
    m = (V[:, 2] >= zlo) & (V[:, 2] <= zhi)
    if extra is not None:
        m &= extra
    return V[m] if m.any() else np.zeros((0, 3))


def _humanoid_joints(V):
    """Joint positions of a standing humanoid mesh (facing -Y, left = +X, feet on its lowest point; A or T pose)."""
    import numpy as np
    z0 = V[:, 2].min()
    H = V[:, 2].max() - z0
    V = V - np.array([0.0, 0.0, z0])
    torso = _band(V, 0.55 * H, 0.65 * H)
    cx = float(np.median(torso[:, 0]))
    core = _band(V, 0.4 * H, 0.9 * H, np.abs(V[:, 0] - cx) < 0.1 * H)

    def cy(z):
        b = core[np.abs(core[:, 2] - z) < 0.04 * H]
        return float(b[:, 1].mean()) if len(b) else float(np.median(core[:, 1]))

    J = {}
    for s, side in ((1, "Left"), (-1, "Right")):
        sm = s * (V[:, 0] - cx) > 0.01 * H
        kn = _band(V, 0.25 * H, 0.32 * H, sm & (np.abs(V[:, 0] - cx) < 0.2 * H))
        hp = _band(V, 0.44 * H, 0.50 * H, sm & (np.abs(V[:, 0] - cx) < 0.13 * H))
        an = _band(V, 0.02 * H, 0.09 * H, sm & (np.abs(V[:, 0] - cx) < 0.2 * H))
        ft = _band(V, -1.0, 0.04 * H, sm & (np.abs(V[:, 0] - cx) < 0.25 * H))
        kx = float(kn[:, 0].mean()) if len(kn) else cx + s * 0.06 * H
        hx = float(hp[:, 0].mean()) if len(hp) else cx + s * 0.06 * H
        ax = float(an[:, 0].mean()) if len(an) else kx
        heel = float(an[:, 1].max()) if len(an) else cy(0.5 * H) + 0.03 * H
        toe_y = float(ft[:, 1].min()) if len(ft) else heel - 0.14 * H
        J[f"{side}Hip"] = Vector((0.7 * hx + 0.3 * kx, cy(0.5 * H), 0.50 * H))
        J[f"{side}Knee"] = Vector((kx, float(kn[:, 1].mean()) - 0.01 * H if len(kn) else cy(0.5 * H) - 0.01 * H, 0.285 * H))
        J[f"{side}Ankle"] = Vector((ax, heel - 0.035 * H, 0.045 * H))
        J[f"{side}Ball"] = Vector((ax, heel - 0.035 * H + 0.7 * (toe_y - heel + 0.035 * H), 0.02 * H))
        J[f"{side}Toe"] = Vector((ax, toe_y, 0.015 * H))
        up = s * (V[:, 0] - cx) > 0.12 * H
        arm = V[up & (V[:, 2] > 0.4 * H)]
        S = Vector((cx + s * 0.10 * H, cy(0.8 * H), 0.81 * H))
        if len(arm):
            P = Vector(arm[np.argmax(s * (arm[:, 0] - cx))])
        else:
            P = S + Vector((s * 0.1 * H, 0, -0.42 * H))
        if (P - S).length < 0.25 * H:
            log(f"autorig: arms close to the body (reach {(P - S).length / H:.2f} H): use an A or T pose input")
        W = S + (P - S) * 0.80
        J[f"{side}Clavicle"] = Vector((cx + s * 0.02 * H, cy(0.8 * H), 0.80 * H))
        J[f"{side}Shoulder"] = S
        J[f"{side}Elbow"] = S + (W - S) * 0.56 + Vector((0, 0.01 * H, 0))
        J[f"{side}Wrist"] = W
        J[f"{side}HandEnd"] = W + (P - W) * 0.6
    for k, z in (("Pelvis", 0.52), ("Spine0", 0.56), ("Spine1", 0.63), ("Spine2", 0.70), ("Chest", 0.80), ("Neck", 0.83),
                 ("HeadBase", 0.87), ("HeadTop", 1.0)):
        J[k] = Vector((cx, cy(min(z, 0.88) * H), z * H))
    return {k: v + Vector((0, 0, z0)) for k, v in J.items()}, H


def _quadruped_joints(V):
    """Joint positions of a standing four-legged mesh (facing -Y, left = +X, feet on its lowest point)."""
    import numpy as np
    z0 = V[:, 2].min()
    V = V - np.array([0.0, 0.0, z0])
    H = V[:, 2].max()
    L = V[:, 1].max() - V[:, 1].min()
    cx = float(np.median(V[:, 0]))
    legs = V[V[:, 2] < 0.3 * H]
    ly = legs[:, 1]
    c = [float(np.quantile(ly, 0.15)), float(np.quantile(ly, 0.85))]
    for _ in range(12):                                   # 1-D two-means on the leg verts: front / back
        a = np.abs(ly - c[0]) <= np.abs(ly - c[1])
        c = [float(ly[a].mean()), float(ly[~a].mean())]
    front_y, back_y = min(c), max(c)
    J = {}

    def back_z(y):
        b = V[(np.abs(V[:, 1] - y) < 0.06 * L) & (np.abs(V[:, 0] - cx) < 0.25 * L)]
        return float(b[:, 2].max()) if len(b) else 0.6 * H

    zf, zb = back_z(front_y), back_z(back_y)
    for end, yc, zt in (("Front", front_y, zf), ("Back", back_y, zb)):
        grp = legs[np.abs(legs[:, 1] - yc) < 0.18 * L]
        for s, x in ((1, "L"), (-1, "R")):
            g = grp[s * (grp[:, 0] - cx) > 0]
            lx = float(g[:, 0].mean()) if len(g) else cx + s * 0.1 * L
            fy = float(g[g[:, 2] < 0.06 * H][:, 1].mean()) if (g[:, 2] < 0.06 * H).any() else yc
            J[f"{end}Top.{x}"] = Vector((lx, fy, 0.62 * zt))
            J[f"{end}Knee.{x}"] = Vector((lx, fy + (-0.01 if end == "Front" else 0.03) * L, 0.33 * zt))
            J[f"{end}Ankle.{x}"] = Vector((lx, fy, 0.10 * zt))
            J[f"{end}Tip.{x}"] = Vector((lx, fy - 0.02 * L, 0.0))
    ymin = float(V[:, 1].min())
    J["Hips"] = Vector((cx, back_y, 0.72 * zb))
    J["Mid"] = Vector((cx, (front_y + back_y) / 2, 0.72 * (zf + zb) / 2))
    J["Chest"] = Vector((cx, front_y, 0.72 * zf))
    hb = V[(V[:, 1] > ymin + 0.15 * L) & (V[:, 1] < ymin + 0.22 * L) & (V[:, 2] > 0.4 * zf)]
    hd = V[V[:, 1] < ymin + 0.12 * L]
    J["HeadBase"] = Vector(hb.mean(axis=0)) if len(hb) else J["Chest"] + Vector((0, -0.15 * L, 0.2 * H))
    J["Snout"] = Vector(hd[np.argmin(hd[:, 1])]) if len(hd) else J["HeadBase"] + Vector((0, -0.1 * L, 0))
    tl = V[(V[:, 1] > back_y + 0.12 * L) & (V[:, 2] > 0.3 * H)]
    if len(tl) > 20:
        J["TailBase"] = Vector((cx, back_y + 0.05 * L, 0.8 * zb))
        J["TailTip"] = Vector(tl[np.argmax(tl[:, 1])])
    return {k: v + Vector((0, 0, z0)) for k, v in J.items()}, H


def skeleton_from_joints(J, body):
    """[(bone, head, tail, parent)] in the canonical vocabulary from autorig joint positions."""
    if body == "quadruped":
        B = [("Hips", J["Hips"], J["Mid"], None), ("Spine", J["Mid"], J["Chest"] * 0.5 + J["Mid"] * 0.5, "Hips"),
             ("Chest", J["Chest"] * 0.5 + J["Mid"] * 0.5, J["Chest"], "Spine"), ("Neck", J["Chest"], J["HeadBase"], "Chest"),
             ("Head", J["HeadBase"], J["Snout"], "Neck")]
        if "TailBase" in J:
            m = (J["TailBase"] + J["TailTip"]) / 2
            B += [("Tail1", J["TailBase"], m, "Hips"), ("Tail2", m, J["TailTip"], "Tail1")]
        for end, par in (("Front", "Chest"), ("Back", "Hips")):
            for x in "LR":
                B += [(f"{end}UpperLeg.{x}", J[f"{end}Top.{x}"], J[f"{end}Knee.{x}"], par),
                      (f"{end}LowerLeg.{x}", J[f"{end}Knee.{x}"], J[f"{end}Ankle.{x}"], f"{end}UpperLeg.{x}"),
                      (f"{end}Foot.{x}", J[f"{end}Ankle.{x}"], J[f"{end}Tip.{x}"], f"{end}LowerLeg.{x}")]
        return B
    B = [("Hips", J["Pelvis"], J["Spine0"], None), ("LowerBack", J["Spine0"], J["Spine1"], "Hips"),
         ("Spine", J["Spine1"], J["Spine2"], "LowerBack"), ("Spine1", J["Spine2"], J["Chest"], "Spine"),
         ("Neck", J["Chest"], J["HeadBase"], "Spine1"), ("Head", J["HeadBase"], J["HeadTop"], "Neck")]
    for side in ("Left", "Right"):
        B += [(f"{side}Shoulder", J[f"{side}Clavicle"], J[f"{side}Shoulder"], "Spine1"),
              (f"{side}Arm", J[f"{side}Shoulder"], J[f"{side}Elbow"], f"{side}Shoulder"),
              (f"{side}ForeArm", J[f"{side}Elbow"], J[f"{side}Wrist"], f"{side}Arm"),
              (f"{side}Hand", J[f"{side}Wrist"], J[f"{side}HandEnd"], f"{side}ForeArm"),
              (f"{side}UpLeg", J[f"{side}Hip"], J[f"{side}Knee"], "Hips"),
              (f"{side}Leg", J[f"{side}Knee"], J[f"{side}Ankle"], f"{side}UpLeg"),
              (f"{side}Foot", J[f"{side}Ankle"], J[f"{side}Ball"], f"{side}Leg"),
              (f"{side}ToeBase", J[f"{side}Ball"], J[f"{side}Toe"], f"{side}Foot")]
    return B


def _side(name):
    if name.startswith("Left") or name.endswith(".L"):
        return 1
    if name.startswith("Right") or name.endswith(".R"):
        return -1
    return 0


def capsule_weights(ob, rig, only_missing=False, k=3, power=4.0):
    """Skin `ob` to `rig` by distance to each bone segment (inverse power, k nearest bones, left/right aware):
    robust on messy AI meshes. only_missing: fill only vertices without any weight (after heat weighting)."""
    import numpy as np
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    W = (rig.matrix_world.inverted() @ ob.matrix_world)
    co = co @ np.array(W.to_3x3()).T + np.array(W.translation)
    bones = [b for b in rig.data.bones if b.use_deform]
    A = np.array([b.head_local for b in bones])
    Bt = np.array([b.tail_local for b in bones])
    AB = Bt - A
    t = np.clip(((co[:, None, :] - A[None]) * AB[None]).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-9)[None], 0, 1)
    d = np.linalg.norm(co[:, None, :] - (A[None] + t[..., None] * AB[None]), axis=-1)
    cx = float(np.median(A[:, 0]))
    H = float(co[:, 2].max() - co[:, 2].min()) or 1.0
    sides = np.array([_side(b.name) for b in bones])
    vside = np.sign(co[:, 0] - cx) * (np.abs(co[:, 0] - cx) > 0.02 * H)
    w = 1.0 / (d + 1e-3 * H) ** power
    w *= np.where((sides[None] != 0) & (vside[:, None] != 0) & (sides[None] != vside[:, None]), 1e-3, 1.0)
    idx = np.argsort(-w, axis=1)[:, :k]
    top = np.take_along_axis(w, idx, 1)
    top /= top.sum(1, keepdims=True)
    missing = None
    if only_missing:
        gidx = {g.index for g in ob.vertex_groups if g.name in rig.data.bones}
        missing = [v.index for v in me.vertices if not any(g.group in gidx and g.weight > 1e-4 for g in v.groups)]
        rows = missing
    else:
        rows = range(n)
    groups = {}
    for i in rows:
        for j in range(k):
            if top[i, j] < 0.01:
                continue
            bn = bones[idx[i, j]].name
            g = groups.get(bn) or ob.vertex_groups.get(bn) or ob.vertex_groups.new(name=bn)
            groups[bn] = g
            g.add([int(i)], float(top[i, j]), "REPLACE")
    return len(missing) if missing is not None else n


def autorig(ob, body="humanoid", name=None, front="-Y", heat=True):
    """Fit a canonical skeleton to a standing mesh (A/T-pose humanoid or four-legged creature) and skin it:
    Blender heat weights first (when `heat`), distance weights for anything heat left unweighted.
    front: the mesh's facing (-Y like MPFB; "+Y" turns it). Returns the armature (mesh parented to it)."""
    import numpy as np
    if front == "+Y":
        ob.rotation_euler.z += math.pi
        bpy.context.view_layer.update()
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world)
    V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    J, H = (_quadruped_joints if body == "quadruped" else _humanoid_joints)(V)
    arm_data = bpy.data.armatures.new(f"{name or ob.name}_rig")
    rig = bpy.data.objects.new(name or f"{ob.name}_rig", arm_data)
    for c in ob.users_collection:
        c.objects.link(rig)
    if not rig.users_collection:
        bpy.context.scene.collection.objects.link(rig)
    _edit_bones(rig, skeleton_from_joints(J, body))
    mw = ob.matrix_world.copy()
    ob.parent = rig
    ob.matrix_world = mw
    mod = ob.modifiers.new("arm", "ARMATURE")
    mod.object = rig
    t0 = time.time()
    done = False
    if heat:
        try:
            with bpy.context.temp_override(active_object=rig, object=rig, selected_objects=[ob, rig],
                                           selected_editable_objects=[ob, rig]):
                bpy.ops.object.parent_set(type="ARMATURE_AUTO")
            ob.modifiers.remove(mod) if sum(m.type == "ARMATURE" for m in ob.modifiers) > 1 else None
            done = True
        except Exception as e:
            log(f"autorig {ob.name}: heat weights failed ({type(e).__name__}: {e}); distance weights")
    filled = capsule_weights(ob, rig, only_missing=done)
    rig["wk_autorig"] = body
    rig["wk_autorig_filled"] = filled
    log(f"autorig {ob.name}: {body}, {len(rig.data.bones)} bones, height {H:.2f} m, heat={'yes' if done else 'no'}, "
        f"{filled} verts distance-weighted, {time.time() - t0:.1f} s")
    return rig


# ---------------------------------------------------------------- generic skeletons (UniRig bone_N) -> canonical
def label_skeleton(rig, body="humanoid", front="-Y"):
    """Rename an unnamed skeleton (UniRig: bone_0, bone_1...) to the canonical vocabulary from its topology and
    geometry (legs = lowest leaf chains, arms = lateral leaves, head = highest / most forward leaf). Bones that
    match nothing get an "x_" prefix. Returns {old: new}."""
    B = rig.data.bones
    def P(b):                                             # armature position in the -Y facing convention
        v = b.tail_local.copy()
        if front == "+Y":
            v.x, v.y = -v.x, -v.y
        return v

    roots = [b for b in B if b.parent is None]
    root = max(roots, key=lambda b: len(b.children_recursive))
    leaves = [b for b in root.children_recursive if not b.children]
    zs = [P(b).z for b in B]
    zmin, H = min(zs), (max(zs) - min(zs)) or 1.0
    cx = root.head_local.x * (-1 if front == "+Y" else 1)

    def chain(leaf):
        out = []
        b = leaf
        while b is not None and b != root:
            out.append(b)
            b = b.parent
        return out[::-1]

    mp = {root.name: "Hips"}
    used = {root.name}
    if body == "quadruped":
        low = sorted(leaves, key=lambda b: P(b).z)[:4]
        rest = [b for b in leaves if b not in low]
        ys = sorted(P(b).y for b in low)
        ymid = (ys[1] + ys[2]) / 2
        for lf in low:
            end = "Front" if P(lf).y < ymid else "Back"
            x = "L" if P(lf).x - cx > 0 else "R"
            sel = [b for b in chain(lf) if b.name not in used][-3:]
            names = [f"{end}UpperLeg.{x}", f"{end}LowerLeg.{x}", f"{end}Foot.{x}"][-len(sel):] if sel else []
            for b, n in zip(sel, names):
                mp[b.name] = n
                used.add(b.name)
        if rest:
            head = min(rest, key=lambda b: P(b).y)
            ch = [b for b in chain(head) if b.name not in used]
            if ch:
                mp[ch[-1].name] = "Head"
                if len(ch) > 1:
                    mp[ch[-2].name] = "Neck"
                for b, n in zip(ch[:-2], ("Spine", "Chest")):
                    mp[b.name] = n
                used.update(b.name for b in ch)
            tails = [b for b in rest if b != head and P(b).y > root.head_local.y * (-1 if front == "+Y" else 1)]
            if tails:
                tl = max(tails, key=lambda b: P(b).y)
                for i, b in enumerate([b for b in chain(tl) if b.name not in used][:2]):
                    mp[b.name] = f"Tail{i + 1}"
                    used.add(b.name)
    else:
        low = [b for b in sorted(leaves, key=lambda b: P(b).z) if P(b).z < zmin + 0.25 * H]
        legs = {}
        for lf in low:
            s = "Left" if P(lf).x > cx else "Right"
            legs.setdefault(s, lf)
        top = max(leaves, key=lambda b: P(b).z)
        spine = [b for b in chain(top) if b.name not in used]
        for s, lf in legs.items():
            ch = [b for b in chain(lf) if b not in spine]
            names = {}
            if ch:
                names[ch[0].name] = f"{s}UpLeg"
                rest = ch[1:]
                if rest:
                    kb = min(rest, key=lambda b: abs(b.head_local.z - (zmin + 0.29 * H)))
                    names[kb.name] = f"{s}Leg"
                    after = rest[rest.index(kb) + 1:]
                    if after:
                        fb = min(after, key=lambda b: abs(b.head_local.z - (zmin + 0.05 * H)))
                        names[fb.name] = f"{s}Foot"
                        aft2 = after[after.index(fb) + 1:]
                        if aft2:
                            names[aft2[0].name] = f"{s}ToeBase"
            mp.update(names)
            used.update(names)
        arms = [b for b in leaves if b not in low and b != top and P(b).z > zmin + 0.4 * H]
        for s, sign in (("Left", 1), ("Right", -1)):
            cand = [b for b in arms if sign * (P(b).x - cx) > 0.1 * H]
            if not cand:
                continue
            lf = max(cand, key=lambda b: sign * (P(b).x - cx))
            ch = [b for b in chain(lf) if b not in spine and b.name not in used]
            if ch and abs(ch[0].head_local.x - cx) < 0.08 * H and len(ch) >= 4:
                mp[ch[0].name] = f"{s}Shoulder"
                ch = ch[1:]
            for b, n in zip(ch, ("Arm", "ForeArm", "Hand")):
                mp[b.name] = f"{s}{n}"
            used.update(b.name for b in ch[:3])
        sp = [b for b in spine]
        if sp:
            mp[sp[-1].name] = "Head"
            if len(sp) > 1:
                mp[sp[-2].name] = "Neck"
            for b, n in zip(sp[:-2], ("LowerBack", "Spine", "Spine1")):
                mp[b.name] = n
    for b in B:
        if b.name not in mp:
            mp[b.name] = f"x_{b.name}"
    rename_bones(rig, mp)
    return mp


# ---------------------------------------------------------------- motion
def rename_clip(clip, mapping, name=None):
    """A clip (worldkit.mocap dict) with bones renamed (old -> new; others prefixed "x:" so they never match)."""
    def r(n):
        return mapping.get(n, f"x:{n}") if n is not None else None
    return {**clip, "name": name or clip["name"], "parents": {r(k): r(v) for k, v in clip["parents"].items()},
            "rest": {r(k): v for k, v in clip["rest"].items()}, "lengths": {r(k): v for k, v in clip["lengths"].items()},
            "frames": [{r(k): v for k, v in fr.items()} for fr in clip["frames"]]}


CMU_PARENTS = {"Hips": None, "LowerBack": "Hips", "Spine": "LowerBack", "Spine1": "Spine", "Neck": "Spine1", "Head": "Neck"}
for _s, _ in _SIDES:
    CMU_PARENTS.update({f"{_s}Shoulder": "Spine1", f"{_s}Arm": f"{_s}Shoulder", f"{_s}ForeArm": f"{_s}Arm",
                        f"{_s}Hand": f"{_s}ForeArm", f"{_s}UpLeg": "Hips", f"{_s}Leg": f"{_s}UpLeg", f"{_s}Foot": f"{_s}Leg"})


def _pts_mediapipe33(J):
    m = lambda a, b: (J[a] + J[b]) / 2
    P = dict(pelvis=m(23, 24), neck=m(11, 12), head=m(7, 8), lsh=J[11], rsh=J[12], lel=J[13], rel=J[14], lwr=J[15],
             rwr=J[16], lhand=m(17, 19), rhand=m(18, 20), lhip=J[23], rhip=J[24], lkn=J[25], rkn=J[26], lan=J[27],
             ran=J[28], ltoe=J[31], rtoe=J[32])
    P["s1"] = P["pelvis"] + (P["neck"] - P["pelvis"]) * 0.33
    P["s2"] = P["pelvis"] + (P["neck"] - P["pelvis"]) * 0.66
    P["top"] = P["head"] + (P["head"] - P["neck"]) * 0.6
    return P


def _pts_joints22(J):
    P = dict(pelvis=J[0], lhip=J[1], rhip=J[2], s1=J[3], lkn=J[4], rkn=J[5], s2=J[6], lan=J[7], ran=J[8], s3=J[9],
             ltoe=J[10], rtoe=J[11], neck=J[12], head=J[15], lsh=J[16], rsh=J[17], lel=J[18], rel=J[19], lwr=J[20], rwr=J[21])
    P["lhand"] = P["lwr"] + (P["lwr"] - P["lel"]) * 0.3
    P["rhand"] = P["rwr"] + (P["rwr"] - P["rel"]) * 0.3
    P["top"] = P["head"] + (P["head"] - P["neck"]) * 0.6
    return P


LAYOUTS = {"mediapipe33": (33, _pts_mediapipe33), "joints22": (22, _pts_joints22)}


def _bone_defs(P):
    """(bone, head point, tail point, hint) from named points; hints set each bone's twist."""
    L = (P["lhip"] - P["rhip"]).normalized()
    S = (P["lsh"] - P["rsh"]).normalized()
    up = (P["neck"] - P["pelvis"]).normalized()
    fwd = S.cross(up).normalized()                        # body forward (right-handed: left x up)
    s3 = P.get("s3", P["neck"] * 0.85 + P["pelvis"] * 0.15)
    out = [("Hips", P["pelvis"], P["s1"], L), ("LowerBack", P["pelvis"], P["s1"], L), ("Spine", P["s1"], P["s2"], L),
           ("Spine1", P["s2"], s3, S), ("Neck", s3, P["head"], S), ("Head", P["head"], P["top"], S)]
    for s, x in (("Left", "l"), ("Right", "r")):
        out += [(f"{s}Shoulder", s3, P[f"{x}sh"], fwd), (f"{s}Arm", P[f"{x}sh"], P[f"{x}el"], fwd),
                (f"{s}ForeArm", P[f"{x}el"], P[f"{x}wr"], fwd), (f"{s}Hand", P[f"{x}wr"], P[f"{x}hand"], fwd),
                (f"{s}UpLeg", P[f"{x}hip"], P[f"{x}kn"], L), (f"{s}Leg", P[f"{x}kn"], P[f"{x}an"], L),
                (f"{s}Foot", P[f"{x}an"], P[f"{x}toe"], L)]
    return out


def _frame(head, tail, hint):
    y = tail - head
    if y.length < 1e-6:
        y = Vector((0, 0, 1))
    y.normalize()
    x = hint - y * hint.dot(y)
    if x.length < 1e-6:
        x = Vector((1, 0, 0)) - y * y.x
        if x.length < 1e-6:
            x = Vector((0, 1, 0)) - y * y.y
    x.normalize()
    z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = head
    return M


def clip_from_joints(frames_xyz, layout="mediapipe33", fps=30.0, up="z", name="joints", scene_fps=None, ground=True):
    """A worldkit.mocap clip (CMU bone names) from per-frame 3D joint positions: frames_xyz [T][J][3] (None for
    a missing frame: the previous one is held). layout: "mediapipe33" (MediaPipe Pose world landmarks) or
    "joints22" (the 22-joint SMPL body order used by HumanML3D-style generators). up: the source up axis
    ("y": Y-up converted to Z-up). Resampled to the scene fps; feet put on z = 0 (ground)."""
    nj, pts = LAYOUTS[layout]
    scene_fps = scene_fps or bpy.context.scene.render.fps
    raw, last = [], None
    for fr in frames_xyz:
        if fr is None or len(fr) < nj:
            fr = last
        if fr is None:
            continue
        last = fr
        if up == "y":
            raw.append([Vector((float(p[0]), -float(p[2]), float(p[1]))) for p in fr[:nj]])
        else:
            raw.append([Vector((float(p[0]), float(p[1]), float(p[2]))) for p in fr[:nj]])
    if not raw:
        raise ValueError("clip_from_joints: no frames")
    n_out = max(2, int(round((len(raw) - 1) * scene_fps / fps)) + 1)
    res = []
    for i in range(n_out):
        t = i * fps / scene_fps
        a = min(int(t), len(raw) - 1)
        b = min(a + 1, len(raw) - 1)
        f = t - a
        res.append([pa.lerp(pb, f) for pa, pb in zip(raw[a], raw[b])])
    P_all = [pts(J) for J in res]
    if ground:
        zmin = min(min(P["lan"].z, P["ran"].z, P["ltoe"].z, P["rtoe"].z) for P in P_all)
        for P in P_all:
            for k in P:
                P[k] = P[k] - Vector((0, 0, zmin - 0.02))
    frames = []
    for P in P_all:
        frames.append({b: _frame(h, t, hint) for b, h, t, hint in _bone_defs(P)})
    step = max(1, len(P_all) // 30)
    lengths, n = {}, 0
    for P in P_all[::step]:
        n += 1
        for b, h, t, _ in _bone_defs(P):
            lengths[b] = lengths.get(b, 0.0) + (t - h).length
    lengths = {b: v / n for b, v in lengths.items()}
    return {"name": name, "parents": dict(CMU_PARENTS), "rest": dict(frames[0]), "lengths": lengths, "frames": frames,
            "fps": scene_fps}


def _motion_info(d):
    p = os.path.join(d, "info.json")
    inf = json.load(open(p)) if os.path.exists(p) else {}
    inf.setdefault("commercial", True)
    return inf


def load_motion(name_or_path, fps=None):
    """A clip from a motion folder ($WORLDKIT_MOTIONS/<name>/ with motion.bvh | motion.npy | motion.json and
    info.json) or a file. Non-commercial motions (info "commercial": false) need WORLDKIT_ALLOW_NONCOMMERCIAL=1;
    every folder motion is credited (generator + licence)."""
    from . import mocap
    path = name_or_path
    inf = {}
    if not os.path.exists(path):
        path = os.path.join(MOTIONS, name_or_path)
    if os.path.isdir(path):
        inf = _motion_info(path)
        if not inf["commercial"] and not noncommercial_allowed():
            raise RuntimeError(f"characters: motion {name_or_path!r} is non-commercial ({inf.get('license', '?')}); "
                               "set WORLDKIT_ALLOW_NONCOMMERCIAL=1 for a non-commercial project")
        f = next((os.path.join(path, f) for f in ("motion.bvh", "motion.npy", "motion.json") if os.path.exists(os.path.join(path, f))), None)
        if f is None:
            raise RuntimeError(f"characters: no motion file in {path}")
        gen = inf.get("generator", "motion")
        assets._credit_add({"text": f"motion {os.path.basename(path)}: {gen}, {inf.get('license', 'licence not recorded')}"
                                    + ("" if inf["commercial"] else " (non-commercial)"), "license": "motion"})
        path = f
    if not os.path.exists(path):
        raise FileNotFoundError(name_or_path)
    name = os.path.basename(os.path.dirname(path)) if os.path.basename(path).startswith("motion.") else \
        os.path.splitext(os.path.basename(path))[0]
    if path.endswith(".bvh"):
        clip = mocap.load_clip(path, fps=fps, cache_dir=config.MOCAP_CACHE)
        if "Chest" in clip["parents"] and "LeftShin" in clip["parents"]:
            clip = rename_clip(clip, SOMA_TO_CMU, name=name)
        return clip
    if path.endswith(".npy"):
        import numpy as np
        arr = np.load(path)
        return clip_from_joints(arr.tolist(), inf.get("layout", "joints22"), inf.get("fps", 20.0), inf.get("up", "y"), name)
    data = json.load(open(path))
    return clip_from_joints(data["frames"], data.get("layout", "mediapipe33"), data.get("fps", 30.0), data.get("up", "z"), name)


def _clip(motion):
    from . import agents as AG
    if isinstance(motion, dict):
        return motion
    if isinstance(motion, (tuple, list)):
        return AG.motion(tuple(motion), [config.CMU], config.MOCAP_CACHE)
    if os.path.exists(motion) or os.path.isdir(os.path.join(MOTIONS, motion)):
        return load_motion(motion)
    return AG.motion(motion, [config.CMU], config.MOCAP_CACHE)


def loop(rig, action, L, frames=(1, 250), phase=0, scale=1.0, f0=None):
    """Loop frames [f0, f0+L) of `action` over `frames` (NLA strip), shifted by `phase`, played at 1/scale."""
    f0 = action.frame_range[0] if f0 is None else f0
    rig.animation_data_create()
    rig.animation_data.action = None
    rest_pose(rig)                                        # bones a clip leaves unkeyed play at rest
    for t in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(t)
    trk = rig.animation_data.nla_tracks.new()
    span = L * scale
    st = trk.strips.new(action.name, int(frames[0] - span - phase), action)
    st.action_frame_start, st.action_frame_end = f0, f0 + L
    st.scale = scale
    st.repeat = (frames[1] - frames[0] + 2 * span + phase) / span
    if hasattr(st, "action_slot") and action.slots and st.action_slot is None:
        st.action_slot = action.slots[0]
    return st


def motion_action(ch, motion, **kw):
    """(action, cycle frames, ground speed m/frame) for `motion` on character `ch` (cached per motion key)."""
    from . import mocap
    key = motion if isinstance(motion, str) else repr(motion)[:80]
    if key in ch.actions:
        return ch.actions[key]
    clipkey = _match_clip(ch, motion) if isinstance(motion, str) else None
    if clipkey:
        act = ch.clips[clipkey]
        f0, f1 = act.frame_range
        L = max(2, int(round(f1 - f0)))
        moving = any(k in clipkey for k in ("walk", "run", "gallop", "trot"))
        v = _mesh_speed(ch, act, L, f0) if moving else 0.0
        out = (act, L, v, f0)
    elif ch.skeleton == "cmu":
        clip = _clip(motion)
        c0, c1 = mocap.find_cycle(clip)
        L = max(2, c1 - c0)
        act = mocap.apply_clip(ch.rig, clip, frame_start=1, speed=1.0, loop_to=1 + L, root_motion=False)
        act.name = f"{ch.name}_{clip['name']}"
        C = mocap._calibrate(ch.rig, clip)
        h0 = (C["F"] @ clip["frames"][c0]["Hips"]).translation
        h1 = (C["F"] @ clip["frames"][c1]["Hips"]).translation
        v = Vector((h1.x - h0.x, h1.y - h0.y)).length * C["scale"] / L * ch.rig.scale[0]
        body, cos = ch.info.get("body"), ch.info.get("costume")
        if body and body.get("skirt") and cos is not None and hasattr(cos, "bake"):   # cloth sway, like agents
            ch.info.setdefault("cloth", {})[key] = cos.bake(body, ch.rig, act, list(range(1, 1 + L)), v > 0.005)
        ch.rig.animation_data.action = None
        out = (act, L, v, 1)
    else:
        kind = motion if motion in GAITS else "walk"
        act, L, v = gait(ch.rig, kind=kind, **kw)
        out = (act, L, _mesh_speed(ch, act, L, 1, duty=GAITS[kind]["duty"]) if kind != "idle" else 0.0, 1)
    ch.actions[key] = out
    return out


def _match_clip(ch, motion):
    m = motion.lower()
    if m in ch.clips:
        return m
    for k in sorted(ch.clips):
        if k.startswith(m) or m in k.split("_"):
            return k
    return None


def animate(ch, motion, frames=(1, 250), phase=0, scale=1.0, **kw):
    """Play `motion` on `ch` looped over `frames` (see the module doc for what `motion` can be).
    Returns (action, cycle frames, ground speed m/frame); the rig plays it in place (instances travel)."""
    act, L, v, f0 = motion_action(ch, motion, **kw)
    loop(ch.rig, act, L, frames, phase, scale, f0)
    return act, L, v


# ---------------------------------------------------------------- procedural cycles (creatures without clips)
GAITS = {"walk": dict(phase={"Back.L": 0.0, "Front.L": 0.25, "Back.R": 0.5, "Front.R": 0.75}, duty=0.62, amp=22, knee=35),
         "trot": dict(phase={"Back.L": 0.0, "Front.R": 0.0, "Back.R": 0.5, "Front.L": 0.5}, duty=0.5, amp=28, knee=45),
         "idle": dict(phase={}, duty=1.0, amp=0, knee=0)}


def _key_rot(act, pb, rig, frames_q):
    for i in range(4):
        fc = act.fcurves.find(f'pose.bones["{pb}"].rotation_quaternion', index=i) or \
            act.fcurves.new(f'pose.bones["{pb}"].rotation_quaternion', index=i, action_group=pb)
        fc.keyframe_points.add(len(frames_q))
        fc.keyframe_points.foreach_set("co", [c for f, q in frames_q for c in (f, q[i])])
        fc.update()


def gait(rig, kind="walk", legs=None, spine=None, neck=None, head=None, tail=None, cycle=None, amp=None, fps=None):
    """Key one procedural cycle on a four-legged rig (default canonical QUAD bones): lateral-sequence walk or
    diagonal trot (stance sweep, knee flex in swing, spine bob, head nod, tail sway) or an idle (breathing nod,
    tail). Returns (action, cycle frames, ground speed m/frame in armature units)."""
    g = GAITS[kind]
    legs = legs or QUAD["legs"]
    fps = fps or bpy.context.scene.render.fps
    B = rig.data.bones
    legs = {k: [b for b in v if b in B] for k, v in legs.items() if v and v[0] in B}
    leg_len = max((sum(B[b].length for b in v) for v in legs.values()), default=0.5)
    L = cycle or max(12, int(round(fps * (1.05 if kind == "walk" else 0.7 if kind == "trot" else 3.0) * math.sqrt(leg_len / 0.8))))
    A = math.radians(amp if amp is not None else g["amp"])
    K = math.radians(g["knee"])
    act = bpy.data.actions.new(f"{rig.name}_{kind}")
    rig.animation_data_create()
    rig.animation_data.action = act
    if hasattr(rig.animation_data, "action_slot") and act.slots and rig.animation_data.action_slot is None:
        rig.animation_data.action_slot = act.slots[0]

    def axis(b, world):
        return (B[b].matrix_local.to_3x3().inverted() @ Vector(world)).normalized()

    frs = range(1, L + 2)
    for leg, chain in legs.items():
        ph = g["phase"].get(leg, 0.0)
        up = [], []
        for f in frs:
            p = ((f - 1) / L + ph) % 1.0
            if p < g["duty"]:
                th = -A + 2 * A * p / g["duty"]
                kn = 0.0
            else:
                u = (p - g["duty"]) / (1 - g["duty"])
                th = A - 2 * A * (0.5 - 0.5 * math.cos(math.pi * u))
                kn = K * math.sin(math.pi * u)
            up[0].append((f, Quaternion(axis(chain[0], (1, 0, 0)), th)))
            if len(chain) > 1:
                up[1].append((f, Quaternion(axis(chain[1], (1, 0, 0)), kn * (1 if leg.startswith("Front") else -0.7))))
        _key_rot(act, chain[0], rig, up[0])
        if len(chain) > 1:
            _key_rot(act, chain[1], rig, up[1])
    for b, ax, a, k in ((neck or QUAD["neck"], (1, 0, 0), 0.06 if kind != "idle" else 0.08, 2),
                        (head or QUAD["head"], (0, 0, 1), 0.0 if kind != "idle" else 0.15, 1),
                        ((spine or QUAD["spine"])[-1], (0, 1, 0), 0.03, 1)):
        if b in B and a:
            _key_rot(act, b, rig, [(f, Quaternion(axis(b, ax), a * math.sin(2 * math.pi * k * (f - 1) / L))) for f in frs])
    for i, b in enumerate(tail or QUAD["tail"]):
        if b in B:
            _key_rot(act, b, rig, [(f, Quaternion(axis(b, (0, 0, 1)), 0.25 * math.sin(2 * math.pi * (f - 1) / L - 0.6 * i)))
                                   for f in frs])
    root = (spine or QUAD["spine"])[0]
    if root in B and kind != "idle":
        loc = (B[root].matrix_local.to_3x3().inverted() @ Vector((0, 0, 1)))
        for i in range(3):
            fc = act.fcurves.new(f'pose.bones["{root}"].location', index=i, action_group=root)
            fc.keyframe_points.add(len(frs))
            fc.keyframe_points.foreach_set("co", [c for f in frs for c in
                                                  (f, loc[i] * 0.012 * leg_len * math.sin(4 * math.pi * (f - 1) / L))])
            fc.update()
    rig.animation_data.action = None
    v = 2 * (leg_len * 0.8) * math.sin(A) / max(1.0, g["duty"] * L) if kind != "idle" else 0.0
    return act, L, v


# ---------------------------------------------------------------- crowds: plug creatures into worldkit.agents
def register(role, chars, motion="walk", phases=3, frames=None, walker=None, speed=(0.95, 1.05), seed=0, yaw=math.pi):
    """Make agents of `role` from cast characters (any kind) playing `motion`, and put them in agents.LIB so
    agents.person(role, loc, facing, ...) places them like people (instances, no twins, walkers travel).
    Call it after agents.load_or_build (which owns LIB/CONFIG)."""
    from . import agents as AG
    from .crowd import _copy_character
    frames = frames or (0, AG.CONFIG.get("frames", 2300))
    rnd = random.Random(f"{role}:{seed}")
    cols = []
    for ch in chars:
        act, L, v, f0 = motion_action(ch, motion)
        walk = walker if walker is not None else v > 1e-4
        for ph in range(phases):
            col = bpy.data.collections.new(f"{AG.PREFIX}{role}_{ch.name}_{ph}")
            rig = _copy_character(ch.rig, col, f"{AG.PREFIX}{role}_{ch.name}_{ph}")
            sc = rnd.uniform(*speed)
            loop(rig, act, L, frames, int((ph + rnd.random() * 0.8) * L / phases), sc, f0)
            col["kind"], col["body"] = role, ch.name
            if walk:
                col["walk_speed"] = v / sc
            cols.append(col)
    AG.LIB[role] = cols
    AG.CONFIG["roles"].setdefault(role, {})["yaw"] = yaw
    log(f"registered {len(cols)} agents for role {role!r} ({', '.join(c.name for c in chars)})")
    return cols


# ---------------------------------------------------------------- faces (ARKit units, MediaPipe blendshapes)
def _arkit_names():
    try:
        from . import agents as AG
        mod = config.ext_module("mpfb")
        return list(importlib.import_module(mod + ".services.faceservice").ARKIT_FACEUNITS) if AG.mpfb() else []
    except Exception:
        return sorted(os.path.splitext(f)[0] for f in os.listdir(FACEUNITS) if f.endswith(".target"))


def face_units(target, units=None, pack_dir=None):
    """Load the 52 ARKit face units (MakeHuman faceunits01, CC0) as shape keys on an MPFB body (a Character or
    its body mesh). Works on agents' cleaned bodies (helper verts removed, body verts first). Returns count."""
    from . import agents as AG
    mesh = target.info["body"]["mesh"] if isinstance(target, Character) else target
    d = pack_dir or FACEUNITS
    if not os.path.isdir(d):
        log(f"face units skipped: {d} missing (scripts/characters_setup.sh)")
        return 0
    TS = AG.mpfb()["TS"]
    if not mesh.data.shape_keys:
        mesh.shape_key_add(name="Basis", from_mix=False)
    n = 0
    for u in units or _arkit_names():
        p = os.path.join(d, f"{u}.target")
        if os.path.exists(p) and (not mesh.data.shape_keys or u not in mesh.data.shape_keys.key_blocks):
            TS.load_target(mesh, p, weight=0.0, name=u)
            n += 1
    assets.credit("MakeHuman faceunits01 (ARKit-style face units, CC0)")
    return n


def face_keys(target, data, frame_start=1, gain=1.0, smooth=2, head_bone=None, head_gain=0.6):
    """Key face-unit shape keys from a MediaPipe blendshape capture (scripts/face_capture.py JSON, or its dict):
    {"fps", "names": [...], "frames": [[weights] | null], "head": [[yaw, pitch, roll] deg | null]}. Resampled to the
    scene fps, moving-average smoothed over 2*smooth+1 frames, scaled by `gain`. head_bone: also turn that bone
    (Character rigs) by the captured head rotation x head_gain, on an additive NLA track over the body motion.
    Returns {"frames", "units", "peak"}."""
    if isinstance(data, str):
        data = json.load(open(data))
    mesh = target.info["body"]["mesh"] if isinstance(target, Character) else target
    keys = mesh.data.shape_keys
    if not keys:
        raise RuntimeError("face_keys: no shape keys (call face_units first)")
    sfps = bpy.context.scene.render.fps
    src = data["frames"]
    names = data["names"]
    seen = set()
    last = [0.0] * len(names)
    filled = []
    for fr in src:
        last = fr if fr else last
        filled.append(last)
    n_out = max(1, int(round((len(filled) - 1) * sfps / data.get("fps", 30.0))) + 1)
    res = [filled[min(len(filled) - 1, int(round(i * data.get("fps", 30.0) / sfps)))] for i in range(n_out)]
    keys.animation_data_create()
    act = keys.animation_data.action or bpy.data.actions.new(f"{mesh.name}_face")
    keys.animation_data.action = act
    used, peak = 0, 0.0
    for j, nm in enumerate(names):
        if nm not in keys.key_blocks or nm in seen:
            continue
        seen.add(nm)
        vals = [r[j] for r in res]
        sm = [sum(vals[max(0, i - smooth):i + smooth + 1]) / len(vals[max(0, i - smooth):i + smooth + 1]) for i in range(len(vals))]
        sm = [max(0.0, min(1.0, v * gain)) for v in sm]
        peak = max(peak, max(sm))
        dp = f'key_blocks["{nm}"].value'
        fc = act.fcurves.find(dp) or act.fcurves.new(dp)
        fc.keyframe_points.clear()                                    # a new capture replaces the previous one
        fc.keyframe_points.add(len(sm))
        fc.keyframe_points.foreach_set("co", [c for i, v in enumerate(sm) for c in (frame_start + i, v)])
        fc.update()
        used += 1
    if hasattr(keys.animation_data, "action_slot") and act.slots and keys.animation_data.action_slot is None:
        keys.animation_data.action_slot = act.slots[0]                # slots exist once fcurves do (Blender 4.4+)
    if head_bone and isinstance(target, Character) and data.get("head"):
        rig = target.rig
        if head_bone in rig.data.bones:
            hb = rig.data.bones[head_bone]
            R = hb.matrix_local.to_3x3().inverted()
            hact = bpy.data.actions.new(f"{rig.name}_facehead")
            hd = [h or [0, 0, 0] for h in data["head"]]
            q = []
            for i in range(n_out):
                y, p, r = (math.radians(a) * head_gain for a in hd[min(len(hd) - 1, int(round(i * data.get("fps", 30.0) / sfps)))])
                Q = Quaternion(R @ Vector((0, 0, 1)), y) @ Quaternion(R @ Vector((1, 0, 0)), p) @ Quaternion(R @ Vector((0, 1, 0)), r)
                q.append((frame_start + i, Q))
            _key_rot(hact, head_bone, rig, q)
            rig.animation_data_create()
            trk = rig.animation_data.nla_tracks.new()
            st = trk.strips.new(hact.name, frame_start, hact)
            st.blend_type = "COMBINE"
            if hasattr(st, "action_slot") and hact.slots and st.action_slot is None:
                st.action_slot = hact.slots[0]
    return {"frames": n_out, "units": used, "peak": peak}


# ---------------------------------------------------------------- checks (numbers, no render)
def check(ch, frames=(1, 30, 60), rest_frame=None):
    """Deformation sanity per mesh over `frames`: NaN/inf vertices, world bounds, max displacement from the
    rest pose and edge stretch (p99 / max ratio of posed to rest edge lengths). Returns a dict."""
    import numpy as np
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()

    def sample(o):
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
        ed = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ed)
        ev.to_mesh_clear()
        return co, ed.reshape(-1, 2)

    pose = ch.rig.data.pose_position
    ch.rig.data.pose_position = "REST"
    sc.frame_set(rest_frame or frames[0])
    dg = bpy.context.evaluated_depsgraph_get()
    rest = {o.name: sample(o) for o in ch.meshes}
    ch.rig.data.pose_position = pose
    out = {"bones": len(ch.rig.data.bones), "deform": sum(b.use_deform for b in ch.rig.data.bones),
           "verts": sum(len(o.data.vertices) for o in ch.meshes), "frames": {}}
    worst = dict(nan=0, disp=0.0, stretch_p99=0.0, stretch_max=0.0)
    per = {o.name: dict(disp=0.0, stretch_max=0.0, frame=None) for o in ch.meshes}
    for f in frames:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for o in ch.meshes:
            co, ed = sample(o)
            r, red = rest[o.name]
            bad = int((~np.isfinite(co)).any(1).sum())
            worst["nan"] += bad
            good = co[np.isfinite(co).all(1)]
            if len(good):
                lo, hi = np.minimum(lo, good.min(0)), np.maximum(hi, good.max(0))
            if len(co) == len(r):
                dmax = float(np.nanmax(np.linalg.norm(co - r, axis=1)))
                worst["disp"] = max(worst["disp"], dmax)
                if dmax > per[o.name]["disp"]:
                    per[o.name].update(disp=round(dmax, 3), frame=f)
                if len(ed) and len(ed) == len(red):
                    l0 = np.linalg.norm(r[ed[:, 0]] - r[ed[:, 1]], axis=1)
                    l1 = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
                    ok = l0 > 1e-5
                    ratio = l1[ok] / l0[ok]
                    if len(ratio):
                        worst["stretch_p99"] = max(worst["stretch_p99"], float(np.quantile(ratio, 0.99)))
                        worst["stretch_max"] = max(worst["stretch_max"], float(ratio.max()))
                        per[o.name]["stretch_max"] = round(max(per[o.name]["stretch_max"], float(ratio.max())), 2)
                        per[o.name]["stretch_p99"] = round(max(per[o.name].get("stretch_p99", 0.0),
                                                               float(np.quantile(ratio, 0.99))), 2)
        out["frames"][f] = dict(min=[round(x, 3) for x in lo], max=[round(x, 3) for x in hi],
                                height=round(float(hi[2] - lo[2]), 3))
    out.update(worst)
    out["meshes"] = per
    return out
