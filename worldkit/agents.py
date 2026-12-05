"""Animated agents: everybody moves (real motion capture), nobody is a statue, and a crowd costs its library.

A library of *agents* (distinct bodies x roles x time offsets) is built once, cached in a .blend and shown
through collection instances: Cycles shares one deformed mesh per agent, so hundreds of people cost about as
much as the library. The module is generic: the era's look (skin, hair, clothes, cloth sway, hand tools) is a
*costume* plugin (e.g. worldkit.kits.egypt_ok.costume) and the roles are data.

    from worldkit import agents as AG
    ROLES = {
        "walk":  dict(clip="07_01", walker=True, bodies="workers"),
        "talk":  dict(clip="18_08"),
        "pry":   dict(clip=("trim", "62_02", 50, 225), bodies="workers", grip=("Right",),
                      props=[dict(mesh="lever", mode="lever", hand="Right", key="pry")]),
        "mason": dict(clip=("layer", "23_03", 90, ("trim", "62_10", 40, 480), ["LowerBack"]), grip=("Right", "Left"),
                      props=[dict(mesh="chisel", mode="work", hand="Left"), dict(mesh="mallet", mode="strike", hand="Right")]),
        "haul":  dict(fbx="/path/to/Pulling A Rope.fbx", frames=range(145, 230), phases=4, yaw=0.0,
                      speed=(0.95, 1.05), offsets=(17, 21, 5)),          # a Mixamo rope role
    }
    BODIES = [dict(age=0.46, muscle=0.85, weight=0.40, height=0.45, proportions=0.70, brow=3,
                   race=dict(asian=0.1, caucasian=0.3, african=0.6)), ...]   # + any keys the costume reads
    AG.load_or_build(ROLES, BODIES, costume="worldkit.kits.egypt_ok.costume", cache=CACHE_DIR, version="v1",
                     groups={"workers": [0, 1, 2]}, rope_bodies=BODIES[:3])
    AG.person("walk", (x, y, 0), facing)             # facing 0 = +Y; walkers travel along it over `frames`
    AG.person("haul", (x, y, 0), facing)             # rope roles: same call, their yaw comes from the table
    AG.install(people_module, {"walk": ("walk",), "talk": ("talk",)}, frames=(f0, f1), joints={...})

Roles (the dict values; every key optional except clip / fbx):
    clip      motion recipe, CMU clips through worldkit.mocap (cmu_mb rig):
                "07_01"                                    a CMU id (searched in `clips` dirs) or a .bvh path
                ("trim", recipe, a, b)                     frames [a, b)
                ("layer", base, frame, over, bones[, mode]) base held at `frame`, `bones` moving like `over`
                ("aim", recipe, dirs[, ref])               bones held in a direction relative to `ref`;
                                                           dirs: {bone: (fwd, left, up)}, callable(clip) or a
                                                           name in AIM ("shoulder": load on the right shoulder)
    fbx       instead of clip: a Mixamo FBX (path passed in, never shipped) retargeted onto Mixamo-rigged bodies
              built from `rope_bodies`; frames = the source frames to bake (one cycle)
    walker    True: the instance travels forward at the clip's speed; its hips keep the clip's surge and sway
              around the mean travel (foot_lock, default on), so planted feet do not slide
    bodies    group name or [indices] (all)        look    head-turn variants, degrees (e.g. (-50, -25, 25, 50))
    mixamo    search terms for a Mixamo FBX in the `mixamo` dirs ("hammering kneeling", ...): played on
              Mixamo-rigged copies of the same bodies when found, else the role's CMU `clip`
    phases    time offsets per body (3)          speed   playback-rate jitter range ((0.93, 1.07))
    offsets   None: random phases, or (base, per phase, per body) frames (deterministic, rope crews)
    yaw       instance turn added to `facing` (pi: MPFB characters face -Y)
    grip      hands whose fingers close around a handle (("Right", "Left")), grip_amount (1.25)
    gesture   True: arms overhead / waving is the role's job (cheer); overhead=True: maul swings (peopleqa).
              Other roles play mocap.calm(clip): the longest span where the hands never both pass the head
              (calm=False keeps the whole clip)
    rope      True: the hands hold a rope (Mixamo rope roles are tagged automatically; peopleqa)
    props     hand props, in attach order: dict(mesh=<costume prop name>, mode=..., hand="Right"|"Left", key=...)
              modes: work (tool tip tracks a point under the hand: chisel, writes col[key+"_tip"]),
                     strike (mallet hitting the top of the other hand's work tool, col["strike_gap"]),
                     lever (pole on a fulcrum ahead, tip near the ground, col[key+"_tip"]; the costume's
                     "fulcrum" mesh, if any, is set under it: fulcrum_mesh=None to skip), pen (brush),
                     staff (planted on the ground, aimed at the palm: the hand slides on it; hand="auto" or a
                     gesturing hand passes it to the calmer hand), upright (pot held level), shoulder (sack),
                     head (jar). Hand-held props are tagged (hand_tag: wk_hand_prop, wk_palm, wk_grip)
              cmu_mb rig only (hand frames use its finger bones).

Costume plugin (module, object or dotted module name; imported only when the library is built; every hook
optional; `body` is a dict: rig, mesh, parts, spec, name, seed, dom, hv, center, eye_z, kd, gname):
    skin(name, spec) -> material           prepare(body) (vertex masks for the skin shader...)
    head(body) -> object | None            hair / headcloth / wig, joined with the eyes, brows and lashes
    dress(body) -> dict(skirt=[bone names], colliders=[(bone_a, bone_b, radius)], clothes=[objects])
    bake(body, rig, action, frames, walker) -> {"max_swing", "max_depth"} | None   (baked cloth sway)
    prop_mesh(name, length=None) -> mesh
    prop_grip(name, length=None) -> (z0, z1, radius) | None   where a hand holds it (peopleqa hand_prop_detached)
    signature(spec, seed) -> str            what tells two people apart at a glance (head, tone, garment)
Without a costume the bodies get a plain skin and no clothes, heads or props.

Placement: an instance never shows the same body as anyone placed within 3 m (same parent), the same look
(signature) as a neighbour within 1.6 m, nor the same body as the last
few people placed (the no-twins rule). POOL caps the distinct agents used per role (None = all).
    person(role, loc, facing, cast="leader")     a pinned identity across shots (CAST table: body, head, roles)
    person(role, loc, facing, look_at=(x, y, z)) the head turned toward a target (nearest look variant)
    person("walk", loc, facing, speed=0.35)      feet planted at any speed: stride change or time-warp
    pts = rope_points(inst, along=d); rope = <curve through pts>; hook_rope(rope)   rope held in both hands
    slide_stats(col), grips(col)                 foot slide per step, measured hand grips (checks, ropes)
    crew_spacing(role), body_capsules(col)       closest two people of a role can stand without touching
    sag(points), boxes_of(objs)                  sagging rope points; obstacle boxes for free_spot
    SPACE_M (0.55 m)                             person() never places anyone closer to someone (same parent)
    clear_people(people, obstacles, within=deck) nobody left standing inside cargo, cabins or blocks
    solid_boxes(), drop_to_ground(ground, roots=) obstacle boxes of a whole scene; people back on a changed ground
    crowd_field(..., solids="auto", ground=terrain)  crowds kept out of solids, standing on the relief
    signature(col)                               look signature (costume.signature): no look-alikes within LOOK_M
    crowd_field(area, density, roles, camera=cam)   thousands of people (or rope_team units), distance LOD
    to_library("egypt_v6"); assemble("crowd_role/egypt_v6_mason", register_as="mason")   asset-library units
"""
import importlib
import json
import math
import os
import random
import time

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector, kdtree

from . import config

LIB = {}                                                 # role -> [collection]; filled in place, never rebound
LOOKS = {}                                               # role -> [collection]: head-turn variants (col["look"] deg)
STATS = {}
CONFIG = {"roles": {}, "aliases": {}, "frames": 2300, "cast": {}, "bodies": []}
POOL = None                                              # max distinct agents per role in a shot (None = all)
# the engine's motion baking, part of every cached library's name: bump it when mocap/agents baking changes so
# old libraries are rebuilt (m2, 2026-12-05: filtered 120 fps clips, seamless loops, closed Mixamo loops, soft plant;
# m3: kilt push/smooth rounds, CMU fingers relaxed)
MOTION_VERSION = "m3"
PREFIX = "AG_"                                           # library collections
INST = "ag_"                                             # instance empties

# MakeHuman face targets (pairs: one side is picked) and head shapes, for distinct faces
FACE = [("nose-scale-horiz-incr", "nose-scale-horiz-decr"), ("nose-hump-incr", "nose-hump-decr"),
        ("nose-point-width-incr", "nose-point-width-decr"), ("nose-flaring-incr", "nose-flaring-decr"),
        ("nose-scale-vert-incr", "nose-scale-vert-decr"), ("chin-prominent-incr", "chin-prominent-decr"),
        ("chin-width-incr", "chin-width-decr"), ("mouth-scale-horiz-incr", "mouth-scale-horiz-decr"),
        ("mouth-lowerlip-volume-incr", "mouth-lowerlip-volume-decr"), ("mouth-upperlip-volume-incr", "mouth-upperlip-volume-decr"),
        ("forehead-scale-vert-incr", "forehead-scale-vert-decr"), ("head-fat-incr", "head-fat-decr"),
        ("head-scale-horiz-incr", "head-scale-horiz-decr"), ("eyebrows-trans-down", "eyebrows-trans-up"),
        (("l-cheek-bones-incr", "r-cheek-bones-incr"), ("l-cheek-bones-decr", "r-cheek-bones-decr")),
        (("l-ear-scale-incr", "r-ear-scale-incr"), ("l-ear-scale-decr", "r-ear-scale-decr"))]
HEAD_SHAPES = ("head-oval", "head-round", "head-square", "head-rectangular", "head-triangular", "head-diamond")


def log(*a):
    print("AGENTS", *a, flush=True)


def _hide(o, hidden=True):
    o.hide_render = o.hide_viewport = hidden


# ---------------------------------------------------------------- MPFB
_MPFB = {}


def mpfb():
    """MPFB services: dict(HS=HumanService, AS=AssetService, TS=TargetService) (the add-on is enabled once)."""
    if not _MPFB:
        mod = config.ext_module("mpfb")
        if mod not in bpy.context.preferences.addons:
            import addon_utils
            addon_utils.enable(mod, default_set=True)
        _MPFB.update(HS=importlib.import_module(mod + ".services.humanservice").HumanService,
                     AS=importlib.import_module(mod + ".services.assetservice").AssetService,
                     TS=importlib.import_module(mod + ".services.targetservice").TargetService)
    return _MPFB


# ---------------------------------------------------------------- shader helpers (for costume plugins)
def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def node(nt, kind, **props):
    nd = nt.nodes.new(kind)
    for k, v in props.items():
        setattr(nd, k, v)
    return nd


def sock(nd, name, kind=None, out=False):
    socks = nd.outputs if out else nd.inputs
    for s in socks:
        if s.name == name and (kind is None or s.type == kind) and s.enabled:
            return s
    for s in socks:
        if s.name == name and (kind is None or s.type == kind):
            return s
    raise KeyError(name)


def mix(nt, a, b, fac, blend="MIX"):
    """Colour mix node: inputs may be sockets or constants. Returns the result socket."""
    nd = node(nt, "ShaderNodeMix", data_type="RGBA", blend_type=blend)
    for s, val in ((sock(nd, "Factor", "VALUE"), fac), (sock(nd, "A", "RGBA"), a), (sock(nd, "B", "RGBA"), b)):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, s)
        else:
            s.default_value = val if not isinstance(val, tuple) or len(val) == 4 else (*val, 1.0)
    return sock(nd, "Result", "RGBA", out=True)


def fmath(nt, op, a, b=None, c=None, clamp=False):
    """Math node `op` on sockets or constants. Returns the output socket."""
    nd = node(nt, "ShaderNodeMath", operation=op, use_clamp=clamp)
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, bpy.types.NodeSocket):
            nt.links.new(v, nd.inputs[i])
        else:
            nd.inputs[i].default_value = v
    return nd.outputs[0]


def attr(nt, name):
    return node(nt, "ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name).outputs["Fac"]


def instance_random(nt):
    """Three independent per-instance random numbers (Object Info random is unique per collection instance)."""
    oi = node(nt, "ShaderNodeObjectInfo")
    wn = node(nt, "ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    nt.links.new(oi.outputs["Random"], wn.inputs["W"])
    sep = node(nt, "ShaderNodeSeparateColor")
    nt.links.new(wn.outputs["Color"], sep.inputs["Color"])
    return sep.outputs["Red"], sep.outputs["Green"], sep.outputs["Blue"]


def uv(nt, scale=(1, 1, 1)):
    tc = node(nt, "ShaderNodeTexCoord")
    if scale == (1, 1, 1):
        return tc.outputs["UV"]
    mp = node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def bump(nt, height, strength, distance, normal=None):
    bp = node(nt, "ShaderNodeBump")
    bp.inputs["Strength"].default_value = strength
    bp.inputs["Distance"].default_value = distance
    nt.links.new(height, bp.inputs["Height"])
    if normal is not None:
        nt.links.new(normal, bp.inputs["Normal"])
    return bp.outputs["Normal"]


def plain_material(name, rgb, rough=0.6, sss=0.0, sheen=0.0, grain=0.0):
    """A simple Principled material (reused when it exists): colour, roughness, SSS, sheen, fine noise bump."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m, nt, b = new_mat(name)
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.9, 0.45, 0.3)
        b.inputs["Subsurface Scale"].default_value = 0.01
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
    if grain:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 180.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = grain
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


# ---------------------------------------------------------------- geometry helpers (for costume plugins)
def lathe(name, prof, segs=16, mat=None):
    """Mesh of revolution around Z from [(radius, z)], capped; reused when a mesh of that name exists."""
    me = bpy.data.meshes.get(name)
    if me:
        return me
    bm = bmesh.new()
    rows = [[bm.verts.new((r * math.cos(2 * math.pi * s / segs), r * math.sin(2 * math.pi * s / segs), z)) for s in range(segs)]
            for r, z in prof]
    for a, b in zip(rows[:-1], rows[1:]):
        for s in range(segs):
            f = bm.faces.new((a[s], a[(s + 1) % segs], b[(s + 1) % segs], b[s]))
            f.smooth = True
    bm.faces.new(rows[0][::-1]).smooth = True
    bm.faces.new(rows[-1]).smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if mat:
        me.materials.append(mat)
    return me


def bone(rig, *names):
    """The first of `names` that the rig has (a Bone)."""
    for n in names:
        if n in rig.data.bones:
            return rig.data.bones[n]
    raise KeyError(names)


def bone_name(rig, name):
    """cmu_mb bone name -> this rig's name (mixamo rigs prefix 'mixamorig:')."""
    if name in rig.data.bones:
        return name
    return "mixamorig:" + name


def dominant_bones(body, rig):
    """Name of the bone that moves each vertex most (MakeHuman also has non-bone groups: body, helpers...)."""
    gname = {g.index: g.name for g in body.vertex_groups if g.name in rig.data.bones}
    out = []
    for v in body.data.vertices:
        gs = [(g.weight, gname[g.group]) for g in v.groups if g.group in gname]
        out.append(max(gs)[1] if gs else "")
    return out


def copy_weights(target_me, target_ob, body, rig, kd, gname, k=4, only=None):
    """Skin `target_ob` like the nearest body vertices (inverse-distance blend of their weights)."""
    groups = {}
    for v in target_me.vertices:
        w = {}
        for co, i, d in kd.find_n(v.co, k):
            for g in body.data.vertices[i].groups:
                n = gname.get(g.group, "")
                if n in rig.data.bones and (only is None or only(n)):
                    w[n] = w.get(n, 0.0) + g.weight / (d + 1e-3)
        tot = sum(w.values()) or 1.0
        for n, val in w.items():
            if n not in groups:
                groups[n] = target_ob.vertex_groups.get(n) or target_ob.vertex_groups.new(name=n)
            groups[n].add([v.index], val / tot, "REPLACE")


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _body_kd(body):
    kd = kdtree.KDTree(len(body.data.vertices))
    for v in body.data.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    return kd, {g.index: g.name for g in body.vertex_groups}


def _head_info(body, rig, parts):
    """Head centre, eye height and the head vertices (rest pose, armature space = object space)."""
    dom = dominant_bones(body, rig)
    hv = [body.data.vertices[i].co.copy() for i, g in enumerate(dom) if g.endswith("Head")]
    eyes = next((o for o in parts if "high-poly" in o.name or "eye" in o.name.lower() and "brow" not in o.name.lower()
                 and "lash" not in o.name.lower()), None)
    if eyes is not None and len(eyes.data.vertices):
        ez = sum(v.co.z for v in eyes.data.vertices) / len(eyes.data.vertices)
    else:
        ez = min(v.z for v in hv) + 0.62 * (max(v.z for v in hv) - min(v.z for v in hv))
    cx = sum(v.x for v in hv) / len(hv)
    cy = 0.5 * (min(v.y for v in hv) + max(v.y for v in hv))
    return dom, hv, Vector((cx, cy, ez + 0.015)), ez


def _join(target, others):
    objs = [target] + [o for o in others if o is not None]
    if len(objs) == 1:
        return target
    with bpy.context.temp_override(active_object=target, object=target, selected_objects=objs, selected_editable_objects=objs):
        bpy.ops.object.join()
    return target


# ---------------------------------------------------------------- bodies
def _hook(costume, name):
    return getattr(costume, name, None) if costume is not None else None


def _face_targets(rnd):
    picks = [(rnd.choice(HEAD_SHAPES),), ]
    weights = [rnd.uniform(0.25, 0.6)]
    for pair in rnd.sample(FACE, 7):
        side = rnd.choice(pair)
        picks.append(side if isinstance(side, tuple) else (side,))
        weights.append(rnd.uniform(0.15, 0.6))
    return list(zip(picks, weights))


def _make_human(spec, rig_type, name, seed, costume):
    """One MakeHuman person (spec macros: gender, age, muscle, weight, proportions, height, race) + face targets,
    eyes/brows/lashes, `rig_type` rig; helper geometry removed and shape keys baked.
    Returns (body mesh, rig, [face-part objects])."""
    S = mpfb()
    AS, TS, HS = S["AS"], S["TS"], S["HS"]
    rnd = random.Random(seed)
    macro = {"gender": spec.get("gender", 1.0), "age": spec["age"], "muscle": spec["muscle"], "weight": spec["weight"],
             "proportions": spec["proportions"], "height": spec["height"], "cupsize": spec.get("cupsize", 0.5),
             "firmness": spec.get("firmness", 0.5),
             "race": dict(spec.get("race") or {"asian": 0.33, "caucasian": 0.33, "african": 0.34})}
    h = HS.create_human(scale=0.1, macro_detail_dict=macro)
    for names, w in _face_targets(rnd):
        for tn in names:
            path = TS.target_full_path(tn)
            if path:
                TS.load_target(h, path, weight=w)
    rig = HS.add_builtin_rig(h, rig_type)
    parts = []
    for typ, fn in (("Eyes", "high-poly.mhclo"), ("Eyebrows", f"eyebrow{spec.get('brow', 1):03d}.mhclo"),
                    ("Eyelashes", "eyelashes01.mhclo")):
        path = AS.find_asset_absolute_path(fn, typ.lower())
        if path:
            parts.append(HS.add_mhclo_asset(path, h, asset_type=typ, subdiv_levels=0, material_type="MAKESKIN"))
    h.name, rig.name = f"agbody_{name}", f"agbody_{name}.rig"
    gi = h.vertex_groups["body"].index
    keep = {v.index for v in h.data.vertices if any(g.group == gi and g.weight > 0.5 for g in v.groups)}
    bm = bmesh.new()
    bm.from_mesh(h.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep], context="VERTS")
    bm.to_mesh(h.data)
    bm.free()
    for m in list(h.modifiers):
        if m.type == "MASK":
            h.modifiers.remove(m)
    if h.data.shape_keys:
        h.shape_key_add(name="mix", from_mix=True)
        for kb in list(h.data.shape_keys.key_blocks):
            if kb.name != "mix":
                h.shape_key_remove(kb)
        h.shape_key_remove(h.data.shape_keys.key_blocks["mix"])
    for o in parts:
        if o.data.shape_keys:
            o.shape_key_clear()
    h.data.materials.clear()
    skin = _hook(costume, "skin")
    h.data.materials.append(skin(name, spec) if skin else
                            plain_material("ag_skin", tuple(spec.get("skin", (0.42, 0.27, 0.19))), 0.5, sss=0.2, grain=0.08))
    for p in h.data.polygons:
        p.use_smooth = True
    return h, rig, parts                                      # no subdivision: hundreds of agents must fit in RAM


def build_body(spec, rig_type, name, seed, work, costume=None, join_head=True):
    """A dressed body template: body + face parts (+ the costume's head and clothes). Returns the body dict.
    join_head=False keeps the eyes, brows, lashes and the costume's head as separate objects (body["parts"],
    body["head"]): brows and lashes can then follow face units (worldkit.characters)."""
    h, rig, parts = _make_human(spec, rig_type, name, seed, costume)
    for o in [h, rig] + parts:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        work.objects.link(o)
    h.parent = rig
    for o in parts:
        o.parent = rig
    dom, hv, c, ez = _head_info(h, rig, parts)
    body = dict(rig=rig, mesh=h, parts=parts, spec=spec, name=name, seed=seed, dom=dom, hv=hv, center=c, eye_z=ez,
                actions={}, skirt=[], colliders=[], clothes=[])
    if _hook(costume, "prepare"):
        costume.prepare(body)
    body["kd"], body["gname"] = _body_kd(h)
    shell = costume.head(body) if _hook(costume, "head") else None
    head = (_join(parts[0], parts[1:] + [shell]) if parts else shell) if join_head else shell
    if head is not None and head.parent is None:
        head.parent = rig                                    # agents copy the rig's children
    if head is not None:
        head.name = f"head_{name}"
        for m in head.modifiers:
            if m.type == "ARMATURE":
                m.object = rig
    body["head"] = head
    if _hook(costume, "dress"):
        body.update(costume.dress(body) or {})
    if body["colliders"]:
        rig["ag_colliders"] = ";".join(f"{a},{b},{r:.4f}" for a, b, r in body["colliders"])   # leg capsules (checks)
    return body


# ---------------------------------------------------------------- hand props (geometry from the costume)
def _frame(origin, z, y_hint):
    z = z.normalized()
    x = y_hint.cross(z)
    if x.length < 1e-5:
        x = Vector((1, 0, 0)).cross(z)
    x.normalize()
    y = z.cross(x)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = origin
    return M


def _hand_bones(rig, side):
    """(hand, finger base, thumb) bones of a cmu_mb or MPFB mixamo rig."""
    B = rig.data.bones
    if f"{side}Hand" in B:
        return B[f"{side}Hand"], B[f"{side}FingerBase"], B[("L" if side == "Left" else "R") + "Thumb"]
    pre = f"mixamorig:{side}Hand"
    fb = next((B[n] for n in (pre + "Middle1", pre + "Index1") if n in B), B[pre])
    th = next((B[n] for n in (pre + "Thumb2", pre + "Thumb1") if n in B), fb)
    return B[pre], fb, th


def hand_frame(rig, side):
    """Rest-pose grip frame of a hand (cmu_mb or mixamo rig): palm centre, finger direction, thumb direction,
    palm normal, hand bone name."""
    hand, fb, th = _hand_bones(rig, side)
    fdir = (fb.tail_local - hand.head_local).normalized()
    tv = th.tail_local - hand.head_local
    g = (tv - fdir * tv.dot(fdir)).normalized()
    n = fdir.cross(g)
    if n.x * hand.head_local.x > 0:                           # the palm faces the thigh in the rest A-pose
        n = -n
    palm = fb.head_local + (fb.tail_local - fb.head_local) * 0.25
    return palm, fdir, g, n, hand.name


def attach(ob, rig, bone_, M_arm):
    """Bone-parent `ob` so that it sits at armature-space M_arm in the rest pose (pure math, no depsgraph)."""
    b = rig.data.bones[bone_]
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = bone_
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted() @ M_arm


def _palm_track(rig, act, frames, side):
    """Armature-space palm positions over the action frames."""
    from . import mocap
    palm, _, _, _, hb = hand_frame(rig, side)
    rel = rig.data.bones[hb].matrix_local.inverted() @ palm
    return [T[hb] @ rel for T in mocap.pose_track(rig, act, frames, [hb])]


def _curl(rig, act, side, palm_n, amount=1.25):
    """Close the fingers around a handle: rotate the finger bones (all keys) toward the palm."""
    for bn, ang in ((f"{side}FingerBase", amount * 0.55), (f"{side}HandFinger1", amount), (("L" if side == "Left" else "R") + "Thumb", 0.45)):
        b = rig.data.bones.get(bn)
        if b is None:
            continue
        R = b.matrix_local.to_3x3()
        best = max((1, -1), key=lambda s: (R @ Quaternion((1, 0, 0), s * ang).to_matrix() @ Vector((0, 1, 0))).dot(palm_n))
        qc = Quaternion((1, 0, 0), best * ang)
        fcs = [act.fcurves.find(f'pose.bones["{bn}"].rotation_quaternion', index=k) for k in range(4)]
        if all(fcs):
            n = len(fcs[0].keyframe_points)
            vals = []
            for fc in fcs:
                co = [0.0] * (2 * n)
                fc.keyframe_points.foreach_get("co", co)
                vals.append(co)
            for kk in range(n):
                q = Quaternion([vals[c][2 * kk + 1] for c in range(4)]) @ qc
                for c in range(4):
                    vals[c][2 * kk + 1] = q[c]
            for c, fc in enumerate(fcs):
                fc.keyframe_points.foreach_set("co", vals[c])
                fc.update()
        else:
            pb = rig.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = pb.rotation_quaternion @ qc


def _new_obj(name, me, col):
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


def _target(name, rig, col, loc):
    e = bpy.data.objects.new(name, None)
    col.objects.link(e)
    e.parent = rig
    e.location = loc
    e.empty_display_size = 0.05
    return e


def _bone_parent(ob, rig, bone_, basis):
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = bone_
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = basis


def _grip_of(costume, kind, me, length=None):
    """(z0, z1, radius) of the part of a prop a hand holds: the costume's prop_grip(kind, length) hook, else the
    mesh's whole Z extent and its widest radius."""
    g = None
    if hasattr(costume, "prop_grip"):
        try:
            g = costume.prop_grip(kind, length)
        except (KeyError, TypeError):
            g = None
    if g is None and me is not None and len(me.vertices):
        zs = [v.co.z for v in me.vertices]
        g = (min(zs), max(zs), max(math.hypot(v.co.x, v.co.y) for v in me.vertices))
    return g


def hand_tag(ob, rig, side, grip):
    """Tag a hand-held prop for worldkit.peopleqa (hand_prop_detached): the hand ("Left" / "Right"), its bone, the
    palm in that bone's rest space, and the grip segment (prop-local z0..z1 along Z, radius) the palm must stay on."""
    palm, _f, _g, _n, hb = hand_frame(rig, side)
    ob["wk_hand_prop"] = side
    ob["wk_hand_bone"] = hb
    ob["wk_palm"] = list(rig.data.bones[hb].matrix_local.inverted() @ palm)
    if grip is not None:
        z0, z1, r = grip
        ob["wk_grip"] = [float(z0), float(z1), float(r)]
    return ob


def _prop_work(p, rig, col, act, frames, geo, costume):
    """A tool held in the hand whose tip tracks a work point under the hand (chisel on stone)."""
    palm, fdir, g, n, hb = hand_frame(rig, p.get("hand", "Left"))
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    attach(ob, rig, hb, _frame(palm + n * 0.02, -g, fdir))
    hand_tag(ob, rig, p.get("hand", "Left"), _grip_of(costume, p["mesh"], ob.data))
    if "work_at" not in geo:
        pts = _palm_track(rig, act, frames, p.get("hand", "Left"))
        m = sum(pts, Vector()) / len(pts)
        geo["work_at"] = m + Vector(p.get("at", (0.0, -0.07, -0.32)))            # the work under the hand (rig faces -Y)
        geo["work_tip"] = m + (geo["work_at"] - m).normalized() * p.get("tip", 0.155)
        geo["work_hand"] = p.get("hand", "Left")
    col[f"{p.get('key', p['mesh'])}_tip"] = tuple(geo["work_tip"])
    tc = ob.constraints.new("DAMPED_TRACK")
    tc.target = _target(f"{rig.name}_work", rig, col, geo["work_at"])
    tc.track_axis = "TRACK_NEGATIVE_Z"
    return ob


def _strike(rig, act, frames, geo, hand, other, reach=0.25, top=0.075):
    """Mallet placement in `hand`: at the frame where the hand comes closest to the work tool's struck end
    (held in `other`), the mallet points from the palm to that end and its striking face lands on it. Returns
    the bone-relative matrix_basis (constant: the mallet then follows the wrist like a held tool)."""
    from . import mocap
    pr, _, _, _, hr = hand_frame(rig, hand)
    pl, _, _, nl, hl = hand_frame(rig, other)
    br, bl = rig.data.bones[hr], rig.data.bones[hl]
    rr, rl = br.matrix_local.inverted() @ pr, bl.matrix_local.inverted() @ (pl + nl * 0.02)
    track = mocap.pose_track(rig, act, frames, [hr, hl])
    best = None
    for T in track:
        P, G = T[hr] @ rr, T[hl] @ rl
        end = G - (geo["work_at"] - G).normalized() * top                     # the struck end of the tool
        d = (end - P).length
        if best is None or d < best[0]:
            best = (d, T, P, end)
    d, T, P, end = best
    axis = (end - P).normalized()
    off = max(-0.07, min(0.075, d - reach))                                   # grip along the handle: the end face hits
    M = _frame(P + axis * off, axis, T[hr].to_3x3() @ Vector((0, 1, 0)))
    geo["strike_gap"] = max(0.0, d - reach - off)
    return (T[hr] @ Matrix.Translation((0, br.length, 0))).inverted() @ M


def _prop_strike(p, rig, col, act, frames, geo, costume):
    """A mallet striking the top of the other hand's work tool (needs a "work" prop listed before it)."""
    hand = p.get("hand", "Right")
    palm, fdir, g, n, hb = hand_frame(rig, hand)
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    if "strike_basis" not in geo:
        geo["strike_basis"] = _strike(rig, act, frames, geo, hand, geo.get("work_hand", "Left"))
    _bone_parent(ob, rig, hb, geo["strike_basis"])
    hand_tag(ob, rig, hand, _grip_of(costume, p["mesh"], ob.data))
    col["strike_gap"] = geo["strike_gap"]
    return ob


def _prop_lever(p, rig, col, act, frames, geo, costume):
    """A pole held in the hand, resting on a fulcrum ahead, its tip near the ground (prying a block)."""
    hand = p.get("hand", "Right")
    palm, fdir, g, n, hb = hand_frame(rig, hand)
    if "fulcrum" not in geo:
        pts = _palm_track(rig, act, frames, hand)
        m = sum(pts, Vector()) / len(pts)
        ahead, up, clear = p.get("fulcrum", (1.05, 0.25, 0.03))
        F = Vector((m.x * 0.5, m.y - ahead, up))                              # fulcrum ahead (rig faces -Y)
        d = F - m
        reach = (m.z - clear) / max(0.05, m.z - F.z) * d.length                # the tip ends `clear` off the ground
        geo.update(fulcrum=F, lever_len=reach, tip=m + d.normalized() * reach)
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"], geo["lever_len"]), col)
    attach(ob, rig, hb, _frame(palm + n * 0.022, g, fdir))
    hand_tag(ob, rig, hand, _grip_of(costume, p["mesh"], ob.data, geo["lever_len"]))
    tc = ob.constraints.new("DAMPED_TRACK")
    tc.target = _target(f"{rig.name}_fulcrum", rig, col, geo["fulcrum"])
    tc.track_axis = "TRACK_NEGATIVE_Z"
    fm = p.get("fulcrum_mesh", "fulcrum")                                      # the block the pole rests on
    if fm:
        try:
            me = costume.prop_mesh(fm, geo["fulcrum"].z - 0.035)
        except KeyError:
            me = None
        if me is not None:
            fo = _new_obj(f"{rig.name}_{fm}", me, col)
            fo.parent = rig
            fo.location = (geo["fulcrum"].x, geo["fulcrum"].y, 0.0)
    col[f"{p.get('key', p['mesh'])}_tip"] = tuple(geo["tip"])
    return ob


def _prop_pen(p, rig, col, act, frames, geo, costume):
    """A brush or pen held between the fingers, tip forward."""
    palm, fdir, g, n, hb = hand_frame(rig, p.get("hand", "Right"))
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    attach(ob, rig, hb, _frame(palm + n * 0.016 + g * 0.012, (fdir + n * 0.45).normalized(), g))
    hand_tag(ob, rig, p.get("hand", "Right"), _grip_of(costume, p["mesh"], ob.data))
    return ob


def _upright(ob, rig):
    cr = ob.constraints.new("COPY_ROTATION")                            # stays upright whatever the wrist does
    cr.target = rig


def _prop_staff(p, rig, col, act, frames, geo, costume):
    """A staff planted on the ground beside the hand that holds it (worldkit.garments.staff_plan): its foot fixed
    under the mean palm, its axis aimed at the palm on every frame (DAMPED_TRACK on a grip target bone-parented to
    the hand), so the hand always holds it and slides along it; never a pole carried by the wrist, swung through
    the forearm or left beside an open hand (preview audit DEFG-15). hand: "Left" / "Right" / "auto" (the calmer
    hand); a listed hand that gestures (staff lean > garments.STAFF_LEAN) hands the staff to the calmer other hand,
    whose fingers then close on it."""
    from . import garments as GM
    if "staff" not in geo:
        want = p.get("hand", "Left")
        plans = {}
        for side in ("Left", "Right"):
            pts = _palm_track(rig, act, frames, side)
            plans[side] = GM.staff_plan([tuple(q) for q in pts], side=1.0 if hand_frame(rig, side)[0].x > 0 else -1.0,
                                        top=p.get("top", GM.STAFF_TOP))
        hand = GM.staff_hand({k: v["lean"] for k, v in plans.items()}, want)
        if hand != want:
            _curl(rig, act, hand, hand_frame(rig, hand)[3], p.get("grip_amount", 1.1))
            log(f"{rig.name}: staff moved to the {hand} hand (the {want} hand gestures: lean "
                f"{plans.get(want, {}).get('lean', 0):.0f} deg)")
        geo["staff"] = (hand, plans[hand])
    hand, plan = geo["staff"]
    palm, fdir, g, n, hb = hand_frame(rig, hand)
    below = max(0.3, plan["length"] - 0.755)                       # the costume's staff: -below .. its 0.755 m top
    me = costume.prop_mesh(p["mesh"], below)
    grip = _target(f"{rig.name}_staff_grip", rig, col, Vector())
    attach(grip, rig, hb, Matrix.Translation(palm + n * 0.018))
    foot = _target(f"{rig.name}_staff_foot", rig, col, Vector(plan["foot"]))
    tc = foot.constraints.new("DAMPED_TRACK")
    tc.target = grip
    tc.track_axis = "TRACK_Z"
    ob = _new_obj(f"{rig.name}_{p['mesh']}", me, col)
    ob.parent = foot
    ob.location = (0.0, 0.0, below)
    hand_tag(ob, rig, hand, _grip_of(costume, p["mesh"], me, below))
    col["staff_lean"] = round(plan["lean"], 1)
    return ob


def _prop_upright(p, rig, col, act, frames, geo, costume):
    """A container held by its rim, kept level (paint pot)."""
    palm, fdir, g, n, hb = hand_frame(rig, p.get("hand", "Left"))
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    attach(ob, rig, hb, Matrix.Translation(palm + n * 0.03 + Vector((0, 0, -0.01))))
    _upright(ob, rig)
    hand_tag(ob, rig, p.get("hand", "Left"), _grip_of(costume, p["mesh"], ob.data))
    return ob


def _prop_shoulder(p, rig, col, act, frames, geo, costume):
    """A load on the right shoulder (pair with the "shoulder" aim recipe)."""
    sp = bone_name(rig, "Spine1")
    sh = rig.data.bones[bone_name(rig, "RightArm")].head_local
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    attach(ob, rig, sp, Matrix.Translation(Vector((sh.x * 0.72, sh.y + 0.01, sh.z + 0.12))) @ Matrix.Rotation(0.25, 4, "Y"))
    return ob


def _prop_head(p, rig, col, act, frames, geo, costume):
    """A load balanced on the head (jar)."""
    hd = rig.data.bones[bone_name(rig, "Head")]
    ob = _new_obj(f"{rig.name}_{p['mesh']}", costume.prop_mesh(p["mesh"]), col)
    attach(ob, rig, hd.name, Matrix.Translation(hd.head_local + (hd.tail_local - hd.head_local) * 1.05 + Vector((0, 0, 0.05))))
    return ob


PROP_MODES = {"work": _prop_work, "strike": _prop_strike, "lever": _prop_lever, "pen": _prop_pen, "staff": _prop_staff,
              "upright": _prop_upright, "shoulder": _prop_shoulder, "head": _prop_head}


def add_props(role, rig, col, act, frames, geo, costume):
    """Hand props of `role` (its "props" list, in order) on agent `rig`. `geo`: per (role, body) cache."""
    if costume is None or not hasattr(costume, "prop_mesh"):
        return []
    return [PROP_MODES[p["mode"]](p, rig, col, act, frames, geo, costume) for p in role.get("props", ())]


# ---------------------------------------------------------------- hands on ropes
def rig_of(col):
    """The armature of an agent collection."""
    return next(o for o in col.all_objects if o.type == "ARMATURE")


def grip_local(rig, side, depth=0.02):
    """(hand bone, grip point in that bone's rest space): the middle of a closed fist, where a rope or a
    handle runs (palm centre pushed `depth` m off the palm)."""
    palm, fdir, g, n, hb = hand_frame(rig, side)
    return hb, rig.data.bones[hb].matrix_local.inverted() @ (palm + n * depth)


def _strip(rig):
    tr = rig.animation_data.nla_tracks if rig.animation_data else []
    return next((st for t in tr for st in t.strips if st.blend_type == "REPLACE"), None) if tr else None


_GRIPS = {}


def grips(col, step=2):
    """{"Left"|"Right": mean grip position over the agent's cycle} in agent space (the instance's local space,
    rig at the origin): where its hands hold a rope on average. Measured from the baked action, cached."""
    if col.name in _GRIPS:
        return _GRIPS[col.name]
    from . import mocap
    rig = rig_of(col)
    st = _strip(rig)
    out = {}
    for side in ("Left", "Right"):
        hb, off = grip_local(rig, side)
        if st is None:
            out[side] = rig.data.bones[hb].matrix_local @ off
            continue
        fr = list(range(int(st.action_frame_start), int(st.action_frame_end), step))
        pts = [T[hb] @ off for T in mocap.pose_track(rig, st.action, fr, [hb])]
        out[side] = sum(pts, Vector()) / len(pts)
    _GRIPS[col.name] = out
    return out


def hand_anchor(inst, side, name=None):
    """An empty that follows `inst`'s `side` hand (an agent instance; rig pose copied through a constraint, so
    nothing is simulated). Returns (empty, grip offset in its space): hook ropes or tools to it."""
    rig = rig_of(inst.instance_collection)
    hb, off = grip_local(rig, side)
    e = bpy.data.objects.new(name or f"{inst.name}_{side[0].lower()}hand", None)
    for c in inst.users_collection:
        c.objects.link(e)
    e.parent = inst
    e.empty_display_size = 0.03
    c = e.constraints.new("COPY_TRANSFORMS")
    c.target, c.subtarget = rig, hb
    c.target_space, c.owner_space = "POSE", "LOCAL"
    twin = bpy.data.objects.get(inst.get("idle_twin", "") or "")
    if twin is not None and twin.instance_collection is not None:   # person(idle=...): the hand of whoever shows
        trig = rig_of(twin.instance_collection)
        if trig is not None and hb in trig.pose.bones:
            c2 = e.constraints.new("COPY_TRANSFORMS")
            c2.name = "idle_twin"
            c2.target, c2.subtarget = trig, hb
            c2.target_space, c2.owner_space = "POSE", "LOCAL"
            f0, f1 = inst["idle_frames"]
            for f, v in ((f0 - 1, 1.0), (f0, 0.0), (f1, 0.0), (f1 + 1, 1.0)):
                c2.influence = v
                c2.keyframe_insert("influence", frame=f)
            for fc in e.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
    return e, off


_PENDING = []                                            # (point in the instance parent's space, instance, side)


def rope_points(inst, along=None, sides=("Left", "Right"), body_pass=0.32):
    """Where `inst`'s hands hold a rope (its mean grips, in the space of the instance's parent), ordered along
    `along` (the rope's running direction). The hand points are remembered: build the rope through them, then
    hook_rope(rope) ties each to its hand. body_pass: also return a point beside the body, on the side of the
    hands, at least `body_pass` m out (and no closer than the hands), at their height, so a rope running on to the
    next hauler passes along the hip instead of through the torso (None: hands only)."""
    M = Matrix.LocRotScale(inst.location, inst.rotation_euler.to_quaternion(), inst.scale)
    g = grips(inst.instance_collection)
    pts = [(M @ g[s], s) for s in sides]
    for p, s in pts:
        _PENDING.append((p.copy(), inst, s))
    out = [p for p, _ in pts]
    if body_pass:
        gx = sum(g[s].x for s in sides) / len(sides)
        gz = sum(g[s].z for s in sides) / len(sides)
        out.append(M @ Vector((math.copysign(max(body_pass, abs(gx)), gx if abs(gx) > 1e-4 else 1.0), 0.0, gz)))
    if along is not None:
        a = Vector(along)
        out.sort(key=lambda p: p.dot(a))
    return out


def sag(points, depth=0.05, min_span=0.5):
    """Rope points with a sagging midpoint added on every span longer than `min_span` m (depth m per metre of
    span, at most 0.12 m): a rope between two people hangs a little instead of running ruler-straight. The
    original points are kept as they are (hand points stay hookable by hook_rope)."""
    pts = [Vector(p) for p in points]
    out = pts[:1]
    for a, b in zip(pts[:-1], pts[1:]):
        L = (b - a).length
        if L > min_span:
            out.append((a + b) / 2 - Vector((0.0, 0.0, min(0.12, depth * L))))
        out.append(b)
    return out


def hook_rope(rope, tol=1e-4):
    """Hook every point of curve or mesh `rope` that lies on a pending hand point (rope_points) to that hand:
    the rope then runs through the hands as they move. Returns the number of hooked points."""
    if rope.type == "CURVE":
        cos = [Vector(p.co[:3]) for sp in rope.data.splines for p in (sp.points if sp.type != "BEZIER" else sp.bezier_points)]
    else:
        cos = [v.co.copy() for v in rope.data.vertices]
    Mi = rope.matrix_parent_inverse.inverted() if rope.parent is not None else Matrix.Identity(4)
    n = 0
    left = []
    for p, inst, side in _PENDING:
        q = Mi @ p                                       # the points were given in the parent's space
        i = min(range(len(cos)), key=lambda k: (cos[k] - q).length) if cos else None
        if i is None or (cos[i] - q).length > tol:
            left.append((p, inst, side))
            continue
        e, off = hand_anchor(inst, side, f"{rope.name}_h{i}")
        hk = rope.modifiers.new(f"hook{i}", "HOOK")
        hk.object = e
        hk.falloff_type = "NONE"
        hk.vertex_indices_set([i])
        hk.matrix_inverse = Matrix.Translation(Vector(off) - cos[i])    # the point lands on the grip, any frame
        n += 1
    _PENDING[:] = left
    return n


def slide_stats(col, travel=None, lift=0.02, scale=1.0):
    """Foot slide of an agent (m per planted step): feet are planted while within `lift` of their lowest
    point; the slide is how far a planted foot moves over the ground in that time. travel: the instance's
    ground speed in m per scene frame along its facing (default: the agent's walk speed, 0 for the others).
    Returns {"max", "mean", "steps"}."""
    from . import mocap
    rig = rig_of(col)
    st = _strip(rig)
    if st is None:
        return {"max": 0.0, "mean": 0.0, "steps": 0}
    # ground travel per action frame in rig units (an instance scaled by `scale` moving at walk_speed * scale
    # covers walk_speed rig units per scene frame)
    v = col.get("walk_speed", 0.0) * st.scale if travel is None else travel * st.scale / scale
    a0, a1 = int(st.action_frame_start), int(st.action_frame_end)
    fr = list(range(a0, a1))
    slides = []
    for side in ("Left", "Right"):
        bones = [b for b in (bone_name(rig, side + "Foot"), bone_name(rig, side + "ToeBase")) if b in rig.data.bones]
        track = mocap.pose_track(rig, st.action, fr, bones)
        pts = []
        for i, T in enumerate(track):
            low = min((T[b].translation for b in bones), key=lambda x: x.z)
            pts.append(Vector((low.x, low.y - v * i, low.z)))           # the rig faces -Y and moves that way
        zmin = min(p.z for p in pts)
        planted = [p.z <= zmin + lift for p in pts]
        n = len(pts)
        if all(planted):                                                 # never lifts: one long "step"
            runs = [list(range(n))]
        else:
            k0 = planted.index(False)
            runs, cur = [], []
            for j in range(k0, k0 + n):
                if planted[j % n]:
                    cur.append(j)
                elif cur:
                    runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
        for r in runs:
            P = []
            for j in r:                                                  # unwrap the cycle: keep travelling
                p = pts[j % n]
                P.append(Vector((p.x, p.y - v * n * (j // n), 0.0)))
            slides.append(max((q - P[0]).length for q in P))
    return {"max": max(slides, default=0.0), "mean": sum(slides) / max(1, len(slides)), "steps": len(slides)}


# ---------------------------------------------------------------- motions
def _shoulder_dirs(clip):
    """Right arm holding a load on top of the right shoulder: upper arm forward-out, forearm back up to the load."""
    lens = clip["lengths"]
    k = sum(lens[n] for n in ("LeftUpLeg", "LeftLeg", "LeftFoot")) / 0.93            # source units per metre
    up = Vector((0.55, -0.55, 0.12)).normalized()                                     # (forward, left, up)
    E = up * lens["RightArm"]
    T = Vector((0.03, 0.06, 0.2)) * k
    fore = (T - E).normalized()
    return {"RightArm": tuple(up), "RightForeArm": tuple(fore), "RightHand": tuple(fore)}


AIM = {"shoulder": _shoulder_dirs}                       # named aim presets: clip -> {bone: (fwd, left, up)}


def _bvh(cid, dirs):
    if cid.endswith(".bvh") and os.path.exists(cid):
        return cid
    for d in dirs:
        p = os.path.join(d, f"{cid}.bvh")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"CMU clip {cid} not found in {dirs}")


def motion(recipe, dirs, cache):
    """Clip for a recipe (see the module doc), CMU clips searched in `dirs`, sampled clips pickled in `cache`."""
    from . import mocap
    if isinstance(recipe, str):
        return mocap.load_clip(_bvh(recipe, dirs), cache_dir=cache)
    op = recipe[0]
    if op == "trim":
        return mocap.trim(motion(recipe[1], dirs, cache), recipe[2], recipe[3])
    if op == "layer":        # (base, base frame, over, bones[, mode]): e.g. kneeling legs under a working torso
        base = motion(recipe[1], dirs, cache)
        over = motion(recipe[3], dirs, cache)
        bones = list(recipe[4]) if len(recipe) > 4 else ["LowerBack"]
        mode = recipe[5] if len(recipe) > 5 else "world"
        return mocap.layer(base, over, bones, base_frame=recipe[2], mode=mode, name=f"{base['name']}@{recipe[2]}+{over['name']}")
    if op == "capture":      # (name,): a recorded motion (worldkit.library motion/<name> or $WORLDKIT_MOTIONS/<name>)
        from .characters import load_motion
        clip = load_motion(_capture_dir(recipe[1]))
        clip["name"] = f"capture:{recipe[1]}"
        return clip
    if op == "aim":          # (clip, dirs | preset | callable[, ref])
        clip = motion(recipe[1], dirs, cache)
        d = recipe[2]
        label = d if isinstance(d, str) else "aim"
        d = AIM[d](clip) if isinstance(d, str) else d(clip) if callable(d) else d
        return mocap.aim(clip, d, ref=recipe[3] if len(recipe) > 3 else "Spine1", name=f"{clip['name']}+{label}")
    raise ValueError(recipe)


def _nla(rig, action, L, phase, scale, f0, frames):
    """Loop frames [f0, f0+L) of `action` over the whole film, shifted by `phase` frames, played at 1/scale."""
    rig.animation_data_create()
    rig.animation_data.action = None
    trk = rig.animation_data.nla_tracks.new()
    span = L * scale
    st = trk.strips.new(action.name, int(-span - phase), action)
    st.action_frame_start, st.action_frame_end = f0, f0 + L
    st.scale = scale
    st.repeat = (frames + 2 * span + phase) / span
    if hasattr(st, "action_slot") and action.slots and st.action_slot is None:
        st.action_slot = action.slots[0]


def _unhide(rig):
    for o in [rig] + list(rig.children):
        o.hide_render = o.hide_viewport = False


# ---------------------------------------------------------------- Mixamo (FBX passed in, retargeted)
_FBX = {}


def _depth(b):
    n = 0
    while b.parent:
        b, n = b.parent, n + 1
    return n


def fbx_source(path):
    """Import a Mixamo FBX once; returns (armature, action, frame range)."""
    if path in _FBX:
        return _FBX[path]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in new if o.type == "ARMATURE")
    for o in new:
        if o is not arm:
            bpy.data.objects.remove(o)                              # the Mixamo character mesh is not used
    act = arm.animation_data.action
    _hide(arm, False)
    _FBX[path] = (arm, act, (int(act.frame_range[0]), int(act.frame_range[1])))
    return _FBX[path]


def retarget_fbx(tgt, path, frames):
    """Bake the Mixamo FBX motion onto MPFB "mixamo" rig `tgt` (world-space retarget, robust to bone roll and to
    the T-pose / A-pose difference): keys 0..len(frames)-1 from source `frames`. Returns the new action; the rig
    is left hidden (as the library build expects)."""
    src, act, _ = fbx_source(path)
    sc = bpy.context.scene
    _hide(tgt, False)
    bones = [b for b in sorted(tgt.data.bones, key=_depth) if b.name in src.data.bones]
    Ws = src.matrix_world
    Wt = tgt.matrix_world
    s_rest = {b.name: (Ws @ src.data.bones[b.name].matrix_local).to_quaternion() for b in bones}
    t_rest = {b.name: (Wt @ b.matrix_local).to_quaternion() for b in bones}
    t_fit = {}
    for b in bones:
        sd = (Ws.to_3x3() @ (src.data.bones[b.name].tail_local - src.data.bones[b.name].head_local)).normalized()
        td = (t_rest[b.name].to_matrix().col[1]).normalized()
        t_fit[b.name] = td.rotation_difference(sd) @ t_rest[b.name]

    def leg(arm, w):
        return ((w @ arm.data.bones["mixamorig:LeftUpLeg"].head_local) - (w @ arm.data.bones["mixamorig:LeftFoot"].head_local)).length
    k = leg(tgt, Wt) / leg(src, Ws)
    hips_rest_s = Ws @ src.data.bones["mixamorig:Hips"].head_local
    hips_rest_t = Wt @ tgt.data.bones["mixamorig:Hips"].head_local
    new_act = bpy.data.actions.new(f"{tgt.name}_{os.path.splitext(os.path.basename(path))[0]}")
    tgt.animation_data_create()
    tgt.animation_data.action = new_act
    src.animation_data.action = act
    for i, f in enumerate(frames):
        sc.frame_set(f)
        final = {}
        for b in bones:
            pb_s = src.pose.bones[b.name]
            s_pose = (Ws @ pb_s.matrix).to_quaternion()
            q_world = s_pose @ s_rest[b.name].inverted() @ t_fit[b.name]
            q_arm = Wt.to_quaternion().inverted() @ q_world
            if b.name == "mixamorig:Hips":
                hs = Ws @ pb_s.head
                loc_w = hips_rest_t + (hs - hips_rest_s) * k
                loc_arm = Wt.inverted() @ loc_w
            else:
                Mp = final[b.parent.name]
                loc_arm = (Mp @ (b.parent.matrix_local.inverted() @ b.matrix_local)).translation
            M = Matrix.LocRotScale(loc_arm, q_arm, None)
            final[b.name] = M
            base = (final[b.parent.name] @ (b.parent.matrix_local.inverted() @ b.matrix_local)) if b.parent else b.matrix_local
            pb = tgt.pose.bones[b.name]
            pb.rotation_mode = "QUATERNION"
            pb.matrix_basis = base.inverted() @ M
            pb.keyframe_insert("rotation_quaternion", frame=i)
            if b.parent is None:
                pb.keyframe_insert("location", frame=i)
    tgt.animation_data.action = None
    _hide(tgt)
    return new_act


# ---------------------------------------------------------------- the library
def _resolve_costume(costume):
    if isinstance(costume, str):
        return importlib.import_module(costume)
    return costume


def _group(sel, groups, n):
    if sel is None:
        return list(range(n))
    if isinstance(sel, str):
        return list(groups[sel])
    return list(sel)


def _bake(costume, body, rig, act, frames, walker):
    fn = _hook(costume, "bake")
    return fn(body, rig, act, frames, walker) if fn and body.get("skirt") else None


def find_fbx(dirs, terms):
    """First FBX in `dirs` whose file name holds every word of one of `terms` (tried in order, case and
    punctuation ignored, "hammer" matches "Hammering"), or None. Lets a roles table name Mixamo clips by what
    they show, whatever the exact downloaded names are."""
    import re
    files = sorted(os.path.join(d, f) for d in dirs if d and os.path.isdir(d) for f in os.listdir(d)
                   if f.lower().endswith(".fbx"))
    words = {f: set(re.split(r"[^a-z0-9]+", os.path.splitext(os.path.basename(f))[0].lower())) - {""} for f in files}
    for term in terms:
        want = [w for w in re.split(r"[^a-z0-9]+", term.lower()) if w]
        for f in files:
            if all(any(x.startswith(w) or w.startswith(x) and len(x) > 3 for x in words[f]) for w in want):
                return f
    return None


def _look_action(rig, yaw):
    """A two-key action turning the neck and head `yaw` degrees (positive: to the character's left), to be
    layered over any clip (NLA combine)."""
    names = [n for n in (bone_name(rig, "Neck"), bone_name(rig, "Neck1"), bone_name(rig, "Head")) if n in rig.data.bones]
    share = {1: (1.0,), 2: (0.4, 0.6), 3: (0.25, 0.3, 0.45)}[len(names)]
    key = f"ag_look_{'mx' if names[0].startswith('mixamorig') else 'cmu'}_{yaw:+d}"
    act = bpy.data.actions.get(key)
    if act is not None:
        return act
    from . import mocap
    act = bpy.data.actions.new(key)
    for n, w in zip(names, share):
        q = Quaternion((0, 1, 0), math.radians(yaw * w))               # bone Y runs up the neck: a twist = a turn
        for idx in range(4):
            fc = mocap._fcurve(act, f'pose.bones["{n}"].rotation_quaternion', idx, n)
            fc.keyframe_points.add(2)
            fc.keyframe_points.foreach_set("co", [1, q[idx], 2, q[idx]])
            fc.update()
    return act


def _look_track(rig, yaw, frames):
    act = _look_action(rig, yaw)
    trk = rig.animation_data.nla_tracks.new()
    st = trk.strips.new(act.name, -10, act)
    st.blend_type = "COMBINE"
    st.extrapolation = "HOLD"
    st.scale = (frames + 20) / max(1.0, act.frame_range[1] - act.frame_range[0])
    if hasattr(st, "action_slot") and act.slots and st.action_slot is None:
        st.action_slot = act.slots[0]


def _tag(col, kind, body, spec, walker_v=None, role=None, sig=None):
    col["kind"], col["body"] = kind, body
    if spec and spec.get("head"):
        col["head"] = spec["head"]
    if walker_v is not None:
        col["walk_speed"] = walker_v
    if sig:
        col["sig"] = sig                                 # look signature (costume.signature): no look-alike neighbours
    if role and (role.get("gesture") or role.get("overhead")):
        col["gesture"] = 1                               # arms overhead is this role's job (cheer, maul): peopleqa
    if role and (role.get("rope") or ("fbx" in role and not role.get("same_bodies"))):
        col["rope"] = 1                                  # its hands hold a rope (peopleqa)


def _signature(costume, spec, seed):
    fn = _hook(costume, "signature")
    try:
        return fn(spec, seed) if fn else (spec or {}).get("head")
    except Exception:                                    # noqa: BLE001
        return (spec or {}).get("head")


SEAM_RATIO_MAX = 3.0     # a loop's seam step may be at most this many times the bone's usual (p95) step


def _worst_seam(kind, seams):
    """The worst loop seam of a role's bodies (mocap.loop_seam); logged as a warning above SEAM_RATIO_MAX."""
    if not seams:
        return None
    w = max(seams, key=lambda x: x["ratio"])
    if w["ratio"] > SEAM_RATIO_MAX:
        log(f"WARNING {kind}: loop seam {w['worst'][0]} steps {w['worst'][1]} deg (usual {w['worst'][2]}), "
            f"x{w['ratio']}: a visible pop every lap")
    return w


def build(roles, bodies, costume=None, groups=None, rope_bodies=None, frames=2300, seed=2560, body_seed=900,
          rope_seed=330, clips=None, mocap_cache=None, fps=30, cast=None, mixamo=None):
    """Build the library (see load_or_build): {role: [collection]} (look variants under "<role>#look").
    The collections are not linked to the scene."""
    from . import mocap
    from .crowd import _copy_character
    costume = _resolve_costume(costume)
    groups = groups or {}
    cast = cast or {}
    clips = [d for d in (clips or [config.CMU]) if d and os.path.isdir(d)]
    cache = mocap_cache or config.MOCAP_CACHE
    t0 = time.time()
    sc = bpy.context.scene
    sc.render.fps = fps
    work = bpy.data.collections.new("agent_templates")
    sc.collection.children.link(work)
    lib = {}
    # Mixamo hero roles: a role naming clips by search terms plays the first matching FBX (on Mixamo-rigged
    # copies of the same bodies), or its CMU recipe when none was downloaded
    roles = {k: dict(r) for k, r in roles.items()}
    for kind, role in roles.items():                     # captured motions first (the user's own recordings)
        cap = next((n for n in role.get("capture", ()) if _capture_dir(n)), None)
        if cap:
            role["clip"] = ("capture", cap)
            role.pop("mixamo", None)
            log(f"{kind}: captured motion {cap}")
        elif role.get("capture"):
            log(f"{kind}: no capture {role['capture']} yet")
    for kind, role in roles.items():
        if role.get("mixamo") and "fbx" not in role:
            path = find_fbx(mixamo or [], role["mixamo"])
            if path:
                role.update(fbx=path, same_bodies=True)
                log(f"{kind}: Mixamo {os.path.basename(path)}")
            elif "clip" not in role:
                raise FileNotFoundError(f"{kind}: no FBX matches {role['mixamo']} and no CMU fallback")
            else:
                log(f"{kind}: no FBX for {role['mixamo']}, CMU {role['clip']}")

    def members(kind, role, n):
        out = _group(role.get("bodies"), groups, n)
        for c in cast.values():                          # pinned identities get every role they play
            if kind in c.get("roles", ()) and c.get("body") is not None and c["body"] not in out:
                out.append(c["body"])
        return out

    cmu = {k: r for k, r in roles.items() if "fbx" not in r}
    faces = {c.get("body") for c in cast.values() if c.get("face")}      # faces need brows/lashes apart
    built = [build_body(s, "cmu_mb", f"b{i}", body_seed + i, work, costume, join_head=i not in faces)
             for i, s in enumerate(bodies)] if cmu else []
    for i, bd in enumerate(built):
        bd["sig"] = _signature(costume, bodies[i], body_seed + i)
    log(f"{len(built)} cmu bodies in {time.time() - t0:.0f} s")
    for kind, role in cmu.items():
        tk = time.time()
        rnd = random.Random(f"{seed}:{kind}")                 # one stream per role: adding roles shifts nothing
        clip = motion(role["clip"], clips, cache)
        if not (role.get("gesture") or role.get("overhead")) and role.get("calm", True):
            clip = mocap.calm(clip)                             # working roles never wave: the longest calm span
        c0, c1 = mocap.find_cycle(clip)
        L = max(2, c1 - c0)
        walker = role.get("walker", False)
        lock = walker and role.get("foot_lock", True)
        phases = role.get("phases", 3)
        lib[kind] = []
        swing, depth, seams = [], [], []
        for b in members(kind, role, len(built)):
            body = built[b]
            col0 = bpy.data.collections.new(f"{PREFIX}{kind}_{b}_0")
            rig0 = _copy_character(body["rig"], col0, f"{PREFIX}{kind}_{b}_0")
            act = mocap.apply_clip(rig0, clip, frame_start=1, speed=1.0, loop_to=1 + L,
                                   root_motion="residual" if lock else False)
            act.name = f"ag_{kind}_{b}"
            fr = list(range(1, 1 + L))
            for side in role.get("grip", ()):
                _curl(rig0, act, side, hand_frame(rig0, side)[3], role.get("grip_amount", 1.25))
            v = 0.0
            if lock:                                            # travel derived from the rig's own planted feet
                pr = mocap.plant_root(rig0, act, fr)
                v = pr["speed"]
                if abs(pr.get("heading_fixed", pr["heading"])) > 1.0:
                    log(f"{kind} b{b}: feet travel {pr.get('heading_fixed', pr['heading']):.1f} deg off the facing")
            elif walker:
                C = mocap._calibrate(rig0, clip)
                h0 = (C["F"] @ clip["frames"][c0]["Hips"]).translation
                h1 = (C["F"] @ clip["frames"][c1]["Hips"]).translation
                v = Vector((h1.x - h0.x, h1.y - h0.y)).length * C["scale"] / L        # m per frame
            st = _bake(costume, body, rig0, act, fr, walker)
            if st:
                swing.append(st["max_swing"])
                depth.append(st["max_depth"])
            seams.append(mocap.loop_seam(rig0, act, 1, L))
            mocap.prune_constant(rig0, act)
            rig0.animation_data.action = None
            rigs = [(rig0, col0)]
            for ph in range(1, phases):
                col = bpy.data.collections.new(f"{PREFIX}{kind}_{b}_{ph}")
                rigs.append((_copy_character(rig0, col, f"{PREFIX}{kind}_{b}_{ph}"), col))
            geo = {}
            timing = []
            for ph, (rig, col) in enumerate(rigs):
                scale = rnd.uniform(*role.get("speed", (0.93, 1.07)))
                off = role.get("offsets")
                phase = (off[0] + ph * off[1] + b * off[2]) if off else int((ph + rnd.random() * 0.8) * L / phases)
                timing.append((phase, scale))
                _nla(rig, act, L, phase, scale, 1, frames)
                add_props(role, rig, col, act, fr, geo, costume)
                _tag(col, kind, f"b{b}", bodies[b], v / scale if walker else None, role, body.get("sig"))
                lib[kind].append(col)
            for yaw in role.get("look", ()):                    # head-turn variants of phase 0
                col = bpy.data.collections.new(f"{PREFIX}{kind}_{b}_L{yaw:+d}")
                rig = _copy_character(rig0, col, f"{PREFIX}{kind}_{b}_L{yaw:+d}")
                phase, scale = timing[0]
                _nla(rig, act, L, phase, scale, 1, frames)
                _look_track(rig, yaw, frames)
                add_props(role, rig, col, act, fr, geo, costume)
                _tag(col, kind, f"b{b}", bodies[b], v / scale if walker else None, role, body.get("sig"))
                col["look"] = yaw
                lib.setdefault(f"{kind}#look", []).append(col)
        STATS[kind] = dict(clip=clip["name"], cycle=L, agents=len(lib[kind]), swing=max(swing, default=0.0),
                           depth=max(depth, default=0.0), secs=time.time() - tk, seam=_worst_seam(kind, seams))
        log(f"{kind}: {len(lib[kind])} agents ({clip['name']}, cycle {L} frames, cloth swing max "
            f"{STATS[kind]['swing'] * 100:.1f} cm, leg penetration max {STATS[kind]['depth'] * 100:.1f} cm, "
            f"{time.time() - tk:.0f} s)")
    # --- Mixamo roles: rope crews (rope_bodies, "h" bodies) and hero roles (Mixamo-rigged copies of `bodies`)
    rope, same = {}, {}
    for kind, role in roles.items():
        if "fbx" not in role:
            continue
        rnd = random.Random(f"{seed}:{kind}")
        lib[kind] = []
        swing, depth, seams = [], [], []
        src = list(role.get("frames") or range(*fbx_source(role["fbx"])[2]))
        L = len(src)
        mine = role.get("same_bodies", False)
        phases = role.get("phases", 3 if mine else 4)
        for b in (members(kind, role, len(bodies)) if mine else _group(role.get("bodies"), groups, len(rope_bodies or ()))):
            if mine:
                if b not in same:
                    same[b] = build_body(bodies[b], "mixamo", f"m{b}", body_seed + b, work, costume)
                    same[b]["sig"] = _signature(costume, bodies[b], body_seed + b)
                body, tag, spec = same[b], f"b{b}", bodies[b]
            else:
                if b not in rope:
                    rope[b] = build_body(rope_bodies[b], "mixamo", f"h{b}", rope_seed + b, work, costume)
                    rope[b]["sig"] = _signature(costume, rope_bodies[b], rope_seed + b)
                body, tag, spec = rope[b], f"h{b}", rope_bodies[b]
            rig0 = body["rig"]
            act = retarget_fbx(rig0, role["fbx"], src)
            act.name = f"ag_{kind}_{b}"
            L = mocap.crossfade_loop(act, 0, len(src))         # the FBX range has no frames before its start
            fr = list(range(0, L))
            seams.append(mocap.loop_seam(rig0, act, 0, L))
            st = _bake(costume, body, rig0, act, fr, role.get("walker", False))
            if st:
                swing.append(st["max_swing"])
                depth.append(st["max_depth"])
            mocap.prune_constant(rig0, act)
            geo = {}
            for ph in range(phases):
                col = bpy.data.collections.new(f"{PREFIX}{kind}_{b}_{ph}")
                rig = _copy_character(rig0, col, f"{PREFIX}{kind}_{b}_{ph}")
                _unhide(rig)
                off = role.get("offsets")
                phase = (off[0] + ph * off[1] + b * off[2]) if off else int((ph + rnd.random() * 0.8) * L / phases)
                _nla(rig, act, L, phase, rnd.uniform(*role.get("speed", (0.95, 1.05))), 0, frames)
                add_props(role, rig, col, act, fr, geo, costume)
                _tag(col, kind, tag, spec, None, role, body.get("sig"))
                col["rig"] = "mixamo"
                lib[kind].append(col)
        STATS[kind] = dict(clip=os.path.basename(role["fbx"]), cycle=L, agents=len(lib[kind]),
                           swing=max(swing, default=0.0), depth=max(depth, default=0.0), seam=_worst_seam(kind, seams))
        log(f"{kind}: {len(lib[kind])} agents (Mixamo {os.path.basename(role['fbx'])}, cloth swing max "
            f"{STATS[kind]['swing'] * 100:.1f} cm, leg penetration max {STATS[kind]['depth'] * 100:.1f} cm)")
    sc.collection.children.unlink(work)
    try:                                                 # guard: working roles that wave, T-pose or stretch the spine
        from . import peopleqa
        STATS["pose_issues"] = peopleqa.role_issues({k: v for k, v in lib.items() if not k.endswith("#look")}, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"pose check skipped ({type(e).__name__}: {e})")
    log(f"library built in {time.time() - t0:.0f} s")
    return lib


def load_or_build(roles, bodies=(), costume=None, cache=None, version="v1", frames=2300, aliases=None, name="agents",
                  cast=None, **build_kw):
    """Append the cached library <cache>/<name>_<version>.blend, or build it (first shot) and cache it.

    roles: {role: dict} (module doc). bodies: body specs for the CMU roles; build_kw: groups={name: [indices]},
    rope_bodies=[specs] (Mixamo rope roles), clips=[CMU dirs], mixamo=[FBX dirs] (hero roles by search terms),
    mocap_cache, seed, body_seed, rope_seed, fps. cast: {name: dict(body=index, head=..., roles=(...))}: pinned
    identities (person(cast=name)); the library holds every role a cast member plays.
    costume: plugin, used (and imported, when given as a module name) only when building. frames: every
    agent loops over [0, frames]. Bump `version` whenever roles, bodies, cast or the costume change.
    Returns LIB ({role: [collection]}, the same dict object every call); look variants go to LOOKS."""
    CONFIG["roles"].update({k: dict(v) for k, v in roles.items()})
    CONFIG.update(aliases=dict(aliases or {}), frames=frames, cast=dict(cast or {}), bodies=list(bodies),
                  fps=build_kw.get("fps", 30), costume=costume, body_seed=build_kw.get("body_seed", 900),
                  rope_bodies=list(build_kw.get("rope_bodies") or ()), rope_seed=build_kw.get("rope_seed", 330))
    if LIB and all(k in LIB for k in roles):                 # this library is already here
        return LIB
    cache = cache or os.path.join(config.DATA, "agents")
    path = os.path.join(cache, f"{name}_{version}_{MOTION_VERSION}.blend")
    os.makedirs(cache, exist_ok=True)
    # parallel scene builds (job.py builds several shots at once) read the cached library together (shared lock);
    # one builds it when missing, the others wait and load it (worldkit.cachelock)
    from . import cachelock
    return cachelock.load_or_build(path, lambda p: _load_lib(p),
                                   lambda tmp: _build_lib(tmp, roles, build_kw, version, name))


def _natural(col):
    """Sort key: AG_walk_b2_0 before AG_walk_b10_0 (numbers compared as numbers)."""
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", col.name)]


def _order(d):
    """Every role's agents in one fixed order, whether the library was just built or loaded from its file (the
    file lists them alphabetically, b10 before b2: the same seeds picked other agents, so a shot built with the
    library made in its own run differed from one that loaded it; 2026-12-05, two new twins in shot D)."""
    for k in d:
        d[k].sort(key=_natural)
    return d


def _load_lib(path):
    """Append the cached library's agent collections (LIB by kind, look variants in LOOKS)."""
    t0 = time.time()
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.collections = [c for c in src.collections if c.startswith(PREFIX)]
    for col in dst.collections:
        kind = col.get("kind", col.name.split("_")[1])
        (LOOKS if col.get("look") is not None else LIB).setdefault(kind, []).append(col)
    _order(LIB)
    _order(LOOKS)
    log(f"loaded {sum(len(v) for v in LIB.values())} agents (+{sum(len(v) for v in LOOKS.values())} look "
        f"variants) from {path} in {time.time() - t0:.1f} s")
    return LIB


def _build_lib(path, roles, build_kw, version, name):
    """Build the library and write it to `path` (cachelock's temporary file, renamed when complete)."""
    built = build(roles, CONFIG["bodies"], costume=CONFIG["costume"], frames=CONFIG["frames"],
                  cast=CONFIG["cast"], **build_kw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = {c for v in built.values() for c in v}
    for k, v in built.items():
        if k.endswith("#look"):
            LOOKS[k[:-5]] = v
        else:
            LIB[k] = v
    _order(LIB)
    _order(LOOKS)
    for img in bpy.data.images:                       # skin, eye and brow textures travel inside the cache
        if img.source == "FILE" and not img.packed_file and img.filepath:
            img.pack()
    bpy.data.libraries.write(path, cols, fake_user=True, compress=True)
    log(f"built {len(cols)} agents, cached in {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    return LIB


def footprints(prefixes=("house", "bakery", "gallery"), scene=None):
    """(name, x0, x1, y0, y1) world boxes of the scene's meshes whose names start with `prefixes`: obstacles
    people must not stand or walk in (houses with their yards, ovens...)."""
    out = []
    for o in (scene or bpy.context.scene).objects:
        if o.type == "MESH" and o.name.startswith(tuple(prefixes)):
            cs = [o.matrix_world @ Vector(c) for c in o.bound_box]
            out.append((o.name, min(c.x for c in cs), max(c.x for c in cs), min(c.y for c in cs), max(c.y for c in cs)))
    return out


def boxes_of(objs, pad=0.0, tall=0.5):
    """(name, x0, x1, y0, y1) world boxes (as footprints()) of the given objects and their mesh children taller
    than `tall` m: cargo, cabins, blocks a person must not be placed inside (free_spot(loc, boxes_of(...)))."""
    out = []
    for o in objs:
        for m in [o] + list(o.children_recursive):
            if m.type != "MESH":
                continue
            cs = [m.matrix_world @ Vector(c) for c in m.bound_box]
            if max(c.z for c in cs) - min(c.z for c in cs) < tall:
                continue
            out.append((m.name, min(c.x for c in cs) - pad, max(c.x for c in cs) + pad,
                        min(c.y for c in cs) - pad, max(c.y for c in cs) + pad))
    return out


def free_spot(loc, boxes, radius=0.35, path=None, step=0.4, reach=6.0, ok=None):
    """The point nearest `loc` (x, y) where a person of `radius` stands clear of every box (footprints), and,
    with `path` (dx, dy: where a walker goes over the shot), walks clear of them too. Searched on rings of
    `step` m out to `reach`; returns `loc` unchanged when nothing is free. ok(x, y) -> bool: an extra
    condition on the spot (on the deck, on the platform...)."""
    def clear(x, y):
        if ok is not None and not ok(x, y):
            return False
        pts = [(x, y)]
        if path:
            n = max(1, int(math.hypot(*path[:2]) / 0.5))
            pts += [(x + path[0] * k / n, y + path[1] * k / n) for k in range(1, n + 1)]
        return not any(x0 - radius < px < x1 + radius and y0 - radius < py < y1 + radius
                       for px, py in pts for _, x0, x1, y0, y1 in boxes)
    x, y = loc[0], loc[1]
    if clear(x, y):
        return (x, y)
    r = step
    while r <= reach:
        n = max(8, int(2 * math.pi * r / step))
        for k in range(n):
            a = 2 * math.pi * k / n
            if clear(x + r * math.cos(a), y + r * math.sin(a)):
                return (x + r * math.cos(a), y + r * math.sin(a))
        r += step
    return (x, y)


def clear_people(people, obstacles, radius=0.3, within=None, step=0.25, reach=4.0):
    """Move every person (agent instance or any object) standing inside an obstacle's footprint to the nearest
    clear spot, in its parent's space (height kept): nobody sunk into cargo, a cabin or a block. obstacles:
    objects (boxes_of: they and their mesh children taller than 0.5 m); within: an object whose footprint,
    shrunk by `radius`, the new spot must stay in (a deck, a platform). Returns the number moved."""
    bx = boxes_of(obstacles)
    ok = None
    if within is not None:
        _, x0, x1, y0, y1 = boxes_of([within], tall=0.0)[0]
        ok = lambda x, y: x0 + radius <= x <= x1 - radius and y0 + radius <= y <= y1 - radius   # noqa: E731
    bpy.context.view_layer.update()
    n = 0
    for p in people:
        W = p.matrix_world.translation
        x, y = free_spot((W.x, W.y), bx, radius=radius, step=step, reach=reach, ok=ok)
        if (x, y) == (W.x, W.y):
            continue
        new = Vector((x, y, W.z))
        p.location = (p.parent.matrix_world.inverted() @ new) if p.parent is not None else new
        n += 1
    if n:
        log(f"clear_people: moved {n} of {len(people)} out of {len(bx)} obstacles")
    return n


def register(role, cols, yaw=math.pi):
    """Add agent collections made elsewhere (worldkit.characters: animals, AI creatures, hero casts) as `role`,
    placed by person() like library agents (yaw: their turn added to `facing`; pi for characters facing -Y)."""
    LIB[role] = list(cols)
    CONFIG["roles"].setdefault(role, {})["yaw"] = yaw
    return LIB[role]


# ---------------------------------------------------------------- placing people
_n_inst = [0]
_recent = []
_near = {}                                               # (parent, 2 m cell) -> [(x, y, body)]


def reset():
    """Forget the library and the placement history (a new scene)."""
    LIB.clear()
    LOOKS.clear()
    STATS.clear()
    _GRIPS.clear()
    _PENDING.clear()
    _n_inst[0] = 0
    _recent.clear()
    _near.clear()
    _SIGS.clear()
    _SPACING.clear()


def _instance(col, loc, rot, scale=1.0, parent=None):
    _n_inst[0] += 1
    e = bpy.data.objects.new(f"{INST}{_n_inst[0]}", None)
    e.instance_type = "COLLECTION"
    e.instance_collection = col
    e.location = loc
    e.rotation_euler = (0, 0, rot)
    e.scale = (scale,) * 3
    e.empty_display_size = 0.3
    bpy.context.scene.collection.objects.link(e)
    if parent is not None:
        e.parent = parent
    return e


def _head_of(col):
    if col.get("head"):
        return col["head"]
    b = col.get("body", "")
    if b.startswith("b") and b[1:].isdigit() and int(b[1:]) < len(CONFIG.get("bodies", ())):
        return CONFIG["bodies"][int(b[1:])].get("head")
    return None


_SIGS = {}


def signature(col):
    """An agent's look signature: its body spec through the costume's signature(spec, seed) hook (live, so a
    signature rule can change without rebuilding the cache), else col["sig"] (tagged at build), else its head
    style. Equal signatures read as twins."""
    b = col.get("body", "")
    if b in _SIGS:
        return _SIGS[b]
    if col.get("sig") and not CONFIG.get("costume"):
        return col["sig"]
    spec, seed = None, 0
    if isinstance(b, str) and b[1:].isdigit():
        i = int(b[1:])
        if b[0] in "bm" and i < len(CONFIG.get("bodies", ())):
            spec, seed = CONFIG["bodies"][i], CONFIG.get("body_seed", 900) + i
        elif b[0] == "h" and i < len(CONFIG.get("rope_bodies", ())):
            spec, seed = CONFIG["rope_bodies"][i], CONFIG.get("rope_seed", 330) + i
    costume = CONFIG.get("costume")
    try:
        costume = _resolve_costume(costume) if costume else None
    except ImportError:
        costume = None
    _SIGS[b] = _signature(costume, spec, seed) if spec and costume else (col.get("sig") or _head_of(col))
    return _SIGS[b]


LOOK_M = 1.6                                             # no equal look signatures within this distance (neighbours)
BODY_M = 3.0                                             # no same body within this distance (same parent)


def _remember(col, loc, parent):
    _recent.append(col.get("body"))
    del _recent[:-16]
    if loc is not None:
        key = parent.name if parent is not None else ""
        _near.setdefault((key, math.floor(loc[0] / 2.0), math.floor(loc[1] / 2.0)), []).append(
            (loc[0], loc[1], col.get("body"), signature(col)))


def pick(role, seed, loc=None, parent=None, pool=None, body=None, head=None, look=None):
    """An agent of `role` whose body is not used by anyone placed within BODY_M (3 m, same parent), whose look
    signature differs from everyone within LOOK_M (1.6 m), and whose body is not used by the last
    few people placed: neighbours are never twins. body: pin an identity ("b3" or 3); head: only bodies with
    that head (e.g. "cloth"); look: head turn wanted (degrees, + = to the left): the nearest look variant
    when it turns closer than looking straight."""
    if body is None and head is None and look is None:
        return _pick_any(role, seed, loc, parent, pool)
    agents = LIB[role]
    if look is not None and LOOKS.get(role):
        yaws = sorted({c["look"] for c in LOOKS[role]}, key=lambda y: abs(y - look))
        if abs(yaws[0] - look) < abs(look):
            agents = [c for c in LOOKS[role] if c["look"] == yaws[0]]
    if body is not None:
        tag = body if isinstance(body, str) else f"b{body}"
        pinned = [c for c in agents if c.get("body") == tag] or [c for c in LIB[role] if c.get("body") == tag]
        if not pinned:
            raise KeyError(f"{role}: body {tag} is not in the agent library (add it to the cast and rebuild)")
        col = random.Random(seed).choice(pinned)
        _remember(col, loc, parent)
        return col
    if head is not None:
        agents = [c for c in agents if _head_of(c) == head] or agents
    return _pick_any(role, seed, loc, parent, pool, agents)


def _reserved():
    return {c["body"] if isinstance(c["body"], str) else f"b{c['body']}"
            for c in CONFIG.get("cast", {}).values() if c.get("body") is not None}


def free(role):
    """LIB[role] without the cast members' bodies: for code that picks agents itself (boat crews...), so a cast
    member's face shows up only where he is placed."""
    r = _reserved()
    cols = LIB.get(role, [])
    return [c for c in cols if c.get("body") not in r] or list(cols)


def _pick_any(role, seed, loc=None, parent=None, pool=None, agents=None):
    pool_n = POOL if pool is None else pool
    agents = LIB[role] if agents is None else agents
    reserved = _reserved()
    if reserved:                                         # a cast member's face never shows up on someone else
        agents = [c for c in agents if c.get("body") not in reserved] or agents
    if pool_n:
        by = {}
        for c in agents:
            by.setdefault(c.get("body", c.name), []).append(c)
        inter = [c for i in range(max(len(v) for v in by.values())) for v in by.values() if i < len(v)]
        agents = inter[:pool_n]
    order = list(agents)
    random.Random(seed).shuffle(order)
    bodies = {c.get("body") for c in agents}
    K = min(5, max(0, len(bodies) - 1))
    recent = set(_recent[-K:]) if K else set()
    near, looks = set(), set()
    key = parent.name if parent is not None else ""
    if loc is not None:
        cx, cy = math.floor(loc[0] / 2.0), math.floor(loc[1] / 2.0)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for x, y, b, sg in _near.get((key, cx + dx, cy + dy), ()):
                    d2 = (x - loc[0]) ** 2 + (y - loc[1]) ** 2
                    if d2 < BODY_M ** 2:
                        near.add(b)
                    if d2 < LOOK_M ** 2:
                        looks.add(sg)
    col = (next((c for c in order if c.get("body") not in near | recent and signature(c) not in looks), None)
           or next((c for c in order if c.get("body") not in near and signature(c) not in looks), None)
           or next((c for c in order if c.get("body") not in near | recent), None)
           or next((c for c in order if c.get("body") not in near), None)
           or next((c for c in order if c.get("body") not in recent), order[0]))
    _remember(col, loc, parent)
    return col


def _copy_agent(col, suffix):
    """A copy of agent collection `col` (objects copied, mesh data shared; parents, constraint targets and
    modifier objects remapped inside the copy). Not linked to the scene, like the library."""
    new = bpy.data.collections.new(f"{col.name}{suffix}")
    m = {}
    for o in col.all_objects:
        c = o.copy()
        m[o] = c
        new.objects.link(c)
    for o, c in m.items():
        if o.parent in m:
            c.parent = m[o.parent]
        for con in c.constraints:
            if getattr(con, "target", None) in m:
                con.target = m[con.target]
        for md in c.modifiers:
            if getattr(md, "object", None) in m:
                md.object = m[md.object]
    for k in col.keys():
        new[k] = col[k]
    return new


SPACE_M = 0.55                                           # nobody is placed closer than this to anyone (same parent)


def _personal_space(loc, parent):
    """`loc` moved to the nearest spot at least SPACE_M from everyone already placed under the same parent (two
    bodies never start inside each other); unchanged when it is already clear."""
    if loc is None or not SPACE_M:
        return loc
    key = parent.name if parent is not None else ""
    cx, cy = math.floor(loc[0] / 2.0), math.floor(loc[1] / 2.0)
    pts = [(x, y) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for x, y, *_ in _near.get((key, cx + dx, cy + dy), ())
           if abs(x - loc[0]) < 2.0 and abs(y - loc[1]) < 2.0]
    if not any((x - loc[0]) ** 2 + (y - loc[1]) ** 2 < SPACE_M ** 2 for x, y in pts):
        return loc
    h = SPACE_M / 2
    x, y = free_spot((loc[0], loc[1]), [("p", px - h, px + h, py - h, py + h) for px, py in pts], radius=h,
                     step=0.15, reach=2.0)
    return (x, y) + tuple(loc[2:])


_RETIMED = {}


def retimed(col, rate):
    """Agent `col` played `rate` times faster (cadence and stride speed), as its own agent (cached)."""
    key = (col.name, round(rate, 2))
    if key in _RETIMED:
        return _RETIMED[key]
    new = _copy_agent(col, f"_x{rate:.2f}")
    rig = rig_of(new)
    for trk in rig.animation_data.nla_tracks:
        for st in trk.strips:
            if st.blend_type == "REPLACE":
                st.scale = st.scale / rate
                st.repeat = st.repeat * rate + 1.0
    if col.get("walk_speed"):
        new["walk_speed"] = col["walk_speed"] * rate
    _RETIMED[key] = new
    return new


def speed_match(col, speed, scale=1.0, stride=0.08, warp=(0.6, 1.6)):
    """How an instance of walker `col` moves at `speed` m/frame with its feet planted: a stride change (instance
    scale) within +-`stride`, else a time-warp (retimed agent) within `warp`, else the nearest time-warp.
    Returns (agent collection, instance scale)."""
    v = col.get("walk_speed", 0.0) * scale
    if not v or not speed:
        return col, scale
    ratio = speed / v
    if abs(ratio - 1.0) <= stride:
        return col, scale * ratio
    rate = min(max(ratio, warp[0]), warp[1])
    if rate != ratio:
        log(f"speed_match: {col.name} asked x{ratio:.2f}, time-warped x{rate:.2f} (feet slide the rest)")
    return retimed(col, rate), scale


_WALKS = []                                              # straight walker tracks placed in this scene: (p0, v, f0, f1)
WALK_CLEAR_M = 0.6


def _closest(p0, v0, a0, a1, q0, w0, b0, b1):
    """Closest distance between two linear tracks p0 + v0 (f - a0), q0 + w0 (f - b0) over their common frames."""
    lo, hi = max(a0, b0), min(a1, b1)
    if hi < lo:
        return float("inf")
    d0 = (p0 + v0 * (lo - a0)) - (q0 + w0 * (lo - b0))      # relative position at lo, relative velocity dv
    dv = v0 - w0
    dd = dv.dot(dv)
    t = 0.0 if dd < 1e-12 else max(0.0, min(hi - lo, -d0.dot(dv) / dd))
    return (d0 + dv * t).to_2d().length


def _clear_lane(loc, vel, f0, f1, facing, tries=(0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0)):
    """The start point, shifted sideways when the walker's straight track would pass within WALK_CLEAR_M of an
    earlier walker's at the same time; then registered. Keeps the original when nothing is clear (logged)."""
    side = Vector((math.cos(facing), math.sin(facing), 0.0))
    for off in tries:
        p = loc + side * off
        if all(_closest(p, vel, f0, f1, q, w, b0, b1) >= WALK_CLEAR_M for q, w, b0, b1 in _WALKS):
            _WALKS.append((p.copy(), vel.copy(), f0, f1))
            return p
    log(f"walkers: no clear lane near ({loc.x:.1f}, {loc.y:.1f}): kept (crossing)")
    _WALKS.append((loc.copy(), vel.copy(), f0, f1))
    return loc


def person(role, loc, facing, seed=0, scale=1.0, parent=None, frames=None, pool=None, body=None, head=None,
           cast=None, look_at=None, speed=None, travel=True, ground=None, ground_step=6, idle=None):
    """An animated person of `role`, facing like people poses (0 = +Y). Walkers move forward over `frames`
    (default: the whole library span); rope roles turn by their table "yaw".
    cast: a name in the cast table (pinned body and head; cast bodies are kept out of every other pick);
    body/head: pin a body or a head style.
    look_at: (x, y, z) the head turns toward (a look variant, when the library has them for this role).
    speed: ground speed (m/s) a walker must move at: its feet stay planted (speed_match). travel=False: the
    parent carries the instance (a sledge crew): no own motion, the clip is only matched to `speed`.
    ground: callable(x, y) -> z | None, or ground objects (worldkit.locomotion.ground_z): the person stands on it
    (world z, no parent) and a walker follows it along its path (keyed every `ground_step` frames), instead of
    keeping the height of `loc` over slopes and steps.
    idle: a role the same person plays outside `frames` (a crew braced on its ropes before the sledge moves, a
    walker standing after arriving) instead of walking in place: a second instance of that role with the same body,
    shown before frames[0] and after frames[1] (constant visibility keys; at the start and end of the path)."""
    role = CONFIG["aliases"].get(role, role)
    loc_in = loc
    if cast is not None:
        c = CONFIG["cast"][cast]
        body = c.get("body", body)
        head = c.get("head", head)
    look = None
    if look_at is not None:
        P = parent.matrix_world @ Vector(loc) if parent is not None else Vector(loc)
        t = Vector(look_at) - P
        fx, fy = -math.sin(facing), math.cos(facing)
        if parent is not None:
            r = parent.matrix_world.to_euler().z
            fx, fy = -math.sin(facing + r), math.cos(facing + r)
        look = math.degrees(math.atan2(fx * t.y - fy * t.x, fx * t.x + fy * t.y))
    loc = _personal_space(loc, parent)                   # nobody placed inside someone else
    gz = None
    if ground is not None and parent is None:
        from . import locomotion
        gz = locomotion.ground_z(ground)
        z0 = gz(loc[0], loc[1])
        if z0 is not None:
            loc = (loc[0], loc[1], z0)
    col = pick(role, seed, loc, parent, pool, body, head, look)
    if cast is not None and CONFIG["cast"][cast].get("face"):        # a captured face, when it was recorded
        col = faced(col, CONFIG["cast"][cast]["face"], frame_start=(frames or (1, 0))[0])
    fps = CONFIG.get("fps", 30)                          # walk speeds are per frame of the library's fps
    if speed is not None and col.get("walk_speed"):
        col, scale = speed_match(col, speed / fps, scale)
    e = _instance(col, loc, facing + CONFIG["roles"].get(role, {}).get("yaw", math.pi), scale, parent)
    v = col.get("walk_speed") if travel else None
    if v:
        fwd = Vector((-math.sin(facing), math.cos(facing), 0.0)) * v * scale
        f0, f1 = frames or (0, CONFIG["frames"])
        if parent is None:                               # walkers never walk through each other
            loc = _clear_lane(Vector(loc), fwd, f0, f1, facing)
            e.location = Vector(loc)
        steps = sorted(set(list(range(f0, f1, max(1, int(ground_step)))) + [f1])) if gz is not None else [f0, f1]
        for f in steps:                                  # on the ground all along the path (slopes, ramps, steps)
            p = Vector(loc) + fwd * (f - f0)
            if gz is not None:
                z = gz(p.x, p.y)
                p.z = loc[2] if z is None else z
            e.location = p
            e.keyframe_insert("location", frame=f)
        for fc in (e.animation_data.action.fcurves if e.animation_data and e.animation_data.action else []):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    if idle and frames and col.get("walk_speed"):
        _idle_twin(e, col, role, idle, loc_in, facing, seed, scale, parent, frames)
    return e


def _show_between(ob, f0, f1, inside=True):
    """Key `ob` visible only inside [f0, f1] (inside=True) or only outside it (CONSTANT keys: no fade)."""
    for f, vis in ((f0 - 1, not inside), (f0, inside), (f1, inside), (f1 + 1, not inside)):
        ob.hide_render = ob.hide_viewport = not vis
        ob.keyframe_insert("hide_render", frame=f)
        ob.keyframe_insert("hide_viewport", frame=f)
    for fc in ob.animation_data.action.fcurves:
        if fc.data_path in ("hide_render", "hide_viewport"):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def _idle_twin(walker, col, role, idle, loc, facing, seed, scale, parent, frames):
    """person(idle=...): the same body in role `idle`, shown outside the walking frames, at the path's start before
    them and at its end after them; the walker is shown only while it walks."""
    idle = CONFIG["aliases"].get(idle, idle)
    sc = bpy.context.scene
    if frames[0] <= sc.frame_start and frames[1] >= sc.frame_end:   # walks the whole shot: no twin to evaluate
        return None
    if idle not in LIB:
        log(f"idle role {idle} not in the library: {role} walks in place outside its frames")
        return None
    try:
        icol = pick(idle, seed, loc, parent, None, body=col.get("body"))
    except KeyError:
        log(f"idle role {idle} has no body {col.get('body')}: {role} walks in place outside its frames")
        return None
    f0, f1 = frames
    ie = _instance(icol, walker.location.copy(), facing + CONFIG["roles"].get(idle, {}).get("yaw", math.pi), scale,
                   parent)
    fc = walker.animation_data.action.fcurves if walker.animation_data and walker.animation_data.action else []
    for f in (f0 - 1, f1 + 1):                          # where the walker is when the idle twin shows
        ie.location = Vector([next((c.evaluate(min(max(f, f0), f1)) for c in fc if c.data_path == "location"
                                    and c.array_index == i), walker.location[i]) for i in range(3)])
        ie.keyframe_insert("location", frame=f)
    for c in ie.animation_data.action.fcurves:
        for kp in c.keyframe_points:
            kp.interpolation = "CONSTANT"
    _show_between(walker, f0, f1, inside=True)
    _show_between(ie, f0, f1, inside=False)
    ie["idle_of"] = walker.name
    walker["idle_twin"], walker["idle_frames"] = ie.name, [f0, f1]   # hand_anchor: hooked ropes follow the twin
    return ie


_STATIC = {}


def install(target, pose_roles, frames=None, joints=None, pool=None, hands=True):
    """Route target.person(body, pose, loc, facing, seed=, scale=, parent=) through the agents for every pose in
    `pose_roles` ({pose: (role, ...)}, one picked per person by seed; other poses keep the original), and give
    agents joints for target.joint(p, name): with hands=True "wristL"/"wristR" are the agent's own measured
    grips (mean over its cycle: ropes, handles); `joints` ({name: (x, y, z)} agent space, +Y forward) covers
    the other names. `target` is a module or object with person() and joint()."""
    key = id(target)
    if key not in _STATIC:
        _STATIC[key] = dict(person=target.person, joint=target.joint)
    orig = _STATIC[key]
    joints = joints or {}

    def animated(body, pose, loc, facing, seed=0, scale=1.0, parent=None):
        roles = pose_roles.get(pose)
        if roles is None:
            return orig["person"](body, pose, loc, facing, seed=seed, scale=scale, parent=parent)
        return person(random.Random(seed).choice(roles), loc, facing, seed=seed, scale=scale, parent=parent,
                      frames=frames, pool=pool)

    def joint(p, name):
        if p.name.startswith(INST):
            m = Matrix.LocRotScale(p.location, p.rotation_euler.to_quaternion(), p.scale)
            side = {"wristL": "Left", "wristR": "Right"}.get(name)
            if hands and side and p.instance_collection is not None:
                return m @ grips(p.instance_collection)[side]
            return m @ Vector(joints.get(name, (0.0, 0.0, 1.0)))
        return orig["joint"](p, name)

    target.person = animated
    target.joint = joint


# ---------------------------------------------------------------- crowds at scale: distance LOD
def _camera_xy(camera, frames, step=10):
    if camera is None:
        return []
    if isinstance(camera, (tuple, list)) and camera and isinstance(camera[0], (int, float)):
        return [(camera[0], camera[1])]
    if isinstance(camera, (tuple, list)):
        return [(p[0], p[1]) for p in camera]
    sc = bpy.context.scene
    f0, f1 = frames or (sc.frame_start, sc.frame_end)
    from . import track
    return [tuple(track.camera_at(camera, f)[0].translation[:2]) for f in range(f0, f1 + 1, step)]


def solid_boxes(scene=None, tall=0.5, max_side=40.0, skip=("ground", "sky", "water", "vegetation", "people")):
    """free_spot boxes of every visible mesh of the scene that a person could be placed inside: taller than
    `tall` m, no side over `max_side` m (terrain and whole monuments are ground, not obstacles), not classed
    `skip` (worldkit.passes.class_of), no agent, rope or atmosphere."""
    try:
        from .passes import class_of
    except Exception:                                    # noqa: BLE001
        class_of = lambda o: None                        # noqa: E731
    out = []
    for o in (scene or bpy.context.scene).objects:
        if o.type != "MESH" or o.hide_render or o.name.startswith(("atmos", "WK_", "wk_", "AG_", INST)) or "rope" in o.name:
            continue
        cs = [o.matrix_world @ Vector(c) for c in o.bound_box]
        xs, ys, zs = [c.x for c in cs], [c.y for c in cs], [c.z for c in cs]
        if max(zs) - min(zs) < tall or max(xs) - min(xs) > max_side or max(ys) - min(ys) > max_side:
            continue
        if class_of(o) in skip:
            continue
        out.append((o.name, min(xs), max(xs), min(ys), max(ys)))
    return out


def drop_to_ground(ground, people=None, roots=(), scene=None):
    """Put people back on the ground after it changed (terrain relief added after they were placed): every
    unparented agent instance (or `people`) and every crew root in `roots` gets z = ground under it; keyed
    walkers have each location key moved onto the ground. ground: callable(x, y) -> z | None or ground objects.
    Returns the number moved."""
    from . import locomotion
    gz = locomotion.ground_z(ground)
    sc = scene or bpy.context.scene
    objs = list(people) if people is not None else [o for o in sc.objects if o.parent is None and o.name.startswith(INST)]
    n = 0
    for o in objs + list(roots):
        act = o.animation_data.action if o.animation_data else None
        fcs = [fc for fc in (act.fcurves if act else ()) if fc.data_path == "location"]
        if fcs:
            fx = next((fc for fc in fcs if fc.array_index == 0), None)
            fy = next((fc for fc in fcs if fc.array_index == 1), None)
            fz = next((fc for fc in fcs if fc.array_index == 2), None)
            if fz is not None:
                for kp in fz.keyframe_points:
                    f = kp.co.x
                    x = fx.evaluate(f) if fx else o.location.x
                    y = fy.evaluate(f) if fy else o.location.y
                    z = gz(x, y)
                    if z is not None:
                        kp.co.y = z
                        kp.handle_left.y = kp.handle_right.y = z
                fz.update()
                n += 1
                continue
        z = gz(o.location.x, o.location.y)
        if z is not None and abs(z - o.location.z) > 1e-4:
            o.location.z = z
            n += 1
    log(f"drop_to_ground: {n} people / crews on the ground")
    return n


def crowd_field(area, density, roles, camera=None, lod=((40.0, None), (150.0, 24), (1e9, 8)), seed=0, avoid=(),
                z=0.0, facing=None, frames=None, unit=None, parent=None, speed=None, solids=None, ground=None):
    """Fill rectangle `area` (x0, x1, y0, y1) with people (or `unit`s) at `density` per m², GPU-friendly at any
    count: each distinct agent costs one deformed mesh per frame and every instance of it is free, so the tier a
    point falls in (its distance to the camera path, `lod` = [(max distance m, agents per role: None = all)])
    caps how many distinct agents serve it. Near the camera: the whole library (no twins); far: fewer agents
    (24 / 8: since apply_lod skins far people on decimated meshes, a far agent costs ~8 % of a near one, so the
    pools that made 61 porters out of 5 agents grew 3-4x).
    roles: {role: weight}. camera: camera object (path sampled over `frames`), (x, y), or [(x, y)].
    avoid: footprints() boxes. solids="auto": also keep out of every solid of the scene (solid_boxes(): blocks,
    sledges, houses, cargo), or a list of boxes. ground: callable / objects: people stand on it (terrain relief)
    instead of `z`. facing: angle, callable(x, y) -> angle, or None (random).
    unit(loc, facing, tier, seed) places a composite instead (a rope team...). Returns stats:
    {"placed", "tiers": [count per tier], "distinct": distinct agent collections used}."""
    rnd = random.Random(seed)
    x0, x1, y0, y1 = area
    cell = 1.0 / math.sqrt(max(density, 1e-6))
    if solids is not None:
        avoid = list(avoid) + (solid_boxes() if solids == "auto" else list(solids))
    if ground is not None:
        from . import locomotion
        ground = locomotion.ground_z(ground)                 # one BVH for the whole field
    cams = _camera_xy(camera, frames)
    names, weights = list(roles), [roles[k] for k in roles]
    tiers = [0] * len(lod)
    used = set()
    placed = 0
    y = y0 + cell / 2
    while y < y1:
        x = x0 + cell / 2
        while x < x1:
            px, py = x + rnd.uniform(-0.4, 0.4) * cell, y + rnd.uniform(-0.4, 0.4) * cell
            f = facing(px, py) if callable(facing) else (facing if facing is not None else rnd.uniform(-math.pi, math.pi))
            sd = rnd.randrange(10 ** 6)
            role = rnd.choices(names, weights)[0]
            x += cell
            if any(bx0 - 0.4 < px < bx1 + 0.4 and by0 - 0.4 < py < by1 + 0.4 for _, bx0, bx1, by0, by1 in avoid):
                continue
            d = min((math.hypot(px - cx, py - cy) for cx, cy in cams), default=0.0)
            t = next((i for i, (dmax, _) in enumerate(lod) if d <= dmax), len(lod) - 1)
            tiers[t] += 1
            if unit is not None:
                pz = z
                if ground is not None:
                    gzz = ground(px, py)
                    pz = z if gzz is None else gzz
                unit((px, py, pz), f, t, sd)
            else:
                e = person(role, (px, py, z), f, seed=sd, parent=parent, frames=frames, pool=lod[t][1] or 0,
                           speed=speed, ground=ground)
                used.add(e.instance_collection.name)
            placed += 1
        y += cell
    return {"placed": placed, "tiers": tiers, "distinct": len(used)}


_SPACING = {}
BODY_CAPS = (("Hips", "Neck", 0.13), ("Neck", "Head", 0.10), ("LeftUpLeg", "LeftLeg", 0.075),
             ("RightUpLeg", "RightLeg", 0.075), ("LeftLeg", "LeftFoot", 0.055), ("RightLeg", "RightFoot", 0.055),
             ("LeftArm", "LeftForeArm", 0.05), ("RightArm", "RightForeArm", 0.05))


def _seg_dist(p1, q1, p2, q2):
    from mathutils.geometry import intersect_line_line
    d1, d2 = q1 - p1, q2 - p2

    def clamp_pt(p, d, x):
        L = d.length_squared
        return p if L < 1e-12 else p + d * max(0.0, min(1.0, (x - p).dot(d) / L))
    best = min((clamp_pt(p1, d1, p2) - p2).length, (clamp_pt(p1, d1, q2) - q2).length,
               (clamp_pt(p2, d2, p1) - p1).length, (clamp_pt(p2, d2, q1) - q1).length)
    if d1.length_squared > 1e-12 and d2.length_squared > 1e-12:
        r = intersect_line_line(p1, q1, p2, q2)
        if r:
            a, b = r
            ta, tb = (a - p1).dot(d1) / d1.length_squared, (b - p2).dot(d2) / d2.length_squared
            if 0.0 <= ta <= 1.0 and 0.0 <= tb <= 1.0:
                best = min(best, (a - b).length)
    return best


def body_capsules(col, step=4):
    """[(frame, [(a, b, radius)])] over the cycle of agent `col`: torso, head, legs and upper arms as capsules in
    agent space (rig at the origin, facing -Y), from its baked action (forward kinematics, no depsgraph)."""
    from . import mocap
    rig = rig_of(col)
    st = _strip(rig)
    caps = [(bone_name(rig, a), bone_name(rig, b), r) for a, b, r in BODY_CAPS]
    caps = [c for c in caps if c[0] in rig.data.bones and c[1] in rig.data.bones]
    bones = sorted({c[0] for c in caps} | {c[1] for c in caps})
    if st is None:
        return [(0, [(rig.data.bones[a].head_local, rig.data.bones[b].head_local, r) for a, b, r in caps])]
    fr = list(range(int(st.action_frame_start), int(st.action_frame_end), max(1, step)))
    return [(f, [(T[a].translation, T[b].translation, r) for a, b, r in caps])
            for f, T in zip(fr, mocap.pose_track(rig, st.action, fr, bones))]


def crew_spacing(role, lateral=0.0, clearance=0.04, lo=0.45, hi=2.5, step=0.05, agents=2, axis="forward"):
    """The smallest distance (m) between two people of `role` standing one behind the other (`lateral` m apart
    sideways) whose bodies never touch, whatever their phase: torso, head, leg and upper-arm capsules over the
    clip cycle + `clearance`. axis="side": the distance side by side instead (`lateral` is then the forward
    offset), for rows of people working shoulder to shoulder (levering, rowing). Cached per role. Crews
    (rope_team, project crew helpers) space people by it."""
    role = CONFIG["aliases"].get(role, role)
    key = (role, round(lateral, 3), round(clearance, 3), axis)
    if key in _SPACING:
        return _SPACING[key]
    cols = LIB.get(role) or []
    if not cols:
        return lo
    tracks = [body_capsules(c) for c in cols[:max(1, agents)]]
    side = axis == "side"
    off_dir = Vector((0.0, -lateral, 0.0)) if side else Vector((lateral, 0.0, 0.0))
    unit = Vector((1.0, 0.0, 0.0)) if side else Vector((0.0, -1.0, 0.0))     # the next one: beside / ahead
    best = lo
    for ta in tracks:
        for tb in tracks:
            for _fa, ca in ta:
                for _fb, cb in tb:
                    while best < hi:
                        off = off_dir + unit * best                    # agents face -Y
                        hit = any(_seg_dist(a1, b1, a2 + off, b2 + off) < r1 + r2 + clearance
                                  for a1, b1, r1 in ca for a2, b2, r2 in cb)
                        if not hit:
                            break
                        best += step
    _SPACING[key] = round(best, 3)
    log(f"crew_spacing {role} ({axis}): {best:.2f} m (offset {lateral:.2f} m)")
    return _SPACING[key]


def crew_z(ground, origin, local):
    """Height (in a crew group's space) of the ground under `local` (a point in that space, the group at world
    `origin`, unrotated): ground(x, y) -> world z | None, or ground objects (locomotion.ground_z). 0 without one."""
    if ground is None:
        return 0.0
    from . import locomotion
    z = locomotion.ground_z(ground)(origin[0] + local[0], origin[1] + local[1])
    return 0.0 if z is None else z - (origin[2] if len(origin) > 2 else 0.0)


def rope_team(loc, facing, n=6, spacing=None, role=None, sledge=None, rope=None, pool=None, hook=True, speed=None,
              t0=0.0, t1=0.0, fps=None, seed=0, name="team", ground=None):
    """A hauling team: an object from `sledge(name, (0, 0, 0), facing)` (with a "front" custom point, local +Y),
    two lines of `n` haulers (`spacing` m apart, at least crew_spacing(role)), and two ropes from `rope(name, points)`
    running through both hands of each hauler
    (hooked to them when `hook`; far teams skip the hooks: no per-frame cost). speed (m/s): the team moves from
    t0 to t1 (s) and the haulers walk with it, feet planted (role default "haul_walk", else "haul").
    pool caps distinct agents (LOD). ground: callable(x, y) -> z or ground objects: each hauler stands on it (a
    team on a ramp or a slope; the team's start position). Returns the team's root empty."""
    rnd = random.Random(seed)
    fps = fps or CONFIG.get("fps", 30)
    d = Vector((-math.sin(facing), math.cos(facing), 0.0))
    side = Vector((-d.y, d.x, 0.0))
    grp = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(grp)
    front = d * 1.2 + Vector((0, 0, 0.35))
    if sledge is not None:
        sl = sledge(f"{name}_sledge", (0, 0, 0), facing)
        sl.parent = grp
        if "front" in sl.keys():
            front = Matrix.Rotation(facing, 4, "Z") @ Vector(sl["front"])
    role = role or ("haul_walk" if speed and "haul_walk" in LIB else "haul")
    spacing = max(spacing or 1.0, crew_spacing(role))                   # never closer than the bodies allow
    for s in (-1, 1):
        pts = [front + side * 0.3 * s]
        for i in range(n):
            base = front + d * (1.5 + i * spacing) + side * (0.6 * s + rnd.uniform(-0.07, 0.07))
            h = person(role, (base.x, base.y, crew_z(ground, loc, base)), facing + rnd.uniform(-0.03, 0.03),
                       seed=rnd.randrange(10 ** 6), scale=rnd.uniform(0.96, 1.04), parent=grp, pool=pool,
                       speed=speed or None, travel=False)
            pts += rope_points(h, along=d)
        tail = pts[-1] + d * 1.2
        pts += [tail + Vector((0, 0, -0.6)), Vector((tail.x, tail.y, 0.03)) + d * 0.8]
        if rope is not None:
            r = rope(f"{name}_rope{s}", [tuple(p) for p in sag(pts)])
            r.parent = grp
            if hook:
                hook_rope(r)
        _PENDING.clear()
    grp.location = loc
    if speed:
        for t, p in ((t0, Vector(loc)), (t1, Vector(loc) + d * speed * (t1 - t0))):
            grp.location = p
            grp.keyframe_insert("location", frame=round(t * fps))
        for fc in grp.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return grp


# ---------------------------------------------------------------- captured motions and faces
def _capture_dir(name):
    """The folder of captured motion `name`: library item motion/<name> (worldkit.library), else
    $WORLDKIT_MOTIONS/<name> (worldkit.characters). None when it has not been recorded yet."""
    try:
        from . import library as L
        if L.exists(f"motion/{name}"):
            return L.get(f"motion/{name}").dir
    except Exception:
        pass
    from .characters import MOTIONS
    p = os.path.join(MOTIONS, name)
    return p if os.path.isdir(p) else None


def face_data(name):
    """A captured face performance (scripts/face_capture.py JSON): library item face/<name>, else
    <data>/faces/<name>.json; None when missing."""
    try:
        from . import library as L
        if L.exists(f"face/{name}"):
            it = L.get(f"face/{name}")
            f = next((it.path(x) for x in it["files"] if x.endswith(".json")), None)
            if f:
                return f
    except Exception:
        pass
    p = os.path.join(config.DATA, "faces", f"{name}.json")
    return p if os.path.exists(p) else None


_FACED = {}


def faced(col, face, frame_start=1):
    """A private copy of agent `col` whose body plays the captured face `face` (ARKit units keyed from the
    capture; brows and lashes follow when the body was built with join_head=False). Cached per (agent, face)."""
    key = (col.name, face)
    if key in _FACED:
        return _FACED[key]
    data = face_data(face)
    if data is None:
        return col
    from . import characters as CH
    new = _copy_agent(col, f"_face_{face}")
    body = next(o for o in new.all_objects if o.type == "MESH" and o.data.attributes.get("ag_dust") is not None)
    body.data = body.data.copy()                              # its own mesh: face keys are per character
    CH.face_units(body)
    CH.face_keys(body, data, frame_start=frame_start)
    _FACED[key] = new
    return new


# ---------------------------------------------------------------- the asset library: units and recipes
def _agent_parts(col):
    rig = rig_of(col)
    out = dict(rig=rig, body=None, heads=[], garments=[], props=[], empties=[])
    for o in col.all_objects:
        if o is rig:
            continue
        if o.type == "EMPTY":
            out["empties"].append(o)
        elif o.type == "MESH" and o.data.attributes.get("ag_dust") is not None:
            out["body"] = o
        elif o.type == "MESH" and o.data.name.startswith("prop_"):
            out["props"].append(o)
        elif o.type == "MESH" and (o.name.startswith("head_") or any(k in o.name.lower() for k in ("eye", "brow", "lash", "high-poly"))):
            out["heads"].append(o)                               # hair/headcloth/wig (+ eyes, brows, lashes)
        elif o.type == "MESH":
            out["garments"].append(o)
    return out


def _unit_copy(ob):
    c = ob.copy()
    c.parent = None
    c.animation_data_clear()
    c.constraints.clear() if hasattr(c.constraints, "clear") else None
    return c


def _plain(v):
    """IDProperty / mathutils values -> JSON-able."""
    if hasattr(v, "to_list"):
        return v.to_list()
    if hasattr(v, "to_dict"):
        return v.to_dict()
    if isinstance(v, (list, tuple)) or (hasattr(v, "__len__") and not isinstance(v, (str, dict))):
        return [_plain(x) for x in v]
    return v


def to_library(prefix, licence="CC0 (MakeHuman assets, procedural) + CMU mocap (free incl. commercial)", tags=(),
               roles=None, source=None):
    """Store the loaded agent library as the smallest reusable units of worldkit.library: rig/, body/, head/,
    garment/ (per body), prop/ (per prop mesh), motion/ (per role: its baked actions, cloth sway included), then
    recipes crowd_role/<prefix>_<role> (every agent: parts, timing, props, look) and character/ for the cast.
    assemble(ref) rebuilds the agents from these alone. Returns {"units": n, "recipes": n}."""
    from . import library as L
    tags = list(tags)
    src = dict(source or {}, code="worldkit.agents.build", config={k: CONFIG.get(k) for k in ("frames", "fps")})
    done, n_units, n_rec = {}, 0, 0
    pool = {k: v for k, v in LIB.items() if roles is None or k in roles}

    def unit(kind, name, obj, extra_tags=(), note="", **params):
        nonlocal n_units
        ref = f"{kind}/{prefix}_{name}"
        if ref not in done:
            c = _unit_copy(obj)
            L.save_blend(kind, f"{prefix}_{name}", [c], tags=tags + list(extra_tags), licence=licence, source=src,
                         params=params, note=note)
            bpy.data.objects.remove(c)
            done[ref] = True
            n_units += 1
        return ref

    for role, cols in pool.items():
        allc = cols + LOOKS.get(role, [])
        acts = {AG_strip.action for c in allc for AG_strip in [_strip(rig_of(c))] if AG_strip is not None}
        looks = {st.action for c in allc for t in rig_of(c).animation_data.nla_tracks for st in t.strips
                 if st.blend_type == "COMBINE"}
        mref = f"motion/{prefix}_{role}"
        L.save_blend("motion", f"{prefix}_{role}", list(acts | looks), tags=tags + [role], licence=licence, source=src,
                     params={"role": {k: (v if isinstance(v, (str, int, float, bool, list, tuple, dict, type(None))) else str(v))
                                      for k, v in CONFIG["roles"].get(role, {}).items()}},
                     note=f"{role}: retargeted, looped clip per body with its baked cloth sway (skirt bones)")
        n_units += 1
        agents = []
        for c in allc:
            p = _agent_parts(c)
            b = c.get("body", "x") + ("_mx" if c.get("rig") == "mixamo" else "")   # Mixamo-rigged copies: own units
            rig = p["rig"]
            ent = dict(name=c.name, body=c.get("body", "x"), kind=c.get("kind", role),
                       props={k: _plain(c[k]) for k in c.keys() if k not in ("kind", "body")})
            ent["rig"] = unit("rig", b, rig, ["rig"], note="armature with skirt bones", bones=len(rig.data.bones))
            if p["body"] is not None:
                ent["body_unit"] = unit("body", b, p["body"], ["body"], spec=CONFIG["bodies"][int(b[1:])] if
                                        b[1:].isdigit() and b[0] == "b" and int(b[1:]) < len(CONFIG["bodies"]) else {})
            ent["heads"] = [unit("head", f"{b}_{_head_of(c) or 'face'}" + ("" if h.name.startswith("head_") else
                                 "_" + "".join(ch if ch.isalnum() else "_" for ch in h.data.name).strip("_")),
                                 h, ["head"]) for h in p["heads"]]
            ent["garments"] = [unit("garment", f"{b}_" + "".join(ch if ch.isalnum() else "_" for ch in g.data.name.split("_")[0]),
                                    g, ["garment"]) for g in p["garments"]]
            ent["strips"] = [dict(action=st.action.name, start=st.frame_start, a0=st.action_frame_start,
                                  a1=st.action_frame_end, scale=st.scale, repeat=st.repeat, blend=st.blend_type,
                                  extrapolation=st.extrapolation)
                             for t in rig.animation_data.nla_tracks for st in t.strips]
            ent["pose"] = {pb.name: [list(map(float, pb.location)), list(map(float, pb.rotation_quaternion))] for pb in rig.pose.bones
                           if pb.location.length > 1e-6 or abs(pb.rotation_quaternion.w - 1.0) > 1e-6}
            def _cons(o):
                return [dict(type=k.type, target=("rig" if k.target == rig else k.target.name if k.target else None),
                             track_axis=getattr(k, "track_axis", None)) for k in o.constraints]

            def _par(o):                                     # a parent other than the rig (a staff's foot empty)
                return o.parent.name if o.parent is not None and o.parent != rig else None
            ent["empties"] = [dict(name=e.name, bone=e.parent_bone or None, loc=list(map(float, e.location)),
                                   size=e.empty_display_size, parent_type=e.parent_type, parent=_par(e),
                                   basis=[list(map(float, r)) for r in e.matrix_basis], constraints=_cons(e))
                              for e in p["empties"]]
            ent["prop_list"] = []
            for o in p["props"]:
                pr = unit("prop", o.data.name[5:], o, ["prop"])
                tags = {k: _plain(o[k]) for k in o.keys() if k.startswith("wk_")}
                ent["prop_list"].append(dict(unit=pr, name=o.name, bone=o.parent_bone, parent_type=o.parent_type,
                                             parent=_par(o), basis=[list(map(float, r)) for r in o.matrix_basis],
                                             constraints=_cons(o), tags=tags))
            agents.append(ent)
        L.add("crowd_role", f"{prefix}_{role}", recipe={"motion": mref,
                                                       "units": sorted({u for e in agents for u in
                                                                        [e["rig"], e.get("body_unit")] + e["heads"] + e["garments"]
                                                                        + [p["unit"] for p in e["prop_list"]] if u})},
              tags=tags + [role, "crowd_role"], licence=licence, source=src,
              params={"agents": agents, "yaw": CONFIG["roles"].get(role, {}).get("yaw", math.pi)},
              note=f"{len(agents)} agents of {role}; worldkit.agents.assemble() rebuilds them")
        n_rec += 1
    for cname, c in CONFIG.get("cast", {}).items():
        tag = c["body"] if isinstance(c["body"], str) else f"b{c['body']}"
        motions = {r: f"motion/{prefix}_{r}" for r in c.get("roles", ()) if r in pool}
        rig = f"rig/{prefix}_{tag}"
        rec = {"rig": rig, "body": f"body/{prefix}_{tag}", "motions": motions}
        heads = [r for r in done if r.startswith(f"head/{prefix}_{tag}_")]
        gar = [r for r in done if r.startswith(f"garment/{prefix}_{tag}_")]
        if heads:
            rec["head"] = heads[0] if len(heads) == 1 else heads
        if gar:
            rec["garments"] = gar
        if c.get("face"):
            if face_data(c["face"]):
                rec["face"] = f"face/{c['face']}"
        if all(r in done for r in (rig, rec["body"])):
            L.add("character", f"{prefix}_{cname}", recipe=rec, tags=tags + ["cast"], licence=licence, source=src,
                  params={"cast": {k: v for k, v in c.items() if k != "roles"}, "roles": list(c.get("roles", ()))},
                  note=f"the cast member {cname}: one body, head and kilt in every role he plays")
            n_rec += 1
    return {"units": n_units, "recipes": n_rec}


_UNITS = {}


def _load_unit(ref):
    if ref not in _UNITS:
        from . import library as L
        got = L.load_blend(ref)
        _UNITS[ref] = got
        for o in got.get("objects", []):                        # units are templates: not in the scene
            for c in list(o.users_collection):
                c.objects.unlink(o)
    return _UNITS[ref]


def assemble(ref, register_as=None):
    """Rebuild the agents of a crowd_role recipe (to_library) from its units alone, in a new file or project:
    rigs, bodies, heads, garments, props, actions and NLA timing. With register_as, they become LIB[role].
    Returns the collections."""
    from . import library as L
    it = L.get(ref)
    acts = {a.name: a for a in _load_unit(it["recipe"]["motion"]).get("actions", [])}
    cols = []
    for ent in it["params"]["agents"]:
        col = bpy.data.collections.new(ent["name"])
        rig = _load_unit(ent["rig"])["objects"][0].copy()
        rig.name = ent["name"]
        col.objects.link(rig)
        for bn, (loc, q) in ent.get("pose", {}).items():
            pb = rig.pose.bones.get(bn)
            if pb is not None:
                pb.rotation_mode = "QUATERNION"
                pb.location, pb.rotation_quaternion = loc, q
        rig.animation_data_create()
        for s in ent["strips"]:
            a = acts.get(s["action"]) or bpy.data.actions.get(s["action"])
            trk = rig.animation_data.nla_tracks.new()
            st = trk.strips.new(a.name, int(s["start"]), a)
            st.blend_type = s["blend"]
            st.action_frame_start, st.action_frame_end = s["a0"], s["a1"]
            st.scale, st.repeat = s["scale"], s["repeat"]
            st.extrapolation = s["extrapolation"]
            if hasattr(st, "action_slot") and a.slots and st.action_slot is None:
                st.action_slot = a.slots[0]
        for r in [ent.get("body_unit")] + ent.get("heads", []) + ent.get("garments", []):
            if not r:
                continue
            o = _load_unit(r)["objects"][0].copy()
            col.objects.link(o)
            o.parent = rig
            for m in o.modifiers:
                if m.type == "ARMATURE":
                    m.object = rig
        named = {}

        def _place(o, e):                                # parent (rig, one of its bones or an empty), basis, constraints
            o.parent = named.get(e.get("parent")) or rig
            if o.parent == rig and e.get("bone") and e.get("parent_type", "BONE") == "BONE":
                o.parent_type = "BONE"
                o.parent_bone = e["bone"]
            o.matrix_parent_inverse = Matrix.Identity(4)
            if e.get("basis"):
                o.matrix_basis = Matrix(e["basis"])
            else:
                o.location = e["loc"]
        for e in ent.get("empties", []):
            t = bpy.data.objects.new(e["name"], None)
            col.objects.link(t)
            t.empty_display_size = e["size"]
            named[e["name"]] = t
        for e in ent.get("empties", []):
            _place(named[e["name"]], e)

        def _constrain(o, cons):
            for k in cons or ():
                c = o.constraints.new(k["type"])
                c.target = rig if k["target"] == "rig" else named.get(k["target"])
                if k.get("track_axis") and hasattr(c, "track_axis"):
                    c.track_axis = k["track_axis"]
        for e in ent.get("empties", []):
            _constrain(named[e["name"]], e.get("constraints"))
        for p in ent.get("prop_list", []):
            o = bpy.data.objects.new(p["name"], _load_unit(p["unit"])["objects"][0].data)
            col.objects.link(o)
            _place(o, p)
            _constrain(o, p["constraints"])
            for k, v in (p.get("tags") or {}).items():
                o[k] = v
        for k, v in ent.get("props", {}).items():
            col[k] = v
        col["kind"], col["body"] = ent.get("kind", ""), ent["body"]
        cols.append(col)
    if register_as:
        register(register_as, [c for c in cols if c.get("look") is None], it["params"].get("yaw", math.pi))
        LOOKS[register_as] = [c for c in cols if c.get("look") is not None]
    return cols


# ---------------------------------------------------------------- level of detail (GPU scene sync)
# Every distinct agent re-skins its meshes each frame and Cycles re-syncs them: scene sync grew ~2.4 s per million
# deforming vertices (pyramid, 2026-12-04: shot E, 494 agents x 17.2k vertices = 23.7 s a frame for 0.9 s of GPU).
# People small on screen skin a decimated copy instead: same rig, same animation, same props, a fraction of the
# vertices. Tiers by the largest on-screen height over the shot (pixels of a 1920-high frame).
LOD_TIERS = ((220.0, None), (70.0, 0.25), (0.0, 0.08))   # (min height px, decimate ratio: None = full)
LOD_SAMPLES = 6                                          # frames sampled across the shot
LOD_MIN_VERTS = 400                                      # smaller skinned parts (props, eyes) stay as they are
PERSON_H = 1.75


def _lod_mesh(me, ratio):
    """A decimated copy of skinned mesh data (vertex groups, UVs, materials kept), shared by every agent of it."""
    name = f"{me.name}~lod{int(round(ratio * 100))}"
    got = bpy.data.meshes.get(name)
    if got is not None:
        return got
    tmp = bpy.data.objects.new("_wk_lod_tmp", me)
    bpy.context.scene.collection.objects.link(tmp)
    try:
        mod = tmp.modifiers.new("lod", "DECIMATE")
        mod.ratio = ratio
        dg = bpy.context.evaluated_depsgraph_get()
        new = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)
    new.name = name
    return new


def lod_collection(col, ratio):
    """The agent `col` with its skinned meshes decimated to `ratio` (cached per collection and ratio). The rig,
    props and hook targets are the same objects (linked into both collections), so hooks, ropes and props follow."""
    name = f"{col.name}~L{int(round(ratio * 100))}"
    got = bpy.data.collections.get(name)
    if got is not None:
        return got
    new = bpy.data.collections.new(name)
    for k in col.keys():
        new[k] = col[k]
    new["lod"] = ratio
    new["lod_of"] = col.name
    new.instance_offset = col.instance_offset
    for ob in col.objects:
        skinned = ob.type == "MESH" and any(m.type == "ARMATURE" for m in ob.modifiers)
        if skinned and len(ob.data.vertices) > LOD_MIN_VERTS:
            lo = ob.copy()
            lo.data = _lod_mesh(ob.data, ratio)
            lo.name = f"{ob.name}~L{int(round(ratio * 100))}"
            if "wk_anchor_idx" in lo:                    # vertex indices of the full mesh: the garment QA (peopleqa
                del lo["wk_anchor_idx"]                  # drift) falls back to the decimated "ag_hem" attribute
            new.objects.link(lo)
        else:
            new.objects.link(ob)
    for ch in col.children:
        new.children.link(ch)
    return new


def screen_heights(scene, instances, camera=None, samples=LOD_SAMPLES, height=None):
    """{instance name: largest on-screen height (px of a 1920-high frame) over `samples` frames of the shot},
    0 when never in frame (10 % margin). height(instance) -> metres (default: a person, PERSON_H)."""
    from bpy_extras.object_utils import world_to_camera_view
    cam = camera or scene.camera
    out = {e.name: 0.0 for e in instances}
    if cam is None or not instances:
        return out
    f0, f1 = scene.frame_start, scene.frame_end
    n = max(1, samples)
    frames = sorted({int(round(f0 + (f1 - f0) * k / max(1, n - 1))) for k in range(n)})
    keep = scene.frame_current
    for f in frames:
        scene.frame_set(f)
        for e in instances:
            M = e.matrix_world
            feet = M.translation
            head = M @ Vector((0.0, 0.0, height(e) if height else PERSON_H))
            a, b = world_to_camera_view(scene, cam, feet), world_to_camera_view(scene, cam, head)
            if a.z <= 0 and b.z <= 0:
                continue
            if not any(-0.1 <= p.x <= 1.1 and -0.1 <= p.y <= 1.1 and p.z > 0 for p in (a, b)):
                continue
            h = abs(b.y - a.y) * 1920.0
            if h > out[e.name]:
                out[e.name] = h
    scene.frame_set(keep)
    return out


def apply_lod(scene=None, camera=None, tiers=LOD_TIERS, samples=LOD_SAMPLES, log_=None):
    """Swap every agent instance (instance empties showing a library collection) to the level of detail its
    largest on-screen height asks for (tiers: [(min px, ratio)], first match). WORLDKIT_AGENT_LOD=0 skips it.
    Returns {"instances", "per_tier": [counts], "verts_before", "verts_after"} (deforming vertices of the
    distinct collections shown)."""
    say = log_ or log
    sc = scene or bpy.context.scene
    if os.environ.get("WORLDKIT_AGENT_LOD", "1") == "0":
        return {}
    insts = [o for o in sc.objects if o.instance_type == "COLLECTION" and o.instance_collection is not None
             and o.instance_collection.get("kind") is not None and o.instance_collection.get("lod") is None]
    if not insts:
        return {}
    hs = screen_heights(sc, insts, camera, samples)

    def deform_verts(cols):
        return sum(len(o.data.vertices) for c in cols for o in c.objects
                   if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers))

    before = {e.instance_collection for e in insts}
    per = [0] * len(tiers)
    for e in insts:
        h = hs.get(e.name, 0.0)
        t = next((i for i, (px, _) in enumerate(tiers) if h >= px), len(tiers) - 1)
        per[t] += 1
        ratio = tiers[t][1]
        if ratio is not None:
            e.instance_collection = lod_collection(e.instance_collection, ratio)
            e["lod_px"] = round(h, 1)
    after = {e.instance_collection for e in insts}
    rep = {"instances": len(insts), "per_tier": per, "verts_before": deform_verts(before),
           "verts_after": deform_verts(after)}
    say(f"LOD: {len(insts)} people by on-screen height {[t[0] for t in tiers]} px -> {per}; deforming vertices "
        f"{rep['verts_before'] / 1e6:.2f} M -> {rep['verts_after'] / 1e6:.2f} M")
    sc["wk_agent_lod"] = json.dumps(rep)
    return rep
