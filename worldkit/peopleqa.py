"""People checks on a built scene, no render: the crowd bugs a supervisor circles at dailies, caught by numbers.

    from worldkit import peopleqa
    rep = peopleqa.run(bpy.context.scene)              # {"issues": [...], "counts": {...}} (sceneqa row format)
    for i in rep["issues"]: print(i["kind"], i["object"], i["frame"], i["value"])

People are the scene's agent instances (worldkit.agents: an empty instancing a collection that holds an armature),
sampled at the first, middle and last frame (or `frames`). Checks (each issue: kind, object, frame, value, hint):
  twins        two people seen by the camera from closer than `near_m`: the same body within `twin_m`, or the
               same look (agents.signature / col["sig"]: head silhouette, skin-tone class) within `look_m`
  gesture      a role that is not a gesture role (col["gesture"], or "cheer"/"wave"/"celebrate" in its kind)
               holding both wrists above the head, or both arms spread level like a T, for more than
               `gesture_share` of its cycle: waving or dancing in a work scene
  torso        the hips-to-neck distance more than `stretch` times its rest length (a stretched, broken spine)
  inside       hips, chest or knees inside a solid object (blocks, cabins, floors, decks): ray up from the joint
               hits the inside of a face pointing up within `inside_m`: a person sunk into something
  crowding     two people whose torso or thigh capsules interpenetrate by more than `crowd_tol` m
  rope_hands   a rope role (col["rope"], or "haul" in its kind) whose two grips are farther than `rope_tol` m
               from every rope ("rope" in the object name): miming a pull with empty hands
  kilt_tilt    a hanging garment (skirt, dress, robe, cloak, loincloth: worldkit.garments wk_hang, or any mesh with
               the "ag_hem" attribute) whose top-to-hem axis leans more than `kilt_deg` off vertical: cloth stuck
               to a bent pelvis like a bucket instead of hanging
  garment_clip a garment whose vertices sink more than `clip_tol` m into its wearer's body on more than
               `clip_share` of the sampled vertices, at any sampled frame (worldkit.garments offsets and bakes)
  garment_drift a garment whose anchor (belt, yoke, crown: wk_anchor, stored at build in its anchor bone's space)
               moved more than `drift_m` m from that bone: the garment does not follow the pose (bad skinning,
               unparented cloth)
  garment_standoff a fitted garment (`fitted_kinds`: headcloth...) with more than `stand_share` of its vertices
               farther than `stand_m` off the body: a flap or band standing off the neck like a stiff plate (a bib, a
               towel) instead of lying on the body
  rigid_garment a cloth, hair or costume piece of an agent that nothing deforms or carries: no armature modifier
               with bone weights, no bone parent (directly or through an empty): it stays in the rest pose while the
               body moves (a stiff sheet hanging off the person)
  hand_prop_detached a hand-held prop (worldkit.agents hand_tag: wk_hand_prop, wk_palm, wk_grip) whose grip is more
               than `grip_tol` m from its palm at a sampled frame: a staff, brush or tool floating beside the hand
               or through the forearm (worldkit.garments.grip_gap)
Every check is pure measurement (no scene change); frame_set is restored. garment_state(col, dg) gives the
per-garment numbers (depth, share, tilt, drift, stand) of one agent at the current frame, hand_props(col, dg) the
grip gap of each hand-held prop, rigid_pieces(col) the pieces nothing deforms, for tests and reports.
"""
import math

import bpy
from mathutils import Vector

GESTURE_WORDS = ("cheer", "wave", "celebrate", "dance")
SPINE = (("Hips",), ("Neck", "Neck1"), ("Head",))
JOINTS = {"hips": ("Hips",), "chest": ("Spine1", "Spine2", "Spine"), "neck": ("Neck",), "head": ("Head",),
          "lthigh": ("LeftUpLeg",), "rthigh": ("RightUpLeg",), "lknee": ("LeftLeg",), "rknee": ("RightLeg",),
          "lhand": ("LeftHand",), "rhand": ("RightHand",), "lsh": ("LeftArm",), "rsh": ("RightArm",)}
SKIP_SOLID = ("sky", "water", "vegetation", "people")


def _rig(col):
    return next((o for o in col.all_objects if o.type == "ARMATURE"), None)


def people(scene):
    """Agent instance empties of the scene (visible in renders)."""
    out = []
    for o in scene.objects:
        if o.type == "EMPTY" and o.instance_type == "COLLECTION" and o.instance_collection is not None \
                and (not o.hide_render or _keyed_visibility(o)) and _rig(o.instance_collection) is not None:
            out.append(o)
    return out


def _keyed_visibility(o):
    """True when o's render visibility is animated (agents.person idle twins): checked frame by frame."""
    ad = o.animation_data
    return bool(ad and ad.action and any(fc.data_path == "hide_render" for fc in ad.action.fcurves))


def _bn(rig, names):
    for n in names:
        for m in (n, "mixamorig:" + n):
            if m in rig.pose.bones:
                return m
    return None


def _kind(col):
    return str(col.get("kind", col.name.split("_")[1] if col.name.count("_") >= 2 else col.name))


def _joints(e, dg, cache):
    """World positions of the main joints of instance `e` at the current frame."""
    col = e.instance_collection
    rig = _rig(col)
    if col.name not in cache:
        ev = rig.evaluated_get(dg)
        M = ev.matrix_world
        loc = {}
        for k, names in JOINTS.items():
            b = _bn(rig, names)
            if b:
                pb = ev.pose.bones[b]
                loc[k] = M @ pb.head
                if k in ("lhand", "rhand"):
                    loc[k] = M @ (pb.head + (pb.tail - pb.head) * 1.4)          # palm, not the wrist
        rest = {}
        for k, names in JOINTS.items():
            b = _bn(rig, names)
            if b:
                rest[k] = rig.data.bones[b].head_local
        cache[col.name] = (loc, rest)
    loc, rest = cache[col.name]
    W = e.matrix_world @ __import__("mathutils").Matrix.Translation(-Vector(col.instance_offset))
    return {k: W @ v for k, v in loc.items()}, rest, W.to_scale()[0]


def _seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1.dot(d1), d2.dot(d2), d2.dot(r)
    if a < 1e-9 and e < 1e-9:
        return r.length
    if a < 1e-9:
        s, t = 0.0, max(0.0, min(1.0, f / e))
    else:
        c = d1.dot(r)
        if e < 1e-9:
            t, s = 0.0, max(0.0, min(1.0, -c / a))
        else:
            b = d1.dot(d2)
            den = a * e - b * b
            s = max(0.0, min(1.0, (b * f - c * e) / den)) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, max(0.0, min(1.0, -c / a))
            elif t > 1:
                t, s = 1.0, max(0.0, min(1.0, (b - c) / a))
    return ((p1 + d1 * s) - (p2 + d2 * t)).length


CAPS = (("hips", "neck", 0.13), ("neck", "head", 0.09), ("lthigh", "lknee", 0.075), ("rthigh", "rknee", 0.075))


def _in_view(scene, cam, p):
    from bpy_extras.object_utils import world_to_camera_view
    v = world_to_camera_view(scene, cam, p)
    return v.z > 0 and -0.05 <= v.x <= 1.05 and -0.05 <= v.y <= 1.05, v.z


def _volume_only(ob):
    """True when every material of `ob` shades a volume and no surface (dust, mist, smoke boxes)."""
    ms = [sl.material for sl in getattr(ob, "material_slots", ()) if sl.material]
    if not ms:
        return False
    for m in ms:
        if not m.use_nodes or m.node_tree is None:
            return False
        out = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out is None or out.inputs["Surface"].is_linked or not out.inputs["Volume"].is_linked:
            return False
    return True


class _Solids:
    """Lazy local-space BVHs of every mesh (or mesh instance) whose bounds may hold a query point."""

    def __init__(self, scene, dg, cls):
        self.items = []
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type != "MESH":
                continue
            orig = ob.original
            par = inst.parent.original if inst.is_instance and inst.parent else None
            if any(n.startswith(("atmos", "WK_", "wk_", "AG_", "ag_")) for n in (orig.name, par.name if par else "")):
                continue
            if inst.is_instance and par is not None and par.instance_type == "COLLECTION" and \
                    par.instance_collection is not None and _rig(par.instance_collection) is not None:
                continue                                     # a person's own meshes
            if "rope" in orig.name or "kilt" in orig.name:
                continue
            c = cls(orig) or (cls(par) if par else None)
            if c in SKIP_SOLID or _volume_only(orig):
                continue
            M = inst.matrix_world.copy()
            bb = [M @ Vector(v) for v in ob.bound_box]
            lo = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
            hi = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
            self.items.append((orig.name, orig, M, lo, hi))
        self._bvh = {}
        self.dg = dg

    def bvh(self, orig):
        key = orig.name
        if key not in self._bvh:
            from mathutils.bvhtree import BVHTree
            ob = orig.evaluated_get(self.dg)
            try:
                me = ob.to_mesh()
                self._bvh[key] = BVHTree.FromPolygons([v.co.copy() for v in me.vertices],
                                                      [list(p.vertices) for p in me.polygons]) if me and me.polygons else None
                ob.to_mesh_clear()
            except RuntimeError:
                self._bvh[key] = None
        return self._bvh[key]

    def inside(self, p, reach):
        """(object name, depth) when `p` is under an up-facing face of a solid within `reach` m above it."""
        for name, ob, M, lo, hi in self.items:
            if not (lo.x <= p.x <= hi.x and lo.y <= p.y <= hi.y and lo.z <= p.z + 1e-3 and p.z < hi.z):
                continue
            t = self.bvh(ob)
            if t is None:
                continue
            Mi = M.inverted()
            q = Mi @ p
            up = (Mi.to_3x3() @ Vector((0, 0, 1))).normalized()
            hit, nrm, _, d = t.ray_cast(q, up)
            if hit is None:
                continue
            dw = (M @ hit - p).length
            if dw <= reach and (M.to_3x3() @ nrm).z > 0.2:
                return name, dw
        return None


def _hang_tilt(o, me, M):
    """Tilt (deg) of a hanging garment's top-to-hem axis: tagged garments (worldkit.garments) from where the
    hanging cloth starts (ag_hem 0..0.1), older skirts from their belt (ag_hem < 0); None if not hanging."""
    a = me.attributes.get("ag_hem")
    if a is None or (o.get("wk_garment") is not None and not o.get("wk_hang")):
        return None
    hv = [h.value for h in a.data]
    hem = [v.co for v, h in zip(me.vertices, hv) if h > 0.9]
    if o.get("wk_garment") is not None:
        top = [v.co for v, h in zip(me.vertices, hv) if 0.0 <= h <= 0.1]
    else:
        top = [v.co for v, h in zip(me.vertices, hv) if h < 0]
    if not hem or not top:
        return None
    from .garments import tilt_deg
    return tilt_deg(M @ (sum(top, Vector()) / len(top)), M @ (sum(hem, Vector()) / len(hem)))


def kilt_tilt(col, dg):
    """Degrees between the top-to-hem axis of the hanging garments in agent `col` and the vertical, at the current
    frame (None: no hanging garment)."""
    out = None
    for o in col.all_objects:
        if o.type != "MESH" or "ag_hem" not in o.data.attributes:
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        ang = _hang_tilt(o, me, ev.matrix_world)
        if ang is not None:
            out = ang if out is None else max(out, ang)
        ev.to_mesh_clear()
    return out


def _wearer(col):
    """(body mesh, [garment meshes]) of an agent / character collection: garments are tagged by worldkit.garments
    (wk_garment) or carry the "ag_hem" attribute; the body is the agbody_ mesh (or the skin-masked one)."""
    body, gs = None, []
    for o in col.all_objects:
        if o.type != "MESH" or o.data is None:
            continue
        if o.get("wk_garment") is not None or "ag_hem" in o.data.attributes:
            gs.append(o)
        elif body is None and (o.name.startswith("agbody_") or o.data.attributes.get("ag_dust") is not None):
            body = o
    return body, gs


def garment_state(col, dg, sample=2, tol=0.012, max_depth=0.15, stand_m=0.035):
    """Per garment of agent `col` at the current frame: dict(object, kind, depth (deepest vertex inside the body,
    m; a point farther than `max_depth` from the surface is never counted inside: past half a torso the nearest
    face's side is meaningless), share (of sampled vertices deeper than `tol`), tilt (deg, hanging garments, else None), drift (m from its
    anchor bone, tagged garments, else None), stand (share of sampled vertices more than `stand_m` outside the body,
    within 0.3 m)). The collection's objects must be evaluated (in the scene, or
    instanced by a visible empty)."""
    from mathutils.bvhtree import BVHTree
    body, gs = _wearer(col)
    rig = _rig(col)
    if body is None or not gs:
        return []
    evb = body.evaluated_get(dg)
    meb = evb.to_mesh()
    Mb = evb.matrix_world.copy()
    bvh = BVHTree.FromPolygons([Mb @ v.co for v in meb.vertices], [list(p.vertices) for p in meb.polygons])
    evb.to_mesh_clear()
    evr = rig.evaluated_get(dg) if rig is not None else None
    out = []
    for o in gs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        M = ev.matrix_world.copy()
        deep, n_in, n_off, n = 0.0, 0, 0, 0
        for k in range(0, len(me.vertices), max(1, sample)):
            p = M @ me.vertices[k].co
            loc, nrm, _i, d = bvh.find_nearest(p)
            if loc is None:
                continue
            n += 1
            if (p - loc).dot(nrm) < 0 and d < max_depth:
                deep = max(deep, d)
                n_in += d > tol
            elif stand_m < d < 0.3:
                n_off += 1
        dr = None
        bone = o.get("wk_anchor_bone")
        if bone and evr is not None and bone in evr.pose.bones and o.get("wk_anchor") is not None:
            idx = list(o.get("wk_anchor_idx") or ())
            if idx:                                     # the anchor vertices (solidify keeps the originals first)
                pts = [me.vertices[k].co for k in idx if k < len(me.vertices)]
            else:
                a = me.attributes.get("ag_hem")
                t = float(o.get("wk_anchor_t", 0.0))
                pts = [v.co for k, v in enumerate(me.vertices) if a is None or a.data[k].value <= t]
            if pts:
                c = M @ (sum(pts, Vector()) / len(pts))
                arm = evr.matrix_world.inverted() @ c
                local = evr.pose.bones[bone].matrix.inverted() @ arm
                from .garments import drift
                dr = drift(tuple(o["wk_anchor"]), tuple(local)) * evr.matrix_world.to_scale()[0]
        out.append(dict(object=o.name, kind=str(o.get("wk_garment", "skirt")), depth=deep, share=n_in / max(n, 1),
                        tilt=_hang_tilt(o, me, M), drift=dr, stand=n_off / max(n, 1)))
        ev.to_mesh_clear()
    return out


def hand_props(col, dg):
    """Per hand-held prop of agent `col` (tagged by worldkit.agents.hand_tag) at the current frame: dict(object,
    hand, gap): how far (m, collection space) its palm is from the prop's grip segment (garments.grip_gap)."""
    from .garments import grip_gap
    rig = _rig(col)
    if rig is None:
        return []
    evr = rig.evaluated_get(dg)
    out = []
    for o in col.all_objects:
        if o.type != "MESH" or not o.get("wk_hand_prop") or o.get("wk_grip") is None or o.get("wk_palm") is None:
            continue
        bn = o.get("wk_hand_bone")
        if bn not in evr.pose.bones:
            continue
        palm = evr.matrix_world @ (evr.pose.bones[bn].matrix @ Vector(tuple(o["wk_palm"])))
        M = o.evaluated_get(dg).matrix_world
        z0, z1, r = (float(v) for v in o["wk_grip"])
        p0, p1 = M @ Vector((0.0, 0.0, z0)), M @ Vector((0.0, 0.0, z1))
        out.append(dict(object=o.name, hand=str(o["wk_hand_prop"]),
                        gap=grip_gap(tuple(palm), tuple(p0), tuple(p1), r * M.to_scale()[0])))
    return out


def _carried(o, rig):
    """True when the rig moves `o`: bone-parented to it, or under a parent it moves (an empty on a bone)."""
    p = o
    while p is not None:
        if p.parent == rig and p.parent_type == "BONE" and p.parent_bone:
            return True
        if any(c.type in ("DAMPED_TRACK", "CHILD_OF", "COPY_TRANSFORMS", "COPY_LOCATION") and c.target is not None
               and c.target != rig for c in p.constraints):
            return True                                  # aimed at / pinned to a hand target (a planted staff)
        p = p.parent
    return False


def rigid_pieces(col):
    """Mesh pieces of agent `col` other than the body and its hand props that nothing deforms or carries: no
    armature modifier on the agent's rig with weights on its bones, and not carried by a bone (rigid_garment)."""
    rig = _rig(col)
    if rig is None:
        return []
    bones = set(rig.data.bones.keys())
    out = []
    for o in col.all_objects:
        if o.type != "MESH" or o.data is None or o.get("wk_hand_prop") or o.data.name.startswith("prop_"):
            continue
        if o.data.attributes.get("ag_dust") is not None or o.name.startswith("agbody_"):
            continue                                     # the body
        skinned = any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers) and \
            any(vg.name in bones for vg in o.vertex_groups)
        if not skinned and not _carried(o, rig):
            out.append(o.name)
    return out


def role_poses(lib, step=3, stretch=1.15):
    """Pose sanity of agent library roles, no scene: {role: dict(up, spread, stretch, frames, clip_frames)} from the
    first agent of each role (its baked action, forward kinematics): share of the cycle with both wrists above
    the head (up), with both arms spread level like a T (spread), the worst hips-to-neck stretch over rest, and
    the action frames where the arms are up (to trim a clip). lib: {role: [collection]} (worldkit.agents.LIB)."""
    from . import mocap
    out = {}
    for role, cols in sorted(lib.items()):
        if not cols:
            continue
        col = cols[0]
        rig = _rig(col)
        if rig is None or not rig.animation_data:
            out[role] = dict(up=0.0, spread=0.0, stretch=1.0, frames=0, up_frames=[], rest=True)
            continue
        st = next((s for t in rig.animation_data.nla_tracks for s in t.strips if s.blend_type == "REPLACE"), None)
        act = st.action if st else rig.animation_data.action
        if act is None:
            out[role] = dict(up=0.0, spread=0.0, stretch=1.0, frames=0, up_frames=[], rest=True)
            continue
        a0, a1 = (int(st.action_frame_start), int(st.action_frame_end)) if st else map(int, act.frame_range)
        fr = list(range(a0, max(a0 + 1, a1), step))
        names = {k: _bn(rig, v) for k, v in JOINTS.items()}
        names = {k: v for k, v in names.items() if v}
        tr = mocap.pose_track(rig, act, fr, list(set(names.values())))
        rest = {k: rig.data.bones[b].head_local for k, b in names.items()}
        up = spread = 0
        worst = 1.0
        upf = []
        for f, T in zip(fr, tr):
            j = {k: T[b].translation for k, b in names.items()}
            for k in ("lhand", "rhand"):
                if k in j:
                    b = names[k]
                    j[k] = T[b] @ Vector((0, rig.data.bones[b].length * 1.4, 0))
            if all(k in j for k in ("head", "lhand", "rhand")):
                u = j["lhand"].z > j["head"].z + 0.05 and j["rhand"].z > j["head"].z + 0.05
                up += u
                if u:
                    upf.append(f)
                if "lsh" in j and "rsh" in j:
                    spread += ((j["lhand"] - j["rhand"]).length > 1.35 and abs(j["lhand"].z - j["lsh"].z) < 0.15
                               and abs(j["rhand"].z - j["rsh"].z) < 0.15)
            if "hips" in j and "neck" in j:
                worst = max(worst, (j["neck"] - j["hips"]).length / max(1e-4, (rest["neck"] - rest["hips"]).length))
        n = max(1, len(fr))
        out[role] = dict(up=up / n, spread=spread / n, stretch=worst, frames=len(fr), up_frames=upf,
                         gesture=bool(col.get("gesture")) or any(w in role for w in GESTURE_WORDS))
    return out


def role_issues(lib, gesture_share=0.1, stretch=1.15, log=print):
    """role_poses() turned into issue rows: working roles that wave, spread their arms or stretch the spine."""
    rows = []
    for role, r in role_poses(lib, stretch=stretch).items():
        if r.get("rest"):
            rows.append(dict(kind="rest_pose", object=role, frame=None, value="no action", hint="agent at rest pose"))
            continue
        if not r["gesture"] and (r["up"] > gesture_share or r["spread"] > gesture_share):
            rows.append(dict(kind="gesture", object=role, frame=None,
                             value=f"arms up {r['up']:.0%}, T-spread {r['spread']:.0%} of the cycle "
                                   f"(up at action frames {r['up_frames'][:1]}..{r['up_frames'][-1:]})",
                             hint="trim the clip or mark the role gesture=True"))
        if r["stretch"] > stretch:
            rows.append(dict(kind="torso", object=role, frame=None, value=f"spine x{r['stretch']:.2f}",
                             hint="stretched torso in the clip / retarget"))
    for r in rows:
        log(f"PEOPLEQA role {r['kind']} {r['object']}: {r['value']}")
    return rows


def _sig(col):
    """Look signature: worldkit.agents.signature (live costume rule) when a library is configured, else the tag."""
    try:
        from . import agents
        if agents.CONFIG.get("costume"):
            return agents.signature(col)
    except Exception:                                    # noqa: BLE001
        pass
    return col.get("sig")


def run(scene=None, frames=None, twin_m=3.0, look_m=1.5, near_m=30.0, gesture_share=0.25, stretch=1.15, inside_m=2.5,
        crowd_tol=0.04, rope_tol=0.12, kilt_deg=30.0, clip_tol=0.012, clip_share=0.03, drift_m=0.05, garment_max=24,
        stand_m=0.035, stand_share=0.03, fitted_kinds=("headcloth",), grip_tol=None, max_rows=80, log=print):
    sc = scene or bpy.context.scene
    cam = sc.camera
    try:
        from . import passes
        names = sc.get("wk_class_names")
        cls = (lambda ob: list(names)[ob.pass_index] if 0 <= ob.pass_index < len(names) else None) if names \
            else passes.class_of
    except Exception:                                    # noqa: BLE001
        cls = lambda ob: None                            # noqa: E731
    ppl = people(sc)
    issues, counts = [], {}

    def add(kind, ob, frame, value, hint):
        counts[kind] = counts.get(kind, 0) + 1
        issues.append(dict(kind=kind, object=ob, frame=frame, value=value, hint=hint))

    f0, f1 = sc.frame_start, sc.frame_end
    frames = frames or sorted({f0, (f0 + f1) // 2, f1})
    keep = sc.frame_current
    ropes = [o for o in sc.objects if "rope" in o.name.lower() and o.type in ("CURVE", "MESH") and not o.hide_render]
    seen_twin, seen_pose, seen_in, seen_crowd, seen_rope, seen_kilt = set(), set(), set(), set(), set(), set()
    seen_clip, seen_drift, checked = set(), set(), {}
    seen_stand, seen_rigid, seen_grip = set(), set(), set()
    if grip_tol is None:
        from .garments import GRIP_TOL as grip_tol
    gest = {}                                            # agent collection -> (frames above head, spread, n)
    for f in frames:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cache = {}
        J = {}
        for e in ppl:
            if e.hide_render:                            # keyed visibility: not on screen at this frame
                continue
            try:
                J[e.name] = _joints(e, dg, cache)
            except Exception:                            # noqa: BLE001
                continue
        byname = {e.name: e for e in ppl}
        vis = {}
        for n, (j, _, _) in J.items():
            if cam is not None and "hips" in j:
                ok, dist = _in_view(sc, cam, j["hips"])
                vis[n] = ok and dist < near_m
        # twins and crowding: pairs through a 2-D grid
        grid = {}
        for n, (j, _, _) in J.items():
            if "hips" in j:
                h = j["hips"]
                grid.setdefault((math.floor(h.x / twin_m), math.floor(h.y / twin_m)), []).append(n)
        for (gx, gy), ns in grid.items():
            nb = [m for dx in (-1, 0, 1) for dy in (-1, 0, 1) for m in grid.get((gx + dx, gy + dy), ())]
            for a in ns:
                ja = J[a][0]
                for b in nb:
                    if b <= a:
                        continue
                    jb = J[b][0]
                    dxy = (ja["hips"].xy - jb["hips"].xy).length
                    if dxy > twin_m:
                        continue
                    ca, cb = byname[a].instance_collection, byname[b].instance_collection
                    if vis.get(a) and vis.get(b) and (a, b) not in seen_twin:
                        same = ca.get("body") is not None and ca.get("body") == cb.get("body")
                        sa, sb = _sig(ca), _sig(cb)
                        sig = dxy < look_m and sa is not None and sa == sb
                        if same or sig:
                            seen_twin.add((a, b))
                            add("twins", f"{a} / {b}", f, f"{'body ' + str(ca.get('body')) if same else 'look ' + str(sa)}"
                                f" at {dxy:.1f} m", "neighbours share a body or look: pick by look signature, more variants")
                    if dxy < 1.6 and (a, b) not in seen_crowd:
                        worst = 0.0
                        for pa, qa, ra in CAPS:
                            if pa not in ja or qa not in ja:
                                continue
                            for pb, qb, rb in CAPS:
                                if pb not in jb or qb not in jb:
                                    continue
                                pen = ra + rb - _seg_dist(ja[pa], ja[qa], jb[pb], jb[qb])
                                worst = max(worst, pen)
                        if worst > crowd_tol:
                            seen_crowd.add((a, b))
                            add("crowding", f"{a} / {b}", f, f"{worst * 100:.0f} cm", "bodies interpenetrate: space "
                                "people by their footprint (agents.footprint)")
        # per person: gesture, torso, inside, rope
        solids = None
        rope_pts = None
        for n, (j, rest, s) in J.items():
            e = byname[n]
            col = e.instance_collection
            kind = _kind(col)
            # gesture (per agent collection, accumulated over frames)
            if "head" in j and "lhand" in j and "rhand" in j:
                up = j["lhand"].z > j["head"].z + 0.05 and j["rhand"].z > j["head"].z + 0.05
                spread = ("lsh" in j and "rsh" in j and (j["lhand"] - j["rhand"]).length > 1.35 * s
                          and abs(j["lhand"].z - j["lsh"].z) < 0.15 * s and abs(j["rhand"].z - j["rsh"].z) < 0.15 * s)
                g = gest.setdefault(col.name, [0, 0, 0, n, kind])
                g[0] += up
                g[1] += spread
                g[2] += 1
            # torso stretch
            if "hips" in j and "neck" in j and "hips" in rest and "neck" in rest and col.name not in seen_pose:
                r = (j["neck"] - j["hips"]).length / max(1e-4, (rest["neck"] - rest["hips"]).length * s)
                if r > stretch:
                    seen_pose.add(col.name)
                    add("torso", n, f, f"{kind} spine x{r:.2f}", "stretched torso: bad retarget / IK on this clip")
            # inside solids
            if n not in seen_in and vis.get(n, cam is None):
                if solids is None:
                    solids = _Solids(sc, dg, cls)
                for k in ("hips", "chest", "lknee", "rknee"):
                    if k not in j:
                        continue
                    hit = solids.inside(j[k], inside_m)
                    if hit:
                        seen_in.add(n)
                        add("inside", n, f, f"{kind} {k} in {hit[0]} ({hit[1]:.2f} m under its top)",
                            "sunk into an object: place on its top or outside it (agents.clear_spot)")
                        break
            # rope grips
            is_rope = col.get("rope") or "haul" in kind
            if is_rope and ropes and n not in seen_rope and "lhand" in j and "rhand" in j:
                if rope_pts is None:
                    rope_pts = []
                    for rp in ropes:
                        ev = rp.evaluated_get(dg)
                        try:
                            me = ev.to_mesh()
                        except RuntimeError:
                            continue
                        if me is not None:
                            rope_pts += [ev.matrix_world @ v.co for v in me.vertices]
                        ev.to_mesh_clear()
                near = [p for p in rope_pts if (p - j["hips"]).length < 2.5] if "hips" in j else rope_pts
                gap = max(min(((p - j[h]).length for p in near), default=9.9) for h in ("lhand", "rhand"))
                if gap > rope_tol:
                    seen_rope.add(n)
                    add("rope_hands", n, f, f"{kind} hand {gap:.2f} m from the nearest rope",
                        "build the rope through rope_points() and hook_rope()")
            # kilt
            if col.name not in seen_kilt and vis.get(n, False):
                seen_kilt.add(col.name)
                t = kilt_tilt(col, dg)
                if t is not None and t > kilt_deg:
                    add("kilt_tilt", n, f, f"{kind} skirt {t:.0f} deg off vertical", "skirt rigid on the pelvis: "
                        "bake it hanging (mocap.bake_skirt hang=)")
            # garments: in the body, or not following the pose (every sampled frame, one agent once per frame)
            key = (col.name, f)
            if vis.get(n, False) and key not in checked and (col.name in checked.values() or
                                                             len(set(checked.values())) < garment_max):
                checked[key] = col.name
                try:
                    rows = garment_state(col, dg, tol=clip_tol, stand_m=stand_m)
                except Exception:                    # noqa: BLE001
                    rows = []
                for r in rows:
                    if r["share"] > clip_share and (col.name, r["object"]) not in seen_clip:
                        seen_clip.add((col.name, r["object"]))
                        add("garment_clip", n, f, f"{kind} {r['kind']} {r['share']:.0%} of it in the body "
                            f"(deepest {r['depth'] * 100:.1f} cm)", "garment through the body: more offset / "
                            "ease, colliders on the sway (worldkit.garments)")
                    if r["drift"] is not None and r["drift"] > drift_m and (col.name, r["object"]) not in seen_drift:
                        seen_drift.add((col.name, r["object"]))
                        add("garment_drift", n, f, f"{kind} {r['kind']} {r['drift'] * 100:.0f} cm off its anchor bone",
                            "garment does not follow the pose: skin it like the body / parent it to the rig")
                    if r["kind"] in fitted_kinds and r.get("stand", 0.0) > stand_share \
                            and (col.name, r["object"]) not in seen_stand:
                        seen_stand.add((col.name, r["object"]))
                        add("garment_standoff", n, f, f"{kind} {r['kind']} {r['stand']:.0%} of it more than "
                            f"{stand_m * 100:.1f} cm off the body", "a stiff flap or band off the body: lay it on the "
                            "body surface and skin it like the body under it (worldkit.garments head_shell flap)")
                if col.name not in seen_rigid:
                    seen_rigid.add(col.name)
                    for piece in rigid_pieces(col):
                        add("rigid_garment", n, f, f"{kind} {piece}", "a piece nothing deforms or carries: skin it "
                            "(armature modifier + bone weights) or parent it to a bone")
                try:
                    grips_ = hand_props(col, dg)
                except Exception:                    # noqa: BLE001
                    grips_ = []
                s_ = J[n][2]
                for r in grips_:
                    if r["gap"] * s_ > grip_tol and (col.name, r["object"]) not in seen_grip:
                        seen_grip.add((col.name, r["object"]))
                        add("hand_prop_detached", n, f, f"{kind} {r['object']} {r['gap'] * s_ * 100:.0f} cm from the "
                            f"{r['hand']} palm", "the prop does not follow the hand: bone-parent it at the grip "
                            "(worldkit.agents hand modes, costume prop_grip)")
    for name, (up, spread, nfr, who, kind) in gest.items():
        col = bpy.data.collections.get(name)
        allowed = (col is not None and col.get("gesture")) or any(w in kind for w in GESTURE_WORDS)
        if allowed or not nfr:
            continue
        if up / nfr > gesture_share or spread / nfr > gesture_share:
            add("gesture", who, None, f"{kind} ({name}): arms up {up}/{nfr}, T-spread {spread}/{nfr} samples",
                "a gesture clip on a working role: change the role's clip or the pose map")
    sc.frame_set(keep)
    counts["people"] = len(ppl)
    issues = issues[:max_rows]
    log(f"PEOPLEQA {len(ppl)} people: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if k != "people")
                                          or "clean"))
    return dict(issues=issues, counts=counts)
