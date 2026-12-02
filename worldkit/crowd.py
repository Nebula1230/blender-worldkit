"""Crowds of distinct, dressed, mocap-animated MPFB people.

    from worldkit import crowd
    CLIPS = {"walk": crowd.Clip("07_01", loop=True), "lift": crowd.Clip("26_10", root_motion=False)}
    rigs = crowd.populate([(x, y, yaw, "walk"), ...], CLIPS, frame_end=240, seed=4)
    lib = crowd.agents(CLIPS, n_bodies=6, phases=4)                 # thousands of people:
    crowd.instance([(x, y, yaw, "walk"), ...], lib)                  # instanced agents

Every person is a different MPFB random character (seeded), plays its clip at a random
phase and a slightly different speed, so no two people move in sync.
"""
import math
import os
import random
from dataclasses import dataclass

import bpy

from . import config, mocap, people

CMU = config.CMU
CACHE = config.MOCAP_CACHE


@dataclass
class Clip:
    bvh: str                 # CMU id like "07_01" or a path to any cmu-named BVH
    loop: bool = True        # repeat until frame_end (root motion accumulates for walks)
    root_motion: bool = True  # False keeps the person on their spot (work/idle clips)
    speed: tuple = (0.9, 1.1)

    @property
    def path(self):
        return self.bvh if os.path.sep in self.bvh else os.path.join(CMU, f"{self.bvh}.bvh")


def ground_z(ground, x, y, default=0.0):
    """Height of `ground` (evaluated, world space) under (x, y)."""
    if ground is None:
        return default
    from mathutils import Vector
    dg = bpy.context.evaluated_depsgraph_get()
    inv = ground.matrix_world.inverted()
    o = inv @ Vector((x, y, 1e4))
    d = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
    hit, loc, *_ = ground.evaluated_get(dg).ray_cast(o, d)
    return (ground.matrix_world @ loc).z if hit else default


def populate(placements, clips, frame_end=240, seed=0, collection_name="Crowd",
             subdiv=False, outfits="casual,work,sport", ground=None):
    """placements: iterable of (x, y, yaw_deg, clip_key). Returns the list of rigs.

    ground: optional mesh object; each person starts at its surface height (walkers keep
    that height while moving, so keep walk paths on gentle terrain).
    """
    col = bpy.data.collections.new(collection_name)
    bpy.context.scene.collection.children.link(col)
    spec = people.default_spec(subdiv=subdiv, outfits=outfits)
    rng = random.Random(seed)
    loaded = {key: mocap.load_clip(clips[key].path, cache_dir=CACHE)
              for key in {p[3] for p in placements}}
    rigs = []
    for i, (x, y, yaw, key) in enumerate(placements):
        c = clips[key]
        clip = loaded[key]
        rig = people.make_person(seed * 1000 + i, location=(x, y, ground_z(ground, x, y)), yaw_deg=yaw, spec=spec,
                                 collection=col, subdiv=subdiv)
        n = len(clip["frames"])
        speed = rng.uniform(*c.speed)
        phase = rng.randint(0, max(0, n - 2)) if c.loop else rng.randint(0, max(0, n // 3))
        mocap.apply_clip(rig, clip, frame_start=1 - int(phase / speed), speed=speed,
                         loop_to=frame_end if c.loop else None, root_motion=c.root_motion)
        rig["worldkit_clip"] = clip["name"]
        rigs.append(rig)
    return rigs


# ---------------------------------------------------------------- instanced crowds (GPU scale)
# populate() builds one full MPFB character per person (~5 s, ~30 MB each): fine for the 10-200
# people near the camera. For thousands, build a small library of animated *agents* once and
# show them through collection instances: Cycles keeps one BVH per agent and every instance of
# it is nearly free, so a 3,000-person crowd costs about as much as its library.

def _copy_character(rig, collection, name):
    """Shallow copy of an MPFB character: new armature object + child objects sharing mesh data."""
    new_rig = rig.copy()
    new_rig.name = name
    new_rig.animation_data_clear()
    collection.objects.link(new_rig)
    for child in rig.children:
        c = child.copy()                       # mesh data stays shared
        c.parent = new_rig
        for m in c.modifiers:
            if m.type == "ARMATURE":
                m.object = new_rig
        collection.objects.link(c)
    return new_rig


def agents(clips, n_bodies=6, phases=4, frame_end=240, seed=0, subdiv=False,
           outfits="casual,work,sport", spec=None, name="Agents"):
    """Library of animated agents: n_bodies distinct people x every clip x `phases` time offsets.

    clips: {key: Clip}. Only n_bodies characters are built (MPFB); every (clip, phase) is a
    shallow copy with its own baked action. spec: an MPFB randomizer spec (people.default_spec)
    for custom clothing. Returns {clip_key: [collection, ...]}. The collections are not linked
    to the scene: they render only through instance().
    """
    rng = random.Random(seed)
    spec = spec or people.default_spec(subdiv=subdiv, outfits=outfits)
    loaded = {k: mocap.load_clip(c.path, cache_dir=CACHE) for k, c in clips.items()}
    work = bpy.data.collections.new(f"{name}_bodies")
    bpy.context.scene.collection.children.link(work)
    bodies = [people.make_person(seed * 1000 + b, spec=spec, collection=work, subdiv=subdiv)
              for b in range(n_bodies)]
    lib = {}
    for key, c in clips.items():
        clip = loaded[key]
        n = len(clip["frames"])
        lib[key] = []
        for b, body in enumerate(bodies):
            for ph in range(phases):
                col = bpy.data.collections.new(f"{name}_{key}_{b}_{ph}")
                rig = _copy_character(body, col, f"{name}_{key}_{b}_{ph}")
                speed = rng.uniform(*c.speed)
                phase = int((ph + rng.random() * 0.8) * n / phases)
                mocap.apply_clip(rig, clip, frame_start=1 - int(phase / speed), speed=speed,
                                 loop_to=frame_end if c.loop else None, root_motion=c.root_motion)
                rig["worldkit_clip"] = clip["name"]
                lib[key].append(col)
    # the source bodies are only templates: take them out of the scene
    bpy.context.scene.collection.children.unlink(work)
    return lib


def instance(placements, library, seed=0, ground=None, scale_jitter=0.04, collection_name="CrowdInstances"):
    """Place agents: placements = (x, y, yaw_deg, clip_key). Returns the instance empties.

    Each placement picks a random agent of its clip (random body and phase), so neighbours
    never move in sync. ground: start height from this mesh (walkers keep it).
    """
    import math
    rng = random.Random(seed)
    col = bpy.data.collections.new(collection_name)
    bpy.context.scene.collection.children.link(col)
    out = []
    for i, (x, y, yaw, key) in enumerate(placements):
        e = bpy.data.objects.new(f"{collection_name}_{i}", None)
        e.instance_type = "COLLECTION"
        e.instance_collection = rng.choice(library[key])
        e.location = (x, y, ground_z(ground, x, y))
        e.rotation_euler = (0, 0, math.radians(yaw))
        s = 1.0 + rng.uniform(-scale_jitter, scale_jitter)
        e.scale = (s, s, s)
        e.empty_display_size = 0.3
        col.objects.link(e)
        out.append(e)
    return out


# ---------------------------------------------------------------- people never inside solids
def _solid_bvh(objs):
    from mathutils import Vector  # noqa: F401
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys = [], []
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
        verts += [M @ v.co for v in me.vertices]
        polys += [[base + i for i in p.vertices] for p in me.polygons]
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys) if polys else None


def inside_depth(bvh, p, up=200.0):
    """How deep the point p lies inside a closed solid of `bvh`: the distance up to the outermost surface straight
    above when it is seen from inside (its normal points up), else 0 (outside, or under an overhang)."""
    from mathutils import Vector
    up_v = Vector((0.0, 0.0, 1.0))
    q, last = p.copy(), None
    for _ in range(400):                                 # through every surface above: a solid built of courses
        hit = bvh.ray_cast(q, up_v, up - (q.z - p.z))   # (stacked boxes) has inner faces before its outer one
        if hit[0] is None:
            break
        last = hit
        q = hit[0] + up_v * 0.01
    if last is None or last[1].z <= 0.0:                 # the outermost surface above faces down: outside
        return 0.0
    return last[0].z - p.z


def free_spot(bvh, p, tol=0.5, step=2.0, reach=200.0, path=None):
    """The nearest point around p (same height, rings `step` m apart up to `reach`) that is not inside a solid.
    path: the person's positions over the shot (a walker): the offset must free every one of them."""
    from mathutils import Vector
    pts = list(path) if path else [p]

    def ok(off):
        return all(inside_depth(bvh, q + off + Vector((0, 0, 0.05))) <= tol and
                   inside_depth(bvh, q + off + Vector((0, 0, 1.0))) <= tol for q in pts)
    r = step
    while r <= reach:
        n = max(8, int(2 * math.pi * r / step))
        for k in range(n):
            a = 2 * math.pi * k / n
            off = Vector((r * math.cos(a), r * math.sin(a), 0.0))
            if ok(off):
                return p + off
        r += step
    return None


def _shift_xy(ob, dx, dy):
    ob.location.x += dx
    ob.location.y += dy
    ad = ob.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            if fc.data_path == "location" and fc.array_index in (0, 1):
                d = dx if fc.array_index == 0 else dy
                for kp in fc.keyframe_points:
                    kp.co[1] += d
                    kp.handle_left[1] += d
                    kp.handle_right[1] += d


def evict_buried(scene=None, classify=None, people=("people",), solids=("monument",), tol=0.8, reach=200.0,
                 frames=None, log=print):
    """People placed inside a solid (a pyramid, a wall, a house) are moved to the nearest free ground around it,
    or hidden when none is within `reach` m. Run once the shot is placed (worldkit.shot does, by default).
    classify(ob) -> class name (worldkit.passes.class_of with the project's rules); solids: classes of closed
    solids; people: classes moved. Unparented objects only (a person parented to a sledge moves with it).
    frames: the shot's frames (default the scene range): a walker is tested along its whole path (F-curves).
    Returns {"moved": n, "hidden": n, "names": [...]}."""
    from mathutils import Vector
    sc = scene or bpy.context.scene
    if classify is None:
        from . import passes
        classify = passes.class_of
    def ever_shown(o):                                    # a course that appears later (keyed visibility) counts
        if not o.hide_render:
            return True
        ad = o.animation_data
        return bool(ad and ad.action and any(fc.data_path == "hide_render" for fc in ad.action.fcurves))
    solid = [o for o in sc.objects if o.type == "MESH" and ever_shown(o) and classify(o) in solids]
    movers = [o for o in sc.objects if o.parent is None and not o.hide_render and classify(o) in people
              and o.type in ("MESH", "ARMATURE", "EMPTY")]
    if not solid or not movers:
        return {"moved": 0, "hidden": 0, "names": []}
    bvh = _solid_bvh(solid)
    if bvh is None:
        return {"moved": 0, "hidden": 0, "names": []}
    from . import track
    f0, f1 = frames or (sc.frame_start, sc.frame_end)
    samples = sorted({int(f0 + (f1 - f0) * k / 6) for k in range(7)})
    moved, hidden, names = 0, 0, []
    for o in movers:
        anim = bool(o.animation_data and o.animation_data.action)
        path = [track.matrix_at(o, f).translation.copy() for f in samples] if anim else [o.matrix_world.translation.copy()]
        if all(inside_depth(bvh, q + Vector((0, 0, 0.05))) <= tol for q in path):   # feet inside a solid by > tol
            continue
        p = path[0]
        q = free_spot(bvh, p, tol=min(tol, 0.5), step=2.0, reach=reach, path=path)
        names.append(o.name)
        if q is None:
            for x in [o] + list(o.children_recursive):
                x.hide_render = True
                x.hide_viewport = True
            o["worldkit_evicted"] = "hidden"
            hidden += 1
            continue
        _shift_xy(o, q.x - p.x, q.y - p.y)
        o["worldkit_evicted"] = "moved"
        moved += 1
    if names:
        log(f"[crowd] {moved + hidden} people were inside solids ({', '.join(solids)}): {moved} moved to free ground "
            f"around them, {hidden} hidden")
    return {"moved": moved, "hidden": hidden, "names": names}


# ---------------------------------------------------------------- people the frame edge slices (framing guard)
# Bug class: a figure near the camera cut in half by the frame edge for most of a shot (a torso, a white kilt and an
# arm at the edge: an unreadable tangle), or a body right at the lens (a blurred skin-coloured blob). A camera
# operator would step past him or the AD would move him: here he slides sideways out of frame (or fully into it).
def _person_corners(o):
    """The 8 corners (object space) of a person's bounds: an instancer's collection meshes, else its own bounds."""
    from mathutils import Vector
    lo = hi = None
    if o.type == "EMPTY" and o.instance_collection is not None:
        for m in o.instance_collection.all_objects:
            if m.type != "MESH":
                continue
            for c in m.bound_box:
                p = m.matrix_world @ Vector(c)
                lo = p.copy() if lo is None else Vector(map(min, lo, p))
                hi = p.copy() if hi is None else Vector(map(max, hi, p))
    elif o.type in ("MESH", "ARMATURE"):
        bb = [Vector(c) for c in o.bound_box]
        lo, hi = Vector(map(min, *bb)), Vector(map(max, *bb))
    if lo is None or (hi - lo).length < 0.2:
        return None
    return [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]


class _Lens:
    """The shot camera per sampled frame (F-curves, Track To): projects world points, x/y 0..1 from the top-left."""

    def __init__(self, sc, cam, frames):
        from . import track
        r = sc.render
        w, h = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
        d = cam.data
        fit = d.sensor_fit if d.sensor_fit != "AUTO" else ("HORIZONTAL" if w >= h else "VERTICAL")
        sensor, span = (d.sensor_height, h) if fit == "VERTICAL" else (d.sensor_width, w)
        self.w, self.h, self.frames, self.cam = w, h, list(frames), {}
        for f in self.frames:
            m, lens = track.camera_at(cam, f)
            self.cam[f] = (m.inverted(), m, lens / sensor * span)

    def box(self, f, pts):
        """(x0, x1, y0, y1, nearest depth, any point behind the lens) of world points at frame f."""
        inv, _, fp = self.cam[f]
        xs, ys, near, behind = [], [], 1e9, False
        for p in pts:
            q = inv @ p
            depth = -q.z
            if depth <= 0.05:
                behind = True
                continue
            near = min(near, depth)
            xs.append(0.5 + q.x * fp / depth / self.w)
            ys.append(0.5 - q.y * fp / depth / self.h)
        if not xs:
            return None
        return min(xs), max(xs), min(ys), max(ys), near, behind

    def right(self, f):
        return self.cam[f][1].to_3x3().col[0].normalized()


def _edge_rows(lens, corners_at, min_height, lens_near):
    """Per sampled frame: (state, visible share, side, depth, problem, height) for one person; problem: None, "cut"
    (sliced by the edge while >= min_height of the frame tall) or "lens" (in frame closer than lens_near m)."""
    from . import camera
    rows = []
    for f in lens.frames:
        b = lens.box(f, corners_at(f))
        if b is None:
            rows.append(("out", 0.0, None, None, None, 0.0))
            continue
        x0, x1, y0, y1, near, behind = b
        st, share = camera.edge_state((x0, x1, y0, y1))
        if behind and share > 0.0:
            st = "cut"
        side = "left" if x0 < 0 else "right" if x1 > 1 else "top" if y0 < 0 else "bottom" if y1 > 1 else None
        prob = None
        if st != "out" and near < lens_near:
            prob = "lens"
        elif st == "cut" and (y1 - y0) >= min_height:
            prob = "cut"
        rows.append((st, share, side, near, prob, y1 - y0))
    return rows


from .camera import EDGE_RULE, edge_verdict  # noqa: E402  (pure rules, tested without Blender)


def frame_edge_people(scene=None, frames=None, classify=None, people=("people",), step=3, **rule):
    """People the camera slices: bodies cut by the frame edge while big on screen (EDGE_RULE: on more than half the
    shot while >= 8 % of the frame tall, or for 0.5 s in a row while >= 25 % tall) and bodies in frame closer than
    1.5 m to the lens. Sampled every `step` frames, no frame_set (F-curves). Returns [dict(name, problem "cut" |
    "lens", share, frames, side, depth, free)]; free = unparented and not tagged wk_keep_place (clear_frame_edges
    may move it)."""
    from . import track
    rule = dict(EDGE_RULE, **rule)
    sc = scene or bpy.context.scene
    cam = sc.camera
    if cam is None:
        return []
    if classify is None:
        from . import passes
        classify = passes.class_of
    f0, f1 = frames or (sc.frame_start, sc.frame_end)
    fs = sorted(set(range(int(f0), int(f1) + 1, max(1, step))) | {int(f1)})
    dt = max(1, step) / max(1, sc.render.fps)
    lens = _Lens(sc, cam, fs)
    coarse = _Lens(sc, cam, fs[::4] or fs)
    out = []
    for o in sc.objects:
        if o.hide_render or o.type not in ("EMPTY", "ARMATURE", "MESH") or classify(o) not in people:
            continue
        if o.parent is not None and classify(o.parent) in people:
            continue                                         # a body under its own rig: the rig counts
        loc = _person_corners(o)
        if loc is None:
            continue
        mid = [(loc[0] + loc[-1]) / 2]
        near = False                                         # quick reject: never big on screen, never at the lens
        for f in coarse.frames:
            b = coarse.box(f, [track.matrix_at(o, f) @ c for c in (loc[0], loc[-1])] + [track.matrix_at(o, f) @ mid[0]])
            if b is not None and (b[3] - b[2] >= 0.5 * rule["min_height"] or b[4] < 3 * rule["lens_near"]):
                near = True
                break
        if not near:
            continue
        rows = _edge_rows(lens, lambda f: [track.matrix_at(o, f) @ c for c in loc], rule["min_height"], rule["lens_near"])
        v = edge_verdict(rows, dt, **rule)
        if v is None:
            continue
        bad = [(f, r) for f, r in zip(fs, rows) if r[4]]
        sides = [r[2] for _, r in bad if r[2]]
        out.append(dict(name=o.name, problem=v, share=round(len(bad) / len(fs), 2),
                        frames=[f for f, r in bad if r[4] == v],
                        side=max(set(sides), key=sides.count) if sides else None,
                        depth=round(min(r[3] for _, r in bad if r[3] is not None), 2) if bad else None,
                        free=o.parent is None and not o.get("wk_keep_place")))
    return out


def _shift(ob, d):
    _shift_xy(ob, d.x, d.y)
    if abs(d.z) > 1e-6:
        ob.location.z += d.z
        ad = ob.animation_data
        if ad and ad.action:
            for fc in ad.action.fcurves:
                if fc.data_path == "location" and fc.array_index == 2:
                    for kp in fc.keyframe_points:
                        kp.co[1] += d.z
                        kp.handle_left[1] += d.z
                        kp.handle_right[1] += d.z


def clear_frame_edges(scene=None, frames=None, classify=None, people=("people",), solids=("monument",),
                      ground=("ground", "monument"), reach=8.0, step=0.5, space=0.6, log=print, sample=3, **kw):
    """Move every free person frame_edge_people() reports sideways (along the camera's right axis at his worst
    frame, out of frame first, then into it) by the smallest step that clears the EDGE_RULE (no long slice by the
    edge while big, never at the lens), not inside a solid, `space` m clear of the others, then back onto the
    ground under him (a drop over 2.5 m is refused: a bench, a wall). worldkit.shot runs it after the camera
    (cfg "clear_edges": False turns it off). Returns {"moved": n, "kept": [names left as they were]}."""
    from mathutils import Vector
    from . import track
    sc = scene or bpy.context.scene
    if classify is None:
        from . import passes
        classify = passes.class_of
    rule = dict(EDGE_RULE, **kw)
    rows = frame_edge_people(sc, frames, classify, people, step=sample, **rule)
    if not rows:
        return {"moved": 0, "kept": []}
    f0, f1 = frames or (sc.frame_start, sc.frame_end)
    fs = sorted(set(range(int(f0), int(f1) + 1, max(1, sample))) | {int(f1)})
    dt = max(1, sample) / max(1, sc.render.fps)
    lens = _Lens(sc, sc.camera, fs)
    mh, ln = rule["min_height"], rule["lens_near"]
    solid = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and classify(o) in solids]
    sbvh = _solid_bvh(solid) if solid else None
    gobs = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and classify(o) in ground]
    gbvh = _solid_bvh(gobs) if gobs else None
    others = [o for o in sc.objects if not o.hide_render and o.type in ("EMPTY", "ARMATURE", "MESH")
              and classify(o) in people and o.parent is None]
    moved, kept = 0, []
    for r in rows:
        o = sc.objects.get(r["name"])
        if o is None or not r["free"]:
            kept.append(r["name"])
            continue
        loc = _person_corners(o)
        mats = {f: track.matrix_at(o, f) for f in fs}
        worst = r["frames"][len(r["frames"]) // 2] if r["frames"] else fs[len(fs) // 2]
        right = lens.right(worst if worst in lens.cam else fs[0])
        right.z = 0.0
        if right.length < 1e-6:
            kept.append(o.name)
            continue
        right.normalize()
        out_sign = -1.0 if r["side"] == "left" else 1.0
        base = mats[fs[0]].translation.copy()
        near = [track.matrix_at(x, fs[0]).translation for x in others if x is not o]
        done = False
        k = 1
        while not done and k * step <= reach + 1e-9:
            for sgn in (out_sign, -out_sign):
                d = right * (sgn * k * step)
                rows_d = _edge_rows(lens, lambda f: [mats[f].translation + d + (mats[f].to_3x3() @ c) for c in loc], mh, ln)
                if edge_verdict(rows_d, dt, **rule) is not None:
                    continue
                p = base + d
                if sbvh is not None and (inside_depth(sbvh, p + Vector((0, 0, 0.05))) > 0.3
                                         or inside_depth(sbvh, p + Vector((0, 0, 1.0))) > 0.3):
                    continue
                if any((Vector((q.x, q.y)) - Vector((p.x, p.y))).length < space for q in near):
                    continue
                dz = 0.0
                if gbvh is not None:
                    hit = gbvh.ray_cast(Vector((p.x, p.y, p.z + 3.0)), Vector((0, 0, -1)), 8.0)
                    if hit[0] is not None:
                        dz = hit[0].z - p.z
                if abs(dz) > 2.5:
                    continue
                _shift(o, Vector((d.x, d.y, dz)))
                o["worldkit_edge_moved"] = round(k * step * sgn, 2)
                moved += 1
                done = True
                break
            k += 1
        if not done:
            kept.append(o.name)
    log(f"[crowd] {len(rows)} people sliced by the frame edge or at the lens: {moved} moved clear"
        + (f", left as placed: {', '.join(kept[:8])}" if kept else ""))
    return {"moved": moved, "kept": kept}
