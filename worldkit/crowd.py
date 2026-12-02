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
