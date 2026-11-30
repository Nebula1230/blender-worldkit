"""Crowds of distinct, dressed, mocap-animated MPFB people.

    from worldkit import crowd
    CLIPS = {"walk": crowd.Clip("07_01", loop=True), "lift": crowd.Clip("26_10", root_motion=False)}
    rigs = crowd.populate([(x, y, yaw, "walk"), ...], CLIPS, frame_end=240, seed=4)
    lib = crowd.agents(CLIPS, n_bodies=6, phases=4)                 # thousands of people:
    crowd.instance([(x, y, yaw, "walk"), ...], lib)                  # instanced agents

Every person is a different MPFB random character (seeded), plays its clip at a random
phase and a slightly different speed, so no two people move in sync.
"""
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
