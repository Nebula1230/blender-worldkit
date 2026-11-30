"""Crowds of distinct, dressed, mocap-animated MPFB people.

    from worldkit import crowd
    CLIPS = {"walk": crowd.Clip("07_01", loop=True), "lift": crowd.Clip("26_10", root_motion=False)}
    rigs = crowd.populate([(x, y, yaw, "walk"), ...], CLIPS, frame_end=240, seed=4)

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
