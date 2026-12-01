"""$NAME: a reel built with worldkit.shot. One project file, one function per shot, and the same build order
for every shot: setup -> shot -> after_shot -> sky -> camera -> after_camera (hero focus, screen tracks) ->
ground -> water -> detail -> scatter -> dust -> handheld -> GPU preset -> atmosphere.
job.json renders each shot with `--seg <id>`; reel.json drives the post (voice, overlay, music, edit).

Replace the placeholder world in each shot with the real one; keep what a shot returns (camera keys).
"""
import math
import os
import sys

import bpy

try:
    from worldkit import atmosphere as atmos, camera, decal, hero, shot
except ImportError:                                            # run by hand: point at the engine
    sys.path.insert(0, os.environ.get("WORLDKIT_REPO", "$REPO"))
    from worldkit import atmosphere as atmos, camera, decal, hero, shot

FPS = $FPS
SPANS = $SPANS                                                 # seconds; overlaps = in-camera transitions
# per shot: sky mood (worldkit.sky), handheld influence, camera clip, dust sources, scatter area...
CONFIG = {sid: dict(sky="golden_hour", clip_start=0.1, handheld=0.2, atmosphere="golden_hour") for sid in SPANS}
H = {}                                                         # this build's hero (worldkit.hero.Hero)

# the hero's painted mark: brush strokes in image pixels (1024 x 512, y down), painted in this order
MARK = [decal.rounded_rect(120, 900, 110, 400, 110, w=14), decal.arc(330, 255, 70, 70, w=12),
        decal.line([(520, 170), (520, 340)], 14), decal.line([(600, 255), (820, 255)], 12)]


def stone_box(size):
    """Builder for the hero: origin at the bottom centre, `size` = (x, y, z). Swap in a kit builder, e.g.
    worldkit.kits.egypt_ok.stone.block_object."""
    import bmesh
    L, D, Hh = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x, v.co.y, v.co.z = v.co.x * L, v.co.y * D, (v.co.z + 0.5) * Hh
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.02, segments=2, affect="EDGES")
    me = bpy.data.meshes.new("hero")
    bm.to_mesh(me)
    bm.free()
    m = bpy.data.materials.get("stone") or bpy.data.materials.new("stone")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.75, 0.65, 1)
    me.materials.append(m)
    return bpy.data.objects.new("hero", me)


def placeholder_world():
    """PLACEHOLDER: a ground plane and a sun (the sky stage then lights it with a photographed sky)."""
    bpy.ops.mesh.primitive_plane_add(size=2000)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 5.0
    sun.rotation_euler = (math.radians(65), 0, math.radians(140))
    bpy.context.scene.collection.objects.link(sun)


# ------------------------------------------------------------------ hooks (worldkit.shot calls them)
def setup(ctx):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx.scene.render.fps = FPS
    H["h"] = hero.Hero("hero")


def after_camera(ctx):
    H["h"].finish(ctx.scene, focus=True, fstop=4.0)           # depth of field on the mark, OUT/tracks.json


def atmosphere(ctx):
    atmos.apply(ctx.scene, preset=ctx.cfg.get("atmosphere", "golden_hour"), quality=ctx.quality, camera_far=1500)


# ------------------------------------------------------------------ shots
def make_shot(sid):
    def build_shot():
        t0, t1 = SPANS[sid]
        placeholder_world()
        H["h"].make(stone_box, (1.3, 1.0, 0.85), face="-Y", mark=dict(strokes=MARK, reveal=(t0, t0 + 1.5)))
        return [camera.key(t0, (1.2, -4.0, 1.2), (0, 0, 0.5), 35),     # (time s, camera xyz, target xyz, lens mm)
                camera.key(t1, (0.3, -1.6, 0.7), (0, 0, 0.45), 45)]
    return build_shot


SHOTS = {sid: make_shot(sid) for sid in SPANS}


def build(quality, args):                                     # worldkit/render.py contract
    return shot.run(sys.modules[__name__], quality, args)
