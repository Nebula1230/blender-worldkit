"""The hero object of a story ("follow one block", "follow one letter"...): build it, put it in the place of a
stand-in (a cargo, a load), make its marked face look at the camera, and register it so the shot focuses on
it and records where it appears on screen (OUT/tracks.json, for an overlay ring or label).

    from worldkit import hero, decal
    H = hero.Hero()                                             # one per shot build
    ob = H.make(builder, face="-Y", mark=dict(strokes=S, colour=(...), reveal=(4.0, 5.7)))
    ob = H.swap(stand_in, builder, toward=(0, -1, 0))           # same place, parent and size; face picked
    H.point((3.0, -18.2, 123.5))                                # or a place (its empty spot, later)
    H.finish(scene, focus=True, fstop=4.0)                      # after the camera is animated: DOF + tracks

builder(size) -> a mesh object with origin at its bottom centre and `size` = (x, y, z) extents.
"""
import bpy
from mathutils import Vector

from . import camera, decal, track


def face_toward(matrix, world_dir):
    """The box face (+X, -X, +Y, -Y in the frame of `matrix`) that looks most along `world_dir`."""
    v = matrix.to_3x3().inverted() @ Vector(world_dir)
    if abs(v.x) > abs(v.y):
        return "+X" if v.x > 0 else "-X"
    return "+Y" if v.y > 0 else "-Y"


class Hero:
    def __init__(self, name="hero"):
        self.name = name
        self.obj = None
        self.mark = None
        self.spot = None
        self.radius = None

    def make(self, builder, size, face="-Y", mark=None, name=None):
        """Build the hero with `builder(size)`; mark = dict(strokes, image_name, colour, reveal, fill, aspect)."""
        ob = builder(size)
        if ob.name not in bpy.context.scene.objects:
            bpy.context.scene.collection.objects.link(ob)
        ob.name = name or self.name
        ob["dims"] = tuple(size)
        self.obj = ob
        if mark:
            img = decal.image(mark.get("image_name", self.name + "_mark"), mark["strokes"], size=mark.get("image_size", (1024, 512)))
            m = decal.material(mark.get("material_name", self.name + "_paint"), img,
                               colour=mark.get("colour", ((0.30, 0.065, 0.03), (0.52, 0.12, 0.05))), reveal=mark.get("reveal"),
                               wear=mark.get("wear", 0.0), opacity=mark.get("opacity", 0.93))
            self.mark = decal.on_face(ob, face, size, m, name=ob.name + "_mark", fill=mark.get("fill", 0.86),
                                      aspect=mark.get("aspect", 2.0))
        return ob

    def swap(self, old, builder, face=None, toward=None, mark=None):
        """Replace `old` (same parent, place, rotation and bounds) by the hero; face from `toward` if not given."""
        if isinstance(old, str):
            old = bpy.data.objects.get(old)
        if old is None:
            print(f"[hero] {self.name}: no stand-in to replace", flush=True)
            return None
        bpy.context.view_layer.update()
        size = tuple(old.dimensions) if old.type == "MESH" else (1, 1, 1)
        if face is None:
            face = face_toward(old.matrix_world, toward or (0, -1, 0))
        ob = self.make(builder, size, face=face, mark=mark)
        ob.parent = old.parent
        ob.matrix_parent_inverse = old.matrix_parent_inverse.copy()
        ob.location = old.location.copy()
        ob.rotation_euler = old.rotation_euler.copy()
        bpy.data.objects.remove(old, do_unlink=True)
        return ob

    def point(self, p, radius=1.0):
        """Track a fixed place instead of (or as well as) the object."""
        self.spot = tuple(p)
        self.radius = radius

    def finish(self, scene=None, focus=False, fstop=5.6, track_name="block", spot_name="spot", radius=None):
        """After camera.animate: optional DOF on the mark (or the object), and the screen tracks."""
        sc = scene or bpy.context.scene
        if focus and (self.mark or self.obj) is not None:
            camera.focus_on(self.mark or self.obj, fstop=fstop)
        rep = {}
        if self.obj is not None:
            track.add(sc, track_name, self.obj, radius=radius or self.radius)
            rep[track_name] = track.check_in_frame(sc, track_name)
        if self.spot is not None:
            track.add(sc, spot_name, self.spot, radius=self.radius or 1.0)
            rep[spot_name] = track.check_in_frame(sc, spot_name)
        for k, (ok, n) in rep.items():
            print(f"[hero] {self.name}/{k}: inside the safe frame on {ok}/{n} frames", flush=True)
        return rep
