"""Shot lighting beyond the sun and sky: light cards placed from the camera, the sun and a subject, the way a
cinematographer adds a rim, a fill or a kicker on set.

    from worldkit import lighting
    lighting.card(hero_obj, kind="rim", strength=1.0)          # behind the subject, opposite the camera, sun-coloured
    lighting.card(mark_obj, kind="kicker", strength=0.6, size=0.6)
    lighting.card(crew_root, kind="fill", strength=0.5, size=6)  # soft, from the camera side, sky-coloured

kind:
  rim     an area light behind the subject (away from the camera, slightly toward the sun side), warm, small:
          a bright edge that separates the subject from the background
  fill    a big soft light from near the camera, cool (sky colour): opens the shadow side
  kicker  a small light grazing the subject from the side: texture on a surface (paint, chisel marks)
Cards are invisible to the camera and to reflections (light only), never cast shadows on their own source, and
their power scales with distance so a card means the same thing at 2 m or 20 m. Static by default; follow=True
parents the card to the subject so it moves with it.
"""
import bpy
from mathutils import Vector

KINDS = {
    "rim":    dict(power=900.0, size=1.2, color=(1.0, 0.86, 0.68), dist=4.0, up=1.2),
    "fill":   dict(power=600.0, size=5.0, color=(0.80, 0.88, 1.0), dist=6.0, up=1.5),
    "kicker": dict(power=250.0, size=0.6, color=(1.0, 0.92, 0.80), dist=1.8, up=0.3),
}


def _sun_dir(scene):
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            return (o.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()   # toward the sun
    return Vector((0.3, -0.5, 0.8)).normalized()


def _centre(obj):
    if obj.type == "MESH" and obj.data.vertices:
        cs = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        return sum(cs, Vector()) / 8.0
    return obj.matrix_world.translation.copy()


def card(subject, kind="rim", strength=1.0, size=None, color=None, scene=None, follow=False, name=None, frame=None):
    """Add one light card aimed at `subject` (an object, or a world point). Returns the light object."""
    sc = scene or bpy.context.scene
    if frame is not None:
        sc.frame_set(frame)
    bpy.context.view_layer.update()
    k = dict(KINDS[kind])
    target = Vector(subject) if not isinstance(subject, bpy.types.Object) else _centre(subject)
    cam = sc.camera.matrix_world.translation if sc.camera else target + Vector((0, -10, 2))
    to_cam = (cam - target)
    to_cam.z = 0
    to_cam = to_cam.normalized() if to_cam.length > 1e-6 else Vector((0, -1, 0))
    sun = _sun_dir(sc)
    side = Vector((-to_cam.y, to_cam.x, 0))
    if kind == "rim":                                    # behind, a little toward the sun's side
        d = (-to_cam + side * (0.35 if side.dot(sun) > 0 else -0.35)).normalized()
    elif kind == "fill":                                 # from the camera side, away from the sun
        d = (to_cam - side * (0.4 if side.dot(sun) > 0 else -0.4)).normalized()
    else:                                                # kicker: grazing from the side
        d = (side if side.dot(sun) < 0 else -side).normalized()
    dist = k["dist"]
    pos = target + d * dist + Vector((0, 0, k["up"]))
    ld = bpy.data.lights.new(name or f"card_{kind}", "AREA")
    ld.shape = "DISK"
    ld.size = size or k["size"]
    ld.energy = k["power"] * strength * (dist / 4.0) ** 2
    ld.color = color or k["color"]
    ld.use_shadow = True
    ob = bpy.data.objects.new(ld.name, ld)
    sc.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (target - pos).to_track_quat("-Z", "Y")
    ob.visible_camera = False
    ob.visible_glossy = False
    if follow and isinstance(subject, bpy.types.Object):
        mw = ob.matrix_world.copy()
        ob.parent = subject
        ob.matrix_world = mw
    print(f"[lighting] {kind} card on {getattr(subject, 'name', tuple(round(v, 1) for v in target))}: "
          f"{ld.energy:.0f} W, {ld.size:.1f} m, {dist:.1f} m away", flush=True)
    return ob
