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
import math

import bpy
from mathutils import Vector

# spread (deg): the card's beam (Cycles area-light spread): a card lights its subject, not a pool on the set around it
KINDS = {
    "rim":    dict(power=900.0, size=1.2, color=(1.0, 0.86, 0.68), dist=4.0, up=1.2, spread=60.0),
    "fill":   dict(power=600.0, size=5.0, color=(0.80, 0.88, 1.0), dist=6.0, up=1.5, spread=120.0),
    "kicker": dict(power=250.0, size=0.6, color=(1.0, 0.92, 0.80), dist=1.8, up=0.3, spread=40.0),
}


def _sun_dir(scene):
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            return (o.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()   # toward the sun
    return Vector((0.3, -0.5, 0.8)).normalized()


def _clear_place(sc, subject, target, d, dist, up):
    """The card's place: `dist` m from the target along `d` (+ `up`), turned about the vertical (0, +-30, +-60,
    +-90 deg, then the opposite side) to the first place whose beam reaches the subject unobstructed and is not
    inside anything: a card behind a person or in a wall lights the person or the set, not its subject."""
    from mathutils import Matrix
    try:
        dg = bpy.context.evaluated_depsgraph_get()
    except Exception:                                    # noqa: BLE001
        return target + d * dist + Vector((0, 0, up))
    own = ({subject, subject.parent} | set(subject.children_recursive)) if isinstance(subject, bpy.types.Object) else set()
    first = None
    for a in (0, 30, -30, 60, -60, 90, -90, 180, 150, -150):
        dd = Matrix.Rotation(math.radians(a), 3, "Z") @ d
        pos = target + dd * dist + Vector((0, 0, up))
        first = first or pos
        v = target - pos
        hit = sc.ray_cast(dg, pos, v.normalized(), distance=max(v.length - 0.05, 0.0))
        if hit[0] and hit[4] is not None and hit[4] not in own and getattr(hit[4], "original", None) not in own:
            continue                                     # something stands in the beam
        inside = sc.ray_cast(dg, pos, Vector((0, 0, -1)), distance=0.02)
        if inside[0]:
            continue
        return pos
    return first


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
    pos = _clear_place(sc, subject, target, d, dist, k["up"])
    ld = bpy.data.lights.new(name or f"card_{kind}", "AREA")
    ld.shape = "DISK"
    ld.size = size or k["size"]
    ld.energy = k["power"] * strength * (dist / 4.0) ** 2
    ld.color = color or k["color"]
    ld.use_shadow = True
    if hasattr(ld, "spread"):
        ld.spread = math.radians(k.get("spread", 180.0))
    ob = bpy.data.objects.new(ld.name, ld)
    if isinstance(subject, bpy.types.Object):
        ob["worldkit_card_subject"] = subject.name        # sceneqa light_spill: what this card is for
    sc.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (target - pos).to_track_quat("-Z", "Y")
    ob.visible_camera = False
    ob.visible_glossy = False
    ob["worldkit_card_dist"] = dist                       # sceneqa light_card_off: where the card must stay
    if follow and isinstance(subject, bpy.types.Object):
        bpy.context.view_layer.update()                   # matrix_world is stale until then: the card would jump
        mw = ob.matrix_world.copy()                       # to the subject's origin (a lamp in the wall's foot)
        ob.parent = subject
        ob.matrix_world = mw
    print(f"[lighting] {kind} card on {getattr(subject, 'name', tuple(round(v, 1) for v in target))}: "
          f"{ld.energy:.0f} W, {ld.size:.1f} m, {dist:.1f} m away", flush=True)
    return ob
