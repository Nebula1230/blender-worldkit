"""Scene checks after every build, no render: the bugs a supervisor would circle at dailies, caught by numbers.

    from worldkit import sceneqa
    rep = sceneqa.run(bpy.context.scene, frames=None)     # -> {"issues": [...], "counts": {...}}
    sceneqa.write(out_dir, rep)                           # OUT/sceneqa.json (+ a summary line in the build log)

Checks (each issue: kind, object, frame, value, hint):
  floating / sunk   people and props (unparented collection instances and meshes classed people/props/hero)
                    whose base is more than `tol_m` above or below the ground under them (ground = objects classed
                    ground or monument, one BVH), sampled at the first, middle and last frame; and props scattered
                    as instance points (worldkit.instancing) more than 0.3 m off the surface under them
  missing_image     image textures whose file is missing or unreadable (they render pink)
  plain_material    visible meshes with no material, or a Principled BSDF left at Blender's default grey/white
                    with nothing linked to Base Color (an unfinished placeholder)
  emissive_visible  emissive materials on camera-visible objects (lamps, glows, light cards left visible)
  buried            people and props more than `bury_m` inside a solid (classed monument: a pyramid, a wall): placed
                    in its footprint (a placement bug, not a foot offset); deeper under the terrain stays "sunk"
  camera_inside     the camera inside a solid object's bounds (near-plane cuts; objects tagged wk_enclosure, a room or
                    corridor the camera moves through, are skipped) or inside a volume whose optical
                    depth along the view exceeds `od_max` (a white-out), sampled frames
  volume_edge       volumes with a hard boundary (a constant or noise-only density in a box): their box outline
                    shows. worldkit.volumes tags its soft volumes (edge falloff or ellipsoids)
  sky_mood          the photographed sky breaks its mood's rules (worldkit.sky: cloudy "golden hour"...)
  sky_fill          the sky's fill light above sky.MAX_FILL x the sun (a hazy photo multiplied up: washed out)
  light_strobe      the sun (lamp or Nishita sky node) swings back and forth or jumps during the shot
  dof_miniature     a far focus (deep-focus shot) with an aperture that blurs the horizon or the near ground:
                    the tilt-shift miniature look (worldkit.camera DOF_RULE)
  motion_smear      the nearest ground smears more than SMEAR_RULE max_px during the shutter
  subject_occluded  people or props between the lens and the shot's subject (the focus object: a hero's mark),
                    ray tests on sampled points of it
  subject_cut       a subject listed in the shot (scene["worldkit_subjects"]) not whole in frame
  light_card_off    a light card no longer at its placed distance from its subject (it jumped when parented)
  light_spill       a light card (area, spot, point) lights another surface in frame > 2x more than its subject
  light_buried      a light (point, spot, area) inside a solid: most of the rays it sends leave through faces seen
                    from behind, all of one object (a slot light inside the column that fills the slot: the pillar
                    tide review, 2026-12-07). Volumes, wk_enclosure rooms, clear glass and the light's own fitting
                    (its parents) and shadowless meshes (a flame) are looked through
  mirrored_light    a bare area light (glossy-visible, not tagged wk_fixture) straight above a wk_glossy mirror
                    (still water, a polished floor): its reflection reads as a floating white card
  hero_framing      the hero's screen track leaves the safe frame (camera.finalize numbers)
  volume_veil       one volume veils > 20 % of the frame with optical depth > 0.3 (a sheet, a disc, "glass")
  haze_dense        the volumes' mean optical depth along the view is above 0.35 (milky veil, grey shadows)
  horizon_centre    the horizon sits mid-frame on most frames (rule of thirds); scene["worldkit_horizon"] (cfg
                    "horizon" in worldkit.shot) = "centre"/"free" accepts it, a number asks for that height instead
  horizon_off       the horizon more than 0.08 away from the height the shot asks for (cfg "horizon": 0.33...)
  people_cut        a person sliced by the frame edge while >= 8 % of the frame tall, on more than half the shot
                    (worldkit.crowd.frame_edge_people; shot.run moves free people clear: crowd.clear_frame_edges)
  people_at_lens    a person in frame closer than 1.5 m to the lens (a blurred skin-coloured blob)
  props_at_lens     scattered props (instance points) within 2.5 m of the camera path (shot.run hides them)
  moving_at_lens    a small moving mesh (debris of a burst, a lifted book, a floating lamp) within 0.3 m of
                    the lens on a sampled frame (every 4th): a blurred blob across the frame
  few_people        fewer readable people (>= `person_px` tall, in frame) than the shot asks for
                    (scene["worldkit_min_people"]); counts per sampled frame are always reported
The report also carries the camera per frame (position, view direction, lens), so `compare_cameras` /
`python3 -m worldkit.sceneqa overlap OUT_A OUT_B` checks that two shots sharing an in-camera transition match.
Classes come from worldkit.passes: the scene's assigned class ids when the class pass ran, else class_of().
Run by worldkit.render's build step (WORLDKIT_SCENEQA=0 turns it off).
"""
import json
import math
import os
import sys
import time

try:                                                    # compare_cameras / the CLI run without Blender
    import bpy
    from mathutils import Vector
except ImportError:                                     # pragma: no cover
    bpy = Vector = None

PEOPLE_LIKE = ("people", "props", "hero")
PROVIDERS = []                                           # extra checks from kits: fn(scene) -> [issue dicts]


def register(fn):
    """A kit adds its own scene checks (kind, object, frame, value, hint dicts) to every build: sceneqa.register(qa)."""
    if fn not in PROVIDERS:
        PROVIDERS.append(fn)
    return fn
GROUND_LIKE = ("ground", "monument")


def _classifier(scene):
    names = scene.get("wk_class_names")
    if names:
        names = list(names)
        return lambda ob: names[ob.pass_index] if 0 <= ob.pass_index < len(names) else None
    try:
        from . import passes
        return lambda ob: passes.class_of(ob)
    except Exception:                                    # noqa: BLE001
        return lambda ob: None


def ground_objects(sc, cls):
    """The meshes classed ground or monument that render: a hidden helper (the solid a fracture was cut from, a
    stand-in) is not ground: the shatter hall's hidden statue solid read as a floor 0.17 m under
    the lens, a 157 px smear that no frame shows (2026-12-07)."""
    return [o for o in sc.objects if o.type == "MESH" and cls(o) in GROUND_LIKE and not o.hide_render]


def _ground_bvh(objs, region=None, skip=None):
    """One BVH of the ground: the given objects AND the geometry they instance (course blocks of a monument, tiles):
    people standing on instanced blocks are on the ground, not floating. worldkit.groundbvh: numpy, one
    triangulation per distinct mesh, instances too small to stand on and `skip(ob)` left out, `region`
    (x0, x1, y0, y1) bounds the work, cached per frame until groundbvh.clear()."""
    from . import groundbvh
    return groundbvh.build(objs, region=region, skip=skip)


def _moves(ob):
    """True when `ob` moves during the shot: keyed, driven or constrained, itself or through a parent (a door leaf
    on a driven hinge)."""
    o = ob
    while o is not None:
        ad = o.animation_data
        if (ad is not None and (ad.action is not None or len(ad.drivers))) or len(o.constraints):
            return True
        o = o.parent
    return False


def _static(objs):
    """The objects that never move: what a BVH built once may hold. A static BVH that held a door leaf shut flagged
    a 400 px smear at the frame the camera flies through it open (the moon pool, 2026-12-06)."""
    return [o for o in objs if not _moves(o)]


def _region_of(objs, pad=10.0):
    """(x0, x1, y0, y1) around the objects' world bounding boxes (+pad m), None when there are none."""
    xs, ys = [], []
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            xs.append(w.x)
            ys.append(w.y)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad) if xs else None


def _skip_soft(cls):
    """Instances nothing stands on: vegetation, people, water, sky (for groundbvh's skip)."""
    return lambda ob: cls(ob) in ("vegetation", "people", "water", "sky")


def _bottom(ob, M):
    """World point under the object's bounds centre at its lowest corner height."""
    pts = [M @ Vector(c) for c in ob.bound_box]
    c = sum(pts, Vector()) / 8.0
    return Vector((c.x, c.y, min(p.z for p in pts)))


def _base_of(e):
    """(bounds object, matrix) for an instancer empty: the union bounds of its instanced collection's meshes."""
    col = e.instance_collection
    lo, hi = None, None
    for o in col.all_objects:
        if o.type != "MESH":
            continue
        for c in o.bound_box:
            p = o.matrix_world @ Vector(c)
            lo = p.copy() if lo is None else Vector(map(min, lo, p))
            hi = p.copy() if hi is None else Vector(map(max, hi, p))
    return lo, hi


def _is_default_grey(m):
    if not m or not m.use_nodes or not m.node_tree:
        return False
    b = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if b is None or b.inputs["Base Color"].is_linked:
        return False
    tw = b.inputs.get("Transmission Weight")
    if tw is not None and (tw.is_linked or tw.default_value > 0.5):
        return False                                  # clear glass is white on purpose (a scan's lamp glass)
    c = tuple(b.inputs["Base Color"].default_value)[:3]
    return all(abs(x - 0.8) < 0.02 for x in c) or all(x > 0.95 for x in c)


def _emissive(m):
    if not m or not m.use_nodes or not m.node_tree:
        return 0.0
    best = 0.0
    for n in m.node_tree.nodes:
        if n.bl_idname == "ShaderNodeEmission":
            s = n.inputs["Strength"]
            best = max(best, 1.0 if s.is_linked else s.default_value)
        elif n.bl_idname == "ShaderNodeBsdfPrincipled" and "Emission Strength" in n.inputs:
            st = n.inputs["Emission Strength"]
            col = n.inputs["Emission Color"]
            lit = col.is_linked or max(tuple(col.default_value)[:3]) > 0.0
            if lit:
                best = max(best, 1.0 if st.is_linked else st.default_value)
    return best


def _inside_solid(o, p, rays=6):
    """The point is inside the mesh itself, not only its bounds: rays along the six axes all leave through a face
    seen from behind (an arc-shaped gallery or a ring of columns has the camera inside its box, never inside it).
    World-space tree through worldkit.groundbvh (numpy; tests/test_groundbvh.py)."""
    from mathutils import Vector
    from . import groundbvh
    try:
        v, t = groundbvh.collect([o], instances=False, max_tris=None, min_area=0.0)
        tree = groundbvh.tree(v, t)
    except Exception:                                    # noqa: BLE001 (no mesh to test: trust the bounds)
        return True
    if tree is None:
        return True
    behind = 0
    for d in (Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0)), Vector((0, 0, 1)),
              Vector((0, 0, -1)))[:rays]:
        loc, nrm, _i, _dist = tree.ray_cast(Vector(p), d)
        if loc is None or nrm.dot(d) <= 0:
            return False
        behind += 1
    return behind == rays


def _volume_material(ob):
    for s in ob.material_slots:
        m = s.material
        if m and m.use_nodes and m.node_tree and any(n.bl_idname.startswith("ShaderNodeVolume") for n in m.node_tree.nodes):
            return m
    return None


def _volume_density(m):
    """Peak density per metre of a volume material (worldkit tag, else the Principled Volume's own value)."""
    if m.get("worldkit_volume") is not None:
        return float(m["worldkit_volume"])
    pv = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeVolumePrincipled"), None)
    if pv is None or pv.inputs["Density"].is_linked:
        return None                                      # a driven density (smoke, fire): not measurable here
    return float(pv.inputs["Density"].default_value)


def _box_exit(ob, origin, direction, far=10000.0):
    """Distance from origin (inside ob's bounds) to where the ray leaves its local bounding box."""
    Mi = ob.matrix_world.inverted()
    o = Mi @ origin
    d = (Mi.to_3x3() @ direction)
    lo = Vector(map(min, *[Vector(c) for c in ob.bound_box]))
    hi = Vector(map(max, *[Vector(c) for c in ob.bound_box]))
    t = far
    for i in range(3):
        if abs(d[i]) > 1e-9:
            t = min(t, ((hi[i] if d[i] > 0 else lo[i]) - o[i]) / d[i])
    w = (ob.matrix_world.to_3x3() @ (d * max(t, 0.0))).length
    return w


def _is_soft(ob, m):
    return bool(m.get("worldkit_soft_edge") or ob.get("worldkit_atmos") or ob.get("worldkit_soft_edge"))


def _sun_series(sc):
    """Per-frame sun elevation (deg) from the keyed sun lamps and Nishita sky nodes; {source: [el, ...]}."""
    from mathutils import Euler, Quaternion
    from . import track
    out = {}
    frames = range(sc.frame_start, sc.frame_end + 1)
    for o in sc.objects:
        if o.type != "LIGHT" or o.data.type != "SUN" or o.hide_render:
            continue
        fcs = track.fcurves(o)
        if fcs is None:
            continue
        q = [fcs.find("rotation_quaternion", index=i) for i in range(4)]
        e = [fcs.find("rotation_euler", index=i) for i in range(3)]
        if not any(q) and not any(e):
            continue
        els = []
        for f in frames:
            if any(q):
                r = Quaternion([q[i].evaluate(f) if q[i] else o.rotation_quaternion[i] for i in range(4)]).to_matrix()
            else:
                r = Euler([e[i].evaluate(f) if e[i] else o.rotation_euler[i] for i in range(3)], o.rotation_mode
                          if o.rotation_mode in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX") else "XYZ").to_matrix()
            d = r @ Vector((0, 0, 1))
            els.append(math.degrees(math.asin(max(-1.0, min(1.0, d.z)))))
        out[o.name] = els
    w = sc.world
    if w and w.use_nodes:
        fcs = track.fcurves(w.node_tree)
        if fcs is not None:
            for fc in fcs:
                if fc.data_path.endswith(".sun_elevation"):
                    out["world:" + fc.data_path.split('"')[1]] = [math.degrees(fc.evaluate(f)) for f in frames]
    return out


def _chord(ob, origin, direction, far=20000.0):
    """Length of the ray's path through ob's bounding box (world metres) before `far` m, slab method."""
    Mi = ob.matrix_world.inverted()
    o = Mi @ origin
    d = Mi.to_3x3() @ direction
    far = far / max(d.length, 1e-9)                       # world metres -> the local ray's parameter
    bb = [Vector(c) for c in ob.bound_box]
    lo, hi = Vector(map(min, *bb)), Vector(map(max, *bb))
    t0, t1 = 0.0, far
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if not (lo[i] <= o[i] <= hi[i]):
                return 0.0
            continue
        a, b = (lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]
        a, b = min(a, b), max(a, b)
        t0, t1 = max(t0, a), min(t1, b)
        if t0 >= t1:
            return 0.0
    return (ob.matrix_world.to_3x3() @ (d * (t1 - t0))).length


def haze_depth(sc, cam, vols, uv=((0.5, 0.5), (0.3, 0.35), (0.7, 0.35), (0.3, 0.7), (0.7, 0.7)), frame=None):
    """Mean optical depth of the volumes [(object, material)] along a few view rays at `frame` (default the current
    one; an ellipsoid counts 2/3 of its box chord): above ~0.35 the image is veiled (milky, grey shadows)."""
    r = haze_rays(sc, cam, vols, uv, frame)
    return sum(r) / len(r)


GRID5 = tuple(((i + 0.5) / 5, (j + 0.5) / 5) for i in range(5) for j in range(5))


def haze_rays(sc, cam, vols, uv=GRID5, frame=None):
    """Optical depth of the volumes along each view ray (frame points uv), stopped at the first solid."""
    from . import camera as _camera
    out = []
    f = sc.frame_current if frame is None else frame
    try:
        dg = bpy.context.evaluated_depsgraph_get()
    except Exception:                                      # noqa: BLE001
        dg = None
    skip = {ob for ob, _ in vols} | {o for o in sc.objects if o.type == "MESH" and _volume_material(o) is not None}
    for u, v in uv:
        o, d = _camera._frame_ray(sc, cam, f, u, v)
        far = 20000.0
        if dg is not None:                                 # the ray stops at the first solid surface
            org, left = o.copy(), 20000.0
            for _ in range(4):
                hit, loc, nrm, idx, hob, mat = sc.ray_cast(dg, org, d, distance=left)
                if not hit:
                    break
                if hob in skip or hob.original in skip:
                    step = (loc - org).length + 0.01
                    org, left = loc + d * 0.01, left - step
                    continue
                far = (loc - o).length
                break
        tot = 0.0
        for ob, m in vols:
            k = 0.67 if ob.get("worldkit_atmos") else 1.0
            tot += (_volume_density(m) or 0.0) * k * _chord(ob, o, d, far)
        out.append(tot)
    return out


def mirrored_lights(sc, dg=None):
    """Bare area lights over a mirror: (light, mirror) for every area light seen by glossy rays and not tagged
    wk_fixture (the face of a visible fitting: a fluorescent's diffuser) that hangs straight above a mesh with a
    wk_glossy material (still water, a wet or polished floor). Its reflection is a floating white card (the moon
    pool's door spill, 2026-12-06): make it unseen (ob.visible_glossy = False; interiors.spill) or give it a fixture."""
    dg = dg or bpy.context.evaluated_depsgraph_get()
    mirrors = [o for o in sc.objects if o.type == "MESH" and not o.hide_render
               and any(s.material is not None and s.material.get("wk_glossy") for s in o.material_slots)]
    out = []
    for L in sc.objects:
        if (L.type != "LIGHT" or L.data.type != "AREA" or L.hide_render or not getattr(L, "visible_glossy", True)
                or L.get("wk_fixture")):
            continue
        if L.data.energy <= 0 and not (L.data.animation_data and L.data.animation_data.drivers):
            continue
        p = L.matrix_world.translation
        for o in mirrors:
            ev = o.evaluated_get(dg)
            inv = ev.matrix_world.inverted()
            d = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
            hit, *_ = ev.ray_cast(inv @ p, d)
            if hit:
                out.append((L, o))
                break
    return out


def _clear_material(m):
    """Glass or a volume: light passes through it (a lamp's bulb, a lantern's panes, a haze box)."""
    if m is None or not m.use_nodes or not m.node_tree:
        return False
    for n in m.node_tree.nodes:
        if n.bl_idname.startswith("ShaderNodeVolume") or n.bl_idname == "ShaderNodeBsdfGlass":
            return True
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            t = n.inputs.get("Transmission Weight")
            if t is not None and (t.is_linked or t.default_value > 0.5):
                return True
    return False


def buried_lights(sc, dg=None, share=0.75, steps=8):
    """Lights inside a solid: (light, object, share) when at least `share` of 26 rays from the light leave through
    faces seen from behind, all of that one object (instances included: scene ray casts). A light buried in a
    column, a wall or a closed prop lights only the inside of it. Rays look through volumes, wk_enclosure objects
    (the room it lights), clear glass, what casts no shadow (a candle's flame) and the light's own parents (the
    lamp it sits in)."""
    dg = dg or bpy.context.evaluated_depsgraph_get()
    dirs = [Vector((x, y, z)).normalized() for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
            if (x, y, z) != (0, 0, 0)]
    see = {}

    def through(ob, idx):
        key = (ob.name, idx)
        if key not in see:
            m = None
            if ob.get("wk_enclosure") or not getattr(ob, "visible_shadow", True):   # casts no shadow: a flame
                see[key] = True
                return True
            if ob.type == "MESH" and ob.material_slots:
                try:
                    m = ob.material_slots[ob.data.polygons[idx].material_index].material
                except (IndexError, AttributeError):
                    m = ob.material_slots[0].material
            see[key] = _clear_material(m)
        return see[key]
    out = []
    for L in sc.objects:
        if L.type != "LIGHT" or L.data.type not in ("POINT", "SPOT", "AREA") or L.hide_render:
            continue
        if L.data.energy <= 0 and not (L.data.animation_data and L.data.animation_data.drivers):
            continue
        own, a = set(), L.parent
        while a is not None:
            own.add(a.name)
            a = a.parent
        p = L.matrix_world.translation.copy()
        behind, free, spare = {}, 0, len(dirs) * (1.0 - share)
        for d in dirs:
            if free > spare:                             # enough rays got out: not buried (most lights, early)
                break
            o, back = p, False
            for _ in range(steps):
                ok, loc, nrm, idx, ob, _m = sc.ray_cast(dg, o, d, distance=1000.0)
                if not ok:
                    break
                if ob.name in own or through(ob, idx):
                    o = loc + d * 1e-4
                    continue
                if nrm.dot(d) > 0:
                    behind[ob.name] = behind.get(ob.name, 0) + 1
                    back = True
                break
            free += 0 if back else 1
        if behind and free <= spare:
            name, k = max(behind.items(), key=lambda kv: kv[1])
            if k >= share * len(dirs):
                out.append((L, name, round(k / len(dirs), 2)))
    return out


def moving_at_lens(sc, cam, frames, near=0.3, max_size=1.5, reach=6.0):
    """[(object name, frame, clearance m)] for small moving meshes (largest side <= max_size: debris, a lifted book,
    a floating lamp; keyed, driven or constrained) whose bounds come within `near` m of the lens on one of `frames`
    (the worst frame each). A frame is evaluated only when the camera is within `reach` m of some mover's place at
    the current frame (the scene is not stepped through where nothing can come near)."""
    from . import track as _tr
    movers = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and getattr(o, "visible_camera", True)
              and _moves(o) and 0.0 < max(o.dimensions) <= max_size]
    if not movers or cam is None:
        return []
    home = {o.name: o.matrix_world.translation.copy() for o in movers}
    keep = sc.frame_current
    worst = {}
    for f in frames:
        eye = _tr.camera_at(cam, f)[0].translation.copy()
        near_ones = [o for o in movers if (home[o.name] - eye).length < reach]
        if not near_ones:
            continue
        sc.frame_set(f)
        for o in near_ones:
            M = o.matrix_world
            pts = [M @ Vector(b) for b in o.bound_box]
            c = sum(pts, Vector()) / 8.0
            rad = max((q - c).length for q in pts)
            d = (c - eye).length - rad
            if d < near and (o.name not in worst or d < worst[o.name][1]):
                worst[o.name] = (f, d)
    sc.frame_set(keep)
    return sorted(((n, f, round(d, 3)) for n, (f, d) in worst.items()), key=lambda r: r[2])


def light_spill(sc, dg, cam, light, n=96, reach=60.0):
    """A local light (area, spot, point: a light card) that lights something else much more than its subject: the
    brightest irradiance (cos x cos / r^2, sampled over its emission cone) on any other surface the camera sees,
    over the irradiance on its subject (light["worldkit_card_subject"], else the first surface along its axis).
    Returns (ratio, object name of the hot spot) or None."""
    import random as _r
    from . import track
    M = light.matrix_world
    p0 = M.translation
    axis = (M.to_3x3() @ Vector((0, 0, -1))).normalized()
    ld = light.data
    if ld.type == "AREA":
        half = min(math.pi / 2, getattr(ld, "spread", math.pi) / 2)
    elif ld.type == "SPOT":
        half = ld.spot_size / 2
    else:
        half = math.pi
    subj_name = light.get("worldkit_card_subject")

    vol = {o for o in sc.objects if o.type == "MESH" and _volume_material(o) is not None}

    def shoot(d):
        org, left = p0 + d * 0.02, reach
        for _ in range(6):                                # through haze volumes: they are not surfaces
            hit, loc, nrm, idx, ob, mat = sc.ray_cast(dg, org, d, distance=left)
            if not hit:
                return None
            if ob in vol or ob.original in vol:
                left -= (loc - org).length + 0.01
                org = loc + d * 0.01
                continue
            break
        else:
            return None
        r = max((loc - p0).length, 0.05)
        e = max(0.0, d.dot(axis)) if ld.type == "AREA" else 1.0
        return ob, loc, max(0.0, -d.dot(nrm)) * e / (r * r)
    first = shoot(axis)
    subj = None
    if subj_name and subj_name in bpy.data.objects:
        subj = bpy.data.objects[subj_name]
    elif first is not None:
        subj = first[0]
    rnd = _r.Random(7)
    best_s, best_o, hot = 0.0, 0.0, None
    a = axis
    t = a.orthogonal().normalized()
    b = a.cross(t)
    for _ in range(n):
        ct = 1 - rnd.random() * (1 - math.cos(half))
        st, ph = math.sqrt(max(0.0, 1 - ct * ct)), rnd.random() * 2 * math.pi
        d = (a * ct + t * (st * math.cos(ph)) + b * (st * math.sin(ph))).normalized()
        h = shoot(d)
        if h is None:
            continue
        ob, loc, irr = h
        same = subj is not None and (ob == subj or ob.parent == subj or subj.parent == ob or ob == getattr(subj, "parent", None))
        if same:
            best_s = max(best_s, irr)
        elif irr > best_o:
            pr = track.project(sc, cam, sc.frame_current, loc) if cam is not None else None
            if pr is not None and 0 <= pr[0] <= 1 and 0 <= pr[1] <= 1:
                best_o, hot = irr, ob.name
    if hot is None:
        return None
    if subj is not None:                                  # the subject facing the card at its distance (a floor)
        c = subj.matrix_world @ (sum((Vector(v) for v in subj.bound_box), Vector()) / 8)
        best_s = max(best_s, 0.5 / max((c - p0).length_squared, 1e-4))
    return best_o / max(best_s, 1e-9), hot


def volume_veils(sc, cam, vols, frame, n=7, od=0.3, share=0.2):
    """Volumes that read as a surface: the share of an n x n grid of view rays along which one volume alone has an
    optical depth above `od` (ray stopped at the first solid). Returns [(name, share)] above `share`."""
    from . import camera as _camera
    dg = bpy.context.evaluated_depsgraph_get()
    skip = {o for o in sc.objects if o.type == "MESH" and _volume_material(o) is not None}
    hits = {}
    for i in range(n):
        for j in range(n):
            o, d = _camera._frame_ray(sc, cam, frame, (i + 0.5) / n, (j + 0.5) / n)
            far, org, left = 20000.0, o.copy(), 20000.0
            for _ in range(4):
                hit, loc, nrm, idx, hob, mat = sc.ray_cast(dg, org, d, distance=left)
                if not hit:
                    break
                if hob in skip or hob.original in skip:
                    left -= (loc - org).length + 0.01
                    org = loc + d * 0.01
                    continue
                far = (loc - o).length
                break
            for ob, m in vols:
                dens = _volume_density(m)
                if dens and dens * (0.67 if ob.get("worldkit_atmos") else 1.0) * _chord(ob, o, d, far) > od:
                    hits[ob.name] = hits.get(ob.name, 0) + 1
    return sorted(((k, round(v / (n * n), 2)) for k, v in hits.items() if v / (n * n) > share), key=lambda r: -r[1])


def _people_visible(sc, cam, f, objs, cls, min_px):
    """People (class people, unparented, rendered) whose base is in frame and who stand >= min_px tall on screen."""
    from . import track
    n = 0
    r = sc.render
    span = r.resolution_y
    for o in objs:
        p = o.matrix_world.translation
        pr = track.project(sc, cam, f, p)
        if pr is None:
            continue
        x, y, depth, f_px = pr
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        h = 1.7 * max(o.matrix_world.to_scale())
        if h * f_px / depth * 1920.0 / span >= min_px:
            n += 1
    return n


def _occlusion(sc, dg, cam_pos, subject, cls, samples=5):
    """Share of sample points of `subject` (its bounds' centre and four inset face points) hidden from the camera
    by an object classed people or props."""
    M = subject.matrix_world
    bb = [Vector(c) for c in subject.bound_box]
    lo = Vector(map(min, *bb))
    hi = Vector(map(max, *bb))
    c = (lo + hi) / 2
    pts = [c]
    for a, b in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        q = c.copy()
        # spread over the two largest extents (a decal is a flat card)
        ax = sorted(range(3), key=lambda i: hi[i] - lo[i])[1:]
        q[ax[0]] = lo[ax[0]] + (hi[ax[0]] - lo[ax[0]]) * a
        q[ax[1]] = lo[ax[1]] + (hi[ax[1]] - lo[ax[1]]) * b
        pts.append(q)
    hidden, who = 0, None
    for q in pts[:samples]:
        w = M @ q
        d = w - cam_pos
        dist = d.length
        if dist < 1e-3:
            continue
        hit, loc, nrm, idx, ob, mat = sc.ray_cast(dg, cam_pos, d / dist, distance=dist - 0.05)
        if hit and ob is not None and ob != subject and ob != subject.parent:
            k = cls(ob) or cls(ob.parent) if ob.parent else cls(ob)
            if k in ("people", "props"):
                hidden += 1
                who = ob.name
    return hidden / max(1, len(pts[:samples])), who


def run(scene=None, frames=None, tol_m=0.3, max_rows=60, log=print, bury_m=2.0, od_max=0.15, person_px=6.0):
    sc = scene or bpy.context.scene
    cls = _classifier(sc)
    issues = []

    def add(kind, ob, frame, value, hint):
        issues.append(dict(kind=kind, object=ob, frame=frame, value=value, hint=hint))

    timings = {}                                         # seconds per check block -> rep["timings"] (slow builds)
    clock = [time.time()]

    def lap(name):
        now = time.time()
        timings[name] = round(timings.get(name, 0.0) + now - clock[0], 2)
        clock[0] = now

    # materials and images: no frame needed
    for img in bpy.data.images:
        if img.source == "FILE" and img.users and img.filepath:
            p = bpy.path.abspath(img.filepath)
            if not img.packed_file and not os.path.exists(p):
                add("missing_image", img.name, None, p, "texture file not found: renders pink")
    seen_plain, seen_emit = set(), set()
    for o in sc.objects:
        if o.type != "MESH" or o.hide_render or not getattr(o, "visible_camera", True):
            continue
        vm = _volume_material(o)
        if vm is not None and not _is_soft(o, vm) and len(o.data.vertices) <= 8:
            add("volume_edge", o.name, None, f"{vm.name} density {_volume_density(vm)}",
                "a box volume with no edge falloff: its outline shows (use worldkit.volumes, soft by default)")
        ms = [s.material for s in o.material_slots if s.material]
        if not ms and o.data and len(o.data.polygons) > 0 and not o.name.startswith(("atmos", "WK_", "wk_")):
            add("plain_material", o.name, None, "no material", "renders Blender's default grey")
        for m in ms:
            if m.name not in seen_plain and _is_default_grey(m):
                seen_plain.add(m.name)
                add("plain_material", o.name, None, m.name, "Principled left at default grey/white, nothing linked")
            e = _emissive(m)
            if e > 0.5 and m.name not in seen_emit:
                seen_emit.add(m.name)
                add("emissive_visible", o.name, None, f"{m.name} strength {e:.1f}", "a glow the camera sees")
    lap("materials")
    # the sky and the light over the whole shot (F-curves only: no frame_set)
    try:
        si = json.loads(sc.get("worldkit_sky", "{}"))
        if si.get("problems"):
            add("sky_mood", si.get("asset"), None, "; ".join(si["problems"]),
                f"sky chosen for mood {si.get('mood')!r} breaks it (worldkit.sky.MOOD_RULES)")
        from . import sky as _sky0
        if si.get("fill") is not None and si["fill"] > _sky0.MAX_FILL * 1.05:
            add("sky_fill", si.get("asset"), None, si["fill"],
                f"the sky's fill is {si['fill']:.2f} x the sun (> {_sky0.MAX_FILL}): a washed-out, flat frame")
    except ValueError:
        pass
    try:
        from . import sky as _sky
        for src, els in _sun_series(sc).items():
            st = _sky.strobe(els, fps=sc.render.fps)
            if st["problems"]:
                add("light_strobe", src, None, "; ".join(st["problems"]),
                    "use worldkit.sky.timelapse (a monotonic, eased sun) for a time-lapse")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: light check skipped ({type(e).__name__}: {e})")
    lap("light")
    # geometry over the shot's frames
    f0, f1 = sc.frame_start, sc.frame_end
    frames = frames or sorted({f0, (f0 + f1) // 2, f1})
    keep = sc.frame_current
    ground = ground_objects(sc, cls)
    movers = [o for o in sc.objects if o.parent is None and cls(o) in PEOPLE_LIKE and not o.hide_render
              and not o.get("wk_set_in")                 # set into a course / a wall on purpose (a hero block)
              and (o.type == "MESH" or (o.type == "EMPTY" and o.instance_collection))]
    # people: the outermost object classed people (a hauler parented to a team root counts; a body mesh parented
    # to its own rig does not count twice)
    people = [o for o in sc.objects if not o.hide_render and cls(o) == "people" and o.type in ("MESH", "ARMATURE", "EMPTY")
              and (o.parent is None or cls(o.parent) != "people")]
    cam = sc.camera
    focus = bpy.data.objects.get(sc.get("worldkit_focus", "")) if sc.get("worldkit_focus") else None
    visible = {}
    camera_rows = {}
    try:
        from . import camera as _camera, track as _track
        for f in range(f0, f1 + 1):
            if cam is None:
                break
            m, lens = _track.camera_at(cam, f)
            dvec = m.to_3x3() @ Vector((0, 0, -1))
            camera_rows[f] = [round(v, 3) for v in (*m.translation, *dvec)] + [round(lens, 3)]
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: camera samples skipped ({type(e).__name__}: {e})")
    if camera_rows:
        intent = sc.get("worldkit_horizon", "thirds")       # cfg "horizon" (worldkit.shot): thirds | centre | free | y
        if isinstance(intent, (int, float)):
            off, ymed = horizon_off(list(camera_rows.values()), float(intent))
            if off:
                add("horizon_off", cam.name, None, ymed, f"the shot asks for the horizon at {float(intent):.2f} "
                    "of the frame height (camera.on_horizon / camera.fit(horizon=))")
        elif intent not in ("centre", "center", "free"):
            centred, ymed = horizon_centred(list(camera_rows.values()))
            if centred:
                add("horizon_centre", cam.name, None, ymed, "the horizon splits the frame in half: put it on a third "
                    "(camera.on_horizon, camera.fit(horizon=)); cfg horizon='centre' when the symmetry is meant")
    lap("camera")
    smear_bvh = None
    solids = [o for o in ground if cls(o) == "monument"]
    from . import groundbvh
    groundbvh.clear()                                    # the scene may have changed since the last check
    soft = _skip_soft(cls)
    reg = _region_of(movers, pad=10.0)                   # only where people and props stand
    for f in frames:
        sc.frame_set(f)
        bvh = _ground_bvh(ground, region=reg, skip=soft) if ground and reg else None
        sbvh = _ground_bvh(solids, region=reg, skip=soft) if solids and reg else None
        if bvh is not None:
            for o in movers:
                if o.type == "EMPTY":
                    lo, hi = _base_of(o)
                    if lo is None:
                        continue
                    M = o.matrix_world
                    pts = [M @ Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
                    c = sum(pts, Vector()) / 8.0
                    base = Vector((c.x, c.y, min(p.z for p in pts)))
                else:
                    base = _bottom(o, o.matrix_world)
                hit = bvh.ray_cast(Vector((base.x, base.y, base.z + 50.0)), Vector((0, 0, -1)))
                if hit[0] is None:
                    continue
                gap = base.z - hit[0].z
                if gap > tol_m:
                    add("floating", o.name, f, round(gap, 2), f"{cls(o)} {gap:.2f} m above the ground")
                elif gap < -bury_m:
                    sh = sbvh.ray_cast(Vector((base.x, base.y, base.z + 0.05)), Vector((0, 0, 1)), 500.0) if sbvh else (None,)
                    if sh[0] is not None and sh[1].z > 0:       # under the top of a solid, seen from inside it
                        add("buried", o.name, f, round(gap, 2),
                            f"{cls(o)} inside a solid ({-gap:.1f} m under its top): placed in its footprint")
                    else:
                        add("sunk", o.name, f, round(gap, 2),
                            f"{cls(o)} {-gap:.2f} m under the terrain: not dropped onto the ground")
                elif gap < -tol_m:
                    add("sunk", o.name, f, round(gap, 2), f"{cls(o)} {-gap:.2f} m below the ground")
        if cam is not None:
            cp = cam.matrix_world.translation
            for o in sc.objects:
                if o.type not in ("MESH", "VOLUME") or o.hide_render or o.get("wk_enclosure"):
                    continue                             # wk_enclosure: a room / corridor / field meant to be inside
                pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
                lo = Vector(map(min, *pts)) if len(pts) > 1 else None
                hi = Vector(map(max, *pts)) if len(pts) > 1 else None
                if lo is None or not all(lo[i] <= cp[i] <= hi[i] for i in range(3)):
                    continue
                vol = o.type == "VOLUME" or any(s.material and s.material.node_tree and any(
                    n.bl_idname.startswith("ShaderNodeVolume") for n in s.material.node_tree.nodes)
                    for s in o.material_slots)
                if vol:
                    vm = _volume_material(o)
                    fwd = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
                    dens = _volume_density(vm) if vm is not None else None
                    od = (dens if dens is not None else 0.1) * _box_exit(o, cp, fwd)
                    if od > od_max:
                        add("camera_inside", o.name, f, round(od, 3),
                            f"camera inside a volume, optical depth {od:.2f} along the view: haze/white-out")
                elif max(hi - lo) < 50.0 and cls(o) not in ("ground", "sky", "water") and _inside_solid(o, cp):
                    add("camera_inside", o.name, f, "solid", "camera inside the object's bounds: near-plane cut")
    lap("ground_contact")
    if ground and camera_rows:                           # the near ground the lens smear check needs: around the camera
        cxs = [r[0] for r in camera_rows.values()]
        cys = [r[1] for r in camera_rows.values()]
        smear_bvh = _ground_bvh(_static(ground), region=(min(cxs) - 60, max(cxs) + 60, min(cys) - 60, max(cys) + 60),
                                skip=soft)                     # built once: only what never moves
    # people readable on screen, and the subject not hidden by people (quartile frames)
    qframes = sorted({f0, f0 + (f1 - f0) // 4, (f0 + f1) // 2, f0 + 3 * (f1 - f0) // 4, f1})
    min_people = int(sc.get("worldkit_min_people", 0) or 0)
    dg = bpy.context.evaluated_depsgraph_get()
    vols = [(o, _volume_material(o)) for o in sc.objects if o.type in ("MESH",) and not o.hide_render
            and _volume_material(o) is not None]
    haze_worst = (0.0, None)
    for f in qframes:
        if cam is None:
            break
        sc.frame_set(f)
        if vols:
            hz = haze_depth(sc, cam, vols)
            if hz > haze_worst[0]:
                haze_worst = (hz, f)
        visible[f] = _people_visible(sc, cam, f, people, cls, person_px)
        if focus is not None and not focus.hide_render:
            share, who = _occlusion(sc, dg, cam.matrix_world.translation.copy(), focus, cls)
            if share >= 0.4:
                add("subject_occluded", focus.name, f, round(share, 2), f"{who} stands between the lens and the subject")
    lap("people_visible")
    try:                                                  # light cards lighting the set instead of their subject
        mid = (f0 + f1) // 2
        sc.frame_set(mid)
        dg = bpy.context.evaluated_depsgraph_get()
        for L in sc.objects:
            if L.type == "LIGHT" and L.get("worldkit_card_subject") and L.get("worldkit_card_dist"):
                subj = bpy.data.objects.get(L["worldkit_card_subject"])
                if subj is not None:
                    c = subj.matrix_world @ (sum((Vector(v) for v in subj.bound_box), Vector()) / 8)
                    dd = (L.matrix_world.translation - c).length
                    want = L["worldkit_card_dist"]
                    if abs(dd - want) > 0.5 * want + 0.3:
                        add("light_card_off", L.name, mid, round(dd, 2),
                            f"the card is {dd:.1f} m from {subj.name}, placed {want:.1f} m away: it moved (parenting)")
            if L.type == "LIGHT" and L.data.type in ("AREA", "SPOT", "POINT") and not L.hide_render and L.data.energy > 0:
                r = light_spill(sc, dg, cam, L)
                if r is not None and r[0] > 2.0:
                    add("light_spill", L.name, mid, round(r[0], 1),
                        f"lights {r[1]} {r[0]:.1f}x more than its subject: a hot pool in frame (narrow its spread)")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: light spill check skipped ({type(e).__name__}: {e})")
    lap("light_spill")
    try:                                                  # a light shut inside a solid lights nothing
        sc.frame_set((f0 + f1) // 2)
        for L, name, sh in buried_lights(sc):
            add("light_buried", L.name, (f0 + f1) // 2, sh,
                f"inside {name} ({100 * sh:.0f} % of its rays leave through its back faces): it lights only the inside;"
                " move it into the open (a slot's corners: slotted_deck light at='corners')")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: buried light check skipped ({type(e).__name__}: {e})")
    lap("light_buried")
    try:                                                  # a bare emitter mirrored by still water as a white card
        for L, o in mirrored_lights(sc):
            add("mirrored_light", L.name, f0, o.name,
                f"a bare area light over {o.name} (a mirror): its reflection is a white card; make it unseen "
                "(visible_glossy False, interiors.spill) or tag it wk_fixture if a fitting's face is in frame")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: mirrored light check skipped ({type(e).__name__}: {e})")
    lap("mirrored_light")
    try:                                                  # a volume that covers the frame like a sheet
        if vols and cam is not None:
            mid = (f0 + f1) // 2
            sc.frame_set(mid)
            for name, sh in volume_veils(sc, cam, vols, mid):
                add("volume_veil", name, mid, sh, f"this volume alone veils {100 * sh:.0f} % of the frame (optical "
                    "depth > 0.3): it reads as a milky sheet, a disc or glass; thin or soften it")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: volume veil check skipped ({type(e).__name__}: {e})")
    lap("volume_veil")
    if min_people and visible:
        need = float(sc.get("worldkit_min_people_share", 1.0) or 1.0)
        ok = [f for f, n in visible.items() if n >= min_people]
        if len(ok) / len(visible) < need - 1e-6:
            low = min(visible, key=visible.get)
            add("few_people", f"frame {low}", low, visible[low],
                f"{min_people}+ readable people (>= {person_px:.0f} px tall) on {len(ok)}/{len(visible)} sampled frames, "
                f"the shot asks for {100 * need:.0f} %")
    if haze_worst[0] > 0.35:
        add("haze_dense", "volumes", haze_worst[1], round(haze_worst[0], 2),
            f"the volumes' optical depth across the view is {haze_worst[0]:.2f}: a milky veil, grey shadows")
    # lens: deep-focus plausibility and near-ground smear (every 10th frame, F-curves + the ground BVH)
    try:
        from . import camera as _camera, track as _track
        d = cam.data if cam is not None else None
        worst_dof, worst_sm, worst_pump = (0.0, None), (0.0, None), (0.0, None)
        shs = [_camera.shutter_at(sc, f) for f in range(f0, f1 + 1)] if cam is not None else []
        for k in range(1, len(shs)):                           # every frame: a jump between neighbours pumps
            if abs(shs[k] - shs[k - 1]) > worst_pump[0]:
                worst_pump = (abs(shs[k] - shs[k - 1]), f0 + k)
        for f in range(f0, f1 + 1, 10):
            if cam is None:
                break
            _, lens = _track.camera_at(cam, f)
            if d.dof.use_dof:
                fs = _track.fcurves(d)
                fcn = fs.find("dof.aperture_fstop") if fs is not None else None
                n = fcn.evaluate(f) if fcn is not None else d.dof.aperture_fstop
                s_m = _camera._focus_distance(cam, f)
                if s_m >= _camera.DOF_RULE["far"]:
                    b = _camera.dof_blur_px(lens, n, s_m, float("inf"), d.sensor_height)
                    if b > worst_dof[0]:
                        worst_dof = (b, f)
            sh = _camera.shutter_at(sc, f)                 # Cycles keys or the post shutter curve
            if sh > 0:
                sm = _camera.smear_px(sc, cam, f, _camera.near_points(sc, cam, f, smear_bvh), sh)
                if sm > worst_sm[0]:
                    worst_sm = (sm, f)

        if worst_dof[0] > 1.5 * _camera.DOF_RULE["max_px"]:
            add("dof_miniature", cam.name, worst_dof[1], round(worst_dof[0], 1),
                f"focus far away but the horizon blurs {worst_dof[0]:.0f} px: miniature look (camera.plausible_dof)")
        if worst_pump[0] > 0.1:
            add("shutter_pumping", cam.name, worst_pump[1], round(worst_pump[0], 3),
                f"the exposure jumps {worst_pump[0]:.2f} frame between two frames: the blur pumps "
                f"(camera.smooth_shutter eases it)")
        if worst_sm[0] > 1.25 * _camera.SMEAR_RULE["max_px"]:
            add("motion_smear", cam.name, worst_sm[1], round(worst_sm[0], 1),
                f"the near ground smears {worst_sm[0]:.0f} px in one shutter (camera.limit_motion_blur)")
        subj = json.loads(sc.get("worldkit_subjects", "[]") or "[]")
        if subj and cam is not None:
            for name, r in _camera.subjects_check(sc, subj, range(f0, f1 + 1, 5)).items():
                if r["share"] is None:
                    add("subject_cut", name, None, "missing", "a subject the shot lists is not in the scene")
                elif r["share"] < 1.0:
                    add("subject_cut", name, None, f"whole in frame on {100 * r['share']:.0f} % of frames, worst "
                        f"{100 * r['worst']:.0f} % of its outline", f"cut by the frame edge on {', '.join(r['frames_cut'][:4])}")
        for name, r in json.loads(sc.get("worldkit_framing", "{}") or "{}").items():
            if r.get("share") is not None and r["share"] < 0.9:
                add("hero_framing", name, None, f"{100 * r['share']:.0f} % of frames in the safe zone",
                    f"outside on {', '.join(r.get('outside', [])[:4])}")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: lens/framing checks skipped ({type(e).__name__}: {e})")
    lap("lens_framing")
    try:                                                  # a light subject lit alike on its visible faces reads flat
        sname = sc.get("worldkit_light_subject")
        subj = bpy.data.objects.get(sname) if sname else None
        if subj is not None and cam is not None:
            from . import lightmodel, sky as _sky2
            cur = _sky2.sun_from_scene(sc)
            if cur:
                rep = lightmodel.contrast(lightmodel.groups_of(subj), lightmodel.eyes_of(sc), cur[0], cur[1])
                if rep and rep.get("ratio") is not None and rep["share2"] > 0.15 and rep["ratio"] < lightmodel.FLAT:
                    add("flat_light", subj.name, None, round(rep["ratio"], 2),
                        f"its two most visible faces get the same light (lit/shade {rep['ratio']:.2f} < "
                        f"{lightmodel.FLAT}): it reads as one flat plane; cfg light az='model' (worldkit.lightmodel)")
                elif rep and rep["main"] < 0.2:
                    add("flat_light", subj.name, None, round(rep["main"], 2),
                        "its most visible face is in shade or grazing light: cfg light az='model'")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: flat light check skipped ({type(e).__name__}: {e})")
    lap("flat_light")
    try:                                                  # props scattered as instance points: on the ground?
        from . import instancing as _inst
        pobjs = _inst.point_instancers(sc)
        if pobjs:
            sup = _ground_bvh(_inst.supports(sc, cls), region=_inst.points_region(pobjs), skip=_skip_soft(cls))
            if sup is not None:
                for name, (n, fl, sk, worst) in _inst.point_gaps(pobjs, sup).items():
                    if n >= 3 and (fl + sk) > 0.05 * n:
                        add("floating" if fl >= sk else "sunk", name, None, worst,
                            f"{fl + sk}/{n} instance points {'above' if fl >= sk else 'inside'} the ground (worst "
                            f"{worst:+.2f} m): instancing.drop_points")
        if pobjs and cam is not None:                     # a scattered prop at the lens: an out-of-focus blob
            from . import track as _tr
            eyes = [_tr.camera_at(cam, f)[0].translation.copy() for f in range(f0, f1 + 1, 5)]
            for name, idx in _inst.near_camera_points(pobjs, eyes, 2.5).items():
                add("props_at_lens", name, None, len(idx), f"{len(idx)} scattered props within 2.5 m of the camera path "
                    "(instancing.clear_near_camera)")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: instance points check skipped ({type(e).__name__}: {e})")
    lap("instance_points")
    try:                                                  # a moving piece (debris, a lifted book) at the lens
        if cam is not None:
            for name, fr, d in moving_at_lens(sc, cam, range(f0, f1 + 1, 4)):
                add("moving_at_lens", name, fr, d, f"a moving object {max(d, 0.0):.2f} m from the lens: a blurred blob "
                    "across the frame (keep the camera's path clear: fracture.burst clear=, interiors.lift out=)")
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: moving-at-lens check skipped ({type(e).__name__}: {e})")
    lap("moving_at_lens")
    try:                                                  # people sliced by the frame edge, or a body at the lens
        from . import crowd as _crowd
        for r in _crowd.frame_edge_people(sc, (f0, f1), cls):
            fr = r["frames"][0] if r["frames"] else None
            if r["problem"] == "lens":
                add("people_at_lens", r["name"], fr, r["depth"], f"a person {r['depth']:.1f} m from the lens in frame: "
                    "a blurred blob at the edge (crowd.clear_frame_edges, or move the camera)")
            else:
                add("people_cut", r["name"], fr, r["share"], f"cut by the {r['side'] or 'frame'} edge on "
                    f"{100 * r['share']:.0f} % of the shot while big on screen" + ("" if r["free"] else
                    " (parented or wk_keep_place: reframe)"))
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: frame-edge people check skipped ({type(e).__name__}: {e})")
    lap("frame_edge_people")
    sc.frame_set(keep)
    # companion checks owned by other modules (each optional): world dressing (worldkit.worldqa), heroes
    # (worldkit.hero: a faint mark, a hero not its identity's size; its signature goes in the report for drift)
    heroes = None
    try:
        from . import worldqa
        worldqa.run(sc, add=add, frames=frames, log=log)
    except ImportError:
        pass
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: worldqa skipped ({type(e).__name__}: {e})")
    lap("worldqa")
    if sc.get("wk_loop"):                                # a seamless loop: frame start + N must equal frame start
        try:
            from . import loops
            for what, a, b in loops.check(sc)[:20]:
                add("loop_break", what.split(">")[-1], sc.frame_start, f"{a} -> {b}",
                    "differs at the loop's end: key it LINEAR + cyclic, drive it by the phase p, or use "
                    "loops.loop_noise (worldkit.loops)")
        except Exception as e:                           # noqa: BLE001
            log(f"sceneqa: loop check skipped ({type(e).__name__}: {e})")
        lap("loop")
    try:                                                 # people: twins, gestures, people inside solids, crowding,
        from . import peopleqa                           # hands off ropes, kilts not following the pose
        for it in peopleqa.run(sc, frames=frames, log=log).get("issues", []):
            add(it["kind"], it["object"], it.get("frame"), it.get("value"), it.get("hint", ""))
    except ImportError:
        pass
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: peopleqa skipped ({type(e).__name__}: {e})")
    lap("peopleqa")
    try:
        from . import hero as _hero
        if hasattr(_hero, "qa"):
            for it in _hero.qa(sc):
                add(it["kind"], it["object"], it["frame"], it["value"], it["hint"])
            heroes = _hero.signature(sc)
    except Exception as e:                               # noqa: BLE001
        log(f"sceneqa: hero checks skipped ({type(e).__name__}: {e})")
    lap("hero")
    for fn in list(PROVIDERS):                           # checks registered by kits (sceneqa.register): e.g. monuments
        try:
            for it in fn(sc) or ():
                add(it["kind"], it["object"], it.get("frame"), it.get("value"), it.get("hint", ""))
        except Exception as e:                           # noqa: BLE001
            log(f"sceneqa: {getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', '?')} skipped "
                f"({type(e).__name__}: {e})")
        lap(f"{getattr(fn, '__module__', '?').rsplit('.', 1)[-1]}.{getattr(fn, '__name__', '?')}")
    # one row per (kind, object): worst value, first frame
    merged = {}
    for it in issues:
        k = (it["kind"], it["object"])
        if k not in merged or (isinstance(it["value"], float) and abs(it["value"]) > abs(merged[k]["value"] or 0)):
            merged[k] = it
    rows = list(merged.values())
    counts = {}
    for it in rows:
        counts[it["kind"]] = counts.get(it["kind"], 0) + 1
    if log:
        log("sceneqa: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "clean")
            + (f" (frames {frames})" if rows else ""))
        for it in rows[:max_rows]:
            log(f"  sceneqa {it['kind']:16} {it['object']} @ {it['frame']}: {it['hint']}")
    if visible:
        log("sceneqa: readable people in frame " + ", ".join(f"{f}: {n}" for f, n in sorted(visible.items())))
    slow = sorted(timings.items(), key=lambda kv: -kv[1])[:5]
    log("sceneqa: time " + ", ".join(f"{k} {v:.1f}s" for k, v in slow) + f" (total {sum(timings.values()):.1f}s)")
    rep = {"frames": frames, "counts": counts, "issues": rows, "people_visible": visible, "camera": camera_rows,
           "timings": timings}
    if heroes is not None:
        rep["heroes"] = heroes
    return rep


def write(out_dir, rep):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "sceneqa.json")
    with open(p, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    return p


def horizon_y(direction, lens, sensor=36.0):
    """Height of the horizon on screen (0 = bottom, 1 = top) for a level (Track To, no roll) camera looking along
    `direction` with a vertical sensor fit."""
    dx, dy, dz = direction
    pitch = math.atan2(dz, math.hypot(dx, dy))
    return 0.5 - math.tan(pitch) * lens / sensor


def horizon_centred(rows, band=0.08, share=0.5):
    """True when the horizon sits within `band` of the frame's middle on more than `share` of the frames (camera
    rows: x, y, z, dx, dy, dz, lens): the frame splits in two halves, the eye has no anchor (rule of thirds)."""
    ys = [horizon_y(r[3:6], r[6]) for r in rows]
    mid = [y for y in ys if abs(y - 0.5) < band]
    return bool(ys) and len(mid) / len(ys) > share, (round(sorted(ys)[len(ys) // 2], 3) if ys else None)


def horizon_off(rows, want, band=0.08, share=0.5):
    """True when the horizon is more than `band` away from the height the shot asks for (`want`, 0 = bottom) on
    more than `share` of the frames (camera rows as horizon_centred)."""
    ys = [horizon_y(r[3:6], r[6]) for r in rows]
    off = [y for y in ys if abs(y - want) > band]
    return bool(ys) and len(off) / len(ys) > share, (round(sorted(ys)[len(ys) // 2], 3) if ys else None)


# ---------------------------------------------------------------- in-camera transitions across shots
def compare_cameras(a, b, pos_tol=0.05, ang_tol_deg=0.2, lens_tol=0.05):
    """Two sceneqa reports (or their "camera" dicts) of shots that overlap in time (an in-camera dissolve, wipe
    or flash): over the frames both cover, the cameras must be the same. Returns dict(frames, pos_max, ang_max_deg,
    lens_max, ok, problems)."""
    ca = a.get("camera", a) if isinstance(a, dict) else a
    cb = b.get("camera", b) if isinstance(b, dict) else b
    common = sorted(set(map(int, ca)) & set(map(int, cb)))
    pm = am = lm = 0.0
    for f in common:
        p, q = ca.get(f, ca.get(str(f))), cb.get(f, cb.get(str(f)))
        pm = max(pm, math.dist(p[:3], q[:3]))
        dot = sum(x * y for x, y in zip(p[3:6], q[3:6])) / max(1e-9, math.hypot(*p[3:6]) * math.hypot(*q[3:6]))
        am = max(am, math.degrees(math.acos(max(-1.0, min(1.0, dot)))))
        lm = max(lm, abs(p[6] - q[6]))
    probs = []
    if common and pm > pos_tol:
        probs.append(f"camera positions differ by up to {pm:.2f} m over the overlap")
    if common and am > ang_tol_deg:
        probs.append(f"view directions differ by up to {am:.2f} deg")
    if common and lm > lens_tol:
        probs.append(f"lenses differ by up to {lm:.2f} mm")
    return {"frames": [common[0], common[-1]] if common else [], "pos_max": round(pm, 3), "ang_max_deg": round(am, 3),
            "lens_max": round(lm, 3), "ok": not probs, "problems": probs}


def _cli(argv):
    if len(argv) >= 3 and argv[0] == "overlap":
        a, b = (json.load(open(os.path.join(p, "sceneqa.json") if os.path.isdir(p) else p)) for p in argv[1:3])
        r = compare_cameras(a, b)
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    print("usage: python3 -m worldkit.sceneqa overlap OUT_A OUT_B")
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
