"""Weather in a room or a street, loop-safe: rain streaks (falling, or rising out of the puddles in a surreal room),
puddles with irregular outlines (their shapes also feed the rain) and the rain's own water material. Every motion
repeats exactly every N frames (integer laps per loop), so a seamless loop stays seamless.

    from worldkit import weather, water
    spots = [(s, y, rx, ry, yaw), ...]                                         # puddles along a corridor
    weather.puddles(room, spots, water.pool_material("puddle", N, rain=(9.0, 70, 0.3)))
    weather.rain(room, N, count=4000, sources=spots, up=True, gate=loops.window(c, w), lane=(0.0, 0.4))

Rain is lit, never emissive: a streak shows where a lamp lights it from behind or the side, as on a film set
(glowing drops read as confetti or snow: the first upward-rain review, 2026-12-05; the asset QA emissive_speck).
"""
import math
import random

try:
    import bpy
    import bmesh
    from mathutils import Vector
except ImportError:                                      # pragma: no cover
    bpy = bmesh = Vector = None

WOBBLE = 0.22                                            # a puddle's outline strays at most this share from its ellipse


def rain_material(name="wk_rain", colour=(0.82, 0.88, 0.95), glass=0.75):
    """Water in the air: clear glass (IOR 1.33) mixed with a little translucency, so a streak catches a lamp behind
    or beside it and stays faint elsewhere. Never emissive."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.remove(N["Principled BSDF"])
    out = N["Material Output"]
    gl, tr, mix = N.new("ShaderNodeBsdfGlass"), N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
    gl.inputs["Color"].default_value = tr.inputs["Color"].default_value = (*colour, 1)
    gl.inputs["IOR"].default_value = 1.33
    gl.inputs["Roughness"].default_value = 0.02
    mix.inputs["Fac"].default_value = 1.0 - glass
    L.new(gl.outputs[0], mix.inputs[1])
    L.new(tr.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    m["wk_rain"] = True
    return m


def outline(rx, ry, seed=0, n=40, wobble=WOBBLE):
    """An irregular closed outline around an rx x ry ellipse: n (u, v) points whose radius strays by three smooth
    random harmonics, at most `wobble` of the ellipse's (so the ellipse scaled 1 - wobble always lies inside)."""
    r = random.Random(seed)
    harm = [(k, r.uniform(0.3, 1.0) / k, r.uniform(0, 2 * math.pi)) for k in (2, 3, 5)]
    peak = sum(a for _, a, _ in harm)
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        f = 1.0 + wobble * sum(a * math.sin(k * t + ph) for k, a, ph in harm) / peak
        pts.append((rx * f * math.cos(t), ry * f * math.sin(t)))
    return pts


def puddles(room, spots, mat, z=0.004, seed=0, n=40, collection=None, name=None):
    """Flat puddles on a floor: one mesh of irregular discs (outline()) at height z (a few mm over the floor),
    facing up, for spots (s, y, rx, ry, yaw) in the room's frame (interiors.Segment). `mat`: still water (e.g.
    water.pool_material with rain ripples, tagged wk_glossy). The spots are stored on the object (wk_puddles), the
    sources for rain(). Returns the object."""
    bm = bmesh.new()
    for j, (s, y, rx, ry, yaw) in enumerate(spots):
        c, sn = math.cos(yaw), math.sin(yaw)
        ring = [bm.verts.new(room.frame(s + u * c - v * sn, y + u * sn + v * c, z)[0])
                for u, v in outline(rx, ry, seed=seed * 101 + j, n=n)]
        f = bm.faces.new(ring)
        f.normal_update()
        if f.normal.z < 0:
            f.normal_flip()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name or f"{room.name}_puddles")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(me.name, me)
    (collection or bpy.context.collection).objects.link(ob)
    ob["wk_puddles"] = [list(map(float, sp)) for sp in spots]
    return ob


def _source_point(rnd, spots, areas, total):
    """A random (s, y) inside one of the spots (weighted by area), within its inner ellipse (1 - WOBBLE)."""
    x = rnd.uniform(0, total)
    for (s, y, rx, ry, yaw), a in zip(spots, areas):
        x -= a
        if x <= 0:
            break
    rr, t = math.sqrt(rnd.random()) * (1 - WOBBLE), rnd.uniform(0, 2 * math.pi)
    u, v = rx * rr * math.cos(t), ry * rr * math.sin(t)
    c, sn = math.cos(yaw), math.sin(yaw)
    return s + u * c - v * sn, y + u * sn + v * c


def rain(room, N, count=3000, sources=None, s0=None, s1=None, margin=0.3, z0=0.0, z1=None, up=False,
         laps=(22, 32), length=0.16, radius=0.0035, gate=None, rest=0.25, start=1, seed=0, lane=None,
         taper=0.8, colour=(0.82, 0.88, 0.95), collection=None, name="rain"):
    """Rain in a room (interiors.Segment): `count` streaks `length` m long, `radius` m thick, each running between
    z0 and z1 (falling, or rising when `up`: out of the puddles) a whole number of times per loop (its own integer
    in `laps`: speeds vary, the loop stays exact), periodic in `N` frames from `start` (Geometry Nodes on a point
    cloud, one instanced streak). sources: spots (s, y, rx, ry, yaw) the streaks start from (puddles()), else the
    whole floor s0..s1 within `margin` of the walls. The share falling is rest..1 with the driver expression
    `gate` (e.g. loops.window: a drizzle turning into a downpour at a room's peak); the others are scaled to
    nothing (stable point count). lane = (y, half): a dry lane along the room, the camera's path (a streak
    crossing the lens fills the frame). taper: the streak is a teardrop, round at its leading end (the top when
    rising) and thinning to (1 - taper) of its radius at the tail, so a still frame shows which way it moves
    (uniform lines read as ordinary rain falling: the upward-rain review, 2026-12-06). Returns the point-cloud
    object (its streak, `<name>_streak`, is hidden)."""
    from . import loops
    rnd = random.Random(seed)
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    z1 = room.height - 0.05 if z1 is None else z1
    half = room.width / 2 - margin
    if sources:
        areas = [math.pi * rx * ry for _, _, rx, ry, _ in sources]
        total = sum(areas)
    pts, tries = [], 0
    while len(pts) < count:
        tries += 1
        if tries > 50 * count:
            raise ValueError(f"rain {name}: no room for {count} streaks outside the lane {lane}")
        if sources:
            s, y = _source_point(rnd, sources, areas, total)
        else:
            s, y = rnd.uniform(s0, s1), rnd.uniform(-half, half)
        if lane and abs(y - lane[0]) < lane[1]:
            continue
        pts.append(tuple(room.frame(s, y, z0)[0]))
    me = bpy.data.meshes.new(name)
    me.vertices.add(count)
    me.vertices.foreach_set("co", [c for p in pts for c in p])
    for attr, vals in (("wk_seed", [rnd.random() for _ in range(count)]),
                       ("wk_laps", [float(rnd.randint(laps[0], laps[1])) for _ in range(count)]),
                       ("wk_keep", [rnd.random() for _ in range(count)])):
        me.attributes.new(attr, "FLOAT", "POINT").data.foreach_set("value", vals)
    me.update()
    holder = bpy.data.objects.new(name, me)
    (collection or bpy.context.collection).objects.link(holder)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=6, v_segments=10, radius=1.0)
    for v in bm.verts:                                       # a teardrop: full at the leading end, thin behind
        lead = (v.co.z + 1) / 2 if up else (1 - v.co.z) / 2  # 0 at the tail, 1 at the head
        k = radius * (1 - taper * (1 - lead) ** 1.5)
        v.co.x, v.co.y, v.co.z = v.co.x * k, v.co.y * k, v.co.z * length / 2
    me_s = bpy.data.meshes.new(f"{name}_streak")
    bm.to_mesh(me_s)
    bm.free()
    me_s.materials.append(rain_material(colour=colour))
    streak = bpy.data.objects.new(f"{name}_streak", me_s)
    (collection or bpy.context.collection).objects.link(streak)
    streak.location = room.frame(0.0, 0.0, (z0 + z1) / 2)[0]    # (hidden, inside the room: the bounds stay true)
    streak.hide_render = streak.hide_viewport = True

    ng = bpy.data.node_groups.new(f"{name}_fall", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_, l_ = ng.nodes, ng.links
    gi, go = n_.new("NodeGroupInput"), n_.new("NodeGroupOutput")

    def op(kind, a, b=None):
        m = n_.new("ShaderNodeMath")
        m.operation = kind
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                l_.new(v, m.inputs[i])
        return m.outputs[0]

    def attr(nm):
        a = n_.new("GeometryNodeInputNamedAttribute")
        a.data_type = "FLOAT"
        a.inputs["Name"].default_value = nm
        return a.outputs["Attribute"]

    st = n_.new("GeometryNodeInputSceneTime")
    u = op("DIVIDE", op("SUBTRACT", st.outputs["Frame"], float(start)), float(N))        # loops run 0..1
    ph = op("FRACT", op("ADD", attr("wk_seed"), op("MULTIPLY", attr("wk_laps"), u)))     # exact at u = 1
    rise = op("MULTIPLY", ph if up else op("SUBTRACT", 1.0, ph), z1 - z0)
    off = n_.new("ShaderNodeCombineXYZ")
    l_.new(rise, off.inputs["Z"])
    sp = n_.new("GeometryNodeSetPosition")
    l_.new(gi.outputs[0], sp.inputs["Geometry"])
    l_.new(off.outputs[0], sp.inputs["Offset"])
    dens = n_.new("ShaderNodeValue")
    dens.name = dens.label = "wk_rain_density"
    dens.outputs[0].default_value = 1.0
    if gate:
        loops.driver(dens.outputs[0], "default_value", None, N, f"({rest:.4f} + {1 - rest:.4f}*{gate})", start=start)
    keep = op("LESS_THAN", attr("wk_keep"), dens.outputs[0])                           # 1 falls, 0 sleeps
    oi = n_.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = streak
    oi.inputs["As Instance"].default_value = True
    oi.transform_space = "ORIGINAL"
    iop = n_.new("GeometryNodeInstanceOnPoints")
    l_.new(sp.outputs[0], iop.inputs["Points"])
    l_.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    l_.new(keep, iop.inputs["Scale"])
    l_.new(iop.outputs[0], go.inputs[0])
    holder.modifiers.new("fall", "NODES").node_group = ng
    holder["wk_rain"] = {"z0": z0, "z1": z1, "up": bool(up), "lane": list(lane) if lane else None}
    holder["wk_fx"] = True                                     # an effect, not a thing (clutter, any solid test)
    streak["wk_fx"] = True
    return holder
