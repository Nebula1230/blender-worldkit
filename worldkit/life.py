"""Signs of life: the small motions that make a place feel lived in (any video), all periodic in the loop.

    from worldkit import life
    life.rock(chair, N, amp=0.1, laps=9)                 # a rocking chair, about its base
    life.sway(sign, N, amp=0.06, laps=13)                # a hung sign or plant, about its top
    life.spin(fan, N, laps=180)                          # a ceiling fan
    life.scurry(rat, room, N, run=1.2, laps=5)            # a rat dashing along a wall and back, pausing at each end
    life.swarm(lamp, N, n=7, kind="moth")                 # moths circling a lamp, outside its bounds
    life.swarm((x, y, z), N, n=40, kind="firefly", radius=(3, 1.5, 0.6))   # fireflies blinking over water
    life.steam(at, N, height=0.6)                         # a wisp rising from a cup, a drain, a vent

Every motion is a driver of the loop phase p with integer laps (loops.driver), so frame start + N equals frame start
(loops.check). Props turn about a pivot empty (their base, top or centre, from their bounds) that they are
parented to, never about the scan's own origin (scans put it anywhere). reach(spec, lo, hi) is how far a prop's
motion takes it beyond its box at rest: clutter.scatter keeps that much more room around a prop whose kit entry
has a "life" spec, so a rocking chair never rocks into the wall and a rat's run is clear and stands on the floor.
Swarms and steam are effects (wk_fx): no obstacle to clutter, never a support.
"""
import math
import random

import bpy
from mathutils import Matrix, Vector

from . import loops

KINDS = ("rock", "sway", "spin", "bob", "scurry")


# ------------------------------------------------------------------ bounds and pivots
def bounds(ob):
    """ob's box (lo, hi) in its own space (scale included), over its meshes and its children's."""
    bpy.context.view_layer.update()
    inv = ob.matrix_world.inverted()
    pts = []
    for o in [ob] + list(ob.children_recursive):
        if o.type in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
            m = inv @ o.matrix_world
            pts += [m @ Vector(c) for c in o.bound_box]
    if not pts:
        raise ValueError(f"life: {ob.name} has no geometry")
    s = ob.matrix_world.to_scale()
    pts = [Vector((p.x * s.x, p.y * s.y, p.z * s.z)) for p in pts]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


_AT = {"base": (0.5, 0.5, 0.0), "top": (0.5, 0.5, 1.0), "centre": (0.5, 0.5, 0.5)}


def pivot(ob, at="base", name=None, frame=None):
    """An empty at `ob`'s base / top / centre (its bounds) or at a point (x, y, z) of its own space, turned like
    `ob` (or like `frame`, a 4x4 world matrix: a surface's), with `ob` parented to it, its world place unchanged.
    Returns the empty: drive its rotation or location to move `ob` about that point."""
    lo, hi = bounds(ob)
    if isinstance(at, str):
        f = _AT[at]
        p = Vector([lo[i] + (hi[i] - lo[i]) * f[i] for i in range(3)])
    else:
        p = Vector(at)
    mw = ob.matrix_world.copy()
    loc, rot, _s = mw.decompose()
    world_p = loc + rot @ p
    e = bpy.data.objects.new(name or f"{ob.name}_pivot", None)
    e.empty_display_size = 0.1
    for c in ob.users_collection:
        c.objects.link(e)
    r = (frame.to_quaternion() if frame is not None else rot)
    e.matrix_world = Matrix.Translation(world_p) @ r.to_matrix().to_4x4()
    if ob.parent is not None:                                  # keep the prop under what carried it
        pw = e.matrix_world.copy()
        e.parent = ob.parent
        e.matrix_world = pw
    bpy.context.view_layer.update()
    ob.parent = e
    ob.matrix_parent_inverse = Matrix()
    ob.matrix_world = mw
    e.rotation_mode = "XYZ"
    e["wk_life"] = True
    return e


def _drive_rot(e, axis, N, start, expr):
    i = "xyz".index(axis)
    r0 = e.rotation_euler[i]
    loops.driver(e, "rotation_euler", i, N, f"{r0:.5f} + {expr}", start)


# ------------------------------------------------------------------ prop motions
def _drive_offset(e, vec, N, start, expr):
    """Move pivot `e` by world vector `vec` times expr (its location is in its parent's space)."""
    v = Vector(vec)
    if e.parent is not None:
        v = e.parent.matrix_world.to_3x3().inverted() @ v
    for i, c0 in enumerate(e.location.copy()):
        if abs(v[i]) > 1e-7:
            loops.driver(e, "location", i, N, f"{c0:.5f} + {v[i]:.6f}*({expr})", start)


def rock(ob, N, amp=0.1, laps=9, axis="x", at="base", start=1, seed=0):
    """Rock `ob` by +-amp radians about its own `axis` through `at` (a rocking chair on its rockers, a security
    camera panning about z at its "top", a hinged sign), `laps` times per loop. Rocking on its base about a
    horizontal axis, it rises as it tilts (by its half-depth x |sin|: it rolls on its rockers, its edge never
    sinks into the floor). Returns the pivot empty."""
    ph = random.Random(seed).uniform(0, math.tau)
    lo, hi = bounds(ob)
    e = pivot(ob, at)
    ang = f"{amp:.4f}*sin(p*{int(laps)} + {ph:.3f})"
    _drive_rot(e, axis, N, start, ang)
    if at == "base" and axis in "xy":
        half = (hi.y - lo.y if axis == "x" else hi.x - lo.x) / 2
        _drive_offset(e, e.matrix_world.to_3x3().col[2].normalized() * half, N, start, f"abs(sin({ang}))")
    return e


def sway(ob, N, amp=0.05, laps=11, at="top", axes="xy", start=1, seed=0):
    """Sway `ob` about `at` (a hung plant, a sign on a chain, a lamp on its flex) on its own `axes`, +-amp radians,
    at two near frequencies (laps, laps + 2): a slow ellipse, never a metronome. A sign hung on a wall (its front
    -y) sways along the wall only: axes="y". Returns the pivot."""
    r = random.Random(seed)
    e = pivot(ob, at)
    for k, ax in enumerate(a for a in "xy" if a in axes):
        _drive_rot(e, ax, N, start, f"{amp * (1.0, 0.7)[k]:.4f}*sin(p*{int(laps) + 2 * k} + {r.uniform(0, math.tau):.3f})")
    return e


def spin(ob, N, laps=120, axis="z", at="centre", start=1, seed=0):
    """Turn `ob` round its own `axis` through `at`, `laps` whole turns per loop (a fan, a wheel, a mobile; signed:
    the direction). Returns the pivot."""
    e = pivot(ob, at)
    _drive_rot(e, axis, N, start, f"p*{int(laps)}")
    return e


def bob(ob, N, amp=0.03, laps=7, start=1, seed=0):
    """Bob `ob` up and down its own z by +-amp m (a lantern on water, a balloon, a hovering thing). Returns the
    pivot."""
    r = random.Random(seed)
    e = pivot(ob, "base")
    z0 = e.location.z
    loops.driver(e, "location", 2, N, f"{z0:.5f} + {amp:.4f}*sin(p*{int(laps)} + {r.uniform(0, math.tau):.3f})",
                 start)
    return e


def scurry(ob, room, N, run=1.0, laps=5, front="-y", surface="floor", sharp=4.0, start=1, seed=0):
    """A critter (a rat, a mouse, a beetle) dashing `run` m along the room (its s) and back, `laps` times per loop:
    a dash, a pause at the end while it turns round, a dash back (clamped sine: `sharp` sets how much of the time
    it rests). It faces where it runs: `front` is its model's nose axis. Its place at rest is the middle of the
    run. On any surface (a ceiling, an Escher wall): it runs and turns in that surface's frame. Returns the pivot
    that runs (its child, a second pivot, turns it round)."""
    import numpy as np
    from . import clutter
    lo, hi = bounds(ob)
    p = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))           # its base centre, own space (scaled)
    loc, rot, scl = ob.matrix_world.decompose()
    c = loc + rot @ p
    su = clutter._surface(room, surface, clutter._local(room, np.array([list(c)])))[0]
    F = room.surface_matrix(surface, float(su[0]), float(su[1]), float(su[2]))
    nose = {"+x": 0.0, "+y": math.pi / 2, "-x": math.pi, "-y": -math.pi / 2}[front]
    R = F.to_quaternion().to_matrix().to_4x4() @ Matrix.Rotation(-nose, 4, "Z")   # its nose along the room
    ob.matrix_world = Matrix.Translation(c - R.to_3x3() @ p) @ R @ Matrix.Diagonal(scl).to_4x4()
    runner = pivot(ob, tuple(p), frame=F, name=f"{ob.name}_run")
    turner = pivot(ob, tuple(p), frame=F, name=f"{ob.name}_turn")    # under the runner, its z the surface's up
    ph = random.Random(seed).uniform(0, math.tau)
    k = int(laps)
    ax = F.to_3x3().col[0].normalized()
    if runner.parent is not None:
        ax = runner.parent.matrix_world.to_3x3().inverted() @ ax
    go = f"max(-1, min(1, {sharp:.2f}*sin(p*{k} + {ph:.3f})))"
    for i, c0 in enumerate(runner.location.copy()):
        if abs(ax[i]) > 1e-6:
            loops.driver(runner, "location", i, N, f"{c0:.5f} + {ax[i] * run / 2:.5f}*{go}", start)
    # running + while cos > 0: nose along +x; back the other way; it turns round while it rests at an end
    turner.rotation_mode = "XYZ"
    r0 = turner.rotation_euler[2]
    loops.driver(turner, "rotation_euler", 2, N,
                 f"{r0:.5f} + 1.5707963*(1 - max(-1, min(1, 6*cos(p*{k} + {ph:.3f}))))", start)
    runner["wk_scurry"] = run
    return runner


def reach(spec, lo, hi):
    """How far (dx, dy, dz) beyond its box at rest (lo, hi: its own space) a prop's motion `spec` takes it, on
    each side: what clutter.scatter adds to its box when it looks for room. dz is upward only."""
    kind = spec["kind"]
    ex = [hi[i] - lo[i] for i in range(3)]
    if kind == "rock":
        a = abs(spec.get("amp", 0.1))
        axis = spec.get("axis", "x")
        if axis == "z":
            r = math.hypot(ex[0], ex[1]) / 2
            return (max(0.0, r - ex[0] / 2), max(0.0, r - ex[1] / 2), 0.0)
        base = spec.get("at", "base") == "base"
        h = ex[2] if base else ex[2] / 2
        d = h * math.sin(a) + 0.02
        lift = ((ex[1] if axis == "x" else ex[0]) / 2 * math.sin(a) if base else 0.0) + 0.02
        return (d, 0.0, lift) if axis == "y" else (0.0, d, lift)
    if kind == "sway":
        d = ex[2] * math.sin(abs(spec.get("amp", 0.05))) + 0.01
        axes = spec.get("axes", "xy")
        return (d if "y" in axes else 0.0, d if "x" in axes else 0.0, 0.0)
    if kind == "spin":
        if spec.get("axis", "z") != "z":
            raise ValueError("life.reach: a prop set down spins about its z (a fan, a turntable); one on a "
                             "horizontal axis would turn through what it stands on")
        r = math.hypot(ex[0], ex[1]) / 2
        return (r - ex[0] / 2, r - ex[1] / 2, 0.0)
    if kind == "bob":
        return (0.0, 0.0, abs(spec.get("amp", 0.03)))
    if kind == "scurry":
        r = max(ex[0], ex[1]) / 2
        return (spec.get("run", 1.0) / 2 + max(0.0, r - ex[0] / 2), max(0.0, r - ex[1] / 2), 0.0)
    raise ValueError(f"life: a motion is one of {KINDS}, not {kind!r}")


def apply(ob, spec, N, start=1, seed=0, room=None, surface="floor"):
    """Give `ob` the motion `spec` ({"kind": one of KINDS, and that function's keywords}). Returns the pivot."""
    kw = {k: v for k, v in spec.items() if k != "kind"}
    kind = spec["kind"]
    if kind == "scurry":
        if room is None:
            raise ValueError("life.apply: a scurry runs along a room: give room=")
        return scurry(ob, room, N, surface=surface, start=start, seed=seed, **kw)
    fn = {"rock": rock, "sway": sway, "spin": spin, "bob": bob}.get(kind)
    if fn is None:
        raise ValueError(f"life: a motion is one of {KINDS}, not {kind!r}")
    return fn(ob, N, start=start, seed=seed, **kw)


# ------------------------------------------------------------------ swarms: moths, flies, fireflies
SWARM = {
    #            body (m)  wing span  colour                 flaps per s  orbit laps  glow
    "moth": dict(size=0.012, span=0.034, colour=(0.55, 0.48, 0.38), flap=9.0, laps=(5, 11), glow=0.0),
    "fly": dict(size=0.006, span=0.014, colour=(0.05, 0.05, 0.05), flap=14.0, laps=(9, 19), glow=0.0),
    "firefly": dict(size=0.007, span=0.012, colour=(0.12, 0.11, 0.07), flap=8.0, laps=(2, 5), glow=1.0),
}


def _mottle(nt, colour, scale, spread=0.35):
    """A Base Color that varies (a noise between darker and lighter `colour`): scanned insects are never one
    colour (asset QA uniform_albedo). Returns the colour output."""
    N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 4.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*[c * (1 - spread) for c in colour], 1)
    ramp.color_ramp.elements[1].color = (*[min(1.0, c * (1 + spread)) for c in colour], 1)
    L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def _swarm_material(kind, colour, glow, part="body"):
    """An insect's body or wings: mottled (never one colour); wings thin and partly translucent; a firefly's body
    glows by its ["wk_glow"] (an object attribute, each its own rhythm), tagged wk_hot (a light on purpose, not a
    glowing speck of dust: asset QA emissive_speck)."""
    name = f"wk_swarm_{kind}_{part}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    wing = part == "wing"
    base = [min(1.0, c * 1.4) for c in colour] if wing else colour
    nt.links.new(_mottle(nt, base, 900.0 if wing else 600.0), bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.55 if wing else 0.7
    if wing:
        bs.inputs["Transmission Weight"].default_value = 0.35
        bs.inputs["Alpha"].default_value = 0.85
    elif glow:
        at = nt.nodes.new("ShaderNodeAttribute")              # per insect: ["wk_glow"], driven (blinks)
        at.attribute_type = "OBJECT"
        at.attribute_name = "wk_glow"
        bs.inputs["Emission Color"].default_value = (0.75, 1.0, 0.25, 1)
        nt.links.new(at.outputs["Fac"], bs.inputs["Emission Strength"])
        m["wk_hot"] = True
    return m


def _insect_meshes(kind, size, span, mat, wing_mat):
    body = bpy.data.meshes.get(f"wk_{kind}_body")
    if body is None:
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=size / 2)
        bmesh.ops.scale(bm, vec=(0.6, 1.6, 0.6), verts=list(bm.verts))
        body = bpy.data.meshes.new(f"wk_{kind}_body")
        bm.to_mesh(body)
        bm.free()
        body.materials.append(mat)
    wing = bpy.data.meshes.get(f"wk_{kind}_wing")
    if wing is None:
        w = span / 2
        wing = bpy.data.meshes.new(f"wk_{kind}_wing")
        wing.from_pydata([(0, -size * 0.3, 0), (w, -size * 0.5, 0), (w * 0.85, size * 0.6, 0), (0, size * 0.4, 0)],
                         [], [(0, 1, 2, 3)])
        wing.materials.append(wing_mat)
    return body, wing


def swarm(around, N, n=6, kind="moth", radius=None, clear=0.08, core=None, yaw=0.0, start=1, seed=0,
          collection=None, name=None, fps=None):
    """`n` insects (SWARM: "moth", "fly", "firefly") flying round `around`: a mesh object (a lamp: they keep `clear`
    m outside its bounds, as a sphere), a light or an empty (a lamp's bulb: interiors.practical's light; they keep
    `core` + `clear` m from it: the size of the shade round the bulb, not a 4 m pole's) or a point (x, y, z); `core`
    overrides the bounds' sphere. Each on its own closed path (sums of integer-lap sines:
    periodic) within `radius` ((rx, ry, rz) m, rx along heading `yaw`: a room's length, Segment.frame's second
    value; default: the object's half-size + 0.35 m), wings beating at the
    kind's rate (`fps`), fireflies blinking (their ["wk_glow"], each its own rhythm). Effects (wk_fx). Returns the
    holder empty (its children: the insects)."""
    spec = SWARM[kind]
    r = random.Random(seed)
    col = collection or bpy.context.collection
    name = name or f"swarm_{kind}"
    if isinstance(around, bpy.types.Object):
        bpy.context.view_layer.update()
        pts = [o.matrix_world @ Vector(c) for o in [around] + list(around.children_recursive)
               if o.type == "MESH" for c in o.bound_box] if around.type == "MESH" else []
        if pts:
            lo = Vector([min(p[i] for p in pts) for i in range(3)])
            hi = Vector([max(p[i] for p in pts) for i in range(3)])
            centre = (lo + hi) / 2
            core = (max((hi - lo).length / 2, 0.02) if core is None else core) + clear
        else:
            centre, core = around.matrix_world.translation.copy(), (0.05 if core is None else core) + clear
    else:
        centre, core = Vector(around), (0.0 if core is None else core + clear)
    rx, ry, rz = radius or (core + 0.35, core + 0.35, core * 0.6 + 0.25)
    mat = _swarm_material(kind, spec["colour"], spec["glow"])
    wing_mat = _swarm_material(kind, spec["colour"], 0.0, part="wing")
    body_me, wing_me = _insect_meshes(kind, spec["size"], spec["span"], mat, wing_mat)
    holder = bpy.data.objects.new(name, None)
    col.objects.link(holder)
    holder.location = centre
    holder.rotation_euler = (0.0, 0.0, yaw)
    holder["wk_fx"] = True
    secs = N / (fps or bpy.context.scene.render.fps)
    flap = max(1, round(spec["flap"] * secs))
    for i in range(n):
        b = bpy.data.objects.new(f"{name}_{i}", body_me)
        col.objects.link(b)
        b.parent = holder
        b["wk_fx"] = True
        a1, a2, a3 = (r.randint(*spec["laps"]) * r.choice((-1, 1)) for _ in range(3))
        p1, p2, p3 = (r.uniform(0, math.tau) for _ in range(3))
        w1 = r.uniform(0.25, 0.45)                               # a wobble on the orbit, also integer laps
        k = r.randint(2, 4)
        # radius never under `core` (round the lamp, not through it): a circle of (core..rx) with a wobble
        rr = f"({max(core, 0.05):.4f} + {(rx - max(core, 0.05)):.4f}*(0.5 + 0.5*sin(p*{k * abs(a1)} + {p2:.3f})))"
        loops.driver(b, "location", 0, N, f"{rr}*cos(p*{a1} + {p1:.3f})", start)
        loops.driver(b, "location", 1, N, f"{rr}*{ry / max(rx, 1e-6):.4f}*sin(p*{a1} + {p1:.3f})", start)
        loops.driver(b, "location", 2, N, f"{rz:.4f}*({1 - w1:.3f}*sin(p*{a2} + {p3:.3f}) + {w1:.3f}*sin(p*{a3}))",
                     start)
        # heading (its nose +y) along its orbit: the circle's tangent, a quarter turn ahead of its angle
        loops.driver(b, "rotation_euler", 2, N, f"p*{a1} + {p1:.3f} + {0.0 if a1 > 0 else math.pi:.4f}", start)
        b.rotation_euler[0] = 0.0
        loops.driver(b, "rotation_euler", 1, N, f"0.35*sin(p*{a2} + {p3:.3f})", start)
        for s in (-1, 1):
            wg = bpy.data.objects.new(f"{name}_{i}_wing{'LR'[s > 0]}", wing_me)
            col.objects.link(wg)
            wg.parent = b
            wg["wk_fx"] = True
            wg.scale.x = s
            loops.driver(wg, "rotation_euler", 1, N, f"{-s:.0f}*0.9*sin(p*{flap} + {i * 0.7:.3f})", start)
        if spec["glow"]:
            b["wk_glow"] = 0.0
            bl, bp = r.randint(7, 15), r.uniform(0, math.tau)
            fc = b.driver_add('["wk_glow"]')
            fc.driver.type = "SCRIPTED"
            fc.driver.expression = loops.loop_expr(f"60*max(0, sin(p*{bl} + {bp:.3f}))**8", N, start)
    return holder


# ------------------------------------------------------------------ steam
def _steam_material(name, N, start, density, rise, colour):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    Nn, L = nt.nodes, nt.links
    Nn.remove(Nn["Principled BSDF"])
    out = Nn["Material Output"]
    tc = Nn.new("ShaderNodeTexCoord")
    sep = Nn.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sep.inputs[0])
    clock = Nn.new("ShaderNodeValue")
    clock.name = clock.label = "wk_loop_clock"
    loops._linear_cyclic(clock.outputs[0], "default_value", None, [(start, 0.0), (start + N, 1.0)])

    def math_(op, a, b=None):
        n = Nn.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]
    # two noises rising: z - rise*t and z - rise*(t - 1), cross-faded by t: equal at both ends of the loop
    obj = tc.outputs["Object"]
    noises = []
    for shift in (math_("MULTIPLY", clock.outputs[0], rise), math_("MULTIPLY", math_("SUBTRACT", clock.outputs[0], 1.0),
                                                                    rise)):
        comb = Nn.new("ShaderNodeCombineXYZ")
        so = Nn.new("ShaderNodeSeparateXYZ")
        L.new(obj, so.inputs[0])
        L.new(so.outputs[0], comb.inputs[0])
        L.new(so.outputs[1], comb.inputs[1])
        L.new(math_("SUBTRACT", so.outputs[2], shift), comb.inputs[2])
        nz = Nn.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 9.0
        nz.inputs["Detail"].default_value = 3.0
        L.new(comb.outputs[0], nz.inputs["Vector"])
        noises.append(nz.outputs["Fac"])
    mx = Nn.new("ShaderNodeMix")
    mx.data_type = "FLOAT"
    L.new(clock.outputs[0], mx.inputs["Factor"])
    L.new(noises[0], mx.inputs["A"])
    L.new(noises[1], mx.inputs["B"])
    # shape: a plume widening upward, fading in at the bottom and out at the top
    z = sep.outputs[2]
    x = math_("SUBTRACT", sep.outputs[0], 0.5)
    y = math_("SUBTRACT", sep.outputs[1], 0.5)
    rad = math_("SQRT", math_("ADD", math_("MULTIPLY", x, x), math_("MULTIPLY", y, y)))
    width = math_("ADD", 0.12, math_("MULTIPLY", z, 0.38))
    radial = math_("MAXIMUM", 0.0, math_("SUBTRACT", 1.0, math_("DIVIDE", rad, width)))
    vert = math_("MULTIPLY", math_("MINIMUM", 1.0, math_("MULTIPLY", z, 6.0)), math_("SUBTRACT", 1.0, z))
    wisp = math_("MAXIMUM", 0.0, math_("SUBTRACT", math_("MULTIPLY", mx.outputs[0], 2.2), 0.95))
    dens = math_("MULTIPLY", math_("MULTIPLY", math_("MULTIPLY", radial, vert), wisp), density)
    pv = Nn.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*colour, 1)
    pv.inputs["Anisotropy"].default_value = 0.3
    L.new(dens, pv.inputs["Density"])
    L.new(pv.outputs[0], out.inputs["Volume"])
    m["wk_loop"] = N
    return m


def steam(at, N, height=0.6, width=0.3, density=6.0, rise=2.5, colour=(0.92, 0.93, 0.95), start=1,
          collection=None, name=None):
    """A wisp of steam or smoke rising from `at` (a world point: a cup's rim, a drain, a vent), `height` m tall and
    `width` m wide at the top: a volume whose noise rises (two copies cross-faded over the loop: the same at its
    two ends) inside a plume that widens upward and fades out at its top. `rise`: how many noise cells pass per
    loop. An effect (wk_fx). Returns the volume object."""
    import bmesh
    col = collection or bpy.context.collection
    name = name or "steam"
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * width, v.co.y * width, (v.co.z + 0.5) * height))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob.location = Vector(at)
    me.materials.append(_steam_material(f"wk_steam_{N}_{start}_{density:g}_{rise:g}", N, start, density, rise,
                                        colour))
    ob["wk_fx"] = True
    ob.visible_shadow = False
    return ob
