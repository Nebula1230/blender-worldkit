"""Old Kingdom river cargo boat (4th dynasty reliefs and models, the Khufu boat, the Wadi al-Jarf finds).

A planked hull with rising ends, a bipod mast (two legs joined at the top, with rungs) carrying a tall, narrow
linen sail between a top yard and a bottom boom held up by many lifts, forestay and backstays, rowers standing
on deck facing the stern with long oars on rope tholes, steering oars on each quarter, and a deck cabin of
wood and reed mats on the big boats. Everything that moves is cheap: the hull rides a "float" empty with noise
on its heave, roll and pitch; the sail breathes through two shape keys on a 160-vertex grid; each oar is a
rigid object keyed over the shot, its grip on the rower's hands, its loom through the thole.

    root = boat("merer", (x, y, 0), heading, L=20.0, cargo=4, crew=5, sail=True, seed=1)
    ...once the shot's animation is known:
    bring_to_life(root, moving=True, frame_start=1, frame_end=240)    # rowing; moving=False ships the oars

Hooks (egypt_ok.configure): `agents` returns an animated-agents module (rowers are its "row" clips, the deck
crew its idle clips, and the oars follow the rowers' sampled hands); without it rowers come from `person`
(or are empties) and the oars follow a synthetic stroke. `boat_base` builds the hull, deck and cargo
(default: hull() below).
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

from ._base import CONFIG, add_box, link, rope
from .materials import M_core, M_reed, M_tura, linen, planks, reed_mat, rough_wood
from .stone import block_obj

WATER_Z = 0.4                                     # water surface 0.4 m above the boat origin
NOMINAL_HANDS = Vector((0.0, -0.40, 1.50))        # agent space (-Y forward): mid-stroke grip when unknown
IDLE_KINDS = ("talkA", "talkB", "point")
LIFT = 1.6
ROW_STATS = {"hands": 0, "synthetic": 0}             # oars driven by the rowers' own hands / a stand-in cycle
_TRACKS = {}


def cyl(name, p0, p1, r, mat, parent=None, verts=10):
    """A cylinder from p0 to p1 (operator-built: linked to the active collection)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(p0 + p1) / 2, vertices=verts)
    o = bpy.context.object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    o.data.materials.append(mat)
    if parent is not None:
        o.parent = parent
    return o


_cyl = cyl


def _agents():
    f = CONFIG["agents"]
    return f() if f is not None else None


def _person(name, kind, loc, facing, seed):
    f = CONFIG["person"]
    if f is not None:
        return f(kind, loc, facing, seed)
    e = link(bpy.data.objects.new(name, None))                    # no people configured: a placeholder
    e.location = loc
    e.rotation_euler = (0.0, 0.0, facing)
    return e


def _noise(owner, path, index, strength, scale, phase, base=None, frame=0):
    """Key `path[index]` once and add a noise modifier: a cheap, endless, never-repeating motion."""
    if base is not None:
        getattr(owner, path)[index] = base
    owner.keyframe_insert(path, index=index, frame=frame)
    ad = owner.animation_data
    fc = next(c for c in ad.action.fcurves if c.data_path == path and c.array_index == index)
    m = fc.modifiers.new("NOISE")
    m.strength, m.scale, m.phase, m.depth = strength, scale, phase, 1
    return fc


def _oar_mesh(name, length, blade=1.1, bw=0.22, r=0.04, back=0.3):
    """An oar along +X, origin at the grip: loom from -back to the blade, a lanceolate blade (plane XZ)
    ending at +length."""
    me = bpy.data.meshes.get(name)
    if me:
        return me
    bm = bmesh.new()
    x_b = length - blade
    seg = 8
    rings = []
    for x in (-back, x_b + 0.1):
        rings.append([bm.verts.new((x, r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg))) for k in range(seg)])
    for k in range(seg):
        bm.faces.new((rings[0][k], rings[0][(k + 1) % seg], rings[1][(k + 1) % seg], rings[1][k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[1])                                         # the loom's end inside the blade: closed
    prof = []
    for i in range(9):
        u = i / 8
        prof.append((x_b + blade * u, bw * 0.5 * math.sin(math.pi * min(1.0, u * 1.15)) ** 0.7 + 0.02))
    top = [bm.verts.new((x, 0.012, h)) for x, h in prof] + [bm.verts.new((x, 0.012, -h)) for x, h in reversed(prof)]
    bot = [bm.verts.new((x, -0.012, h)) for x, h in prof] + [bm.verts.new((x, -0.012, -h)) for x, h in reversed(prof)]
    bm.faces.new(top)
    bm.faces.new(list(reversed(bot)))
    n = len(top)
    for k in range(n):
        bm.faces.new((top[k], bot[k], bot[(k + 1) % n], top[(k + 1) % n]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(rough_wood())
    return me


def _hands(col, frames):
    """Mid-point of an agent's two hands (agent space) at each scene frame in `frames`, or None.
    Sampled in a throwaway scene holding only that agent, so the shot itself is never re-evaluated.
    The agent loops (NLA) may have a fractional period: sampling the shot's own frames stays exact."""
    got = _TRACKS.setdefault(col.name, {})
    if got.get("none"):
        return None
    need = [f for f in frames if f not in got]
    if need:
        rig = next((o for o in col.all_objects if o.type == "ARMATURE"), None)
        if rig is None or "LeftHand" not in rig.pose.bones:
            got["none"] = True
            return None
        tmp = bpy.data.scenes.new("wk_hand_track")
        tmp.collection.children.link(col)
        off = Vector(col.instance_offset)
        try:
            for f in need:
                tmp.frame_set(f)
                r = rig.evaluated_get(tmp.view_layers[0].depsgraph)
                M = r.matrix_world
                got[f] = (M @ r.pose.bones["LeftHand"].head + M @ r.pose.bones["RightHand"].head) / 2 - off
        finally:
            bpy.data.scenes.remove(tmp)
    return [got[f] for f in frames]


def _synthetic_hands(frames, fps=30):
    period = 2.6 * fps
    out = []
    for f in frames:
        ph = 2 * math.pi * f / period
        out.append(NOMINAL_HANDS + Vector((0.0, -0.28 * math.cos(ph), 0.12 * math.sin(ph))))
    return out


def _rower(name, loc, facing, seed, parent):
    """A rower facing the stern: an animated "row" agent when agents are configured, else a posed person."""
    A = _agents()
    if A is not None:
        return A.person("row", loc, facing, seed=seed, parent=parent)
    p = _person(name, "lever", loc, facing, seed)
    p.parent = parent
    return p


def _grips(rower):
    """Where the rower's hands go over his loop (parent space): the oar's rest pose and its length."""
    col = getattr(rower, "instance_collection", None)
    hands = _hands(col, range(0, 150, 2)) if col is not None and _agents() is not None else None
    hands = hands or _synthetic_hands(range(0, 150, 2))
    return [rower.matrix_basis @ h for h in hands]


def _grip_mean(rower):
    g = _grips(rower)
    return sum(g, Vector()) / len(g)


# ---------------------------------------------------------------- hull (default base)
def hull(name, loc, heading, L=20.0, cargo=4, crew=5, sail=False, seed=0, white=True):
    """Lofted planked hull with upturned ends, a deck, limestone blocks as deck cargo, deck crew (from the
    `person` hook, if any). No mast: boat() rigs its own. heading: radians (0 = +X)."""
    rnd = random.Random(seed)
    root = link(bpy.data.objects.new(name, None))
    W, Dp = L * 0.16, L * 0.08
    bm = bmesh.new()
    n = 24
    secs = []
    for i in range(n + 1):
        u = i / n
        x = -L / 2 + L * u
        w = W * (math.sin(math.pi * u) ** 0.55) + 0.05
        sheer = Dp + 2.2 * (2 * u - 1) ** 6 * L * 0.05             # ends sweep upward
        keel = -Dp * (math.sin(math.pi * u) ** 0.8)
        prof = [(-w, sheer), (-w * 0.9, keel * 0.5), (0, keel), (w * 0.9, keel * 0.5), (w, sheer)]
        secs.append([bm.verts.new((x, y, z)) for y, z in prof])
    for i in range(n):
        for k in range(4):
            bm.faces.new((secs[i][k], secs[i][k + 1], secs[i + 1][k + 1], secs[i + 1][k]))
    me = bpy.data.meshes.new(name + "_hull")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(planks())
    h = link(bpy.data.objects.new(name + "_hull", me))
    h.parent = root
    bm = bmesh.new()
    add_box(bm, -L * 0.38, L * 0.38, -W * 0.85, W * 0.85, Dp - 0.12, Dp)
    me = bpy.data.meshes.new(name + "_deck")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(planks())
    deck = link(bpy.data.objects.new(name + "_deck", me))
    deck.parent = root
    stone = M_tura() if white else M_core()
    for i in range(cargo):                                         # limestone blocks on deck
        x = -L * 0.3 + i * (L * 0.6 / max(1, cargo - 1))
        b = block_obj(f"{name}_cargo{i}", x - 0.7, x + 0.7, -0.55, 0.55, Dp, Dp + 0.9, stone)
        b.parent = root
    if CONFIG["person"] is not None:
        for i in range(crew):                                      # crew on deck (poles, steering oars, overseer)
            x = rnd.uniform(-L * 0.42, L * 0.42)
            pp = CONFIG["person"](rnd.choice(("stand", "lever", "point")), (x, rnd.uniform(-W * 0.5, W * 0.5), Dp),
                                  rnd.uniform(0, 6.28), rnd.randrange(10 ** 6))
            pp.parent = root
    root.location = loc
    root.rotation_euler = (0, 0, heading)
    return root


# ---------------------------------------------------------------- hull shape and planking
def hull_sections(L, W, Dp):
    """Half-beam w(u) and sheer height z(u) at u in 0..1 (stern to bow), keel depth k(u): the boat's lines.
    The ends sweep up and narrow to posts, as on the Khufu boat."""
    def at(u):
        w = W * (math.sin(math.pi * u) ** 0.55) + 0.05
        z = Dp + 2.2 * (2 * u - 1) ** 6 * L * 0.05
        k = -Dp * (math.sin(math.pi * u) ** 0.8)
        return w, z, k
    return at


def hull_mesh(name, L, W, Dp, stations=40, girth=12):
    """A smooth lofted hull: a rounded bilge flaring out to the sheer (no slab sides), the sheer sweeping up
    to stem and stern posts, ends closed. UV map 'planking' in metres: U along the hull, V along the girth
    from the keel, so the planking material lays its strakes along the sheer (edge-joined, as Egyptian hulls
    were built), never as vertical fence boards."""
    at = hull_sections(L, W, Dp)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("planking")
    rows, vgirth = [], []
    for i in range(stations + 1):
        u = i / stations
        x = -L / 2 + L * u
        w, zs, k = at(u)
        ring, arc, prev = [], [], None
        for j in range(-girth, girth + 1):
            th = (j / girth) * math.pi / 2
            sn = math.sin(abs(th))
            y = math.copysign(w * sn ** 0.7 * (1.0 + 0.05 * sn), th)
            z = k + (zs - k) * (1.0 - math.cos(th))
            p = Vector((x, y, z))
            ring.append(bm.verts.new(p))
            arc.append(0.0 if prev is None else arc[-1] + (p - prev).length)
            prev = p
        mid = arc[girth]
        rows.append(ring)
        vgirth.append([a - mid for a in arc])
    for i in range(stations):
        for j in range(2 * girth):
            f = bm.faces.new((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))
            xs = (-L / 2 + L * i / stations, -L / 2 + L * (i + 1) / stations)
            for lp, (a, b) in zip(f.loops, ((0, j), (1, j), (1, j + 1), (0, j + 1))):
                lp[uv].uv = (xs[a], abs(vgirth[i + a][b]))
            f.smooth = True
    for ring in (rows[0], rows[-1]):                  # close the stem and stern posts
        f = bm.faces.new(ring if ring is rows[-1] else list(reversed(ring)))
        f.smooth = False
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bottom = min(bm.faces, key=lambda f: f.calc_center_median().z)
    if bottom.normal.z > 0:                           # outward: the keel faces look down
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def hull_planking(water_z=None):
    """Hull planking on the 'planking' UV map: strakes ~0.3 m wide running along the sheer, staggered butt
    joints, per-plank tone, wood grain along the planks, darker wet wood below the waterline."""
    m = bpy.data.materials.get("hull_strakes")
    if m is not None:
        return m
    m = bpy.data.materials.new("hull_strakes")
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links

    def mth(op, a, b=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                Lk.new(v, n.inputs[k])
        return n.outputs[0]
    bsdf = N["Principled BSDF"]
    uvn = N.new("ShaderNodeUVMap")
    uvn.uv_map = "planking"
    sep = N.new("ShaderNodeSeparateXYZ")
    Lk.new(uvn.outputs["UV"], sep.inputs[0])
    u, v = sep.outputs["X"], sep.outputs["Y"]
    sw = 0.30                                          # strake width (m)
    sv = mth("DIVIDE", v, sw)
    strake = mth("FLOOR", sv)
    fv = mth("FRACT", sv)
    wn = N.new("ShaderNodeTexWhiteNoise")              # one random per strake: tone and butt-joint offset
    wn.noise_dimensions = "1D"
    Lk.new(strake, wn.inputs["W"])
    rnd = wn.outputs["Value"]
    pl = 3.6                                           # plank length (m)
    pu = mth("ADD", mth("DIVIDE", u, pl), rnd)
    plank = mth("FLOOR", pu)
    fu = mth("FRACT", pu)
    wn2 = N.new("ShaderNodeTexWhiteNoise")
    wn2.noise_dimensions = "1D"
    Lk.new(mth("ADD", mth("MULTIPLY", plank, 7.13), strake), wn2.inputs["W"])
    tone = wn2.outputs["Value"]
    seam_v = mth("LESS_THAN", mth("MINIMUM", fv, mth("SUBTRACT", 1.0, fv)), 0.045)
    seam_u = mth("LESS_THAN", mth("MINIMUM", fu, mth("SUBTRACT", 1.0, fu)), 0.004)
    seam = mth("MAXIMUM", seam_v, seam_u)
    cmb = N.new("ShaderNodeCombineXYZ")                # grain: stretched along the plank
    Lk.new(mth("MULTIPLY", u, 0.7), cmb.inputs[0])
    Lk.new(mth("ADD", mth("MULTIPLY", v, 14.0), mth("MULTIPLY", tone, 40.0)), cmb.inputs[1])
    gr = N.new("ShaderNodeTexNoise")
    gr.inputs["Scale"].default_value = 1.0
    gr.inputs["Detail"].default_value = 8.0
    gr.inputs["Distortion"].default_value = 0.6
    Lk.new(cmb.outputs[0], gr.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = (0.20, 0.135, 0.08, 1)        # weathered acacia/cedar, sun-bleached
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.46, 0.33, 0.20, 1)
    Lk.new(mth("ADD", mth("MULTIPLY", gr.outputs["Fac"], 0.8), mth("MULTIPLY", tone, 0.35)), ramp.inputs["Fac"])
    col = ramp.outputs["Color"]
    if water_z is not None:                            # wet, darker wood below the waterline (+ a splash band)
        tc = N.new("ShaderNodeTexCoord")
        sz = N.new("ShaderNodeSeparateXYZ")
        Lk.new(tc.outputs["Object"], sz.inputs[0])
        wet = mth("LESS_THAN", sz.outputs["Z"], water_z + 0.18)
        dk = N.new("ShaderNodeMix")
        dk.data_type = "RGBA"
        dk.blend_type = "MULTIPLY"
        Lk.new(mth("MULTIPLY", wet, 0.6), dk.inputs[0])
        Lk.new(col, dk.inputs[6])
        dk.inputs[7].default_value = (0.45, 0.42, 0.38, 1)
        col = dk.outputs[2]
    sm = N.new("ShaderNodeMix")
    sm.data_type = "RGBA"
    Lk.new(mth("MULTIPLY", seam, 0.85), sm.inputs[0])
    Lk.new(col, sm.inputs[6])
    sm.inputs[7].default_value = (0.03, 0.02, 0.012, 1)
    Lk.new(sm.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.5
    bp.inputs["Distance"].default_value = 0.01
    Lk.new(mth("ADD", mth("MULTIPLY", seam, -1.0), mth("MULTIPLY", gr.outputs["Fac"], 0.15)), bp.inputs["Height"])
    Lk.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return m


# ---------------------------------------------------------------- the boat
def boat(name, loc, heading, L=20.0, cargo=4, crew=5, sail=True, seed=0, white=True, base=None, lines=True):
    """The full boat. `base` (else CONFIG boat_base, else hull()) builds hull, deck, cargo and deck crew with
    sail=False; this adds planking, rails, steering oars, rowers and oars, the rig and sail, the cabin, and
    the float's motion. lines=True replaces the base's <name>_hull mesh by the kit's lofted hull (hull_mesh:
    rounded, flaring, closed, strakes along the sheer); False keeps the base's own hull shape.
    Returns the root (its "wk_boat" property describes the hull for water and wakes)."""
    rnd = random.Random(seed + 101)
    base = base or CONFIG["boat_base"] or hull
    root = base(name, (0, 0, 0), 0.0, L=L, cargo=cargo, crew=max(1, crew // 2), sail=False, seed=seed, white=white)
    W, Dp = L * 0.16, L * 0.08
    fl = bpy.data.objects.new(f"{name}_float", None)              # bob, roll and pitch ride on this
    bpy.context.scene.collection.objects.link(fl)
    fl.empty_display_size = 0.5
    for ch in list(root.children):
        ch.parent = fl
    fl.parent = root
    A = _agents()
    if A is not None:                                             # the deck crew stands, talks, points: only the
        idle = [c for k in IDLE_KINDS for c in (A.free(k) if hasattr(A, "free") else A.LIB.get(k, []))]  # rowers at the oars row
        for ch in fl.children:
            col = getattr(ch, "instance_collection", None)
            if idle and col is not None and col.get("kind") in ("row", "push"):
                ch.instance_collection = idle[rnd.randrange(len(idle))]
    hull_o, deck = bpy.data.objects.get(f"{name}_hull"), bpy.data.objects.get(f"{name}_deck")
    if hull_o:
        if lines:
            hull_o.data = hull_mesh(f"{name}_hull", L, W, Dp)
            hull_o.data.materials.append(hull_planking(WATER_Z))
        else:
            hull_o.data.materials.clear()
            hull_o.data.materials.append(planks())
        for p in hull_o.data.polygons:
            p.use_smooth = True
        sol = hull_o.modifiers.new("planks", "SOLIDIFY")
        sol.thickness = 0.07
        sol.offset = -1.0                                 # the planks' thickness goes inboard: the lines stay true
        sol.use_rim = True
    if deck:
        deck.data.materials.clear()
        deck.data.materials.append(planks())

    def sheer(u):
        w = W * (math.sin(math.pi * u) ** 0.55) + 0.05
        z = Dp + 2.2 * (2 * u - 1) ** 6 * L * 0.05
        return w, z
    if lines and deck is not None and deck.type == "MESH" and deck.data.vertices:
        # the deck follows the hull's own plan (preview: a rectangular deck plate stuck out past the lofted
        # hull at both ends, a ledge with a black wedge under it): rebuilt inside the sheer, 8 cm inboard
        import bmesh as _bm
        zs = [v.co.z for v in deck.data.vertices]
        xs = [v.co.x for v in deck.data.vertices]
        z1, z0 = max(zs), min(zs)
        x0, x1 = min(xs), max(xs)
        bm = _bm.new()
        top, bot = [], []
        for i in range(17):
            x = x0 + (x1 - x0) * i / 16
            u = min(1.0, max(0.0, x / L + 0.5))
            w = max(0.05, sheer(u)[0] * 0.92 - 0.08)
            top.append((x, w))
        ring = top + [(x, -w) for x, w in reversed(top)]
        vt = [bm.verts.new((x, y, z1)) for x, y in ring]
        vb = [bm.verts.new((x, y, z0)) for x, y in ring]
        bm.faces.new(vt)
        bm.faces.new(list(reversed(vb)))
        for k in range(len(ring)):
            j = (k + 1) % len(ring)
            bm.faces.new((vb[k], vb[j], vt[j], vt[k]))
        mats = list(deck.data.materials)
        bm.to_mesh(deck.data)
        bm.free()
        if not deck.data.materials:
            for m in mats:
                deck.data.materials.append(m)
    wood = rough_wood()
    for s in (-1, 1):                                        # gunwale rails
        pts = []
        for i in range(17):
            u = 0.04 + 0.92 * i / 16
            w, z = sheer(u)
            pts.append((-L / 2 + L * u, s * w, z + 0.05))
        r = rope(f"{name}_rail{s}", pts, radius=0.05)
        r.data.materials.clear()
        r.data.materials.append(wood)
        r.parent = fl
    # steering oars on each quarter (one a side on small boats, two on big ones), swaying as the helmsman steers
    n_steer = 1 if L < 20 else 2
    for s in (-1, 1):
        for k in range(n_steer):
            u = 0.10 + 0.045 * k
            w, z = sheer(u)
            th = Vector((-L / 2 + L * u, s * w * 0.95, z + 0.25))
            d = Vector((-0.80, s * 0.32, -0.62)).normalized()
            out = (th.z - (WATER_Z - 0.6)) / -d.z + 0.6
            me = _oar_mesh(f"steer_oar_{out:.1f}", out, blade=1.9, bw=0.42, r=0.07, back=1.8)   # pivot: the thole
            so = bpy.data.objects.new(f"{name}_steer{s}{k}", me)
            bpy.context.scene.collection.objects.link(so)
            so.parent = fl
            so.location = th
            so.rotation_mode = "XYZ"
            e = d.to_track_quat("X", "Z").to_euler("XYZ")
            so.rotation_euler = e
            so["wk_steer"] = 1
            ph = rnd.uniform(0, 500)
            _noise(so, "rotation_euler", 2, 0.12, 140.0, ph, base=e.z)                 # yaw about the thole
            _noise(so, "rotation_euler", 0, 0.10, 90.0, ph + 31, base=e.x)             # blade twist
    # rowing stations: a rower standing on deck facing the stern, an oar from his hands through a rope thole
    # as many stations as the hull holds with rowers never touching each other or the next oar (agents.crew_spacing
    # of the rowing role, sideways = along the hull), at most one per 4.5 m as before
    try:
        from worldkit import agents as _AG
        pitch = max(4.5 * 0.42, _AG.crew_spacing("row", axis="side") + 0.35) if "row" in _AG.LIB else 1.9
    except Exception:                                        # noqa: BLE001  (no agent library: the old pitch)
        pitch = 1.9
    n_oars = max(2, min(int(L / 4.5), int(L * 0.42 / pitch) + 1))
    xm = L * 0.12                                            # bipod mast step
    for i in range(n_oars):
        u = 0.36 + 0.42 * i / max(1, n_oars - 1)
        x = -L / 2 + L * u
        if sail and abs(x - xm) < 0.9:                       # keep the oar looms clear of the mast legs
            x = xm + (0.9 if x >= xm else -0.9)
            u = 0.5 + x / L
        w, z = sheer(u)
        inboard = max(0.9, min(1.6, w - 0.85))
        for s in (-1, 1):
            thole = Vector((x, s * w, z + 0.12))
            facing = math.pi / 2                             # 0 = +Y: facing -X, the stern
            rw = _rower(f"{name}_rower{i}{s}", (x, s * (w - inboard), Dp), facing, seed * 31 + i * 2 + (s > 0), fl)
            # stand him so his mean grip falls level with the thole, `inboard` metres in from the gunwale
            g = _grip_mean(rw)
            rw.location += Vector((thole.x - g.x, s * (w - inboard) - g.y, 0.0))
            grips = _grips(rw)
            grip = sum(grips, Vector()) / len(grips)
            d = thole - grip
            d_in = max((thole - g).length for g in grips) + 0.1
            d.normalize()
            # length: at the deepest point of the drive the whole blade is under; at the reach, when the hands
            # drop, the blade rises toward the surface (hands high = blade deep: the rower's own kinematics)
            steep = max(0.25, max(-(thole - g).normalized().z for g in grips))
            out = min(4.5, (thole.z - (WATER_Z - 0.5)) / steep)
            me = _oar_mesh(f"oar_{d_in + out:.1f}", d_in + out)
            oar = bpy.data.objects.new(f"{name}_oar{i}{s}", me)
            bpy.context.scene.collection.objects.link(oar)
            oar.parent = fl
            oar.rotation_mode = "QUATERNION"
            oar.location = grip
            oar.rotation_quaternion = d.to_track_quat("X", "Z")
            stow = Vector((x - 0.4, s * (w - 0.42 - 0.1 * (i % 2)), Dp + 0.12))
            oar["wk_oar"] = dict(thole=list(thole), rower=rw.name, stow=list(stow))
    if sail:
        _rig(name, fl, L, W, Dp, xm, sheer, wood, rnd)
    if L >= 18:                                              # deck cabin: wooden frame, reed-mat walls and roof
        x0, x1 = -L * 0.34, -L * 0.20
        bm = bmesh.new()
        add_box(bm, x0, x1, -W * 0.45, W * 0.45, Dp, Dp + 1.55)
        add_box(bm, x0 - 0.25, x1 + 0.25, -W * 0.5, W * 0.5, Dp + 1.55, Dp + 1.68)     # roof mat, overhanging
        me = bpy.data.meshes.new(f"{name}_cabin")
        bm.to_mesh(me)
        bm.free()
        cab = bpy.data.objects.new(f"{name}_cabin", me)
        bpy.context.scene.collection.objects.link(cab)
        try:                                                 # scanned reed mats (Poly Haven), else the procedural one
            me.materials.append(M_reed())
        except Exception as e:
            print(f"[boats] reed scan unavailable ({type(e).__name__}): procedural reed mat", flush=True)
            me.materials.append(reed_mat())
        cab.parent = fl
        for cx in (x0, x1):
            for cy in (-W * 0.47, W * 0.47):
                cyl(f"{name}_post", (cx, cy, Dp), (cx, cy, Dp + 1.7), 0.05, wood, fl, 6)
    # the hull rides the water: heave, roll and pitch (noise, a different phase on every boat)
    ph = rnd.uniform(0, 1000)
    _noise(fl, "location", 2, 0.07 * min(1.0, 18.0 / L), 75.0, ph)
    _noise(fl, "rotation_euler", 0, 0.035 * min(1.0, 18.0 / L), 105.0, ph + 17)
    _noise(fl, "rotation_euler", 1, 0.014, 140.0, ph + 41)
    root["wk_boat"] = dict(L=L, W=W, Dp=Dp, water=WATER_Z, beam=2 * W + 0.1)
    root.location = loc
    root.rotation_euler = (0, 0, heading)
    return root


def _rig(name, fl, L, W, Dp, xm, sheer, wood, rnd):
    """Bipod mast with rungs, top yard and bottom boom, a tall narrow sail that breathes, standing and
    running rigging (forestay, backstays, a fan of lifts under the boom, braces and sheets)."""
    um = 0.5 + xm / L
    wm = sheer(um)[0]
    Hm = L * 0.55
    apex = Vector((xm, 0.0, Dp + Hm))
    feet = [Vector((xm - 0.25, s * wm * 0.78, Dp)) for s in (-1, 1)]
    for k, f in enumerate(feet):
        cyl(f"{name}_mastleg{k}", f, apex, 0.11, wood, fl, 10)
    for t in (0.22, 0.42, 0.62):                                  # rungs between the legs
        a, b = feet[0].lerp(apex, t), feet[1].lerp(apex, t)
        cyl(f"{name}_rung", a, b, 0.045, wood, fl, 6)
    zt, zb = Dp + Hm - 0.45, Dp + 1.9
    Hs = zt - zb
    Ws = min(0.5 * Hs, 1.8 * wm) * rnd.uniform(0.88, 1.0)
    # the yard is braced round to the wind: every boat its own angle, never a sail square to the camera
    brace = rnd.uniform(0.15, 0.5) * rnd.choice((-1, 1))
    piv = bpy.data.objects.new(f"{name}_brace", None)
    bpy.context.scene.collection.objects.link(piv)
    piv.parent = fl
    piv.location = (xm, 0.0, 0.0)
    piv.rotation_euler = (0.0, 0.0, brace)
    Rb = Matrix.Translation((xm, 0.0, 0.0)) @ Matrix.Rotation(brace, 4, "Z") @ Matrix.Translation((-xm, 0.0, 0.0))

    def R(p):                                                     # a point on the braced yard, in boat space
        return tuple(Rb @ Vector(p))
    xs = 0.30                                                     # (pivot space: x from the mast step)
    cyl(f"{name}_yard", (xs, -Ws / 2 - 0.35, zt), (xs, Ws / 2 + 0.35, zt), 0.085, wood, piv, 8)
    cyl(f"{name}_boom", (xs, -Ws / 2 - 0.35, zb), (xs, Ws / 2 + 0.35, zb), 0.085, wood, piv, 8)
    # the sail: a grid between yard and boom, billowing forward (+X); breathing = two shape keys
    nu, nv = 10, 16
    bm = bmesh.new()
    vs = []
    for j in range(nv + 1):
        row = []
        for i in range(nu + 1):
            row.append(bm.verts.new((xs + 0.08, -Ws / 2 + Ws * i / nu, zb + Hs * j / nv)))
        vs.append(row)
    for j in range(nv):
        for i in range(nu):
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    me = bpy.data.meshes.new(f"{name}_sail")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(linen())
    for p in me.polygons:
        p.use_smooth = True
    sl = bpy.data.objects.new(f"{name}_sail", me)
    bpy.context.scene.collection.objects.link(sl)
    sl.parent = piv

    def belly(co):
        u = (co.y + Ws / 2) / Ws
        v = (co.z - zb) / Hs
        return (1 - 0.75 * (2 * u - 1) ** 2) * max(0.0, math.sin(math.pi * v)) ** 0.7, u, v
    basis = sl.shape_key_add(name="Basis")
    for kv in basis.data:
        bl, u, v = belly(kv.co)
        kv.co.x += 0.06 * Ws * bl
    full = sl.shape_key_add(name="full", from_mix=False)
    for kv in full.data:
        bl, u, v = belly(kv.co)
        kv.co.x += 0.16 * Ws * bl
        kv.co.z -= 0.03 * Hs * bl * (1 - v)                    # the belly pulls the cloth in a little
    fu = sl.shape_key_add(name="flutter", from_mix=False)
    for kv in fu.data:
        bl, u, v = belly(kv.co)
        edge = (2 * u - 1) ** 2
        kv.co.x += 0.05 * Ws * math.sin(2 * math.pi * (1.6 * v + 0.8 * u)) * (0.3 + edge) * math.sin(math.pi * v)
    for kb in (full, fu):
        kb.slider_min = -1.0
    for v, kv in zip(me.vertices, basis.data):
        v.co = kv.co
    ph = rnd.uniform(0, 1000)
    full.value = 0.75
    key = me.shape_keys
    full.keyframe_insert("value", frame=0)
    fu.keyframe_insert("value", frame=0)
    for kb, (strength, scale) in ((full, (0.9, 55.0)), (fu, (1.4, 7.0))):
        fc = next(c for c in key.animation_data.action.fcurves if c.data_path == f'key_blocks["{kb.name}"].value')
        m = fc.modifiers.new("NOISE")
        m.strength, m.scale, m.phase, m.depth = strength, scale, ph + len(kb.name), 1
    # rigging
    lines = []
    lines.append([tuple(apex), (L * 0.47, 0.0, sheer(0.97)[1] + 0.1)])                     # forestay
    xw = xm + xs                                                  # yard and boom points in boat space: R(...)
    for s in (-1, 1):
        w, z = sheer(0.16)
        lines.append([tuple(apex), (-L * 0.34, s * w * 0.85, z + 0.1)])                     # backstays
        lines.append([R((xw, s * (Ws / 2 + 0.3), zt)), (-L * 0.36, s * w * 0.7, z + 0.4)])  # braces
        w2, z2 = sheer(0.38)
        lines.append([R((xw, s * (Ws / 2 + 0.3), zb)), (-L * 0.12, s * w2 * 0.85, z2 + 0.3)])   # sheets
    for k in range(6):                                                                      # lifts
        y = -Ws / 2 - 0.2 + (Ws + 0.4) * k / 5
        lines.append([tuple(apex + Vector((0.05, 0, -0.1))), R((xw, y, zb + 0.05))])
    lines.append([tuple(apex + Vector((0.05, 0, -0.05))), R((xw, 0.0, zt + 0.05))])        # halyard
    for k, pts in enumerate(lines):
        r = rope(f"{name}_rig{k}", pts, radius=0.016)
        r.parent = fl


def _oar_keys(oar, frames, locs, quats):
    """Key an oar on every frame of the shot (its grip follows the rower's hands frame by frame)."""
    oar.animation_data_clear()
    oar.keyframe_insert("location", frame=frames[0])
    oar.keyframe_insert("rotation_quaternion", frame=frames[0])
    act = oar.animation_data.action
    for path, n, vals in (("location", 3, locs), ("rotation_quaternion", 4, quats)):
        for k in range(n):
            fc = next(c for c in act.fcurves if c.data_path == path and c.array_index == k)
            fc.keyframe_points.add(len(frames) - 1)
            co = []
            for f, v in zip(frames, vals):
                co += [f, v[k]]
            fc.keyframe_points.foreach_set("co", co)
            fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))       # LINEAR
            fc.update()


def bring_to_life(root, moving, frame_start, frame_end):
    """Rowing when the boat travels, oars shipped and the crew idle when it does not (call once the shot's
    animation is known). Returns the number of oars keyed."""
    A = _agents()
    fps = bpy.context.scene.render.fps
    n = 0
    for oar in [o for o in root.children_recursive if o.get("wk_oar")]:
        info = oar["wk_oar"]
        rower = bpy.data.objects.get(info["rower"])
        thole = Vector(info["thole"])
        if not moving:
            oar.animation_data_clear()
            oar.location = Vector(info["stow"])
            oar.rotation_quaternion = Vector((1.0, 0.0, 0.03)).normalized().to_track_quat("X", "Z")
            col = getattr(rower, "instance_collection", None) if rower else None
            if A is not None and col is not None and col.get("kind") == "row":
                idle = [c for k in IDLE_KINDS for c in (A.free(k) if hasattr(A, "free") else A.LIB.get(k, []))]
                rower.instance_collection = random.Random(rower.name).choice(idle)
            continue
        frames = list(range(frame_start - 2, frame_end + 3))
        col = getattr(rower, "instance_collection", None) if rower else None
        hands = _hands(col, frames) if A is not None and col is not None else None
        ROW_STATS["hands" if hands else "synthetic"] += 1
        hands = hands or _synthetic_hands(frames, fps)
        M = rower.matrix_basis if rower else Matrix.Identity(4)
        zm = sum(h.z for h in hands) / len(hands)
        locs, quats, prev = [], [], None
        for h in hands:
            # the handle follows the hands, its rise and fall a little exaggerated (x1.6, <= ~0.1 m off the
            # hands) so the blade clearly lifts at the reach and digs in on the drive
            g = M @ Vector((h.x, h.y, zm + LIFT * (h.z - zm)))
            q = (thole - g).normalized().to_track_quat("X", "Z")
            if prev is not None and prev.dot(q) < 0:
                q.negate()
            prev = q
            locs.append(g)
            quats.append(q)
        _oar_keys(oar, frames, locs, quats)
        n += 1
    return n
