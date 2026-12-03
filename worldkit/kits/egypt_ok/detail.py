"""Close-up surface detail for cut and laid stone, haul ramps and quarries: procedural shader detail (bump far,
true displacement where the mesh is dense) plus the small builders that give it dense geometry near the camera.
Everything is generic: no place, project or shot in here.

    from worldkit.kits.egypt_ok import detail as DT
    m = DT.casing()                                       # polished white casing: offset courses, hairline joints
    DT.refine_near(obj, (x0, x1, y0, y1, z0, z1), 0.02)  # dense mesh only where the camera comes close
    DT.ramp_surface(axis="Y", half_width=9.0)             # tafla: sleeper impressions, runner ruts, wet patches
    DT.quarry_face()  /  DT.quarry_overlay(terrain_mat)   # pick marks, channel cuts, tone bands, spalls
    DT.cut_face("wall", (x0, y0), (x1, y1), z0, z1)       # a dense quarry wall panel near the camera
    DT.debris("chips", area, n=800, z_at=f)               # limestone chips and spalls (instanced)
    DT.ramp_traffic("traffic", path, n=6, z_at=f)         # sledges with crews along a ramp or a road
    stone.chiselled(M_tura()) / stone.hero_block(...)     # a block that holds up at 4K (stone.py)

GPU rules (worldkit.gpu.freeze_for_gpu): no adaptive subdivision; every material here uses Cycles displacement
"BOTH", which moves vertices only where the mesh is dense (refine_near, cut_face, the hero block) and is a plain
bump on coarse meshes. Heights are 0..1 with 1 = the untouched surface; the stone materials displace inward
only (midlevel 1), so a decal laid a few mm off a face is never pierced.
Node groups (shared, reusable on their own): wk_chisel_marks, wk_masonry_courses.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

from ._base import CONFIG, VSETS, link, log, pbr
from .proplib import _variant_collection, instancer


# ================================================================== node helpers
class G:
    """Tiny shader-node builder over a node tree (a material's or a group's)."""

    def __init__(self, nt):
        self.nt, self.N, self.L = nt, nt.nodes, nt.links

    def _in(self, node, key, v):
        if v is None:
            return
        sock = node.inputs[key]
        if isinstance(v, (int, float, tuple)):
            sock.default_value = v
        else:
            self.L.new(v, sock)

    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            self._in(n, i, v)
        return n.outputs[0]

    def v(self, op, a, b=None, scale=None):
        n = self.N.new("ShaderNodeVectorMath")
        n.operation = op
        self._in(n, 0, a)
        self._in(n, 1, b)
        if scale is not None:
            self._in(n, "Scale", scale)
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs["Vector"]

    def sep(self, vec):
        n = self.N.new("ShaderNodeSeparateXYZ")
        self.L.new(vec, n.inputs[0])
        return n.outputs

    def comb(self, x=0.0, y=0.0, z=0.0):
        n = self.N.new("ShaderNodeCombineXYZ")
        for k, v in zip("XYZ", (x, y, z)):
            self._in(n, k, v)
        return n.outputs[0]

    def noise(self, vec, scale, detail=2.0, rough=0.5, dims="3D", w=None):
        n = self.N.new("ShaderNodeTexNoise")
        n.noise_dimensions = dims
        self._in(n, "Scale", scale)
        self._in(n, "Detail", detail)
        self._in(n, "Roughness", rough)
        if dims == "1D":
            self._in(n, "W", w if w is not None else vec)
        else:
            self._in(n, "Vector", vec)
            if w is not None:
                self._in(n, "W", w)
        return n.outputs

    def voronoi(self, vec, scale, feature="F1", rand=1.0):
        n = self.N.new("ShaderNodeTexVoronoi")
        n.feature = feature
        self._in(n, "Vector", vec)
        self._in(n, "Scale", scale)
        self._in(n, "Randomness", rand)
        return n.outputs

    def white(self, vec=None, dims="3D", w=None):
        n = self.N.new("ShaderNodeTexWhiteNoise")
        n.noise_dimensions = dims
        if dims == "1D":
            self._in(n, "W", w)
        else:
            self._in(n, "Vector", vec)
        return n.outputs

    def rng(self, x, a, b, lo=0.0, hi=1.0, smooth=False):
        n = self.N.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        n.clamp = True
        for k, v in (("Value", x), ("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
            self._in(n, k, v)
        return n.outputs["Result"]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.N.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = blend
        self._in(n, "Factor", fac)
        self._in(n, 6, a if not isinstance(a, tuple) or len(a) == 4 else (*a, 1.0))
        self._in(n, 7, b if not isinstance(b, tuple) or len(b) == 4 else (*b, 1.0))
        return n.outputs[2]

    def mixf(self, fac, a, b):
        n = self.N.new("ShaderNodeMix")
        n.data_type = "FLOAT"
        self._in(n, "Factor", fac)
        self._in(n, 2, a)
        self._in(n, 3, b)
        return n.outputs[0]

    def group(self, ng, **inputs):
        n = self.N.new("ShaderNodeGroup")
        n.node_tree = ng
        for k, v in inputs.items():
            self._in(n, k, v)
        return n.outputs


def _new_group(name, ins, outs):
    """A shader node group with float/vector sockets: ins/outs = [(name, type, default)]."""
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for nm, typ, dv in ins:
        s = ng.interface.new_socket(nm, in_out="INPUT", socket_type=typ)
        if dv is not None:
            s.default_value = dv
    for nm, typ, _ in outs:
        ng.interface.new_socket(nm, in_out="OUTPUT", socket_type=typ)
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    return ng, gi.outputs, go.inputs


F, V, C = "NodeSocketFloat", "NodeSocketVector", "NodeSocketColor"


def fract_tri(g, x):
    """|fract(x) - 0.5| * 2: 1 on the integers, 0 half way."""
    return g.m("MULTIPLY", g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", x), 0.5)), 2.0)


# ================================================================== reusable node groups
def chisel_group():
    """wk_chisel_marks(Vector m, Patch m, Pitch m, Pits 0..1, Seed) -> Height (1 = surface), Groove (0..1).
    Patches of short parallel tool strokes (copper chisel), each patch its own direction, plus pounder pits."""
    ng = bpy.data.node_groups.get("wk_chisel_marks")
    if ng:
        return ng
    ng, I, O = _new_group("wk_chisel_marks", [("Vector", V, None), ("Patch", F, 0.09), ("Pitch", F, 0.022),
                                               ("Pits", F, 0.5), ("Seed", F, 0.0)],
                          [("Height", F, None), ("Groove", F, None)])
    g = G(ng)
    p = g.v("ADD", I["Vector"], g.v("SCALE", (17.3, 9.1, 5.7), scale=I["Seed"]))
    vor = g.voronoi(g.v("DIVIDE", p, g.comb(I["Patch"], I["Patch"], I["Patch"])), 1.0)
    d = g.v("NORMALIZE", g.v("SUBTRACT", vor["Color"], (0.5, 0.5, 0.5)))
    warp = g.noise(p, 25.0, 2.0)["Fac"]
    phase = g.m("ADD", g.m("DIVIDE", g.v("DOT_PRODUCT", p, d), I["Pitch"]), g.m("MULTIPLY", warp, 0.8))
    groove = g.rng(fract_tri(g, phase), 0.55, 0.95, smooth=True)
    stroke = g.rng(g.noise(p, g.m("DIVIDE", 0.45, I["Pitch"]), 1.0)["Fac"], 0.42, 0.55, smooth=True)   # short strokes
    patch = g.rng(vor["Distance"], 0.62, 0.25, smooth=True)                                         # strike sets
    gr = g.m("MULTIPLY", g.m("MULTIPLY", groove, stroke), patch)
    pit = g.rng(g.voronoi(p, 140.0)["Distance"], 0.32, 0.05, smooth=True)
    pit = g.m("MULTIPLY", g.m("MULTIPLY", pit, g.rng(g.noise(p, 9.0, 1.0)["Fac"], 0.5, 0.62)), I["Pits"])
    g.L.new(g.m("SUBTRACT", 1.0, g.m("ADD", g.m("MULTIPLY", gr, 0.85), g.m("MULTIPLY", pit, 0.6)), clamp=True), O["Height"])
    g.L.new(g.m("ADD", gr, pit, clamp=True), O["Groove"])
    return ng


def masonry_group():
    """wk_masonry_courses(U m, V m, Course m, Length m, Irregular 0..0.4, Seed) -> ID (colour, random per block),
    Edge (m to the nearest joint), Row (random per course). Courses of varying height, each offset at random
    (no two courses share their vertical joints), block lengths varying along the course."""
    ng = bpy.data.node_groups.get("wk_masonry_courses")
    if ng:
        return ng
    ng, I, O = _new_group("wk_masonry_courses", [("U", F, 0.0), ("V", F, 0.0), ("Course", F, 1.1), ("Length", F, 1.8),
                                                  ("Irregular", F, 0.25), ("Seed", F, 0.0)],
                          [("ID", C, None), ("Edge", F, None), ("Row", F, None)])
    g = G(ng)
    vq = g.m("DIVIDE", I["V"], I["Course"])
    wob = g.m("MULTIPLY", g.m("SUBTRACT", g.noise(None, 1.0, 0.0, dims="1D", w=g.m("ADD", g.m("MULTIPLY", vq, 0.6), I["Seed"]))["Fac"], 0.5),
              g.m("MULTIPLY", I["Irregular"], 2.0))
    vq = g.m("ADD", vq, wob)
    row = g.m("FLOOR", vq)
    fv = g.m("SUBTRACT", vq, row)
    rr = g.white(dims="1D", w=g.m("ADD", row, g.m("MULTIPLY", I["Seed"], 13.1)))["Value"]
    uq = g.m("ADD", g.m("DIVIDE", I["U"], I["Length"]), g.m("MULTIPLY", rr, 7.0))
    uwob = g.noise(None, 1.0, 0.0, dims="1D", w=g.m("ADD", g.m("MULTIPLY", uq, 0.7), g.m("MULTIPLY", row, 3.1)))["Fac"]
    uq = g.m("ADD", uq, g.m("MULTIPLY", g.m("SUBTRACT", uwob, 0.5), g.m("MULTIPLY", I["Irregular"], 2.0)))
    col = g.m("FLOOR", uq)
    fu = g.m("SUBTRACT", uq, col)
    eu = g.m("MULTIPLY", g.m("MINIMUM", fu, g.m("SUBTRACT", 1.0, fu)), I["Length"])
    ev = g.m("MULTIPLY", g.m("MINIMUM", fv, g.m("SUBTRACT", 1.0, fv)), I["Course"])
    g.L.new(g.white(g.comb(col, row, I["Seed"]))["Color"], O["ID"])
    g.L.new(g.m("MINIMUM", eu, ev), O["Edge"])
    g.L.new(rr, O["Row"])
    return ng


# ================================================================== material plumbing
def _bsdf(m):
    return m.node_tree.nodes["Principled BSDF"]


def _out(m):
    return next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL")


def _linked(sock):
    return sock.links[0].from_socket if sock.links else None


def _base_col(b):
    """The BSDF's base colour source (a link, or its plain colour when a project's pbr() hook left it unlinked)."""
    return _linked(b.inputs["Base Color"]) or tuple(b.inputs["Base Color"].default_value)


def _displace(m, g, height, scale, midlevel=1.0):
    """Height (1 = surface) -> material displacement, 'BOTH' (vertices where dense, bump elsewhere)."""
    d = g.N.new("ShaderNodeDisplacement")
    d.space = "OBJECT"
    d.inputs["Midlevel"].default_value = midlevel
    d.inputs["Scale"].default_value = scale
    g.L.new(height, d.inputs["Height"])
    out = _out(m).inputs["Displacement"]
    old = _linked(out)
    g.L.new(g.v("ADD", old, d.outputs[0]) if old is not None else d.outputs[0], out)   # keep a material's own relief
    for obj in (m, getattr(m, "cycles", None)):                     # 4.1+: Material.displacement_method
        if obj is not None and hasattr(obj, "displacement_method"):
            obj.displacement_method = "BOTH"
    return d


def _face_uv(g, pos, nrm):
    """(u, v) on a wall-like face: u runs horizontally along the face, v = height (object space)."""
    p, n = g.sep(pos), g.sep(nrm)
    ew = g.m("GREATER_THAN", g.m("ABSOLUTE", n["X"]), g.m("ABSOLUTE", n["Y"]))
    u = g.m("ADD", g.m("MULTIPLY", p["Y"], ew), g.m("MULTIPLY", p["X"], g.m("SUBTRACT", 1.0, ew)))
    return u, p["Z"], n


def _shade_from(g, m, value, lo, hi):
    """Feed the kit's 'shade' attribute (texture window + tone, see _base.pbr_default) from `value` instead."""
    mr = g.rng(value, 0.0, 1.0, lo, hi)
    for n in [n for n in m.node_tree.nodes if n.type == "ATTRIBUTE" and n.attribute_name == "shade"]:
        for lk in list(n.outputs["Fac"].links):
            g.L.new(mr, lk.to_socket)
        m.node_tree.nodes.remove(n)


def _tilt_normal(g, bsdf, rand_col, amount):
    """Each block a hair out of plane: the sun glints block by block on a polished face."""
    base = _linked(bsdf.inputs["Normal"]) or g.N.new("ShaderNodeNewGeometry").outputs["Normal"]
    off = g.v("SCALE", g.v("SUBTRACT", rand_col, (0.5, 0.5, 0.5)), scale=amount)
    g.L.new(g.v("NORMALIZE", g.v("ADD", base, off)), bsdf.inputs["Normal"])


# ================================================================== 1. polished casing
def casing(name="casing_hq", tex="rock_boulder_dry", tile=5.0, tint=(1.0, 0.96, 0.88), bright=1.35, course=1.15,
           length=1.8, irregular=0.25, joint=0.0015, wear=0.012, tone=0.05, polish=(0.14, 0.32), tilt=0.012,
           dust=(0.66, 0.60, 0.50), disp=0.004, seed=0.0, flat=0.55, joint_shadow=0.012, shadow=0.16, obj_tone=0.05,
           read_px=0.0011, course_tone=0.03):
    """Polished fine limestone casing laid in courses: offset courses of varying height, hairline joints with
    faint dust, per-block tone, polish and a hair of tilt (glints block by block), worn arrises. Courses are
    horizontal in object space; blocks run along each face (any slope). disp: inward displacement (m) of joints
    and arrises where the mesh is dense (see refine_near). Returns the existing material when there is one.
    Read at every distance (no texture pop, no tiling): `flat` of the scan's contrast is removed (a polished fine
    limestone, not terrazzo), a faint `joint_shadow` m band darkens each joint by `shadow` so courses read from
    afar as from near, and each object gets its own tone (+-obj_tone: neighbouring monuments separate).
    Seen from afar the band widens with the view distance to about one pixel (`read_px`: radians per pixel, 1080
    px across a ~30 mm lens), like a texture's level of detail, and each course gets its own tone (+-course_tone):
    at 50-100 m a pixel covers 6-13 cm, a fixed 1.2 cm joint vanished and a sunlit face read as one flat white
    plane (2026-12-03 preview, shot H)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = pbr(name, tex, tile, tint=tint, tint_mix=0.35, bright=bright, rough_add=-0.3)
    g = G(m.node_tree)
    b = _bsdf(m)
    tc = g.N.new("ShaderNodeTexCoord")
    u, v, _ = _face_uv(g, tc.outputs["Object"], tc.outputs["Normal"])
    ms = g.group(masonry_group(), U=u, V=v, Course=course, Length=length, Irregular=irregular, Seed=seed)
    idc, edge = ms["ID"], ms["Edge"]
    idr = g.sep(idc)
    _shade_from(g, m, idr["X"], 0.97, 1.03)                         # each block its own window of the scan
    fine = g.noise(tc.outputs["Object"], 30.0, 3.0)["Fac"]
    jl = g.rng(edge, joint * 0.5, joint * 1.5, 1.0, 0.0)              # the hairline
    wz = g.m("MULTIPLY", g.rng(edge, 0.0, wear, 1.0, 0.0, smooth=True), g.rng(fine, 0.42, 0.6))   # chipped arris
    col = _base_col(b)
    col = g.mix(flat, col, (*tint, 1.0))                                                         # polished: no speckle
    oi = g.N.new("ShaderNodeObjectInfo")
    col = g.mix(1.0, col, g.comb(*(g.rng(oi.outputs["Random"], 0.0, 1.0, 1 - obj_tone, 1 + obj_tone),) * 3), "MULTIPLY")
    col = g.mix(1.0, col, g.comb(*(g.rng(idr["Y"], 0.0, 1.0, 1 - tone, 1 + tone),) * 3), "MULTIPLY")
    col = g.mix(g.m("MULTIPLY", idr["Z"], 0.35), col, (1.0, 0.94, 0.84), "MULTIPLY")              # warm/cool stones
    camd = g.N.new("ShaderNodeCameraData")
    band = g.m("MAXIMUM", joint_shadow, g.m("MULTIPLY", camd.outputs["View Distance"], read_px))   # >= ~1 px wide
    js = g.rng(edge, g.m("MULTIPLY", band, 0.3), band, shadow, 0.0, smooth=True)                  # joints read far
    if course_tone:
        col = g.mix(1.0, col, g.comb(*(g.rng(ms["Row"], 0.0, 1.0, 1 - course_tone, 1 + course_tone),) * 3),
                    "MULTIPLY")                                                                   # courses read far
    col = g.mix(js, col, (0.55, 0.50, 0.44, 1.0), "MULTIPLY")
    col = g.mix(g.m("ADD", g.m("MULTIPLY", jl, 0.85), g.m("MULTIPLY", wz, 0.3), clamp=True), col, (*dust, 1.0))
    g.L.new(col, b.inputs["Base Color"])
    img_r = _linked(b.inputs["Roughness"])
    r = g.rng(idr["Z"], 0.0, 1.0, polish[0], polish[1])
    r = g.m("ADD", r, g.m("MULTIPLY", g.m("SUBTRACT", g.noise(tc.outputs["Object"], 2.5, 2.0)["Fac"], 0.5), 0.12))  # polish streaks
    if img_r is not None:
        r = g.m("ADD", r, g.m("MULTIPLY", g.m("SUBTRACT", img_r, 0.5), 0.15))
    r = g.m("ADD", r, g.m("ADD", g.m("MULTIPLY", wz, 0.3), g.m("MULTIPLY", jl, 0.5)), clamp=True)
    g.L.new(r, b.inputs["Roughness"])
    _tilt_normal(g, b, idc, tilt)
    arr = g.rng(edge, 0.0, wear * 1.5, 0.0, 1.0, smooth=True)
    h = g.m("MULTIPLY", arr, g.m("ADD", 0.8, g.m("MULTIPLY", idr["X"], 0.2)))                    # blocks set unevenly
    _displace(m, g, g.m("SUBTRACT", h, g.m("MULTIPLY", wz, 0.15), clamp=True), disp)
    m["wk_detail"] = "casing"
    return m


def refine_near(obj, box, spacing=0.02, max_faces=600_000):
    """Dense mesh inside the world box (x0, x1, y0, y1, z0, z1) only (the rest stays coarse), so the material's
    displacement moves real vertices where the camera comes close. One-off, at build time (no modifier).
    The spacing grows if the region would exceed max_faces. Returns the number of faces added."""
    me = obj.data
    inv = obj.matrix_world.inverted()
    cs = [inv @ Vector((x, y, z)) for x in box[:2] for y in box[2:4] for z in box[4:]]
    lo = Vector([min(c[i] for c in cs) for i in range(3)])
    hi = Vector([max(c[i] for c in cs) for i in range(3)])
    bm = bmesh.new()
    bm.from_mesh(me)
    n0 = len(bm.faces)
    for ax in range(3):
        for c in (lo[ax], hi[ax]):
            no, co = Vector((0, 0, 0)), Vector((0, 0, 0))
            no[ax], co[ax] = 1.0, c
            bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=co, plane_no=no, dist=1e-5)

    def inside(f):
        c = f.calc_center_median()
        return all(lo[i] - 1e-4 <= c[i] <= hi[i] + 1e-4 for i in range(3))
    area = sum(f.calc_area() for f in bm.faces if inside(f))
    if area / spacing ** 2 > max_faces:
        spacing = math.sqrt(area / max_faces)
        log(f"refine_near {obj.name}: spacing raised to {spacing * 100:.1f} cm (max_faces)")
    for _ in range(16):
        edges = {e for f in bm.faces if inside(f) for e in f.edges if e.calc_length() > spacing * 1.4}
        if not edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=list(edges), cuts=1, use_grid_fill=True)
    added = len(bm.faces) - n0
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj["refined"] = spacing
    log(f"refine_near {obj.name}: +{added} faces ({area:.0f} m2 at {spacing * 100:.1f} cm)")
    return added


# ================================================================== 2. ramp surface and traffic
def ramp_surface(name="tafla_ramp", tex="mud_cracked_dry_03", tile=2.5, tint=(0.80, 0.74, 0.64), axis="Y", center=0.0,
                 half_width=9.0, lane=2.4, tracks=(0.0,), runners=0.42, sleeper_pitch=1.7, sleeper_w=0.22, wet=0.35,
                 rubble=(0.80, 0.74, 0.64), seed=0.0):
    """A hauling surface of tafla (clay, laid wet): sleeper impressions across the lane (half-width `lane` m)
    every sleeper_pitch m, two polished runner ruts (+-runners m) along each of `tracks` (offsets from center), wet dark patches where water was poured before the sledges, a
    traffic-darkened lane, limestone rubble along both edges. Lane along object `axis` ('X'/'Y'), centred at
    `center` across it; only x and y are used, so a ramp scaled in z keeps its pattern."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = pbr(name, tex, tile, tint=tint, tint_mix=0.5, bright=1.0)
    g = G(m.node_tree)
    b = _bsdf(m)
    tc = g.N.new("ShaderNodeTexCoord")
    p = g.sep(tc.outputs["Object"])
    a, c = (p["Y"], p["X"]) if axis == "Y" else (p["X"], p["Y"])
    c = g.m("SUBTRACT", c, center)
    p2 = g.comb(p["X"], p["Y"], seed)
    ac = g.m("ABSOLUTE", c)
    lane_m = g.rng(ac, lane * 1.15, lane * 0.85, smooth=True)
    wander = g.m("MULTIPLY", g.m("SUBTRACT", g.noise(p2, 0.08, 1.0)["Fac"], 0.5), 0.5)
    phase = g.m("DIVIDE", g.m("ADD", a, g.m("MULTIPLY", g.noise(p2, 0.3, 1.0)["Fac"], 0.3)), sleeper_pitch)
    w = sleeper_w / sleeper_pitch
    imp = g.m("MULTIPLY", g.rng(fract_tri(g, phase), 1.0 - w, 1.0 - 0.4 * w, smooth=True), lane_m)
    rut = None
    for tk in tracks:
        rd = g.m("ABSOLUTE", g.m("SUBTRACT", g.m("ABSOLUTE", g.m("ADD", g.m("SUBTRACT", c, tk), wander)), runners))
        r1 = g.rng(rd, 0.14, 0.05, smooth=True)
        rut = r1 if rut is None else g.m("MAXIMUM", rut, r1)
    rut = g.m("MULTIPLY", rut, g.rng(g.noise(p2, 0.5, 2.0)["Fac"], 0.35, 0.5))
    wn = g.noise(p2, 0.16, 4.0, 0.6)["Fac"]
    wetm = g.rng(g.m("ADD", wn, g.m("MULTIPLY", lane_m, 0.12 + 0.2 * wet)), 0.70 - 0.2 * wet, 0.74 - 0.2 * wet, smooth=True)
    wetm = g.m("MAXIMUM", wetm, g.m("MULTIPLY", imp, g.m("MULTIPLY", g.rng(wn, 0.45, 0.6), wet)))   # water stays in the dips
    edge = g.rng(ac, half_width - 1.8, half_width - 0.3, smooth=True)
    chips = g.voronoi(p2, 14.0, "SMOOTH_F1")["Distance"]
    chip = g.m("MULTIPLY", g.rng(chips, 0.45, 0.15), g.m("MULTIPLY", edge, g.rng(g.noise(p2, 0.7)["Fac"], 0.35, 0.55)))
    col = _base_col(b)
    col = g.mix(g.m("MULTIPLY", lane_m, 0.25), col, (0.62, 0.52, 0.42), "MULTIPLY")                # traffic
    col = g.mix(g.m("MULTIPLY", g.m("ADD", imp, rut), 0.35), col, (0.70, 0.62, 0.52), "MULTIPLY")
    col = g.mix(chip, col, (*rubble, 1.0))
    col = g.mix(wetm, col, (0.42, 0.36, 0.30), "MULTIPLY")                                         # wet clay
    g.L.new(col, b.inputs["Base Color"])
    img_r = _linked(b.inputs["Roughness"]) or 0.85
    r = g.mixf(g.m("MULTIPLY", rut, 0.6), img_r, 0.45)
    r = g.mixf(wetm, r, 0.12)
    g.L.new(r, b.inputs["Roughness"])
    h = g.m("SUBTRACT", 0.5, g.m("ADD", g.m("MULTIPLY", imp, 0.35), g.m("MULTIPLY", rut, 0.2)))
    _displace(m, g, g.m("ADD", h, g.m("MULTIPLY", chip, 0.4)), 0.03, midlevel=0.5)
    m["wk_detail"] = "ramp"
    return m


def _default_crew(name, root, n, seed, kinds=("haul", "pour")):
    """n haulers in two lines ahead of the sledge (local +Y), one water pourer at the front; parented to root.
    Uses the kit's agents hook (person(kind, loc, facing, seed=, parent=)), else person(), else nothing; a kind
    the people library lacks is skipped with a log line (pass your own crew callable to map kinds)."""
    rnd = random.Random(seed)
    A = CONFIG["agents"]() if CONFIG["agents"] else None
    out = []

    def put(kind, loc, facing, sd):
        try:
            if A is not None:
                return A.person(kind, loc, facing, seed=sd, parent=root)
            if CONFIG["person"] is not None:
                o = CONFIG["person"](kind, loc, facing, sd)
                o.parent = root
                return o
        except (KeyError, ValueError, IndexError) as e:
            log(f"crew {name}: {kind} skipped ({type(e).__name__}: {e})")
        return None
    front = Vector(root.get("front", (0, 1.1, 0.35)))
    for s in (-1, 1):
        for i in range(n // 2 + (1 if s > 0 and n % 2 else 0)):
            loc = (s * (0.6 + rnd.uniform(-0.06, 0.06)), front.y + 1.5 + i * 1.0, 0.0)
            out.append(put(kinds[0], loc, rnd.uniform(-0.1, 0.1), rnd.randrange(10 ** 6)))
    out.append(put(kinds[1], (0.25, front.y + 0.5, 0.0), math.pi + rnd.uniform(-0.3, 0.3), rnd.randrange(10 ** 6)))
    return [o for o in out if o is not None]


def _along(path, s):
    """Point and unit direction at arc length s on a polyline of 3D Vectors."""
    for a, b in zip(path[:-1], path[1:]):
        L = (b - a).length
        if s <= L or b is path[-1]:
            t = min(1.0, s / L) if L else 0.0
            return a.lerp(b, t), (b - a).normalized()
        s -= L
    return path[-1], (path[-1] - path[-2]).normalized()


def ramp_traffic(name, path, n=6, seed=0, z_at=None, crew=None, crew_n=6, block_material=None, frames=None,
                 travel=0.0, key_step=6, margin=4.0):
    """Sledges with their crews spread along a path (a ramp's lane, a haul road), facing along it.
    path: [(x, y[, z])] world points, uphill/forward last. z_at(x, y, frame) -> ground z (a ramp growing in a
    timelapse passes its own height law); None = the path's z. crew(name, root, n, seed) -> objects (default:
    the kit's agents hook, see _default_crew; pass False for none). frames=(f0, f1) and travel>0: every sledge
    advances `travel` m along the path between f0 and f1 (keyed every key_step frames). Returns the roots."""
    rnd = random.Random(seed)
    P = [Vector((p[0], p[1], p[2] if len(p) > 2 else 0.0)) for p in path]
    total = sum((b - a).length for a, b in zip(P[:-1], P[1:]))
    from .hauling import sledge
    from .materials import M_tura
    bm_ = block_material or M_tura()
    crew = _default_crew if crew is None else crew
    roots = []
    span = max(0.0, total - 2 * margin - travel)
    for i in range(n):
        s0 = margin + span * (i + rnd.uniform(0.2, 0.8)) / max(1, n)
        root = sledge(f"{name}_{i}", (0, 0, 0), block_mat=bm_)
        if crew:
            crew(f"{name}_{i}", root, crew_n, rnd.randrange(10 ** 6))

        def place(s, frame):
            p, d = _along(P, s)
            z = z_at(p.x, p.y, frame) if z_at else p.z
            root.location = (p.x, p.y, z)
            root.rotation_euler = (0.0, 0.0, math.atan2(-d.x, d.y))
        if frames and travel > 0:
            f0, f1 = frames
            for f in list(range(int(f0), int(f1), key_step)) + [int(f1)]:
                place(s0 + travel * (f - f0) / max(1, f1 - f0), f)
                root.keyframe_insert("location", frame=f)
                root.keyframe_insert("rotation_euler", frame=f)
        else:
            place(s0, frames[0] if frames else bpy.context.scene.frame_current)
        roots.append(root)
    log(f"ramp_traffic {name}: {n} sledges over {total:.0f} m")
    return roots


# ================================================================== 3. quarry faces and debris
def quarry_overlay(m, course=0.9, pitch=0.06, channel=1.6, channel_w=0.12, spall=0.35, bands=0.08, disp=0.02,
                   walls=(0.55, 0.35), seed=0.0, in_place=True):
    """Add cut-limestone detail to an existing material (a terrain blend, a block material): diagonal pick marks
    in alternating courses and channel cuts on steep faces, the block-extraction channel grid on the floors,
    bedding tone bands with thin marl seams, fresh spall scars. walls = (|nz| below which a face is a wall,
    full). in_place=False works on a copy (name + '_qf')."""
    if not in_place:
        nm = m.name + "_qf"
        if bpy.data.materials.get(nm):
            return bpy.data.materials[nm]
        m = m.copy()
        m.name = nm
    if m.get("wk_detail") == "quarry":
        return m
    g = G(m.node_tree)
    b = _bsdf(m)
    tc = g.N.new("ShaderNodeTexCoord")
    pos = tc.outputs["Object"]
    u, z, n = _face_uv(g, pos, tc.outputs["Normal"])
    p = g.sep(pos)
    wall = g.rng(g.m("ABSOLUTE", n["Z"]), walls[0], walls[1], smooth=True)
    # bedding: tone bands, and thin darker marl seams
    bandn = g.noise(None, 1.0, 2.0, dims="1D", w=g.m("ADD", g.m("DIVIDE", z, 0.45), seed))["Fac"]
    seam = g.rng(g.m("ABSOLUTE", g.m("SUBTRACT", bandn, 0.5)), 0.03, 0.0, smooth=True)
    # pick marks: diagonal strokes, the diagonal flipping course by course (the cutters worked from each side)
    row = g.m("FLOOR", g.m("DIVIDE", g.m("ADD", z, g.m("MULTIPLY", g.noise(pos, 0.2)["Fac"], 0.3)), course))
    sgn = g.m("SUBTRACT", g.m("MULTIPLY", g.m("MODULO", g.m("ABSOLUTE", row), 2.0), 2.0), 1.0)
    ph = g.m("DIVIDE", g.m("ADD", u, g.m("MULTIPLY", z, sgn)), pitch)
    ph = g.m("ADD", ph, g.m("MULTIPLY", g.noise(pos, 6.0, 2.0)["Fac"], 1.2))
    pick = g.m("MULTIPLY", g.rng(fract_tri(g, ph), 0.6, 0.95, smooth=True),
               g.rng(g.noise(pos, 1.0 / pitch * 0.4, 1.0)["Fac"], 0.4, 0.55, smooth=True))
    pick = g.m("MULTIPLY", pick, wall)
    # channel cuts: on walls every ~channel m along the face; on floors a grid (blocks freed on four sides)
    cn = g.m("MULTIPLY", g.noise(pos, 0.15)["Fac"], 0.6)
    cw = channel_w / channel
    chw = g.rng(fract_tri(g, g.m("ADD", g.m("DIVIDE", u, channel), cn)), 1 - cw, 1 - cw * 0.6, smooth=True)
    gx = fract_tri(g, g.m("ADD", g.m("DIVIDE", p["X"], channel), cn))
    gy = fract_tri(g, g.m("ADD", g.m("DIVIDE", p["Y"], channel * 0.8), cn))
    chf = g.rng(g.m("MAXIMUM", gx, gy), 1 - cw, 1 - cw * 0.6, smooth=True)
    floor_cut = g.rng(g.noise(pos, 0.05)["Fac"], 0.5, 0.56)                    # only parts of the floor are cut
    chan = g.mixf(wall, g.m("MULTIPLY", chf, floor_cut), chw)
    # spalls: conchoidal scars, fresher and lighter
    sv = g.voronoi(pos, 1.0 / spall)
    sp = g.m("MULTIPLY", g.rng(sv["Distance"], 0.5, 0.1, smooth=True),
             g.rng(g.white(sv["Position"])["Value"], 0.82, 0.86))
    fine = g.group(chisel_group(), Vector=pos, Patch=0.14, Pitch=0.03, Pits=0.8, Seed=seed)
    col = _base_col(b)
    col = g.mix(1.0, col, g.comb(*(g.rng(bandn, 0.25, 0.75, 1 - bands, 1 + bands),) * 3), "MULTIPLY")
    col = g.mix(g.m("MULTIPLY", seam, 0.6), col, (0.62, 0.55, 0.45), "MULTIPLY")
    col = g.mix(g.m("MULTIPLY", chan, 0.55), col, (0.55, 0.50, 0.44), "MULTIPLY")                   # dust and shade
    col = g.mix(g.m("MULTIPLY", sp, 0.5), col, (1.12, 1.10, 1.05), "MULTIPLY")                      # fresh rock
    col = g.mix(g.m("MULTIPLY", pick, 0.25), col, (0.86, 0.82, 0.76), "MULTIPLY")
    g.L.new(col, b.inputs["Base Color"])
    rr = _linked(b.inputs["Roughness"]) or b.inputs["Roughness"].default_value
    g.L.new(g.m("ADD", rr, g.m("MULTIPLY", chan, 0.1), clamp=True), b.inputs["Roughness"])
    h = g.m("SUBTRACT", 0.6, g.m("ADD", g.m("MULTIPLY", chan, 0.45), g.m("MULTIPLY", pick, 0.08)))
    h = g.m("SUBTRACT", h, g.m("ADD", g.m("MULTIPLY", sp, 0.2), g.m("MULTIPLY", g.m("SUBTRACT", 1.0, fine["Height"]), 0.06)))
    _displace(m, g, g.m("SUBTRACT", h, g.m("MULTIPLY", seam, 0.1)), disp, midlevel=0.6)
    m["wk_detail"] = "quarry"
    return m


def quarry_face(name="quarry_face", tex="rock_face_03", tile=4.0, tint=(1.0, 0.96, 0.90), bright=1.3, **kw):
    """Standalone cut-limestone material (quarry walls and floors, rock-cut faces): a Poly Haven rock scan +
    quarry_overlay(**kw)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = pbr(name, tex, tile, tint=tint, tint_mix=0.5, bright=bright, rough_add=0.05)
    return quarry_overlay(m, **kw)


def cut_face(name, a, b, z0, z1, spacing=0.03, setback=0.12, steps=3, mat=None, seed=0, parent=None):
    """A dense, near-vertical quarry wall from a=(x, y) to b=(x, y), floor z0 to lip z1, facing the left of a->b:
    the face steps back a little course by course (steps), with a ragged lip and a few deep scars baked in, so
    the material displacement adds the pick marks on real vertices. Small: put it where the camera comes close."""
    rnd = random.Random(seed)
    A, B = Vector((a[0], a[1], 0)), Vector((b[0], b[1], 0))
    t = (B - A)
    Lw = t.length
    t.normalize()
    nrm = Vector((-t.y, t.x, 0.0))
    H = z1 - z0
    nu, nv = max(2, int(Lw / spacing)), max(2, int(H / spacing))
    if nu * nv > 400_000:
        k = math.sqrt(nu * nv / 400_000)
        nu, nv = int(nu / k), int(nv / k)
    from mathutils import noise as mn
    off = Vector((rnd.uniform(0, 100), rnd.uniform(0, 100), 0))
    bm = bmesh.new()
    rows = []
    for j in range(nv + 1):
        z = z0 + H * j / nv
        r = []
        k = min(steps - 1, int(steps * (z - z0) / H)) if steps else 0
        for i in range(nu + 1):
            u = Lw * i / nu
            q = Vector((u / 1.7, z / 1.7, 0)) + off
            d = setback * k + 0.05 * mn.noise(q) + 0.02 * mn.noise(q * 4.0)
            if j == nv:
                d += abs(0.12 * mn.noise(q * 2.0))                 # the lip breaks back
            p = A + t * u - nrm * d
            r.append(bm.verts.new((p.x, p.y, z)))
        rows.append(r)
    for j in range(nv):
        for i in range(nu):
            bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    if bm.faces[len(bm.faces) // 2].normal.dot(nrm) < 0:           # face the open side (left of a->b)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(mat or quarry_face())
    o = link(bpy.data.objects.new(name, me))
    o["detailed"] = 1
    if parent is not None:
        o.parent = parent
    return o


def chip_set(key="chips_white", material=None, n=14):
    """A library of limestone chips and spalls (small convex lumps, ~10 cm), instance collection in VSETS."""
    if key in VSETS:
        return VSETS[key]
    from .materials import M_tura
    mat = material or M_tura()
    rnd = random.Random(sum(map(ord, key)))
    objs = []
    for i in range(n):
        bm = bmesh.new()
        flat = rnd.uniform(0.25, 0.6) if i % 3 else 0.9            # spalls are flakes; some lumps
        pts = [(rnd.gauss(0, 0.5), rnd.gauss(0, 0.4), abs(rnd.gauss(0, 0.5)) * flat) for _ in range(18)]
        for p in pts:
            bm.verts.new(p)
        bmesh.ops.convex_hull(bm, input=list(bm.verts))
        for v in [v for v in bm.verts if not v.link_faces]:
            bm.verts.remove(v)
        zmin = min(v.co.z for v in bm.verts)
        s = 0.1 / max(max(abs(v.co.x), abs(v.co.y)) for v in bm.verts)
        for v in bm.verts:
            v.co = Vector((v.co.x * s, v.co.y * s, (v.co.z - zmin) * s))
        me = bpy.data.meshes.new(key)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        objs.append(bpy.data.objects.new(key, me))
    VSETS[key] = _variant_collection(key, objs)
    return VSETS[key]


def debris(name, area, n=600, seed=0, z=0.0, z_at=None, where=None, sizes=(0.25, 1.6), clumps=0.6, material=None,
           key="chips_white", parent=None):
    """Limestone chips and spalls scattered over area (x0, x1, y0, y1): a share `clumps` in heaps (where the
    masons worked), the rest loose. z_at(x, y) -> ground z (or z); where(x, y) -> bool keeps a point. Sizes are
    scale factors of ~10 cm chips. One instancer object (parented to `parent`, in its local space if given)."""
    rnd = random.Random(seed)
    col = chip_set(key, material)
    nv = len(col.objects)
    x0, x1, y0, y1 = area
    centres = [(rnd.uniform(x0, x1), rnd.uniform(y0, y1)) for _ in range(max(1, n // 60))]
    pts = []
    tries = 0
    while len(pts) < n and tries < n * 6:
        tries += 1
        if rnd.random() < clumps:
            cx, cy = rnd.choice(centres)
            r = abs(rnd.gauss(0, 0.9))
            a = rnd.uniform(0, 6.283)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        else:
            x, y = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
        if not (x0 <= x <= x1 and y0 <= y <= y1) or (where and not where(x, y)):
            continue
        s = math.exp(rnd.uniform(math.log(sizes[0]), math.log(sizes[1])))
        zz = z_at(x, y) if z_at else z
        pts.append((x, y, zz - 0.01 * s, rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4), rnd.uniform(0, 6.283),
                    s, s * rnd.uniform(0.7, 1.2), s, rnd.randrange(nv)))
    o = instancer(name, col, pts, parent=parent)
    log(f"debris {name}: {len(pts)} chips")
    return o


# ================================================================== library units
def save_units(lib, tex_note="Poly Haven CC0 scans, relinked by the kit's pbr()"):
    """Store this module's results in the asset library (worldkit.library) as the smallest reusable units:
    the node groups (texture/...), the materials (material/...), the chip set (prop/...) and the recipes
    (set/...). Call inside Blender after building them (the functions return the existing ones)."""
    code = "worldkit.kits.egypt_ok.detail"

    def keep(fn, kind, name, *a, **k):            # a unit is on disk before the index is rebuilt: a broken
        try:                                       # item.json elsewhere in the library must not lose ours
            return fn(kind, name, *a, **k)
        except ValueError as e:
            log(f"library: {kind}/{name} saved, index not rebuilt ({type(e).__name__}: {e})")
            return lib.get(f"{kind}/{name}")
    lic = "procedural + CC0 (Poly Haven textures)"
    saved = []
    for nm, ng, doc in (("chisel_marks", chisel_group(), "tool-mark height field"),
                        ("masonry_courses", masonry_group(), "offset courses: block ID, joint distance")):
        saved.append(keep(lib.save_blend, "texture", nm, [ng], licence="procedural", tags=["stone", "procedural", "node_group"],
                                    source={"code": f"{code}.{ng.name}", "kind": "shader node group"}, note=doc))
    from . import stone
    from .materials import M_tura
    for nm, mk, fn in (("casing_polished", casing, "casing"), ("tafla_ramp", ramp_surface, "ramp_surface"),
                       ("quarry_face", quarry_face, "quarry_face"),
                       ("block_chiselled", lambda: stone.chiselled(M_tura()), "stone.chiselled")):
        m = mk()
        saved.append(keep(lib.save_blend, "material", nm, [m], licence=lic, tags=["egypt_ok", "stone", "close-up", nm],
                                    source={"code": f"worldkit.kits.egypt_ok.{fn}", "params": "defaults"},
                                    note=f"{m.name}; images: {tex_note}"))
    saved.append(keep(lib.save_blend, "prop", "limestone_chips", list(chip_set().objects), licence="procedural",
                                tags=["egypt_ok", "debris", "quarry", "scatter"],
                                source={"code": f"{code}.chip_set"}))
    saved.append(keep(lib.add, "set", "haul_ramp", recipe={"surface": "material/tafla_ramp", "edge_rubble": "prop/limestone_chips"},
                         tags=["egypt_ok", "ramp", "traffic"], licence=lic,
                         source={"code": f"{code}.ramp_surface + debris + ramp_traffic",
                                 "note": "traffic = egypt_ok.sledge + crews via the agents hook"}))
    saved.append(keep(lib.add, "set", "stone_quarry", recipe={"face": "material/quarry_face", "debris": "prop/limestone_chips",
                                                        "blocks": "material/block_chiselled"},
                         tags=["egypt_ok", "quarry"], licence=lic, source={"code": f"{code}.quarry_overlay + cut_face + debris"}))
    saved.append(keep(lib.add, "set", "cased_monument", recipe={"casing": "material/casing_polished",
                                                          "joints": "texture/masonry_courses"},
                         tags=["egypt_ok", "casing", "monument"], licence=lic,
                         source={"code": f"{code}.casing + refine_near"}))
    return saved
