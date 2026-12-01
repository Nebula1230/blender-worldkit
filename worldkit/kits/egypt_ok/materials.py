"""Materials of the Old Kingdom building site: Giza/Tura limestone (per-instance tone and texture window),
masons' marks in red ochre, polished casing with fine joints, timber, reed, tafla clay, gypsum, mud brick and
plaster, boat planks, sewn linen, fired clay. Every function returns the existing material when there is one.
"""
import bpy

from ._base import mat_basic, mat_bumped, pbr


def _mat(name, tex, tile, tint, mix, bright, rough_add=0.0, per_instance=False, sat=None):
    m = bpy.data.materials.get(name)
    if m is None:
        m = pbr(name, tex, tile, tint=tint, tint_mix=mix, bright=bright, rough_add=rough_add)
        if per_instance:
            _per_instance(m)
        if sat is not None:
            desaturate(m, sat)
    return m


def desaturate(m, sat):
    """Giza limestone is buff/cream, not salmon: the scans + tint + the warm AgX look read pink."""
    for n in m.node_tree.nodes:
        if n.type == "HUE_SAT":
            n.inputs["Saturation"].default_value = sat
            return m
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    src = bsdf.inputs["Base Color"].links[0].from_socket
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = sat
    nt.links.new(src, hs.inputs["Color"])
    nt.links.new(hs.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def _per_instance(m, lo=0.74, hi=1.14):
    """Instances share one mesh, so the 'shade' attribute (texture window + tone) comes from Object Info >
    Random instead: every block gets its own piece of the scan and its own tone."""
    nt = m.node_tree
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = lo
    mr.inputs["To Max"].default_value = hi
    nt.links.new(oi.outputs["Random"], mr.inputs["Value"])
    for n in [n for n in nt.nodes if n.type == "ATTRIBUTE" and n.attribute_name == "shade"]:
        for lk in list(n.outputs["Fac"].links):
            nt.links.new(mr.outputs["Result"], lk.to_socket)
        nt.nodes.remove(n)


# ---------------------------------------------------------------- stone, timber, reed, clay
def M_core():                     # Giza plateau limestone: tan, no joints in the scan (one block = one stone)
    return _mat("core_inst", "sandstone_cracks", 2.2, (0.95, 0.88, 0.74), 0.65, 1.22, per_instance=True, sat=0.5)


def M_tura():                     # fine white Tura limestone
    return _mat("tura_inst", "rock_boulder_dry", 2.5, (1.0, 0.97, 0.90), 0.45, 1.5, rough_add=-0.1, per_instance=True, sat=0.6)


def M_ruin():                     # weathered core blocks of today
    return _mat("ruin_inst", "worn_rock_natural_01", 2.4, (0.96, 0.87, 0.72), 0.6, 1.3, per_instance=True, sat=0.6)


def M_bark():
    return _mat("log_bark", "bark_willow_02", 1.0, (0.75, 0.6, 0.45), 0.35, 0.9, per_instance=True)


def M_wood():
    return _mat("worked_wood", "rough_wood", 1.0, (0.62, 0.44, 0.28), 0.35, 1.0, per_instance=True)


def M_reed():
    return _mat("reed_pbr", "reed_roof_04", 1.2, (0.95, 0.82, 0.55), 0.3, 1.1, per_instance=True)


def M_tafla():                    # ramp surfacing: tafla clay, dried and cracked
    return _mat("tafla", "mud_cracked_dry_03", 2.5, (0.86, 0.72, 0.55), 0.5, 1.0)


def M_gypsum():
    return _mat("gypsum", "white_rough_plaster", 1.5, (1.0, 0.97, 0.92), 0.4, 1.2, per_instance=True)


def M_mudbrick():
    return mudbrick()


def M_basic(name, rgb, rough=0.6):
    return mat_basic(name, rgb, rough)


def M_jar():
    return jar_clay()


def jar_clay():
    """Red-brown fired clay (jars, bread moulds)."""
    return bpy.data.materials.get("jar_clay") or mat_bumped("jar_clay", (0.42, 0.20, 0.10), 0.7, bump=0.2)


# ---------------------------------------------------------------- boats and houses
def planks():
    return _mat("hull_planks", "brown_planks_03", 1.6, (0.55, 0.36, 0.22), 0.45, 0.95)


def rough_wood():
    return _mat("rough_beams", "rough_wood", 1.2, (0.62, 0.44, 0.28), 0.35, 1.0)


def mudbrick():
    return _mat("mudbrick_hq", "clay_block_wall", 2.4, (0.86, 0.66, 0.46), 0.5, 1.1)


def plaster():
    return _mat("mud_plaster", "clay_plaster", 2.0, (0.92, 0.78, 0.60), 0.45, 1.05)


def roof_mud():
    return _mat("roof_mud", "sandy_gravel", 1.2, (0.70, 0.55, 0.40), 0.6, 0.9)


def reed_mat():
    m = bpy.data.materials.get("reed_mat")
    if m is None:
        m = bpy.data.materials.new("reed_mat")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.62, 0.50, 0.30, 1)
        b.inputs["Roughness"].default_value = 0.85
        w = nt.nodes.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = 60.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.4
        nt.links.new(w.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def linen():
    m = bpy.data.materials.get("sail_linen_hq")
    if m is None:
        m = bpy.data.materials.new("sail_linen_hq")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.84, 0.78, 0.64, 1)
        b.inputs["Roughness"].default_value = 0.8
        b.inputs["Sheen Weight"].default_value = 0.35
        w = nt.nodes.new("ShaderNodeTexWave")                 # the weave and seams of sewn linen strips
        w.wave_type = "BANDS"
        w.bands_direction = "Z"
        w.inputs["Scale"].default_value = 3.0
        w.inputs["Distortion"].default_value = 0.6
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.08
        nt.links.new(w.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        tl = nt.nodes.new("ShaderNodeBsdfTranslucent")         # thin linen: the sun glows through it
        tl.inputs["Color"].default_value = (0.95, 0.80, 0.55, 1)
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = 0.3
        nt.links.new(b.outputs[0], mix.inputs[1])
        nt.links.new(tl.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


# ---------------------------------------------------------------- node helpers, marks, casing
def _math(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def marked(m):
    """Copy of a block material with red-ochre masons' marks on the block's front face (-Y): a levelling line
    and a crew-mark cartouche with strokes, brushed and faded."""
    name = m.name + "_marked"
    mm = bpy.data.materials.get(name)
    if mm:
        return mm
    mm = m.copy()
    mm.name = name
    nt = mm.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    src = bsdf.inputs["Base Color"].links[0].from_socket
    tc = N.new("ShaderNodeTexCoord")
    p = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], p.inputs[0])
    nn = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Normal"], nn.inputs[0])
    x, z = p.outputs["X"], p.outputs["Z"]
    front = _math(nt, "LESS_THAN", nn.outputs["Y"], -0.7)

    def inside(x0, x1, z0, z1):
        a = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", x, x0), _math(nt, "LESS_THAN", x, x1))
        b = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", z, z0), _math(nt, "LESS_THAN", z, z1))
        return _math(nt, "MULTIPLY", a, b)
    line = _math(nt, "COMPARE", z, 0.46)
    nt.links[-1].to_node.inputs[2].default_value = 0.011              # half-width of the levelling line
    s = 0.024
    cart = _math(nt, "SUBTRACT", inside(-0.36, 0.02, 0.10, 0.34), inside(-0.36 + s, 0.02 - s, 0.10 + s, 0.34 - s))
    st1 = inside(-0.27, -0.245, 0.15, 0.29)
    st2 = inside(-0.16, -0.135, 0.15, 0.29)
    st3 = inside(-0.08, -0.03, 0.20, 0.225)
    tick = inside(0.18, 0.205, 0.30, 0.62)
    mask = _math(nt, "ADD", _math(nt, "ADD", line, cart), _math(nt, "ADD", _math(nt, "ADD", st1, st2), _math(nt, "ADD", st3, tick)))
    mask = _math(nt, "MULTIPLY", _math(nt, "MINIMUM", mask, 1.0), front)
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 38.0
    nz.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    brush = N.new("ShaderNodeMapRange")
    brush.inputs["From Min"].default_value = 0.38
    brush.inputs["From Max"].default_value = 0.55
    L.new(nz.outputs["Fac"], brush.inputs["Value"])
    mask = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", mask, brush.outputs["Result"]), 0.85)
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(mask, mix.inputs["Factor"])
    L.new(src, mix.inputs[6])
    mix.inputs[7].default_value = (0.40, 0.08, 0.035, 1.0)
    L.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return mm


def casing_material():
    """Polished Tura limestone casing with fine course and block joints (brick pattern on the face plane)."""
    m = bpy.data.materials.get("casing_hq")
    if m:
        return m
    m = pbr("casing_hq", "rock_boulder_dry", 5.0, tint=(1.0, 0.96, 0.88), tint_mix=0.35, bright=1.55, rough_add=-0.3)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    p = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], p.inputs[0])
    nn = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Normal"], nn.inputs[0])
    ew = _math(nt, "GREATER_THAN", _math(nt, "ABSOLUTE", nn.outputs["X"]), _math(nt, "ABSOLUTE", nn.outputs["Y"]))
    u = _math(nt, "ADD", _math(nt, "MULTIPLY", p.outputs["Y"], ew), _math(nt, "MULTIPLY", p.outputs["X"], _math(nt, "SUBTRACT", 1.0, ew)))
    cv = N.new("ShaderNodeCombineXYZ")
    L.new(u, cv.inputs["X"])
    L.new(p.outputs["Z"], cv.inputs["Y"])
    br = N.new("ShaderNodeTexBrick")
    br.offset = 0.5
    L.new(cv.outputs[0], br.inputs["Vector"])
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Mortar Size"].default_value = 0.010
    br.inputs["Mortar Smooth"].default_value = 0.3
    br.inputs["Brick Width"].default_value = 1.9
    br.inputs["Row Height"].default_value = 1.05
    br.inputs["Color1"].default_value = (0.90, 0.89, 0.87, 1)
    br.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1)
    br.inputs["Mortar"].default_value = (0.72, 0.70, 0.66, 1)
    src = bsdf.inputs["Base Color"].links[0].from_socket
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    L.new(src, mul.inputs[6])
    L.new(br.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], bsdf.inputs["Base Color"])
    bp = N.new("ShaderNodeBump")
    bp.invert = True
    bp.inputs["Strength"].default_value = 0.35
    bp.inputs["Distance"].default_value = 0.02
    L.new(br.outputs["Fac"], bp.inputs["Height"])
    old = bsdf.inputs["Normal"].links[0].from_socket if bsdf.inputs["Normal"].links else None
    if old is not None:
        L.new(old, bp.inputs["Normal"])
    L.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return m
