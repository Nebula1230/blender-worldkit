"""Materials of the Old Kingdom building site: Giza/Tura limestone (per-instance tone and texture window),
masons' marks in red ochre, polished casing with joints (detail.casing), timber, reed, tafla clay, gypsum, mud brick and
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


def M_rubble():                   # quarry floors, haul ramps out of a pit, spoil: packed limestone chips and dust
    return _mat("limestone_rubble", "sandy_gravel", 1.4, (1.0, 0.95, 0.86), 0.55, 1.1, sat=0.55)


def timber():
    """Worked hardwood (acacia, sycamore): sledge runners and beams, adze-dressed and dark with use."""
    return _mat("sledge_timber", "rough_wood", 0.9, (0.66, 0.50, 0.34), 0.45, 1.15, per_instance=True)


def rope_fibre():
    """Twisted palm-fibre / halfa-grass rope: tan-brown, a strand twist (bump and tone bands along any tube, no
    UVs needed), fibre sheen. Never a plain cream: a pale smooth rope reads as a plastic pipe or hose."""
    m = bpy.data.materials.get("rope_fibre")
    if m is not None:
        return m
    m = bpy.data.materials.new("rope_fibre")
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.92
    b.inputs["Sheen Weight"].default_value = 0.4
    tc = N.new("ShaderNodeTexCoord")
    w = N.new("ShaderNodeTexWave")                          # the strands' twist: diagonal bands in object space
    w.wave_type = "BANDS"
    w.bands_direction = "DIAGONAL"
    w.inputs["Scale"].default_value = 38.0
    w.inputs["Distortion"].default_value = 1.5
    w.inputs["Detail"].default_value = 2.0
    L.new(tc.outputs["Object"], w.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.20, 0.14, 0.075, 1)
    ramp.color_ramp.elements[1].color = (0.46, 0.36, 0.21, 1)
    mixf = N.new("ShaderNodeMath")
    mixf.operation = "MULTIPLY_ADD"
    L.new(w.outputs["Fac"], mixf.inputs[0])
    mixf.inputs[1].default_value = 0.55
    L.new(nz.outputs["Fac"], mixf.inputs[2])
    L.new(mixf.outputs[0], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.6
    bp.inputs["Distance"].default_value = 0.004
    L.new(w.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def wet_sand(base=None, darken=0.55, rough=0.45, name="wet_sand_hq"):
    """Sand soaked with water: the dry sand's own texture, darker (water fills the pores: albedo x ~0.5) and
    satin, not a mirror (roughness ~0.45 with a few glossier film patches). base: the dry sand material to copy
    (its colour graph is kept), else plain sand. Wet ground is never brighter than the dry ground around it."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    if base is not None:
        m = base.copy()
        m.name = name
    else:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.45, 0.32, 1)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = next(n for n in N if n.bl_idname == "ShaderNodeBsdfPrincipled")
    sock = b.inputs["Base Color"]
    dk = N.new("ShaderNodeHueSaturation")                   # darker and a little more saturated
    dk.inputs["Value"].default_value = darken
    dk.inputs["Saturation"].default_value = 1.15
    if sock.is_linked:
        L.new(sock.links[0].from_socket, dk.inputs["Color"])
    else:
        dk.inputs["Color"].default_value = tuple(sock.default_value)
    L.new(dk.outputs["Color"], sock)
    rs = b.inputs["Roughness"]
    if rs.is_linked:
        L.remove(rs.links[0])
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")                        # satin, with a few glossier film patches
    nz.inputs["Scale"].default_value = 1.2
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = rough + 0.12
    mr.inputs["To Max"].default_value = max(0.12, rough - 0.14)
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], rs)
    b.inputs["Transmission Weight"].default_value = 0.0
    b.inputs["Emission Strength"].default_value = 0.0
    m["wk_wet"] = 1
    return m


def M_gypsum():
    return _mat("gypsum", "white_rough_plaster", 1.5, (1.0, 0.97, 0.92), 0.4, 1.2, per_instance=True)


def M_mudbrick():
    return mudbrick()


def M_basic(name, rgb, rough=0.6):
    return mat_basic(name, rgb, rough)


def M_jar():
    return jar_clay()


def jar_clay():
    """Red-brown fired clay (jars, bread moulds): a scanned clay surface (Poly Haven clay_plaster, CC0) tinted to
    terracotta at pot scale; the one-colour bumped version only when the scan cannot be had (the asset review showed
    it reading as plastic)."""
    m = bpy.data.materials.get("jar_clay")
    if m is not None:
        return m
    try:
        m = _mat("jar_clay", "clay_plaster", 0.6, (0.42, 0.20, 0.10), 0.65, 0.85, rough_add=0.1)
    except Exception:                                   # noqa: BLE001 (offline, no cache)
        m = mat_bumped("jar_clay", (0.42, 0.20, 0.10), 0.7, bump=0.2)
    return m


def dolerite():
    """Dark dolerite (pounders): a scanned granite (Poly Haven granite_wall, CC0) darkened at hand scale; a plain
    dark grey only when the scan cannot be had."""
    m = bpy.data.materials.get("dolerite")
    if m is not None:
        return m
    try:
        return _mat("dolerite", "granite_wall", 0.35, (0.05, 0.05, 0.055), 0.55, 0.45, rough_add=0.05)
    except Exception:                                   # noqa: BLE001
        return mat_basic("dolerite", (0.045, 0.045, 0.05), 0.55)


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
        b.inputs["Base Color"].default_value = (0.70, 0.64, 0.52, 1)     # weathered linen, never paper-white
        b.inputs["Roughness"].default_value = 0.8
        b.inputs["Sheen Weight"].default_value = 0.35
        oi = nt.nodes.new("ShaderNodeObjectInfo")              # every sail its own age: tone and stains
        tcs = nt.nodes.new("ShaderNodeTexCoord")
        st = nt.nodes.new("ShaderNodeTexNoise")
        st.inputs["Scale"].default_value = 0.35
        st.inputs["Detail"].default_value = 4.0
        nt.links.new(tcs.outputs["Object"], st.inputs["Vector"])
        ad = nt.nodes.new("ShaderNodeMath")
        ad.operation = "MULTIPLY_ADD"
        nt.links.new(st.outputs["Fac"], ad.inputs[0])
        ad.inputs[1].default_value = 0.35
        nt.links.new(oi.outputs["Random"], ad.inputs[2])
        tone = nt.nodes.new("ShaderNodeMapRange")
        tone.inputs["From Max"].default_value = 1.35
        tone.inputs["To Min"].default_value = 0.78
        tone.inputs["To Max"].default_value = 1.06
        nt.links.new(ad.outputs[0], tone.inputs["Value"])
        hv = nt.nodes.new("ShaderNodeHueSaturation")
        hv.inputs["Color"].default_value = (0.70, 0.64, 0.52, 1)
        nt.links.new(tone.outputs["Result"], hv.inputs["Value"])
        nt.links.new(hv.outputs["Color"], b.inputs["Base Color"])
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
        tl.inputs["Color"].default_value = (0.80, 0.66, 0.44, 1)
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
    and the crew's name dashed off with a brush (marks.crew_mark, no ruled cartouche), brushed and faded."""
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
    line = _math(nt, "COMPARE", z, 0.46)
    nt.links[-1].to_node.inputs[2].default_value = 0.011              # half-width of the levelling line
    # the crew's name: marks.crew_mark (a quick gang name, no ruled cartouche), mapped onto the face's left part
    from ... import decal
    from .marks import crew_mark
    x0, x1, z0, z1 = -0.36, 0.30, 0.10, 0.43
    tex = N.new("ShaderNodeTexImage")
    tex.image = decal.image("masons_crew_mark", crew_mark(seed=9))
    tex.extension = "CLIP"
    uv = N.new("ShaderNodeCombineXYZ")
    L.new(_math(nt, "MULTIPLY", _math(nt, "SUBTRACT", x, x0), 1.0 / (x1 - x0)), uv.inputs["X"])
    L.new(_math(nt, "MULTIPLY", _math(nt, "SUBTRACT", z, z0), 1.0 / (z1 - z0)), uv.inputs["Y"])
    L.new(uv.outputs[0], tex.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateColor")
    L.new(tex.outputs["Color"], sep.inputs["Color"])
    mask = _math(nt, "ADD", line, sep.outputs["Red"])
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


def casing_material(**kw):
    """Polished Tura limestone casing laid in offset courses with hairline joints, per-block tone and polish,
    worn arrises and dust in the joints (detail.casing; keyword arguments go there)."""
    from .detail import casing
    return casing(**kw)
