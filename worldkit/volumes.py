"""Bounded volumes for path-traced atmosphere: dust, ground haze, river mist, sun shafts (Cycles).

    from worldkit import volumes
    volumes.haze_box("valley_haze", (-400, 400, -400, 400, 0, 40), density=0.004)
    volumes.dust_plume("sledge_dust", (12, 3, 0), radius=4, height=3)
    volumes.shaft_box("quarry_air", (-30, 30, -30, 30, 0, 25), density=0.01)   # sun shafts appear
                                                                               # where geometry shadows it
Never use a *world* volume outdoors: its infinite extent attenuates everything (a known black-frame
failure). Keep boxes just larger than what the camera sees through. Volumes need
`scene.cycles.volume_bounces >= 1` (the gpu_* presets) to scatter sunlight; on CPU/Eevee previews
call `volumes.set_quality(0.0)` to drop them.
"""
import bpy
import bmesh

_SCALE = {"density": 1.0}


def set_quality(factor):
    """Multiply every volume density by `factor` (0 = off, for quick previews)."""
    _SCALE["density"] = factor
    for m in bpy.data.materials:
        if m.get("worldkit_volume") is not None:
            d = m["worldkit_volume"] * factor
            node = next((n for n in m.node_tree.nodes if n.get("worldkit_density_node")), None)
            if node is not None:
                node.inputs[1].default_value = d
            else:
                m.node_tree.nodes["Principled Volume"].inputs["Density"].default_value = d


def _box(name, bounds):
    x0, x1, y0, y1, z0, z1 = bounds
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z0 if v.co.z < 0 else z1
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.visible_shadow = False            # the haze itself casts no shadow (cheaper, no dark slabs)
    return ob


def _material(name, density, color, anisotropy, noise_scale, noise_amount, falloff_height=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*color, 1.0)
    pv.inputs["Anisotropy"].default_value = anisotropy     # > 0: bright toward the sun (shafts, glow)
    pv.inputs["Density"].default_value = density * _SCALE["density"]
    m["worldkit_volume"] = density
    dens = None
    if noise_amount > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = noise_scale
        nz.inputs["Detail"].default_value = 4
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.35
        mr.inputs["From Max"].default_value = 0.75
        mr.inputs["To Min"].default_value = 1.0 - noise_amount
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        dens = mr.outputs["Result"]
    if falloff_height:                                     # thicker near the ground, thin with height
        tc2 = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc2.outputs["Object"], sep.inputs["Vector"])
        ex = nt.nodes.new("ShaderNodeMath")
        ex.operation = "MULTIPLY"
        ex.inputs[1].default_value = -1.0 / falloff_height
        nt.links.new(sep.outputs["Z"], ex.inputs[0])
        e = nt.nodes.new("ShaderNodeMath")
        e.operation = "EXPONENT"
        nt.links.new(ex.outputs[0], e.inputs[0])
        if dens is not None:
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(dens, mul.inputs[0])
            nt.links.new(e.outputs[0], mul.inputs[1])
            dens = mul.outputs[0]
        else:
            dens = e.outputs[0]
    if dens is not None:
        scale = nt.nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = density * _SCALE["density"]
        nt.links.new(dens, scale.inputs[0])
        nt.links.new(scale.outputs[0], pv.inputs["Density"])
        scale["worldkit_density_node"] = True
    nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    return m


def haze_box(name, bounds, density=0.003, color=(0.92, 0.86, 0.76), anisotropy=0.6, falloff_height=25.0):
    """Aerial-perspective haze over a landscape: bounds (x0, x1, y0, y1, z0, z1) in metres.

    density is per metre: 0.002-0.006 reads as a hot dusty day over a few hundred metres.
    """
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, anisotropy, 0, 0, falloff_height))
    return ob


def shaft_box(name, bounds, density=0.012, color=(1.0, 0.93, 0.82), anisotropy=0.75):
    """Dusty air in a pit, a hall or a street: sunlight entering it draws visible shafts."""
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, anisotropy, 0.15, 0.6))
    return ob


def dust_plume(name, base, radius=3.0, height=2.5, density=0.25, color=(0.78, 0.68, 0.55)):
    """A local, noisy dust cloud (sledge runners, a dropped block, a crowd walking)."""
    x, y, z = base
    ob = _box(name, (x - radius, x + radius, y - radius, y + radius, z, z + height))
    ob.data.materials.append(_material(name, density, color, 0.3, 0.6, 0.9, falloff_height=height / 2))
    return ob


def river_mist(name, bounds, density=0.02, color=(0.85, 0.9, 0.95)):
    """Low mist over water at dawn (a slab a few metres thick)."""
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, 0.5, 0.05, 0.7, falloff_height=2.0))
    return ob
