"""Bounded volumes for path-traced atmosphere: dust, ground haze, river mist, sun shafts (Cycles).

    from worldkit import volumes
    volumes.haze_box("valley_haze", (-400, 400, -400, 400, 0, 40), density=0.004)
    volumes.dust_plume("sledge_dust", (12, 3, 0), radius=4, height=3)
    volumes.shaft_box("quarry_air", (-30, 30, -30, 30, 0, 25), density=0.01)   # sun shafts appear
                                                                               # where geometry shadows it
Soft, homogeneous ellipsoids (cheap on the GPU: no ray marching, invisible edges):
    volumes.mist_layer("river_mist", (x0, x1, y0, y1, z_water), density=0.012, height=3)
    volumes.sun_shafts("pit_air", (x0, x1, y0, y1, z0, z1), sun_dir, density=0.015, texture=True)
    volumes.soft_volume("blob", center, radii, density)
    volumes.haze_mesh(room_air_obj, density=0.02)              # any closed mesh (a curved room, a nave)
worldkit.atmosphere.apply() places these per shot, with the compositor's aerial perspective.

Box volumes (haze_box, shaft_box, dust_plume, river_mist) fade out at their sides and top (`edge`, a fraction of
their size; EDGE by default, 0.5 for plumes), so no box outline shows; the soft ellipsoids need none.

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


def scale_density(ob, k):
    """Multiply a worldkit volume's density by k (its tag, the density node or the Principled Volume)."""
    for slot in ob.material_slots:
        m = slot.material
        if m is None or m.get("worldkit_volume") is None:
            continue
        m["worldkit_volume"] = m["worldkit_volume"] * k
        node = next((n for n in m.node_tree.nodes if n.get("worldkit_density_node")), None)
        if node is not None:
            node.inputs[1].default_value *= k
        else:
            pv = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeVolumePrincipled"), None)
            if pv is not None and not pv.inputs["Density"].is_linked:
                pv.inputs["Density"].default_value *= k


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


# box volumes fade out over this fraction of their size at the sides and the top (the bottom sits on the ground):
# a constant density stopping at a box face draws the box's outline in the image (a straight edge in the haze)
EDGE = 0.25


def _edge_falloff(nt, edge):
    """Node output (0..1): smoothstep from each side face (x, y) and the top face (z) of the object's bounds over
    `edge` of its size; 1 inside."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    out = None
    for axis, both in (("X", True), ("Y", True), ("Z", False)):
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(sep.outputs[axis], inv.inputs[1])
        if both:
            d = nt.nodes.new("ShaderNodeMath")
            d.operation = "MINIMUM"
            nt.links.new(sep.outputs[axis], d.inputs[0])
            nt.links.new(inv.outputs[0], d.inputs[1])
            src = d.outputs[0]
        else:
            src = inv.outputs[0]
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = edge
        nt.links.new(src, mr.inputs["Value"])
        if out is None:
            out = mr.outputs["Result"]
        else:
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(out, mul.inputs[0])
            nt.links.new(mr.outputs["Result"], mul.inputs[1])
            out = mul.outputs[0]
    return out


def _material(name, density, color, anisotropy, noise_scale, noise_amount, falloff_height=None, edge=EDGE):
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
    if edge and edge > 0:                                  # soft sides and top: no box outline
        e = _edge_falloff(nt, edge)
        if dens is not None:
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(dens, mul.inputs[0])
            nt.links.new(e, mul.inputs[1])
            dens = mul.outputs[0]
        else:
            dens = e
        m["worldkit_soft_edge"] = True
    if dens is not None:
        scale = nt.nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = density * _SCALE["density"]
        nt.links.new(dens, scale.inputs[0])
        nt.links.new(scale.outputs[0], pv.inputs["Density"])
        scale["worldkit_density_node"] = True
    nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    return m


def haze_box(name, bounds, density=0.003, color=(0.92, 0.86, 0.76), anisotropy=0.6, falloff_height=25.0, edge=EDGE):
    """Aerial-perspective haze over a landscape: bounds (x0, x1, y0, y1, z0, z1) in metres.

    density is per metre: 0.002-0.006 reads as a hot dusty day over a few hundred metres.
    """
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, anisotropy, 0, 0, falloff_height, edge))
    return ob


def haze_mesh(ob, density=0.02, color=(0.95, 0.9, 0.82), anisotropy=0.55, noise_scale=0.0, noise_amount=0.0):
    """Fill any closed mesh with haze: a room, a nave, a curved corridor segment (shapes no axis-aligned box fits).
    The room's own walls bound it, so it gets no soft edge. 0.01-0.03 per metre: practicals bloom and window beams
    show indoors. Returns ob (its materials replaced; it casts no shadow)."""
    ob.data.materials.clear()
    ob.data.materials.append(_material(ob.name, density, color, anisotropy, noise_scale, noise_amount, None, edge=0))
    ob.visible_shadow = False
    return ob


def shaft_box(name, bounds, density=0.012, color=(1.0, 0.93, 0.82), anisotropy=0.75, edge=EDGE):
    """Dusty air in a pit, a hall or a street: sunlight entering it draws visible shafts."""
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, anisotropy, 0.15, 0.6, edge=edge))
    return ob


# a plume is a cloud, not a sheet: at most this optical depth across it, and at least this height / radius
PLUME_OD, PLUME_ASPECT = 0.6, 0.6


def dust_plume(name, base, radius=3.0, height=2.5, density=0.25, color=(0.78, 0.68, 0.55), edge=0.5):
    """A local, noisy dust cloud (sledge runners, a dropped block, a crowd walking). Kept a cloud: never flatter
    than PLUME_ASPECT (height / radius) and never denser than PLUME_OD across its width (a dense flat plume reads
    as a white sheet or disc on the ground)."""
    x, y, z = base
    height = max(height, PLUME_ASPECT * radius)
    if density * 2 * radius > PLUME_OD:
        density = PLUME_OD / (2 * radius)
    ob = _box(name, (x - radius, x + radius, y - radius, y + radius, z, z + height))
    ob.data.materials.append(_material(name, density, color, 0.3, 0.6, 0.9, falloff_height=height / 2, edge=edge))
    return ob


def river_mist(name, bounds, density=0.02, color=(0.85, 0.9, 0.95), edge=EDGE):
    """Low mist over water at dawn (a slab a few metres thick)."""
    ob = _box(name, bounds)
    ob.data.materials.append(_material(name, density, color, 0.5, 0.05, 0.7, falloff_height=2.0, edge=edge))
    return ob


# ---------------------------------------------------------------- soft, homogeneous volumes (cheap on the GPU)
# A box with a constant density shows its straight edges, and a box with a texture or a height falloff is
# ray-marched: Cycles steps procedural volumes at 1/10 of the object's average size (270 m for a 4 km haze box,
# far too coarse) or, with a step rate fixed for it, thousands of shader evaluations per pixel. A flattened
# ellipsoid of *constant* density avoids both: Cycles integrates homogeneous media analytically (no steps), and
# the optical depth through an ellipsoid tapers to zero at its rim, so its edge is invisible. Overlapping
# ellipsoids add up, which gives height falloff (nested tiers) and patchiness (scattered patches) for free.

def _ellipsoid(name, center, radii, rotation=None, segments=32, rings=16):
    """A UV-sphere mesh object scaled to `radii` (local axes), rotated by `rotation` (a 3x3 Matrix)."""
    from mathutils import Matrix, Vector
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    R = Matrix.Identity(3) if rotation is None else Matrix(rotation)
    ob.matrix_world = Matrix.Translation(Vector(center)) @ R.to_4x4() @ Matrix.Diagonal((*radii, 1.0))
    ob.visible_shadow = False                # thin haze casts no shadow: cheaper, and never a dark slab
    ob["worldkit_atmos"] = True
    return ob


def _homogeneous(name, density, color, anisotropy):
    """Principled Volume with a constant density: integrated analytically by Cycles (no ray marching)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*color, 1.0)
    pv.inputs["Anisotropy"].default_value = anisotropy
    pv.inputs["Density"].default_value = density * _SCALE["density"]
    nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    m["worldkit_volume"] = density                       # set_quality() scales it like the other volumes
    m["worldkit_soft_edge"] = True                       # an ellipsoid: the optical depth tapers to 0 at its rim
    if hasattr(m, "cycles"):
        m.cycles.homogeneous_volume = True
    return m


def _dusty(name, density, color, anisotropy, noise_scale, amount):
    """Principled Volume whose density is broken by a world-space noise (metres): ray-marched, keep it small."""
    m = _homogeneous(name, density, color, anisotropy)
    nt = m.node_tree
    pv = nt.nodes["Principled Volume"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = noise_scale
    nz.inputs["Detail"].default_value = 2.0                 # two octaves: dust, not cauliflower, and cheap
    nt.links.new(geo.outputs["Position"], nz.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.35
    mr.inputs["From Max"].default_value = 0.7
    mr.inputs["To Min"].default_value = 1.0 - amount
    mr.inputs["To Max"].default_value = 1.0 + amount
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    sc = nt.nodes.new("ShaderNodeMath")
    sc.operation = "MULTIPLY"
    sc.inputs[1].default_value = density * _SCALE["density"]
    sc["worldkit_density_node"] = True                      # set_quality() finds it
    nt.links.new(mr.outputs["Result"], sc.inputs[0])
    nt.links.new(sc.outputs[0], pv.inputs["Density"])
    if hasattr(m, "cycles"):
        m.cycles.homogeneous_volume = False
    return m


def soft_volume(name, center, radii, density, color=(0.9, 0.88, 0.85), anisotropy=0.5, rotation=None,
                segments=32, rings=16):
    """One homogeneous ellipsoid of haze: soft edges, no ray marching. density per metre at its centre line."""
    ob = _ellipsoid(name, center, radii, rotation, segments, rings)
    ob.data.materials.append(_homogeneous(name, density, color, anisotropy))
    return ob


def mist_layer(name, bounds, density=0.012, height=3.0, color=(0.86, 0.9, 0.95), anisotropy=0.5, tiers=3,
               patches=6, seed=0, segments=32, rings=16):
    """Low mist (or a dust layer) lying on the ground over bounds (x0, x1, y0, y1, z0[, z1]), z0 = ground/water.

    `tiers` nested flattened ellipsoids centred on the ground (only their upper half shows) build a density that
    falls with height: `density` at the ground, about a quarter of it near `height`. `patches` smaller blobs
    scattered over the area break the layer into banks. Everything is homogeneous: cost does not grow with the
    area. Returns the objects."""
    import random
    x0, x1, y0, y1, z0 = bounds[:5]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 * 1.35, (y1 - y0) / 2 * 1.35     # the ellipse covers most of the rectangle's corners
    obs = []
    weights = {1: [1.0], 2: [0.35, 0.65], 3: [0.25, 0.3, 0.45]}.get(tiers, [1.0 / tiers] * tiers)
    for i, w in enumerate(weights):
        k = 1.0 - 0.18 * i                                     # inner tiers are also a little smaller
        obs.append(soft_volume(f"{name}_t{i}", (cx, cy, z0), (hx * k, hy * k, height * 0.5 ** i), density * w,
                               color, anisotropy, segments=segments, rings=rings))
    rnd = random.Random(seed)
    for j in range(patches):
        px, py = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
        rx, ry = rnd.uniform(0.08, 0.22) * (x1 - x0), rnd.uniform(0.08, 0.22) * (y1 - y0)
        from mathutils import Matrix
        obs.append(soft_volume(f"{name}_p{j}", (px, py, z0), (rx, ry, height * rnd.uniform(0.5, 1.1)),
                               density * rnd.uniform(0.35, 0.8), color, anisotropy,
                               rotation=Matrix.Rotation(rnd.uniform(0, 3.1416), 3, "Z"), segments=24, rings=12))
    return obs


def sun_shafts(name, bounds, sun_dir, density=0.012, color=(1.0, 0.93, 0.82), anisotropy=0.75, max_lean=2.5,
               texture=False, step=0.8, noise_scale=0.08, segments=32, rings=16):
    """Dusty air where sunlight is broken by geometry (a pit rim, a palm canopy, a crowd): the shadows draw shafts.

    An ellipsoid filling bounds (x0, x1, y0, y1, z0, z1), sheared along the sun's rays (`sun_dir`: unit vector
    towards the sun) so each horizontal slice sits under the light that reaches it: the top leans towards the
    sun, the bottom away (at most `max_lean` m sideways per m of height, for a low sun). It never grows above z1,
    so a camera rising out of the region is not veiled. texture=True adds dust (a ray-marched world-space
    noise, `step` metres per step): keep it for regions < ~120 m."""
    from mathutils import Matrix, Vector
    x0, x1, y0, y1, z0, z1 = bounds
    c = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    radii = ((x1 - x0) / 2 * 1.2, (y1 - y0) / 2 * 1.2, (z1 - z0) / 2 * 1.1)
    s = Vector(sun_dir).normalized()
    lean = Vector((s.x, s.y)) / max(s.z, 1e-3)
    if lean.length > max_lean:
        lean *= max_lean / lean.length
    shear = Matrix(((1, 0, lean.x), (0, 1, lean.y), (0, 0, 1)))     # x += lean.x * z: rays stay inside
    ob = _ellipsoid(name, c, (1, 1, 1), None, segments, rings)
    M = shear @ Matrix.Diagonal(radii)
    for v in ob.data.vertices:
        v.co = M @ v.co
    ob.data.update()
    if texture:
        m = _dusty(name, density, color, anisotropy, noise_scale, 0.7)
        if hasattr(m, "cycles"):                          # Cycles steps 1/10 of the mean size, times this rate
            dims = ob.dimensions
            m.cycles.volume_step_rate = max(0.01, step / (0.1 * (dims.x + dims.y + dims.z) / 3.0))
    else:
        m = _homogeneous(name, density, color, anisotropy)
    ob.data.materials.append(m)
    return ob
