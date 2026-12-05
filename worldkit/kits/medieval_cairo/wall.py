"""A medieval masonry wall with reused (spolia) blocks: courses of rough limestone of varying heights, a few large
smooth white casing blocks set in, lime mortar behind, an optional pointed-arch doorway, weathering."""
import random

import bmesh
import bpy
from mathutils import Matrix, Vector
from worldkit.modeling import tag as _tag_asset  # noqa: E402  (asset stage: live deepening)

CONFIG = {"pbr": None, "res": "2k",
          # textures without their own block pattern (each mesh stone is already a block)
          "rough": ("worn_rock_natural_01", 1.2, dict(tint=(0.93, 0.84, 0.68), tint_mix=0.5, bright=1.15, sat=0.7)),
          "white": ("sandstone_cracks", 1.4, dict(tint=(1.0, 0.97, 0.90), tint_mix=0.6, bright=1.35, sat=0.5)),
          "mortar": ("white_rough_plaster", 1.0, dict(tint=(0.86, 0.74, 0.56), tint_mix=0.7, bright=1.0, sat=0.8)),   # beige lime
          # the street: packed dry earth trodden flat (never the desert's wind-rippled sand)
          "street": ("brown_mud_dry", 2.2, dict(tint=(0.80, 0.70, 0.56), tint_mix=0.5, bright=1.0, sat=0.7))}


def configure(**kw):
    for k, v in kw.items():
        if k not in CONFIG:
            raise KeyError(f"medieval_cairo.configure: unknown key {k!r}")
        CONFIG[k] = v


def _mat(key, name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    asset, tile, kw = CONFIG[key]
    try:
        if CONFIG["pbr"] is not None:
            return CONFIG["pbr"](name, asset, tile, **kw)
        from ... import polyhaven
        return polyhaven.box_material(name, asset, tile=tile, res=CONFIG["res"], **kw)
    except Exception as e:                                # offline: a plain material keeps the build going
        print(f"[medieval_cairo] {name}: texture skipped ({type(e).__name__}: {e})", flush=True)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        rgb = kw.get("tint", (0.8, 0.75, 0.65))
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
        return m


def _stone_bm(bm, x0, x1, z0, z1, depth, rnd, rough=True, y_off=0.0):
    """One stone: a box from x0..x1, z0..z1, protruding to y = -depth (front at -Y), jittered and bevelled."""
    jit = 0.02 if rough else 0.004
    vs = []
    for (x, z) in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
        for y in (-depth + y_off, 0.15):
            vs.append(bm.verts.new((x + rnd.uniform(-jit, jit), y + (rnd.uniform(-jit, jit) if y < 0 else 0),
                                    z + rnd.uniform(-jit, jit))))
    f = lambda *i: bm.faces.new([vs[k] for k in i])        # noqa: E731
    faces = [f(0, 2, 4, 6), f(1, 7, 5, 3), f(0, 1, 3, 2), f(4, 5, 7, 6), f(0, 6, 7, 1), f(2, 3, 5, 4)]
    return faces


def wall(name, length=12.0, height=6.0, origin=(0.0, 0.0, 0.0), facing=0.0, seed=1, spolia=0.10,
         hero_at=(0.5, 0.4), hero_size=(1.3, 0.85), arch=None, thickness=0.9, hero_clear=1.4):
    """Build the wall in its own frame (x along the wall, front face toward -Y, z up), then place it at `origin`
    turned by `facing` (radians about Z). spolia: share of the face made of reused white casing blocks.
    hero_at: (u, v) in 0..1 of the wall where one casing block of hero_size (length, height) is set; returns
    (root empty, hero block object). hero_clear: no other reused casing block within this many metres of the hero
    (preview: white spolia beside it shared its tint and diluted "this one is ours"; worldkit.hero.qa hero_lookalike)."""
    rnd = random.Random(seed)
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    rough_m, white_m, mortar_m = _mat("rough", "mc_rough_stone"), _mat("white", "mc_casing_reused"), _mat("mortar", "mc_lime_mortar")
    hx = hero_at[0] * length - hero_size[0] / 2
    hz = max(0.3, hero_at[1] * height - hero_size[1] / 2)
    hero_box = (hx, hx + hero_size[0], hz, hz + hero_size[1])

    def in_arch(x, z):
        if not arch:
            return False
        cx, w, h = arch["at"] * length, arch["width"], arch["height"]
        if abs(x - cx) > w / 2:
            return False
        spring = h - w / 2                                   # a pointed (two-centred) arch
        if z <= spring:
            return True
        r = w * 0.8
        for sgn in (-1, 1):
            c = Vector((cx + sgn * (r - w / 2), spring))
            if (Vector((x, z)) - c).length > r:
                return False
        return True

    bm_rough, bm_white = bmesh.new(), bmesh.new()
    n_rough = n_white = 0
    z = 0.0
    while z < height - 0.05:
        h = min(height - z, rnd.uniform(0.28, 0.55))
        x = rnd.uniform(-0.3, 0.0)
        while x < length:
            L = rnd.uniform(0.35, 0.95)
            x1 = min(length, x + L)
            xc, zc = (x + x1) / 2, z + h / 2
            hb = hero_box
            g = 0.012                                        # a mortar joint around the hero, as between stones
            overlaps_hero = not (x1 <= hb[0] - g or x >= hb[1] + g or z + h <= hb[2] - g or z >= hb[3] + g)
            if overlaps_hero and not in_arch(xc, zc):        # dress the stone around the hero (no oversized socket)
                for (a0, a1, b0, b1) in ((x, hb[0] - g, z, z + h), (hb[1] + g, x1, z, z + h),
                                         (max(x, hb[0] - g), min(x1, hb[1] + g), z, hb[2] - g),
                                         (max(x, hb[0] - g), min(x1, hb[1] + g), hb[3] + g, z + h)):
                    a0, a1, b0, b1 = max(a0, x), min(a1, x1), max(b0, z), min(b1, z + h)
                    if a1 - a0 > 0.1 and b1 - b0 > 0.08:
                        _stone_bm(bm_rough, a0 + 0.01, a1 - 0.01, b0 + 0.01, b1 - 0.01, rnd.uniform(0.02, 0.05), rnd)
                        n_rough += 1
            elif not in_arch(xc, zc):
                near_hero = not (x1 <= hb[0] - hero_clear or x >= hb[1] + hero_clear or z + h <= hb[2] - hero_clear
                                 or z >= hb[3] + hero_clear)
                if rnd.random() < spolia and h > 0.38 and not near_hero:   # a reused casing block: bigger, smooth, white
                    W = min(length - x, rnd.uniform(0.9, 1.5))
                    if not (x + W <= hb[0] - g or x >= hb[1] + g or z + h <= hb[2] - g or z >= hb[3] + g):
                        W = max(0.35, hb[0] - g - x)            # never over the hero
                    if not (z + h <= hb[2] - hero_clear or z >= hb[3] + hero_clear) and x < hb[0] - hero_clear:
                        W = min(W, max(0.35, hb[0] - hero_clear - x))   # nor into its clear zone
                    _stone_bm(bm_white, x + 0.015, x + W - 0.015, z + 0.015, z + h - 0.015, rnd.uniform(0.02, 0.05), rnd, rough=False)
                    n_white += 1
                    x1 = x + W
                else:
                    _stone_bm(bm_rough, x + 0.02, x1 - 0.02, z + 0.02, z + h - 0.02, rnd.uniform(0.03, 0.09), rnd)
                    n_rough += 1
            x = x1
        z += h
    objs = []
    for bm, m, nm in ((bm_rough, rough_m, name + "_stones"), (bm_white, white_m, name + "_spolia")):
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new(nm)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        o = bpy.data.objects.new(nm, me)
        bpy.context.scene.collection.objects.link(o)
        o.parent = root
        o["detailed"] = 1
        objs.append(o)
    # mortar and core: one slab behind the stones (with the doorway cut through it as a dark recess)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = (v.co.x + 0.5) * length
        v.co.y = v.co.y * thickness + thickness / 2 - 0.005
        v.co.z = (v.co.z + 0.5) * height
    me = bpy.data.meshes.new(name + "_core")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mortar_m)
    core = bpy.data.objects.new(name + "_core", me)
    bpy.context.scene.collection.objects.link(core)
    core.parent = root
    if arch:
        cx, w, h = arch["at"] * length, arch["width"], arch["height"]
        door = bpy.data.meshes.new(name + "_door")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x = cx + v.co.x * w
            v.co.y = v.co.y * 0.3 + 0.01
            v.co.z = (v.co.z + 0.5) * (h - w * 0.2)
        bm.to_mesh(door)
        bm.free()
        dm = bpy.data.materials.get("mc_door_shadow") or bpy.data.materials.new("mc_door_shadow")
        dm.use_nodes = True
        dm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.03, 0.025, 0.02, 1)
        door.materials.append(dm)
        do = bpy.data.objects.new(name + "_door", door)
        bpy.context.scene.collection.objects.link(do)
        do.parent = root
    # the hero: one reused casing block, its old face out
    L, H = hero_size
    bm = bmesh.new()
    _stone_bm(bm, -L / 2, L / 2, 0.0, H, 0.06, rnd, rough=False)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.012, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name + "_hero")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(white_m)
    hero = bpy.data.objects.new(name + "_hero", me)
    bpy.context.scene.collection.objects.link(hero)
    hero.parent = root
    hero.location = ((hero_box[0] + hero_box[1]) / 2, 0.0, hero_box[2])
    hero["detailed"] = 1
    hero["dims"] = (L, 0.12, H)
    root.matrix_world = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(facing, 4, "Z")
    print(f"[medieval_cairo] {name}: {length:.0f} x {height:.0f} m, {n_rough} stones, {n_white} reused casing blocks"
          + (", doorway" if arch else ""), flush=True)
    _tag_asset(root, "medieval_cairo.wall")
    return root, hero

