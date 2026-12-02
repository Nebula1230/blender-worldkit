"""Workers' town (after the excavated town at Heit el-Ghurab): mud-brick or plastered houses with door
openings and wooden lintels, roofs of palm logs and packed mud with a parapet and protruding beams, window
slits, walled yards, stairs to the roofs and roof clutter; courtyard bakeries with domed ovens, stacks of
bell-shaped bread moulds, storage jars and smoke; long galleries (barracks).

    del TOWN_PROPS[:]
    town(cx, cy, rows=6, cols=7, seed=0, smoke=my_smoke)      # house = house() (detailed) by default
    galleries(cx - 52, cy + 22, random.Random(1))
    scatter_town_props("townprops")                            # the props house()/galleries() collected

smoke(name, loc, height=) is the project's smoke column (None: no smoke over the ovens).
"""
import math
import random

import bmesh
import bpy

from ._base import VSETS, add_box, emission, mesh_obj
from .boats import cyl
from .materials import jar_clay, mudbrick, plaster, roof_mud, rough_wood
from .proplib import props, scatter_place

TOWN_PROPS = []                   # instance points collected by house() and galleries(), scattered by the caller


def house_shell(name, x, y, w, d, h, rnd, door_side=-1):
    """One mud-brick house as a single mesh: four walls with a door gap, a roof slab, a parapet."""
    t = 0.45
    bm = bmesh.new()
    x0, x1, y0, y1 = x - w / 2, x + w / 2, y - d / 2, y + d / 2
    add_box(bm, x0, x1, y1 - t, y1, 0, h)                    # back wall
    add_box(bm, x0, x0 + t, y0, y1, 0, h)                    # side walls
    add_box(bm, x1 - t, x1, y0, y1, 0, h)
    dw = 1.0                                                  # front wall with a door opening
    dx = x + rnd.uniform(-w / 2 + 1.2, w / 2 - 1.2 - dw)
    add_box(bm, x0, dx, y0, y0 + t, 0, h)
    add_box(bm, dx + dw, x1, y0, y0 + t, 0, h)
    add_box(bm, dx, dx + dw, y0, y0 + t, 2.0, h)             # wall above the lintel
    n_wall = len(bm.faces)
    add_box(bm, x0, x1, y0, y1, h, h + 0.25)                 # roof: palm logs under packed mud
    add_box(bm, x0, x1, y0, y0 + 0.25, h + 0.25, h + 0.55)   # parapet
    add_box(bm, x0, x1, y1 - 0.25, y1, h + 0.25, h + 0.55)
    add_box(bm, x0, x0 + 0.25, y0, y1, h + 0.25, h + 0.55)
    add_box(bm, x1 - 0.25, x1, y0, y1, h + 0.25, h + 0.55)
    for i, f in enumerate(bm.faces):
        f.material_index = 0 if i < n_wall else 2
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(plaster() if rnd.random() < 0.45 else mudbrick())
    me.materials.append(mudbrick())
    me.materials.append(roof_mud())
    wood = rough_wood()
    cyl(name + "_lintel", (dx - 0.25, y0 + t / 2, 2.08), (dx + dw + 0.25, y0 + t / 2, 2.08), 0.09, wood)
    for k in range(rnd.randint(3, 5)):                        # roof beams sticking out of the front wall
        bx = x0 + 0.6 + k * (w - 1.2) / 4
        cyl(name + f"_beam{k}", (bx, y0 - 0.35, h + 0.12), (bx, y0 + 0.8, h + 0.12), 0.08, wood, verts=8)
    dark = bpy.data.materials.get("doorway") or emission("doorway", (0.0, 0.0, 0.0), 0.0)
    for k in range(rnd.randint(1, 2)):                        # window slits high on the side wall
        bm = bmesh.new()
        wy = y0 + 1.0 + k * 2.0
        add_box(bm, x1 - 0.02, x1 + 0.01, wy, wy + 0.5, h - 0.9, h - 0.65)
        me = bpy.data.meshes.new(name + "_win")
        bm.to_mesh(me)
        bm.free()
        wo = bpy.data.objects.new(name + "_win", me)
        bpy.context.scene.collection.objects.link(wo)
        me.materials.append(dark)
    return ob


def house(name, x, y, w, d, h, rnd, door_side=-1, shell=None):
    """house_shell (or `shell`) + a walled yard, a stair to the roof, roof clutter and things by the door
    (instance points appended to TOWN_PROPS)."""
    ob = (shell or house_shell)(name, x, y, w, d, h, rnd, door_side)
    x0, x1, y0, y1 = x - w / 2, x + w / 2, y - d / 2, y + d / 2
    mat = ob.data.materials[0]
    bm = bmesh.new()
    yd = min(3.2, 11.0 - d - 0.8)
    if yd > 1.3 and rnd.random() < 0.6:                            # a walled yard in front of the door
        g = rnd.uniform(x0 + 0.6, x1 - 1.6)
        add_box(bm, x0, g, y0 - yd, y0 - yd + 0.35, 0, 1.7)
        add_box(bm, g + 1.0, x1, y0 - yd, y0 - yd + 0.35, 0, 1.7)
        add_box(bm, x0, x0 + 0.35, y0 - yd, y0, 0, 1.7)
        add_box(bm, x1 - 0.35, x1, y0 - yd, y0, 0, 1.7)
    if rnd.random() < 0.4:                                         # stair up to the roof along the east wall
        n = int(h / 0.28)
        for k in range(n):
            add_box(bm, x1, x1 + 0.85, y1 - 0.5 - (k + 1) * 0.3, y1 - 0.5 - k * 0.3, 0, (k + 1) * 0.28)
    if bm.faces:
        o = mesh_obj(name + "_yard", bm, mat)
        o["detailed"] = 0
    else:
        bm.free()
    _, K = props()
    pr = TOWN_PROPS
    for _ in range(rnd.randint(1, 4)):                             # roof clutter
        kind = rnd.choice(("jar", "basket", "mat", "brush", "mould", "bowl"))
        if kind in K:
            s = rnd.uniform(0.8, 1.2)
            pr.append((rnd.uniform(x0 + 0.6, x1 - 0.6), rnd.uniform(y0 + 0.6, y1 - 0.6), h + 0.25, 0, 0, rnd.uniform(0, 6.28), s, s, s, rnd.choice(K[kind])))
    if "headrest" in K and rnd.random() < 0.3:                     # a headrest left on the roof (people slept up there)
        pr.append((rnd.uniform(x0 + 0.8, x1 - 0.8), rnd.uniform(y0 + 0.8, y1 - 0.8), h + 0.25, 0, 0, rnd.uniform(0, 6.28), 1, 1, 1,
                   rnd.choice(K["headrest"])))
    for _ in range(rnd.randint(0, 3)):                             # by the door
        kind = rnd.choice(("jar", "basket", "bowl", "mould"))
        if kind in K:
            s = rnd.uniform(0.9, 1.3)
            pr.append((rnd.uniform(x0 + 0.3, x1 - 0.3), y0 - rnd.uniform(0.4, 1.2), 0.0, 0, 0, rnd.uniform(0, 6.28), s, s, s, rnd.choice(K[kind])))
    return ob


def jar(name, loc, s=1.0):
    """A big storage jar (single mesh, fired clay)."""
    prof = [(0.0, 0.0), (0.12, 0.0), (0.22, 0.18), (0.24, 0.36), (0.16, 0.55), (0.09, 0.62), (0.11, 0.66), (0.0, 0.66)]
    bm = bmesh.new()
    rows = [[bm.verts.new((r * s * math.cos(2 * math.pi * k / 16), r * s * math.sin(2 * math.pi * k / 16), z * s)) for k in range(16)]
            for r, z in prof]
    for a, b in zip(rows[:-1], rows[1:]):
        for k in range(16):
            bm.faces.new((a[k], a[(k + 1) % 16], b[(k + 1) % 16], b[k]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    me.materials.append(jar_clay())
    for p in me.polygons:
        p.use_smooth = True
    return o


def bakery(name, x, y, rnd, smoke=None):
    """Courtyard bakery: domed ovens, stacks of bell-shaped bread moulds, jars, smoke."""
    clay = mudbrick()
    for k in range(rnd.randint(1, 2)):
        ox, oy = x + k * 1.8, y
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(ox, oy, 0.0), segments=20, ring_count=10)
        o = bpy.context.object
        o.name = f"{name}_oven{k}"
        o.scale = (1.0, 1.0, 0.85)
        o.data.materials.append(clay)
        if smoke is not None:
            smoke(f"{name}_smoke{k}", (ox, oy, 0.7), height=14.0)
    mould = bpy.data.materials.get("jar_clay")
    for k in range(rnd.randint(3, 6)):                        # bread moulds (bedja), stacked upside down
        bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.16, radius2=0.08, depth=0.28,
                                        location=(x - 1.4 + rnd.uniform(-0.3, 0.3), y + 1.0 + rnd.uniform(-0.3, 0.3), 0.14 + 0.2 * (k % 3)))
        c = bpy.context.object
        c.name = f"{name}_mould{k}"
        if mould:
            c.data.materials.append(mould)
    for k in range(rnd.randint(2, 4)):
        jar(f"{name}_jar{k}", (x + 2.6 + k * 0.55, y + rnd.uniform(-0.6, 0.6), 0.0), rnd.uniform(0.8, 1.2))


def town(cx, cy, rows=6, cols=7, seed=0, smoke=None, house=None):
    """A grid of houses (11 m pitch) from (cx, cy), some with a bakery, some with a jar by the door."""
    build = house or globals()["house"]
    rnd = random.Random(seed + 77)
    for r in range(rows):
        for c in range(cols):
            w, d, h = rnd.uniform(5, 9), rnd.uniform(5, 9), rnd.uniform(2.6, 3.8)
            x, y = cx + c * 11 + rnd.uniform(-1, 1), cy + r * 11 + rnd.uniform(-1, 1)
            build(f"house{r}{c}", x, y, w, d, h, rnd)
            if rnd.random() < 0.22:
                bakery(f"bakery{r}{c}", x + w / 2 + 1.2, y - d / 2 - 1.5, rnd, smoke)
            elif rnd.random() < 0.3:
                jar(f"jar{r}{c}", (x - w / 2 - 0.6, y - d / 2 - 0.6, 0), rnd.uniform(0.9, 1.3))


def galleries(x0, y, rnd, n=6, pitch=6.3, w=4.8, d=34.0, h=3.3, spread=1.8, shell=None, hatch_every=6.5):
    """n long galleries (barracks) side by side from x0, centred on y; jars and baskets by each door (south).
    Their long roofs are used like any roof (camps.roof: clutter by area, sun shelters) and lit by roof hatches
    every `hatch_every` m: from the air a bare 34 m roof plate in its parapet read as a tennis court (preview
    audit DEFG-42)."""
    from ... import camps
    _, K = props()
    dark = bpy.data.materials.get("doorway") or emission("doorway", (0.0, 0.0, 0.0), 0.0)
    for i in range(n):
        x = x0 + i * pitch
        (shell or house_shell)(f"gallery{i}", x, y, w, d, h, rnd)
        for _ in range(5):
            s = rnd.uniform(0.9, 1.3)
            TOWN_PROPS.append((x + rnd.uniform(-spread, spread), y - d / 2 - rnd.uniform(0.5, 2.0), 0.0, 0, 0, rnd.uniform(0, 6.28), s, s, s,
                               rnd.choice(K["jar"] + K["basket"])))
        TOWN_PROPS.extend(camps.roof((x - w / 2, x + w / 2, y - d / 2, y + d / 2), h + 0.25, rnd, K))
        if hatch_every:
            bm = bmesh.new()
            k = int(d // hatch_every)
            for j in range(k):
                yh = y - d / 2 + (j + 0.5) * d / k + rnd.uniform(-0.6, 0.6)
                add_box(bm, x - 0.45, x + 0.45, yh - 0.6, yh + 0.6, h + 0.25, h + 0.27)
            if bm.faces:
                mesh_obj(f"gallery{i}_hatches", bm, dark)
            else:
                bm.free()


def scatter_town_props(name):
    """Place what house() and galleries() collected (one instancer per cell); returns the count."""
    if TOWN_PROPS:
        scatter_place(name, VSETS["props"], list(TOWN_PROPS))
    return len(TOWN_PROPS)
