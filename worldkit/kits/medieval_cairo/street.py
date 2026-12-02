"""Street pieces of medieval Cairo that tell the viewer where they are: a Mamluk minaret (the city's skyline cue).

    from worldkit.kits.medieval_cairo import street
    street.minaret("minaret", (9.0, 62.0, 0.0), height=42.0, seed=5)     # origin = centre of its base
    street.ground("street", (-30, 30, -40, 2))                           # packed-earth street over the area

A Mamluk minaret (14th-15th c., e.g. al-Mardani, Qaytbay): a square shaft, an octagonal second stage, a round third
stage, each topped by a balcony on a corbelled (muqarnas-like) ring, then an open pavilion and a bulb finial.
Built from a few closed meshes in the kit's "rough" / "white" stone materials (configure(pbr=...) like the wall);
seen from the street, behind the roofs, it reads at any distance from 30 m to 300 m.
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

from .wall import _mat


def _prism(bm, sides, r0, r1, z0, z1, rot=0.0):
    """A closed prism (sides >= 3) from radius r0 at z0 to r1 at z1 (circumradius), rotated by rot."""
    ring = []
    for z, r in ((z0, r0), (z1, r1)):
        ring.append([bm.verts.new((r * math.cos(rot + 2 * math.pi * k / sides), r * math.sin(rot + 2 * math.pi * k / sides), z))
                     for k in range(sides)])
    for k in range(sides):
        a, b = k, (k + 1) % sides
        bm.faces.new((ring[0][a], ring[0][b], ring[1][b], ring[1][a]))
    bm.faces.new(list(reversed(ring[0])))
    bm.faces.new(ring[1])


def minaret(name, origin=(0.0, 0.0, 0.0), height=40.0, width=None, seed=1, material="rough", trim="white"):
    """A Mamluk minaret standing at `origin` (centre of its base), `height` m to the finial tip. Returns its root."""
    rnd = random.Random(seed)
    w = width or height * 0.12                       # square shaft side
    h1, h2, h3 = height * 0.42, height * 0.24, height * 0.14     # square, octagonal, round stages
    body, deco = bmesh.new(), bmesh.new()
    z = 0.0
    _prism(body, 4, w / math.sqrt(2), w / math.sqrt(2), z, z + h1, math.pi / 4)        # square shaft
    z += h1
    _prism(deco, 4, w / math.sqrt(2) * 1.02, w * 0.78, z, z + 0.9, math.pi / 4)          # corbelled transition
    _prism(deco, 16, w * 0.80, w * 0.80, z + 0.9, z + 1.25)                              # first balcony
    z += 1.25
    r2 = w * 0.48
    _prism(body, 8, r2, r2 * 0.97, z, z + h2, math.pi / 8)                               # octagonal stage
    z += h2
    _prism(deco, 16, r2 * 1.02, r2 * 1.45, z, z + 0.8)                                   # corbel ring
    _prism(deco, 16, r2 * 1.48, r2 * 1.48, z + 0.8, z + 1.1)                             # second balcony
    z += 1.1
    r3 = r2 * 0.78
    _prism(body, 16, r3, r3 * 0.96, z, z + h3)                                           # round stage
    z += h3
    _prism(deco, 16, r3 * 1.02, r3 * 1.4, z, z + 0.6)
    z += 0.6
    for k in range(8):                                                                   # open pavilion: 8 posts
        a = 2 * math.pi * k / 8
        cx, cy = r3 * 0.85 * math.cos(a), r3 * 0.85 * math.sin(a)
        bmp = bmesh.new()
        _prism(bmp, 4, 0.16, 0.16, z, z + height * 0.06, math.pi / 4)
        bmesh.ops.translate(bmp, verts=bmp.verts, vec=(cx, cy, 0.0))
        me = bpy.data.meshes.new("tmp")
        bmp.to_mesh(me)
        bmp.free()
        body.from_mesh(me)
        bpy.data.meshes.remove(me)
    z += height * 0.06
    _prism(body, 16, r3 * 0.95, r3 * 0.95, z, z + 0.35)                                  # pavilion roof slab
    z += 0.35
    tip = height - z
    bulb = bmesh.new()                                                                   # the bulb finial
    bmesh.ops.create_uvsphere(bulb, u_segments=16, v_segments=10, radius=1.0)
    rb = r3 * 0.7
    for v in bulb.verts:
        k = 1.0 - 0.45 * max(0.0, v.co.z)                                                # onion: narrower on top
        v.co = Vector((v.co.x * rb * k, v.co.y * rb * k, z + rb * 0.9 + v.co.z * rb * 1.1))
    me = bpy.data.meshes.new("tmp")
    bulb.to_mesh(me)
    bulb.free()
    body.from_mesh(me)
    bpy.data.meshes.remove(me)
    _prism(deco, 6, 0.07, 0.05, z + rb * 1.9, max(z + rb * 2.0, z + tip), rnd.uniform(0, 1))   # finial rod
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for part, bm, key in (("body", body, material), ("trim", deco, trim)):
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new(f"{name}_{part}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(_mat(key, f"cairo_{key}"))
        ob = bpy.data.objects.new(f"{name}_{part}", me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = root
        ob["wk_class"] = "monument"
    root.matrix_world = Matrix.Translation(Vector(origin))
    return root


def ground(name, area, z=0.012, cell=1.0, relief=0.03, seed=1, material="street"):
    """The street surface over `area` (x0, x1, y0, y1): packed, trodden earth with a few centimetres of relief
    (wheel ruts and footpaths are not modelled), in the kit's "street" material (CONFIG; configure(street=...)),
    just above the scene's ground plane. A city street never shows the desert's wind ripples. Returns the object."""
    from mathutils import noise
    x0, x1, y0, y1 = area
    nx, ny = max(1, int((x1 - x0) / cell)), max(1, int((y1 - y0) / cell))
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=nx, y_segments=ny, size=0.5)
    off = Vector((seed * 13.1, seed * 7.7, 0.0))
    for v in bm.verts:
        x, y = x0 + (v.co.x + 0.5) * (x1 - x0), y0 + (v.co.y + 0.5) * (y1 - y0)
        v.co = (x, y, z + relief * noise.noise(Vector((x / 6.0, y / 6.0, 0.0)) + off))
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_mat(material, f"mc_{material}"))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["wk_class"] = "ground"
    return ob
