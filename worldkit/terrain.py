"""Terrain with real relief for any scene: a base height function + landform features + keep-flat zones.

    from worldkit import terrain
    T = terrain.Terrain(base=lambda x, y: 0.0, seed=3)
    T.keep_flat(-200, 200, -200, 200)                 # built areas stay level (things placed at z = 0 stay put)
    T.quarry(-330, -200, -90, 110, depth=12)          # terraced pit with near-vertical cut faces
    T.outcrops((-900, -150, -900, 900), n=60)         # bedrock outcrops: flat-topped, steep-sided
    T.wadi([(-900, -600), (-300, -640), (260, -610)], width=20, depth=6)
    T.dunes((-2500, -700, -2500, 2500), amp=4, wavelength=120, direction=30)
    T.mounds((-260, -120, 150, 400), n=12)            # spoil heaps
    objs = T.build("terrain", (-3000, 3000, -3000, 3000), cell=8, fine=(-700, 700, -800, 800), fine_cell=2.5,
                   materials=[sand, rock, silt], classify=my_rule)
    z = T.height(x, y)                                # snap anything to the ground

Features add to the base height and fade out inside keep-flat zones (`falloff` metres). The fine mesh covers
`fine` at `fine_cell` m with a skirt; the coarse mesh covers the rest with that area cut out. Static geometry
(no adaptive subdivision), so nothing is re-tessellated per frame on the GPU.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector, noise


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


class Terrain:
    def __init__(self, base=None, seed=0):
        self.base = base or (lambda x, y: 0.0)
        self.feats = []                                       # (bbox, fn)
        self.flats = []                                       # (x0, x1, y0, y1, falloff)
        self.rnd = random.Random(seed)
        self.seed = seed

    # ---------------------------------------------------------------- masks
    def keep_flat(self, x0, x1, y0, y1, falloff=30.0):
        self.flats.append((x0, x1, y0, y1, falloff))

    def flatness(self, x, y):
        k = 0.0
        for x0, x1, y0, y1, f in self.flats:
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            d = math.hypot(dx, dy)
            if d < f:
                k = max(k, 1.0 - _smooth(d / f))
                if k >= 1.0:
                    return 1.0
        return k

    def _add(self, bbox, fn):
        self.feats.append((bbox, fn))

    # ---------------------------------------------------------------- landforms
    def quarry(self, x0, x1, y0, y1, depth=10.0, terraces=4, wall=5.0):
        """A rectangular quarry: the floor is `depth` down, reached by `terraces` steps of near-vertical cut
        faces (limestone was taken in courses), edges slightly irregular."""
        s = self.rnd.uniform(0, 100)
        step_w = wall

        def fn(x, y):
            dx = min(x - x0, x1 - x)
            dy = min(y - y0, y1 - y)
            d = min(dx, dy) + 2.5 * noise.noise(Vector((x / 23.0, y / 23.0, s)))
            if d <= 0:
                return 0.0
            k = min(terraces, d / step_w)
            n = math.floor(k)
            frac = k - n
            lip = _smooth(frac / 0.18)                       # a short, steep cut face then a flat bench
            return -depth * (n + lip) / terraces
        self._add((x0, x1, y0, y1), fn)

    def outcrops(self, area, n=40, size=(5.0, 28.0), height=(0.8, 5.0)):
        """Bedrock outcrops: flat-topped, steep-sided limestone lumps with ragged outlines."""
        for _ in range(n):
            cx, cy = self.rnd.uniform(area[0], area[1]), self.rnd.uniform(area[2], area[3])
            r, h = self.rnd.uniform(*size), self.rnd.uniform(*height)
            a, s = self.rnd.uniform(0, math.pi), self.rnd.uniform(0, 100)
            e = self.rnd.uniform(1.0, 2.2)                   # elongation

            def fn(x, y, cx=cx, cy=cy, r=r, h=h, a=a, s=s, e=e):
                u = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)
                v = -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)
                d = math.hypot(u / e, v) / r
                d += 0.35 * noise.noise(Vector((x / (r * 0.6), y / (r * 0.6), s)))
                if d >= 1.0:
                    return 0.0
                t = _smooth((1.0 - d) / 0.35)                  # steep flanks, flat top
                return h * t * (0.85 + 0.15 * noise.noise(Vector((x / 3.0, y / 3.0, s + 7))))
            self._add((cx - r * e * 1.5, cx + r * e * 1.5, cy - r * e * 1.5, cy + r * e * 1.5), fn)

    def wadi(self, points, width=18.0, depth=5.0):
        """A dry stream bed along a polyline: rounded channel, meandering, deepening downstream."""
        pts = [Vector((p[0], p[1])) for p in points]
        s = self.rnd.uniform(0, 100)
        segs = list(zip(pts[:-1], pts[1:]))
        total = sum((b - a).length for a, b in segs)
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]

        def fn(x, y):
            p = Vector((x, y))
            best, acc, along = 1e9, 0.0, 0.0
            for a, b in segs:
                ab = b - a
                L = ab.length
                t = max(0.0, min(1.0, (p - a).dot(ab) / (L * L)))
                d = (p - (a + ab * t)).length
                if d < best:
                    best, along = d, acc + t * L
                acc += L
            best += 6.0 * noise.noise(Vector((along / 60.0, s, 0.0)))   # meander
            w = width * (0.7 + 0.6 * along / total)
            if best >= w:
                return 0.0
            return -depth * (0.6 + 0.4 * along / total) * (1.0 - (best / w) ** 2)
        self._add((min(xs) - width * 2, max(xs) + width * 2, min(ys) - width * 2, max(ys) + width * 2), fn)

    def dunes(self, area, amp=4.0, wavelength=120.0, direction=30.0, edge=300.0):
        """Transverse dunes: asymmetric crests (gentle windward slope, steep lee) broken up by noise."""
        x0, x1, y0, y1 = area
        a = math.radians(direction)
        s = self.rnd.uniform(0, 100)

        def fn(x, y):
            m = min(x - x0, x1 - x, y - y0, y1 - y)
            if m <= 0:
                return 0.0
            k = _smooth(m / edge)
            u = (x * math.cos(a) + y * math.sin(a)) / wavelength
            u += 0.4 * noise.noise(Vector((x / (wavelength * 3), y / (wavelength * 3), s)))
            ph = u - math.floor(u)
            prof = ph / 0.75 if ph < 0.75 else (1.0 - ph) / 0.25        # saw-tooth: long stoss, short lee
            prof = _smooth(prof)
            mod = 0.6 + 0.4 * noise.noise(Vector((x / (wavelength * 1.7), y / (wavelength * 1.7), s + 3)))
            return amp * k * prof * mod
        self._add(area, fn)

    def mounds(self, area, n=10, radius=(8.0, 25.0), height=(1.5, 5.0)):
        """Spoil heaps / low mounds: smooth, slightly irregular."""
        for _ in range(n):
            cx, cy = self.rnd.uniform(area[0], area[1]), self.rnd.uniform(area[2], area[3])
            r, h, s = self.rnd.uniform(*radius), self.rnd.uniform(*height), self.rnd.uniform(0, 100)

            def fn(x, y, cx=cx, cy=cy, r=r, h=h, s=s):
                d = math.hypot(x - cx, y - cy) / r + 0.15 * noise.noise(Vector((x / 9.0, y / 9.0, s)))
                return h * (1.0 - _smooth(d)) if d < 1.0 else 0.0
            self._add((cx - r * 1.3, cx + r * 1.3, cy - r * 1.3, cy + r * 1.3), fn)

    def roughness(self, amp=0.35, scale=18.0, where=None):
        """Gentle undulation outside flat zones (no plane is perfectly level). where(x, y) -> bool limits it
        (e.g. not on a floodplain where fields and water sit just above the ground)."""
        s = self.rnd.uniform(0, 100)

        def fn(x, y):
            if where is not None and not where(x, y):
                return 0.0
            return amp * (noise.noise(Vector((x / scale, y / scale, s))) + 0.4 * noise.noise(Vector((x / (scale * 4), y / (scale * 4), s + 5))))
        self._add((-1e9, 1e9, -1e9, 1e9), fn)

    # ---------------------------------------------------------------- evaluation
    def relief(self, x, y):
        dz = 0.0
        for (x0, x1, y0, y1), fn in self.feats:
            if x0 <= x <= x1 and y0 <= y <= y1:
                dz += fn(x, y)
        if dz == 0.0:
            return 0.0
        return dz * (1.0 - self.flatness(x, y))

    def height(self, x, y):
        return self.base(x, y) + self.relief(x, y)

    # ---------------------------------------------------------------- meshes
    def _grid(self, name, x0, x1, y0, y1, cell, hole=None, skirt=0.0, materials=None, classify=None):
        nx, ny = max(1, int(round((x1 - x0) / cell))), max(1, int(round((y1 - y0) / cell)))
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=nx, y_segments=ny, size=0.5)
        for v in bm.verts:
            x = x0 + (v.co.x + 0.5) * (x1 - x0)
            y = y0 + (v.co.y + 0.5) * (y1 - y0)
            v.co = (x, y, self.height(x, y))
        if hole:
            hx0, hx1, hy0, hy1 = hole
            inside = [f for f in bm.faces if hx0 < f.calc_center_median().x < hx1 and hy0 < f.calc_center_median().y < hy1]
            bmesh.ops.delete(bm, geom=inside, context="FACES")
        if skirt > 0:                                         # hide the seam with the coarse mesh
            edges = [e for e in bm.edges if e.is_boundary]
            ret = bmesh.ops.extrude_edge_only(bm, edges=edges)
            for v in [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]:
                v.co.z -= skirt
        bm.normal_update()
        for f in bm.faces:
            f.smooth = True
            if classify:
                c = f.calc_center_median()
                f.material_index = classify(c.x, c.y, c.z, f.normal)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for m in materials or []:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def build(self, name, area, cell=8.0, fine=None, fine_cell=2.5, materials=None, classify=None):
        """Meshes for `area` (x0, x1, y0, y1): a coarse grid and, if `fine` is given, a fine grid there.
        classify(x, y, z, normal) -> material index."""
        objs = [self._grid(name, *area, cell, hole=fine, materials=materials, classify=classify)]
        if fine:
            objs.append(self._grid(name + "_fine", *fine, fine_cell, skirt=1.5, materials=materials, classify=classify))
        print(f"TERRAIN {name}: {len(self.feats)} features, {len(self.flats)} flat zones, "
              f"{sum(len(o.data.polygons) for o in objs)} faces", flush=True)
        return objs


# ---------------------------------------------------------------- one blended material for the whole terrain
def blend_material(name, layers, res="2k"):
    """Smoothly blended terrain material (no per-face edges): the first layer is the base, each next layer is
    mixed in by its mask. Layer keys: asset (Poly Haven texture), tile (m), tint, tint_mix, bright, sat,
    rough_add, mask = ("slope", nz_start, nz_full) | ("below", z_start, z_full) | ("noise", scale, lo, hi),
    jitter (noise on the mask edge), macro (large tonal patches), ripples (wind-ripple bump, for sand)."""
    from . import polyhaven as ph
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]
    coord = N.new("ShaderNodeTexCoord").outputs["Object"]
    geo = N.new("ShaderNodeNewGeometry")

    def noise_fac(scale, detail=4.0):
        n = N.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        L.new(coord, n.inputs["Vector"])
        return n.outputs["Fac"]

    def mrange(v, a, bb):
        n = N.new("ShaderNodeMapRange")
        n.inputs["From Min"].default_value = a
        n.inputs["From Max"].default_value = bb
        L.new(v, n.inputs["Value"])
        return n.outputs["Result"]

    def add(a, c):
        n = N.new("ShaderNodeMath")
        n.operation = "ADD"
        L.new(a, n.inputs[0])
        if isinstance(c, float):
            n.inputs[1].default_value = c
        else:
            L.new(c, n.inputs[1])
        return n.outputs[0]

    def mixer(kind, fac, a, c):
        n = N.new("ShaderNodeMix")
        n.data_type = kind
        ia, ib, out = {"RGBA": (6, 7, 2), "FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1)}[kind]
        L.new(fac, n.inputs["Factor"])
        L.new(a, n.inputs[ia])
        L.new(c, n.inputs[ib])
        return n.outputs[out]

    def layer_nodes(ly):
        return ph.box_layer(nt, ly["asset"], ly.get("tile", 2.0), res, tint=ly.get("tint", (1, 1, 1)), tint_mix=ly.get("tint_mix", 0.0),
                            bright=ly.get("bright", 1.0), sat=ly.get("sat", 1.0), rough_add=ly.get("rough_add", 0.0), coord=coord)
    base = layers[0]
    col, rough, nor = layer_nodes(base)
    if base.get("macro"):
        tone = N.new("ShaderNodeValToRGB")
        tone.color_ramp.elements[0].position = 0.35
        tone.color_ramp.elements[0].color = (0.82, 0.73, 0.60, 1)
        tone.color_ramp.elements[1].position = 0.65
        tone.color_ramp.elements[1].color = (1.04, 0.98, 0.88, 1)
        L.new(noise_fac(0.018), tone.inputs["Fac"])
        m = N.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = "MULTIPLY"
        m.inputs["Factor"].default_value = 0.85
        L.new(col, m.inputs[6])
        L.new(tone.outputs["Color"], m.inputs[7])
        col = m.outputs[2]
    ripple_mask = None
    for ly in layers[1:]:
        c2, r2, n2 = layer_nodes(ly)
        kind = ly["mask"][0]
        jit = ly.get("jitter", 0.08)
        if kind == "slope":
            sep = N.new("ShaderNodeSeparateXYZ")
            L.new(geo.outputs["Normal"], sep.inputs[0])
            v = add(sep.outputs["Z"], _scaled(nt, add(noise_fac(0.35), -0.5), jit))
            m = mrange(v, ly["mask"][1], ly["mask"][2])
        elif kind == "below":
            sep = N.new("ShaderNodeSeparateXYZ")
            L.new(geo.outputs["Position"], sep.inputs[0])
            v = add(sep.outputs["Z"], _scaled(nt, add(noise_fac(0.05), -0.5), jit * 10))
            m = mrange(v, ly["mask"][1], ly["mask"][2])
        else:
            m = mrange(noise_fac(ly["mask"][1]), ly["mask"][2], ly["mask"][3])
        col = mixer("RGBA", m, col, c2)
        if rough is not None and r2 is not None:
            rough = mixer("FLOAT", m, rough, r2)
        if nor is not None and n2 is not None:
            nor = mixer("VECTOR", m, nor, n2)
        ripple_mask = m if ripple_mask is None else add(ripple_mask, m)
    L.new(col, b.inputs["Base Color"])
    if rough is not None:
        L.new(rough, b.inputs["Roughness"])
    if base.get("ripples"):
        wv = N.new("ShaderNodeTexWave")
        wv.bands_direction = "X"
        wv.inputs["Scale"].default_value = 4.5
        wv.inputs["Distortion"].default_value = 9.0
        wv.inputs["Detail"].default_value = 3.0
        L.new(coord, wv.inputs["Vector"])
        h = wv.outputs["Fac"]
        if ripple_mask is not None:                            # ripples only on the base (sand) layer
            inv = N.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.use_clamp = True
            inv.inputs[0].default_value = 1.0
            L.new(ripple_mask, inv.inputs[1])
            h = _scaled(nt, h, None, inv.outputs[0])
        h = add(_scaled(nt, h, 0.6), _scaled(nt, noise_fac(0.6), 0.8))
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.45
        bp.inputs["Distance"].default_value = 0.03
        L.new(h, bp.inputs["Height"])
        if nor is not None:
            L.new(nor, bp.inputs["Normal"])
        nor = bp.outputs["Normal"]
    if nor is not None:
        L.new(nor, b.inputs["Normal"])
    return mat


def _scaled(nt, v, k, sock=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = "MULTIPLY"
    nt.links.new(v, n.inputs[0])
    if sock is not None:
        nt.links.new(sock, n.inputs[1])
    else:
        n.inputs[1].default_value = k
    return n.outputs[0]
