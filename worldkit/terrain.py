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

Real elevation data (see "DEM" below): `DEM.from_files(...)` turns GeoTIFF / SRTM .hgt tiles into a height
function in scene metres; `blend_heights` puts the procedural terrain in the near field and the DEM beyond.

Features add to the base height and fade out inside keep-flat zones (`falloff` metres). The fine mesh covers
`fine` at `fine_cell` m with a skirt; the coarse mesh covers the rest with that area cut out. Static geometry
(no adaptive subdivision), so nothing is re-tessellated per frame on the GPU.
"""
import math
import os
import random

try:                                                          # the DEM fetch CLI runs outside Blender
    import bmesh
    import bpy
    from mathutils import Vector, noise
except ImportError:
    bmesh = bpy = Vector = noise = None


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
    jitter (noise on the mask edge), macro (large tonal patches + mid-scale breakup), ripples (wind-ripple bump,
    for sand), antitile (default True: two rotated samples blended by noise, no visible repeat)."""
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

    def one(ly, co):
        return ph.box_layer(nt, ly["asset"], ly.get("tile", 2.0), res, tint=ly.get("tint", (1, 1, 1)), tint_mix=ly.get("tint_mix", 0.0),
                            bright=ly.get("bright", 1.0), sat=ly.get("sat", 1.0), rough_add=ly.get("rough_add", 0.0), coord=co)

    def layer_nodes(ly):
        """One layer; antitile (default on): the texture sampled twice, the second copy rotated and shifted, the two
        blended by slow noise, so a scan tiled over hundreds of metres never shows its repeat (a cliff read as
        a tiled brick wall)."""
        a = one(ly, coord)
        if not ly.get("antitile", True):
            return a
        rot = N.new("ShaderNodeVectorRotate")
        rot.rotation_type = "Z_AXIS"
        rot.inputs["Angle"].default_value = 0.83 + 0.37 * len(N) % 1.0
        L.new(coord, rot.inputs["Vector"])
        sh = N.new("ShaderNodeVectorMath")
        sh.inputs[1].default_value = (37.3 * ly.get("tile", 2.0), 11.9 * ly.get("tile", 2.0), 5.1)
        L.new(rot.outputs["Vector"], sh.inputs[0])
        bb = one(ly, sh.outputs["Vector"])
        t = ly.get("tile", 2.0)
        w = mrange(noise_fac(0.9 / max(t, 0.5), 3.0), 0.42, 0.58)
        outs = []
        for xa, xb, kind in zip(a, bb, ("RGBA", "FLOAT", "VECTOR")):
            outs.append(None if xa is None or xb is None else mixer(kind, w, xa, xb))
        return tuple(outs)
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
        # mid-scale breakup (3-8 m): gravel spreads, wind-sorted paler sand, so ground seen from 20-200 m is never
        # one flat colour between the texture's grain and the 50 m patches
        mid = N.new("ShaderNodeValToRGB")
        mid.color_ramp.elements[0].position = 0.3
        mid.color_ramp.elements[0].color = (0.86, 0.82, 0.76, 1)
        mid.color_ramp.elements[1].position = 0.7
        mid.color_ramp.elements[1].color = (1.06, 1.03, 0.98, 1)
        L.new(noise_fac(0.2, 6.0), mid.inputs["Fac"])
        m2 = N.new("ShaderNodeMix")
        m2.data_type = "RGBA"
        m2.blend_type = "MULTIPLY"
        m2.inputs["Factor"].default_value = 1.0
        L.new(col, m2.inputs[6])
        L.new(mid.outputs["Color"], m2.inputs[7])
        col = m2.outputs[2]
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


def track_paths(paths, width=6.0):
    """Normalise track paths: each entry a polyline [(x, y), ...], a (polyline, width) pair or a dict
    {"pts": polyline, "width": w}; returns [{"pts": [[x, y], ...], "width": w}] (polylines of < 2 points dropped)."""
    out = []
    for p in paths or ():
        if isinstance(p, dict):
            pts, w = p.get("pts", ()), p.get("width", width)
        elif len(p) == 2 and isinstance(p[1], (int, float)) and not isinstance(p[0], (int, float)):
            pts, w = p
        else:
            pts, w = p, width
        pts = [[float(q[0]), float(q[1])] for q in pts]
        if len(pts) >= 2 and float(w) > 0:
            out.append({"pts": pts, "width": float(w)})
    return out


def track_mask(paths, width=6.0, cell=0.25, max_px=4096):
    """The haul-track mask of add_tracks, pure numpy (no Blender): dict(rgba (ny, nx, 4) float32, x0, y0, cell, nx,
    ny, wref). R: the track (1 on it, a soft edge from 0.7 to 1.3 of each path's half width, 0 beyond), G: the
    signed lateral offset from the nearest path's axis / (2 wref) + 0.5 (wref: the widest path; the runner grooves
    read it). Paths as track_paths() takes them (each its own width). None when there is no segment."""
    import numpy as np
    tracks = track_paths(paths, width)
    segs = [((a[0], a[1]), (b[0], b[1]), t["width"] / 2) for t in tracks for a, b in zip(t["pts"][:-1], t["pts"][1:])]
    if not segs:
        return None
    wref = max(t["width"] for t in tracks)
    pad = wref * 1.5
    x0 = min(min(a[0], b[0]) for a, b, _ in segs) - pad
    x1 = max(max(a[0], b[0]) for a, b, _ in segs) + pad
    y0 = min(min(a[1], b[1]) for a, b, _ in segs) - pad
    y1 = max(max(a[1], b[1]) for a, b, _ in segs) + pad
    c = max(cell, (x1 - x0) / max_px, (y1 - y0) / max_px)
    nx, ny = int(math.ceil((x1 - x0) / c)), int(math.ceil((y1 - y0) / c))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * c, y0 + (np.arange(ny) + 0.5) * c)
    best = np.full(X.shape, 1e9, np.float32)                 # distance / half width (1 = the path's edge)
    lat = np.zeros(X.shape, np.float32)
    for (ax, ay), (bx, by), hw in segs:
        dx, dy = bx - ax, by - ay
        L2 = max(dx * dx + dy * dy, 1e-9)
        u = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0.0, 1.0)
        px, py = X - (ax + u * dx), Y - (ay + u * dy)
        d = np.hypot(px, py)
        q = d / hw
        side = np.sign(px * -dy + py * dx)
        nearer = q < best
        best = np.where(nearer, q, best)
        lat = np.where(nearer, d * side, lat)
    t = np.clip((best - 0.7) / 0.6, 0.0, 1.0)
    rgba = np.zeros((ny, nx, 4), np.float32)
    rgba[..., 0] = 1.0 - t * t * (3 - 2 * t)
    rgba[..., 1] = np.clip(lat / (2 * wref) + 0.5, 0.0, 1.0)
    rgba[..., 3] = 1.0
    return dict(rgba=rgba, x0=x0, y0=y0, cell=c, nx=nx, ny=ny, wref=wref)


def add_tracks(mat, paths, width=6.0, cell=0.25, gauge=0.84, name=None, max_px=4096):
    """Trodden haul tracks on an existing terrain material (any blend_material, or any material whose objects
    sit at the world origin): along each path (a polyline of (x, y), or (polyline, width) / {"pts", "width"} for
    its own width) a band `width` m wide of compacted, darker, smoother ground with no wind ripples, scored by
    sledge-runner grooves `gauge` m apart (many passages, so several offset pairs) and fading out at its edges.
    A busy work site is never pristine ripple sand, and a road is never a mesh decal laid over the ground (hard
    edges, its own tiled texture, floating over or buried in the relief: worldqa ground_decal).
    Baked once into a small mask image (R: track, G: lateral offset), packed into the .blend. Calls accumulate:
    a second call on the same material adds its paths to the ones already there (one mask, one node chain), so
    project glue and builders can each lay their roads. Returns the image."""
    import json
    old = []
    if mat.get("wk_tracks_paths"):
        try:
            old = json.loads(mat["wk_tracks_paths"])
        except ValueError:
            old = []
    new = [p for p in track_paths(paths, width) if p not in old]
    tracks = old + new
    mk_ = track_mask(tracks, width, cell, max_px)
    if mk_ is None:
        return None
    x0, y0, c, nx, ny, wref = (mk_[k] for k in ("x0", "y0", "cell", "nx", "ny", "wref"))
    name = mat.get("wk_tracks_image") or name or f"wk_tracks_{mat.name}"
    img = bpy.data.images.get(name)
    if img is not None:
        bpy.data.images.remove(img)
    img = bpy.data.images.new(name, nx, ny, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(mk_["rgba"].ravel())
    img.pack()
    mat["wk_tracks_paths"] = json.dumps(tracks)
    mat["wk_tracks_image"] = name
    mat["wk_tracks"] = len(tracks)
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    loc = (-x0 / (nx * c), -y0 / (ny * c), 0.0)
    scl = (1.0 / (nx * c), 1.0 / (ny * c), 1.0)
    groove = 2 * wref / (gauge * 0.5)
    if N.get("wk_tracks_tex") is not None:                 # already laid: new mask, same node chain
        N["wk_tracks_tex"].image = img
        N["wk_tracks_map"].inputs["Location"].default_value = loc
        N["wk_tracks_map"].inputs["Scale"].default_value = scl
        N["wk_tracks_groove"].inputs[1].default_value = groove
        print(f"TERRAIN tracks on {mat.name}: +{len(new)} path(s), {len(tracks)} in all, mask {nx}x{ny} @ {c:.2f} m",
              flush=True)
        return img
    b = next(n for n in N if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.name = "wk_tracks_map"
    mp.inputs["Location"].default_value = loc
    mp.inputs["Scale"].default_value = scl
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    tex = N.new("ShaderNodeTexImage")
    tex.name = "wk_tracks_tex"
    tex.image = img
    tex.extension = "CLIP"
    tex.interpolation = "Linear"
    L.new(mp.outputs["Vector"], tex.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateColor")
    L.new(tex.outputs["Color"], sep.inputs["Color"])
    nz = N.new("ShaderNodeTexNoise")                       # trampling is patchy
    nz.inputs["Scale"].default_value = 0.6
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    mk = N.new("ShaderNodeMath")
    mk.operation = "MULTIPLY"
    mk.use_clamp = True
    L.new(sep.outputs["Red"], mk.inputs[0])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.65
    mr.inputs["To Max"].default_value = 1.25
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], mk.inputs[1])
    m = mk.outputs[0]
    for wv in [n for n in N if n.bl_idname == "ShaderNodeTexWave"]:           # no wind ripples on the track
        for lk in list(wv.outputs["Fac"].links):
            inv = N.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.use_clamp = True
            inv.inputs[0].default_value = 1.0
            L.new(m, inv.inputs[1])
            mul = N.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            L.new(wv.outputs["Fac"], mul.inputs[0])
            L.new(inv.outputs[0], mul.inputs[1])
            L.new(mul.outputs[0], lk.to_socket)
    sock = b.inputs["Base Color"]
    if sock.is_linked:
        mix = N.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        L.new(sock.links[0].from_socket, mix.inputs[6])
        mix.inputs[7].default_value = (0.80, 0.76, 0.70, 1.0)              # compacted, a little darker and greyer
        mf = N.new("ShaderNodeMath")
        mf.operation = "MULTIPLY"
        L.new(m, mf.inputs[0])
        mf.inputs[1].default_value = 0.8
        L.new(mf.outputs[0], mix.inputs["Factor"])
        L.new(mix.outputs[2], sock)
    # runner grooves: pairs `gauge` apart, several offset passages, broken along their length
    off = N.new("ShaderNodeMath")
    off.name = "wk_tracks_groove"
    off.operation = "MULTIPLY_ADD"
    L.new(sep.outputs["Green"], off.inputs[0])
    off.inputs[1].default_value = groove
    off.inputs[2].default_value = 0.37
    fr = N.new("ShaderNodeMath")
    fr.operation = "PINGPONG"
    fr.inputs[1].default_value = 0.5
    L.new(off.outputs[0], fr.inputs[0])
    gr = N.new("ShaderNodeMapRange")
    gr.interpolation_type = "SMOOTHSTEP"
    gr.inputs["From Min"].default_value = 0.08
    gr.inputs["From Max"].default_value = 0.0
    L.new(fr.outputs[0], gr.inputs["Value"])
    brk = N.new("ShaderNodeTexNoise")
    brk.inputs["Scale"].default_value = 0.25
    L.new(tc.outputs["Object"], brk.inputs["Vector"])
    g1 = N.new("ShaderNodeMath")
    g1.operation = "MULTIPLY"
    L.new(gr.outputs["Result"], g1.inputs[0])
    L.new(m, g1.inputs[1])
    g2 = N.new("ShaderNodeMath")
    g2.operation = "MULTIPLY"
    L.new(g1.outputs[0], g2.inputs[0])
    L.new(brk.outputs["Fac"], g2.inputs[1])
    bp = N.new("ShaderNodeBump")
    bp.invert = True
    bp.inputs["Strength"].default_value = 0.6
    bp.inputs["Distance"].default_value = 0.02
    L.new(g2.outputs[0], bp.inputs["Height"])
    nsock = b.inputs["Normal"]
    if nsock.is_linked:
        L.new(nsock.links[0].from_socket, bp.inputs["Normal"])
    L.new(bp.outputs["Normal"], nsock)
    print(f"TERRAIN tracks on {mat.name}: {len(tracks)} path(s), mask {nx}x{ny} @ {c:.2f} m", flush=True)
    return img


def _scaled(nt, v, k, sock=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = "MULTIPLY"
    nt.links.new(v, n.inputs[0])
    if sock is not None:
        nt.links.new(sock, n.inputs[1])
    else:
        n.inputs[1].default_value = k
    return n.outputs[0]


# ================================================================ real elevation data (DEM)
# Public-domain sources with no login: NASA SRTM GL1 (1 arc-second, ~30 m, February 2000, US-government public
# domain), served as GeoTIFF tiles by OpenTopography's public S3 bucket. It is a SURFACE model of 2000 CE:
# buildings, trees and embankments are in it (see DEM.opening / DEM.flatten_below to remove them).
SRTM_GL1_URL = "https://opentopography.s3.sdsc.edu/raster/SRTM_GL1/SRTM_GL1_srtm/{tile}.tif"
_A, _E2 = 6378137.0, 0.00669437999014                        # WGS84
EARTH_R = 6371000.0


def dem_dir(source="srtm_gl1"):
    from . import config
    return os.environ.get("WORLDKIT_DEM", os.path.join(config.DATA, "dem", source))


def srtm_tiles(lat, lon, radius_km):
    """Names of the 1x1 degree SRTM tiles (N29E031 = 29..30 N, 31..32 E) covering a disc around lat/lon."""
    dlat = radius_km / 110.574
    dlon = radius_km / (111.320 * math.cos(math.radians(lat)))
    out = []
    for la in range(math.floor(lat - dlat), math.floor(lat + dlat) + 1):
        for lo in range(math.floor(lon - dlon), math.floor(lon + dlon) + 1):
            out.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return out


def fetch_srtm(lat, lon, radius_km=40.0, out_dir=None, url=SRTM_GL1_URL):
    """Download (once) the SRTM GL1 GeoTIFF tiles around lat/lon. Plain urllib, no numpy, no login.
    Returns the local paths; tiles that do not exist (open sea) are skipped."""
    import urllib.error
    import urllib.request
    out_dir = out_dir or dem_dir()
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for t in srtm_tiles(lat, lon, radius_km):
        p = os.path.join(out_dir, t + ".tif")
        if not os.path.exists(p):
            try:
                req = urllib.request.Request(url.format(tile=t), headers={"User-Agent": "worldkit-terrain"})
                with urllib.request.urlopen(req, timeout=120) as r, open(p + ".part", "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                os.replace(p + ".part", p)
                print(f"DEM fetched {t} ({os.path.getsize(p) / 1e6:.1f} MB)", flush=True)
            except urllib.error.HTTPError as e:
                print(f"DEM tile {t} unavailable ({e.code}): skipped", flush=True)
                continue
        paths.append(p)
    return paths


# ---------------------------------------------------------------- readers (numpy only, no GDAL)
def _lzw_decode(data):
    """TIFF LZW (MSB-first codes, early change)."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    bits, pos, nbits, prev = 0, 0, 9, None
    buf = int.from_bytes(data, "big")
    total = len(data) * 8
    while pos + nbits <= total:
        code = (buf >> (total - pos - nbits)) & ((1 << nbits) - 1)
        pos += nbits
        if code == 256:
            table = table[:258]
            nbits, prev = 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        else:
            entry = prev + prev[:1]
            table.append(entry)
        out += entry
        prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:
            nbits += 1
    return bytes(out)


def read_geotiff(path):
    """Single-band GeoTIFF -> (heights float32 with NaN for nodata, geo). geo = (lon_c0, lat_c0, dlon, dlat): the
    centre of pixel [0, 0] and the step per column / row (dlat < 0 for north-up rasters). Strips or tiles;
    no compression, Deflate or LZW; predictor 1 or 2; int16/uint16/int32/float32/float64."""
    import struct
    import zlib

    import numpy as np
    b = open(path, "rb").read()
    bo = "<" if b[:2] == b"II" else ">"
    if struct.unpack(bo + "H", b[2:4])[0] != 42:
        raise ValueError(f"{path}: not a classic TIFF (BigTIFF is not supported)")
    off = struct.unpack(bo + "I", b[4:8])[0]
    n = struct.unpack(bo + "H", b[off:off + 2])[0]
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8}
    fmt = {1: "B", 2: "s", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q"}
    tags = {}
    for i in range(n):
        e = b[off + 2 + 12 * i: off + 14 + 12 * i]
        tag, typ, cnt = struct.unpack(bo + "HHI", e[:8])
        nb = size.get(typ, 1) * cnt
        raw = e[8:8 + nb] if nb <= 4 else b[struct.unpack(bo + "I", e[8:12])[0]:][:nb]
        if typ == 2:
            tags[tag] = raw.rstrip(b"\0").decode("latin-1")
        elif typ in (5, 10):
            v = struct.unpack(bo + ("I" if typ == 5 else "i") * (2 * cnt), raw)
            tags[tag] = [v[k] / v[k + 1] for k in range(0, len(v), 2)]
        elif typ in fmt:
            tags[tag] = list(struct.unpack(bo + fmt[typ] * cnt, raw))
    W, H = tags[256][0], tags[257][0]
    bps = tags.get(258, [16])[0]
    comp = tags.get(259, [1])[0]
    pred = tags.get(317, [1])[0]
    sfmt = tags.get(339, [1])[0]
    if tags.get(277, [1])[0] != 1:
        raise ValueError(f"{path}: only single-band rasters")
    dt = {(1, 8): "u1", (1, 16): "u2", (2, 16): "i2", (1, 32): "u4", (2, 32): "i4", (3, 32): "f4", (3, 64): "f8"}[(sfmt, bps)]
    dt = np.dtype(bo + dt)
    if 322 in tags:                                           # tiled
        tw, th = tags[322][0], tags[323][0]
        offs, cnts = tags[324], tags[325]
        blocks = [(r * th, c * tw, th, tw) for r in range((H + th - 1) // th) for c in range((W + tw - 1) // tw)]
    else:
        rps = tags.get(278, [H])[0]
        offs, cnts = tags[273], tags[279]
        blocks = [(k * rps, 0, rps, W) for k in range(len(offs))]
    out = np.empty((H, W), dtype=np.float32)
    for (r0, c0, bh, bw), o, c in zip(blocks, offs, cnts):
        raw = b[o:o + c]
        if comp in (8, 32946):
            raw = zlib.decompress(raw)
        elif comp == 5:
            raw = _lzw_decode(raw)
        elif comp != 1:
            raise ValueError(f"{path}: compression {comp} not supported")
        rows = min(bh, len(raw) // (bw * dt.itemsize))
        a = np.frombuffer(raw, dtype=dt, count=rows * bw).reshape(rows, bw)
        if pred == 2:
            a = np.cumsum(a, axis=1, dtype=dt)
        h, w = min(rows, H - r0), min(bw, W - c0)
        out[r0:r0 + h, c0:c0 + w] = a[:h, :w]
    nod = tags.get(42113)
    if nod not in (None, ""):
        out[out == float(nod)] = np.nan
    sx, sy = tags[33550][0], tags[33550][1]
    i0, j0, _, X, Y, _ = tags[33922][:6]
    keys = tags.get(34735, [])
    point = any(keys[k] == 1025 and keys[k + 3] == 2 for k in range(4, len(keys), 4))   # RasterPixelIsPoint
    lon_c0 = X - i0 * sx + (0.0 if point else 0.5 * sx)
    lat_c0 = Y + j0 * sy - (0.0 if point else 0.5 * sy)
    return out, (lon_c0, lat_c0, sx, -sy)


def read_hgt(path):
    """SRTM .hgt (big-endian int16, 1201 or 3601 square, name N29E031.hgt = south-west corner)."""
    import numpy as np
    a = np.fromfile(path, dtype=">i2")
    n = int(round(math.sqrt(a.size)))
    a = a.reshape(n, n).astype(np.float32)
    a[a <= -32767] = np.nan
    name = os.path.basename(path)[:7].upper()
    lat = int(name[1:3]) * (1 if name[0] == "N" else -1)
    lon = int(name[4:7]) * (1 if name[3] == "E" else -1)
    d = 1.0 / (n - 1)
    return a, (float(lon), lat + 1.0, d, -d)


def read_raster(path):
    return read_hgt(path) if path.lower().endswith(".hgt") else read_geotiff(path)


# ---------------------------------------------------------------- the DEM: a metric height grid in scene space
class DEM:
    """A height grid resampled into scene metres: z[j, i] at (x0 + i * cell, y0 + j * cell).

        dem = terrain.DEM.from_files(paths, lat=29.9792, lon=31.1342, origin=(0, 0), rotation_deg=0,
                                     scale=1.0, z_offset=-60.0, radius=25000, cell=30.0, cache="giza.npz")
        dem.fill_nodata(); dem.opening(90); dem.lowpass(45)      # bare earth-ish, smoothed
        z = dem.height(x, y)                                      # bilinear, clamped at the borders

    The anchor (lat, lon) lands at scene `origin`; +x is `rotation_deg` counter-clockwise from true east, +y from
    true north; `scale` scene metres per real metre (1 = true distances); scene z = (elevation + z_offset) * z_scale.
    Resampling uses a local projection (WGS84 radii at the anchor): exact enough over ~100 km."""

    def __init__(self, z, x0, y0, cell, meta=None):
        import numpy as np
        self.z = np.ascontiguousarray(z, dtype=np.float32)
        self.x0, self.y0, self.cell = float(x0), float(y0), float(cell)
        self.meta = dict(meta or {})
        self._mv = None

    @property
    def shape(self):
        return self.z.shape

    @property
    def bounds(self):
        ny, nx = self.z.shape
        return self.x0, self.x0 + (nx - 1) * self.cell, self.y0, self.y0 + (ny - 1) * self.cell

    # ------------------------------------------------------------ building
    @classmethod
    def from_files(cls, paths, lat, lon, origin=(0.0, 0.0), rotation_deg=0.0, scale=1.0, z_offset=0.0, z_scale=1.0,
                   radius=25000.0, cell=30.0, cache=None):
        """Mosaic the rasters, resample a (2 radius) square around the anchor into scene metres. With `cache`
        (an .npz path), a cache made with the same parameters is loaded instead (the source tiles are not needed)."""
        import numpy as np
        meta = dict(lat=lat, lon=lon, origin=list(origin), rotation_deg=rotation_deg, scale=scale, z_offset=z_offset,
                    z_scale=z_scale, radius=radius, cell=cell, sources=sorted(os.path.basename(p) for p in paths))
        if cache and os.path.exists(cache):
            d = cls.load(cache)
            same = all(d.meta.get(k) == v for k, v in meta.items() if k != "sources")
            if same:
                return d
        if not paths:
            raise FileNotFoundError("DEM: no source rasters (run python3 -m worldkit.terrain fetch ...)")
        lat0 = math.radians(lat)
        s2 = math.sin(lat0) ** 2
        M = _A * (1 - _E2) / (1 - _E2 * s2) ** 1.5                 # metres per radian of latitude
        Nr = _A / math.sqrt(1 - _E2 * s2)                          # prime vertical radius
        n = int(math.ceil(radius / cell))
        xs = origin[0] + np.arange(-n, n + 1) * cell
        ys = origin[1] + np.arange(-n, n + 1) * cell
        X, Y = np.meshgrid(xs, ys)
        a = math.radians(rotation_deg)
        dx, dy = (X - origin[0]) / scale, (Y - origin[1]) / scale
        E = dx * math.cos(a) - dy * math.sin(a)                    # scene axes -> east / north metres
        Nn = dx * math.sin(a) + dy * math.cos(a)
        LAT = lat + np.degrees(Nn / M)
        LON = lon + np.degrees(E / (Nr * np.cos(np.radians(LAT))))
        Z = np.full(X.shape, np.nan, dtype=np.float32)
        for p in paths:
            arr, (lo0, la0, dlo, dla) = read_raster(p)
            fi = (LON - lo0) / dlo
            fj = (LAT - la0) / dla
            ok = (fi >= 0) & (fi <= arr.shape[1] - 1) & (fj >= 0) & (fj <= arr.shape[0] - 1)
            if not ok.any():
                continue
            v = _bilinear(arr, fi[ok], fj[ok])
            tgt = Z[ok]
            fresh = np.isnan(tgt)                                  # tiles overlap by one row/column: first wins
            tgt[fresh] = v[fresh]
            Z[ok] = tgt
        Z = (Z + z_offset) * z_scale
        d = cls(Z, xs[0], ys[0], cell, meta)
        nn = int(np.isnan(Z).sum())
        d.meta["nodata_cells"] = nn
        if nn:
            d.fill_nodata()
        if cache:
            d.save(cache)
        return d

    def save(self, path):
        import json

        import numpy as np
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, z=self.z, geo=np.array([self.x0, self.y0, self.cell]), meta=json.dumps(self.meta))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        import json

        import numpy as np
        with np.load(path) as f:
            x0, y0, cell = (float(v) for v in f["geo"])
            return cls(f["z"], x0, y0, cell, json.loads(str(f["meta"])))

    def copy(self):
        return DEM(self.z.copy(), self.x0, self.y0, self.cell, self.meta)

    # ------------------------------------------------------------ filters (in place, return self)
    def fill_nodata(self, iters=200):
        """Fill NaN holes from their neighbours (repeated 3x3 averaging inward)."""
        import numpy as np
        z = self.z
        for _ in range(iters):
            m = np.isnan(z)
            if not m.any():
                break
            p = np.pad(z, 1, mode="edge")
            acc = np.zeros_like(z)
            cnt = np.zeros_like(z)
            for dj in (0, 1, 2):
                for di in (0, 1, 2):
                    s = p[dj:dj + z.shape[0], di:di + z.shape[1]]
                    ok = ~np.isnan(s)
                    acc[ok] += s[ok]
                    cnt[ok] += 1
            grow = m & (cnt > 0)
            z[grow] = acc[grow] / cnt[grow]
        self.z = np.nan_to_num(z, nan=float(np.nanmedian(z)) if not np.isnan(z).all() else 0.0)
        self._mv = None
        return self

    def lowpass(self, sigma):
        """Gaussian low-pass, sigma in scene metres (separable)."""
        import numpy as np
        s = sigma / self.cell
        if s <= 0.3:
            return self
        r = int(math.ceil(3 * s))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        k /= k.sum()
        z = self.z
        for axis in (0, 1):
            p = np.pad(z, [(r, r) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
            acc = np.zeros_like(z)
            for t, w in enumerate(k):
                acc += w * (p[t:t + z.shape[0], :] if axis == 0 else p[:, t:t + z.shape[1]])
            z = acc
        self.z = z.astype(np.float32)
        self._mv = None
        return self

    def _rank(self, r, op):
        import numpy as np
        z = self.z
        for axis in (0, 1):
            p = np.pad(z, [(r, r) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
            acc = p[0:z.shape[0], :] if axis == 0 else p[:, 0:z.shape[1]]
            for t in range(1, 2 * r + 1):
                acc = op(acc, p[t:t + z.shape[0], :] if axis == 0 else p[:, t:t + z.shape[1]])
            z = acc
        return z

    def max_filter(self, radius):
        """Grey dilation (square window of 2 * radius scene metres); on a 0/1 mask it grows the mask."""
        import numpy as np
        self.z = np.ascontiguousarray(self._rank(max(1, int(round(radius / self.cell))), np.maximum), dtype=np.float32)
        self._mv = None
        return self

    def min_filter(self, radius):
        """Grey erosion (square window of 2 * radius scene metres)."""
        import numpy as np
        self.z = np.ascontiguousarray(self._rank(max(1, int(round(radius / self.cell))), np.minimum), dtype=np.float32)
        self._mv = None
        return self

    def opening(self, radius):
        """Grey morphological opening (min then max filter, square window of 2 * radius scene metres): removes
        bumps narrower than the window (buildings, tree rows, embankments) and keeps wider landforms."""
        return self.min_filter(radius).max_filter(radius)

    def flatten_below(self, threshold, level, knee=3.0, mask=None):
        """Everything lower than `threshold` becomes exactly `level` (a floodplain, a lake bed), with a smooth
        knee of `knee` m above the threshold so slopes meet the flat without a crease. mask(x, y arrays) -> bool
        array limits it (e.g. only east of an escarpment)."""
        import numpy as np
        z = self.z
        top = threshold + knee
        t = np.clip((z - threshold) / max(knee, 1e-6), 0.0, 1.0)
        # Hermite from (level, slope 0) to (top, slope 1): no crease where it meets the untouched slope
        new = level + (top - level) * (3 * t * t - 2 * t ** 3) + knee * (t ** 3 - t * t)
        new = np.where(z >= top, z, new)
        if mask is not None:
            X, Y = self.grid_xy()
            m = mask(X, Y)
            new = np.where(m, new, z)
        self.z = new.astype(np.float32)
        self._mv = None
        return self

    def islands(self, threshold, core=1500.0, min_area=0.0, step=None):
        """Mask (float 0/1 array) of raised patches that stand alone in a lowland: cells above `threshold` that are
        not connected (through cells above it) to a large high area, i.e. one holding a `core` m wide square, or to
        the grid's border. On a floodplain these are towns, villages and embankments; hills that belong to the
        desert or a massif stay unmasked. Patches smaller than `min_area` m2 are left out. Computed on a grid of
        `step` m (default ~3 cells) for speed."""
        import numpy as np
        k = max(1, int(round((step or 3 * self.cell) / self.cell)))
        z = self.z[::k, ::k]
        high = z > threshold
        r = max(1, int(round(core / 2 / (self.cell * k))))
        seed = high.copy()                                      # erosion: cells whose whole square is high
        for axis in (0, 1):
            p = np.pad(seed, [(r, r) if a == axis else (0, 0) for a in (0, 1)], constant_values=True)
            acc = p[0:seed.shape[0], :] if axis == 0 else p[:, 0:seed.shape[1]]
            for t in range(1, 2 * r + 1):
                acc = acc & (p[t:t + seed.shape[0], :] if axis == 0 else p[:, t:t + seed.shape[1]])
            seed = acc
        seed[0, :] |= high[0, :]
        seed[-1, :] |= high[-1, :]
        seed[:, 0] |= high[:, 0]
        seed[:, -1] |= high[:, -1]
        seed &= high
        while True:                                             # geodesic reconstruction inside `high`
            g = seed.copy()
            g[1:, :] |= seed[:-1, :]
            g[:-1, :] |= seed[1:, :]
            g[:, 1:] |= seed[:, :-1]
            g[:, :-1] |= seed[:, 1:]
            g &= high
            if (g == seed).all():
                break
            seed = g
        m = high & ~seed
        if min_area > 0:                                        # drop small patches (flood fill per patch)
            cells = min_area / (self.cell * k) ** 2
            todo = set(map(tuple, np.argwhere(m)))
            while todo:
                stack = [todo.pop()]
                comp = list(stack)
                while stack:
                    j, i = stack.pop()
                    for q in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                        if q in todo:
                            todo.discard(q)
                            stack.append(q)
                            comp.append(q)
                if len(comp) < cells:
                    jj, ii = zip(*comp)
                    m[list(jj), list(ii)] = False
        m = m.astype(np.float32)
        m = np.repeat(np.repeat(m, k, axis=0), k, axis=1)[:self.z.shape[0], :self.z.shape[1]]
        return m

    def erase(self, x, y, radius):
        """Remove a feature (a building, a monument) inside a disc: refilled smoothly from its surroundings."""
        import numpy as np
        X, Y = self.grid_xy()
        self.z = np.where((X - x) ** 2 + (Y - y) ** 2 < radius * radius, np.nan, self.z).astype(np.float32)
        return self.fill_nodata(iters=int(radius / self.cell) + 5)

    def apply(self, fn):
        """self.z = fn(X, Y, Z) with numpy arrays (any custom edit)."""
        import numpy as np
        X, Y = self.grid_xy()
        self.z = np.ascontiguousarray(fn(X, Y, self.z), dtype=np.float32)
        self._mv = None
        return self

    def grid_xy(self):
        import numpy as np
        ny, nx = self.z.shape
        return np.meshgrid(self.x0 + np.arange(nx) * self.cell, self.y0 + np.arange(ny) * self.cell)

    # ------------------------------------------------------------ sampling
    def height(self, x, y):
        """Bilinear height at a scene point (borders clamped). ~1 us: fine for per-vertex Python loops."""
        if self._mv is None:
            self._mv = memoryview(self.z.reshape(-1))
            self._n = self.z.shape
        ny, nx = self._n
        fi = (x - self.x0) / self.cell
        fj = (y - self.y0) / self.cell
        fi = 0.0 if fi < 0.0 else (nx - 1.000001 if fi > nx - 1.000001 else fi)
        fj = 0.0 if fj < 0.0 else (ny - 1.000001 if fj > ny - 1.000001 else fj)
        i, j = int(fi), int(fj)
        u, v = fi - i, fj - j
        k = j * nx + i
        mv = self._mv
        return ((mv[k] * (1 - u) + mv[k + 1] * u) * (1 - v) + (mv[k + nx] * (1 - u) + mv[k + nx + 1] * u) * v)

    def heights(self, xs, ys):
        """Vectorised bilinear sampling (numpy arrays)."""
        import numpy as np
        ny, nx = self.z.shape
        fi = np.clip((np.asarray(xs) - self.x0) / self.cell, 0, nx - 1.000001)
        fj = np.clip((np.asarray(ys) - self.y0) / self.cell, 0, ny - 1.000001)
        return _bilinear(self.z, fi, fj)

    def __call__(self, x, y):
        return self.height(x, y)


def _bilinear(arr, fi, fj):
    import numpy as np
    i = np.minimum(np.floor(fi).astype(np.int64), arr.shape[1] - 2)
    j = np.minimum(np.floor(fj).astype(np.int64), arr.shape[0] - 2)
    u, v = fi - i, fj - j
    return ((arr[j, i] * (1 - u) + arr[j, i + 1] * u) * (1 - v) + (arr[j + 1, i] * (1 - u) + arr[j + 1, i + 1] * u) * v)


# ---------------------------------------------------------------- blending a DEM with procedural terrain
def box_weight(boxes, inner, outer):
    """w(x, y): 0 within `inner` m of any of the boxes [(x0, x1, y0, y1), ...], 1 beyond `outer` m of all of
    them, smooth between. A point box (x0 == x1, y0 == y1) gives rings around a centre."""
    if len(boxes) == 4 and not isinstance(boxes[0], (tuple, list)):
        boxes = [boxes]

    def w(x, y):
        d = min(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) for x0, x1, y0, y1 in boxes)
        return _smooth((d - inner) / (outer - inner))
    return w


def blend_heights(near, far, weight):
    """Height function: near(x, y) where weight is 0, far(x, y) where it is 1 (far is not evaluated where
    weight is 0, near not where it is 1). Use it as Terrain.base so the landforms and keep-flat zones still apply."""
    def h(x, y):
        w = weight(x, y)
        if w <= 0.0:
            return near(x, y)
        if w >= 1.0:
            return far(x, y)
        return near(x, y) * (1.0 - w) + far(x, y) * w
    return h


def curvature_drop(d, refraction=0.13, d0=0.0):
    """How far the ground at distance d (m) sits below the tangent plane of a flat scene: d^2 / 2R_eff, with
    standard refraction (R_eff = R / (1 - k)). d0: no drop inside d0, continuous beyond (d^2 - d0^2) / 2R_eff,
    so a built near field stays flat. Matters for horizons: ~15 m at 15 km."""
    if d <= d0:
        return 0.0
    return (d * d - d0 * d0) * (1.0 - refraction) / (2.0 * EARTH_R)


# ---------------------------------------------------------------- CLI: fetch tiles once
def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python3 -m worldkit.terrain", description="worldkit terrain data tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download SRTM GL1 tiles (public domain, no login) around a point")
    f.add_argument("--lat", type=float, required=True)
    f.add_argument("--lon", type=float, required=True)
    f.add_argument("--radius-km", type=float, default=40.0)
    f.add_argument("--out", default=None, help="default: <WORLDKIT_DATA>/dem/srtm_gl1 (or WORLDKIT_DEM)")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        for p in fetch_srtm(a.lat, a.lon, a.radius_km, a.out):
            print(p)


if __name__ == "__main__":
    _main()
