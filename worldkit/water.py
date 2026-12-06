"""River water for Cycles (GPU): moving waves, silty water, Fresnel reflections, bank foam, boat wakes.

    from worldkit import water
    surf = water.river(obj_or_bounds, style="silty", flow=(0.0, 0.5), wind=(0.2, -1.0), wave_height=0.12,
                       others=[other_water, ...])            # edges touching `others` are not banks
    water.wake(boat_root, surface=surf, length=24, beam=7)   # V wake + stern foam that follow the boat

Everything is shading on static geometry, so nothing is re-tessellated or re-simulated per frame:

- `river()` turns a flat water object (any mesh: its bounding box is used) or a bounds tuple
  `(x0, x1, y0, y1, z)` into a planar surface with a skirt along its banks. The vertices are graded
  toward the banks and carry `wk_bank` (metres to the nearest bank), which drives a shallow, browner band
  and a broken foam line that laps at the bank. Waves are shader bump: a directional wind swell, a 4D-noise
  chop advected by the current and micro ripples that fade with view distance (the roughness takes over
  far away, so distant water does not shimmer). Colour styles: `silty` (green-brown, a loaded river such
  as the Nile), `muddy`, `clear`. Fresnel comes from the Principled BSDF at IOR 1.33.
- `wake()` adds a flat decal parented to the moving object, 1.5 cm above the surface. Its material is the
  same water with the wake added (Kelvin arms at 19.5 deg with divergent crests, transverse waves of
  wavelength 2*pi*v^2/g, stern turbulence and foam, a bow wave, a contact ring around the hull) and fades to
  transparent away from the wake, so it blends into the surface beneath. The speed and the distance travelled
  are baked from the object's animated location into the decal material; a boat at rest only keeps its
  contact ring. The wake is computed in the object's local frame: +X forward, no roll or pitch on that
  object (put bob and roll on a child).
- `pool()` lays still water across a room (a flooded crypt, a bath, a moat): `pool_material()` is a dark mirror
  with slow ripples (loops.loop_noise, periodic in the loop) and rings spreading from given points while a
  gate expression is open (a stone dropped, a door opening: periodic too).
- `bank_strip()` adds a wet mud band on the land side of the banks (dark and glossy at the waterline,
  drying outward).

Cost: one water shader on the surface; per boat, one small transparent decal whose extra shading is
limited to its own footprint. The only per-frame updates are a few keyed shader values.
"""
import math

import bmesh
import bpy
from mathutils import Vector

G = 9.81
STYLES = {
    # body: the water seen straight down (sediment scattering), shallow: near the banks, foam
    "silty": dict(body=(0.036, 0.042, 0.030), shallow=(0.075, 0.066, 0.046), foam=(0.52, 0.50, 0.44)),
    "muddy": dict(body=(0.075, 0.058, 0.036), shallow=(0.13, 0.10, 0.065), foam=(0.62, 0.57, 0.48)),
    "clear": dict(body=(0.010, 0.030, 0.035), shallow=(0.08, 0.10, 0.08), foam=(0.75, 0.76, 0.74)),
}
BANK_STEPS = (0.4, 1.0, 2.0, 3.5, 6.0, 10.0, 16.0)


# ---------------------------------------------------------------- node graph helper
class _NB:
    """Tiny node-graph builder: each call returns an output socket; plain numbers become default values."""

    def __init__(self, tree):
        self.t, self.n, self.l = tree, tree.nodes, tree.links

    def _set(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.l.new(v, sock)
        else:
            sock.default_value = v

    def node(self, kind, **props):
        nd = self.n.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def math(self, op, a, b=None, c=None, clamp=False):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self._set(nd.inputs[i], v)
        return nd.outputs[0]

    def add(self, a, b):
        return self.math("ADD", a, b)

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def mul(self, a, b, clamp=False):
        return self.math("MULTIPLY", a, b, clamp=clamp)

    def div(self, a, b):
        return self.math("DIVIDE", a, b)

    def mx(self, a, b):
        return self.math("MAXIMUM", a, b)

    def mn(self, a, b):
        return self.math("MINIMUM", a, b)

    def clamp01(self, a):
        return self.math("ADD", a, 0.0, clamp=True)

    def madd(self, a, b, c):
        return self.math("MULTIPLY_ADD", a, b, c)

    def gauss(self, d, w):
        """exp(-(d/w)^2)"""
        q = self.div(d, w)
        return self.math("EXPONENT", self.mul(self.mul(q, q), -1.0))

    def smooth(self, lo, hi, x):
        """0 below lo, 1 above hi (smoothstep); lo > hi inverts."""
        nd = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
        self._set(nd.inputs["Value"], x)
        self._set(nd.inputs["From Min"], lo)
        self._set(nd.inputs["From Max"], hi)
        return nd.outputs["Result"]

    def vec(self, op, a, b=None, scale=None):
        nd = self.node("ShaderNodeVectorMath", operation=op)
        self._set(nd.inputs[0], a)
        if b is not None:
            self._set(nd.inputs[1], b)
        if scale is not None:
            self._set(nd.inputs["Scale"], scale)
        return nd.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else nd.outputs["Vector"]

    def sep(self, v):
        nd = self.node("ShaderNodeSeparateXYZ")
        self._set(nd.inputs[0], v)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def comb(self, x, y, z=0.0):
        nd = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self._set(nd.inputs[i], v)
        return nd.outputs[0]

    def noise(self, vec, scale, w, detail=2.0, rough=0.5, distortion=0.0):
        nd = self.node("ShaderNodeTexNoise", noise_dimensions="4D")
        self._set(nd.inputs["Vector"], vec)
        self._set(nd.inputs["Scale"], scale)
        self._set(nd.inputs["W"], w)
        self._set(nd.inputs["Detail"], detail)
        self._set(nd.inputs["Roughness"], rough)
        self._set(nd.inputs["Distortion"], distortion)
        return nd.outputs["Fac"]

    def mix_col(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type="RGBA")
        self._set(nd.inputs["Factor"], fac)
        self._set(nd.inputs[6], a)
        self._set(nd.inputs[7], b)
        return nd.outputs[2]

    def mix_f(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type="FLOAT")
        self._set(nd.inputs["Factor"], fac)
        self._set(nd.inputs[2], a)
        self._set(nd.inputs[3], b)
        return nd.outputs[0]

    def group(self, ng, **inputs):
        nd = self.node("ShaderNodeGroup")
        nd.node_tree = ng
        for k, v in inputs.items():
            self._set(nd.inputs[k], v)
        return nd.outputs


def _new_group(name, inputs, outputs):
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for nm, kind in inputs:
        ng.interface.new_socket(nm, in_out="INPUT", socket_type=kind)
    for nm, kind in outputs:
        ng.interface.new_socket(nm, in_out="OUTPUT", socket_type=kind)
    b = _NB(ng)
    gi, go = b.node("NodeGroupInput"), b.node("NodeGroupOutput")
    return ng, b, gi.outputs, go.inputs


# ---------------------------------------------------------------- shared node groups
def _height_group():
    """WK_WaterHeight(Pos, Time, Flow, Wind, Wave, Fine) -> Height (m).
    Wind swell (directional bands, travelling), current-advected chop, micro ripples x Fine (0..1)."""
    ng = bpy.data.node_groups.get("WK_WaterHeight")
    if ng:
        return ng
    F, V = "NodeSocketFloat", "NodeSocketVector"
    ng, b, i, o = _new_group("WK_WaterHeight", [("Pos", V), ("Time", F), ("Flow", V), ("Wind", V), ("Wave", F), ("Fine", F)],
                             [("Height", F)])
    t = i["Time"]
    q = b.vec("SUBTRACT", i["Pos"], b.vec("SCALE", i["Flow"], scale=t))          # carried by the current
    qx, qy, _ = b.sep(q)
    q = b.comb(qx, qy, 0.0)
    amp = b.mul(i["Wave"], 2.0)                                                   # noise is ~+-0.25 around 0.5
    # wind swell: bands across the wind, wavelength ~3.5 m, phase moving downwind, broken up by noise
    wx, wy, _ = b.sep(b.vec("NORMALIZE", i["Wind"]))
    along = b.add(b.mul(qx, wx), b.mul(qy, wy))
    warp = b.mul(b.sub(b.noise(q, 0.11, b.mul(t, 0.05), 2.0, 0.5), 0.5), 9.0)
    ph = b.sub(b.mul(b.add(along, warp), 2 * math.pi / 3.5), b.mul(t, 2 * math.pi * 0.42))
    swell = b.mul(b.math("SINE", ph), b.mul(b.noise(q, 0.045, b.mul(t, 0.03), 1.0, 0.5), 0.7))
    h = b.mul(swell, b.mul(i["Wave"], 0.5))
    # chop and ripples (4D noise: evolves in place while advected)
    h = b.madd(b.sub(b.noise(q, 0.30, b.mul(t, 0.16), 3.0, 0.55), 0.5), amp, h)
    h = b.madd(b.sub(b.noise(q, 1.10, b.add(b.mul(t, 0.38), 7.3), 2.0, 0.5), 0.5), b.mul(amp, 0.32), h)
    micro = b.sub(b.noise(q, 5.0, b.add(b.mul(t, 0.95), 3.1), 2.0, 0.6), 0.5)
    h = b.madd(micro, b.mul(b.mul(amp, 0.07), i["Fine"]), h)
    b.l.new(h, o["Height"])
    return ng


def _shade_group():
    """WK_WaterShade(Height, Foam, Shallow, Dist, Body, ShallowCol, FoamCol, FadeDist) -> BSDF."""
    ng = bpy.data.node_groups.get("WK_WaterShade")
    if ng:
        return ng
    F, C = "NodeSocketFloat", "NodeSocketColor"
    ng, b, i, o = _new_group("WK_WaterShade", [("Height", F), ("Foam", F), ("Shallow", F), ("Dist", F), ("Body", C),
                                               ("ShallowCol", C), ("FoamCol", C), ("FadeDist", F)],
                             [("BSDF", "NodeSocketShader")])
    foam = b.clamp01(i["Foam"])
    far = b.clamp01(b.div(i["Dist"], i["FadeDist"]))
    # near: 0.06, not a mirror: below ~0.05 the sun/sky glints on the ripples become single-pixel sparkles (blue
    # speckles at preview sample counts); far: unresolved ripples become roughness
    rough = b.mix_f(far, 0.06, 0.11)
    rough = b.mix_f(foam, rough, 0.6)
    col = b.mix_col(b.clamp01(i["Shallow"]), i["Body"], i["ShallowCol"])
    col = b.mix_col(foam, col, i["FoamCol"])
    bump = b.node("ShaderNodeBump")
    b._set(bump.inputs["Height"], i["Height"])
    b._set(bump.inputs["Distance"], 1.0)                    # height is in metres
    b._set(bump.inputs["Strength"], b.sub(1.0, b.mul(foam, 0.5)))
    p = b.node("ShaderNodeBsdfPrincipled")
    b._set(p.inputs["Base Color"], col)
    b._set(p.inputs["Roughness"], rough)
    p.inputs["IOR"].default_value = 1.333
    b._set(p.inputs["Specular IOR Level"], b.sub(0.5, b.mul(foam, 0.3)))
    b.l.new(bump.outputs["Normal"], p.inputs["Normal"])
    b.l.new(p.outputs[0], o["BSDF"])
    return ng


def _wake_group():
    """WK_Wake(Local, World, Time, Length, Beam, Speed, Trail) -> Height (m), Foam, Env (0..1 footprint).
    Local: position in the boat frame (+X forward, origin at mid-hull)."""
    ng = bpy.data.node_groups.get("WK_Wake")
    if ng:
        return ng
    F, V = "NodeSocketFloat", "NodeSocketVector"
    ng, b, i, o = _new_group("WK_Wake", [("Local", V), ("World", V), ("Time", F), ("Length", F), ("Beam", F),
                                         ("Speed", F), ("Trail", F)], [("Height", F), ("Foam", F), ("Env", F)])
    x, y, _ = b.sep(i["Local"])
    t, Lh = i["Time"], b.mul(i["Length"], 0.5)
    hb = b.mul(i["Beam"], 0.5)
    a = b.sub(Lh, x)                                        # distance behind the bow
    r = b.math("ABSOLUTE", y)
    sf = b.clamp01(b.div(i["Speed"], 3.0))                  # wake strength with speed
    v = b.mn(i["Speed"], 6.0)
    lam = b.mx(b.mul(b.mul(v, v), 2 * math.pi / G), 0.6)    # transverse wavelength 2 pi v^2 / g
    on = b.mul(b.mul(b.smooth(-0.5, 0.5, a), sf),
               b.sub(1.0, b.smooth(b.mul(i["Trail"], 0.75), i["Trail"], a)))   # behind the bow, not past the trail
    wpos = i["World"]
    # Kelvin arms (19.47 deg) with divergent crests, fading with distance
    d = b.sub(b.sub(r, b.mul(hb, 0.6)), b.mul(a, 0.3536))
    arm = b.gauss(d, b.madd(a, 0.035, 0.5))
    decay = b.math("EXPONENT", b.div(b.mul(a, -0.25), i["Length"]))
    arm_env = b.mul(b.mul(arm, decay), on)
    crest = b.math("SINE", b.div(b.mul(b.add(b.mul(a, 0.6), b.mul(r, 0.8)), 2 * math.pi), b.mul(lam, 0.6)))
    h = b.mul(b.mul(arm_env, crest), 0.16)
    # transverse waves inside the V
    ins = b.sub(1.0, b.smooth(-0.6, 0.6, d))
    tr_env = b.mul(b.mul(ins, on), b.math("EXPONENT", b.div(b.mul(a, -0.5), i["Length"])))
    h = b.madd(b.mul(tr_env, b.math("SINE", b.div(b.mul(a, 2 * math.pi), lam))), 0.05, h)
    # stern turbulence: a widening, decaying churned band
    us = b.sub(a, i["Length"])
    ws = b.madd(b.mx(us, 0.0), 0.07, b.mul(hb, 0.85))
    band = b.sub(1.0, b.smooth(b.mul(ws, 0.45), ws, r))
    st_env = b.mul(b.mul(band, b.smooth(b.mul(i["Length"], -0.12), 0.0, us)),
                   b.math("EXPONENT", b.div(b.mul(b.mx(us, 0.0), -1.0), b.madd(i["Length"], 0.8, 4.0))))
    st_env = b.mul(st_env, on)
    n1 = b.noise(wpos, 0.9, b.mul(t, 1.3), 3.0, 0.6, distortion=0.4)
    foam = b.mul(st_env, b.smooth(0.62, 0.45, b.sub(1.0, b.madd(st_env, 0.22, n1))))
    h = b.madd(b.mul(st_env, b.sub(b.noise(wpos, 2.3, b.mul(t, 2.1), 2.0, 0.5), 0.5)), 0.3, h)
    # bow wave: foam where the arms leave the hull
    fb = b.mul(b.mul(b.gauss(d, 0.45), b.sub(1.0, b.smooth(b.mul(i["Length"], 0.12), b.mul(i["Length"], 0.4), a))), on)
    n2 = b.noise(wpos, 1.6, b.mul(t, 1.7), 2.0, 0.6)
    foam = b.mx(foam, b.mul(fb, b.smooth(0.35, 0.6, n2)))
    foam = b.mx(foam, b.mul(b.mul(arm_env, b.smooth(0.55, 0.75, n2)), b.mul(decay, 0.5)))
    # white water needs speed for the hull's length: a displacement hull below Froude ~0.3 (a rowed cargo boat)
    # leaves ripples, not a white road; foam grows toward hull speed (Fr ~0.4-0.5)
    fr = b.div(i["Speed"], b.math("SQRT", b.mul(b.mx(i["Length"], 1.0), G)))
    foam = b.mul(foam, b.madd(b.smooth(0.22, 0.48, fr), 0.85, 0.15))
    # contact ring around the hull, also at rest: ripples running outward, a little foam
    ex, ey = b.div(x, Lh), b.div(y, hb)
    e = b.math("SQRT", b.add(b.mul(ex, ex), b.mul(ey, ey)))
    dout = b.mul(b.sub(e, 1.0), hb)
    outside = b.smooth(-0.05, 0.1, dout)
    ring_env = b.mul(outside, b.math("EXPONENT", b.div(b.mx(dout, 0.0), -1.6)))
    h = b.madd(b.mul(ring_env, b.math("SINE", b.sub(b.mul(dout, 2 * math.pi / 0.7), b.mul(t, 3.2)))), 0.012, h)
    foam = b.mx(foam, b.mul(b.mul(outside, b.gauss(dout, 0.35)), b.mul(b.smooth(0.45, 0.65, n2), 0.5)))
    env = b.mx(b.mx(arm_env, st_env), b.mx(b.mx(fb, ring_env), b.mul(tr_env, 0.6)))
    b.l.new(h, o["Height"])
    b.l.new(b.clamp01(foam), o["Foam"])
    b.l.new(b.mul(b.clamp01(env), outside), o["Env"])
    return ng


# ---------------------------------------------------------------- materials
def _key_linear(tree, node, pairs):
    """Key node.outputs[0] at (frame, value) pairs; linear, extrapolated."""
    sock = node.outputs[0]
    f, v = pairs[0]
    sock.default_value = v
    sock.keyframe_insert("default_value", frame=f)
    path = f'nodes["{node.name}"].outputs[0].default_value'
    fc = next(c for c in tree.animation_data.action.fcurves if c.data_path == path)
    if len(pairs) > 1:
        n0 = len(fc.keyframe_points)
        fc.keyframe_points.add(len(pairs) - 1)
        pts = fc.keyframe_points
        for k, (f, v) in enumerate(pairs[1:]):
            pts[n0 + k].co = (f, v)
    for p in fc.keyframe_points:
        p.interpolation = "LINEAR"
    fc.extrapolation = "LINEAR"
    fc.update()
    return fc


def _value(b, name, v):
    nd = b.node("ShaderNodeValue")
    nd.name = nd.label = name
    nd.outputs[0].default_value = v
    return nd


def _common(b, mat, params, pos):
    """Time, view distance, wave height -> (time socket, dist socket, height socket)."""
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    tn = _value(b, "wk_time", 0.0)
    _key_linear(mat.node_tree, tn, [(0.0, 0.0), (10000.0, 10000.0 / fps)])
    dist = b.node("ShaderNodeCameraData").outputs["View Distance"]
    fine = b.sub(1.0, b.clamp01(b.div(dist, params["fade_distance"])))
    hgt = b.group(_height_group(), Pos=pos, Time=tn.outputs[0], Flow=(*params["flow"], 0.0), Wind=(*params["wind"], 0.0),
                  Wave=params["wave_height"], Fine=fine)["Height"]
    return tn.outputs[0], dist, hgt


def _shade(b, params, height, foam, shallow, dist):
    st = STYLES[params["style"]]
    return b.group(_shade_group(), Height=height, Foam=foam, Shallow=shallow, Dist=dist, Body=(*st["body"], 1.0),
                   ShallowCol=(*st["shallow"], 1.0), FoamCol=(*st["foam"], 1.0), FadeDist=params["fade_distance"])["BSDF"]


def river_material(name, style="silty", flow=(0.0, 0.0), wind=(0.3, -1.0), wave_height=0.10, shallow_width=4.0,
                   fade_distance=400.0):
    """The surface material (reads the `wk_bank` vertex attribute written by river())."""
    params = dict(style=style, flow=tuple(flow), wind=tuple(wind), wave_height=wave_height, shallow_width=shallow_width,
                  fade_distance=fade_distance)
    m = bpy.data.materials.get(name)
    if m is not None and m.get("wk_river") == repr(params):
        return m
    m = bpy.data.materials.new(name) if m is None else m
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    if nt.animation_data:
        nt.animation_data_clear()
    b = _NB(nt)
    pos = b.node("ShaderNodeNewGeometry").outputs["Position"]
    t, dist, h = _common(b, m, params, pos)
    bank = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="wk_bank").outputs["Fac"]
    shallow = b.sub(1.0, b.smooth(0.0, shallow_width, bank))
    # waves lapping at the bank: ripples running in, a broken foam line that breathes
    lap = b.madd(b.math("SINE", b.add(b.mul(t, 1.4), b.mul(b.noise(pos, 0.12, 0.0, 1.0), 9.0))), 0.25, 0.75)
    edge = b.sub(1.0, b.smooth(b.mul(lap, 0.25), b.mul(lap, 0.9), bank))
    broken = b.smooth(0.38, 0.58, b.noise(pos, 1.6, b.mul(t, 0.35), 2.0, 0.6))
    foam = b.mul(edge, broken)
    # drifting scum patches carried by the current (sparse)
    fx, fy = params["flow"]
    drift = b.vec("SUBTRACT", pos, b.vec("SCALE", (fx, fy, 0.0), scale=t))
    scum = b.mul(b.smooth(0.74, 0.82, b.noise(drift, 0.08, 0.0, 3.0, 0.6, distortion=0.6)), 0.07)
    foam = b.mx(foam, scum)
    near = b.sub(1.0, b.smooth(0.0, 2.5, bank))
    h = b.madd(b.mul(near, b.math("SINE", b.sub(b.mul(bank, 7.0), b.mul(t, 2.6)))), 0.012, h)
    out = b.node("ShaderNodeOutputMaterial")
    b.l.new(_shade(b, params, h, foam, shallow, dist), out.inputs["Surface"])
    m["wk_river"] = repr(params)
    m["wk_params"] = params
    return m


def _wake_material(name, params, length, beam, speed_keys, trail_keys, bounds=None):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    if nt.animation_data:
        nt.animation_data_clear()
    b = _NB(nt)
    pos = b.node("ShaderNodeNewGeometry").outputs["Position"]
    local = b.node("ShaderNodeTexCoord").outputs["Object"]
    t, dist, h = _common(b, m, params, pos)
    sp, tr = _value(b, "wk_speed", 0.0), _value(b, "wk_trail", 0.0)
    _key_linear(nt, sp, speed_keys)
    _key_linear(nt, tr, trail_keys)
    for fc in nt.animation_data.action.fcurves:
        if "wk_speed" in fc.data_path or "wk_trail" in fc.data_path:
            fc.extrapolation = "CONSTANT"
    wk = b.group(_wake_group(), Local=local, World=pos, Time=t, Length=length, Beam=beam, Speed=sp.outputs[0],
                 Trail=tr.outputs[0])
    shade = _shade(b, params, b.add(h, wk["Height"]), wk["Foam"], 0.0, dist)
    mask = b.clamp01(b.mx(b.mul(wk["Env"], 5.0), b.mul(wk["Foam"], 4.0)))
    if bounds is not None:                                  # never past the banks: a wake on a field is a road
        px, py, _ = b.sep(pos)
        x0, x1, y0, y1 = bounds
        cx = b.smooth(x0 + 0.3, x0 + 2.0, px)
        cx.node.label = "wk_wake_clip"                      # worldqa: this decal is clipped to its surface
        inside = b.mul(b.mul(cx, b.smooth(x1 - 0.3, x1 - 2.0, px)),
                       b.mul(b.smooth(y0 + 0.3, y0 + 2.0, py), b.smooth(y1 - 0.3, y1 - 2.0, py)))
        mask = b.mul(mask, inside)
    mix = b.node("ShaderNodeMixShader")
    b._set(mix.inputs[0], mask)
    b.l.new(b.node("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    b.l.new(shade, mix.inputs[2])
    out = b.node("ShaderNodeOutputMaterial")
    b.l.new(mix.outputs[0], out.inputs["Surface"])
    return m


# ---------------------------------------------------------------- surfaces
def _world(ob):
    """World matrix without a depsgraph update: objects moved by a script (e.g. lowered onto terrain) keep
    a stale matrix_world until the next evaluation."""
    if ob.parent is None:
        return ob.matrix_basis.copy()
    return _world(ob.parent) @ ob.matrix_parent_inverse @ ob.matrix_basis


def _bounds(target):
    """(x0, x1, y0, y1, z_top) in world space of an object (its bounding box) or a bounds tuple."""
    if isinstance(target, bpy.types.Object):
        M = _world(target)
        cs = [M @ Vector(c) for c in target.bound_box]
        return (min(c.x for c in cs), max(c.x for c in cs), min(c.y for c in cs), max(c.y for c in cs), max(c.z for c in cs))
    x0, x1, y0, y1, z = target
    return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), z)


EDGES = ("y0", "x1", "y1", "x0")


def _edge_geom(edge, bb):
    """Edge as (fixed axis 0=x/1=y, fixed value, span lo, span hi, outward normal)."""
    x0, x1, y0, y1, _ = bb
    return {"x0": (0, x0, y0, y1, (-1, 0)), "x1": (0, x1, y0, y1, (1, 0)),
            "y0": (1, y0, x0, x1, (0, -1)), "y1": (1, y1, x0, x1, (0, 1))}[edge]


def _bank_segments(bb, others, banks, tol=1.0):
    """{edge: [(lo, hi), ...]} parts of each edge that are banks: the edge minus where another surface
    continues the water past it (a canal mouth on a harbour, a branch on a river)."""
    out = {}
    for e in EDGES:
        if banks != "auto" and e not in banks:
            continue
        ax, v, lo, hi, (nx, ny) = _edge_geom(e, bb)
        cut = []
        if banks == "auto":
            for o in others:
                a0, a1, b0, b1, _ = _bounds(o)
                if ax == 0:                                     # the other must straddle or start at x = v, outward
                    beyond = a1 > v + tol if nx > 0 else a0 < v - tol
                    if a0 - tol <= v <= a1 + tol and beyond:
                        cut.append((max(lo, b0), min(hi, b1)))
                else:
                    beyond = b1 > v + tol if ny > 0 else b0 < v - tol
                    if b0 - tol <= v <= b1 + tol and beyond:
                        cut.append((max(lo, a0), min(hi, a1)))
        segs, cur = [], lo
        for c0, c1 in sorted(c for c in cut if c[1] > c[0]):
            if c0 > cur + tol:
                segs.append((cur, c0))
            cur = max(cur, c1)
        if hi > cur + tol:
            segs.append((cur, hi))
        if segs:
            out[e] = segs
    return out


def _seg_points(edge, seg, bb):
    ax, v, _, _, _ = _edge_geom(edge, bb)
    return ((v, seg[0]), (v, seg[1])) if ax == 0 else ((seg[0], v), (seg[1], v))


def _dist_seg(px, py, p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - p[0]) * dx + (py - p[1]) * dy) / L2))
    return math.hypot(px - p[0] - u * dx, py - p[1] - u * dy)


def _lines(a0, a1, cell, anchors):
    """Grid lines from a0 to a1 every ~cell, plus graded lines on the water side of each anchor
    ((position, +1 / -1 / 0 for both sides))."""
    s = {a0, a1}
    n = max(1, int(math.ceil((a1 - a0) / cell)))
    s |= {a0 + (a1 - a0) * k / n for k in range(n + 1)}
    for p, side in anchors:
        s.add(p)
        for off in BANK_STEPS:
            for sg in ((1, -1) if side == 0 else (side,)):
                q = p + sg * off
                if a0 < q < a1:
                    s.add(q)
    return sorted(s)


def river(target, name=None, *, style="silty", flow=(0.0, 0.0), wind=(0.3, -1.0), wave_height=0.10, banks="auto",
          others=(), skirt=0.4, cell=40.0, shallow_width=4.0, fade_distance=400.0, material=None):
    """Make `target` (a flat water object, or bounds (x0, x1, y0, y1, z)) a river surface; returns the object.

    flow: current (m/s, x/y); wind: direction the wind waves travel; wave_height: chop, crest to trough (m).
    banks: "auto" (every edge is a bank except where one of `others` continues the water past it), or a set
        of "x0", "x1", "y0", "y1" (whole edges).
    skirt: depth of the wall hung under the banks (the surface usually floats a little above the ground).
    An existing object keeps its name, transform, parent and children; only its mesh and material change.
    """
    bb = _bounds(target)
    x0, x1, y0, y1, z = bb
    others = [o for o in others if o is not target]
    segs = _bank_segments(bb, others, banks)
    ax_x, ax_y = [], []
    for e, ss in segs.items():
        ax, v, _, _, (nx, ny) = _edge_geom(e, bb)
        inward = -(nx if ax == 0 else ny)
        (ax_x if ax == 0 else ax_y).append((v, inward))
        for s0, s1 in ss:                                   # resolve the corners of a mouth along the edge
            for p in (s0, s1):
                (ax_y if ax == 0 else ax_x).append((p, 0))
    if "y0" in segs and "y1" in segs:
        ax_y.append(((y0 + y1) / 2, 0))
    if "x0" in segs and "x1" in segs:
        ax_x.append(((x0 + x1) / 2, 0))
    xs = _lines(x0, x1, cell, ax_x)
    ys = _lines(y0, y1, cell, ax_y)
    pts = [_seg_points(e, sg, bb) for e, ss in segs.items() for sg in ss]
    if isinstance(target, bpy.types.Object):
        ob = target
        name = name or ob.name
    else:
        name = name or "river"
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        bpy.context.scene.collection.objects.link(ob)
    Mw = _world(ob)
    inv = Mw.inverted()

    def bank_dist(x, y):
        return min([_dist_seg(x, y, p, q) for p, q in pts] + [1e4])
    bm = bmesh.new()
    lay = bm.verts.layers.float.new("wk_bank")
    grid = []
    for yv in ys:
        row = []
        for xv in xs:
            vt = bm.verts.new(inv @ Vector((xv, yv, z)))
            vt[lay] = bank_dist(xv, yv)
            row.append(vt)
        grid.append(row)
    for j in range(len(ys) - 1):
        for k in range(len(xs) - 1):
            bm.faces.new((grid[j][k], grid[j][k + 1], grid[j + 1][k + 1], grid[j + 1][k]))
    if skirt > 0:                                            # walls under the banks (outward normals)
        rims = {"y0": [(grid[0][k], xs[k]) for k in range(len(xs))],
                "x1": [(grid[j][-1], ys[j]) for j in range(len(ys))],
                "y1": [(grid[-1][k], xs[k]) for k in reversed(range(len(xs)))],
                "x0": [(grid[j][0], ys[j]) for j in reversed(range(len(ys)))]}
        for e, ss in segs.items():
            vs = rims[e]
            low = {}
            for k in range(len(vs) - 1):
                (va, pa), (vb, pb) = vs[k], vs[k + 1]
                mid = (pa + pb) / 2
                if not any(s0 - 1e-6 <= mid <= s1 + 1e-6 for s0, s1 in ss):
                    continue
                for vt in (va, vb):
                    if vt not in low:
                        w = Mw @ vt.co
                        lv = bm.verts.new(inv @ Vector((w.x, w.y, z - skirt)))
                        lv[lay] = 0.0
                        low[vt] = lv
                bm.faces.new((vb, va, low[va], low[vb]))
    me = bpy.data.meshes.new(name + "_river")
    bm.to_mesh(me)
    bm.free()
    old = ob.data
    ob.data = me
    if old is not None and old.users == 0:
        bpy.data.meshes.remove(old)
    m = material or river_material(f"wk_river_{name}", style, flow, wind, wave_height, shallow_width, fade_distance)
    me.materials.append(m)
    ob.visible_shadow = False
    ob["wk_river"] = [x0, x1, y0, y1, z]
    ob["wk_banks"] = {e: [v for sg in ss for v in sg] for e, ss in segs.items()}       # edge: [lo, hi, lo, hi...]
    return ob


def bank_strip(surface, width=3.0, drop=0.45, name=None):
    """Wet mud on the land side of the banks of a river() surface: from the waterline (dark, glossy)
    outward and down by `drop` m, drying as it goes. Parented to the surface."""
    bb = tuple(surface["wk_river"])
    z = bb[4]
    m = bpy.data.materials.get("wk_wet_bank")
    if m is None:
        m = bpy.data.materials.new("wk_wet_bank")
        m.use_nodes = True
        nt = m.node_tree
        b = _NB(nt)
        p = nt.nodes["Principled BSDF"]
        wet = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="wk_wet").outputs["Fac"]
        pos = b.node("ShaderNodeNewGeometry").outputs["Position"]
        n = b.noise(pos, 0.7, 0.0, 6.0, 0.6)
        w = b.clamp01(b.madd(b.sub(n, 0.5), 0.6, wet))
        b._set(p.inputs["Base Color"], b.mix_col(w, (0.20, 0.155, 0.105, 1.0), (0.055, 0.042, 0.03, 1.0)))
        b._set(p.inputs["Roughness"], b.mix_f(w, 0.85, 0.18))
        bump = b.node("ShaderNodeBump")
        b._set(bump.inputs["Height"], b.noise(pos, 3.0, 0.0, 4.0, 0.6))
        b._set(bump.inputs["Distance"], 0.02)
        b.l.new(bump.outputs["Normal"], p.inputs["Normal"])
    inv = _world(surface).inverted()
    bm = bmesh.new()
    lay = bm.verts.layers.float.new("wk_wet")
    banks = surface.get("wk_banks", {})
    for e, s0, s1 in [(e, f[k], f[k + 1]) for e, f in banks.items() for k in range(0, len(f), 2)]:
        (ax, ay), (bx, by) = _seg_points(e, (s0, s1), bb)
        nx, ny = _edge_geom(e, bb)[4]
        L = math.hypot(bx - ax, by - ay)
        n = max(1, int(L / 6.0))
        rows = []
        for k in range(n + 1):
            px, py = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
            vs = []
            for u, zz, wv in ((0.0, z - 0.03, 1.0), (0.35, z - 0.12, 0.8), (1.0, z - drop, 0.0)):
                vt = bm.verts.new(inv @ Vector((px + nx * width * u, py + ny * width * u, zz)))
                vt[lay] = wv
                vs.append(vt)
            rows.append(vs)
        for k in range(n):
            for s in range(2):
                bm.faces.new((rows[k][s], rows[k][s + 1], rows[k + 1][s + 1], rows[k + 1][s]))
    me = bpy.data.meshes.new((name or surface.name) + "_wetbank")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        if p.normal.z < 0:
            p.flip()
    me.materials.append(m)
    ob = bpy.data.objects.new((name or surface.name) + "_wetbank", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = surface
    return ob


# ---------------------------------------------------------------- wakes
def _loc_curves(ob):
    ad = ob.animation_data
    if not ad or not ad.action:
        return None
    fcs = [None, None, None]
    for fc in ad.action.fcurves:
        if fc.data_path == "location" and fc.array_index < 3:
            fcs[fc.array_index] = fc
    return fcs if any(fcs) else None


def motion(ob, frames=None, step=2):
    """[(frame, speed m/s, travelled m)] for an object moved by location keys (no parent); travelled
    counts from 20 s before the range (with extrapolated keys the object was already moving)."""
    sc = bpy.context.scene
    fps = sc.render.fps / sc.render.fps_base
    f0, f1 = frames or (sc.frame_start, sc.frame_end)
    fcs = _loc_curves(ob)
    base = ob.location.copy()

    def at(f):
        if not fcs:
            return base
        return Vector([fcs[i].evaluate(f) if fcs[i] else base[i] for i in range(3)])
    out, trav = [], 0.0
    pre = int(20 * fps)
    prev = at(f0 - pre)
    for f in range(f0 - pre, f1 + step + 1, step):
        p = at(f)
        d = (p - prev).xy.length
        trav += d
        prev = p
        if f >= f0:
            out.append((f, d * fps / step, trav))
    return out


def wake(boat, *, surface=None, water_z=None, length=None, beam=None, frames=None, trail_max=None, name=None):
    """A wake decal following `boat` (its animated transform; local +X forward). Returns the decal object.

    surface: the river() object it floats on (its material settings are matched); water_z: world height
    of the water when no surface is given. length/beam default to the bounding box of the boat's meshes.
    """
    if length is None or beam is None:
        cs = []
        for ch in boat.children_recursive:
            if ch.type == "MESH":
                M = _world(boat).inverted() @ _world(ch)
                cs += [M @ Vector(c) for c in ch.bound_box]
        if cs:
            length = length or (max(c.x for c in cs) - min(c.x for c in cs))
            beam = beam or (max(c.y for c in cs) - min(c.y for c in cs))
    length, beam = length or 10.0, beam or 3.0
    if surface is not None:
        params = dict(surface.active_material["wk_params"]) if surface.active_material and \
            surface.active_material.get("wk_params") else None
        water_z = surface["wk_river"][4] if water_z is None else water_z
    else:
        params = None
    params = params or dict(style="silty", flow=(0.0, 0.0), wind=(0.3, -1.0), wave_height=0.1, shallow_width=4.0,
                            fade_distance=400.0)
    params = {k: (tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v) for k, v in params.items()}
    if water_z is None:
        water_z = 0.0
    mo = motion(boat, frames)
    vmax = max((s for _, s, _ in mo), default=0.0)
    trail_max = trail_max or min(5.0 * length, 120.0)
    speed_keys = [(f, s) for f, s, _ in mo] or [(0, 0.0)]
    trail_keys = [(f, min(tr, trail_max)) for f, _, tr in mo] or [(0, 0.0)]
    hb = beam / 2
    xb = length / 2 + 2.5
    if vmax > 0.2:                                          # V footprint behind the bow
        T = max(min(trail_max, max(tr for _, tr in trail_keys)), length)
        x_end = length / 2 - T - 2.0
        hw1 = max(hb + 2.5, hb * 0.6 + 0.3536 * length + 2.5)
        we = hb * 0.6 + 0.3536 * T + 2 * (0.5 + 0.035 * T) + 2.0
        poly = [(xb, -hb - 2.5), (xb, hb + 2.5), (-length / 2, hw1), (x_end, we), (x_end, -we), (-length / 2, -hw1)]
    else:                                                   # at rest: the contact ring only
        poly = [(xb, -hb - 2.5), (xb, hb + 2.5), (-xb, hb + 2.5), (-xb, -hb - 2.5)]
    name = name or f"{boat.name}_wake"
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x, y, 0.0) for x, y in poly], [], [list(range(len(poly)))])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = boat
    ob.matrix_parent_inverse.identity()
    ob.location = (0.0, 0.0, water_z + 0.015 - _world(boat).translation.z)
    ob.visible_shadow = False
    bounds = tuple(surface["wk_river"][:4]) if surface is not None and surface.get("wk_river") else None
    me.materials.append(_wake_material(f"wk_wake_{boat.name}", params, length, beam, speed_keys, trail_keys, bounds))
    ob["wk_wake"] = dict(length=length, beam=beam, vmax=vmax)
    return ob


def pool_material(name, N, start=1, body=(0.006, 0.009, 0.012), rough=0.025, ripple=0.03, scale=1.2, rings=(),
                  ring_gate=None, wavelength=0.45, laps=24, decay=1.6, ring_height=0.5, rain=None, rain_gate=None,
                  rain_rest=0.3, clear=False, film_tint=(0.35, 0.37, 0.4)):
    """Still water for a room, loop-safe: a dark mirror (`body` colour, `rough`, IOR 1.33) whose slow ripples are
    loops.loop_noise at `scale` (bump `ripple`), periodic in `N` frames from `start`; for each world point (x, y)
    in `rings`, circular waves `wavelength` m apart running out `laps` (an integer) times per loop and fading over
    `decay` m,
    times the driver expression `ring_gate` (e.g. loops.window: they spread while a door opens). rain: drops
    striking (or leaving) the surface, (cells per metre, laps, height) or a list of such layers: every cell of a
    2D Voronoi holds one ring that grows and fades `laps` (an integer) times per loop from its own random moment,
    times rain_rest..1 with the driver expression `rain_gate` (a downpour at a room's peak). Its clock is the
    angle of driven cos(p) and sin(p) (values that repeat every loop). Tagged wk_glossy (a mirror on purpose for
    the asset QA). clear: a thin film over a floor (a puddle) instead of deep water: see-through where you look
    down (the cobbles show, and light passes to them), a mirror at grazing angles (Fresnel at IOR 1.33); an opaque
    dark mirror read as a black hole cut in the street (the upward-rain review, 2026-12-06). film_tint darkens what
    shows through (water darkens the ground under it): untinted, the film vanished (the second review)."""
    from . import loops
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    Nn, L = nt.nodes, nt.links
    b = Nn["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*body, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["IOR"].default_value = 1.33
    geo = Nn.new("ShaderNodeNewGeometry")
    g = Nn.new("ShaderNodeGroup")
    g.node_tree = loops.loop_noise(N, start=start)
    g.inputs["Scale"].default_value, g.inputs["Detail"].default_value = scale, 3.0
    L.new(geo.outputs["Position"], g.inputs["Vector"])
    b1 = Nn.new("ShaderNodeBump")
    b1.inputs["Strength"].default_value = ripple
    L.new(g.outputs["Fac"], b1.inputs["Height"])
    normal = b1.outputs["Normal"]

    def op(kind, a, bb=None):
        n = Nn.new("ShaderNodeMath")
        n.operation = kind
        for i, v in enumerate((a, bb)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    sep = Nn.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs["Vector"])
    flat = Nn.new("ShaderNodeCombineXYZ")
    L.new(sep.outputs["X"], flat.inputs["X"])
    L.new(sep.outputs["Y"], flat.inputs["Y"])
    if rings:
        trig = {}                                    # cos and sin of the wave phase: values that repeat every loop
        for nm, fn in (("wk_ring_cos", "cos"), ("wk_ring_sin", "sin")):     # (p itself climbs 2pi: loops.check)
            v = Nn.new("ShaderNodeValue")
            v.name = v.label = nm
            loops.driver(v.outputs[0], "default_value", None, N, f"{fn}(p*{int(laps)})", start=start)
            trig[fn] = v.outputs[0]
        gate = Nn.new("ShaderNodeValue")
        gate.name = gate.label = "wk_ring_gate"
        gate.outputs[0].default_value = 1.0
        if ring_gate:
            loops.driver(gate.outputs[0], "default_value", None, N, ring_gate, start=start)
        total = None
        for (cx, cy) in rings:
            d = Nn.new("ShaderNodeVectorMath")
            d.operation = "DISTANCE"
            L.new(flat.outputs[0], d.inputs[0])
            d.inputs[1].default_value = (cx, cy, 0.0)
            dist = d.outputs["Value"]
            kd = op("MULTIPLY", dist, 2 * math.pi / wavelength)       # sin(kd - L p), expanded
            wave = op("SUBTRACT", op("MULTIPLY", op("SINE", kd), trig["cos"]), op("MULTIPLY", op("COSINE", kd), trig["sin"]))
            env = op("EXPONENT", op("MULTIPLY", dist, -1.0 / decay))
            h = op("MULTIPLY", wave, env)
            total = h if total is None else op("ADD", total, h)
        b2 = Nn.new("ShaderNodeBump")
        b2.inputs["Strength"].default_value = ring_height
        b2.inputs["Distance"].default_value = 0.02
        L.new(op("MULTIPLY", total, gate.outputs[0]), b2.inputs["Height"])
        L.new(normal, b2.inputs["Normal"])
        normal = b2.outputs["Normal"]
    if rain:
        layers = [rain] if isinstance(rain[0], (int, float)) else list(rain)
        clock = {}
        for nm, fn in (("wk_rain_cos", "cos"), ("wk_rain_sin", "sin")):
            v = Nn.new("ShaderNodeValue")
            v.name = v.label = nm
            loops.driver(v.outputs[0], "default_value", None, N, f"{fn}(p)", start=start)
            clock[fn] = v.outputs[0]
        t = op("FRACT", op("DIVIDE", op("ARCTAN2", clock["sin"], clock["cos"]), 2 * math.pi))   # 0..1 round the loop
        rg = Nn.new("ShaderNodeValue")
        rg.name = rg.label = "wk_rain_gate"
        rg.outputs[0].default_value = 1.0
        if rain_gate:
            loops.driver(rg.outputs[0], "default_value", None, N, f"({rain_rest:.4f} + {1 - rain_rest:.4f}*{rain_gate})",
                         start=start)
        total = None
        for j, (cells, lp, height) in enumerate(layers):
            vor = Nn.new("ShaderNodeTexVoronoi")
            vor.voronoi_dimensions = "2D"
            vor.inputs["Scale"].default_value = cells
            L.new(flat.outputs[0], vor.inputs["Vector"])
            sc = Nn.new("ShaderNodeSeparateColor")
            L.new(vor.outputs["Color"], sc.inputs["Color"])
            age = op("FRACT", op("ADD", op("MULTIPLY", t, float(int(lp))), sc.outputs[j % 3]))   # exact: integer laps
            x = op("DIVIDE", op("SUBTRACT", vor.outputs["Distance"], op("MULTIPLY", age, 0.45)), 0.07)
            ring = op("MULTIPLY", op("MAXIMUM", op("SUBTRACT", 1.0, op("ABSOLUTE", x)), 0.0), op("SUBTRACT", 1.0, age))
            h = op("MULTIPLY", ring, height)
            total = h if total is None else op("ADD", total, h)
        b3 = Nn.new("ShaderNodeBump")
        b3.inputs["Distance"].default_value = 0.005
        L.new(op("MULTIPLY", total, rg.outputs[0]), b3.inputs["Height"])
        L.new(normal, b3.inputs["Normal"])
        normal = b3.outputs["Normal"]
    L.new(normal, b.inputs["Normal"])
    if clear:                                        # a film: transparent through, glossy by Fresnel
        out = next(n for n in Nn if n.type == "OUTPUT_MATERIAL")
        fr, tp, gl, mx = (Nn.new("ShaderNodeFresnel"), Nn.new("ShaderNodeBsdfTransparent"),
                          Nn.new("ShaderNodeBsdfGlossy"), Nn.new("ShaderNodeMixShader"))
        fr.inputs["IOR"].default_value = 1.33
        tp.inputs["Color"].default_value = (*film_tint, 1)
        gl.inputs["Roughness"].default_value = rough
        L.new(normal, fr.inputs["Normal"])
        L.new(normal, gl.inputs["Normal"])
        L.new(fr.outputs[0], mx.inputs["Fac"])
        L.new(tp.outputs[0], mx.inputs[1])
        L.new(gl.outputs[0], mx.inputs[2])
        L.new(mx.outputs[0], out.inputs["Surface"])
        m["wk_film"] = True
    m["wk_glossy"] = True
    return m


def pool(room, z, mat, s0=None, s1=None, y0=None, y1=None, steps=24, collection=None, name=None):
    """A flat water surface across a room (interiors.Segment, or anything with frame(s, y, z) / length / width /
    radius / name) at height `z`, from s0 to s1 and y0 to y1 (default: wall to wall, end to end), facing up.
    Returns the object."""
    s0 = -room.length / 2 if s0 is None else s0
    s1 = room.length / 2 if s1 is None else s1
    y0 = -room.width / 2 if y0 is None else y0
    y1 = room.width / 2 if y1 is None else y1
    n = steps if room.radius else 1
    bm = bmesh.new()
    rows = [[bm.verts.new(room.frame(s0 + (s1 - s0) * i / n, y, z)[0]) for i in range(n + 1)] for y in (y0, y1)]
    for i in range(n):
        f = bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
        f.normal_update()
        if f.normal.z < 0:
            f.normal_flip()
    me = bpy.data.meshes.new(name or f"{room.name}_water")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(me.name, me)
    (collection or bpy.context.collection).objects.link(ob)
    return ob
