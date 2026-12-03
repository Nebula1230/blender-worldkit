"""Cinema atmosphere for outdoor shots, one call per shot (Cycles; the compositor runs on the GPU).

    from worldkit import atmosphere
    info = atmosphere.apply(scene, preset="golden_hour", camera_far=6000, quality="gpu_final", regions=[
        dict(kind="shafts", bounds=(x0, x1, y0, y1, z0, z1)),          # dust in a pit / palm grove: sun shafts
        dict(kind="mist", bounds=(x0, x1, y0, y1, z_water), height=3),  # low mist over water or fields
        dict(kind="dust", bounds=(x0, x1, y0, y1, z0, z1)),            # a dust layer over a work zone
    ])

Call it once the shot is complete: after the sky (worldkit.sky.apply or a Nishita world), the camera animation,
the terrain, and finish.render_preset (the compositor sizes follow the resolution).

What it builds:
  1. Aerial perspective in the compositor, from the mist pass (true ray distance) and the position pass
     (height): the exact optical depth of an exponential-height atmosphere between the camera and each pixel,
     so haze grows with distance, thickens in valleys and thins for downward views from altitude. Its colour
     is the sky's own: the sky just above the horizon in this frame (inpainted down onto the terrain near it,
     so the far ground melts into the sky: soft horizon), the frame's mean horizon-band colour elsewhere, and
     the photographed sky's measured horizon radiance when no sky is in view. The sky itself is never touched.
     Cost: a few full-frame passes on the GPU compositor, no path-tracing cost.
  2. Heat shimmer (noon presets): a compositor displacement of distant, low pixels by a tileable noise that
     drifts upward; animated by drivers on `frame` (simple expressions: no Python at render time).
  3. Bounded, homogeneous volumes (worldkit.volumes soft ellipsoids) for sun shafts, low mist and dust layers:
     Cycles integrates them analytically, so they cost almost nothing per pixel. Only small shaft regions get a
     ray-marched dust texture, at final quality.
Each region is thinned so it never veils the view beyond REGION_OD_MAX (optical depth along the camera's rays at
the shot's start, middle and end): no milky pit, no monument turned to glass behind a shaft volume.
Never a world volume (it blacks out outdoor shots). Old mist-pass haze mixes in the compositor are bypassed
(their world mist settings are gone once a new sky world is set). Presets: PRESETS below.
"""
import json
import math
import re

import bpy
from mathutils import Vector

from . import volumes

# visibility: distance (m) where ground-level haze reaches ~95 % of max_opacity; scale_height: exponential
# height of the hazy layer (m); start: clear distance (m); shimmer: 0..1; floor: dimmest haze colour, as a
# fraction of the sky's horizon radiance (never a dark veil).
PRESETS = {
    "dawn":        dict(visibility=4000, scale_height=35, max_opacity=0.85, start=15, shimmer=0.0,
                        tint=(0.98, 0.86, 0.80), mist_density=0.014, mist_height=3.0, mist_color=(0.88, 0.9, 0.96),
                        shaft_density=0.016, shaft_color=(1.0, 0.92, 0.82), shaft_anisotropy=0.78,
                        dust_density=0.004, dust_color=(0.95, 0.84, 0.72)),
    "morning":     dict(visibility=6000, scale_height=60, max_opacity=0.8, start=25, shimmer=0.0,
                        tint=(0.92, 0.9, 0.88), mist_density=0.010, mist_height=3.0, mist_color=(0.88, 0.9, 0.94),
                        shaft_density=0.010, shaft_color=(1.0, 0.95, 0.88), shaft_anisotropy=0.72,
                        dust_density=0.004, dust_color=(0.92, 0.84, 0.72)),
    "golden_hour": dict(visibility=7000, scale_height=110, max_opacity=0.8, start=30, shimmer=0.0,
                        tint=(1.0, 0.84, 0.66), mist_density=0.006, mist_height=2.5, mist_color=(0.95, 0.88, 0.8),
                        shaft_density=0.014, shaft_color=(1.0, 0.86, 0.66), shaft_anisotropy=0.78,
                        dust_density=0.005, dust_color=(0.96, 0.8, 0.6)),
    "noon":        dict(visibility=9000, scale_height=220, max_opacity=0.7, start=40, shimmer=1.0,
                        tint=(0.9, 0.88, 0.84), mist_density=0.0, mist_height=2.0, mist_color=(0.9, 0.9, 0.9),
                        shaft_density=0.008, shaft_color=(1.0, 0.95, 0.88), shaft_anisotropy=0.7,
                        dust_density=0.004, dust_color=(0.9, 0.8, 0.66)),
    "clear_noon":  dict(visibility=16000, scale_height=300, max_opacity=0.6, start=60, shimmer=0.8,
                        tint=(0.82, 0.88, 0.96), mist_density=0.0, mist_height=2.0, mist_color=(0.9, 0.9, 0.9),
                        shaft_density=0.006, shaft_color=(1.0, 0.96, 0.9), shaft_anisotropy=0.7,
                        dust_density=0.003, dust_color=(0.9, 0.82, 0.7)),
    "dusk":        dict(visibility=5000, scale_height=80, max_opacity=0.82, start=25, shimmer=0.0,
                        tint=(0.9, 0.72, 0.66), mist_density=0.008, mist_height=3.0, mist_color=(0.8, 0.82, 0.9),
                        shaft_density=0.012, shaft_color=(1.0, 0.8, 0.6), shaft_anisotropy=0.78,
                        dust_density=0.004, dust_color=(0.9, 0.76, 0.6)),
    "overcast":    dict(visibility=3500, scale_height=150, max_opacity=0.85, start=15, shimmer=0.0,
                        tint=(0.86, 0.88, 0.9), mist_density=0.008, mist_height=4.0, mist_color=(0.86, 0.88, 0.9),
                        shaft_density=0.0, shaft_color=(1, 1, 1), shaft_anisotropy=0.3,
                        dust_density=0.003, dust_color=(0.86, 0.84, 0.8)),
}

# preview keeps the same look (same compositor, same volumes) and only drops the ray-marched dust texture
QUALITY = {"preview": dict(texture=False, segments=24, rings=12, step=1.5, max_steps=128),
           "final": dict(texture=True, segments=32, rings=16, step=0.8, max_steps=256)}

TAG = "worldkit_atmos"
# a region (shafts, mist, dust) never veils the view more than this optical depth (80th percentile of a 5 x 5 grid
# of view rays stopped at the first solid, worst of the shot's start, middle and end): seen lengthwise, a shaft volume over a ramp or a dust layer across a pit
# turned a monument into a lavender "glass" wedge and a quarry milky; denser regions are thinned to it
REGION_OD_MAX = 0.25


# ---------------------------------------------------------------- the sun and the sky's horizon colour
def _env_pixels(img, w=512):
    """RGB pixels (rows bottom -> top) of an equirectangular image, downscaled to w x w/2 on a copy."""
    import numpy as np
    src = img
    tmp = None
    if img.size[0] > w:
        tmp = img.copy()
        tmp.scale(w, w // 2)
        src = tmp
    W, H = src.size
    px = np.empty(W * H * 4, dtype=np.float32)
    src.pixels.foreach_get(px)
    if tmp is not None:
        bpy.data.images.remove(tmp)
    return px.reshape(H, W, 4)[:, :, :3].astype(np.float64)


def _equirect_sun_and_horizon(img, rot_z, strength):
    """Sun (compass az, elevation) and horizon radiance (RGB, scene units) of a world Environment texture turned
    by a Mapping node rotation rot_z (worldkit.sky convention)."""
    import numpy as np
    px = _env_pixels(img)
    H, W, _ = px.shape
    el = ((np.arange(H) + 0.5) / H - 0.5) * math.pi
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    up = el > 0
    r, c = np.unravel_index(np.argmax(np.where(up[:, None], lum, 0)), lum.shape)
    phi_img = (0.5 - (c + 0.5) / W) * 2 * math.pi
    phi = phi_img - rot_z                                       # Generated coords are turned by rot_z before lookup
    s_el = el[r]
    d = Vector((math.cos(s_el) * math.cos(phi), math.cos(s_el) * math.sin(phi), math.sin(s_el)))
    band = (el > math.radians(1.0)) & (el < math.radians(6.0))
    hz = px[band].reshape(-1, 3)
    hl = hz @ np.array([0.2126, 0.7152, 0.0722])
    keep = hl < np.percentile(hl, 97)                           # the sun's glare does not set the haze colour
    horizon = (hz[keep].mean(0) * strength).tolist()
    return d, horizon


def sun_and_sky(scene):
    """{'dir': unit Vector towards the sun, 'az', 'el', 'horizon': RGB radiance, 'measured': bool, 'source'}."""
    w = scene.world
    nt = w.node_tree if (w and w.use_nodes) else None
    if nt:
        env = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeTexEnvironment" and n.image), None)
        bg = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBackground"), None)
        if env is not None and bg is not None:
            mp = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeMapping"), None)
            rot = mp.inputs["Rotation"].default_value[2] if mp else 0.0
            try:
                d, horizon = _equirect_sun_and_horizon(env.image, rot, bg.inputs["Strength"].default_value)
                return _sun(d, horizon, True, "hdri:" + re.sub(r"^sky_|\.\d+$", "", w.name))
            except Exception as e:                              # unreadable image: fall through to the lamp
                print(f"[atmosphere] sky image not analysed ({type(e).__name__}: {e})", flush=True)
        sky = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeTexSky"), None)
        if sky is not None and getattr(sky, "sky_type", "") == "NISHITA":
            az, el = sky.sun_rotation, sky.sun_elevation
            d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
            e = _lamp_energy(scene) or 5.0
            return _sun(d, [0.1 * e] * 3, False, "nishita")
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            d = (o.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
            return _sun(d, [0.1 * o.data.energy] * 3, False, "lamp:" + o.name)
    return _sun(Vector((0.5, -0.5, 0.7)).normalized(), [0.5, 0.5, 0.5], False, "default")


def _lamp_energy(scene):
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render:
            return o.data.energy
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            return o.data.energy
    return None


def _sun(d, horizon, measured, source):
    d = Vector(d).normalized()
    return {"dir": d, "az": math.degrees(math.atan2(d.x, d.y)) % 360.0, "el": math.degrees(math.asin(max(-1, min(1, d.z)))),
            "horizon": [float(x) for x in horizon], "measured": measured, "source": source}


# ---------------------------------------------------------------- compositor helpers
class _Graph:
    def __init__(self, nt):
        self.nt = nt
        self.n = 0

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        n[TAG] = True
        n.location = (300 + 180 * (self.n % 12), -900 - 160 * (self.n // 12))
        self.n += 1
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, value, sock):
        if isinstance(value, (int, float)):
            sock.default_value = value
        elif isinstance(value, (tuple, list)):
            sock.default_value = tuple(value)
        else:
            self.nt.links.new(value, sock)

    def math(self, op, a, b=0.0, clamp=False):
        n = self.node("CompositorNodeMath", operation=op, use_clamp=clamp)
        self.put(a, n.inputs[0])
        self.put(b, n.inputs[1])
        return n.outputs[0]

    def mix(self, blend, fac, a, b):
        n = self.node("CompositorNodeMixRGB", blend_type=blend)
        self.put(fac, n.inputs[0])
        self.put(a, n.inputs[1])
        self.put(b, n.inputs[2])
        return n.outputs[0]

    def rgb(self, c):
        n = self.node("CompositorNodeRGB")
        n.outputs[0].default_value = (*c[:3], 1.0)
        return n.outputs[0]

    def blur(self, img, px, kind="FAST_GAUSS"):
        n = self.node("CompositorNodeBlur", filter_type=kind)
        px = max(1, int(round(px)))
        n.size_x = n.size_y = px
        if "Size" in n.inputs and n.inputs["Size"].type == "VECTOR":
            n.inputs["Size"].default_value = (px, px)
        self.put(img, n.inputs["Image"])
        return n.outputs[0]

    def morph(self, val, size):
        n = self.node("CompositorNodeDilateErode", mode="STEP")
        n.distance = size
        if "Size" in n.inputs:
            n.inputs["Size"].default_value = size
        self.put(val, n.inputs[0])
        return n.outputs[0]

    def driven_value(self, label, expr, var=None):
        n = self.node("CompositorNodeValue", label=label)
        fc = n.outputs[0].driver_add("default_value")
        drv = fc.driver
        drv.type = "SCRIPTED"
        if var is not None:
            v = drv.variables.new()
            v.name, v.type = var[0], "TRANSFORMS"
            t = v.targets[0]
            t.id, t.transform_type, t.transform_space = var[1], var[2], "WORLD_SPACE"
        drv.expression = expr
        return n.outputs[0], fc


def _render_layers(nt, scene):
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"
               and n.layer in ("", scene.view_layers[0].name)), None)
    if rl is None:
        rl = nt.nodes.new("CompositorNodeRLayers")
    comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None)
    if comp is None:
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    return rl, comp


def _upstream_uses(sock_from_node, target, seen=None):
    """True if node `sock_from_node` depends on output socket `target` (walks the links upstream)."""
    seen = set() if seen is None else seen
    if sock_from_node.name in seen:
        return False
    seen.add(sock_from_node.name)
    for inp in sock_from_node.inputs:
        for lk in inp.links:
            if lk.from_socket == target or _upstream_uses(lk.from_node, target, seen):
                return True
    return False


def strip_mist_haze(scene):
    """Bypass every Mix node whose factor comes from the Mist pass (older depth-haze set-ups) and delete the
    nodes left unused. Returns the number of mixes removed."""
    nt = scene.node_tree
    if nt is None:
        return 0
    mists = [n.outputs["Mist"] for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers" and "Mist" in n.outputs]
    n_removed = 0
    for node in list(nt.nodes):
        if node.get(TAG) or node.bl_idname not in ("CompositorNodeMixRGB", "CompositorNodeMix"):
            continue
        fac = node.inputs[0]
        if not fac.links or not any(fac.links[0].from_socket == m or _upstream_uses(fac.links[0].from_node, m)
                                    for m in mists):
            continue
        src = node.inputs[1].links[0].from_socket if node.inputs[1].links else None
        outs = [lk.to_socket for lk in node.outputs[0].links]
        nt.nodes.remove(node)
        if src is not None:
            for s in outs:
                nt.links.new(src, s)
        n_removed += 1
    keep = ("CompositorNodeRLayers", "CompositorNodeComposite", "CompositorNodeViewer", "CompositorNodeOutputFile")
    changed = True
    while changed:                                              # the mist maths feeding nothing any more
        changed = False
        for node in list(nt.nodes):
            if node.bl_idname in keep or node.get(TAG):
                continue
            if node.outputs and not any(o.links for o in node.outputs):
                nt.nodes.remove(node)
                changed = True
    return n_removed


def remove(scene):
    """Remove everything apply() made (compositor nodes, volumes); the old Image links are restored."""
    nt = scene.node_tree
    if nt is not None:
        rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"), None)
        out = next((n for n in nt.nodes if n.get(TAG) and n.get("atmos_out")), None)
        if rl is not None and out is not None:
            for lk in list(out.outputs[0].links):
                if not lk.to_node.get(TAG):
                    nt.links.new(rl.outputs["Image"], lk.to_socket)
        for n in [n for n in nt.nodes if n.get(TAG)]:
            nt.nodes.remove(n)
    for o in [o for o in bpy.data.objects if o.get(TAG)]:
        bpy.data.objects.remove(o, do_unlink=True)


# ---------------------------------------------------------------- shimmer noise
def _shimmer_image(name="atmos_shimmer", w=512, h=1024, seed=3):
    """A tileable, signed 2-channel noise: horizontally stretched cells (heat shimmer streaks), packed into
    the .blend (generated pixels are otherwise lost on save)."""
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    import numpy as np
    rng = np.random.default_rng(seed)
    fx = np.fft.fftfreq(w)[None, :]
    fy = np.fft.fftfreq(h)[:, None]
    r = np.sqrt((fx * 26.0) ** 2 + (fy * 7.0) ** 2)           # wavelength ~26 x 7 noise px (~55 x 13 px at 1080p)
    filt = np.exp(-((r - 1.0) ** 2) / (2 * 0.45 ** 2)) * (r > 0.15)
    out = np.zeros((h, w, 4), np.float32)
    for c in range(2):
        n = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * filt))
        out[:, :, c] = np.clip(n / (2.5 * n.std()), -1.0, 1.0)
    out[:, :, 3] = 1.0
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(out.ravel())
    img.file_format = "OPEN_EXR"
    img.pack()
    return img


# ---------------------------------------------------------------- the compositor graph
def _build_compositor(scene, P, sun, far_mist, L, H, z_ref, shimmer, res, haze_color=None, local_weight=0.75,
                      bright_limit=3.0):
    scene.use_nodes = True
    nt = scene.node_tree
    rl, comp = _render_layers(nt, scene)
    g = _Graph(nt)
    W, Hpx = res
    k = Hpx / 1920.0                                             # pixel sizes are designed at 1080 x 1920
    consumers = [lk.to_socket for lk in rl.outputs["Image"].links if not lk.to_node.get(TAG)]
    img, mist, pos = rl.outputs["Image"], rl.outputs["Mist"], rl.outputs["Position"]

    # -- distance (anti-aliased mist pass, linear 0..far_mist) and sky coverage, also at silhouette edges
    S = g.math("GREATER_THAN", mist, 0.99)                       # geometry never exceeds clip_end / far_mist
    mx = g.morph(mist, 1)
    mn = g.morph(mist, -1)
    edge = g.math("GREATER_THAN", mx, 0.99)                      # pixels touching the sky
    m_g = g.math("ADD", mist, g.math("MULTIPLY", edge, g.math("SUBTRACT", mn, mist)))      # their geometry depth
    cov = g.math("DIVIDE", g.math("SUBTRACT", mist, m_g), g.math("SUBTRACT", 1.0, m_g), clamp=True)
    a = g.math("MAXIMUM", g.math("MULTIPLY", cov, edge), S)      # sky fraction of the pixel
    d = g.math("MAXIMUM", g.math("SUBTRACT", g.math("MULTIPLY", m_g, far_mist), P["start"]), 0.0)

    # -- optical depth through an exponential-height atmosphere between the camera (zc) and the surface (zp)
    cam = scene.camera
    if cam is not None:
        zc, _ = g.driven_value("atmos camera z", "z", ("z", cam, "LOC_Z"))
    else:
        zc = 0.0
    zp = g.node("CompositorNodeSeparateXYZ")
    nt.links.new(pos, zp.inputs[0])
    zp = zp.outputs["Z"]
    cap = 1.6                                                    # at most e^1.6 = 5x the reference density

    def expo(z):
        return g.math("EXPONENT", g.math("MINIMUM", g.math("MULTIPLY", g.math("SUBTRACT", z, z_ref), -1.0 / H), cap))
    ea, eb = expo(zc), expo(zp)
    ratio = g.math("DIVIDE", g.math("SUBTRACT", ea, eb), g.math("MULTIPLY", g.math("SUBTRACT", zp, zc), 1.0 / H))
    mean_e = g.math("MINIMUM", g.math("MAXIMUM", ratio, g.math("MINIMUM", ea, eb)), g.math("MAXIMUM", ea, eb))
    tau = g.math("MULTIPLY", g.math("MULTIPLY", d, 1.0 / L), mean_e)
    fac = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, g.math("EXPONENT", g.math("MULTIPLY", tau, -1.0))), P["max_opacity"])
    fac = g.math("MULTIPLY", fac, g.math("SUBTRACT", 1.0, a), clamp=True)

    # -- haze colour: the sky right above (inpainted), the frame's horizon band, the measured horizon radiance
    const = haze_color or sun["horizon"]
    lum_c = max(1e-4, 0.2126 * const[0] + 0.7152 * const[1] + 0.0722 * const[2])
    limit = lum_c * (bright_limit if sun["measured"] or haze_color else 3 * bright_limit)
    C0 = g.rgb(const)
    capped = g.mix("DARKEN", 1.0, img, g.rgb((limit * 1.5,) * 3))   # the sun disc never sets the haze colour
    skyimg = g.node("CompositorNodeSetAlpha", mode="APPLY")
    nt.links.new(capped, skyimg.inputs["Image"])
    nt.links.new(S, skyimg.inputs["Alpha"])
    inp = g.node("CompositorNodeInpaint")
    inp.distance = int(300 * k)
    if "Size" in inp.inputs:
        inp.inputs["Size"].default_value = int(300 * k)
    nt.links.new(skyimg.outputs[0], inp.inputs["Image"])
    local = g.blur(inp.outputs[0], 60 * k)
    near_sky = g.blur(g.math("SUBTRACT", 1.0, S), 90 * k)       # horizon band: sky within ~90 px of the ground
    band = g.math("MULTIPLY", S, g.math("GREATER_THAN", near_sky, 0.02))
    band_img = g.mix("MULTIPLY", 1.0, capped, band)
    means = []
    for ch in ("RED", "GREEN", "BLUE"):
        lv = g.node("CompositorNodeLevels", channel=ch)
        nt.links.new(band_img, lv.inputs[0])
        means.append(lv.outputs["Mean"])
    lvb = g.node("CompositorNodeLevels", channel="RED")
    nt.links.new(band, lvb.inputs[0])
    mb = lvb.outputs["Mean"]
    cb = g.node("CompositorNodeCombineColor")
    for i, m in enumerate(means):
        nt.links.new(g.math("DIVIDE", m, mb), cb.inputs[i])
    cb.inputs[3].default_value = 1.0
    valid = g.math("MULTIPLY", mb, 200.0, clamp=True)             # >= 0.5 % of the frame is horizon sky
    base = g.mix("MIX", valid, C0, cb.outputs[0])
    over = g.node("CompositorNodeAlphaOver")
    over.inputs[0].default_value = local_weight
    nt.links.new(base, over.inputs[1])
    nt.links.new(local, over.inputs[2])
    hz = over.outputs[0]
    bw = g.node("CompositorNodeRGBToBW")
    nt.links.new(hz, bw.inputs[0])
    kk = g.math("MAXIMUM", g.math("DIVIDE", bw.outputs[0], limit), 1.0)
    hz = g.mix("DIVIDE", 1.0, hz, kk)
    hz = g.mix("LIGHTEN", 1.0, hz, g.rgb([c * 0.45 for c in const]))   # never a dark veil
    out = g.mix("MIX", fac, img, hz)

    # -- heat shimmer: distant, low, never the sky; drifts upward (heat rises) and boils
    fcs = []
    if shimmer > 0:
        nimg = _shimmer_image()
        layers = []
        for i, (vx, vy) in enumerate(((0.35, 1.6), (-0.6, 2.3))):
            src = g.node("CompositorNodeImage")
            src.image = nimg
            tr = g.node("CompositorNodeTranslate", wrap_axis="BOTH", interpolation="BILINEAR")
            nt.links.new(src.outputs[0], tr.inputs["Image"])
            for sock, v in (("X", vx), ("Y", vy)):
                fc = tr.inputs[sock].driver_add("default_value")
                fc.driver.type = "SCRIPTED"
                fc.driver.expression = f"frame*{v:.3f}+{37.0 * (i + 1):.1f}"
                fcs.append(fc)
            layers.append(tr.outputs[0])
        noise = g.mix("ADD", 1.0, layers[0], layers[1])
        sc_ = g.node("CompositorNodeScale", space="RENDER_SIZE", frame_method="STRETCH")
        nt.links.new(noise, sc_.inputs["Image"])
        far = g.node("CompositorNodeMapRange", use_clamp=True)
        nt.links.new(d, far.inputs["Value"])
        far.inputs["From Min"].default_value, far.inputs["From Max"].default_value = 120.0, 700.0
        low = g.node("CompositorNodeMapRange", use_clamp=True)
        nt.links.new(zp, low.inputs["Value"])
        low.inputs["From Min"].default_value, low.inputs["From Max"].default_value = z_ref + 2.5, z_ref + 8.0
        low.inputs["To Min"].default_value, low.inputs["To Max"].default_value = 1.0, 0.0
        mask = g.math("MULTIPLY", g.math("MULTIPLY", far.outputs[0], low.outputs[0]), g.math("SUBTRACT", 1.0, S))
        mask = g.blur(mask, 4 * k)                               # the horizon line wobbles too
        vec = g.mix("MULTIPLY", 1.0, sc_.outputs[0], mask)
        dp = g.node("CompositorNodeDisplace")
        nt.links.new(out, dp.inputs["Image"])
        nt.links.new(vec, dp.inputs["Vector"])
        dp.inputs["X Scale"].default_value = 0.7 * shimmer * W / 1080.0
        dp.inputs["Y Scale"].default_value = 2.0 * shimmer * W / 1080.0
        out = dp.outputs[0]

    tail = out.node
    tail["atmos_out"] = True
    for s in consumers:                                          # glare, grade... still come after the haze
        nt.links.new(out, s)
    if not consumers:
        nt.links.new(out, comp.inputs["Image"])
    return g.n, fcs


# ---------------------------------------------------------------- the one call per shot
def _quality(q):
    """The volumes are built alike for every quality (texture, segments, rings, step at final values): a preview
    shows the final's atmosphere, and one build serves both. Only the ray-march step multiplier and step cap change
    with the quality, at render time (finish.render_detail)."""
    return QUALITY["final"]


def apply(scene=None, preset="golden_hour", camera_far=None, regions=(), quality="gpu_final", z_ref=0.0,
          shimmer=None, haze_color=None, strip_old=True, **overrides):
    """Aerial perspective + optional heat shimmer + bounded volumes for one shot. Returns an info dict.

    camera_far: farthest ground the camera sees (m); the haze reaches its full opacity there, so the set's
        edge melts into the sky. Default: the preset's visibility.
    regions: dicts with kind 'shafts' | 'mist' | 'dust', bounds (x0, x1, y0, y1, z0[, z1]) and optional
        density, height, color, texture (shafts), patches (mist/dust), anisotropy, name.
    z_ref: ground height for the haze's height falloff and the shimmer band.
    shimmer: 0..1, default from the preset (noon presets shimmer).
    haze_color: force the no-sky fallback colour (scene-linear radiance).
    overrides: any PRESETS key (visibility, scale_height, max_opacity, start, densities...).
    """
    scene = scene or bpy.context.scene
    P = dict(PRESETS[preset])
    P.update(overrides)
    Q = _quality(quality)
    sun = sun_and_sky(scene)
    vis = P["visibility"] if camera_far is None else min(P["visibility"], camera_far)
    L = vis / 3.0
    shimmer = P["shimmer"] if shimmer is None else shimmer
    cam = scene.camera
    clip = cam.data.clip_end if cam is not None else 1000.0
    far_mist = clip * 1.05                                       # geometry stays below mist 0.99: sky = 1.0

    # passes and mist range (on the world in use now: call after the sky is set)
    vl = scene.view_layers[0]
    vl.use_pass_mist = True
    vl.use_pass_position = True
    if scene.world is not None:
        ms = scene.world.mist_settings
        ms.start, ms.depth, ms.falloff = 0.0, far_mist, "LINEAR"
    if hasattr(scene.render, "compositor_precision"):
        scene.render.compositor_precision = "FULL"               # mist near 1.0 needs 32-bit floats
    remove(scene)
    stripped = strip_mist_haze(scene) if strip_old else 0
    res = (scene.render.resolution_x * scene.render.resolution_percentage // 100,
           scene.render.resolution_y * scene.render.resolution_percentage // 100)
    n_nodes, fcs = _build_compositor(scene, P, sun, far_mist, L, P["scale_height"], z_ref, shimmer, res,
                                     haze_color=haze_color)

    # bounded volumes
    made = []
    capped = {}
    for i, r in enumerate(regions or ()):
        if isinstance(r, (tuple, list)):
            r = {"kind": r[0], "bounds": r[1]}
        kind, b = r["kind"], tuple(r["bounds"])
        name = r.get("name", f"atmos_{kind}{i}")
        if kind == "shafts":
            dens = r.get("density", P["shaft_density"])
            if dens <= 0:
                continue
            small = max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) < 120.0
            obs = [volumes.sun_shafts(name, b, sun["dir"], density=dens, color=r.get("color", P["shaft_color"]),
                                      anisotropy=r.get("anisotropy", P["shaft_anisotropy"]),
                                      texture=Q["texture"] and r.get("texture", True) and small, step=Q["step"],
                                      segments=Q["segments"], rings=Q["rings"])]
        elif kind in ("mist", "dust"):
            dens = r.get("density", P[f"{kind}_density"])
            if dens <= 0:
                continue
            height = r.get("height", (b[5] - b[4]) if len(b) > 5 and b[5] > b[4] else P["mist_height"])
            obs = volumes.mist_layer(name, b, density=dens, height=height,
                                     color=r.get("color", P[f"{kind}_color"]),
                                     anisotropy=r.get("anisotropy", 0.5 if kind == "mist" else 0.6),
                                     tiers=3 if kind == "mist" else 2, patches=r.get("patches", 6 if kind == "mist" else 3),
                                     seed=i + 1, segments=Q["segments"], rings=Q["rings"])
        else:
            raise ValueError(f"atmosphere: unknown region kind {kind!r}")
        for o in obs:
            o[TAG] = True
        _cap_region(scene, obs, name, P.get("region_od_max", REGION_OD_MAX), capped)
        made += obs
    if made and hasattr(scene, "cycles"):
        c = scene.cycles
        c.volume_max_steps = min(c.volume_max_steps, Q["max_steps"])   # caps the ray-marched dust only (the
        # quality's own cap and step multiplier come at render time: finish.render_detail)
        if c.volume_bounces < 1:
            c.volume_bounces = 1                                 # single scattering is what draws the shafts

    info = {"preset": preset, "sun_az": round(sun["az"], 1), "sun_el": round(sun["el"], 1), "sky": sun["source"],
            "horizon_rgb": [round(x, 4) for x in sun["horizon"]], "visibility_m": vis, "scale_height_m": P["scale_height"],
            "max_opacity": P["max_opacity"], "shimmer": shimmer, "mist_range_m": round(far_mist),
            "compositor_nodes": n_nodes, "old_haze_mixes_removed": stripped,
            "volumes": [o.name for o in made], "drivers": len(fcs) + (1 if cam is not None else 0),
            "regions_thinned": capped}
    scene["worldkit_atmosphere"] = json.dumps(info)
    print("ATMOSPHERE", json.dumps(info), flush=True)
    return info


def _cap_region(scene, obs, name, od_max, out):
    """Thin a region's volumes so their optical depth across the camera's view stays <= od_max."""
    cam = scene.camera
    if cam is None or not od_max:
        return
    try:
        from . import sceneqa
        vols = [(o, next(s.material for s in o.material_slots if s.material)) for o in obs if o.material_slots]
        f0, f1 = scene.frame_start, scene.frame_end
        od = 0.0                                             # the 80th percentile of a 5 x 5 grid of view rays:
        for f in sorted({f0, (f0 + f1) // 2, f1}):           # an edge-on slab veils part of the frame like glass
            r = sorted(sceneqa.haze_rays(scene, cam, vols, frame=f))
            od = max(od, r[int(0.8 * (len(r) - 1))])
    except Exception as e:                                   # noqa: BLE001
        print(f"[atmosphere] {name}: veil check skipped ({type(e).__name__}: {e})", flush=True)
        return
    if od > od_max:
        k = od_max / od
        for o in obs:
            volumes.scale_density(o, k)
        out[name] = round(k, 3)
        print(f"[atmosphere] {name}: optical depth {od:.2f} across the view > {od_max}: density x{k:.2f}", flush=True)


def haze_at(info_or_preset, distance, z_cam=2.0, z_pt=0.0, z_ref=0.0, camera_far=None):
    """The compositor's haze opacity for one ray, in Python (for checks and planning)."""
    P = PRESETS[info_or_preset] if isinstance(info_or_preset, str) else info_or_preset
    vis = P["visibility"] if camera_far is None else min(P["visibility"], camera_far)
    L, H = vis / 3.0, P["scale_height"]
    d = max(0.0, distance - P["start"])
    ea = math.exp(min(-(z_cam - z_ref) / H, 1.6))
    eb = math.exp(min(-(z_pt - z_ref) / H, 1.6))
    dz = (z_pt - z_cam) / H
    m = (ea - eb) / dz if abs(dz) > 1e-9 else ea
    m = min(max(m, min(ea, eb)), max(ea, eb))
    return P["max_opacity"] * (1 - math.exp(-d / L * m))
