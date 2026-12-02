"""Real skies and real sunlight for any scene (Cycles).

    from worldkit import sky
    info = sky.apply(scene, sun_az=115, sun_el=12, mood="golden_hour")   # or asset="table_mountain_1_puresky"

A photographed Poly Haven sky (CC0, with real clouds) lights the whole scene: its sun is found in the image,
the sky is turned so that sun sits at the azimuth the shot needs, and its strength is calibrated so the sun
delivers a target irradiance. Direct sun, blue sky fill and cloud shading then all come from one consistent
photograph, so no separate sun lamp is needed (existing sun lamps are switched off). The sun elevation is the
photograph's own: `apply` picks, within the mood, the sky whose sun is closest to the elevation asked for.

Moods: golden_hour, dawn, morning, noon, clear_noon, dusk, overcast. Analyses are cached in
<polyhaven root>/_sky_sun.json (one 1k download per sky, once). Each mood also has rules (MOOD_RULES: sun
elevation, cloud cover, sun warmth): `analyse` measures the cloud cover of a sky (share of the upper sky, away
from the sun, that is less saturated than the clear sky at the same elevation), `choose` penalises skies that break
their mood's rules (a cloudy sky never wins "golden_hour"), and `apply` records the choice and any broken rule in
scene["worldkit_sky"] (worldkit.sceneqa reports it).

The strength is calibrated so the photographed sun delivers the irradiance asked, but the sky's fill is capped
at MAX_FILL x that (strength_for): a hazy-sun photograph is not multiplied into a washed-out frame.

A timelapse moves the sun monotonically and smoothly over a shot (never a strobing day/night loop):

    sky.timelapse(scene, (41.0, 51.0), start=(120, 50), end=(250, 5), sun=sun_lamp, sky_node=nishita_node)
"""
import json
import math
import os

try:                                                    # the pure helpers (rules, arcs, checks) run without Blender
    import bpy
    from . import polyhaven as ph
except ImportError:                                     # pragma: no cover
    bpy = ph = None

MOODS = {
    "golden_hour": ["table_mountain_1_puresky", "table_mountain_2_puresky", "rocky_ridge_puresky", "wasteland_clouds_puresky",
                    "hilly_terrain_01_puresky", "evening_road_01_puresky", "qwantani_sunset_puresky", "kloppenheim_06_puresky",
                    "citrus_orchard_puresky"],
    "dawn": ["qwantani_dawn_puresky", "qwantani_sunrise_puresky", "syferfontein_1d_clear_puresky", "syferfontein_6d_clear_puresky",
             "belfast_sunset_puresky", "quarry_04_puresky"],
    "morning": ["kloofendal_28d_misty_puresky", "rustig_koppie_puresky", "qwantani_mid_morning_puresky",
                "syferfontein_18d_clear_puresky", "qwantani_morning_puresky", "qwantani_afternoon_puresky"],
    "noon": ["kloofendal_48d_partly_cloudy_puresky", "kloofendal_38d_partly_cloudy_puresky", "kloppenheim_05_puresky",
             "kloppenheim_03_puresky", "aristea_wreck_puresky", "sunflowers_puresky", "farm_field_puresky"],
    "clear_noon": ["qwantani_noon_puresky", "pizzo_pernice_puresky", "kloofendal_43d_clear_puresky"],
    "dusk": ["belfast_sunset_puresky", "industrial_sunset_02_puresky", "drackenstein_quarry_puresky", "scythian_tombs_puresky"],
    "overcast": ["kloofendal_overcast_puresky", "mud_road_puresky", "overcast_soil_puresky"],
}
# clear, warm low-sun skies are golden hour too (measured: cover <= 0.10, sun blue/red <= 0.61)
MOODS["golden_hour"] += ["syferfontein_18d_clear_puresky", "qwantani_morning_puresky", "syferfontein_6d_clear_puresky"]

# what a mood promises: the photograph's sun elevation (deg), its cloud cover (0..1, see cloud_cover) and, for the
# warm moods, the sun's colour (blue / red of the sun disc at most `warm`). choose() penalises a sky outside them.
MOOD_RULES = {
    "golden_hour": dict(el=(2.0, 22.0), cover=(0.0, 0.30), warm=0.75),
    "dawn":        dict(el=(-2.0, 18.0), cover=(0.0, 0.35), warm=0.85),
    "dusk":        dict(el=(-2.0, 15.0), cover=(0.0, 0.40), warm=0.80),
    "morning":     dict(el=(12.0, 45.0), cover=(0.0, 0.40), warm=None),
    "noon":        dict(el=(30.0, 80.0), cover=(0.0, 0.45), warm=None),
    "clear_noon":  dict(el=(30.0, 80.0), cover=(0.0, 0.15), warm=None),
    "overcast":    dict(el=(-5.0, 90.0), cover=(0.45, 1.0), warm=None),
}


def mood_problems(info, mood):
    """The rules of `mood` that a sky analysis (analyse()) breaks, as short strings ([] = consistent)."""
    r = MOOD_RULES.get(mood)
    if not r or not info:
        return []
    out = []
    cov = info.get("cover")
    if cov is not None and not (r["cover"][0] <= cov <= r["cover"][1]):
        out.append(f"cloud cover {cov:.2f} outside {r['cover'][0]:.2f}-{r['cover'][1]:.2f}")
    el = info.get("el")
    if el is not None and not (r["el"][0] - 3.0 <= el <= r["el"][1] + 3.0):
        out.append(f"sun elevation {el:.0f} deg outside {r['el'][0]:.0f}-{r['el'][1]:.0f}")
    rgb = info.get("sun_rgb")
    if r.get("warm") and rgb and info.get("has_sun", True) and rgb[0] > 0 and rgb[2] / rgb[0] > r["warm"]:
        out.append(f"sun not warm (blue/red {rgb[2] / rgb[0]:.2f} > {r['warm']:.2f})")
    if mood != "overcast" and info.get("has_sun") is False:
        out.append("no visible sun")
    return out


def cloud_cover(px, s_el, s_phi, min_el=8.0, sun_clear=25.0):
    """Cloud cover (0..1) of an equirectangular sky (numpy rows bottom -> top, RGB): the solid-angle share of the
    sky above `min_el` deg and more than `sun_clear` deg from the sun whose saturation is under 70 % of the clear
    sky's at the same elevation (the 90th percentile of that row). Clouds are grey or white, the clear sky is
    saturated blue (or orange near a low sun): the per-row reference makes it hold at dawn and dusk too.
    Measured on Poly Haven skies: clear 0.00-0.15, partly cloudy 0.30-0.40, cloudy 0.5+."""
    import numpy as np
    H, W = px.shape[:2]
    el = ((np.arange(H) + 0.5) / H - 0.5) * math.pi
    phi = (0.5 - (np.arange(W) + 0.5) / W) * 2 * math.pi
    E, P = np.meshgrid(el, phi, indexing="ij")
    sd = (math.cos(s_el) * math.cos(s_phi), math.cos(s_el) * math.sin(s_phi), math.sin(s_el))
    cosang = np.cos(E) * np.cos(P) * sd[0] + np.cos(E) * np.sin(P) * sd[1] + np.sin(E) * sd[2]
    m = (E > math.radians(min_el)) & (cosang < math.cos(math.radians(sun_clear)))
    mx, mn = px[..., :3].max(-1), px[..., :3].min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    ref = np.ones(H)
    for i in range(H):
        if m[i].any():
            ref[i] = np.percentile(sat[i][m[i]], 90)
    cloud = (sat < 0.7 * ref[:, None]) & m
    w = np.cos(E)
    tot = (w * m).sum()
    return float((w * cloud).sum() / tot) if tot > 0 else 0.0


def _hdr(asset_id, res):
    url = ph.files(asset_id)["hdri"][res]["hdr"]["url"]
    return ph._fetch(url, os.path.join(ph.ROOT, asset_id, res, os.path.basename(url)))


def _cache_path():
    return os.path.join(ph.ROOT, "_sky_sun.json")


def analyse(asset_id, res="1k"):
    """Sun direction (compass azimuth, elevation, degrees), sun irradiance and sky irradiance (on a horizontal
    plane, sun excluded) of an equirectangular sky, in the image's own units."""
    cache = {}
    if os.path.exists(_cache_path()):
        try:
            cache = json.load(open(_cache_path()))
        except ValueError:
            cache = {}
    if asset_id in cache and "cover" in cache[asset_id]:
        return cache[asset_id]
    import numpy as np
    img = bpy.data.images.load(_hdr(asset_id, res), check_existing=True)
    W, H = img.size
    px = np.empty(W * H * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(H, W, 4)[:, :, :3].astype(np.float64)                    # row 0 = bottom (elevation -90)
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    v = (np.arange(H) + 0.5) / H
    u = (np.arange(W) + 0.5) / W
    el = (v - 0.5) * math.pi                                                    # Blender equirect: v -> elevation
    phi = (0.5 - u) * 2 * math.pi                                               # u -> atan2(y, x)
    dom = (2 * math.pi / W) * (math.pi / H) * np.cos(el)[:, None]               # solid angle per pixel
    upper = (el > 0)[:, None]
    lmax = lum.max()
    sun = (lum > 0.5 * lmax) & upper
    if sun.sum() == 0 or lmax < 20 * np.median(lum[upper.repeat(W, 1)]):          # no distinct sun (overcast)
        sun = np.zeros_like(lum, dtype=bool)
        r, c = np.unravel_index(np.argmax(np.where(upper, lum, 0)), lum.shape)
    else:
        w = lum * sun
        r = int(round((w.sum(1) * np.arange(H)).sum() / w.sum()))
        c = int(round((w.sum(0) * np.arange(W)).sum() / w.sum()))
    s_el, s_phi = el[r], phi[c]
    sx, sy, sz = math.cos(s_el) * math.cos(s_phi), math.cos(s_el) * math.sin(s_phi), math.sin(s_el)
    az = math.degrees(math.atan2(sx, sy)) % 360.0                              # compass: 0 = +Y (north), 90 = +X
    E_sun = float((lum * dom * sun).sum())
    rgb = (px * (dom * sun)[:, :, None]).sum((0, 1))
    rgb = (rgb / max(rgb.max(), 1e-9)).tolist() if sun.any() else [1.0, 1.0, 1.0]
    cosz = np.sin(el)[:, None]
    E_sky = float((lum * dom * np.clip(cosz, 0, None) * (~sun)).sum())
    info = {"az": az, "el": math.degrees(s_el), "phi": s_phi, "sun_irr": E_sun, "sky_irr": E_sky, "sun_rgb": rgb,
            "has_sun": bool(sun.any()), "cover": round(cloud_cover(px, s_el, s_phi), 3)}
    bpy.data.images.remove(img)
    cache[asset_id] = info
    try:
        with open(_cache_path(), "w") as fh:
            json.dump(cache, fh, indent=1)
    except OSError:
        pass
    return info


def score(info, mood, sun_el=None):
    """How badly a sky fits (lower is better): degrees from the sun elevation asked, plus penalties for a hidden
    sun and for each broken mood rule (cloud cover weighs most: an overcast "golden hour" is the wrong film)."""
    d = abs(info["el"] - sun_el) if sun_el is not None else 0.0
    ratio = info["sun_irr"] / max(info["sky_irr"], 1e-9)
    if mood != "overcast" and (not info["has_sun"] or ratio < 0.8):
        d += 25.0                                       # sun hidden by cloud or haze: weak, muddy shadows
    r = MOOD_RULES.get(mood)
    if r and info.get("cover") is not None:
        lo, hi = r["cover"]
        d += 100.0 * max(0.0, info["cover"] - hi) + 100.0 * max(0.0, lo - info["cover"])
    rgb = info.get("sun_rgb")
    if r and r.get("warm") and rgb and rgb[0] > 0 and rgb[2] / rgb[0] > r["warm"]:
        d += 20.0
    return d


def choose(mood, sun_el=None):
    """The sky of `mood` that best keeps its rules (MOOD_RULES) with its sun closest to sun_el."""
    best = None
    for a in MOODS[mood]:
        try:
            info = analyse(a)
        except Exception as e:                                                  # offline or removed: try the next
            print(f"[sky] {a} skipped ({type(e).__name__})", flush=True)
            continue
        d = score(info, mood, sun_el)
        if best is None or d < best[0]:
            best = (d, a, info)
    if best is None:
        raise RuntimeError(f"sky: no sky of mood {mood!r} could be loaded")
    return best[1], best[2]


# the sky's fill (its horizontal irradiance, sun excluded) at most this share of the sun's irradiance: a photo whose
# sun is hazy would otherwise be multiplied until its sun reaches the target, and its bright clouds with it (a
# washed-out frame with twice the light of the clear shots around it); the hazy sun then stays a little weaker
MAX_FILL = 0.5


def strength_for(info, sun_irradiance, max_fill=MAX_FILL):
    """Background strength that gives the photographed sun `sun_irradiance` (W/m2 normal to it), capped so the sky
    fill stays <= max_fill x sun_irradiance. Returns (strength, fill ratio, capped)."""
    if info.get("has_sun") and info.get("sun_irr", 0) > 0:
        st = sun_irradiance / info["sun_irr"]
    else:
        st = sun_irradiance * 0.25 / max(info.get("sky_irr", 0), 1e-6)
    fill = st * info.get("sky_irr", 0.0)
    capped = False
    if max_fill and fill > max_fill * sun_irradiance:
        st *= max_fill * sun_irradiance / fill
        capped = True
    return st, st * info.get("sky_irr", 0.0) / max(sun_irradiance, 1e-9), capped


def sun_from_scene(scene):
    """(azimuth, elevation, energy) of the first sun lamp, or None."""
    bpy.context.view_layer.update()                                             # matrix_world is stale until then
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            d = o.matrix_world.to_3x3() @ __import__("mathutils").Vector((0, 0, 1))      # lamps shine along -Z
            return (math.degrees(math.atan2(d.x, d.y)) % 360.0, math.degrees(math.asin(max(-1, min(1, d.z)))), o.data.energy)
    return None


def apply(scene, sun_az=None, sun_el=None, mood="golden_hour", asset=None, sun_irradiance=None, res="4k",
          keep_sun_lamps=False, mis_resolution=4096, max_fill=MAX_FILL):
    """Light `scene` with a photographed sky. sun_az/sun_el/sun_irradiance default to the scene's sun lamp
    (so an existing shot keeps its light direction and strength). Returns a dict with the chosen sky."""
    cur = sun_from_scene(scene)
    if cur:
        sun_az = cur[0] if sun_az is None else sun_az
        sun_el = cur[1] if sun_el is None else sun_el
        sun_irradiance = cur[2] if sun_irradiance is None else sun_irradiance
    sun_az = 120.0 if sun_az is None else sun_az
    sun_irradiance = 5.0 if sun_irradiance is None else sun_irradiance
    if asset is None:
        asset, info = choose(mood, sun_el)
    else:
        info = analyse(asset)
    try:
        path = _hdr(asset, res)
    except Exception:
        path = _hdr(asset, "2k")
    w = bpy.data.worlds.new(f"sky_{asset}")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    target_phi = math.atan2(math.cos(math.radians(sun_az)), math.sin(math.radians(sun_az)))
    mp.inputs["Rotation"].default_value[2] = info["phi"] - target_phi           # env(R d): the photo's sun lands on sun_az
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(path, check_existing=True)
    bg = nt.nodes.new("ShaderNodeBackground")
    strength, fill, capped = strength_for(info, sun_irradiance, max_fill)
    if capped:
        print(f"[sky] {asset}: sky fill capped at {max_fill:.2f} x the sun (its sun is hazy): strength {strength:.2f}",
              flush=True)
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    if hasattr(w, "cycles"):
        w.cycles.sampling_method = "MANUAL"
        w.cycles.sample_map_resolution = mis_resolution                         # the sun is a few pixels: sample it well
    if not keep_sun_lamps:
        for o in scene.objects:
            if o.type == "LIGHT" and o.data.type == "SUN" and not o.name.startswith(("sky_fill",)):
                o.hide_render = True
    res_info = {"asset": asset, "mood": mood, "sun_az": sun_az, "sun_el": info["el"], "asked_el": sun_el,
                "strength": strength, "sun_rgb": info["sun_rgb"], "cover": info.get("cover"),
                "fill": round(fill, 3), "fill_capped": capped,
                "problems": mood_problems(info, mood), "credit": f"Sky: {asset} by Poly Haven (CC0)"}
    scene["worldkit_sky"] = json.dumps(res_info)            # sceneqa: a sky that breaks its mood is reported
    try:
        from . import assets
        assets.credit(res_info["credit"])
    except Exception:
        pass
    print("SKY", json.dumps(res_info), flush=True)
    return res_info


# ---------------------------------------------------------------- timelapse: a smooth, monotonic sun
def arc(u, start, end):
    """(azimuth, elevation) in degrees at u in 0..1 of a timelapse from start to end: eased (smoothstep), the
    azimuth by the shortest way round; monotonic, so the light never strobes."""
    u = min(1.0, max(0.0, u))
    e = u * u * (3 - 2 * u)
    da = (end[0] - start[0] + 180.0) % 360.0 - 180.0
    return (start[0] + da * e) % 360.0, start[1] + (end[1] - start[1]) * e


def sun_colour(el):
    """Sun colour (RGB) at elevation `el` deg: white high, warm low, deep orange at the horizon."""
    k = min(1.0, max(0.0, el / 40.0))
    return (1.0, 0.62 + 0.3 * k, 0.38 + 0.45 * k)


def sun_energy(el, high=7.0, low=0.6):
    """Sun irradiance (W/m2 in Blender units) at elevation `el`: `high` at 60 deg and above, `low` at the horizon."""
    return low + (high - low) * min(1.0, max(0.0, math.sin(math.radians(max(el, 0.0))) / math.sin(math.radians(60))))


def timelapse(scene, span, start, end, fps=30, sun=None, sky_node=None, high=7.0, step=1):
    """Move the sun from start=(az, el) to end=(az, el) (degrees) over span=(t0, t1) seconds: the sun lamp's
    rotation, colour and strength (sun_colour, sun_energy) and a Nishita sky node's sun, keyed every `step`
    frames with linear interpolation. Returns the per-frame elevations (for checks)."""
    from mathutils import Vector
    f0, f1 = round(span[0] * fps), round(span[1] * fps)
    els = []
    for f in range(f0, f1 + 1, step):
        az, el = arc((f - f0) / max(1, f1 - f0), start, end)
        els.append(el)
        if sun is not None:
            d = Vector((math.sin(math.radians(az)) * math.cos(math.radians(el)),
                        math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el))))
            sun.rotation_mode = "QUATERNION"
            sun.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
            sun.keyframe_insert("rotation_quaternion", frame=f)
            sun.data.energy = sun_energy(el, high)
            sun.data.color = sun_colour(el)
            sun.data.keyframe_insert("energy", frame=f)
            sun.data.keyframe_insert("color", frame=f)
        if sky_node is not None:
            sky_node.sun_elevation = math.radians(el)
            sky_node.sun_rotation = math.radians(az)
            sky_node.keyframe_insert("sun_elevation", frame=f)
            sky_node.keyframe_insert("sun_rotation", frame=f)
    for idb in (sun, getattr(sun, "data", None), getattr(sky_node, "id_data", None)):
        ad = getattr(idb, "animation_data", None) if idb is not None else None
        if ad and ad.action:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    scene["worldkit_timelapse"] = json.dumps({"span": list(span), "start": list(start), "end": list(end)})
    return els


def strobe(series, fps=30, max_rate=12.0, min_swing=2.0):
    """Numbers for a per-frame sun elevation series (degrees): direction reversals (swings larger than
    `min_swing` deg that change direction) and the top rate (deg/s). A day/night loop or a ping-pong has
    several reversals; a timelapse has at most one (sun up then down). `problems` lists what reads as a strobe."""
    rev, top, ext, direction = 0, 0.0, None, 0
    for a, b in zip(series, series[1:]):
        top = max(top, abs(b - a) * fps)
    if series:
        ext = series[0]
        for v in series[1:]:
            d = v - ext
            if direction == 0:
                if abs(d) >= min_swing:
                    direction = 1 if d > 0 else -1
                    ext = v
            elif direction * d > 0:
                ext = v
            elif abs(d) >= min_swing:
                rev += 1
                direction = -direction
                ext = v
    probs = []
    if rev > 1:
        probs.append(f"sun reverses direction {rev} times (a strobing loop)")
    if top > max_rate:
        probs.append(f"sun moves {top:.0f} deg/s (> {max_rate:.0f}): jumps between frames")
    return {"reversals": rev, "rate_max": round(top, 2), "problems": probs}
