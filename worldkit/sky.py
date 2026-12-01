"""Real skies and real sunlight for any scene (Cycles).

    from worldkit import sky
    info = sky.apply(scene, sun_az=115, sun_el=12, mood="golden_hour")   # or asset="table_mountain_1_puresky"

A photographed Poly Haven sky (CC0, with real clouds) lights the whole scene: its sun is found in the image,
the sky is turned so that sun sits at the azimuth the shot needs, and its strength is calibrated so the sun
delivers a target irradiance. Direct sun, blue sky fill and cloud shading then all come from one consistent
photograph, so no separate sun lamp is needed (existing sun lamps are switched off). The sun elevation is the
photograph's own: `apply` picks, within the mood, the sky whose sun is closest to the elevation asked for.

Moods: golden_hour, dawn, morning, noon, clear_noon, dusk, overcast. Analyses are cached in
<polyhaven root>/_sky_sun.json (one 1k download per sky, once).
"""
import json
import math
import os

import bpy

from . import polyhaven as ph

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
    if asset_id in cache:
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
            "has_sun": bool(sun.any())}
    bpy.data.images.remove(img)
    cache[asset_id] = info
    try:
        with open(_cache_path(), "w") as fh:
            json.dump(cache, fh, indent=1)
    except OSError:
        pass
    return info


def choose(mood, sun_el=None):
    """The sky of `mood` whose sun elevation is closest to sun_el (any sky of the mood if None)."""
    best = None
    for a in MOODS[mood]:
        try:
            info = analyse(a)
        except Exception as e:                                                  # offline or removed: try the next
            print(f"[sky] {a} skipped ({type(e).__name__})", flush=True)
            continue
        d = abs(info["el"] - sun_el) if sun_el is not None else 0.0
        ratio = info["sun_irr"] / max(info["sky_irr"], 1e-9)
        if mood != "overcast" and (not info["has_sun"] or ratio < 0.8):
            d += 25.0                                       # sun hidden by cloud or haze: weak, muddy shadows
        if best is None or d < best[0]:
            best = (d, a, info)
    if best is None:
        raise RuntimeError(f"sky: no sky of mood {mood!r} could be loaded")
    return best[1], best[2]


def sun_from_scene(scene):
    """(azimuth, elevation, energy) of the first sun lamp, or None."""
    bpy.context.view_layer.update()                                             # matrix_world is stale until then
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            d = o.matrix_world.to_3x3() @ __import__("mathutils").Vector((0, 0, 1))      # lamps shine along -Z
            return (math.degrees(math.atan2(d.x, d.y)) % 360.0, math.degrees(math.asin(max(-1, min(1, d.z)))), o.data.energy)
    return None


def apply(scene, sun_az=None, sun_el=None, mood="golden_hour", asset=None, sun_irradiance=None, res="4k",
          keep_sun_lamps=False, mis_resolution=4096):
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
    strength = sun_irradiance / info["sun_irr"] if info.get("has_sun") and info["sun_irr"] > 0 else \
        sun_irradiance * 0.25 / max(info["sky_irr"], 1e-6)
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
    res_info = {"asset": asset, "sun_az": sun_az, "sun_el": info["el"], "asked_el": sun_el, "strength": strength,
                "sun_rgb": info["sun_rgb"], "credit": f"Sky: {asset} by Poly Haven (CC0)"}
    try:
        from . import assets
        assets.credit(res_info["credit"])
    except Exception:
        pass
    print("SKY", json.dumps(res_info), flush=True)
    return res_info
