"""World plug-ins: scene basics, terrain, sky, atmosphere, water, vegetation, placement, fauna, volumes."""
from ..registry import P, register

PROC = "procedural"
PH = "procedural + CC0 (Poly Haven textures)"


# ------------------------------------------------------------------ scene basics
@register("core.plane", doc="A flat ground plane (optionally coloured): the simplest world floor.",
          params={"size": P("float", 400.0, range=(0.01, None), doc="edge length (m)"),
                  "location": P("vec3", [0.0, 0.0, 0.0]),
                  "color": P("color", None, doc="base colour (linear RGB); None keeps the default material"),
                  "roughness": P("float", 0.8, range=(0, 1)), "name": P("str", "ground")},
          cost="free", licence=PROC, example={"size": 200, "color": [0.45, 0.38, 0.28]})
def plane(ctx, size, location, color, roughness, name):
    import bpy
    me = bpy.data.meshes.new(name)
    h = size / 2.0
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(ob)
    ob.location = tuple(location)
    if color is not None:
        m = bpy.data.materials.new(name + "_mat")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color[:3], 1)
        b.inputs["Roughness"].default_value = roughness
        me.materials.append(m)
    return ob


@register("core.sun", doc="A sun lamp (sky.photo later matches the photographed sky to its direction and strength).",
          params={"azimuth": P("float", 140.0, doc="degrees, Blender Z rotation"),
                  "elevation": P("float", 25.0, range=(-10, 90), doc="degrees above the horizon"),
                  "energy": P("float", 5.0, range=(0, None), doc="irradiance W/m2"),
                  "angle": P("float", 1.0, range=(0, 30), doc="disc angle (degrees): shadow softness"),
                  "name": P("str", "Sun")},
          cost="free", licence=PROC, example={"azimuth": 120, "elevation": 18})
def sun(ctx, azimuth, elevation, energy, angle, name):
    import math
    import bpy
    ob = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
    ob.data.energy, ob.data.angle = energy, math.radians(angle)
    ob.rotation_euler = (math.radians(90.0 - elevation), 0.0, math.radians(azimuth))
    ctx.scene.collection.objects.link(ob)
    return ob


# ------------------------------------------------------------------ terrain
@register("terrain.landforms", doc="Procedural terrain with landforms (worldkit.terrain.Terrain): keep-flat zones, "
          "quarries, outcrops, wadis, dunes, mounds, roughness; built as a coarse + fine mesh. Result: "
          "{terrain, objects, height}; '@id.height' snaps later steps to the ground.",
          params={"area": P("area", doc="x0, x1, y0, y1 (m)"), "cell": P("float", 8.0, range=(0.1, None)),
                  "fine": P("area", None, doc="a finer grid here"), "fine_cell": P("float", 2.5, range=(0.05, None)),
                  "base": P("any", None, doc="base height: a DEM result (@dem) or a number"),
                  "seed": P("int", 0), "keep_flat": P("list", [], doc="[[x0, x1, y0, y1, falloff?], ...]"),
                  "quarry": P("list", [], doc="[{x0, x1, y0, y1, depth, terraces, wall}]"),
                  "outcrops": P("list", [], doc="[{area, n, size, height}]"),
                  "wadi": P("list", [], doc="[{points, width, depth}]"),
                  "dunes": P("list", [], doc="[{area, amp, wavelength, direction, edge}]"),
                  "mounds": P("list", [], doc="[{area, n, radius, height}]"),
                  "roughness": P("dict", None, doc="{amp, scale}"),
                  "materials": P("list", None, doc="materials (refs), indices chosen by classify"),
                  "material": P("any", None, doc="one material for everything (e.g. @sand from terrain.material)"),
                  "name": P("str", "terrain")},
          cost="cpu-build", licence=PROC, stage="shot",
          example={"area": [-600, 600, -600, 600], "fine": [-80, 80, -80, 80], "keep_flat": [[-30, 30, -30, 30, 20]],
                   "dunes": [{"area": [-600, -100, -600, 600], "amp": 3}]})
def landforms(ctx, area, cell, fine, fine_cell, base, seed, keep_flat, quarry, outcrops, wadi, dunes, mounds,
              roughness, materials, material, name):
    from worldkit import terrain
    b = base if callable(base) else (lambda x, y, z=float(base): z) if isinstance(base, (int, float)) else None
    T = terrain.Terrain(base=b, seed=seed)
    for k in keep_flat:
        T.keep_flat(*k)
    for q in quarry:
        T.quarry(**q)
    for o in outcrops:
        T.outcrops(**o)
    for w in wadi:
        T.wadi(**w)
    for d in dunes:
        T.dunes(**d)
    for m in mounds:
        T.mounds(**m)
    if roughness:
        T.roughness(**roughness)
    mats = list(materials or []) or ([material] if material is not None else None)
    objs = T.build(name, tuple(area), cell=cell, fine=tuple(fine) if fine else None, fine_cell=fine_cell, materials=mats)
    return {"terrain": T, "objects": objs, "height": T.height, "object": objs[-1]}


@register("terrain.material", doc="One smoothly blended terrain material from Poly Haven texture layers "
          "(worldkit.terrain.blend_material): base layer first, each next one mixed in by its mask.",
          params={"name": P("str", "terrain_mat"), "layers": P("list", doc="[{asset, tile, tint, mask: [slope|below|noise, ...]}]"),
                  "res": P("str", "2k", choices=("1k", "2k", "4k"))},
          cost="network", licence=PH,
          example={"layers": [{"asset": "aerial_beach_01", "tile": 4.0}, {"asset": "rock_face", "tile": 6, "mask": ["slope", 0.9, 0.75]}]})
def terrain_material(ctx, name, layers, res):
    from worldkit import terrain
    lys = [dict(ly, mask=tuple(ly["mask"])) if "mask" in ly else ly for ly in layers]
    return terrain.blend_material(name, lys, res=res)


@register("terrain.tracks", doc="Trodden haul roads painted into a terrain material (worldkit.terrain.add_tracks): "
          "compacted darker ground, runner grooves, no ripples, soft edges; never a mesh decal. Calls accumulate.",
          params={"material": P("str"), "paths": P("list", doc="[[[x, y], ...], ...] or [{pts, width}, ...]"),
                  "width": P("float", 6.0, range=(0.5, 60.0)), "gauge": P("float", 0.84)},
          cost="cpu-build", licence="procedural", stage="ground",
          example={"material": "terrain_mat", "paths": [[[-200, 0], [0, 40], [120, 40]]], "width": 7})
def terrain_tracks(ctx, material, paths, width, gauge):
    import bpy
    from worldkit import terrain
    return terrain.add_tracks(bpy.data.materials[material], paths, width=width, gauge=gauge)


@register("shores.reeds", doc="Reed clumps in patches along the real banks of rectangular water surfaces "
          "(worldkit.shores): none where another surface continues the water, none in open water.",
          params={"props": P("ref"), "rects": P("list", doc="[[x0, x1, y0, y1], ...] water surfaces"),
                  "kind": P("str", "reed"), "seed": P("int", 99), "probe": P("float", 1.5), "name": P("str", "reeds"),
                  "cell": P("float", 60.0)},
          cost="cpu-build", licence="procedural", stage="water",
          example={"props": "@egypt_ok.props", "rects": [[310, 450, -70, 70], [450, 1600, -22, 22]]})
def shore_reeds(ctx, props, rects, kind, seed, probe, name, cell):
    from worldkit import shores
    pts = shores.reeds([tuple(r) for r in rects], props["kinds"].get(kind, []), seed=seed, probe=probe)
    return {"points": pts, "objects": _place(ctx, name, props, pts, cell)}


@register("terrain.dem", doc="Real elevation (SRTM GL1, public domain) around a place, as a height function in scene "
          "metres (worldkit.terrain.DEM): pass it as terrain.landforms base (@dem). Tiles download once.",
          params={"lat": P("float", range=(-90, 90)), "lon": P("float", range=(-180, 180)),
                  "files": P("list", None, doc="GeoTIFF/.hgt paths (default: fetch SRTM tiles)"),
                  "radius": P("float", 25000.0, range=(100, None), doc="m"), "cell": P("float", 30.0, range=(1, None)),
                  "origin": P("vec2", [0.0, 0.0]), "rotation_deg": P("float", 0.0), "scale": P("float", 1.0),
                  "z_offset": P("float", 0.0), "z_scale": P("float", 1.0), "fill_nodata": P("bool", True),
                  "lowpass": P("float", None, doc="sigma (cells)")},
          cost="cpu-build,network", licence="public domain (NASA SRTM)",
          example={"lat": 29.9792, "lon": 31.1342, "radius": 12000})
def dem(ctx, lat, lon, files, radius, cell, origin, rotation_deg, scale, z_offset, z_scale, fill_nodata, lowpass):
    from worldkit import terrain
    paths = files or terrain.fetch_srtm(lat, lon, radius / 1000.0 + 2.0)
    D = terrain.DEM.from_files(paths, lat, lon, origin=tuple(origin), rotation_deg=rotation_deg, scale=scale,
                               z_offset=z_offset, z_scale=z_scale, radius=radius, cell=cell)
    if fill_nodata:
        D.fill_nodata()
    if lowpass:
        D.lowpass(lowpass)
    return D


# ------------------------------------------------------------------ sky and atmosphere
MOODS = ("golden_hour", "dawn", "morning", "noon", "clear_noon", "dusk", "overcast")


@register("sky.photo", doc="Light the shot with a photographed Poly Haven sky (worldkit.sky.apply): its sun turned to "
          "the azimuth asked for, strength calibrated. Logs 'skipped' when offline. (Shot `sky:` does the same "
          "through worldkit.shot's own sky stage.)",
          params={"mood": P("str", "golden_hour", choices=MOODS), "asset": P("str", None, doc="a Poly Haven sky id"),
                  "sun_az": P("float", None), "sun_el": P("float", None), "sun_irradiance": P("float", None),
                  "res": P("str", "4k", choices=("1k", "2k", "4k", "8k")), "keep_sun_lamps": P("bool", False)},
          cost="network", licence="CC0 (Poly Haven)", stage="after_shot", example={"mood": "golden_hour", "sun_az": 115})
def sky_photo(ctx, mood, asset, sun_az, sun_el, sun_irradiance, res, keep_sun_lamps):
    from worldkit import sky
    try:
        info = sky.apply(ctx.scene, sun_az=sun_az, sun_el=sun_el, mood=mood, asset=asset, sun_irradiance=sun_irradiance,
                         res=res, keep_sun_lamps=keep_sun_lamps)
    except Exception as e:
        ctx.log(f"sky skipped ({type(e).__name__}: {e})")
        return None
    return info


ATMOS = ("dawn", "morning", "golden_hour", "noon", "clear_noon", "dusk", "overcast")


@register("atmosphere.preset", doc="Aerial perspective in the compositor, optional heat shimmer and bounded volumes "
          "(worldkit.atmosphere.apply). Never a whole-world fog.",
          params={"preset": P("str", "golden_hour", choices=ATMOS), "camera_far": P("float", None, range=(1, None)),
                  "regions": P("list", [], doc="bounded volume regions (atmosphere.apply)"), "z_ref": P("float", 0.0),
                  "shimmer": P("any", None), "haze_color": P("color", None),
                  "overrides": P("dict", {}, doc="preset values to change (visibility, scale_height, ...)")},
          cost="cpu-build", licence=PROC, stage="atmosphere", example={"preset": "golden_hour", "camera_far": 1500})
def atmosphere_preset(ctx, preset, camera_far, regions, z_ref, shimmer, haze_color, overrides):
    from worldkit import atmosphere
    return atmosphere.apply(ctx.scene, preset=preset, camera_far=camera_far, regions=tuple(regions), quality=ctx.quality,
                            z_ref=z_ref, shimmer=shimmer, haze_color=tuple(haze_color) if haze_color else None, **overrides)


# ------------------------------------------------------------------ water
@register("water.river", doc="A river surface (worldkit.water.river): silty or clear water with flow, wind ripples, "
          "foam and shallow edges at its banks.",
          params={"target": P("any", doc="a flat water object (@ref / name) or bounds [x0, x1, y0, y1, z]"),
                  "name": P("str", None), "style": P("str", "silty"), "flow": P("vec2", [0.0, 0.0]),
                  "wind": P("vec2", [0.3, -1.0]), "wave_height": P("float", 0.10, range=(0, 5)),
                  "banks": P("any", "auto"), "skirt": P("float", 0.4), "cell": P("float", 40.0, range=(0.5, None)),
                  "shallow_width": P("float", 4.0), "fade_distance": P("float", 400.0)},
          cost="cpu-build", licence=PROC, stage="water", example={"target": [-400, 400, -60, 60, 0.0], "flow": [0.4, 0]})
def river(ctx, target, name, style, flow, wind, wave_height, banks, skirt, cell, shallow_width, fade_distance):
    from worldkit import water
    tgt = tuple(target) if isinstance(target, (list, tuple)) else ctx.obj(target)
    return water.river(tgt, name=name, style=style, flow=tuple(flow), wind=tuple(wind), wave_height=wave_height,
                       banks=banks, skirt=skirt, cell=cell, shallow_width=shallow_width, fade_distance=fade_distance)


@register("water.wake", doc="A wake decal following a moving boat (its animated transform, local +X forward).",
          params={"boat": P("obj"), "surface": P("obj", None), "water_z": P("float", None), "length": P("float", None),
                  "beam": P("float", None), "trail_max": P("float", None), "name": P("str", None)},
          cost="cpu-build", licence=PROC, stage="water", example={"boat": "@boat", "surface": "@river"})
def wake(ctx, boat, surface, water_z, length, beam, trail_max, name):
    from worldkit import water
    return water.wake(ctx.obj(boat), surface=ctx.obj(surface) if surface else None, water_z=water_z, length=length,
                      beam=beam, trail_max=trail_max, name=name)


@register("water.bank_strip", doc="Wet mud on the land side of a river surface's banks.",
          params={"surface": P("obj"), "width": P("float", 3.0), "drop": P("float", 0.45), "name": P("str", None)},
          cost="cpu-build", licence=PROC, stage="water", example={"surface": "@river"})
def bank_strip(ctx, surface, width, drop, name):
    from worldkit import water
    return water.bank_strip(ctx.obj(surface), width=width, drop=drop, name=name)


# ------------------------------------------------------------------ vegetation and placement
def _place(ctx, name, lib, pts, cell):
    from worldkit import instancing
    col = lib["collection"] if isinstance(lib, dict) else lib[0] if isinstance(lib, (tuple, list)) else lib
    return instancing.instancer_cells(name, col, pts, cell=cell)


@register("biome.library", doc="Vegetation variants (palms, acacias, sycamores, papyrus, crops) in one instancing "
          "collection. Result: {collection, kinds}.",
          params={"palms": P("int", 6, range=(0, 64)), "acacias": P("int", 3, range=(0, 64)),
                  "sycamores": P("int", 2, range=(0, 64)), "papyrus_n": P("int", 3, range=(0, 64)),
                  "crops": P("list", ["wheat_green", "wheat_ripe", "young"]), "seed": P("int", 0)},
          cost="cpu-build", licence=PH, example={"palms": 6, "acacias": 2})
def biome_library(ctx, palms, acacias, sycamores, papyrus_n, crops, seed):
    from worldkit import biome
    col, kinds = biome.library(palms=palms, acacias=acacias, sycamores=sycamores, papyrus_n=papyrus_n, crops=tuple(crops), seed=seed)
    return {"collection": col, "kinds": kinds}


@register("biome.grove", doc="Trees in natural clumps over an area, instanced from a biome.library result.",
          params={"library": P("ref", doc="@<biome.library step>"), "area": P("area"), "n": P("int", range=(0, 100000)),
                  "kinds": P("list", None, doc="kinds to use (default: palm-like kinds of the library)"),
                  "mix": P("dict", None, doc="{kind: weight}"), "seed": P("int", 0), "z": P("float", 0.0),
                  "clump": P("float", 0.7, range=(0, 1)), "keep_out": P("list", []), "name": P("str", "grove"),
                  "cell": P("float", 60.0)},
          cost="cpu-build", licence=PH, example={"library": "@biome.library", "area": [-200, 200, 80, 300], "n": 60})
def grove(ctx, library, area, n, kinds, mix, seed, z, clump, keep_out, name, cell):
    from worldkit import biome
    K = library["kinds"]
    ks = {k: K[k] for k in (kinds or K)}
    pts = biome.grove(tuple(area), n, ks, mix=mix, seed=seed, z=z, clump=clump, keep_out=tuple(map(tuple, keep_out)))
    return {"points": pts, "objects": _place(ctx, name, library, pts, cell)}


@register("biome.cover", doc="Crop patches edge to edge over the faces of an object whose material index has a rule.",
          params={"library": P("ref"), "object": P("obj"), "rules": P("dict", doc="{material index: kind}"),
                  "roi": P("area", None), "patch": P("float", 2.5), "seed": P("int", 0), "z_offset": P("float", 0.0),
                  "name": P("str", "cover"), "cell": P("float", 60.0)},
          cost="cpu-build", licence=PH, example={"library": "@biome.library", "object": "@terrain.object", "rules": {"2": "wheat_ripe"}})
def cover(ctx, library, object, rules, roi, patch, seed, z_offset, name, cell):
    from worldkit import biome
    pts = biome.cover(ctx.obj(object), {int(k): v for k, v in rules.items()}, library["kinds"],
                      roi=tuple(roi) if roi else None, patch=patch, seed=seed, z_offset=z_offset)
    return {"points": pts, "objects": _place(ctx, name, library, pts, cell)}


@register("camps.clutter", doc="Lived-in clutter: props in clusters over an area (worldkit.camps), instanced from a "
          "prop library result {collection, kinds} (e.g. egypt_ok.props).",
          params={"props": P("ref"), "area": P("area"), "n": P("int", range=(0, 100000)), "seed": P("int", 0),
                  "mix": P("list", None, doc="[[kind, weight, [smin, smax]], ...] (default camps.MIX)"),
                  "z": P("float", 0.0), "spread": P("float", 1.6), "name": P("str", "clutter"), "cell": P("float", 60.0)},
          cost="cpu-build", licence=PROC, example={"props": "@egypt_ok.props", "area": [-30, 30, -30, 30], "n": 80})
def clutter(ctx, props, area, n, seed, mix, z, spread, name, cell):
    from worldkit import camps
    kw = {"mix": [(k, w, tuple(s)) for k, w, s in mix]} if mix else {}
    pts = camps.clutter(tuple(area), n, ctx.rng(seed), props["kinds"], z=z, spread=spread, **kw)
    return {"points": pts, "objects": _place(ctx, name, props, pts, cell)}


@register("camps.features", doc="Grouped features: shade shelters with props under them, heaps, rows of jars.",
          params={"props": P("ref"), "area": P("area"), "seed": P("int", 0), "z": P("float", 0.0),
                  "shelters": P("int", 0), "heaps": P("int", 0), "gypsum": P("int", 0), "jars_station": P("int", 0),
                  "name": P("str", "features"), "cell": P("float", 60.0)},
          cost="cpu-build", licence=PROC, example={"props": "@egypt_ok.props", "area": [-30, 30, -30, 30], "shelters": 3})
def features(ctx, props, area, seed, z, shelters, heaps, gypsum, jars_station, name, cell):
    from worldkit import camps
    pts = camps.features(tuple(area), ctx.rng(seed), props["kinds"], z=z, shelters=shelters, heaps=heaps, gypsum=gypsum,
                         jars_station=jars_station)
    return {"points": pts, "objects": _place(ctx, name, props, pts, cell)}


@register("instancing.cells", doc="Instance a collection at points, split into cell objects (each can be culled or "
          "snapped on its own). Points: [x, y, z, rx, ry, rz, sx, sy, sz, variant index].",
          params={"collection": P("any", doc="a collection, a {collection} result or a collection name"),
                  "points": P("any", doc="points or a result with points"), "name": P("str", "instances"),
                  "cell": P("float", 60.0, range=(1, None)), "keep_out": P("list", [])},
          cost="cpu-build", licence=PROC, example={"collection": "@egypt_ok.props", "points": "@camp.points"})
def cells(ctx, collection, points, name, cell, keep_out):
    import bpy
    from worldkit import instancing
    col = collection["collection"] if isinstance(collection, dict) else bpy.data.collections[collection] \
        if isinstance(collection, str) else collection
    pts = points["points"] if isinstance(points, dict) else points
    return instancing.instancer_cells(name, col, [tuple(p) for p in pts], cell=cell, keep_out=tuple(map(tuple, keep_out)))


@register("scatter.layer", doc="An OpenScatter layer on a surface (Poisson points, slope/height masks, camera culling).",
          params={"name": P("str", "scatter"), "surface": P("obj"), "instances": P("any", doc="object or collection (name/@ref)"),
                  "density": P("float", 10.0, range=(0, None), doc="points per m2"), "min_distance": P("float", 0.0),
                  "seed": P("int", 0), "scale": P("vec2", [1.0, 1.0]), "random_rotation": P("vec3", [0.0, 0.0, 1.0]),
                  "align_to_surface": P("bool", False), "slope_max": P("float", None, range=(0, 1)),
                  "height_max": P("float", None), "avoid": P("obj", None), "avoid_distance": P("float", 1.0),
                  "cull_distance": P("float", None)},
          cost="cpu-build", licence="GPL-3.0 (OpenScatter) + procedural", stage="scatter",
          example={"surface": "@terrain.object", "instances": "rocks", "density": 0.5, "cull_distance": 300})
def scatter_layer(ctx, name, surface, instances, density, min_distance, seed, scale, random_rotation, align_to_surface,
                  slope_max, height_max, avoid, avoid_distance, cull_distance):
    import bpy
    from worldkit import scatter
    inst = instances
    if isinstance(inst, str):
        inst = bpy.data.collections.get(inst) or ctx.obj(inst)
    elif isinstance(inst, dict):
        inst = inst.get("collection")
    return scatter.layer(name, ctx.obj(surface), inst, density=density, min_distance=min_distance, seed=seed,
                         scale=tuple(scale), random_rotation=tuple(random_rotation), align_to_surface=align_to_surface,
                         slope_max=slope_max, height_max=height_max, avoid=ctx.obj(avoid) if avoid else None,
                         avoid_distance=avoid_distance, cull_distance=cull_distance)


@register("fauna.flock", doc="Birds circling (kites over a site, egrets over a river): bodies with flapping wings on "
          "looping keys.",
          params={"name": P("str", "flock"), "center": P("vec2"), "n": P("int", 16, range=(1, 500)),
                  "radius": P("float", 70.0), "h": P("float", 30.0, doc="height (m)"), "seed": P("int", 0),
                  "dark": P("bool", True), "span": P("float", 1.3, doc="wing span (m)")},
          cost="cpu-build", licence=PROC, example={"center": [150, 220], "n": 22, "radius": 90, "h": 55})
def flock(ctx, name, center, n, radius, h, seed, dark, span):
    from worldkit import fauna
    return fauna.flock(name, tuple(center), n, radius, h, seed, dark=dark, span=span)


# ------------------------------------------------------------------ volumes (bounded, never a whole-world fog)
@register("volumes.haze_box", doc="Aerial-perspective haze over a landscape, bounded (x0, x1, y0, y1, z0, z1).",
          params={"name": P("str", "haze"), "bounds": P("bounds"), "density": P("float", 0.003, range=(0, 1)),
                  "color": P("color", [0.92, 0.86, 0.76]), "anisotropy": P("float", 0.6, range=(-1, 1)),
                  "falloff_height": P("float", 25.0)},
          cost="gpu", licence=PROC, stage="detail", example={"bounds": [-300, 300, -300, 300, 0, 40]})
def haze_box(ctx, name, bounds, density, color, anisotropy, falloff_height):
    from worldkit import volumes
    return volumes.haze_box(name, tuple(bounds), density=density, color=tuple(color), anisotropy=anisotropy,
                            falloff_height=falloff_height)


@register("volumes.shaft_box", doc="Dusty air in a pit, a hall or a street: sunlight entering it draws shafts.",
          params={"name": P("str", "shafts"), "bounds": P("bounds"), "density": P("float", 0.012, range=(0, 1)),
                  "color": P("color", [1.0, 0.93, 0.82]), "anisotropy": P("float", 0.75, range=(-1, 1))},
          cost="gpu", licence=PROC, stage="detail", example={"bounds": [-6, 6, -4, 4, 0, 8]})
def shaft_box(ctx, name, bounds, density, color, anisotropy):
    from worldkit import volumes
    return volumes.shaft_box(name, tuple(bounds), density=density, color=tuple(color), anisotropy=anisotropy)


@register("volumes.dust_plume", doc="A local noisy dust cloud (runners, a dropped block, a crowd walking).",
          params={"name": P("str", "dust"), "base": P("vec3"), "radius": P("float", 3.0), "height": P("float", 2.5),
                  "density": P("float", 0.25, range=(0, 10)), "color": P("color", [0.78, 0.68, 0.55])},
          cost="gpu", licence=PROC, stage="detail", example={"base": [0, 0, 0], "radius": 2})
def dust_plume(ctx, name, base, radius, height, density, color):
    from worldkit import volumes
    return volumes.dust_plume(name, tuple(base), radius=radius, height=height, density=density, color=tuple(color))


@register("volumes.mist_layer", doc="Low mist (or a dust layer) lying on the ground or water over bounds.",
          params={"name": P("str", "mist"), "bounds": P("bounds"), "density": P("float", 0.012, range=(0, 1)),
                  "height": P("float", 3.0), "color": P("color", [0.86, 0.9, 0.95]), "tiers": P("int", 3, range=(1, 12)),
                  "patches": P("int", 6, range=(0, 64)), "seed": P("int", 0)},
          cost="gpu", licence=PROC, stage="detail", example={"bounds": [-200, 200, -50, 50, 0]})
def mist_layer(ctx, name, bounds, density, height, color, tiers, patches, seed):
    from worldkit import volumes
    return volumes.mist_layer(name, tuple(bounds), density=density, height=height, color=tuple(color), tiers=tiers,
                              patches=patches, seed=seed)


@register("volumes.sun_shafts", doc="Dusty air where sunlight is broken by geometry: the shadows draw shafts.",
          params={"name": P("str", "sun_shafts"), "bounds": P("bounds"), "sun_dir": P("vec3"),
                  "density": P("float", 0.012), "color": P("color", [1.0, 0.93, 0.82]), "max_lean": P("float", 2.5),
                  "texture": P("bool", False)},
          cost="gpu", licence=PROC, stage="detail", example={"bounds": [-10, 10, -10, 10, 0, 12], "sun_dir": [0.3, -0.5, 0.8]})
def sun_shafts(ctx, name, bounds, sun_dir, density, color, max_lean, texture):
    from worldkit import volumes
    return volumes.sun_shafts(name, tuple(bounds), tuple(sun_dir), density=density, color=tuple(color),
                              max_lean=max_lean, texture=texture)


@register("volumes.quality", doc="Scale every volume density (0 = off): cheaper previews.",
          params={"factor": P("float", 0.5, range=(0, 10))}, cost="free", licence=PROC, stage="preset",
          example={"factor": 0.5})
def volumes_quality(ctx, factor):
    from worldkit import volumes
    return volumes.set_quality(factor)
