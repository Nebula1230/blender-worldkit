"""Asset plug-ins: Poly Haven (CC0) models, materials and HDRIs; Sketchfab models filtered by licence
(worldkit.assets, WORLDKIT_ALLOW_LICENSES); TRELLIS image-to-3D models (worldkit.gen3d, AI, opt-in); CC0 museum
photos (worldkit.museum, inputs for image-to-3D). Downloads happen at build time and are cached."""
from ..registry import P, register


def _place(ob, location, rotation_z):
    import math
    if location is not None:
        ob.location = tuple(location)
    if rotation_z is not None:
        ob.rotation_euler.z = math.radians(rotation_z)
    return ob


@register("polyhaven.model", doc="Import a Poly Haven model (glTF, CC0) and place it; max_polys decimates it.",
          params={"asset": P("str", doc="Poly Haven model id"), "res": P("str", "1k", choices=("1k", "2k", "4k")),
                  "location": P("vec3", None), "rotation_z": P("float", None, doc="degrees"),
                  "max_polys": P("int", None, range=(10, None))},
          cost="network", licence="CC0 (Poly Haven)", example={"asset": "wooden_crate_01", "location": [2, 0, 0]})
def ph_model(ctx, asset, res, location, rotation_z, max_polys):
    from worldkit import polyhaven
    objs = polyhaven.model(asset, res=res)
    for o in objs:
        if max_polys and o.type == "MESH":
            polyhaven.decimate(o, max_polys)
        if o.parent is None:
            _place(o, location, rotation_z)
    return objs


@register("polyhaven.collection", doc="Several Poly Haven models in one hidden collection, each at the origin: the "
          "variants for instancing / scatter. Result: {collection, kinds} (kind = model id).",
          params={"assets": P("list", items="str"), "name": P("str", "ph_models"), "res": P("str", "1k"),
                  "max_polys": P("int", None)},
          cost="network", licence="CC0 (Poly Haven)", example={"assets": ["rock_moss_set_01", "boulder_01"], "name": "rocks"})
def ph_collection(ctx, assets, name, res, max_polys):
    from worldkit import polyhaven
    col = polyhaven.model_collection(assets, name, res=res, max_polys=max_polys)
    return {"collection": col, "kinds": {a: [i] for i, a in enumerate(assets)}}


@register("polyhaven.material", doc="A PBR material from a Poly Haven texture set (UV-mapped meshes), optionally "
          "assigned to objects; box: true makes a box-projected one for procedural meshes without UVs.",
          params={"asset": P("str"), "res": P("str", "1k", choices=("1k", "2k", "4k")), "scale": P("float", 1.0),
                  "displacement": P("float", 0.0), "box": P("bool", False), "name": P("str", None),
                  "assign": P("list", [], doc="objects (@refs / names) to give it")},
          cost="network", licence="CC0 (Poly Haven)", example={"asset": "cobblestone_floor_08", "box": True, "assign": ["@ground"]})
def ph_material(ctx, asset, res, scale, displacement, box, name, assign):
    from worldkit import polyhaven
    if box:
        m = polyhaven.box_material(name or f"ph_box_{asset}", asset, tile=scale, res=res)
    else:
        m = polyhaven.material(asset, res=res, scale=scale, displacement=displacement)
    for a in assign:
        ob = ctx.obj(a)
        if ob.data and hasattr(ob.data, "materials"):
            ob.data.materials.clear()
            ob.data.materials.append(m)
    return m


@register("polyhaven.hdri", doc="A Poly Haven HDRI as the world (no sun matching: sky.photo does that).",
          params={"asset": P("str"), "res": P("str", "2k"), "strength": P("float", 1.0, range=(0, None)),
                  "rotation_z": P("float", 0.0)},
          cost="network", licence="CC0 (Poly Haven)", stage="after_shot", example={"asset": "kloofendal_48d_partly_cloudy_puresky"})
def ph_hdri(ctx, asset, res, strength, rotation_z):
    from worldkit import polyhaven
    return polyhaven.world_hdri(asset, res=res, strength=strength, rotation_z=rotation_z)


@register("assets.model", doc="A downloadable Sketchfab model as one mesh standing on z = 0, scaled to a real height "
          "or length; only licences in WORLDKIT_ALLOW_LICENSES (the spec's assets.licences) load, credited in CREDITS.md.",
          params={"uid": P("str"), "height": P("float", None), "length": P("float", None), "max_polys": P("int", None),
                  "name": P("str", None), "location": P("vec3", None), "rotation_z": P("float", None)},
          cost="network", licence="CC0/CC-BY (filtered)", example={"uid": "0123456789abcdef", "height": 1.1})
def sf_model(ctx, uid, height, length, max_polys, name, location, rotation_z):
    from worldkit import assets
    return _place(assets.model(uid, height=height, length=length, max_polys=max_polys, name=name), location, rotation_z)


def _gen3d_licence(params):
    return "MIT (TRELLIS) + CC0 (source photos)" if params.get("export") == "vertex-colors" else \
        "non-commercial: nvdiffrast (TRELLIS textured bake)"


@register("gen3d.model", doc="An AI-reconstructed 3D model (open-source TRELLIS on the GPU machine, from a CC0 photo), "
          "read from $WORLDKIT_GEN3D. Needs assets.ai: true; labelled AI in CREDITS.md. export: vertex-colors models are "
          "commercial-safe; textured ones use a non-commercial bake (personal videos only; gen3d refuses them otherwise).",
          params={"name": P("str", doc="model folder name"), "height": P("float", None), "length": P("float", None),
                  "max_polys": P("int", None), "location": P("vec3", None), "rotation_z": P("float", None),
                  "export": P("str", "vertex-colors", choices=("textured-noncommercial", "vertex-colors"),
                              doc="what the model was exported as (decides its licence)")},
          cost="cpu-build", licence="MIT (TRELLIS) / non-commercial: nvdiffrast (textured)", ai=True,
          licence_for=_gen3d_licence, example={"name": "jar_cleveland_1234", "height": 0.6, "export": "vertex-colors"})
def g3_model(ctx, name, height, length, max_polys, location, rotation_z, export):
    from worldkit import gen3d
    return _place(gen3d.model(name, height=height, length=length, max_polys=max_polys), location, rotation_z)


@register("museum.photos", kind="setup", doc="CC0 / public-domain photos of real objects from museum open-access "
          "APIs (Cleveland, Chicago), saved with sidecar .json: inputs for gen3d. Runs at setup; plain Python.",
          params={"query": P("str"), "source": P("str", "cleveland", choices=("cleveland", "chicago")),
                  "culture": P("str", None), "period": P("str", None), "limit": P("int", 12, range=(1, 200)),
                  "out": P("path", "photos")},
          cost="network", licence="CC0 (museum open access)", example={"query": "jar", "culture": "Egypt", "limit": 6})
def photos(ctx, query, source, culture, period, limit, out):
    from worldkit import museum
    items = museum.search(query, source=source, culture=culture, period=period, limit=limit)
    return museum.fetch(items, out)
