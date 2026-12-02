"""egypt_ok plug-ins: the Old Kingdom kit's public builders in the registry (thin wrappers, no behaviour of their
own). Loaded by path (registry.load_plugins(kits=["egypt_ok"])), so nothing here may need Blender at import.

    kits: [egypt_ok]                                   # video.yaml
    steps:
      - {use: egypt_ok.props, id: props}
      - {use: egypt_ok.camp, area: [-30, 30, -30, 30], n: 80, shelters: 3}
      - {use: egypt_ok.sledge, location: [0, 0, 0], facing: 0.3}
    heroes: {block: {builder: egypt_ok.block, size: [1.3, 1.0, 0.85], mark: {strokes: egypt_ok.crew_mark}}}
"""
from worldkit.registry import P, register

LIC = "procedural + CC0 (Poly Haven textures)"
LIC_PROPS = "procedural + CC0/CC-BY (filtered)"
MATS = ("tura", "core", "ruin")


def _mat(name, marked=False):
    from worldkit.kits import egypt_ok as EK
    m = {"tura": EK.M_tura, "core": EK.M_core, "ruin": EK.M_ruin}[name]()
    return EK.marked(m) if marked else m


@register("egypt_ok.configure", kind="setup", doc="Kit options (egypt_ok.configure): texture resolution and a "
          "local Poly Haven texture folder. Written as `kits: {egypt_ok: {tex_res: 1k}}`.",
          params={"tex_res": P("str", None, choices=("1k", "2k", "4k")), "polyhaven_dir": P("path", None)},
          cost="free", licence=LIC, example={"tex_res": "2k"})
def configure(ctx, tex_res, polyhaven_dir):
    from worldkit.kits import egypt_ok as EK
    return EK.configure(**{k: v for k, v in (("tex_res", tex_res), ("polyhaven_dir", polyhaven_dir)) if v is not None})


@register("egypt_ok.block", kind="builder", doc="A dressed limestone block with chipped corners (stone.block_obj): "
          "white Tura casing, Giza core or weathered ruin stone, optionally with masons' marks in red ochre. "
          "chisel: a close-up block (stone.hero_block: densified to `spacing` m, chisel marks displaced inward <= depth).",
          params={"material": P("str", "tura", choices=MATS), "marked": P("bool", False), "name": P("str", "block"),
                  "chisel": P("bool", False), "spacing": P("float", 0.016, range=(0.006, 0.05)),
                  "depth": P("float", 0.0025, range=(0.0, 0.01), doc="m, inward; keep < a decal's 3 mm offset"),
                  "seed": P("int", 2560)},
          cost="cpu-build", licence=LIC, example={"material": "tura", "chisel": True})
def block(ctx, size, material="tura", marked=False, name="block", chisel=False, spacing=0.016, depth=0.0025, seed=2560):
    from worldkit.kits import egypt_ok as EK
    L, D, H = size
    if chisel:
        from worldkit.kits.egypt_ok import stone
        return stone.hero_block(name, (L, D, H), seed=seed, mat=_mat(material, marked), spacing=spacing, depth=depth)
    return EK.block_obj(name, -L / 2, L / 2, -D / 2, D / 2, 0.0, H, _mat(material, marked))


@register("egypt_ok.sledge", doc="A hauling sledge: two runners with upswept prows, lashed crossbars, the block roped "
          "down (faces +Y).",
          params={"name": P("str", "sledge"), "location": P("vec3", [0.0, 0.0, 0.0]), "facing": P("float", 0.0, doc="radians"),
                  "block_size": P("vec3", [1.3, 1.0, 0.85]), "block_material": P("str", "tura", choices=MATS)},
          cost="cpu-build", licence=LIC, example={"location": [0, 0, 0], "facing": 0.3})
def sledge(ctx, name, location, facing, block_size, block_material):
    from worldkit.kits import egypt_ok as EK
    return EK.sledge(name, tuple(location), facing=facing, block_size=tuple(block_size), block_mat=_mat(block_material))


@register("egypt_ok.block_piles", doc="Stockpiles of blocks: rows of 1-4, some stacked, some on log rollers, tools.",
          params={"n": P("int", 20, range=(1, 2000)), "region": P("area"), "seed": P("int", 0), "white": P("bool", False)},
          cost="cpu-build", licence=LIC, example={"n": 20, "region": [-40, 40, 20, 60]})
def block_piles(ctx, n, region, seed, white):
    from worldkit.kits import egypt_ok as EK
    return EK.block_piles(n, tuple(region), seed=seed, white=white)


@register("egypt_ok.props", doc="The kit's prop library (procedural + licence-filtered real models), built once per "
          "scene. Result: {collection, kinds} for camps.clutter, egypt_ok.camp, instancing.cells.",
          params={}, cost="cpu-build,network", licence=LIC_PROPS, example={})
def props(ctx):
    from worldkit.kits import egypt_ok as EK
    col, K = EK.props()
    return {"collection": col, "kinds": K}


@register("egypt_ok.camp", doc="A work camp: clustered clutter plus shelters, heaps and jar rows, instanced in cells "
          "(proplib.camp_points + features + scatter_place; FOOTPRINTS kept clear).",
          params={"area": P("area"), "n": P("int", 60, range=(0, 100000)), "seed": P("int", 0), "z": P("float", 0.0),
                  "shelters": P("int", 0), "heaps": P("int", 0), "gypsum": P("int", 0), "jars_station": P("int", 0),
                  "name": P("str", "camp"), "cell": P("float", 60.0)},
          cost="cpu-build", licence=LIC_PROPS, example={"area": [-30, 30, -30, 30], "n": 80, "shelters": 3})
def camp(ctx, area, n, seed, z, shelters, heaps, gypsum, jars_station, name, cell):
    from worldkit.kits import egypt_ok as EK
    col, _K = EK.props()
    rnd = ctx.rng(seed)
    pts = EK.camp_points(tuple(area), n, rnd, z=z) + EK.features(tuple(area), rnd, z=z, shelters=shelters, heaps=heaps,
                                                                gypsum=gypsum, jars_station=jars_station)
    return {"points": pts, "objects": EK.scatter_place(name, col, pts, cell=cell)}


@register("egypt_ok.boat", doc="An Old Kingdom cargo boat (hull, bipod mast, rig, sail, rowers, steering oars), "
          "optionally brought to life over the shot (rowing when moving, idle crew when not).",
          params={"name": P("str", "boat"), "location": P("vec3", [0.0, 0.0, 0.0]), "heading": P("float", 0.0, doc="radians"),
                  "L": P("float", 20.0, range=(4, 80)), "cargo": P("int", 4), "crew": P("int", 5), "sail": P("bool", True),
                  "seed": P("int", 0), "white": P("bool", True), "alive": P("bool", False), "moving": P("bool", True)},
          cost="cpu-build", licence=LIC, example={"location": [0, 0, 0], "heading": 0.2, "alive": True})
def boat(ctx, name, location, heading, L, cargo, crew, sail, seed, white, alive, moving):
    from worldkit.kits import egypt_ok as EK
    root = EK.boat(name, tuple(location), heading, L=L, cargo=cargo, crew=crew, sail=sail, seed=seed, white=white)
    if alive:
        f0, f1 = round(ctx.span[0] * ctx.fps), round(ctx.span[1] * ctx.fps) - 1
        EK.bring_to_life(root, moving, f0, f1)
    return root


@register("egypt_ok.town", doc="A workers' town: a grid of mud-brick houses (11 m pitch) with yards, bakeries and "
          "jars; the props they collect are instanced afterwards.",
          params={"center": P("vec2", [0.0, 0.0]), "rows": P("int", 6, range=(1, 40)), "cols": P("int", 7, range=(1, 40)),
                  "seed": P("int", 0), "props_name": P("str", "townprops")},
          cost="cpu-build", licence=LIC, example={"center": [120, 40], "rows": 4, "cols": 5})
def town(ctx, center, rows, cols, seed, props_name):
    from worldkit.kits import egypt_ok as EK
    EK.town(center[0], center[1], rows=rows, cols=cols, seed=seed)
    return EK.scatter_town_props(props_name)


@register("egypt_ok.pyramid", doc="A pyramid at any construction stage (pyramid.build, the kit's one pyramid builder): "
          "instanced block courses (one seeded course table for every stage), undressed white casing ring, casing "
          "dressed from the top down, capstone, construction ramp, or today's ruin; far courses as one shaded mesh.",
          params={"name": P("str", "pyramid"), "half": P("float", 115.165, doc="base half-width (m)"),
                  "full_h": P("float", 146.6, doc="apex height (m)"), "height": P("float", None, doc="built so far (m)"),
                  "center": P("vec2", [0.0, 0.0]), "ring": P("str", "casing", choices=("casing", "core")),
                  "dressed_from": P("float", None, doc="faces dressed smooth above this height (m)"),
                  "ramp": P("bool", False), "ruin": P("bool", False, doc="today's state: casing gone, top missing"),
                  "today_h": P("float", None, doc="height of the ruin (m)"), "near": P("list", None, doc="points where courses are real blocks"),
                  "near_dist": P("float", 220.0), "seed": P("int", 0), "partial": P("bool", True)},
          cost="cpu-heavy", licence=LIC, example={"height": 60, "ramp": True})
def pyramid(ctx, name, half, full_h, height, center, ring, dressed_from, ramp, ruin, today_h, near, near_dist, seed, partial):
    from worldkit.kits.egypt_ok import pyramid as PY
    spec = PY.Spec(base=2 * half, apex=full_h, today=today_h, seed=seed, name=name)
    st = PY.Stage.today_of(spec) if ruin else PY.Stage(reached=height, ring=ring, dressed_from=dressed_from, ramp=ramp,
                                                       partial=partial)
    return PY.build(name, spec, st, at=(center[0], center[1], 0.0), near=near, near_dist=near_dist)


@register("egypt_ok.crew_mark", kind="strokes", doc="A work gang's painted mark (stylised hieratic gang name, Khufu's "
          "cartouche, levelling line): illustrative, label it as such.", params={}, cost="free", licence="procedural",
          example={})
def crew_mark(ctx):
    from worldkit.kits.egypt_ok import marks
    return marks.crew_mark()


# ---------------------------------------------------------------- close-up surfaces (detail.py)
def _obj(name):
    import bpy
    o = bpy.data.objects.get(name)
    if o is None:
        raise KeyError(f"no object {name!r}")
    return o


def _assign(objects, m):
    for n in objects or ():
        o = _obj(n)
        o.data.materials.clear()
        o.data.materials.append(m)


@register("egypt_ok.casing", doc="Polished white casing in offset courses (detail.casing): hairline joints with dust, "
          "per-block tone/polish/tilt, worn arrises, inward displacement where the mesh is dense. Assigned to `objects`; "
          "`near` = world box refined for close-ups (detail.refine_near).",
          params={"objects": P("list", []), "course": P("float", 1.15), "length": P("float", 1.8),
                  "joint": P("float", 0.0015, doc="m"), "disp": P("float", 0.004, doc="m"), "near": P("bounds", None),
                  "spacing": P("float", 0.02, range=(0.005, 0.2))},
          cost="cpu-build", licence=LIC, example={"objects": ["white_pyramid"], "near": [-10, 10, -120, -100, 0, 20]})
def casing(ctx, objects, course, length, joint, disp, near, spacing):
    from worldkit.kits.egypt_ok import detail
    m = detail.casing(course=course, length=length, joint=joint, disp=disp)
    _assign(objects, m)
    if near:
        for n in objects:
            detail.refine_near(_obj(n), tuple(near), spacing)
    return m


@register("egypt_ok.ramp_surface", doc="Tafla hauling surface (detail.ramp_surface): sleeper impressions, runner ruts, "
          "wet patches, traffic-darkened lane, rubble edges; assigned to `objects`.",
          params={"objects": P("list", []), "axis": P("str", "Y", choices=("X", "Y")), "center": P("float", 0.0),
                  "half_width": P("float", 9.0), "lane": P("float", 2.4), "tracks": P("list", [0.0]), "sleeper_pitch": P("float", 1.7),
                  "wet": P("float", 0.35, range=(0, 1))},
          cost="cpu-build", licence=LIC, example={"objects": ["ramp"], "half_width": 9.0})
def ramp_surface(ctx, objects, axis, center, half_width, lane, tracks, sleeper_pitch, wet):
    from worldkit.kits.egypt_ok import detail
    m = detail.ramp_surface(axis=axis, center=center, half_width=half_width, lane=lane, tracks=tuple(tracks),
                            sleeper_pitch=sleeper_pitch, wet=wet)
    _assign(objects, m)
    return m


@register("egypt_ok.ramp_traffic", doc="Sledges with crews spread along a path (detail.ramp_traffic), optionally "
          "advancing over the shot; crews come from the kit's agents hook.",
          params={"name": P("str", "traffic"), "path": P("list"), "n": P("int", 6, range=(1, 200)), "seed": P("int", 0),
                  "crew_n": P("int", 6, range=(0, 40)), "travel": P("float", 0.0, doc="m over the shot")},
          cost="cpu-build", licence=LIC, example={"path": [[0, 300, 0], [0, 40, 60]], "n": 6, "travel": 20})
def ramp_traffic(ctx, name, path, n, seed, crew_n, travel):
    from worldkit.kits.egypt_ok import detail
    frames = (round(ctx.span[0] * ctx.fps), round(ctx.span[1] * ctx.fps) - 1) if travel else None
    return detail.ramp_traffic(name, path, n=n, seed=seed, crew_n=crew_n, frames=frames, travel=travel,
                               crew=None if crew_n else False)


@register("egypt_ok.quarry_face", doc="Cut limestone (detail.quarry_face / quarry_overlay): pick marks in alternating "
          "courses, channel cuts, tone bands and marl seams, spalls. `overlay`: add the detail to these materials "
          "(e.g. a terrain blend) instead; `objects`: assign the standalone material.",
          params={"objects": P("list", []), "overlay": P("list", []), "course": P("float", 0.9),
                  "channel": P("float", 1.6), "disp": P("float", 0.02)},
          cost="cpu-build", licence=LIC, example={"overlay": ["quarry_blend"]})
def quarry_face(ctx, objects, overlay, course, channel, disp):
    import bpy
    from worldkit.kits.egypt_ok import detail
    for nm in overlay:
        m = bpy.data.materials.get(nm)
        if m is not None:
            detail.quarry_overlay(m, course=course, channel=channel, disp=disp)
    m = detail.quarry_face(course=course, channel=channel, disp=disp)
    _assign(objects, m)
    return m


@register("egypt_ok.cut_face", kind="builder", doc="A dense quarry wall panel near the camera (detail.cut_face), "
          "stepped back course by course with a ragged lip; the quarry_face material displaces it.",
          params={"name": P("str", "cut_face"), "a": P("vec2"), "b": P("vec2"), "z0": P("float"), "z1": P("float"),
                  "spacing": P("float", 0.03, range=(0.01, 0.2)), "steps": P("int", 3), "seed": P("int", 0)},
          cost="cpu-build", licence=LIC, example={"a": [-15, 9.6], "b": [15, 9.6], "z0": -12, "z1": -8})
def cut_face(ctx, name, a, b, z0, z1, spacing, steps, seed):
    from worldkit.kits.egypt_ok import detail
    return detail.cut_face(name, tuple(a), tuple(b), z0, z1, spacing=spacing, steps=steps, seed=seed)


@register("egypt_ok.debris", doc="Limestone chips and spalls (detail.debris), clumped where masons worked; one "
          "instancer. z: ground height (flat ground; for terrain use the Python API's z_at).",
          params={"name": P("str", "debris"), "area": P("area"), "n": P("int", 600, range=(1, 200000)), "seed": P("int", 0),
                  "z": P("float", 0.0), "clumps": P("float", 0.6, range=(0, 1))},
          cost="cpu-build", licence=LIC, example={"area": [-14, 14, -7, 7], "n": 800, "z": -12})
def debris(ctx, name, area, n, seed, z, clumps):
    from worldkit.kits.egypt_ok import detail
    return detail.debris(name, tuple(area), n=n, seed=seed, z=z, clumps=clumps)
