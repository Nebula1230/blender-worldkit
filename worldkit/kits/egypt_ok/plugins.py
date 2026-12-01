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
          "white Tura casing, Giza core or weathered ruin stone, optionally with masons' marks in red ochre.",
          params={"material": P("str", "tura", choices=MATS), "marked": P("bool", False), "name": P("str", "block")},
          cost="cpu-build", licence=LIC, example={"material": "core", "marked": True})
def block(ctx, size, material="tura", marked=False, name="block"):
    from worldkit.kits import egypt_ok as EK
    L, D, H = size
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


@register("egypt_ok.pyramid", doc="A stepped pyramid of real block courses around a backing core (stone.courses_object), "
          "complete, under construction (height < full height, partial top) or ruined.",
          params={"name": P("str", "pyramid"), "half": P("float", 115.0, doc="base half-width (m)"),
                  "full_h": P("float", 146.6, doc="apex height (m)"), "height": P("float", None, doc="built so far (m)"),
                  "center": P("vec2", [0.0, 0.0]), "material": P("str", "core", choices=MATS), "partial": P("bool", False),
                  "ruin": P("bool", False), "seed": P("int", 0)},
          cost="cpu-heavy", licence=LIC, example={"height": 60, "partial": True})
def pyramid(ctx, name, half, full_h, height, center, material, partial, ruin, seed):
    from worldkit.kits import egypt_ok as EK
    hs = EK.course_heights(height or full_h, ctx.rng(seed))
    z, courses = 0.0, []
    for h in hs:
        courses.append((z, h))
        z += h
    return EK.courses_object(name, courses, _mat(material), half, full_h, cx=center[0], cy=center[1], partial=partial,
                             ruin=ruin, seed=seed)


@register("egypt_ok.crew_mark", kind="strokes", doc="A work gang's painted mark (stylised hieratic gang name, Khufu's "
          "cartouche, levelling line): illustrative, label it as such.", params={}, cost="free", licence="procedural",
          example={})
def crew_mark(ctx):
    from worldkit.kits.egypt_ok import marks
    return marks.crew_mark()
