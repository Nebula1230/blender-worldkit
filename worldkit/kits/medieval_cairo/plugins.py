"""medieval_cairo plug-ins: the kit's public builders in the registry. Loaded by path
(registry.load_plugins(kits=["medieval_cairo"])), so nothing here needs Blender at import.

    kits: [medieval_cairo]
    steps:
      - use: medieval_cairo.wall
        id: wall
        length: 12
        arch: {at: 0.25, width: 2.2, height: 3.4}
    heroes: {block: {from: "@wall.hero", mark: {strokes: decal.sample_mark}}}     # its reused casing block
"""
from worldkit.registry import P, register

LIC = "procedural + CC0 (Poly Haven textures)"


@register("medieval_cairo.configure", kind="setup", doc="Kit options: texture resolution (`kits: {medieval_cairo: {res: 1k}}`).",
          params={"res": P("str", None, choices=("1k", "2k", "4k"))}, cost="free", licence=LIC, example={"res": "2k"})
def configure(ctx, res):
    from worldkit.kits import medieval_cairo as MC
    if res is not None:
        MC.configure(res=res)
    return MC.CONFIG


@register("medieval_cairo.wall", doc="A Mamluk-era masonry wall of rough limestone courses with reused white casing "
          "blocks (spolia), lime mortar, an optional pointed-arch doorway, and one reused casing block set in as a "
          "hero piece. Result: {root, hero} (@wall.hero is the casing block, front face -Y, origin bottom centre).",
          params={"name": P("str", "street_wall"), "length": P("float", 12.0, range=(1, 200)),
                  "height": P("float", 6.0, range=(0.5, 40)), "origin": P("vec3", [0.0, 0.0, 0.0]),
                  "facing": P("float", 0.0, doc="radians about Z"), "seed": P("int", 1),
                  "spolia": P("float", 0.10, range=(0, 1), doc="share of reused casing blocks"),
                  "hero_at": P("vec2", [0.5, 0.4], doc="(u, v) on the wall face, 0..1"),
                  "hero_size": P("vec2", [1.3, 0.85], doc="(length, height) of the hero block"),
                  "arch": P("dict", None, doc="{at, width, height}: a pointed-arch doorway"),
                  "thickness": P("float", 0.9, range=(0.1, 5)),
                  "hero_clear": P("float", 1.4, range=(0.0, 10), doc="m kept free of other spolia around the hero")},
          cost="cpu-build,network", licence=LIC,
          example={"length": 12, "height": 6, "arch": {"at": 0.25, "width": 2.2, "height": 3.4}})
def wall(ctx, name, length, height, origin, facing, seed, spolia, hero_at, hero_size, arch, thickness, hero_clear=1.4):
    from worldkit.kits import medieval_cairo as MC
    root, hero = MC.wall(name, length=length, height=height, origin=tuple(origin), facing=facing, seed=seed,
                         spolia=spolia, hero_at=tuple(hero_at), hero_size=tuple(hero_size), arch=arch, thickness=thickness,
                         hero_clear=hero_clear)
    return {"root": root, "hero": hero}
