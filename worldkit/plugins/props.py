"""Designed prop plug-ins: procedural builders any video lists in its ASSETS (reviewed alone on the asset sheet,
saved as library units) or calls from its scenes."""
from ..registry import P, register

LIC = "procedural (worldkit)"


@register("props.vessel", doc="A turned, painted vessel (worldkit.vessels): an amphora, krater, lekythos, hydria, jar "
          "or goblet (or any profile), real wall thickness, swept handles, hand-painted glaze bands (meander, "
          "zigzag, wave, dots, rays, tongues, lattice, checker, lines, solid) with wear; stands on z = 0.",
          params={"name": P("str", "vessel"), "height": P("float", 0.6, range=(0.05, 3.0), doc="m"),
                  "shape": P("any", "neck_amphora", doc="a vessels.SHAPES name or [(radius, z)] fractions"),
                  "bands": P("list", [], doc='[{"z": [z0, z1], "pattern": ..., "n"/"repeat"/"width"/"size"}]'),
                  "handles": P("any", None, doc="None: the shape's own; [] none; or specs (vessels.HANDLES' form)"),
                  "clay": P("color", [0.62, 0.33, 0.17]), "glaze": P("color", [0.03, 0.025, 0.02]),
                  "seed": P("int", 0)},
          cost="cpu-build", licence=LIC,
          example={"height": 0.7, "shape": "neck_amphora",
                   "bands": [{"z": [0.4, 0.52], "pattern": "meander"}, {"z": [0.08, 0.16], "pattern": "rays"}]})
def vessel(ctx, name, height, shape, bands, handles, clay, glaze, seed):
    from worldkit import vessels
    return vessels.vessel(name, height=height, shape=shape, bands=[dict(b, z=tuple(b["z"])) for b in bands],
                          handles=handles, clay=tuple(clay[:3]), glaze=tuple(glaze[:3]), seed=seed)
