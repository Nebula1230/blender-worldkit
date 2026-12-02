"""Ancient Egypt, Old Kingdom (c. 2600-2200 BCE): a kit of detailed, historically checked building blocks for
any scene set at a 4th-dynasty work site, river or town. Everything is procedural geometry with Poly Haven
CC0 scans for textures; real models (museum scans, Poly Haven props) are added when they load.

    from worldkit.kits import egypt_ok as EK
    EK.configure(pbr=my_texture_material)          # optional: see CONFIG below
    EK.block_obj("cargo", -0.7, 0.7, -0.5, 0.5, 0, 0.9, EK.M_tura())
    EK.sledge("s1", (0, 0, 0), facing=0.3, block_mat=EK.M_tura())
    EK.block_piles(20, (-40, 40, 20, 60), seed=1)
    col, K = EK.props()
    EK.scatter_place("camp", col, EK.camp_points((-30, 30, -30, 30), 80, rnd) + EK.features(area, rnd, shelters=3))
    root = EK.boat("cargo1", (0, 0, 0), heading=0.0, L=20.0)
    EK.bring_to_life(root, moving=True, frame_start=1, frame_end=240)
    EK.town(0, 0, rows=4, cols=5, seed=1, smoke=my_smoke); EK.scatter_town_props("townprops")
    EK.courses_object("Pyramid", [(z, h), ...], backing_mat, half=115.0, full_h=146.6, partial=True)

Modules
  materials  Giza core / Tura / weathered limestone (per-instance tone and texture window), masons' marks in
             red ochre (marked), polished casing with joints, bark, worked wood, reed, tafla, gypsum, mud
             brick, plaster, roof mud, reed mats, hull planks, sewn linen, fired clay
  stone      dressed blocks with chipped corners (_block_bm), loose-block sets, block_obj, block_piles,
             pyramid courses as rings of individual blocks (core_set, courses_object, course_heights)
  proplib    the prop library (props), camp clutter and features, scatter_place (cells, FOOTPRINTS kept clear)
  hauling    hauling sledge with lashed crossbars and the block roped down
  boats      Old Kingdom cargo boat: hull, bipod mast, rig, breathing sail, rowers and oars, steering oars
  settlement workers' town: houses (yards, roof stairs, clutter), bakeries, jars, galleries (used roofs, hatches)
  masonry    harbour quay (courses, waterline, coping, paving, stairs), long battered walls, mastaba tombs
  marks      painted crew marks as decal strokes (see marks.py)
  costume    workers' linen kilts, headcloths and skin (see costume.py)

Shared state (alias it, never rebind it): VSETS (instance collections, "props" and "props_kinds"),
FOOTPRINTS (keep-out rectangles for scatter_place), TOWN_PROPS (points house() collects), ROW_STATS.

CONFIG hooks (configure(**kw)):
  pbr(name, tex, tile, tint=, tint_mix=, bright=, rough_add=) -> material. Default pbr_default: Poly Haven maps,
      box-projected, with a "shade" attribute node (tone/texture window) the stone materials rely on.
  polyhaven_dir, tex_res: where pbr_default looks first (<dir>/<tex>/<tex>_<map>_<res>.jpg), else the
      worldkit.polyhaven cache (downloaded once, CC0).
  sketchfab_props / gen3d_props: [(kind, id, kwargs)] real models added to props() (defaults in proplib.py;
      licences are enforced by worldkit.assets / worldkit.gen3d).
  agents() -> module with LIB {kind: [collections]} and person(kind, loc, facing, seed=, parent=): animated
      rowers and idle deck crew. person(kind, loc, facing, seed) -> object: posed stand-ins otherwise.
  boat_base(name, loc, heading, L=, cargo=, crew=, sail=False, seed=, white=) -> root empty with
      <name>_hull / <name>_deck children: replaces boats.hull.

Determinism: every builder is seeded (per call, or by name for libraries), so a scene built twice is the same.
"""
import importlib

_EXPORTS = {
    "_base": ("CONFIG", "VSETS", "FOOTPRINTS", "configure", "pbr", "pbr_default", "mat_basic", "rope", "add_box", "mesh_obj", "link"),
    "materials": ("M_core", "M_tura", "M_ruin", "M_bark", "M_wood", "M_reed", "M_tafla", "M_gypsum", "M_mudbrick", "M_jar",
                  "desaturate", "marked", "casing_material", "planks", "rough_wood", "mudbrick", "plaster", "roof_mud",
                  "reed_mat", "linen", "jar_clay"),
    "stone": ("block_obj", "block_piles", "small_set", "core_set", "courses_object", "course_heights"),
    "proplib": ("props", "camp_points", "features", "scatter_place", "instancer", "CAMP", "SKETCHFAB_PROPS", "GEN3D_PROPS"),
    "hauling": ("sledge",),
    "boats": ("boat", "hull", "bring_to_life", "ROW_STATS"),
    "settlement": ("town", "house", "house_shell", "bakery", "jar", "galleries", "scatter_town_props", "TOWN_PROPS"),
    "masonry": ("quay", "quay_layout", "battered_wall", "wall_segments", "mastabas", "mastaba_courses", "M_quay",
                "M_wall", "M_mastaba"),
}
_WHERE = {name: mod for mod, names in _EXPORTS.items() for name in names}


def __getattr__(name):                     # lazy: importing the package (e.g. for marks) needs no scene
    mod = _WHERE.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)


def __dir__():
    return sorted(list(globals()) + list(_WHERE))
