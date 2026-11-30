"""Script-driven scattering with OpenScatter's geometry-nodes engine (GPL-3, v1.0.6 for 4.5).

OpenScatter's UI operators are generated (sna.*_hash) and need the 3D View, so instead this
appends its `GN_ScatterSystem` node group and drives the inputs by "Panel/Name" keys
(several sockets share a name, e.g. three "Seed" inputs, so the panel prefix is needed).

    from worldkit import scatter
    scatter.layer("rubble", surface=ground, instances=rocks_collection, density=40,
                  scale=(0.3, 1.2), min_distance=0.2, slope_max=0.6, seed=3)

Every option of the node group is reachable through **raw, e.g.
    raw={"Noise Mask/Enable Noise Mask": True, "Noise Mask/Scale": 0.3,
         "Dynamics/Enable Wind": True, "Dynamics/Strength": 0.4}
"""
import importlib
import os

import addon_utils
import bpy

from . import config

GROUP = "GN_ScatterSystem"


def _blend():
    """OpenScatterGN_01.blend inside the installed OpenScatter extension."""
    mod_name = config.ext_module("openscatter")
    addon_utils.enable(mod_name, default_set=True)
    mod = importlib.import_module(mod_name)
    return os.path.join(os.path.dirname(mod.__file__), "assets", "OpenScatterGN_01.blend")


def _group():
    ng = bpy.data.node_groups.get(GROUP)
    if ng is None:
        with bpy.data.libraries.load(_blend(), link=False) as (src, dst):
            dst.node_groups = [GROUP]
        ng = bpy.data.node_groups[GROUP]
    return ng


def socket_ids(ng=None):
    """{"Panel/Name": identifier}; the first socket wins when a key repeats."""
    ng = ng or _group()
    ids, panel = {}, ""
    for item in ng.interface.items_tree:
        if item.item_type == "PANEL":
            panel = item.name
        elif item.in_out == "INPUT":
            ids.setdefault(f"{panel}/{item.name}", item.identifier)
    return ids


def layer(name, surface, instances, density=10.0, min_distance=0.0, seed=0,
          scale=(1.0, 1.0), random_rotation=(0.0, 0.0, 1.0), align_to_surface=False,
          slope_max=None, height_max=None, avoid=None, avoid_distance=1.0,
          cull_distance=None, collection=None, raw=None):
    """Create one scatter layer object on `surface`.

    instances: an Object or a Collection (each child object is an instance variant).
    density: points per m². min_distance: Poisson spacing in m. scale: (min, max) uniform.
    random_rotation: per-axis random rotation amount (0..1 of a full turn).
    slope_max: 0..1 slope mask threshold (lower = flatter only). height_max: elevation mask.
    avoid: an Object kept clear of instances within avoid_distance (paths, buildings).
    cull_distance: keep only instances inside the scene camera's view and closer than this
    (metres). Instances outside the frame are dropped either way once set. Render cost is
    instances x polygons: pair this with polyhaven.model_collection(max_polys=...).
    """
    ng = _group()
    ids = socket_ids(ng)
    mesh = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(ob)
    mod = ob.modifiers.new("OpenScatter", "NODES")
    mod.node_group = ng

    v = {
        # The group samples "Emitter"; "Surface Object" is only read when "Use Custom
        # Surface" is on (that's how OpenScatter's own add-system operator wires it).
        "Surface Sample/Emitter": surface,
        "Surface Sample/Surface Object": surface,
        "Scattering/Density": float(density),
        "Scattering/Minimum Distance": float(min_distance),
        "Scattering/Seed": int(seed),
        "Scale/Randomize Scale": scale[0] != scale[1],
        "Scale/Uniform Min Scale": float(scale[0]),
        "Scale/Uniform Max Scale": float(scale[1]),
        "Scale/Seed": int(seed) + 1,
        "Rotation/Randomize Rotation": any(random_rotation),
        "Rotation/Random Rotation Amount": tuple(random_rotation),
        "Rotation/Seed": int(seed) + 2,
        "Rotation/Align Rotation to Surface": bool(align_to_surface),
    }
    if scale[0] == scale[1]:
        v.update({"Scale/Scale Uniform": True, "Scale/Uniform Scale": float(scale[0])})
    if isinstance(instances, bpy.types.Collection):
        v.update({"Instances/Use Collection": True, "Instances/Instance Collection": instances})
    else:
        v["Instances/Instance Object"] = instances
    if slope_max is not None:
        v.update({"Slope Mask/Enable Slope Mask": True, "Slope Mask/Slope": float(slope_max)})
    if height_max is not None:
        v.update({"Elevation Mask/Enable Height Mask": True, "Elevation Mask/Height": float(height_max)})
    if avoid is not None:
        v.update({"Geometry Proximity/Enable Geometry Proximity": True,
                  "Geometry Proximity/Geometry": avoid,
                  "Geometry Proximity/Distance": float(avoid_distance)})
    if cull_distance is not None:
        v.update({"Optimization/Enable Camera Culling": True,
                  "Optimization/Clip End": float(cull_distance)})
    v.update(raw or {})

    for key, val in v.items():
        sid = ids.get(key, key)  # raw "Socket_N" identifiers pass through
        if sid not in mod.keys() and not key.startswith("Socket_") and key not in ids:
            raise KeyError(f"OpenScatter has no input {key!r}")
        mod[sid] = val
    # Display all instances in viewport renders too (the group defaults to a 10% preview).
    if "Optimization/Decrease Density in Viewport" in ids:
        mod[ids["Optimization/Decrease Density in Viewport"]] = False
    ob.update_tag()
    return ob
