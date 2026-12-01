"""GPU guard rails for Cycles renders (inside Blender).

    from worldkit import gpu
    info = gpu.require_gpu()      # {"backend": "OPTIX", "devices": [...], "nvidia": {...}} or raises

The old behaviour (enable_gpu() returning None and Cycles quietly rendering on the CPU) cost a
whole run once; a gpu_* preset now stops with a clear message instead. Set WORLDKIT_ALLOW_CPU=1
to run a GPU scene on a laptop CPU on purpose (tests, previews).

Telemetry, job tuning and parallel rendering live in scripts/render_scene.sh, outside Blender.
"""
import json
import os
import shutil
import subprocess


def nvidia_info():
    """Name, total memory (MiB) and driver of the first NVIDIA GPU, or {} without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    name, mem, drv = [x.strip() for x in out[0].split(",")[:3]]
    return {"name": name, "memory_mib": int(float(mem)), "driver": drv}


def cpu_allowed():
    return os.environ.get("WORLDKIT_ALLOW_CPU") == "1"


def require_gpu():
    """Enable the best Cycles GPU backend; raise if there is none (unless WORLDKIT_ALLOW_CPU=1).

    Returns the info dict, or None when running on the CPU on purpose. Prints one
    machine-readable line `GPU {...}` that scripts/render_scene.sh copies into REPORT.md.
    """
    from . import finish
    found = finish.enable_gpu()
    if found is None:
        if cpu_allowed():
            print("GPU", json.dumps({"backend": None, "note": "CPU on purpose (WORLDKIT_ALLOW_CPU=1)"}), flush=True)
            return None
        raise RuntimeError(
            "worldkit: no Cycles GPU device found (OPTIX/CUDA/HIP/ONEAPI/METAL). Check `nvidia-smi`, "
            "the container's NVIDIA_DRIVER_CAPABILITIES, and Blender's GPU support; "
            "set WORLDKIT_ALLOW_CPU=1 to render on the CPU on purpose.")
    info = {"backend": found[0], "devices": found[1], "nvidia": nvidia_info()}
    print("GPU", json.dumps(info), flush=True)
    return info


# ---------------------------------------------------------------- keep the GPU fed
def _static_group(src):
    """Geometry nodes: Instance on Points(points, src as an instance, rot, scl)."""
    import bpy
    name = "static_" + src.name
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    L.new(gi.outputs[0], m2p.inputs["Mesh"])
    oi = N.new("GeometryNodeObjectInfo")
    oi.transform_space = "ORIGINAL"
    oi.inputs["Object"].default_value = src
    oi.inputs["As Instance"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    L.new(m2p.outputs["Points"], iop.inputs["Points"])
    L.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    for attr, sock, conv in (("rot", "Rotation", True), ("scl", "Scale", False)):
        na = N.new("GeometryNodeInputNamedAttribute")
        na.data_type = "FLOAT_VECTOR"
        na.inputs["Name"].default_value = attr
        if conv:
            e2r = N.new("FunctionNodeEulerToRotation")
            L.new(na.outputs["Attribute"], e2r.inputs["Euler"])
            L.new(e2r.outputs["Rotation"], iop.inputs[sock])
        else:
            L.new(na.outputs["Attribute"], iop.inputs[sock])
    L.new(iop.outputs["Instances"], go.inputs[0])
    return ng


def freeze_for_gpu(scene, max_adaptive_extent=400.0):
    """Remove the per-frame CPU work that leaves the GPU idle between frames (measured on the pyramid
    preview, Tesla T4: the GPU sampled ~3 s of a 12-22 s frame).

    1. Camera-culled scatter (OpenScatter) re-evaluates whenever the camera moves, and Cycles then
       re-syncs every instance (4-6 s a frame). Each layer becomes fixed instances, culling off.
    2. Adaptive subdivision re-dices a mesh for the camera every frame (6-7 s for a 3 x 5 km terrain).
       It stays on small close-up patches only; large meshes keep their displacement as bump.
    Set WORLDKIT_FREEZE=0 to skip.
    """
    import bpy
    from mathutils import Matrix  # noqa: F401
    from . import scatter as scat
    layers = []
    for ob in list(scene.objects):
        mod = next((m for m in ob.modifiers if m.type == "NODES" and m.name == "OpenScatter" and m.node_group), None)
        if mod is None:
            continue
        key = scat.socket_ids(mod.node_group).get("Optimization/Enable Camera Culling")
        if key and key in mod.keys():
            mod[key] = False
        ob.update_tag()
        layers.append(ob)
    n_inst = 0
    if layers:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        names = {o.name for o in layers}
        by = {}
        for inst in dg.object_instances:
            if inst.is_instance and inst.parent is not None and inst.parent.original.name in names:
                by.setdefault((inst.parent.original.name, inst.object.original.name), []).append(inst.matrix_world.copy())
        for (lname, sname), mats in by.items():
            src = bpy.data.objects[sname]
            me = bpy.data.meshes.new(f"{lname}_static")
            me.vertices.add(len(mats))
            co, rot, scl = [], [], []
            for M in mats:
                loc, q, s = M.decompose()
                e = q.to_euler("XYZ")
                co += [loc.x, loc.y, loc.z]
                rot += [e.x, e.y, e.z]
                scl += [s.x, s.y, s.z]
            me.vertices.foreach_set("co", co)
            me.attributes.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rot)
            me.attributes.new("scl", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", scl)
            me.update()
            o = bpy.data.objects.new(f"{lname}_static_{sname}", me)
            scene.collection.objects.link(o)
            o.modifiers.new("instances", "NODES").node_group = _static_group(src)
            n_inst += len(mats)
        for ob in layers:
            bpy.data.objects.remove(ob, do_unlink=True)
    n_sub = 0
    for ob in scene.objects:
        cy = getattr(ob, "cycles", None)
        if ob.type == "MESH" and cy is not None and getattr(cy, "use_adaptive_subdivision", False) \
                and max(ob.dimensions) > max_adaptive_extent:
            cy.use_adaptive_subdivision = False
            n_sub += 1
    print(f"FREEZE scatter: {len(layers)} layer(s) -> {n_inst} fixed instances; adaptive subdivision off on {n_sub} "
          f"large mesh(es)", flush=True)
