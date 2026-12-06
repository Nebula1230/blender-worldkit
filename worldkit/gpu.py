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


class Utilization:
    """Sample the first NVIDIA GPU's utilisation (%) and memory (MiB) every `every_ms` while a block runs, outside
    Blender (job.py around a render phase): `with gpu.Utilization() as u: ...` then u.summary is {"mean", "busy"
    (share of samples over 50 %), "peak", "mem_peak_mib", "samples"} or {} without nvidia-smi. It measures what a
    run's GPU really did instead of guessing from its timings (the review runs: ~20 s busy in ~3 min, 2026-12-06)."""

    def __init__(self, every_ms=500, path=None):
        self.every_ms, self.path, self.proc, self.summary = every_ms, path, None, {}

    def __enter__(self):
        import tempfile
        exe = shutil.which("nvidia-smi")
        if exe:
            self.path = self.path or tempfile.mktemp(prefix="wk_gpu_", suffix=".csv")
            self._fh = open(self.path, "w")
            try:
                self.proc = subprocess.Popen([exe, "--query-gpu=utilization.gpu,memory.used",
                                              "--format=csv,noheader,nounits", "-i", "0", f"-lms={int(self.every_ms)}"],
                                             stdout=self._fh, stderr=subprocess.DEVNULL)
            except OSError:
                self.proc = None
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self._fh.close()
            self.summary = summarize_utilization(open(self.path).read().splitlines())
        return False


def summarize_utilization(lines):
    """{"mean", "busy", "peak", "mem_peak_mib", "samples"} of nvidia-smi "util, mem" CSV lines ({} if none)."""
    util, mem = [], []
    for line in lines:
        parts = [x.strip() for x in line.split(",")]
        try:
            util.append(float(parts[0]))
            mem.append(float(parts[1]) if len(parts) > 1 else 0.0)
        except (ValueError, IndexError):
            continue
    if not util:
        return {}
    return {"mean": round(sum(util) / len(util), 1), "busy": round(sum(u > 50 for u in util) / len(util), 3),
            "peak": max(util), "mem_peak_mib": max(mem), "samples": len(util)}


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


def use_gpu(scene=None):
    """require_gpu() and put the scene itself on it: Cycles reads `scene.cycles.device`, not only the preferences
    (the asset review sheet enabled OptiX in the preferences, kept the scene on "CPU" and rendered every view on
    the rented machine's CPU, 2026-12-06). Denoiser and compositor on the GPU too. Returns require_gpu()'s info."""
    import bpy
    sc = scene or bpy.context.scene
    info = require_gpu()
    sc.cycles.device = "GPU" if info else "CPU"
    if info:
        if hasattr(sc.cycles, "denoising_use_gpu"):
            sc.cycles.denoising_use_gpu = True
        if hasattr(sc.render, "compositor_device"):
            sc.render.compositor_device = "GPU"
    return info


def assert_on_gpu(scene=None):
    """Raise unless the scene renders on the GPU (or the CPU on purpose: WORLDKIT_ALLOW_CPU=1). Call it before a
    render loop."""
    import bpy
    sc = scene or bpy.context.scene
    if sc.render.engine == "CYCLES" and sc.cycles.device != "GPU" and not cpu_allowed():
        raise RuntimeError("worldkit: about to render on the CPU (scene.cycles.device is not GPU): call "
                           "gpu.use_gpu(scene) first, or set WORLDKIT_ALLOW_CPU=1 on purpose")


# ---------------------------------------------------------------- keep the GPU fed
def _static_group(src):
    """Geometry nodes: Instance on Points(points, src as an instance, rot, scl)."""
    import bpy
    name = "static_" + src.name
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng["wk_static_instancer"] = True                     # fixed points + one source: never changes over time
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


# modifiers that change a mesh over time by themselves, and those that follow another object (deforming only when
# that object moves or deforms); everything else (bevel, solidify, array, weld, ...) is static on a static input
TIME_MODIFIERS = {"CLOTH", "SOFT_BODY", "OCEAN", "WAVE", "DYNAMIC_PAINT", "FLUID", "EXPLODE", "PARTICLE_SYSTEM",
                  "MESH_CACHE", "MESH_SEQUENCE_CACHE", "COLLISION"}
LINKED_MODIFIERS = {"ARMATURE": "object", "HOOK": "object", "LATTICE": "object", "CURVE": "object",
                    "MESH_DEFORM": "object", "SURFACE_DEFORM": "target", "SHRINKWRAP": "target", "CAST": "object",
                    "SIMPLE_DEFORM": "origin", "WARP": "object_from", "DISPLACE": "texture_coords_object",
                    "UV_WARP": "object_from", "VERTEX_WEIGHT_PROXIMITY": "target", "DATA_TRANSFER": "object"}
# geometry-node inputs that make a tree's output change with time or the camera
TIME_NODES = {"GeometryNodeInputSceneTime", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput",
              "GeometryNodeInputActiveCamera", "GeometryNodeObjectInfo", "GeometryNodeSelfObject",
              "GeometryNodeCollectionInfo", "GeometryNodeBake"}


def _tree_is_timed(ng, seen=None):
    seen = seen if seen is not None else set()
    if ng is None or ng.name in seen:
        return False
    seen.add(ng.name)
    if ng.get("wk_static_instancer"):                       # our fixed instancer (freeze_for_gpu): static by design
        return False
    for n in ng.nodes:
        if n.bl_idname in ("GeometryNodeObjectInfo", "GeometryNodeCollectionInfo"):
            key = "Object" if n.bl_idname == "GeometryNodeObjectInfo" else "Collection"
            sock = n.inputs.get(key)
            ref = sock.default_value if sock is not None and not sock.is_linked else None
            if ref is None:                                  # set from the modifier or a link: unknown
                return True
            obs = [ref] if key == "Object" else list(ref.all_objects)
            if any(moves(o) for o in obs):
                return True
            continue
        if n.bl_idname in TIME_NODES:
            return True
        if getattr(n, "node_tree", None) is not None and _tree_is_timed(n.node_tree, seen):
            return True
    return False


def _animated(idb, prefixes=None):
    ad = getattr(idb, "animation_data", None)
    if ad is None:
        return False
    if ad.drivers:
        return True
    act = ad.action
    if act is None:
        return bool(ad.nla_tracks)
    paths = [fc.data_path for fc in act.fcurves]
    return any(p.startswith(prefixes) for p in paths) if prefixes else bool(paths)


def moves(ob, seen=None):
    """Does this object move or deform during the shot (transform keys, a parent or constraint target that moves,
    or deformation)? Conservative: unknown -> True."""
    seen = seen if seen is not None else set()
    if ob is None or ob.name in seen:
        return False
    seen.add(ob.name)
    if _animated(ob) or ob.constraints:
        return True
    return moves(ob.parent, seen) or deforms_over_time(ob, seen)


def deforms_over_time(ob, seen=None):
    """Does this object's geometry change during the shot? Armature/hook/lattice... deformers whose driver moves,
    time-dependent modifiers (cloth, wave, caches), animated shape keys, animated or driven modifier/data settings,
    geometry nodes reading time, the camera or other objects. Conservative: unknown -> True."""
    seen = seen if seen is not None else set()
    if ob.type not in ("MESH", "CURVE", "CURVES", "SURFACE", "FONT", "POINTCLOUD", "META"):
        return False
    if ob.type == "META":
        return True
    data = ob.data
    sk = getattr(data, "shape_keys", None)
    if sk is not None and _animated(sk):
        return True
    if data is not None and _animated(data):
        return True
    if _animated(ob, ("modifiers", "data")):
        return True
    for m in getattr(ob, "modifiers", []):
        if not (m.show_render):
            continue
        if m.type in TIME_MODIFIERS:
            return True
        if m.type in LINKED_MODIFIERS:
            tgt = getattr(m, LINKED_MODIFIERS[m.type], None)
            if m.type == "ARMATURE" and tgt is not None:
                return True                                  # a rig: its pose is keyed or driven (agents, heroes)
            if tgt is not None and tgt.name not in seen and moves(tgt, set(seen)):
                return True
            if m.type == "DISPLACE" and getattr(m, "texture", None) is not None and _animated(m.texture):
                return True
        if m.type == "NODES" and _tree_is_timed(m.node_group):
            return True
    return False


def static_deform_off(scene, objects=None):
    """Cycles motion blur samples every object with deformation blur on (the default) at the shutter's open and
    close times and rebuilds its BVH every frame, static or not: on the pyramid's shot E, 2,925 geometries a frame,
    half of them static houses, terrain tiles and frozen scatter. Turn deformation blur off where the geometry
    cannot change (transform blur stays). Returns (turned off, kept)."""
    import bpy
    off = kept = 0
    for ob in (objects if objects is not None else bpy.data.objects):
        cy = getattr(ob, "cycles", None)
        if cy is None or not hasattr(cy, "use_deform_motion"):
            continue
        if deforms_over_time(ob):
            kept += 1
        elif cy.use_deform_motion:
            cy.use_deform_motion = False
            off += 1
    return off, kept


def freeze_for_gpu(scene, max_adaptive_extent=400.0):
    """Remove the per-frame CPU work that leaves the GPU idle between frames (measured on the pyramid
    preview, Tesla T4: the GPU sampled ~3 s of a 12-22 s frame).

    1. Camera-culled scatter (OpenScatter) re-evaluates whenever the camera moves, and Cycles then
       re-syncs every instance (4-6 s a frame). Each layer becomes fixed instances, culling off.
    2. Adaptive subdivision re-dices a mesh for the camera every frame (6-7 s for a 3 x 5 km terrain).
       It stays on small close-up patches only; large meshes keep their displacement as bump.
    3. With Cycles motion blur, deformation blur stays only on objects whose geometry can change
       (static_deform_off): the rest were re-sampled and their BVH rebuilt every frame.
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
    n_def = n_keep = 0
    if scene.render.use_motion_blur:                     # 3. deformation blur only where geometry can change
        n_def, n_keep = static_deform_off(scene)
    print(f"FREEZE scatter: {len(layers)} layer(s) -> {n_inst} fixed instances; adaptive subdivision off on {n_sub} "
          f"large mesh(es); deformation blur off on {n_def} static object(s) ({n_keep} deforming)", flush=True)
