"""Control passes for the AI realism pass (post/realism.py): depth, camera-space normals, line art, a people
mask and optional Cryptomatte, written by File Output nodes next to the beauty frames while the shot renders.

    from worldkit import passes
    passes.enable(scene)                          # after the compositor is set (look / atmosphere / streak)
    # renders write <OUT>/passes/{depth,normal,lineart,people}/f_####.png (same numbers as OUT/frames/f_####.png)
    passes.write(out_dir, scene)                  # OUT/passes/passes.json: the depth range and what was enabled
    passes.reapply(scene)                         # after anything that clears the compositor (finish.look)

The nodes only branch off the Render Layers node into File Output nodes: the image chain (atmosphere haze,
camera.streak, bloom) and the Composite output are never relinked. Every node is tagged, so enable() is
idempotent and remove() takes them all out.

Depth: the Z pass (never the mist pass: worldkit.atmosphere owns the mist settings), as 16-bit PNG, near = white,
inverse depth by default (what monocular depth models and Wan VACE were trained on). The range is fixed for the
whole shot, measured by ray casts from the animated camera (track.camera_at, no frame_set) over sampled frames,
or from the scene bounds: a range that is too wide or that changes per frame makes video models invent stripes.
People: objects in the agent collections get an object index and an anti-aliased ID mask (instanced collections
included: the instanced objects carry the index). GPU cost: a few compositor nodes and three float passes
(~40 MB of film at 1080x1920); Cryptomatte adds a multilayer EXR per frame (~20 MB on disk), so it is off by default.
"""
import fnmatch
import json
import math
import os

import bpy
from mathutils import Vector

TAG = "worldkit_passes"
PEOPLE = ("AG_*", "characters", "Crowd*", "people*", "Agents*")    # worldkit.agents / characters / crowd defaults
PEOPLE_INDEX = 17
KINDS = ("depth", "normal", "lineart", "people", "crypto")


# ------------------------------------------------------------------ depth range
def _f_px(scene, cam):
    r, d = scene.render, cam.data
    w, h = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
    fit = d.sensor_fit if d.sensor_fit != "AUTO" else ("HORIZONTAL" if w >= h else "VERTICAL")
    return w, h, (d.sensor_height if fit == "VERTICAL" else d.sensor_width), (h if fit == "VERTICAL" else w)


def _sample_frames(scene, samples):
    f0, f1 = scene.frame_start, scene.frame_end
    n = max(1, min(samples, f1 - f0 + 1))
    return sorted({round(f0 + (f1 - f0) * i / max(1, n - 1)) for i in range(n)})


def _pct(vals, p):
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def depth_range(scene=None, cam=None, method="rays", samples=12, grid=(9, 16), pct=(2.0, 98.0), margin=(0.8, 1.25),
                log=print):
    """(near, far) in metres for the whole shot. method "rays": a grid of camera rays at `samples` frames
    (z-depth of the hits, percentiles `pct`); "bounds": the depth of the visible objects' bounding boxes; rays
    fall back to bounds when nothing is hit. Clamped to the camera clip range, far >= 1.5 x near."""
    from worldkit import track
    sc = scene or bpy.context.scene
    cam = cam or sc.camera
    if cam is None:
        raise RuntimeError("passes.depth_range: the scene has no camera")
    clip0, clip1 = cam.data.clip_start, cam.data.clip_end
    frames = _sample_frames(sc, samples)
    depths = []
    if method == "rays" and cam.data.type == "PERSP":
        dg = bpy.context.evaluated_depsgraph_get()
        w, h, sensor, span = _f_px(sc, cam)
        mx = max(w, h)
        for f in frames:
            m, lens = track.camera_at(cam, f)
            f_px = lens / sensor * span
            rot, eye, inv = m.to_3x3(), m.translation, m.inverted()
            for j in range(grid[1]):
                for i in range(grid[0]):
                    u, v = (i + 0.5) / grid[0], (j + 0.5) / grid[1]
                    dc = Vector((((u - 0.5) * w - cam.data.shift_x * mx) / f_px,
                                 ((0.5 - v) * h - cam.data.shift_y * mx) / f_px, -1.0))
                    hit, loc, *_ = sc.ray_cast(dg, eye, (rot @ dc).normalized(), distance=clip1)
                    if hit:
                        z = -(inv @ loc).z
                        if z > clip0:
                            depths.append(z)
    if not depths:
        if method == "rays":
            log("[passes] depth range: no ray hit, using the scene bounds")
        for f in frames:
            inv = track.camera_at(cam, f)[0].inverted()
            for ob in sc.objects:
                if ob.type != "MESH" or ob.hide_render:
                    continue
                zs = [-(inv @ (ob.matrix_world @ Vector(c))).z for c in ob.bound_box]
                if max(zs) > clip0:
                    depths += [max(clip0, min(zs)), max(zs)]
    if not depths:
        return clip0, min(clip1, 100.0)
    near = max(clip0, _pct(depths, pct[0]) * margin[0])
    far = min(clip1, max(_pct(depths, pct[1]) * margin[1], near * 1.5))
    log(f"[passes] depth range {near:.2f}-{far:.1f} m ({len(depths)} samples over {len(frames)} frames, {method})")
    return round(near, 3), round(far, 2)


# ------------------------------------------------------------------ people
def mark_people(scene, patterns=PEOPLE, index=PEOPLE_INDEX):
    """Give every object in the collections matching `patterns` (fnmatch, recursive) pass index `index`, plus the
    empties instancing them. Returns the number of objects marked."""
    cols = [c for c in bpy.data.collections if any(fnmatch.fnmatch(c.name, p) for p in patterns)]
    seen = set()

    def walk(c):
        if c.name in seen:
            return
        seen.add(c.name)
        for ch in c.children:
            walk(ch)

    for c in cols:
        walk(c)
    n = 0
    for c in (bpy.data.collections[nm] for nm in seen):
        for ob in c.objects:
            if ob.pass_index != index:
                ob.pass_index = index
            n += 1
    for ob in scene.objects:                    # instancers of people collections
        ic = getattr(ob, "instance_collection", None)
        if ob.instance_type == "COLLECTION" and ic is not None and ic.name in seen:
            ob.pass_index = index
            n += 1
    return n


# ------------------------------------------------------------------ compositor
def _new(nt, idname, **props):
    n = nt.nodes.new(idname)
    n[TAG] = True
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _math(nt, op, a=None, b=None, c=None, clamp=False):
    n = _new(nt, "CompositorNodeMath", operation=op, use_clamp=clamp)
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def _file_out(nt, base, kind, color_mode="BW", depth="8", fmt="PNG"):
    fo = _new(nt, "CompositorNodeOutputFile", label=f"passes {kind}")
    fo["passes_kind"] = kind
    fo.format.file_format = fmt
    if fmt == "PNG":
        fo.format.color_mode, fo.format.color_depth = color_mode, depth
    if fmt == "OPEN_EXR_MULTILAYER":
        fo.base_path = os.path.join(base, kind, "f_")
        fo.format.color_depth, fo.format.exr_codec = "32", "ZIP"
    else:
        fo.base_path = os.path.join(base, kind)
        slots = getattr(fo, "file_slots", None)
        if slots is not None:
            slots[0].path = "f_"
        else:                                                   # Blender 5: file_output_items
            fo.file_output_items[0].name = "f_"
    return fo


def _render_layers(nt, scene):
    vl = scene.view_layers[0].name
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers" and n.layer in ("", vl)), None)
    if rl is None:                               # a fresh compositor: keep the image going to the output
        rl = nt.nodes.new("CompositorNodeRLayers")
        comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None) \
            or nt.nodes.new("CompositorNodeComposite")
        if not comp.inputs["Image"].links:
            nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    return rl


def _cam_driver(sock, cam, i, j, scale):
    """Drive a Math input with scale * (camera axis i)[j] = python matrix_world[j][i]; RNA paths index matrices
    column first, so the driver path is matrix_world[i][j]."""
    fc = sock.driver_add("default_value")
    drv = fc.driver
    drv.type = "SCRIPTED"
    v = drv.variables.new()
    v.name, v.type = "m", "SINGLE_PROP"
    v.targets[0].id_type, v.targets[0].id = "OBJECT", cam
    v.targets[0].data_path = f"matrix_world[{i}][{j}]"
    drv.expression = f"m*{scale}"


def _separate(nt, sock):
    try:
        s = _new(nt, "CompositorNodeSeparateXYZ")
        nt.links.new(sock, s.inputs[0])
        return [s.outputs[k] for k in range(3)]
    except RuntimeError:                                        # older compositors: through a colour
        s = _new(nt, "CompositorNodeSeparateColor", mode="RGB")
        nt.links.new(sock, s.inputs[0])
        return [s.outputs[k] for k in range(3)]


def remove(scene):
    """Take out every node enable() made (the image chain is untouched). Returns the number removed."""
    nt = scene.node_tree
    if nt is None:
        return 0
    mine = [n for n in nt.nodes if n.get(TAG)]
    for n in mine:
        for inp in n.inputs:                                    # the camera drivers of the normal maths
            try:
                inp.driver_remove("default_value")
            except (TypeError, RuntimeError, AttributeError):
                pass
        nt.nodes.remove(n)
    return len(mine)


def enable(scene=None, depth=True, normal=True, lineart=True, people_mask=True, cryptomatte=False, out=None,
           depth_range_m=None, depth_mode="inverse", depth_method="rays", people=PEOPLE, people_index=PEOPLE_INDEX,
           line_threshold=0.08, line_gain=6.0, log=print):
    """Add the view-layer passes and File Output nodes. out: base folder (default "//passes", i.e. next to
    scene.blend = OUT/passes). depth_range_m: (near, far) metres, None = depth_range(). depth_mode "inverse"
    (near/z, scaled so far = 0) or "linear". Returns {kind: File Output node}."""
    sc = scene or bpy.context.scene
    cfg = {"depth": bool(depth), "normal": bool(normal), "lineart": bool(lineart), "people_mask": bool(people_mask),
           "cryptomatte": bool(cryptomatte), "out": out or "//passes", "depth_mode": depth_mode,
           "depth_method": depth_method, "people": list(people), "people_index": int(people_index),
           "line_threshold": line_threshold, "line_gain": line_gain}
    if (depth or lineart) and depth_range_m is None:
        old = json.loads(sc.get(TAG, "{}"))
        depth_range_m = old.get("depth_range_m") if old.get("depth_method") == depth_method and old.get("depth_range_m") \
            else depth_range(sc, method=depth_method, log=log)
    if depth_range_m is not None:
        cfg["depth_range_m"] = [float(depth_range_m[0]), float(depth_range_m[1])]
    sc[TAG] = json.dumps(cfg)
    return _build(sc, cfg, log)


def reapply(scene=None, log=print):
    """Rebuild the nodes from the stored settings (after finish.look or any compositor reset)."""
    sc = scene or bpy.context.scene
    cfg = json.loads(sc.get(TAG, "{}"))
    return _build(sc, cfg, log) if cfg else {}


def _build(sc, cfg, log):
    remove(sc)
    vl = sc.view_layers[0]
    sc.use_nodes = True
    nt = sc.node_tree
    rl = _render_layers(nt, sc)
    base, made = cfg["out"], {}
    inv_depth = None
    if cfg["depth"] or cfg["lineart"]:
        vl.use_pass_z = True
        near, far = cfg["depth_range_m"]
        z = rl.outputs["Depth"]
        if cfg["depth_mode"] == "inverse":                       # (near/z - near/far) / (1 - near/far), clamped
            k = near / far
            q = _math(nt, "DIVIDE", near, z)
            inv_depth = _math(nt, "MULTIPLY_ADD", q, 1.0 / (1.0 - k), -k / (1.0 - k), clamp=True)
        else:                                                   # 1 at near, 0 at far
            inv_depth = _math(nt, "MULTIPLY_ADD", z, -1.0 / (far - near), far / (far - near), clamp=True)
        if cfg["depth"]:
            fo = _file_out(nt, base, "depth", "BW", "16")
            nt.links.new(inv_depth, fo.inputs[0])
            made["depth"] = fo
    ncol = None
    if cfg["normal"] or cfg["lineart"]:
        vl.use_pass_normal = True
        cam = sc.camera
        if cam is None:
            raise RuntimeError("passes.enable: camera-space normals need a scene camera")
        xyz = _separate(nt, rl.outputs["Normal"])
        chans = []
        for i in range(3):                                      # n_cam[i] = dot(camera axis i, n_world) -> 0..1
            acc = None
            for j in range(3):
                s = _math(nt, "MULTIPLY_ADD", xyz[j], 0.0, 0.5 if j == 0 else acc)
                _cam_driver(s.node.inputs[1], cam, i, j, 0.5)
                acc = s
            chans.append(acc)
        comb = _new(nt, "CompositorNodeCombineColor", mode="RGB")
        for i in range(3):
            nt.links.new(chans[i], comb.inputs[i])
        ncol = comb.outputs[0]
        if cfg["normal"]:
            fo = _file_out(nt, base, "normal", "RGB", "8")
            nt.links.new(ncol, fo.inputs[0])
            made["normal"] = fo
    if cfg["lineart"]:                                          # Sobel edges of normals and inverse depth
        e1 = _new(nt, "CompositorNodeFilter", filter_type="SOBEL")
        nt.links.new(ncol, e1.inputs["Image"])
        g1 = _new(nt, "CompositorNodeRGBToBW")
        nt.links.new(e1.outputs[0], g1.inputs[0])
        d4 = _math(nt, "MULTIPLY", inv_depth, 4.0)
        e2 = _new(nt, "CompositorNodeFilter", filter_type="SOBEL")
        nt.links.new(d4, e2.inputs["Image"])
        g2 = _new(nt, "CompositorNodeRGBToBW")
        nt.links.new(e2.outputs[0], g2.inputs[0])
        mx = _math(nt, "MAXIMUM", g1.outputs[0], g2.outputs[0])
        line = _math(nt, "MULTIPLY_ADD", mx, cfg["line_gain"], -cfg["line_threshold"] * cfg["line_gain"], clamp=True)
        fo = _file_out(nt, base, "lineart", "BW", "8")
        nt.links.new(line, fo.inputs[0])
        made["lineart"] = fo
    if cfg["people_mask"]:
        vl.use_pass_object_index = True
    if cfg["people_mask"] and "IndexOB" not in rl.outputs:
        log(f"[passes] people mask skipped: no object index pass with {sc.render.engine} (Cycles only)")
    elif cfg["people_mask"]:
        vl.use_pass_object_index = True
        n = mark_people(sc, cfg["people"], cfg["people_index"])
        idm = _new(nt, "CompositorNodeIDMask", index=cfg["people_index"], use_antialiasing=True)
        nt.links.new(rl.outputs["IndexOB"], idm.inputs[0])
        fo = _file_out(nt, base, "people", "BW", "8")
        nt.links.new(idm.outputs[0], fo.inputs[0])
        made["people"] = fo
        log(f"[passes] people mask: {n} objects with index {cfg['people_index']}")
    if cfg["cryptomatte"]:
        vl.use_pass_cryptomatte_object = True
        fo = _file_out(nt, base, "crypto", fmt="OPEN_EXR_MULTILAYER")
        slots = fo.layer_slots
        slots.clear() if hasattr(slots, "clear") else None
        for o in rl.outputs:
            if o.name.startswith("CryptoObject") and o.enabled:
                slots.new(o.name)
                nt.links.new(o, fo.inputs[o.name])
        made["crypto"] = fo
    log(f"[passes] {', '.join(made) or 'nothing'} -> {base} "
        f"(depth {cfg.get('depth_range_m')}, {cfg['depth_mode']})")
    return made


def write(out_dir, scene=None):
    """OUT/passes/passes.json: what was enabled and the depth range (None when enable() was not called)."""
    sc = scene or bpy.context.scene
    raw = sc.get(TAG)
    if not raw:
        return None
    cfg = json.loads(raw)
    d = os.path.join(out_dir, "passes")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "passes.json")
    with open(p, "w") as fh:
        json.dump({**cfg, "fps": sc.render.fps, "res": [sc.render.resolution_x, sc.render.resolution_y],
                   "frame_start": sc.frame_start, "frame_end": sc.frame_end}, fh, indent=1)
    return p


def check(scene=None):
    """Numbers for a headless build: {kind: {"base_path", "format", "linked"}}, the enabled view-layer passes and
    whether the Composite output is still fed. No render."""
    sc = scene or bpy.context.scene
    nt = sc.node_tree
    out = {"nodes": 0, "outputs": {}, "composite_linked": False, "passes": {}}
    if nt is None:
        return out
    vl = sc.view_layers[0]
    out["passes"] = {k: getattr(vl, k) for k in ("use_pass_z", "use_pass_normal", "use_pass_object_index",
                                                  "use_pass_cryptomatte_object")}
    out["nodes"] = sum(1 for n in nt.nodes if n.get(TAG))
    comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None)
    out["composite_linked"] = bool(comp and comp.inputs["Image"].is_linked)
    for n in nt.nodes:
        if n.get(TAG) and n.bl_idname == "CompositorNodeOutputFile":
            out["outputs"][n["passes_kind"]] = {"base_path": n.base_path, "format": n.format.file_format,
                                                "depth": n.format.color_depth,
                                                "linked": all(i.is_linked for i in n.inputs)}
    return out
