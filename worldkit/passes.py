"""Control passes for the AI realism pass (post/realism.py): depth, camera-space normals, line art, a people
mask and optional Cryptomatte, written by File Output nodes next to the beauty frames while the shot renders.

    from worldkit import passes
    passes.enable(scene)                          # after the compositor is set (look / atmosphere / streak)
    # renders write <OUT>/passes/{depth,normal,lineart,people}/f_####.png (same numbers as OUT/frames/f_####.png)
    passes.write(out_dir, scene)                  # OUT/passes/passes.json: the depth range and what was enabled
    passes.reapply(scene)                         # after anything that clears the compositor (finish.look)
    passes.enable(scene, classes=True, class_rules=[("monument", ["*temple*"])])   # + OUT/passes/classes/f_####.png

The nodes only branch off the Render Layers node into File Output nodes: the image chain (atmosphere haze,
camera.streak, bloom) and the Composite output are never relinked. Every node is tagged, so enable() is
idempotent and remove() takes them all out.

Depth: the Z pass (never the mist pass: worldkit.atmosphere owns the mist settings), as 16-bit PNG, near = white,
inverse depth by default (what monocular depth models and Wan VACE were trained on). The range is fixed for the
whole shot, measured by ray casts from the animated camera (track.camera_at, no frame_set) over sampled frames,
or from the scene bounds: a range that is too wide or that changes per frame makes video models invent stripes.
People: objects in the agent collections get an object index and an anti-aliased ID mask (instanced collections
included: the instanced objects carry the index).
Classes: every object gets pass_index = its class id (custom property "wk_class", else name / collection rules,
instances inherit their instancer's class) and the IndexOB pass is written as an 8-bit label PNG (pixel = id * scale,
OUT/passes/classes/class_ids.json maps id -> name); the people mask is then "class == people", read from the same
index pass (see enable()). GPU cost: a few compositor nodes and three float passes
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
KINDS = ("depth", "normal", "lineart", "people", "classes", "crypto")

# ------------------------------------------------------------------ classes (labels per pixel for colour continuity)
# id = position in the tuple; 0 is what the camera sees when no object is hit (the world) plus sky objects.
CLASSES = ("sky", "ground", "monument", "people", "water", "vegetation", "props", "hero", "other")
# (class, [fnmatch patterns]) tested in order, lower case, against the object name, then its collections (nearest
# first). Generic words only: a project adds its own rules (or sets ob["wk_class"]) for its subjects.
DEFAULT_CLASS_RULES = (
    ("hero", ("hero*", "*_hero", "*_hero_*", "*.hero*")),
    ("people", ("ag_*", "agbody_*", "person_*", "characters*", "crowd*", "people*", "agents*", "*person*",
                "*character*", "kilt_*", "head_*")),
    ("sky", ("sky*", "*_sky*", "*skydome*", "*cloud*")),
    ("ground", ("*bank*", "*shore*")),                          # river banks are ground, not water
    ("water", ("*water*", "*river*", "*ocean*", "sea", "sea_*", "*_sea", "*lake*", "*wake*", "*pond*", "*canal*",
               "*pool*")),
    ("vegetation", ("*palm*", "*tree*", "*grass*", "*bush*", "*shrub*", "*papyrus*", "*reed*", "*crop*", "*plant*",
                    "*foliage*", "*grove*", "*leaf*", "*leaves*", "*vegetation*", "*biome*", "*forest*")),
    ("monument", ("*monument*", "*temple*", "*tower*", "*building*", "*castle*", "*obelisk*", "*statue*", "*ruin*",
                  "*church*", "*mosque*", "*palace*", "*tomb*", "*fortress*", "*wall*", "*house*")),
    ("ground", ("*terrain*", "*ground*", "plateau*", "dem", "dem_*", "*_dem", "*_dem_*", "*dune*", "*floor*",
                "*road*", "*sand*", "*soil*", "*field*", "*landform*", "*quarry*", "*desert*")),
    ("props", ("*prop*", "*clutter*", "*crate*", "*jar*", "*basket*", "*barrel*", "*tool*", "*boat*", "*cart*",
               "*sledge*", "*camp*", "*tent*")),
)
RENDERABLE = ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL")
CLASS_SCALE = 16                    # PNG value = id * scale: survives dithering, readable by eye in a viewer


# ------------------------------------------------------------------ depth range
def _f_px(scene, cam):
    r, d = scene.render, cam.data
    w, h = r.resolution_x * r.pixel_aspect_x, r.resolution_y * r.pixel_aspect_y
    from .camera import sensor_span
    return (w, h) + sensor_span(d, w, h)


def _sample_frames(scene, samples):
    f0, f1 = scene.frame_start, scene.frame_end
    n = max(1, min(samples, f1 - f0 + 1))
    return sorted({round(f0 + (f1 - f0) * i / max(1, n - 1)) for i in range(n)})


def _pct(vals, p):
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def ray_order(n_frames, grid, seed=0):
    """Every (frame index, i, j) of the ray grid, shuffled with a fixed seed: cut anywhere (a time budget), the rays
    cast so far still cover the whole shot and the whole frame. Deterministic."""
    import random
    cells = [(k, i, j) for k in range(n_frames) for j in range(grid[1]) for i in range(grid[0])]
    random.Random(seed).shuffle(cells)
    return cells


def depth_range(scene=None, cam=None, method="rays", samples=8, grid=(6, 10), pct=(2.0, 98.0), margin=(0.8, 1.25),
                budget_s=None, min_rays=40, log=print):
    """(near, far) in metres for the whole shot. method "rays": a grid of camera rays at `samples` frames
    (z-depth of the hits, percentiles `pct`); "bounds": the depth of the visible objects' bounding boxes; rays
    fall back to bounds when nothing is hit. Clamped to the camera clip range, far >= 1.5 x near.
    Scene.ray_cast visits every object of the scene for every ray, so a ray costs more in a big scene: the rays go
    in a shuffled order (ray_order) and stop after `budget_s` seconds (WORLDKIT_DEPTH_BUDGET_S, 8) once `min_rays`
    are cast. (2026-12-03: 12 x 144 rays over tens of thousands of instances took 75 s per shot.)"""
    import time as _time
    if budget_s is None:
        budget_s = float(os.environ.get("WORLDKIT_DEPTH_BUDGET_S", "8"))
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
        views = []
        for f in frames:
            m, lens = track.camera_at(cam, f)
            views.append((lens / sensor * span, m.to_3x3(), m.translation.copy(), m.inverted()))
        t0, cast = _time.time(), 0
        for k, i, j in ray_order(len(views), grid):
            if cast >= min_rays and _time.time() - t0 > budget_s:
                log(f"[passes] depth range: time budget {budget_s:g} s reached after {cast} rays")
                break
            f_px, rot, eye, inv = views[k]
            u, v = (i + 0.5) / grid[0], (j + 0.5) / grid[1]
            dc = Vector((((u - 0.5) * w - cam.data.shift_x * mx) / f_px,
                         ((0.5 - v) * h - cam.data.shift_y * mx) / f_px, -1.0))
            hit, loc, *_ = sc.ray_cast(dg, eye, (rot @ dc).normalized(), distance=clip1)
            cast += 1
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


# ------------------------------------------------------------------ classes
def _match(name, rules):
    n = name.lower()
    for cls, pats in rules:
        if any(fnmatch.fnmatchcase(n, p.lower()) for p in pats):
            return cls
    return None


def _instanced(ob):
    """Objects that `ob` instances: a collection instance, particle systems, geometry-node Collection/Object Info
    inputs (node defaults and modifier inputs) and vertex/face instancing children."""
    out = []

    def add_col(c):
        if c is not None:
            out.extend(c.all_objects)
    if getattr(ob, "instance_type", "NONE") == "COLLECTION":
        add_col(getattr(ob, "instance_collection", None))
    elif getattr(ob, "instance_type", "NONE") in ("VERTS", "FACES"):
        out.extend(ob.children)
    for ps in getattr(ob, "particle_systems", ()):
        st = ps.settings
        if st.render_type == "OBJECT" and st.instance_object is not None:
            out.append(st.instance_object)
        elif st.render_type == "COLLECTION":
            add_col(st.instance_collection)
    seen = set()

    def walk(ng):
        if ng is None or ng.name in seen:
            return
        seen.add(ng.name)
        for nd in ng.nodes:
            if nd.bl_idname == "GeometryNodeCollectionInfo":
                add_col(getattr(nd.inputs.get("Collection"), "default_value", None))
            elif nd.bl_idname == "GeometryNodeObjectInfo":
                o = getattr(nd.inputs.get("Object"), "default_value", None)
                if o is not None:
                    out.append(o)
            elif nd.bl_idname == "GeometryNodeGroup":
                walk(nd.node_tree)
    for md in getattr(ob, "modifiers", ()):
        if md.type != "NODES":
            continue
        walk(md.node_group)
        for k in md.keys():
            v = md[k]
            if isinstance(v, bpy.types.Collection):
                add_col(v)
            elif isinstance(v, bpy.types.Object):
                out.append(v)
    return [o for o in out if o is not None and o != ob]


def class_of(ob, rules=DEFAULT_CLASS_RULES, names=CLASSES, parents=None):
    """The object's own class: ob["wk_class"], else the first rule matching its name, else its collections
    (nearest first, then their parents). None when nothing says."""
    v = ob.get("wk_class") if hasattr(ob, "get") else None
    if isinstance(v, str) and v:
        return v if v in names else "other"
    cls = _match(ob.name, rules)
    if cls:
        return cls
    if parents is None:
        parents = _collection_parents()
    level = sorted(ob.users_collection, key=lambda c: c.name)
    seen = set()
    while level:
        for c in level:
            cls = _match(c.name, rules)
            if cls:
                return cls
        seen.update(c.name for c in level)
        level = sorted({p for c in level for p in parents.get(c.name, ()) if p.name not in seen}, key=lambda c: c.name)
    return None


def _collection_parents():
    par = {}
    for c in bpy.data.collections:
        for ch in c.children:
            par.setdefault(ch.name, []).append(c)
    return par


def assign_classes(scene=None, rules=DEFAULT_CLASS_RULES, names=CLASSES, people=PEOPLE, log=print):
    """Set pass_index = class id on every scene object and on every object they instance. Own class first
    (class_of()), then instances inherit their instancer's class, an unclassified instancer takes the class most of
    its sources share, the rest is "other". The `people` collection patterns join the people rule.
    Returns {class: number of objects}. Deterministic (sorted by name)."""
    sc = scene or bpy.context.scene
    names = tuple(names)
    rules = [(c, tuple(p)) for c, p in rules]
    if "people" in names and people:                         # the people-mask collections are people too
        if any(c == "people" for c, _ in rules):
            rules = [(c, p + tuple(people) if c == "people" else p) for c, p in rules]
        else:
            rules.append(("people", tuple(people)))
    bad = sorted({c for c, _ in rules if c not in names})
    if bad:
        log(f"[passes] class rules name unknown classes {bad}: ignored (classes: {', '.join(names)})")
        rules = [(c, p) for c, p in rules if c in names]
    parents = _collection_parents()
    objs, inst = {}, {}
    todo = sorted(sc.objects, key=lambda o: o.name)
    while todo:                                              # scene objects + everything they instance (nested)
        nxt = []
        for ob in todo:
            if ob.name in objs:
                continue
            objs[ob.name] = ob
            src = sorted({o.name: o for o in _instanced(ob)}.values(), key=lambda o: o.name)
            if src:
                inst[ob.name] = src
                nxt += [o for o in src if o.name not in objs]
        todo = sorted({o.name: o for o in nxt}.values(), key=lambda o: o.name)
    own = {n: class_of(o, rules, names, parents) for n, o in objs.items()}
    cls = dict(own)
    for _ in range(4):                                       # nested instancing settles in a few rounds
        changed = False
        for n in sorted(inst):
            if cls.get(n) is None:                           # unclassified instancer: its sources' majority
                votes = {}
                for o in inst[n]:
                    if cls.get(o.name):
                        votes[cls[o.name]] = votes.get(cls[o.name], 0) + 1
                if votes:
                    cls[n] = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                    changed = True
            if cls.get(n) is not None:
                for o in inst[n]:
                    if cls.get(o.name) is None:
                        cls[o.name] = cls[n]
                        changed = True
        if not changed:
            break
    count, failed = {}, 0
    ids = {c: i for i, c in enumerate(names)}
    for n, ob in objs.items():
        if ob.type not in RENDERABLE and n not in inst:          # cameras, lights, plain empties: nothing to label
            continue
        c = cls.get(n) or ("other" if "other" in ids else names[-1])
        count[c] = count.get(c, 0) + 1
        try:
            if ob.pass_index != ids[c]:
                ob.pass_index = ids[c]
        except (AttributeError, RuntimeError):               # linked library data is read-only
            failed += 1
    log("[passes] classes: " + ", ".join(f"{c} {count[c]}" for c in names if c in count)
        + (f" ({failed} read-only objects kept their index)" if failed else ""))
    return count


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


def _raw(fo, log=print):
    """Write the values as they are (no view transform, no display encoding): labels must survive the file."""
    f = fo.format
    try:
        f.color_management = "OVERRIDE"
        f.view_settings.view_transform = "Raw"
        f.view_settings.look = "None"
        f.view_settings.exposure, f.view_settings.gamma = 0.0, 1.0
        f.view_settings.use_curve_mapping = False
        return "raw"
    except (AttributeError, TypeError, ValueError, RuntimeError) as e:     # older Blender: the scene's transform
        log(f"[passes] classes: no colour-management override ({type(e).__name__}): values are display-encoded")
        return "scene"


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
           line_threshold=0.08, line_gain=6.0, classes=False, class_rules=None, class_defaults=True,
           class_names=CLASSES, log=print):
    """Add the view-layer passes and File Output nodes. out: base folder (default "//passes", i.e. next to
    scene.blend = OUT/passes). depth_range_m: (near, far) metres, None = depth_range(). depth_mode "inverse"
    (near/z, scaled so far = 0) or "linear". Returns {kind: File Output node}.

    classes=True: a label pass OUT/passes/classes/f_####.png (8-bit gray, value = class id * CLASS_SCALE) for
    worldkit.continuity. Each object's pass_index becomes its class id (assign_classes): ob["wk_class"], else
    class_rules [(class, [patterns])] (tested first), then DEFAULT_CLASS_RULES unless class_defaults=False.
    The object index pass holds one number per pixel, so the people mask cannot keep its own index next to the
    classes: with classes on it is the ID mask of the "people" class (people collections join that class), same
    anti-aliased mask, same file. A shader AOV would need a node in every material and Cryptomatte a 20 MB EXR per
    frame plus a hash decoder; the index pass costs nothing (Cycles only, not anti-aliased: one label per pixel)."""
    sc = scene or bpy.context.scene
    rules = [[c, list(p)] for c, p in (class_rules or ())] + \
            ([[c, list(p)] for c, p in DEFAULT_CLASS_RULES] if class_defaults else [])
    cfg = {"depth": bool(depth), "normal": bool(normal), "lineart": bool(lineart), "people_mask": bool(people_mask),
           "cryptomatte": bool(cryptomatte), "out": out or "//passes", "depth_mode": depth_mode,
           "depth_method": depth_method, "people": list(people), "people_index": int(people_index),
           "line_threshold": line_threshold, "line_gain": line_gain}
    if classes:                                                 # only then: older passes.json stay byte-identical
        names = list(class_names)
        if len(names) * CLASS_SCALE > 256:
            raise ValueError(f"passes.enable: at most {256 // CLASS_SCALE} classes ({len(names)} given)")
        cfg.update(classes=True, class_names=names, class_rules=rules, class_scale=CLASS_SCALE)
        if people_mask and "people" in names:
            cfg["people_index"] = names.index("people")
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
    classes = cfg.get("classes")
    if cfg["people_mask"] or classes:
        vl.use_pass_object_index = True
    if (cfg["people_mask"] or classes) and "IndexOB" not in rl.outputs:
        log(f"[passes] {'people mask' if cfg['people_mask'] else ''}{' / ' if cfg['people_mask'] and classes else ''}"
            f"{'classes' if classes else ''} skipped: no object index pass with {sc.render.engine} (Cycles only)")
    else:
        if classes:
            count = assign_classes(sc, cfg["class_rules"], cfg["class_names"],
                                   cfg["people"] if cfg["people_mask"] else (), log)
            sc["wk_class_names"] = list(cfg["class_names"])  # pass_index -> class, for scene checks (sceneqa)
            lab = _math(nt, "MULTIPLY", rl.outputs["IndexOB"], cfg["class_scale"] / 255.0, clamp=True)
            fo = _file_out(nt, base, "classes", "BW", "8")
            nt.links.new(lab, fo.inputs[0])
            made["classes"] = fo
            cfg["class_counts"], cfg["class_encoding"] = count, _raw(fo, log)
            sc[TAG] = json.dumps(cfg)
        if cfg["people_mask"] and classes and "people" not in cfg["class_names"]:
            log("[passes] people mask skipped: the class list has no 'people' class")
        elif cfg["people_mask"]:
            n = cfg["class_counts"].get("people", 0) if classes else mark_people(sc, cfg["people"], cfg["people_index"])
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
    if cfg.get("classes"):
        write_class_ids(os.path.join(d, "classes"), cfg)
    if cfg.get("people_mask", True) and os.environ.get("WORLDKIT_POSE_PASS", "1") != "0":
        try:                                     # exact skeletons for the realism pass (post/realism.py rigpose)
            write_pose(d, sc)
        except Exception as e:                   # noqa: BLE001
            print(f"[passes] pose.json not written ({type(e).__name__}: {e})", flush=True)
    return p


# ------------------------------------------------------------------ pose (exact skeletons of the people)
# OpenPose COCO-18 keypoints from the rigs: 0 nose, 1 neck, 2-4 right shoulder/elbow/wrist, 5-7 left, 8-10 right
# hip/knee/ankle, 11-13 left, 14/15 right/left eye, 16/17 right/left ear. Bones are looked up with and without
# the Mixamo prefix (MPFB cmu_mb and mixamo rigs share these names).
POSE_JOINTS = {2: "RightArm", 3: "RightForeArm", 4: "RightHand", 5: "LeftArm", 6: "LeftForeArm", 7: "LeftHand",
               8: "RightUpLeg", 9: "RightLeg", 10: "RightFoot", 11: "LeftUpLeg", 12: "LeftLeg", 13: "LeftFoot"}
POSE_MIN_PX = 40.0          # people smaller than this (px of a 1920-high frame) get no skeleton


def _hidden_at(ob, f):
    """hide_render of `ob` (or a parent) at frame f, keyed or not."""
    from . import track
    while ob is not None:
        fcs = track.fcurves(ob)
        fc = fcs.find("hide_render") if fcs is not None else None
        if (fc.evaluate(f) > 0.5) if fc is not None else ob.hide_render:
            return True
        ob = ob.parent
    return False


def _bone(rig, name):
    for n in (name, "mixamorig:" + name):
        if n in rig.data.bones:
            return n
    return None


def _strip(rig):
    ad = rig.animation_data
    if ad is None:
        return None, None
    if ad.action is not None:
        return ad.action, None
    for trk in ad.nla_tracks:
        for st in trk.strips:
            if st.action is not None and not trk.mute:
                return st.action, st
    return None, None


def _action_time(st, f):
    """Scene frame -> the strip's action time (a looped strip: offset, scale, repeat)."""
    if st is None:
        return float(f)
    a0, a1 = st.action_frame_start, st.action_frame_end
    L = max(1e-6, a1 - a0)
    u = (f - st.frame_start) / max(1e-6, st.scale)
    return a0 + (u % L if st.repeat > 1 else min(max(u, 0.0), L))


def write_pose(pass_dir, scene=None, min_px=POSE_MIN_PX, frames=None):
    """OUT/passes/pose.json: per frame, every person at least `min_px` tall on screen as 18 OpenPose keypoints
    (x, y in 0..1 from the top-left, null when behind the camera) plus depth, from the rigs' baked actions by
    forward kinematics (no frame changes). The realism pass draws them (post/realism.py, workflow depth_rigpose):
    exact poses, steady frame to frame, where DWPose guessed from the render and lost small or occluded people."""
    from mathutils import Matrix
    from . import mocap, track
    sc = scene or bpy.context.scene
    cam = sc.camera
    if cam is None:
        return None
    insts = []
    for o in sc.objects:
        col = o.instance_collection if o.instance_type == "COLLECTION" else None
        if col is None:
            continue
        rig = next((x for x in col.all_objects if x.type == "ARMATURE"), None)
        if rig is not None and _bone(rig, "Head") and _bone(rig, "LeftArm"):
            insts.append((o, col, rig))
    if not insts:
        return None
    frames = frames or range(sc.frame_start, sc.frame_end + 1)
    need = {}
    for rig in {r for _, _, r in insts}:
        need[rig.name] = [b for b in [_bone(rig, n) for n in list(POSE_JOINTS.values()) + ["Head"]] if b]
    axes = {}                                             # per rig: head forward / left axes at rest (sign fix)
    for rig in {r for _, _, r in insts}:
        hb = rig.data.bones[_bone(rig, "Head")].matrix_local.to_3x3()
        fwd = max(((hb.col[i] * sg, i, sg) for i in (0, 2) for sg in (1, -1)), key=lambda t: t[0].dot(Vector((0, -1, 0))))
        axes[rig.name] = (fwd[1], fwd[2])
    out, cache = {}, {}
    for f in frames:
        people = []
        for e, col, rig in insts:
            if _hidden_at(e, f):                          # keyed visibility (agents.person idle twins)
                continue
            E = track.matrix_at(e, f) @ Matrix.Translation(-col.instance_offset) @ rig.matrix_world
            feet = E.translation
            a, b = track.project(sc, cam, f, feet), track.project(sc, cam, f, E @ Vector((0.0, 0.0, 1.75)))
            if a is None or b is None or abs(b[1] - a[1]) * 1920.0 < min_px:
                continue
            if not (-0.2 < a[0] < 1.2 and -0.2 < a[1] < 1.4):
                continue
            act, st = _strip(rig)
            if act is None:
                continue
            t = round(_action_time(st, f), 3)
            key = (rig.name, t)
            if key not in cache:
                cache[key] = mocap.pose_track(rig, act, [t], need[rig.name])[0]
            P = cache[key]
            pts = [None] * 18
            for k, nm in POSE_JOINTS.items():
                bn = _bone(rig, nm)
                if bn:
                    pts[k] = E @ P[bn].translation
            hb = _bone(rig, "Head")
            H = P[hb]
            head = E @ (H.translation + (H.col[1].xyz * 0.09))
            ax, sg = axes[rig.name]
            R = E.to_3x3().normalized()
            fwd = (R @ (H.to_3x3().col[ax] * sg)).normalized()
            up = (R @ H.to_3x3().col[1]).normalized()
            left = up.cross(fwd).normalized()
            if pts[2] is not None and pts[5] is not None:
                pts[1] = (pts[2] + pts[5]) * 0.5
            pts[0] = head + fwd * 0.10
            pts[14], pts[15] = head + fwd * 0.08 + up * 0.03 - left * 0.032, head + fwd * 0.08 + up * 0.03 + left * 0.032
            pts[16], pts[17] = head - left * 0.075, head + left * 0.075
            kp, depth = [], 0.0
            for q in pts:
                pr = track.project(sc, cam, f, q) if q is not None else None
                kp.append(None if pr is None else [round(pr[0], 4), round(pr[1], 4)])
                if pr is not None:
                    depth = max(depth, pr[2])
            people.append({"d": round(depth, 2), "h": round(abs(b[1] - a[1]) * 1920.0, 1), "k": kp})
        out[str(f)] = sorted(people, key=lambda p: -p["d"])        # far first: near people drawn over them
    p = os.path.join(pass_dir, "pose.json")
    with open(p, "w") as fh:
        json.dump({"format": "openpose-coco18", "res": [sc.render.resolution_x, sc.render.resolution_y],
                   "min_px": min_px, "frames": out}, fh, separators=(",", ":"))
    n = sum(len(v) for v in out.values())
    print(f"[passes] pose.json: {n} skeletons over {len(out)} frames ({len(cache)} poses evaluated)", flush=True)
    return p


def write_class_ids(folder, cfg):
    """<folder>/class_ids.json: {"classes": {id: name}, "scale", "encoding", "counts"} for worldkit.continuity."""
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "class_ids.json")
    with open(p, "w") as fh:
        json.dump({"classes": {str(i): n for i, n in enumerate(cfg["class_names"])},
                   "scale": cfg.get("class_scale", CLASS_SCALE), "encoding": cfg.get("class_encoding", "raw"),
                   "background": cfg["class_names"][0], "counts": cfg.get("class_counts", {})}, fh, indent=1)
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
            if n["passes_kind"] == "classes":
                f = n.format
                out["outputs"]["classes"]["view"] = (f.view_settings.view_transform
                                                     if getattr(f, "color_management", "") == "OVERRIDE" else "scene")
    cfg = json.loads(sc.get(TAG, "{}"))
    if cfg.get("classes"):
        out["classes"] = cfg.get("class_counts", {})
    return out
