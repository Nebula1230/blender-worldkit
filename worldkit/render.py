"""Build-once / render-many driver (run inside Blender by scripts/render_scene.sh).

  build   blender -b --python worldkit/render.py -- build SCENE.py OUT QUALITY [scene args...]
          imports SCENE.py, calls its `build(quality, args)` (which returns the bpy Scene, already
          finished: presets, look, camera), then saves OUT/scene.blend + OUT/scene.json.
  worker  blender -b -y OUT/scene.blend --python worldkit/render.py -- worker --id K --log LOG [--level L]
          [--scale PCT] [--look]
          one render worker of the shot's frame queue (scripts/gpuplan.py ShotRunner starts and stops them):
          re-enables the GPU (a user preference, not saved in the .blend), applies the render-time quality, the
          look-pass settings and an out-of-memory fallback level, then claims and renders ONE frame at a time
          (OUT/queue/claim_<frame>, atomic) until none of its level is left or it is asked to stop.
  device  blender -b -y OUT/scene.blend --python worldkit/render.py -s A -e B -a -- device [SCALE]
          the GPU/quality step alone, before Blender's own -a render (manual use).

A scene module only has to define:

    def build(quality, args):          # quality: "gpu_final", "gpu_max", "preview", ...
        ...build the world, call finish.render_preset(scene, quality), finish.look(...)...
        return scene

The saved .blend renders with `use_overwrite=False` + `use_placeholder=True` (for a manual `-a` render); the
workers claim frames in OUT/queue/ instead, so any number of them balance themselves, a worker can join or leave
a running shot between two frames, and a crashed run resumes where it stopped (frames on disk are skipped).
"""
import importlib.util
import json
import os
import re
import sys
import time

import bpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _load(path):
    spec = importlib.util.spec_from_file_location("worldkit_scene", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                  # scene modules may hand themselves to worldkit.shot.run
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- VRAM estimate (bookkeeping, no render)
# Byte counts follow Cycles' device storage: images as uchar/ushort/half/float with 1 or 4 channels (no 3-channel
# type, no mipmaps on the GPU), meshes as packed float4 vertices + normals, per-triangle index/shader/primitive
# data, per-corner UVs and an OptiX/BVH2 acceleration structure (~96 B per primitive incl. the build's
# transient buffers), ~512 B per instance. The fixed kernel cost (CUDA context, kernels, integrator path
# states) is WORLDKIT_VRAM_KERNEL_MB (1100). A measured peak from an earlier run (scripts/gpuplan.py) beats this.
TRI_B, BVH_B, VERT_B, UV_TRI_B, INST_B = 48, 96, 32, 24, 512
PASS_FLOATS = {"combined": 4, "z": 1, "mist": 1, "normal": 3, "vector": 4, "position": 3, "uv": 3,
               "object_index": 1, "material_index": 1, "ambient_occlusion": 4, "shadow": 3, "emit": 3,
               "environment": 3, "shadow_catcher": 4, "sample_count": 1, "denoising_data": 7}


def _img_header(data):
    """(w, h, channels, bytes per channel) from the first bytes of an image file, or None."""
    import struct
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 26:
        w, h, depth, ctype = struct.unpack(">IIBB", data[16:26])
        return w, h, {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}.get(ctype, 4), 2 if depth == 16 else 1
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            mk = data[i + 1]
            if mk in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h, data[i + 9], 1
            if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
        return None
    if data[:4] == b"\x76\x2f\x31\x01":                       # OpenEXR: walk the header attributes
        i, w, h = 8, None, None
        chans, half = 0, True
        try:
            while i < len(data) and data[i] != 0:
                n_end = data.index(b"\0", i)
                name = data[i:n_end].decode(errors="replace")
                t_end = data.index(b"\0", n_end + 1)
                size = struct.unpack("<i", data[t_end + 1:t_end + 5])[0]
                val = data[t_end + 5:t_end + 5 + size]
                if name == "dataWindow":
                    x0, y0, x1, y1 = struct.unpack("<iiii", val[:16])
                    w, h = x1 - x0 + 1, y1 - y0 + 1
                elif name == "channels":
                    j = 0
                    while j < len(val) and val[j] != 0:
                        e = val.index(b"\0", j)
                        chans += 1
                        half = half and struct.unpack("<i", val[e + 1:e + 5])[0] == 1
                        j = e + 1 + 16
                i = t_end + 5 + size
        except (ValueError, struct.error):
            pass
        return (w, h, chans or 4, 2 if half else 4) if w else None
    if data[:2] == b"#?":                                     # Radiance HDR (always float in Cycles)
        m = re.search(rb"\n\n?[-+]Y (\d+) [-+]X (\d+)", data)
        return (int(m.group(2)), int(m.group(1)), 3, 4) if m else None
    if data[:4] in (b"II*\0", b"MM\0*"):                      # TIFF: first IFD
        e = "<" if data[:2] == b"II" else ">"
        off = struct.unpack(e + "I", data[4:8])[0]
        if off + 2 > len(data):
            return None
        n = struct.unpack(e + "H", data[off:off + 2])[0]
        tags = {}
        for k in range(n):
            p = off + 2 + 12 * k
            if p + 12 > len(data):
                break
            tag, typ = struct.unpack(e + "HH", data[p:p + 4])
            tags[tag] = struct.unpack(e + ("H" if typ == 3 else "I"), data[p + 8:p + (10 if typ == 3 else 12)])[0]
        if 256 in tags and 257 in tags:
            bits = tags.get(258, 8)
            return tags[256], tags[257], tags.get(277, 3), 4 if tags.get(339) == 3 else (2 if bits == 16 else 1)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        if data[12:16] == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little"), 4, 1
        if data[12:16] == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return w & 0x3FFF, h & 0x3FFF, 3, 1
    return None


def _image_bytes(img, limit):
    """Device bytes of one image as Cycles stores it, without loading its pixels when avoidable."""
    info, how = None, "header"
    if img.source == "GENERATED":
        info, how = (img.generated_width, img.generated_height, 4, 4 if img.use_generated_float else 1), "generated"
    elif img.has_data:                                         # already in memory: free to ask
        w, h = img.size
        info, how = (w, h, img.channels, 4 if img.is_float else 1), "loaded"
    else:
        try:
            if img.packed_file:
                head, how = bytes(img.packed_file.data[:262144]), "packed"
            else:
                path = bpy.path.abspath(img.filepath_raw or img.filepath, library=img.library)
                if img.source == "TILED":
                    path = path.replace("<UDIM>", str(img.tiles[0].number if len(img.tiles) else 1001))
                with open(path, "rb") as fh:
                    head = fh.read(262144)
            info = _img_header(head)
        except Exception:
            info = None
        if info is None:                                       # unknown format: let Blender read it
            try:
                w, h = img.size
                info, how = (w, h, img.channels, 4 if img.is_float else 1), "loaded for size"
            except Exception:
                return 0, "unreadable"
    w, h, ch, bpc = info
    if not w or not h:
        return 0, how
    if limit and max(w, h) > limit:
        s = limit / max(w, h)
        w, h = max(1, int(w * s)), max(1, int(h * s))
    ch = 1 if ch == 1 else 4                                    # Cycles has 1- and 4-channel image types only
    tiles = len(img.tiles) if img.source == "TILED" else 1
    return w * h * ch * bpc * max(1, tiles), how


def _tree_images(nt, out, seen):
    """Images reachable from a node tree's active output (Cycles drops unconnected nodes); groups: all inside."""
    if nt is None or nt.as_pointer() in seen:
        return
    seen.add(nt.as_pointer())
    outs = [n for n in nt.nodes if n.bl_idname in ("ShaderNodeOutputMaterial", "ShaderNodeOutputWorld",
                                                   "ShaderNodeOutputLight", "NodeGroupOutput")
            and getattr(n, "is_active_output", True) and getattr(n, "target", "ALL") in ("ALL", "CYCLES")]
    links = {}
    for lk in nt.links:
        if not lk.is_muted:
            links.setdefault(lk.to_node.as_pointer(), []).append(lk.from_node)
    stack, done = list(outs) or list(nt.nodes), set()
    while stack:
        n = stack.pop()
        if n.as_pointer() in done:
            continue
        done.add(n.as_pointer())
        if n.bl_idname in ("ShaderNodeTexImage", "ShaderNodeTexEnvironment") and n.image is not None:
            out[n.image.as_pointer()] = n.image
        if n.bl_idname == "ShaderNodeGroup" and n.node_tree:
            _tree_images(n.node_tree, out, seen)
        stack.extend(links.get(n.as_pointer(), []))


def estimate_vram(sc, assume_gpu=None):
    """Peak device memory of one Cycles render of this scene (MiB), its breakdown, and host RAM per render (MiB).
    Bookkeeping over the evaluated depsgraph: no render, image sizes read from file headers."""
    t0 = time.time()
    MB = 2 ** 20
    dg = bpy.context.evaluated_depsgraph_get()
    r, cy = sc.render, sc.cycles
    # a gpu_* build made on a CPU (WORLDKIT_ALLOW_CPU=1) leaves the GPU denoiser/compositor off: count them anyway
    gpu = (cy.device == "GPU") if assume_gpu is None else assume_gpu
    mats, geo, n_inst, adaptive, deform_v = {}, {}, 0, 0, 0
    vol_files, vol_objs, psys = {}, 0, {}
    skip_types = {"LIGHT", "CAMERA", "EMPTY", "SPEAKER", "LIGHT_PROBE", "LIGHTPROBE", "ARMATURE", "LATTICE",
                  "GPENCIL", "GREASEPENCIL"}
    in_dg = set()
    for inst in dg.object_instances:
        ob = inst.object
        if not inst.is_instance:
            in_dg.add(ob.original.name)
        if ob.type in skip_types or getattr(ob, "data", None) is None:
            continue
        orig = ob.original
        if inst.is_instance:
            if inst.parent and inst.parent.original.hide_render:
                continue
        else:
            if orig.hide_render:
                continue
            if not orig.show_instancer_for_render and (orig.instance_type in ("VERTS", "FACES")
                                                       or len(orig.particle_systems)):
                continue
        n_inst += 1
        if inst.is_instance and inst.particle_system:
            st = inst.particle_system.settings
            psys[st.as_pointer()] = (psys.get(st.as_pointer(), (0, st))[0] + 1, st)
        for slot in ob.material_slots:
            if slot.material:
                mats[slot.material.original.as_pointer()] = slot.material.original
        data = ob.data
        key = data.as_pointer()
        if key in geo:
            continue
        if ob.type == "MESH":
            tris = len(data.loops) - 2 * len(data.polygons)
            verts = len(data.vertices)
            uvs = len(data.uv_layers)
            cols = len(getattr(data, "color_attributes", []))
            f = 1.0
            for md in orig.modifiers:                   # the depsgraph is the viewport one: add render levels
                if md.type in ("SUBSURF", "MULTIRES") and md.show_render:
                    lv_v = md.levels if md.show_viewport else 0
                    if md.render_levels > lv_v:
                        f *= 4 ** (md.render_levels - lv_v)
            if getattr(getattr(orig, "cycles", None), "use_adaptive_subdivision", False) and \
                    cy.feature_set == "EXPERIMENTAL":
                adaptive += 1
                f *= float(os.environ.get("WORLDKIT_VRAM_ADAPTIVE_FACTOR", "4"))
            b = f * (tris * (TRI_B + BVH_B + UV_TRI_B * max(1, uvs) + 48 * cols) + verts * VERT_B)
            if r.use_motion_blur and (any(m.type == "ARMATURE" for m in orig.modifiers) or
                                      getattr(orig.data, "shape_keys", None)):
                b += f * verts * 32                           # deformation motion blur: extra positions + normals
                deform_v += verts
            geo[key] = ("mesh", int(f * tris), b)
        elif ob.type == "CURVES":
            npts, ncrv = len(data.points), len(data.curves)
            geo[key] = ("curves", npts - ncrv, npts * 16 + ncrv * 16 + (npts - ncrv) * BVH_B)
        elif ob.type == "POINTCLOUD":
            npts = len(data.points)
            geo[key] = ("points", npts, npts * (16 + BVH_B))
        elif ob.type == "VOLUME":
            vol_objs += 1
            try:
                p = bpy.path.abspath(orig.data.filepath, library=orig.data.library)
                vol_files[p] = os.path.getsize(p) * 1.5 if os.path.isfile(p) else 0   # VDB -> NanoVDB
            except Exception:
                pass
            geo[key] = ("volume", 0, 0)
        else:                                                   # curve/text/surface/metaball: as a mesh
            try:
                me = ob.to_mesh()
                tris = len(me.loops) - 2 * len(me.polygons)
                geo[key] = ("mesh", tris, tris * (TRI_B + BVH_B + UV_TRI_B) + len(me.vertices) * VERT_B)
                ob.to_mesh_clear()
            except Exception:
                geo[key] = ("mesh", 0, 0)
    # objects hidden in the viewport (so absent from this depsgraph) that still render: their unevaluated meshes
    vis, hidden_render = set(), 0

    def walk(lc, hidden):
        hidden = hidden or lc.exclude or lc.collection.hide_render
        if not hidden:
            vis.add(lc.collection.name)
        for ch in lc.children:
            walk(ch, hidden)
    walk(bpy.context.view_layer.layer_collection, False)
    for ob in sc.objects:
        if ob.name in in_dg or ob.hide_render or ob.type != "MESH" or ob.data is None:
            continue
        if not any(c.name in vis for c in ob.users_collection) and \
                sc.collection.name not in [c.name for c in ob.users_collection]:
            continue
        me = ob.data
        if me.as_pointer() in geo:
            n_inst += 1
            continue
        tris = len(me.loops) - 2 * len(me.polygons)
        f = 1.0
        for md in ob.modifiers:
            if md.type in ("SUBSURF", "MULTIRES") and md.show_render:
                f *= 4 ** md.render_levels
        geo[me.as_pointer()] = ("mesh", int(f * tris), f * (tris * (TRI_B + BVH_B + UV_TRI_B * max(1, len(
            me.uv_layers))) + len(me.vertices) * VERT_B))
        n_inst += 1
        hidden_render += 1
        for slot in ob.material_slots:
            if slot.material:
                mats[slot.material.as_pointer()] = slot.material
    for n, st in psys.values():                                 # the viewport shows display_percentage only
        pct = getattr(st, "display_percentage", 100) or 100
        if pct < 100:
            n_inst += int(n * (100 / pct - 1))
    # textures actually used: materials of rendered objects, the world, lights
    imgs, seen = {}, set()
    for m in mats.values():
        if m.use_nodes:
            _tree_images(m.node_tree, imgs, seen)
    if sc.world and sc.world.use_nodes:
        _tree_images(sc.world.node_tree, imgs, seen)
    for lamp in bpy.data.lights:
        if lamp.users and lamp.use_nodes:
            _tree_images(lamp.node_tree, imgs, seen)
    limit = 0
    if r.use_simplify and getattr(cy, "texture_limit_render", "OFF") != "OFF":
        limit = int(cy.texture_limit_render)
    tex_b, how, n_float, tex_full_b = 0, {}, 0, 0
    for img in imgs.values():
        b, h = _image_bytes(img, limit)
        tex_b += b
        tex_full_b += _image_bytes(img, 0)[0] if limit else b     # without the cap: a reuse at a final quality
        how[h] = how.get(h, 0) + 1
        if os.path.splitext(img.filepath)[1].lower() in (".exr", ".hdr") or (img.has_data and img.is_float):
            n_float += 1
    vol_mat = any(n.bl_idname == "ShaderNodeOutputMaterial" and n.inputs["Volume"].is_linked
                  for m in mats.values() if m.use_nodes and m.node_tree for n in m.node_tree.nodes)
    # film, denoiser, compositor at the render size
    w = r.resolution_x * r.resolution_percentage // 100
    h = r.resolution_y * r.resolution_percentage // 100
    if getattr(cy, "use_auto_tile", False):
        ts = getattr(cy, "tile_size", 2048)
        w, h = min(w, ts), min(h, ts)
    px = w * h
    floats = PASS_FLOATS["combined"]
    if getattr(cy, "use_adaptive_sampling", False):
        floats += 5                                             # adaptive aux + sample count
    for vl in sc.view_layers:
        if not vl.use:
            continue
        for src in (vl, getattr(vl, "cycles", None)):
            if src is None:
                continue
            for attr in dir(src):
                if attr.startswith("use_pass_") and attr != "use_pass_combined" and getattr(src, attr, None) is True:
                    name = attr[9:]
                    floats += 4 * max(1, vl.pass_cryptomatte_depth // 2) if name.startswith("cryptomatte") \
                        else PASS_FLOATS.get(name, 3)
        floats += 3 * len(getattr(vl, "lightgroups", []))
    denoise_b = 0
    if getattr(cy, "use_denoising", False):
        floats += 6                                             # albedo + normal guiding passes
        if getattr(cy, "denoising_use_gpu", False) or gpu:
            denoise_b = min(px * 120, 3000 * MB) + 100 * MB     # OIDN scratch (capped like maxMemoryMB) + weights
    film_b = px * floats * 4 + px * 8                           # passes + half4 display buffer
    comp_b = 0
    if sc.use_nodes and sc.node_tree and (getattr(r, "compositor_device", "CPU") == "GPU" or gpu):
        n = sum(1 for nd in sc.node_tree.nodes if not nd.mute)
        full = r.resolution_x * r.resolution_y * (r.resolution_percentage / 100) ** 2
        comp_b = full * 16 * min(max(n, 2), 16) + 200 * MB      # one RGBA float buffer per node, GPU context
    geo_b = sum(v[2] for v in geo.values() if v[0] == "mesh")
    cp_b = sum(v[2] for v in geo.values() if v[0] in ("curves", "points"))
    vol_b = sum(vol_files.values())
    kernel = float(os.environ.get("WORLDKIT_VRAM_KERNEL_MB", "1100")) + (200 if (vol_objs or vol_mat) else 0)
    scene_mb = (tex_b + geo_b + cp_b + n_inst * INST_B + vol_b) / MB
    render_mb = scene_mb + (film_b + denoise_b) / MB
    # persistent data (the gpu_* presets) keeps Cycles' memory while the GPU compositor runs: both count
    total = kernel + (render_mb + comp_b / MB if r.use_persistent_data else max(render_mb, comp_b / MB))
    bd = {"kernel_mb": round(kernel), "textures_mb": round(tex_b / MB), "textures_uncapped_mb": round(tex_full_b / MB),
          "geometry_mb": round(geo_b / MB),
          "curves_points_mb": round(cp_b / MB), "instances_mb": round(n_inst * INST_B / MB),
          "volumes_mb": round(vol_b / MB), "film_mb": round(film_b / MB), "denoise_mb": round(denoise_b / MB),
          "compositor_mb": round(comp_b / MB),
          "counts": {"images": len(imgs), "images_float": n_float, "image_sizes_from": how,
                     "texture_limit": limit or None, "unique_geometries": len(geo),
                     "triangles": int(sum(v[1] for v in geo.values() if v[0] == "mesh")),
                     "instances": n_inst, "viewport_hidden_rendered": hidden_render,
                     "adaptive_subdiv_objects": adaptive, "deforming_verts": deform_v,
                     "volume_objects": vol_objs, "volume_materials": bool(vol_mat), "render_px": [w, h],
                     "film_floats_per_px": floats, "persistent_data": bool(r.use_persistent_data)},
          "seconds": round(time.time() - t0, 2)}
    blend_mb = os.path.getsize(bpy.data.filepath) / MB if bpy.data.filepath and os.path.exists(bpy.data.filepath) else 0
    ram = 1200 + scene_mb + 1.5 * blend_mb                      # Blender + Cycles' host copy + the loaded .blend
    return round(total), bd, round(ram)


def _build_key(mod, scene_path, args, quality):
    """scene.json "build_inputs" + "build_key" (scripts/buildkey.py): imported engine/project modules (not Blender's
    or site-packages), data files next to the scene, args, quality, build-relevant environment."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import buildkey
    skip = [os.path.realpath(p) for p in (os.path.dirname(bpy.app.binary_path), sys.prefix, sys.base_prefix)]
    files = []
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = os.path.realpath(f)
        if any(f.startswith(p + os.sep) for p in skip) or "site-packages" in f or "dist-packages" in f:
            continue
        files.append(f)
    files += [os.path.join(os.path.dirname(os.path.abspath(scene_path)), p) for p in getattr(mod, "BUILD_INPUTS", [])]
    if os.environ.get("WORLDKIT_ASSET_LIST"):        # approvals change the live deepening: a new lock, a new build
        files += [os.environ["WORLDKIT_ASSET_LIST"],
                  os.path.join(os.environ.get("WORLDKIT_ASSET_DIR", ""), "assets.lock.json")]
    inp = buildkey.inputs(scene_path, args, quality, files, getattr(mod, "BUILD_ENV", ()),
                          getattr(mod, "BUILD_QUALITY_INDEPENDENT", False))
    return {"build_inputs": inp, "build_key": buildkey.key(inp)}


def render_quality(sc, quality):
    """Render-time part of a quality preset (a build reused from another mode, WORLDKIT_RENDER_QUALITY):
    resolution in the build's orientation, samples, noise threshold, bounces. Build-time parts stay as built."""
    from worldkit import finish
    if quality not in finish.PRESETS:
        return
    (w, h), _, _, cy_samples = finish.PRESETS[quality]
    r = sc.render
    r.resolution_x, r.resolution_y = (w, h) if r.resolution_x <= r.resolution_y else (h, w)
    r.resolution_percentage = 100
    finish.texture_limit(sc, quality)                       # a preview cap set at build time is lifted for a final
    finish.render_detail(sc, quality)                       # dicing and volume steps of the target quality
    if r.engine == "CYCLES":
        c = sc.cycles
        c.samples = cy_samples
        if quality in finish.GPU_TUNING:
            noise, vol, mx, dif, glo, tra = finish.GPU_TUNING[quality]
            c.adaptive_threshold, c.volume_bounces, c.max_bounces = noise, vol, mx
            c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = dif, glo, tra
        finish.gpu_clean(c, quality)                        # clamps and minimum samples of the target quality too
    print("RENDER QUALITY", quality, f"{r.resolution_x}x{r.resolution_y}", flush=True)


def _write_profile(prof, out):
    """OUT/build_profile.txt: cumulative and own time per function (WORLDKIT_PROFILE=1)."""
    import pstats
    try:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "build_profile.txt"), "w") as fh:
            st = pstats.Stats(prof, stream=fh).sort_stats("cumulative")
            fh.write("# cumulative time (s) per function, top 80\n")
            st.print_stats(80)
            fh.write("\n# own time (s) per function, top 40\n")
            st.sort_stats("tottime").print_stats(40)
        print("PROFILE", os.path.join(out, "build_profile.txt"), flush=True)
    except OSError as e:
        print(f"[render] build profile not written ({e})", flush=True)


def build(scene_path, out, quality, args):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    steps = {}                                   # seconds per build step -> scene.json "build_steps" (always)

    def step(name, fn, *a, **kw):
        ts = time.time()
        try:
            return fn(*a, **kw)
        finally:
            steps[name] = round(time.time() - ts, 1)
            print(f"STEP {name} {steps[name]:.1f}s", flush=True)

    prof = None
    if os.environ.get("WORLDKIT_PROFILE") == "1":   # where a slow build spends its time: OUT/build_profile.txt,
        import cProfile                             # the scene code AND the steps after it (freeze, passes, checks)
        prof = cProfile.Profile()
        prof.enable()
    from worldkit import datadeps                # what the build reads from the data folder: a cloud run pulls only it
    datadeps.start()
    mod = step("load", _load, scene_path)
    sc = step("scene", mod.build, quality, args)
    if sc is None:
        sc = bpy.context.scene
    if os.environ.get("WORLDKIT_ASSET_LIST"):         # approved assets' deepening on what the kits built
        try:
            from worldkit import modeling
            step("deepen", modeling.deepen_live, sc)
        except Exception as e:                    # noqa: BLE001
            print(f"[render] live deepening skipped ({type(e).__name__}: {e})", flush=True)
    if quality.startswith("gpu") and "worldkit.agents" in sys.modules:
        try:                                      # people small on screen skin decimated meshes (scene sync)
            step("lod", sys.modules["worldkit.agents"].apply_lod, sc)
        except Exception as e:                    # noqa: BLE001
            print(f"[render] agent LOD skipped ({type(e).__name__}: {e})", flush=True)
    if quality.startswith("gpu") and "worldkit.modeling" in sys.modules:
        try:                                      # placed approved assets: LOD by on-screen size
            step("asset_lod", sys.modules["worldkit.modeling"].apply_lod, sc)
        except Exception as e:                    # noqa: BLE001
            print(f"[render] asset LOD skipped ({type(e).__name__}: {e})", flush=True)
    if quality.startswith("gpu") and os.environ.get("WORLDKIT_FREEZE", "1") != "0":
        from worldkit import gpu                  # no per-frame CPU work that would leave the GPU idle
        step("freeze", gpu.freeze_for_gpu, sc)
    r = sc.render
    pattern = os.environ.get("WORLDKIT_FRAME_PATTERN", os.path.join(out, "frames", "f_####"))
    os.makedirs(os.path.dirname(pattern), exist_ok=True)
    r.filepath = pattern
    r.use_file_extension = True
    r.image_settings.file_format = "PNG"
    r.use_overwrite = False          # skip finished frames (resume)
    r.use_placeholder = True         # claim a frame before rendering it (parallel jobs)
    try:
        from worldkit import assets
        cp = step("credits", assets.write_credits, out, sc)
        if cp:
            print("CREDITS", cp, flush=True)
    except Exception as e:
        print(f"[render] credits not written ({type(e).__name__}: {e})", flush=True)
    try:
        from worldkit import track
        tp = step("tracks", track.write, out, sc)
        if tp:
            print("TRACKS", tp, flush=True)
    except Exception as e:
        print(f"[render] tracks not written ({type(e).__name__}: {e})", flush=True)
    try:
        from worldkit import passes                 # control passes for the AI realism pass (post/realism.py)
        pp = step("passes", passes.write, out, sc)
        if pp:
            print("PASSES", pp, flush=True)
    except Exception as e:
        print(f"[render] passes.json not written ({type(e).__name__}: {e})", flush=True)
    if os.environ.get("WORLDKIT_SCENEQA", "1") != "0":
        try:                                            # dailies by numbers: floating people, placeholders, leaks
            from worldkit import sceneqa
            rep = step("sceneqa", sceneqa.run, sc, log=lambda m: print(m, flush=True))
            print("SCENEQA", sceneqa.write(out, rep), flush=True)
        except Exception as e:
            print(f"[render] sceneqa skipped ({type(e).__name__}: {e})", flush=True)
    if os.environ.get("WORLDKIT_FINGERPRINT") == "1":
        from worldkit import fingerprint                # compare builds without rendering (refactors)
        print("FINGERPRINT", step("fingerprint", fingerprint.write, out, sc), flush=True)
    if prof is not None:
        prof.disable()
        _write_profile(prof, out)
    deps = datadeps.stop()
    datadeps.check_partial(deps)                 # a machine that pulled a plan: data outside it -> pull all, rerun
    bpy.ops.file.make_paths_absolute()
    blend = os.path.join(out, "scene.blend")
    step("save", bpy.ops.wm.save_as_mainfile, filepath=blend, compress=False)
    vram = {}
    if r.engine == "CYCLES" and os.environ.get("WORLDKIT_VRAM_ESTIMATE", "1") != "0":
        try:                                     # bookkeeping for scripts/gpuplan.py: renders per card, parallel shots
            mb, bd, ram = step("vram", estimate_vram, sc, assume_gpu=True if quality.startswith("gpu") else None)
            vram = {"vram_estimate_mb": mb, "vram_breakdown": bd, "ram_estimate_mb": ram}
            print("VRAM", json.dumps({"estimate_mb": mb, **{k: v for k, v in bd.items() if k.endswith("_mb")}}),
                  flush=True)
        except Exception as e:
            print(f"[render] VRAM estimate skipped ({type(e).__name__}: {e})", flush=True)
    meta = {"scene": os.path.abspath(scene_path), "quality": quality, "args": args,
            "frame_start": sc.frame_start, "frame_end": sc.frame_end, "frame_step": sc.frame_step,
            "fps": sc.render.fps, "engine": r.engine, "res": [r.resolution_x, r.resolution_y],
            "samples": getattr(sc.cycles, "samples", None) if r.engine == "CYCLES" else None,
            "pattern": pattern, "build_s": round(time.time() - t0, 1), "build_steps": steps, **vram,
            "data_inputs": deps["units"], "data_listed": deps["listed"], "data_missing": deps["missing"],
            "data_paths": deps["paths"]}
    if sc.get("wk_loop"):                            # a seamless loop: the post wraps its in-betweens and shutter
        meta["loop"] = json.loads(sc["wk_loop"])
    mb_mode = sc.get("wk_motion_blur", "render" if r.use_motion_blur else "off")
    meta["motion_blur"] = r.use_motion_blur           # False: the post passes add the shutter (post/retime.py)
    meta["motion_blur_mode"] = mb_mode
    meta["shutter"] = float(sc.get("wk_shutter", 180.0)) if mb_mode == "post" else 0.0 if mb_mode == "off" \
        else round(r.motion_blur_shutter * 360.0, 1)
    if mb_mode == "post" and sc.get("wk_shutter_curve"):
        meta["shutter_curve"] = json.loads(sc["wk_shutter_curve"])
    try:                                         # what the build depended on: lets look/preview/final share it
        meta.update(_build_key(mod, scene_path, args, quality))
    except Exception as e:
        print(f"[render] build key not written ({type(e).__name__}: {e})", flush=True)
    try:
        import resource
        meta["build_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except Exception:
        pass
    if vram:
        try:                                     # a measured peak from an earlier run of this shot beats the estimate
            sys.path.insert(0, os.path.join(REPO, "scripts"))
            import gpuplan
            gpuplan.calibrate(meta, out)
        except Exception as e:
            print(f"[render] VRAM history not read ({type(e).__name__}: {e})", flush=True)
    with open(os.path.join(out, "scene.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("BUILD", json.dumps(meta), flush=True)


def device(scale=None):
    from worldkit import gpu
    sc = bpy.context.scene
    if sc.render.engine == "CYCLES" and sc.cycles.device == "GPU":
        if gpu.require_gpu() is None:      # CPU on purpose (WORLDKIT_ALLOW_CPU=1)
            sc.cycles.device = "CPU"
    elif sc.render.engine == "CYCLES" and sc.cycles.device == "CPU" and os.environ.get("WORLDKIT_ALLOW_CPU") != "1":
        # a scene built on a CPU-only machine (job.py --build-only) renders on this machine's GPU, with the GPU-side
        # settings the build could not set there (compositor and denoiser on the GPU, full GI)
        from worldkit import finish
        if finish.enable_gpu():
            sc.cycles.device = "GPU"
            if hasattr(sc.render, "compositor_device"):
                sc.render.compositor_device = "GPU"
            if hasattr(sc.cycles, "denoising_use_gpu"):
                sc.cycles.denoising_use_gpu = True
            sc.cycles.use_fast_gi = False
            print("[render] scene built on a CPU machine: rendering on the GPU", flush=True)
    rq = os.environ.get("WORLDKIT_RENDER_QUALITY")
    if rq:
        render_quality(sc, rq)
    if os.environ.get("WORLDKIT_RENDER_VARIANT"):           # scripts/variants.py: one cost-breakdown variant
        variant(sc, os.environ["WORLDKIT_RENDER_VARIANT"])
        # every timed frame is rendered (the .blend's no-overwrite + placeholders skipped the base frame the
        # warm-up had written: a 2.3 s "render", 2026-12-07)
        sc.render.use_overwrite, sc.render.use_placeholder = True, False
    if scale:
        sc.render.resolution_percentage = int(scale)


def variant(sc, spec):
    """Render-time variants for a cost breakdown (scripts/variants.py, WORLDKIT_RENDER_VARIANT): what a frame's GPU
    time is spent on, measured instead of guessed (2026-12-07: a 70 s loop measured 32 s per final frame, 18 h, and
    nothing said why). Names joined by "+" (scripts/variants.py VARIANTS lists them):
      base         as built
      no_volumes   every material's and the world's Volume output unplugged (haze, mist, fog, shafts)
      fast         the gpu_fast preset's samples, noise threshold, bounces and clamps
      few_bounces  max 6, diffuse 2, glossy 2, transmission 4, no volume bounce
      no_denoise   the denoiser off (its share of the frame)"""
    for v in [x for x in (spec or "").split("+") if x and x != "base"]:
        if v == "no_volumes":
            # a volume-only material (haze, mist: a box filling a room) left with no shader renders as an opaque
            # black box (2026-12-07: the first breakdown timed black rooms), so its objects are hidden; a material
            # that also has a surface (absorbing glass, water) keeps the surface
            only, n = set(), 0
            for idb in list(bpy.data.materials) + list(bpy.data.worlds):
                nt = getattr(idb, "node_tree", None) if getattr(idb, "use_nodes", False) else None
                for node in (nt.nodes if nt else ()):
                    if node.type in ("OUTPUT_MATERIAL", "OUTPUT_WORLD") and "Volume" in node.inputs:
                        if node.inputs["Volume"].links and isinstance(idb, bpy.types.Material) and \
                                not node.inputs["Surface"].links:
                            only.add(idb.name)
                            continue
                        for link in list(node.inputs["Volume"].links):
                            nt.links.remove(link)
                            n += 1
            hid = 0
            for ob in sc.objects:
                mats = [s.material for s in getattr(ob, "material_slots", ()) if s.material]
                if mats and all(m.name in only for m in mats) and not ob.hide_render:
                    ob.hide_render = True
                    hid += 1
            print(f"VARIANT no_volumes: {hid} volume-only object(s) hidden, {n} volume output(s) unplugged", flush=True)
        elif v == "fast":
            render_quality(sc, "gpu_fast")
        elif v == "few_bounces":
            c = sc.cycles
            c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 6, 2, 2, 4
            c.volume_bounces = 0
        elif v == "no_denoise":
            sc.cycles.use_denoising = False
        else:
            raise ValueError(f"render variant {v!r}: base, no_volumes, fast, few_bounces or no_denoise")
    print("VARIANT", spec or "base", flush=True)


def look_pass(sc):
    """--look: a fast art-direction pass, applied at render time (after the render quality): ~360x640 (33 % of
    1080x1920, WORLDKIT_LOOK_SCALE), 16 samples (WORLDKIT_LOOK_SPP) clamped without adaptive stop + OIDN denoiser,
    no motion blur."""
    r = sc.render
    pct = float(os.environ.get("WORLDKIT_LOOK_SCALE", "33"))          # of a 1080x1920 frame
    r.resolution_percentage = max(5, min(100, round(pct * 1920 / max(r.resolution_x, r.resolution_y))))
    r.use_motion_blur = False
    spp = int(os.environ.get("WORLDKIT_LOOK_SPP", "16"))
    if r.engine == "CYCLES":
        c = sc.cycles
        c.samples = spp
        c.use_adaptive_sampling = False                   # every pixel gets all its samples (no early stop)
        c.sample_clamp_indirect = 1.0                     # no fireflies (single white pixels) at low sample counts
        c.use_denoising = True
        if hasattr(c, "denoiser"):
            c.denoiser = "OPENIMAGEDENOISE"
        if hasattr(c, "denoising_input_passes"):
            c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(c, "denoising_prefilter"):
            c.denoising_prefilter = "ACCURATE"
    elif hasattr(sc, "eevee"):
        sc.eevee.taa_render_samples = spp
    print("LOOK", f"{r.resolution_x * r.resolution_percentage // 100}x{r.resolution_y * r.resolution_percentage // 100}",
          f"{spp} spp, denoised, no motion blur", flush=True)


def degrade(sc, level):
    """Out-of-memory fallback (scripts/gpuplan.py DEGRADE): 1 = Simplify texture limit 2048, 2 = 1024, 3 = 1024 and a
    quarter of the samples. Never loosens a stricter limit the scene already has."""
    if level <= 0:
        return
    r = sc.render
    want = 2048 if level == 1 else 1024
    if sc.render.engine == "CYCLES":
        c = sc.cycles
        cur = getattr(c, "texture_limit_render", "OFF")
        if not r.use_simplify or cur == "OFF" or int(cur) > want:
            c.texture_limit_render = str(want)
        if level >= 3:
            c.samples = max(1, c.samples // 4)
    r.use_simplify = True
    print("DEGRADE", level, f"texture limit {want}" + (", 1/4 samples" if level >= 3 else ""), flush=True)


# Noise ladder: a frame the denoiser left speckled (isolated pixels, worldkit.imagestats.speckle) is rendered again a
# rung cleaner, the shot's later frames keep that rung, and after a run of clean frames the shot tries one rung lower
# (imagestats.noise_ladder). 2026-12-03 preview: 4-20 % salt-and-pepper on shots Q B E F J that no static setting had
# removed. WORLDKIT_SPECKLE_MAX (%, 0.5) is the limit, WORLDKIT_NOISE_LADDER=0 turns it off, finish.NOISE_MAX_RUNG
# (per quality) or WORLDKIT_NOISE_MAX_RUNG caps it. Rungs, cheapest first (2026-12-04: with samples first, shot B
# rendered 118 frames at 4x samples, 127 s each), each on top of the previous one:
#   1  the compositor's Despeckle on the final image (isolated pixels replaced by their neighbourhood): ~free
#   2  2 x samples, no early adaptive stop (min samples = samples), indirect clamp <= 1
#   3  4 x the base samples, direct clamp <= 4, volume step rate halved (finer volume sampling)
NOISE_RUNGS = 3


def noise_rung(sc, rung, base_samples):
    """Set noise rung `rung` on a Cycles scene, up or down, from its settings before any rung (rung 0 restores them);
    returns a short description."""
    if sc.render.engine != "CYCLES":
        return ""
    c = sc.cycles
    if "wk_noise_base" not in sc:
        sc["wk_noise_base"] = {"samples": c.samples, "min": c.adaptive_min_samples, "ci": c.sample_clamp_indirect,
                               "cd": c.sample_clamp_direct, "vs": c.volume_step_rate}
    b = dict(sc["wk_noise_base"])
    c.samples, c.adaptive_min_samples = b["samples"], b["min"]
    c.sample_clamp_indirect, c.sample_clamp_direct, c.volume_step_rate = b["ci"], b["cd"], b["vs"]
    did = [despeckle(sc) if rung >= 1 else remove_despeckle(sc)]
    if rung >= 2:
        spp = max(b["samples"], base_samples * (4 if rung >= 3 else 2))
        c.samples = spp
        c.adaptive_min_samples = spp                           # no early adaptive stop
        c.sample_clamp_indirect = min(b["ci"] or 1e9, 1.0)
        did.append(f"{spp} spp, no early stop, indirect clamp {c.sample_clamp_indirect:g}")
    if rung >= 3:
        c.sample_clamp_direct = min(b["cd"] or 1e9, 4.0)
        c.volume_step_rate = max(0.25, b["vs"] * 0.5)
        did.append(f"direct clamp {c.sample_clamp_direct:g}, volume step x{c.volume_step_rate:g}")
    return ", ".join(d for d in did if d) or "base settings"


def remove_despeckle(sc):
    """Take out the Despeckle node despeckle() added, relinking around it. Returns a description ("" if none)."""
    nt = sc.node_tree if sc.use_nodes else None
    nodes = [n for n in (nt.nodes if nt else []) if n.get("wk_despeckle")]
    for dn in nodes:
        src = dn.inputs["Image"].links[0].from_socket if dn.inputs["Image"].is_linked else None
        dests = [lk.to_socket for lk in dn.outputs["Image"].links]
        nt.nodes.remove(dn)
        if src is not None:
            for d in dests:
                nt.links.new(src, d)
    return "no despeckle" if nodes else ""


def despeckle(sc, threshold=0.5, neighbor=0.5):
    """A Despeckle node right before the Composite output (once). Returns a description."""
    sc.use_nodes = True
    nt = sc.node_tree
    if any(n.get("wk_despeckle") for n in nt.nodes):
        return "despeckle"
    comp = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeComposite"), None)
    if comp is None or not comp.inputs["Image"].is_linked:
        return "despeckle skipped (no composite)"
    src = comp.inputs["Image"].links[0].from_socket
    dn = nt.nodes.new("CompositorNodeDespeckle")
    dn["wk_despeckle"] = True
    dn.inputs[0].default_value = 1.0
    dn.threshold, dn.threshold_neighbor = threshold, neighbor
    nt.links.new(src, dn.inputs["Image"])
    nt.links.new(dn.outputs["Image"], comp.inputs["Image"])
    for vw in (n for n in nt.nodes if n.bl_idname == "CompositorNodeViewer"):
        if vw.inputs[0].is_linked and vw.inputs[0].links[0].from_socket == src:
            nt.links.new(dn.outputs["Image"], vw.inputs[0])
    return "despeckle"


def frame_speckle(path):
    """(bright %, dark %) isolated pixels of a saved frame, or None when it cannot be read."""
    try:
        import numpy as np
        from worldkit import imagestats
        im = bpy.data.images.load(path, check_existing=False)
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        return imagestats.speckle(a.reshape(h, w, 4)[::-1, :, :3] * 255.0)
    except Exception as e:                                # noqa: BLE001
        print(f"[noise] frame not measured ({type(e).__name__}: {e})", flush=True)
        return None


def worker(argv):
    """One render worker: one frame at a time from the shot's queue (scripts/gpuplan.py worker_loop)."""
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
    k, log, level = int(opt("--id", "0")), opt("--log"), int(opt("--level", "0"))
    device(opt("--scale"))
    sc = bpy.context.scene
    if "--look" in argv:
        look_pass(sc)
    degrade(sc, level)
    r = sc.render
    r.use_overwrite, r.use_placeholder = True, False      # the queue's claims replace Blender's placeholders
    marks = {}

    def mark(name):
        def h(*_a):
            marks[name] = time.time()
        return h
    for name in ("pre", "post", "write"):                  # render_pre / render_post / render_write timestamps
        getattr(bpy.app.handlers, f"render_{name}").append(mark(name))

    ladder = os.environ.get("WORLDKIT_NOISE_LADDER", "1") != "0" and r.engine == "CYCLES" and "--look" not in argv
    limit = float(os.environ.get("WORLDKIT_SPECKLE_MAX", "0.5"))
    base_spp = sc.cycles.samples if r.engine == "CYCLES" else 0
    from worldkit import finish
    top = int(os.environ.get("WORLDKIT_NOISE_MAX_RUNG") or
              finish.NOISE_MAX_RUNG.get(os.environ.get("WORLDKIT_QUALITY", ""), NOISE_RUNGS))
    top = max(0, min(top, NOISE_RUNGS))
    ladder = ladder and top > 0
    noise = {"rung": 0}
    start = int(os.environ.get("WORLDKIT_NOISE_START", "0") or 0) if ladder else 0
    if start > 0:                                        # the rung this shot needed last run (job.json noise_rung)
        noise["rung"] = min(start, top)
        print(f"NOISE start at rung {noise['rung']}: {noise_rung(sc, noise['rung'], base_spp)}", flush=True)

    def render(f):
        marks.clear()
        sc.frame_start = sc.frame_end = f                  # Blender's own animation path (as -a), for this frame
        sc.frame_step = 1
        if not ladder:
            bpy.ops.render.render(animation=True)
            return dict(marks)
        from worldkit import imagestats
        path = sc.render.frame_path(frame=f)

        def measure():
            sp = frame_speckle(path)
            return None if sp is None else sum(sp)
        extra = imagestats.noise_ladder(lambda: bpy.ops.render.render(animation=True), measure,
                                        lambda rung: noise_rung(sc, rung, base_spp), noise, limit, top,
                                        log=lambda m: print(f"{m} (frame {f})", flush=True))
        out = dict(marks)
        if extra:
            out["extra"] = extra
        return out
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import gpuplan
    out = os.path.dirname(os.path.abspath(bpy.data.filepath))
    rc = gpuplan.worker_loop(out, k, render, log, level)
    sys.stdout.flush()
    gpuplan._flush_c()
    os._exit(rc)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "build":
        try:
            build(argv[1], argv[2], argv[3], argv[4:])
        except BaseException:                      # Blender would exit 0 after a script error: make it fail
            import traceback
            traceback.print_exc()
            print("BUILD FAILED", flush=True)
            sys.stdout.flush()
            os._exit(1)
    elif argv and argv[0] == "worker":
        try:
            worker(argv[1:])
        except BaseException:                      # a script error must not look like a finished worker
            import traceback
            traceback.print_exc()
            print("WORKER FAILED", flush=True)
            sys.stdout.flush()
            os._exit(1)
    elif argv and argv[0] == "device":
        # Blender runs this script where --python appears, then its own -s/-e/-a flags
        device(argv[1] if len(argv) > 1 and argv[1].isdigit() else None)
    else:
        raise SystemExit("usage: render.py -- build SCENE.py OUT QUALITY [args] | worker --id K --log LOG [--level L] "
                         "[--scale PCT] [--look] | device [SCALE]")
