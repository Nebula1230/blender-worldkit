"""Render presets (CPU laptop or GPU) and a cheap cinematic look, inside Blender.

    from worldkit import finish
    finish.render_preset(scene, "final")            # CPU: 720x1280, every 2nd frame, tuned Eevee
    finish.render_preset(scene, "gpu_final")        # GPU: 1080x1920, every frame, Cycles 128 spp
    finish.render_preset(scene, "gpu_max", displacement=True)   # GPU, everything on (see below)
    finish.handheld(cam, "INVESTIGATION", 0.5)      # real recorded camera shake (Camera Shakify)
    finish.look(scene, haze=0.3, bloom=0.4, dispersion=0.01)

Pair with post/reelpost.py, which interpolates the skipped frames (RIFE on the Intel
GPU), upscales to 1080x1920 and adds grain/vignette/grade in ffmpeg (GPU renders: --step 1).

Compositing order follows the art-direction rules: exposure → grade → glare (sparingly) →
vignette (done in post), mist-pass haze that never touches the sky.
"""
import addon_utils
import bpy

from . import config

PRESETS = {
    #            res (w, h)     step  eevee samples  cycles samples
    "preview": ((360, 640),     2,    8,             8),
    "final":   ((720, 1280),    2,    32,            24),
    "hero":    ((1080, 1920),   1,    64,            64),
    # GPU presets (Cycles on OptiX/CUDA/HIP/oneAPI): full resolution, every frame
    # full resolution: a preview frame costs ~10 s of CPU (animation + scene sync) and 0.6 s of GPU at 540x960;
    # 4x the pixels keeps the paid GPU busy (~2.4 s) for ~+20 % per frame and audits at the real resolution
    "gpu_preview": ((1080, 1920), 1,   16,            32),
    "gpu_final":   ((1080, 1920), 1,   64,            128),
    "gpu_fast":    ((1080, 1920), 1,   64,            64),     # gpu_final at ~60 % of the time (OIDN cleans the rest)
    "gpu_hero":    ((2160, 3840), 1,   128,           256),
    "gpu_max":     ((1080, 1920), 1,   128,           512),
    # the guide for the AI realism pass (post/realism.py): it works at 720x1280 and 16 fps, regenerates the picture at
    # 25-70 % strength and is scaled back up at assembly (reelpost.py render --size 1080x1920), so pixels finer than
    # 720 wide and grain finer than its denoise never reach the phone (2026-12-04: the pyramid final spent 7.9 h at
    # 1080, 4k textures and 256-512 spp on frames the realism pass then redrew)
    "gpu_guide":   ((720, 1280),  1,   16,            48),
}

# GPU path-tracing settings per preset: adaptive-sampling noise threshold (lower = cleaner, slower;
# the sample count is only a ceiling), volume bounces (sun shafts / dust need >= 1), and the
# light-path depth. Values for the CPU fallback are in render_preset().
GPU_TUNING = {
    #               noise   volume  max  diffuse  glossy  transmission
    "gpu_preview": (0.05,   1,      8,   3,       3,      4),
    "gpu_final":   (0.03,   1,      12,  4,       4,      8),
    "gpu_fast":    (0.05,   1,      10,  4,       3,      8),
    "gpu_hero":    (0.02,   2,      12,  4,       4,      8),
    "gpu_max":     (0.01,   2,      16,  6,       6,      12),
    "gpu_guide":   (0.05,   1,      8,   3,       3,      4),
}

# Against single bright / dark pixels (fireflies, salt-and-pepper in haze, water and shadows) that OIDN keeps:
# indirect light clamp, and a minimum sample count before adaptive sampling may stop a pixel.
GPU_CLEAN = {
    #               clamp_indirect  adaptive_min_samples
    "gpu_preview": (2.0,            16),
    "gpu_fast":    (5.0,            24),
    "gpu_final":   (6.0,            32),
    "gpu_hero":    (8.0,            48),
    "gpu_max":     (10.0,           64),
    "gpu_guide":   (2.0,            16),
}

# Texture cap per quality (Cycles Simplify, render time only): a 540-px-wide preview never shows more than 2k of a
# texture; 4k textures made each preview render worker take 18-19 GB of a 22 GB L4, so one worker ran alone and the
# GPU sat at 5-29 % waiting for the CPU (2026-12-03). Finals keep every texel. Never loosens a stricter cap.
TEXTURE_LIMIT = {"gpu_preview": "2048", "gpu_guide": "2048", "preview": "2048", "look": "1024"}


# Render-time detail per quality (render_preset at build, render.render_quality when a build is reused): micropolygon
# size in pixels for adaptive subdivision (x the scene's own wk_dicing_scale), and the volumes' ray-march step
# multiplier and step cap. Built geometry never depends on them, so a preview and a final can share one build.
DICING_RATE = {"gpu_preview": 2.0, "gpu_guide": 2.0}                       # others: 1.0
VOLUME_QUALITY = {"gpu_preview": (1.875, 128), "gpu_guide": (1.875, 128)}   # (step rate x, max steps); others: (1.0, 256)

# The render workers' noise ladder (worldkit/render.py) stops at this rung per quality (others: every rung). A guide
# keeps rung 1, the despeckle filter, nearly free: the realism pass redraws what more samples would clean.
NOISE_MAX_RUNG = {"gpu_guide": 1}


def gpu_clean(c, quality):
    """Apply GPU_CLEAN[quality] to scene.cycles `c` (its samples already set): at build (render_preset) and when a
    build renders at another quality (render.render_quality). No-op for a quality without an entry."""
    if quality not in GPU_CLEAN:
        return
    clamp, min_spp = GPU_CLEAN[quality]
    c.sample_clamp_indirect = clamp
    # direct light too: sun and sky glints on glossy water/metal at low sample counts leave isolated bright
    # (blue-sky) pixels that OIDN keeps; a high direct clamp only trims those outliers
    c.sample_clamp_direct = max(8.0, clamp * 3.0)
    c.adaptive_min_samples = min(min_spp, c.samples)
    if hasattr(c, "denoising_prefilter"):
        c.denoising_prefilter = "ACCURATE"


def render_detail(scene, quality):
    """Apply DICING_RATE / VOLUME_QUALITY for `quality` (Cycles). Returns (dicing_rate, step_rate, max_steps)."""
    if scene.render.engine != "CYCLES":
        return None
    c = scene.cycles
    c.dicing_rate = DICING_RATE.get(quality, 1.0) * float(scene.get("wk_dicing_scale", 1.0))
    c.volume_step_rate, c.volume_max_steps = VOLUME_QUALITY.get(quality, (1.0, 256))
    return c.dicing_rate, c.volume_step_rate, c.volume_max_steps


def texture_limit(scene, quality):
    """Apply TEXTURE_LIMIT[quality]; a quality without one lifts a cap this function set (a preview build rendered
    as a final), never the scene's own. Returns the limit in force ("OFF" when none)."""
    if scene.render.engine != "CYCLES":
        return "OFF"
    c = scene.cycles
    want = TEXTURE_LIMIT.get(quality)
    cur = getattr(c, "texture_limit_render", "OFF")
    if want:
        if not scene.render.use_simplify or cur == "OFF" or int(cur) > int(want):
            scene.render.use_simplify = True
            c.texture_limit_render = want
            scene["wk_texture_limit"] = want
        return c.texture_limit_render
    if scene.get("wk_texture_limit") and cur == scene["wk_texture_limit"]:
        c.texture_limit_render = "OFF"
        del scene["wk_texture_limit"]
    return getattr(c, "texture_limit_render", "OFF")


GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")


def enable_gpu(prefer=GPU_BACKENDS):
    """Switch Cycles to the best available GPU backend; returns (backend, [device names]) or None.

    Works headless (`blender -b`) on cloud machines: RTX cards → OPTIX, AMD → HIP, Intel Arc →
    ONEAPI. Integrated Iris Xe is not supported by Cycles GPU (returns None → stay on CPU).
    """
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in prefer:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            return backend, [d.name for d in gpus]
    prefs.compute_device_type = "NONE"
    return None


from .camera import POST_BLUR, SHUTTER_DEG, motion_blur_mode  # noqa: E402,F401  (the blur rule, pure Python)


def render_preset(scene, quality="final", engine=None, vertical=True, motion_blur="auto",
                  noise_threshold=None, displacement=False):
    """Resolution, frame step and sampling: laptop presets (Eevee) or gpu_* presets (Cycles).

    frame_step 2 = render every second frame; reelpost.py restores them with RIFE.
    gpu_* presets default to Cycles on the GPU and REFUSE to fall back to the CPU silently
    (worldkit.gpu.require_gpu; set WORLDKIT_ALLOW_CPU=1 to test a GPU scene on a laptop).
    motion_blur: "auto" (post for POST_BLUR qualities, else Cycles), True/"render", "post", False/"off"; the mode is
    kept on the scene (wk_motion_blur, wk_shutter in degrees) and written to OUT/scene.json for the post passes.
    noise_threshold: override the adaptive-sampling threshold (GPU_TUNING).
    displacement: Cycles experimental feature set, so objects passed to adaptive_subdivision()
    get true micro-displacement from their material's Displacement output.
    Returns the frame step.
    """
    if engine is None:
        engine = "CYCLES" if quality.startswith("gpu") else "EEVEE"
    (w, h), step, ee_samples, cy_samples = PRESETS[quality]
    r = scene.render
    r.resolution_x, r.resolution_y = (w, h) if vertical else (h, w)
    r.resolution_percentage = 100
    scene.frame_step = step
    mode = motion_blur_mode(quality, motion_blur)
    r.use_motion_blur = mode == "render"
    r.motion_blur_shutter = SHUTTER_DEG / 360.0
    scene["wk_motion_blur"] = mode
    scene["wk_shutter"] = SHUTTER_DEG if mode != "off" else 0.0
    r.use_persistent_data = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "AgX"
    if engine == "EEVEE":
        r.engine = "BLENDER_EEVEE_NEXT"
        e = scene.eevee
        e.taa_render_samples = ee_samples
        e.use_raytracing = False          # screen-space GI only: big win on iGPU
        e.use_shadows = True
        e.shadow_ray_count = 1
        e.shadow_step_count = 4
        e.volumetric_tile_size = "8"
        e.volumetric_samples = 32
        if hasattr(e, "motion_blur_steps"):
            e.motion_blur_steps = 1
    else:
        r.engine = "CYCLES"
        c = scene.cycles
        gpu = None
        if quality.startswith("gpu"):
            from . import gpu as gpu_mod
            gpu = gpu_mod.require_gpu()
        c.device = "GPU" if gpu else "CPU"
        if gpu:
            print("[finish] Cycles on", gpu.get("backend"), ", ".join(gpu.get("devices") or []), flush=True)
            # Both default to the CPU in 4.5: at 1080x1920 the compositor (haze, bloom, lens)
            # and OIDN then leave the GPU idle for most of each frame.
            if hasattr(r, "compositor_device"):
                r.compositor_device = "GPU"
            if hasattr(c, "denoising_use_gpu"):
                c.denoising_use_gpu = True
        c.samples = cy_samples
        c.use_adaptive_sampling = True
        c.use_denoising = True
        c.denoiser = "OPENIMAGEDENOISE"   # also GPU-accelerated on RTX/Arc in 4.x
        if hasattr(c, "denoising_input_passes"):
            c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.use_light_tree = True
        texture_limit(scene, quality)
        if quality in GPU_TUNING:
            noise, vol, mx, dif, glo, tra = GPU_TUNING[quality]
        else:
            noise, vol, mx, dif, glo, tra = 0.05, 0, 6, 2, 2, 4
        c.adaptive_threshold = noise if noise_threshold is None else noise_threshold
        gpu_clean(c, quality)
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = mx, dif, glo
        c.transmission_bounces, c.volume_bounces, c.transparent_max_bounces = tra, vol, 16
        c.blur_glossy = 1.0                       # filter glossy: no fireflies from sun glints
        c.caustics_reflective = c.caustics_refractive = False
        c.use_fast_gi = not gpu          # full GI when a GPU can afford it
        c.fast_gi_method = "REPLACE"
        c.ao_bounces_render = 1
        if displacement:
            c.feature_set = "EXPERIMENTAL"
            c.offscreen_dicing_scale = 8.0       # coarse dicing outside the camera view
            c.max_subdivisions = 12
        render_detail(scene, quality)            # micropolygon size in pixels (DICING_RATE), volume steps
        if not gpu:
            c.dicing_rate *= 2.0
    return step


def adaptive_subdivision(obj, dicing_rate=1.0):
    """True micro-displacement on `obj` (Cycles, needs render_preset(..., displacement=True)).

    Adds a Subdivision Surface modifier last and turns on adaptive subdivision, so the mesh is
    diced to ~dicing_rate pixels where the camera sees it. The material must drive its
    Displacement output (polyhaven.material(..., displacement=0.1)).
    """
    sub = next((m for m in obj.modifiers if m.type == "SUBSURF"), None)
    if sub is None:
        sub = obj.modifiers.new("adaptive", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels, sub.render_levels = 0, 1      # Cycles dices it itself; keep Blender's own evaluation light
    if hasattr(obj, "cycles"):
        obj.cycles.use_adaptive_subdivision = True
        obj.cycles.dicing_rate = dicing_rate
    for m in obj.data.materials if obj.type == "MESH" else []:
        if m is not None:
            m.displacement_method = "BOTH"
    return sub


def handheld(cam, kind="INVESTIGATION", influence=0.5, scale=1.0, speed=1.0):
    """Add a Camera Shakify shake (real recorded camera motion) to camera object `cam`.

    kinds: INVESTIGATION (slow handheld), THE_CLOSEUP, THE_WEDDING, WALK_TO_THE_STORE,
    HANDYCAM_RUN, OUT_CAR_WINDOW. Influence 0.3-0.6 reads as a real operator; 1.0 is shaky.
    """
    import importlib
    mod = config.ext_module("camera_shakify")
    try:
        addon_utils.enable(mod, default_set=True)
        rebuild_camera_shakes = importlib.import_module(mod).rebuild_camera_shakes
    except Exception as e:                      # optional: a steady camera beats a failed render
        print(f"[finish] handheld skipped: Camera Shakify unavailable ({type(e).__name__}: {e})", flush=True)
        return None
    shake = cam.camera_shakes.add()
    shake.shake_type = kind
    shake.influence, shake.scale, shake.speed = influence, scale, speed
    with bpy.context.temp_override(active_object=cam, object=cam):
        rebuild_camera_shakes(cam, bpy.context)
    return shake


def look(scene, haze=0.0, haze_color=(0.75, 0.78, 0.82), haze_start=5.0, haze_depth=120.0,
         bloom=0.0, dispersion=0.0, distortion=0.0, exposure=0.0):
    """Compositor finish: depth haze (mist pass, sky untouched), bloom, lens dispersion.

    haze 0..1 is the haze opacity at haze_start + haze_depth metres. Sky stays clean: the
    render uses a transparent film and the sky comes back from the Environment pass.
    """
    vl = scene.view_layers[0]
    scene.view_settings.exposure = exposure
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    out = nt.nodes.new("CompositorNodeComposite")
    viewer = nt.nodes.new("CompositorNodeViewer")
    img = rl.outputs["Image"]

    if haze > 0:
        scene.render.film_transparent = True
        vl.use_pass_mist = True
        vl.use_pass_environment = True
        w = scene.world
        w.mist_settings.start, w.mist_settings.depth = haze_start, haze_depth
        w.mist_settings.falloff = "QUADRATIC"
        fac = nt.nodes.new("CompositorNodeMath")
        fac.operation = "MULTIPLY"
        fac.inputs[1].default_value = haze
        nt.links.new(rl.outputs["Mist"], fac.inputs[0])
        mix = nt.nodes.new("CompositorNodeMixRGB")
        mix.inputs[2].default_value = (*haze_color, 1.0)
        nt.links.new(fac.outputs[0], mix.inputs["Fac"])
        nt.links.new(img, mix.inputs[1])
        # keep the objects' alpha so the haze only lands on geometry
        setalpha = nt.nodes.new("CompositorNodeSetAlpha")
        setalpha.mode = "REPLACE_ALPHA"
        nt.links.new(mix.outputs[0], setalpha.inputs["Image"])
        nt.links.new(rl.outputs["Alpha"], setalpha.inputs["Alpha"])
        over = nt.nodes.new("CompositorNodeAlphaOver")
        nt.links.new(rl.outputs["Env"], over.inputs[1])
        nt.links.new(setalpha.outputs[0], over.inputs[2])
        img = over.outputs[0]

    if bloom > 0:
        g = nt.nodes.new("CompositorNodeGlare")
        g.glare_type = "BLOOM" if "BLOOM" in [i.identifier for i in g.bl_rna.properties["glare_type"].enum_items] else "FOG_GLOW"
        g.quality = "MEDIUM"
        if "Strength" in g.inputs:
            g.inputs["Strength"].default_value = bloom
            if "Threshold" in g.inputs:
                g.inputs["Threshold"].default_value = 1.0
        else:
            g.mix = -1.0 + min(bloom, 1.0)
            g.threshold = 1.0
        nt.links.new(img, g.inputs["Image"])
        img = g.outputs["Image"]

    if dispersion > 0 or distortion != 0:
        ld = nt.nodes.new("CompositorNodeLensdist")
        ld.inputs["Distortion"].default_value = distortion
        ld.inputs["Dispersion"].default_value = dispersion
        if hasattr(ld, "use_fit"):
            ld.use_fit = True
        nt.links.new(img, ld.inputs["Image"])
        img = ld.outputs["Image"]

    nt.links.new(img, out.inputs["Image"])
    nt.links.new(img, viewer.inputs["Image"])
    return nt


def export_depth(scene, out_dir, near=0.5, far=60.0):
    """Also write a depth sequence (16-bit PNG, near = white) next to the beauty render.

    This is the control video for the AI realism pass (Wan VACE depth conditioning, see
    docs/gpu.md). Keep near/far constant for the whole shot and close to the real depth range:
    a badly set range makes the video model invent stripes and noise.
    Call after look(), which rebuilds the compositor.
    """
    vl = scene.view_layers[0]
    vl.use_pass_mist = True
    w = scene.world
    w.mist_settings.start, w.mist_settings.depth = near, far - near
    w.mist_settings.falloff = "LINEAR"
    scene.use_nodes = True
    nt = scene.node_tree
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"), None) \
        or nt.nodes.new("CompositorNodeRLayers")
    inv = nt.nodes.new("CompositorNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(rl.outputs["Mist"], inv.inputs[1])
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out_dir
    fo.format.file_format = "PNG"
    fo.format.color_mode = "BW"
    fo.format.color_depth = "16"
    fo.file_slots[0].path = "depth_"
    nt.links.new(inv.outputs[0], fo.inputs[0])
    return fo
