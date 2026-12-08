"""Clay previz: the whole film as grey shapes, no colour, no materials, to judge layout, scale, camera and pacing
before any art (Workbench: seconds per frame on a laptop iGPU, no path tracing).

    from worldkit import previz
    previz.clay(scene, percent=50)                 # Workbench, one clay colour, studio light, cavity + shadows
    previz.output(scene, "OUT/previz/f_")          # PNG frames (encode with ffmpeg afterwards)

Everything a shot builds (materials, lights, volumes) is ignored by Workbench, so the same scene renders as clay
without changes; `clay` only touches render settings.
"""


def clay(scene, percent=50, cavity=True, shadows=True, outline=True, colour=(0.72, 0.72, 0.70), samples=8,
         light_direction=(0.4, -0.35, 0.85)):
    """Workbench clay look on `scene`: one colour for everything (SINGLE), studio light, cavity (crease shading),
    soft shadows from `light_direction`, object outlines, `samples` anti-aliasing passes, resolution `percent`."""
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "SINGLE"
    sh.single_color = colour
    sh.show_cavity = cavity
    if cavity:
        sh.cavity_type = "BOTH"
    sh.show_shadows = shadows
    sh.shadow_intensity = 0.55
    sh.show_object_outline = outline
    scene.display.light_direction = light_direction
    scene.display.render_aa = {1: "OFF", 5: "5", 8: "8", 11: "11", 16: "16", 32: "32"}.get(samples, "8")
    scene.render.resolution_percentage = percent
    scene.view_settings.view_transform = "Standard"
    return scene


def output(scene, prefix, every=1):
    """PNG frames to `prefix`####.png, every `every`-th frame (scene.frame_step)."""
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = prefix
    scene.frame_step = max(1, int(every))
    return prefix
