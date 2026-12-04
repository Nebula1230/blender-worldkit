"""The video spec schema: sections, their fields, types and defaults (pure Python).

    meta:      name, title, fps, length, out, formats: [{id, aspect, size, length, camera}]
    assets:    use (commercial | personal), licences (asset licences downloads may use), ai, items: [{name, licence, source, ai}]
    kits:      [egypt_ok, medieval_cairo] or {kit: {configure options}}
    plugins:   [plugins.py, ...]           project plug-in files (relative to the spec; ./plugins.py is found alone)
    vars:      free values for $vars.x references
    worlds:    {name: {doc, extends, steps, config, sky}}        named, reusable world recipes
    cast:      {name: {use: <plug-in>, ...}}                      pinned characters (carried; characters plug-ins)
    heroes:    {name: {builder, size, face, mark, focus, fstop, track}}
    shots:     [{id, span | dur, world, steps, camera, hero, cards, config, sky, quality, text, label, voice, sound,
                 transition, args}]
    pipeline:  {stages: [...], skip: [...]}                       carried in the project object (PIPELINE)
    post:      reel.json sections (narrator, voice, overlay, music, sound, mix, edit, grade, tools, frames, out_dir)
    render:    {quality: {preview, final, look}, preview_every, look_every, final_every, jobs, env, after,
                budget, final_without_realism}
    bundle:    make_bundle.py's section (files, dirs, map, licensed, private, exclude; defaults fill the rest)

A step (in worlds.*.steps and shots[*].steps) is one of:
    - use: medieval_cairo.wall          # plug-in, then its parameters inline
      id: wall                          # optional result name (default: the plug-in name), "@wall" later
      stage: shot                       # optional: setup, shot, after_shot, after_camera, ground, water, detail,
      length: 12                        #   scatter, preset, atmosphere (default: the plug-in's own stage)
    - medieval_cairo.wall: {length: 12, id: wall}
    - sky.photo                         # no parameters
"""
from ..registry import P, STAGES

SECTIONS = ("version", "meta", "vars", "assets", "kits", "plugins", "worlds", "cast", "heroes", "shots", "pipeline",
            "post", "render", "bundle")

ASPECTS = {"9:16": [1080, 1920], "16:9": [1920, 1080], "1:1": [1080, 1080], "4:5": [1080, 1350], "4:3": [1440, 1080],
           "21:9": [2520, 1080]}

META = {"name": P("str", doc="video name (folders, files)"),
        "title": P("str", None, doc="display title"),
        "doc": P("str", None),
        "fps": P("int", 30, range=(1, 240)),
        "length": P("number", None, range=(0, None), doc="intended length (s); check warns when the shots disagree"),
        "out": P("str", None, doc="render output folder (default out/<name>)"),
        "formats": P("list", None, doc="[{id, aspect, size, length, camera}] (default one 9:16 reel)")}

FORMAT = {"id": P("str"), "aspect": P("str", "9:16"), "size": P("vec2", None), "length": P("any", None),
          "camera": P("dict", None, doc="per-format camera overrides (sensor fit, lens scale): carried")}

ASSETS = {"use": P("str", "commercial", choices=("commercial", "personal"),
                   doc="commercial: every plug-in, asset and model must allow commercial use"),
          "licences": P("list", ["cc0"], items="str", doc="licences downloads may use (WORLDKIT_ALLOW_LICENSES)"),
          "ai": P("bool", False, doc="AI-generated 3D allowed (WORLDKIT_ALLOW_AI)"),
          "items": P("list", [], doc="[{name, licence, source, ai}] assets and models the video uses")}

ASSET_ITEM = {"name": P("str"), "licence": P("str", None), "source": P("str", None), "ai": P("bool", False),
              "path": P("str", None), "doc": P("str", None)}

WORLD = {"doc": P("str", None), "extends": P("str", None), "steps": P("list", []), "config": P("dict", {}),
         "sky": P("str", None)}

HERO = {"name": P("str", None), "builder": P("str", None, doc="builder plug-in (kind builder)"),
        "params": P("dict", {}, doc="builder parameters"),
        "size": P("vec3", [1.3, 1.0, 0.85]), "face": P("str", "-Y", choices=("+X", "-X", "+Y", "-Y")),
        "mark": P("dict", None, doc="{strokes, colour, reveal, fill, aspect, wear, opacity}"),
        "focus": P("bool", True), "fstop": P("float", 4.0, range=(0.5, 64)), "track": P("str", "block"),
        "from": P("ref", None, doc="adopt an existing object (\"@wall.hero\") instead of building one"),
        "use": P("str", None, doc="(in a shot) the hero's name in heroes"), "doc": P("str", None)}

MARK = {"strokes": P("strokes", doc="a strokes plug-in name or a list of {line|arc|rounded_rect: [...], w}"),
        "colour": P("list", None), "reveal": P("vec2", None, doc="paint time window (s, reel clock)"),
        "fill": P("float", 0.86, range=(0.05, 1)), "aspect": P("float", 2.0, range=(0.1, 10)),
        "wear": P("float", 0.0, range=(0, 1)), "opacity": P("float", 0.93, range=(0, 1)),
        "image_size": P("vec2", None)}

SHOT = {"id": P("str"), "span": P("vec2", None, doc="[t0, t1] s on the reel clock"),
        "dur": P("number", None, range=(0, None), doc="instead of span: follows the previous shot"),
        "world": P("str", None), "steps": P("list", []), "camera": P("any", None),
        "hero": P("any", None), "cards": P("list", []), "config": P("dict", {}), "sky": P("str", None),
        "quality": P("any", None, doc="gpu preset, or {preview, final, look}"),
        "text": P("str", None), "label": P("str", None), "voice": P("any", None), "sound": P("list", []),
        "transition": P("any", None, doc="cut | flash | whip | ... or {type, dur}"),
        "args": P("list", [], items="str"), "doc": P("str", None), "beats": P("list", None)}

CARD = {"kind": P("str", "rim", choices=("rim", "fill", "kicker")), "subject": P("any", "@hero"),
        "strength": P("float", 1.0, range=(0, 100)), "size": P("float", None), "color": P("color", None),
        "follow": P("bool", False), "name": P("str", None), "frame": P("int", None)}

# worldkit.shot CONFIG keys (shot.py's docstring); others pass with a warning (new keys of a running helper)
CONFIG = {"sky": P("str", None), "handheld": P("float", None, range=(0, 2)), "handheld_kind": P("str", None),
          "handheld_scale": P("float", None), "handheld_speed": P("float", None),
          "clip_start": P("float", None, range=(0, None)), "clip_end": P("float", None, range=(0, None)),
          "lens": P("float", None, range=(1, 2000)), "fstop": P("float", None), "motion_blur": P("bool", None),
          "displacement": P("bool", None), "frame_window": P("vec2", None), "scatter": P("any", None),
          "dust": P("list", None), "atmosphere": P("any", None)}

PIPELINE = {"stages": P("list", list(STAGES), items="str"), "skip": P("list", [], items="str"),
            "doc": P("str", None)}

RENDER = {"quality": P("dict", {"preview": "gpu_preview", "final": "gpu_final"}),
          "preview_every": P("int", None, range=(1, None)), "look_every": P("int", None, range=(1, None)),
          "final_every": P("int", None, range=(1, None)), "jobs": P("any", None), "look_jobs": P("int", None),
          "env": P("dict", {}), "after": P("str", None), "type": P("str", None),
          "budget": P("float", None, range=(0, None), doc="$ a cloud run may cost before cloud.py warns"),
          "final_without_realism": P("bool", False, doc="keep a full-resolution final although the after step "
                                     "is the realism pass (job.py otherwise requires gpu_guide)")}

BUNDLE = {"root": P("str", "."), "prefix": P("str", None), "out": P("str", None), "files": P("list", None),
          "dirs": P("list", []), "map": P("dict", {}), "licensed": P("dict", {}), "private": P("list", []),
          "exclude": P("list", ["*/__pycache__/*", "*.blend1"])}

QUALITIES = ("gpu_preview", "gpu_fast", "gpu_guide", "gpu_final", "gpu_hero", "gpu_max", "preview", "final", "draft")

RESERVED_STEP_KEYS = ("use", "id", "stage", "doc", "with")
