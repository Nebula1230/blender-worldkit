"""Realism pass plug-ins: the control passes a shot renders (worldkit.passes) and the post section that drives the
AI realism pass (post/realism.py, reel.json "realism"). Nothing here imports bpy at import time.

    steps:  - {use: passes.enable, people_mask: true}            # in a shot, stage "atmosphere" (after the look)
    post:   realism: {model: wan21-vace-14b-fp8, shots: {A: {prompt: "...", strength: 0.3, people: 0.6}}}
"""
import importlib.util
import os

from ..registry import P, register

_POST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "post", "realism.py")


def _realism():
    spec = importlib.util.spec_from_file_location("worldkit_post_realism", _POST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@register("passes.enable", stage="atmosphere", cost="cpu-build", licence="procedural",
          doc="Control passes for the AI realism pass: depth (fixed range per shot, inverse), camera-space normals, "
              "line art, a people mask from the agent collections, optional Cryptomatte, written next to the frames "
              "(OUT/passes/<kind>/f_####.png); the image chain is untouched",
          params={"depth": P("bool", True), "normal": P("bool", True), "lineart": P("bool", True),
                  "people_mask": P("bool", True), "cryptomatte": P("bool", False, doc="multilayer EXR, ~20 MB/frame"),
                  "out": P("str", None, doc="base folder, default //passes (next to scene.blend)"),
                  "depth_range_m": P("vec2", None, doc="(near, far) metres; default: measured by camera rays"),
                  "depth_mode": P("str", "inverse", choices=("inverse", "linear")),
                  "depth_method": P("str", "rays", choices=("rays", "bounds")),
                  "people": P("list", None, items="str", doc="collection name patterns (default AG_*, characters, Crowd*...)"),
                  "people_index": P("int", 17, range=(1, 32767)),
                  "classes": P("bool", False, doc="class mask (sky, ground, monument, people, water, vegetation, "
                                                  "props, hero) for colour continuity (worldkit.continuity)"),
                  "class_rules": P("list", None, doc="[[class, [name globs]], ...] before the generic defaults")},
          example={"people_mask": True, "depth_mode": "inverse"})
def passes_enable(ctx, depth, normal, lineart, people_mask, cryptomatte, out, depth_range_m, depth_mode, depth_method,
                  people, people_index, classes=False, class_rules=None):
    from worldkit import passes
    kw = {"people": tuple(people)} if people else {}
    if classes:
        kw.update(classes=True, class_rules=[(c, list(g)) for c, g in (class_rules or [])])
    return passes.enable(ctx.scene, depth=depth, normal=normal, lineart=lineart, people_mask=people_mask,
                         cryptomatte=cryptomatte, out=out, depth_range_m=depth_range_m, depth_mode=depth_mode,
                         depth_method=depth_method, people_index=people_index, log=ctx.log, **kw)


def _section(ctx=None, **params):
    errs = _realism().validate(params)
    if errs:
        raise ValueError("; ".join(errs))
    return params


register("realism.pass", kind="post", strict=False, cost="gpu-heavy", ai=True,
         licence="Apache-2.0 (Wan 2.1) + GPL-3.0 (ComfyUI)",
         doc="The AI realism pass (post/realism.py): our frames -> Wan 2.1 VACE video-to-video in ComfyUI, guided by "
             "the depth / people passes and a reference frame; chunked, cached, QA'd against the hero track (3D "
             "fallback), labelled AI-enhanced. reel.json section `realism`",
         params={"model": P("str", "wan21-vace-14b-fp8", choices=("wan21-vace-1.3b", "wan21-vace-14b", "wan21-vace-14b-fp8")),
                 "workflow": P("str", "depth", doc="depth, depth_pose or a template .json"),
                 "defaults": P("dict", None, doc="settings for every shot (prompt, style, strength, people, steps, ...)"),
                 "shots": P("dict", None, doc="shot id -> settings; preset: realism_preset/<name> from the library"),
                 "qa": P("dict", None, doc="track, max_drift_px, min_contrast, min_match, max_flicker, sample_every"),
                 "server": P("str", None, doc="ComfyUI URL (default http://127.0.0.1:8188)")},
         example={"model": "wan21-vace-14b-fp8", "defaults": {"style": "photograph, 35 mm film", "strength": 0.35},
                  "shots": {"A": {"prompt": "a crew hauls a crate at sunset", "people": 0.6}}})(_section)
