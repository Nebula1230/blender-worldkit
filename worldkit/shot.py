"""One shot build, the same order for every video: a project only says what is in each shot.

A scene module given to render.py / job.py does:

    from worldkit import shot
    import my_project as P                  # or this very module
    def build(quality, args):
        return shot.run(P, quality, args)   # picks the shot from "--seg X" (or "--shot X")

The project (a module or any object) provides:
    FPS = 30
    SPANS = {"A": (0.0, 4.0), ...}                      # seconds, in reel time (overlaps = in-camera transitions)
    SHOTS = {"A": fn, ...}                              # fn() builds the world, returns camera keys or (keys, exposure keys)
    CONFIG = {"A": dict(sky="golden_hour", handheld=0.25, clip_start=0.1, scatter=..., dust=[...], ...), ...}
and optional hooks, each called as hook(ctx) when present (ctx.seg, ctx.quality, ctx.cfg, ctx.keys, ctx.scene):
    setup            libraries, kits, crowds (before the shot function)
    after_shot       dressing that needs the whole shot (camps, flocks, fixes)
    CONFIG[seg] keys read here: sky (mood), light (sequence light: mood/asset, el, irradiance, exposure; az="model"
    aims the sun at light_subject so it has a lit and a shaded face, worldkit.lightmodel), light_subject (mesh name
    or glob: sceneqa flat_light), palette ((palette, rules) for worldkit.lookdev), frame_window, clip_start/end,
    scatter, dust, handheld...
    camera           replaces the default camera stage (camera.rig if none, camera.animate, exposure)
    after_camera     hero focus and screen tracks (worldkit.hero), anything that needs the animated camera
    ground           terrain, ground planes, moving things onto it
    water            river surfaces, wakes, boats (worldkit.water)
    detail           bevels, subdivision on hero bodies...
    scatter          rocks and debris (called when cfg has "scatter")
    dust(ctx, name)  one dust source per name in cfg["dust"]
    preset           after finish.render_preset: per-project render settings (tessellation bounds...)
    atmosphere       aerial perspective, shafts, mist (worldkit.atmosphere)
Defaults right for any video (each one a bug class closed once):
    people placed inside solids (a pyramid, a wall) are moved to free ground around them (crowd.evict_buried;
    cfg "evict_buried": False turns it off; project CLASS_RULES say what is a monument);
    the lens stays physical: deep focus once the focus is far (camera.plausible_dof) and a shutter short enough
    that the near ground does not smear (camera.limit_motion_blur); cfg "lens_physics": False turns both off;
    cfg "subjects" (object names / patterns that must stay whole in frame) and "min_people" (readable people
    the shot needs, on "min_people_share" of the sampled frames, default all) are stored on the scene for camera.finalize's log and worldkit.sceneqa's checks;
    props scattered as instance points (worldkit.instancing) are put back on the ground after the ground hook
    (instancing.drop_points: a log does not float over a dip the relief made; cfg "drop_props": False turns it off);
    scattered props (instance points) within 3 m of the camera path are hidden (instancing.clear_near_camera:
    no out-of-focus blob at the lens; cfg "clear_near_props": metres, 0 off);
    nobody near the camera is left sliced by the frame edge or at the lens: free people are moved sideways out of
    (or into) frame once the camera is animated (crowd.clear_frame_edges; cfg "clear_edges": False turns it off);
    cfg "horizon" says where the horizon belongs (default "thirds"; "centre" when the symmetry is meant, "free",
    or a height 0..1): sceneqa checks it (camera.on_horizon / camera.fit(horizon=) place it).
The stages run in this order; sky (cfg["sky"] -> worldkit.sky.apply) runs after after_shot, handheld
(cfg["handheld"] -> finish.handheld) after dust, then the render preset; right after after_camera,
camera.finalize applies a camera.Path's lens options and logs the framing of every screen track (over
cfg["frame_window"] = (t0, t1) s when given). Decorative stages (sky, handheld, framing) degrade to a "skipped"
log line instead of failing the build.
"""
import time
import types

import bpy

from . import camera, finish


class Ctx:
    def __init__(self, project, seg, quality, args):
        self.project, self.seg, self.quality, self.args = project, seg, quality, args
        self.cfg = dict(getattr(project, "CONFIG", {}).get(seg, {}))
        self.fps = getattr(project, "FPS", 30)
        self.span = project.SPANS[seg]
        self.keys, self.expo = None, None
        self.t0 = time.time()

    @property
    def scene(self):
        return bpy.context.scene

    def log(self, *a):
        print("SHOT", f"{time.time() - self.t0:6.1f}s", self.seg, *a, flush=True)


def _hook_fn(project, name):
    # a hook is a function: a project that imports worldkit.camera / sky / ... as modules has no such hook
    fn = getattr(project, name, None)
    return None if fn is None or isinstance(fn, types.ModuleType) or not callable(fn) else fn


def _hook(ctx, name, *a):
    fn = _hook_fn(ctx.project, name)
    return None if fn is None else fn(ctx, *a)


def seg_from(args, default=None):
    for flag in ("--seg", "--shot"):
        if flag in args:
            return args[args.index(flag) + 1]
    return default


def default_camera(ctx):
    sc = ctx.scene
    cfg = ctx.cfg
    if sc.camera is None:
        camera.rig(lens=cfg.get("lens", 24), fstop=cfg.get("fstop", 8), clip=(0.1, cfg.get("clip_end", 45000.0)))
    sc.camera.data.clip_end = cfg.get("clip_end", 45000.0)
    sc.camera.data.clip_start = cfg.get("clip_start", 0.5)
    camera.animate(ctx.keys, ctx.span, fps=ctx.fps)
    if ctx.expo:
        sc.view_settings.exposure = ctx.expo[0][1]


def classifier(project):
    """class_of(ob) with the project's CLASS_RULES first (what is a monument, the hero...), then the defaults."""
    from . import passes
    rules = tuple(getattr(project, "CLASS_RULES", ()) or ()) + tuple(passes.DEFAULT_CLASS_RULES)
    rules = tuple((c, tuple(p)) for c, p in rules)
    return lambda ob: passes.class_of(ob, rules=rules)


def lens_physics(ctx, cls=None):
    """Deep focus for far focus distances and an operator's shutter on fast low moves (camera DOF_RULE,
    SMEAR_RULE): after the whole shot is built, so the near ground is known."""
    sc = ctx.scene
    if sc.camera is None:
        return
    camera.plausible_dof(sc, log=ctx.log)
    bvh = None
    try:
        from . import sceneqa
        cls = cls or classifier(ctx.project)
        ground = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and cls(o) in ("ground", "monument")]
        from . import groundbvh, track
        groundbvh.clear()                                    # built after the whole shot: nothing cached is current
        eyes = [track.camera_at(sc.camera, f)[0].translation for f in range(sc.frame_start, sc.frame_end + 1, 5)]
        reg = (min(e.x for e in eyes) - 60, max(e.x for e in eyes) + 60, min(e.y for e in eyes) - 60,
               max(e.y for e in eyes) + 60) if eyes else None  # the near ground the smear check reads
        bvh = sceneqa._ground_bvh(ground, region=reg, skip=sceneqa._skip_soft(cls)) if ground else None
    except Exception as e:                                   # noqa: BLE001
        ctx.log(f"lens: ground for the smear check skipped ({type(e).__name__}: {e})")
    rep = camera.limit_motion_blur(sc, bvh=bvh, z0=ctx.cfg.get("ground_z", 0.0), log=ctx.log)
    if rep and not rep.get("frames"):
        ctx.log(f"lens: near-ground smear up to {rep['worst_px']:.0f} px (limit {camera.SMEAR_RULE['max_px']:.0f})")


def run(project, quality, args):
    seg = seg_from(args, next(iter(project.SPANS)))
    ctx = Ctx(project, seg, quality, args)
    ctx.log(f"build ({quality})")
    _hook(ctx, "setup")
    out = project.SHOTS[seg]()
    if isinstance(out, tuple) and len(out) == 2:            # (camera keys, exposure keys); keys alone are a list
        ctx.keys, ctx.expo = out
    else:
        ctx.keys = out
    _hook(ctx, "after_shot")
    import json
    ctx.scene["worldkit_subjects"] = json.dumps(list(ctx.cfg.get("subjects", ())))
    ctx.scene["worldkit_min_people"] = int(ctx.cfg.get("min_people", 0))
    ctx.scene["worldkit_min_people_share"] = float(ctx.cfg.get("min_people_share", 1.0))
    if ctx.cfg.get("evict_buried", True):                   # nobody stands inside a pyramid or a wall
        try:
            from . import crowd
            crowd.evict_buried(ctx.scene, classify=classifier(project), log=ctx.log,
                               frames=(round(ctx.span[0] * ctx.fps), round(ctx.span[1] * ctx.fps)))
        except Exception as e:                              # noqa: BLE001
            ctx.log(f"evict buried people skipped ({type(e).__name__}: {e})")
    # light continuity: a sequence's shots share one light (cfg["light"]: mood or asset, sun elevation and
    # irradiance, exposure); each shot keeps only its sun azimuth (the art direction of its framing)
    light = ctx.cfg.get("light") or {}
    if ctx.cfg.get("sky") or light.get("mood") or light.get("asset"):  # a photographed sky lights the shot
        try:
            from . import sky
            info = sky.apply(ctx.scene, mood=light.get("mood") or ctx.cfg.get("sky") or "golden_hour",
                             asset=light.get("asset"), sun_el=light.get("el"), sun_irradiance=light.get("irradiance"))
            ctx.log(f"sky {info['asset']} (sun {info['sun_az']:.0f} deg az, {info['sun_el']:.0f} deg el)"
                    + (f", light '{light.get('name', 'sequence')}'" if light else ""))
        except Exception as e:
            ctx.log(f"sky skipped ({type(e).__name__}: {e})")
    if _hook_fn(project, "camera"):
        _hook(ctx, "camera")
    else:
        default_camera(ctx)
    _hook(ctx, "after_camera")
    try:                                                    # lens options of a camera.Path; framing of the tracks
        camera.finalize(ctx.scene, log=ctx.log, window=ctx.cfg.get("frame_window"))
    except Exception as e:
        ctx.log(f"framing check skipped ({type(e).__name__}: {e})")
    subj_pat = ctx.cfg.get("light_subject")                 # modelling light: the subject sceneqa's flat_light reads
    if subj_pat:
        import fnmatch
        subj = next((o for o in ctx.scene.objects if o.type == "MESH" and fnmatch.fnmatch(o.name, subj_pat)), None)
        if subj is None:
            ctx.log(f"light subject {subj_pat!r}: no mesh by that name")
        else:
            ctx.scene["worldkit_light_subject"] = subj.name
            if light.get("az") == "model" and ctx.scene.camera is not None:
                try:                                        # aim the sequence's sky so the subject has a lit and a shade side
                    from . import lightmodel, sky
                    cur = sky.sun_from_scene(ctx.scene)
                    el = light.get("el") or (cur[1] if cur else 40.0)
                    az = lightmodel.for_object(subj, ctx.scene, el, current=cur[0] if cur else None)
                    info = sky.apply(ctx.scene, sun_az=az, mood=light.get("mood") or ctx.cfg.get("sky") or "golden_hour",
                                     asset=light.get("asset"), sun_el=light.get("el"),
                                     sun_irradiance=light.get("irradiance"))
                    rep = lightmodel.contrast(lightmodel.groups_of(subj), lightmodel.eyes_of(ctx.scene), az,
                                              info["sun_el"])
                    ctx.log(f"modelling light on {subj.name}: sun {az:.0f} deg az"
                            + (f", lit/shade {rep['ratio']:.2f}" if rep and rep.get("ratio") else ""))
                except Exception as e:                      # noqa: BLE001
                    ctx.log(f"modelling light skipped ({type(e).__name__}: {e})")
    hz = ctx.cfg.get("horizon", "thirds")                   # the horizon rule sceneqa checks (thirds | centre | free | y)
    ctx.scene["worldkit_horizon"] = float(hz) if isinstance(hz, (int, float)) else str(hz)
    if ctx.cfg.get("clear_edges", True) and ctx.scene.camera is not None:   # nobody sliced by the frame edge
        try:
            from . import crowd
            crowd.clear_frame_edges(ctx.scene, classify=classifier(project), log=ctx.log)
        except Exception as e:                              # noqa: BLE001
            ctx.log(f"frame-edge people skipped ({type(e).__name__}: {e})")
    near = ctx.cfg.get("clear_near_props", 3.0)              # no prop blob at the lens
    if near and ctx.scene.camera is not None:
        try:
            from . import instancing
            instancing.clear_near_camera(ctx.scene, radius=float(near), log=ctx.log)
        except Exception as e:                              # noqa: BLE001
            ctx.log(f"near-camera props skipped ({type(e).__name__}: {e})")
    ctx.log("shot built")
    _hook(ctx, "ground")
    if ctx.cfg.get("drop_props", True):                      # props scattered before the relief: back on it
        try:
            from . import instancing
            objs = instancing.point_instancers(ctx.scene)
            if objs:
                n = instancing.drop_points(objs, instancing.supports(ctx.scene, classifier(project)))
                ctx.log(f"props: {n} instance points put back on the ground ({len(objs)} instancers)")
        except Exception as e:                              # noqa: BLE001
            ctx.log(f"props drop skipped ({type(e).__name__}: {e})")
    _hook(ctx, "water")
    _hook(ctx, "detail")
    if ctx.cfg.get("scatter"):
        _hook(ctx, "scatter")
    for name in ctx.cfg.get("dust", []):
        _hook(ctx, "dust", name)
    if ctx.cfg.get("handheld"):
        try:
            finish.handheld(ctx.scene.camera, ctx.cfg.get("handheld_kind", "INVESTIGATION"), influence=ctx.cfg["handheld"],
                            scale=ctx.cfg.get("handheld_scale", 0.6), speed=ctx.cfg.get("handheld_speed", 0.8))
            ctx.log(f"handheld camera {ctx.cfg['handheld']}")
        except Exception as e:
            ctx.log(f"handheld skipped ({type(e).__name__}: {e})")
    sc = ctx.scene
    look, exposure = sc.view_settings.look, sc.view_settings.exposure    # each shot keeps its own look
    finish.render_preset(sc, quality, motion_blur=ctx.cfg.get("motion_blur", "auto"),
                         displacement=ctx.cfg.get("displacement", True))
    sc.view_settings.look, sc.view_settings.exposure = look, exposure
    if "exposure" in light:                                 # the sequence's exposure; a keyed ramp keeps its shape
        ad = sc.animation_data
        fc = ad.action.fcurves.find("view_settings.exposure") if ad and ad.action else None
        if fc and fc.keyframe_points:
            d = light["exposure"] - fc.keyframe_points[0].co[1]
            for kp in fc.keyframe_points:
                kp.co[1] += d
                kp.handle_left[1] += d
                kp.handle_right[1] += d
        sc.view_settings.exposure = light["exposure"]
    _hook(ctx, "preset")
    _hook(ctx, "atmosphere")
    pal = ctx.cfg.get("palette")                            # colour continuity: materials -> one palette albedo
    if pal:
        try:
            from . import lookdev
            lookdev.calibrate_scene(pal[0], pal[1], log=ctx.log)
        except Exception as e:
            ctx.log(f"palette skipped ({type(e).__name__}: {e})")
    if ctx.cfg.get("lens_physics", True):
        try:
            lens_physics(ctx)
        except Exception as e:                              # noqa: BLE001
            ctx.log(f"lens physics skipped ({type(e).__name__}: {e})")
    ctx.log(f"ready: frames {sc.frame_start}-{sc.frame_end}")
    return sc
