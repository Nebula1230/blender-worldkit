"""Camera plug-ins (worldkit.camera). A shot's `camera:` is a chain: camera.keys makes the keys, then path / follow /
smooth reshape them (ctx.keys = the keys so far); worldkit.shot animates the result.

TODO-recheck: worldkit/camera.py is being extended by the camera helper; these adapters follow its public API of
2026-12-01 (key, rig, path, follow, smooth, breathe, frame_check) and must be re-checked when that work lands.

Times: keys, ease and settle times are shot-relative by default (0 = the shot's first frame), so a shot can move
on the reel clock without editing its camera; relative: false takes reel times (shared paths across shots for
in-camera transitions).
"""
from ..registry import P, register

PROC = "procedural"


def _key(k):
    if isinstance(k, dict):
        return (float(k["t"]), *map(float, k["cam"]), *map(float, k["tgt"]), float(k.get("lens", 35.0)))
    if len(k) == 8:
        return tuple(float(x) for x in k)
    t, cam, tgt, lens = k
    return (float(t), *map(float, cam), *map(float, tgt), float(lens))


@register("camera.keys", kind="camera", doc="Hand-keyed camera: [t, [x, y, z], [target x, y, z], lens mm] per key, "
          "interpolated by a monotone cubic (no overshoot).",
          params={"keys": P("keys", doc="[[t, [cx, cy, cz], [tx, ty, tz], lens], ...]"),
                  "relative": P("bool", True, doc="key times from the shot start (false: reel clock)")},
          cost="free", licence=PROC,
          example={"keys": [[0, [1.2, -4.0, 1.2], [0, 0, 0.5], 35], [4, [0.3, -1.6, 0.7], [0, 0, 0.45], 45]]})
def keys(ctx, keys, relative):
    off = ctx.span[0] if relative else 0.0
    out = []
    for k in keys:
        k = _key(k)
        out.append((k[0] + off,) + k[1:])
    return sorted(out)


@register("camera.path", kind="camera", doc="An operator's stops and lens character on the keys so far: ease into "
          "rest, overshoot-and-settle, focus breathing, anamorphic streak (worldkit.camera.path).",
          params={"ease": P("list", [], doc="key times, 'start' / 'end'"),
                  "settle": P("list", [], doc="[time, overshoot, duration] or a time"),
                  "breathing": P("float", 0.0, range=(0, 0.2)), "breathing_range": P("vec2", [1.0, 100.0]),
                  "streak": P("any", None), "relative": P("bool", True)},
          cost="free", licence=PROC, example={"ease": ["end"], "settle": [[3.0, 0.012, 0.6]], "breathing": 0.015})
def path(ctx, ease, settle, breathing, breathing_range, streak, relative):
    from worldkit import camera
    off = ctx.span[0] if relative else 0.0
    ez = [e if isinstance(e, str) else float(e) + off for e in ease]
    st = [float(s) + off if isinstance(s, (int, float)) else (float(s[0]) + off, *s[1:]) for s in settle]
    return camera.path(ctx.keys, ease=ez, settle=st, breathing=breathing, breathing_range=tuple(breathing_range),
                       streak=streak)


@register("camera.follow", kind="camera", doc="A damped follow of a moving subject (a hero, an object, a point): the "
          "designed keys kept and corrected only when the subject would leave the screen box, or a chase camera.",
          params={"subject": P("any", "@hero", doc="@hero.<name>, an object or a point"),
                  "eye": P("any", "keys", doc="'keys' (the keys so far), a point, or null with offset (chase)"),
                  "offset": P("vec3", None), "lens": P("float", None), "stiffness": P("float", 3.0, range=(0.1, 50)),
                  "damping": P("float", 1.0, range=(0.05, 4)), "lead": P("float", 0.0), "lag": P("float", 0.0),
                  "screen": P("vec2", None), "deadzone": P("vec2", [0.0, 0.0]), "anticipate": P("any", "auto"),
                  "body_stiffness": P("float", None)},
          cost="free", licence=PROC, example={"subject": "@hero.block", "screen": [0.5, 0.6], "deadzone": [0.2, 0.15]})
def follow(ctx, subject, eye, offset, lens, stiffness, damping, lead, lag, screen, deadzone, anticipate, body_stiffness):
    from worldkit import camera
    subj = subject.obj if hasattr(subject, "obj") and hasattr(subject, "mark") else \
        tuple(subject) if isinstance(subject, (list, tuple)) else ctx.obj(subject)
    e = ctx.keys if eye == "keys" else tuple(eye) if isinstance(eye, (list, tuple)) else None
    return camera.follow(subj, tuple(ctx.span), fps=ctx.fps, eye=e, offset=tuple(offset) if offset else None, lens=lens,
                         stiffness=stiffness, damping=damping, lead=lead, lag=lag,
                         screen=tuple(screen) if screen else None, deadzone=tuple(deadzone), anticipate=anticipate,
                         body_stiffness=body_stiffness)


@register("camera.smooth", kind="camera", doc="The keys so far through a rig with mass: slightly late into moves, "
          "overshooting and settling where they stop (damping < 1).",
          params={"stiffness": P("float", 5.0, range=(0.1, 50)), "damping": P("float", 0.8, range=(0.05, 4)),
                  "lead": P("any", "auto")},
          cost="free", licence=PROC, example={"stiffness": 5, "damping": 0.75})
def smooth(ctx, stiffness, damping, lead):
    from worldkit import camera
    return camera.smooth(ctx.keys, tuple(ctx.span), fps=ctx.fps, stiffness=stiffness, damping=damping, lead=lead)


@register("camera.rig", doc="The camera rig (Cam + Target + optional Focus) with its lens, aperture and clipping; "
          "without it worldkit.shot makes one from the shot config (lens, fstop, clip_end).",
          params={"lens": P("float", 24.0, range=(1, 2000)), "fstop": P("float", None), "clip": P("vec2", [0.1, 45000.0]),
                  "vertical": P("bool", True)},
          cost="free", licence=PROC, example={"lens": 35, "fstop": 4})
def rig(ctx, lens, fstop, clip, vertical):
    from worldkit import camera
    return camera.rig(lens=lens, fstop=fstop, clip=tuple(clip), vertical=vertical)


@register("camera.breathe", doc="Lens breathing: the focal length grows a little as the focus comes closer.",
          params={"amount": P("float", 0.015, range=(0, 0.2)), "near": P("float", 1.0), "far": P("float", 100.0)},
          cost="free", licence=PROC, stage="after_camera", example={"amount": 0.015})
def breathe(ctx, amount, near, far):
    from worldkit import camera
    return camera.breathe(ctx.scene, amount=amount, near=near, far=far)


@register("camera.frame_check", doc="Log the share of frames where a screen track sits inside the platform's safe "
          "zone and how it sits on the thirds (numbers, no render).",
          params={"track": P("str", "block"), "rule": P("str", "thirds"), "window": P("vec2", None)},
          cost="free", licence=PROC, stage="after_camera", example={"track": "block", "window": [0.5, 4.0]})
def frame_check(ctx, track, rule, window):
    from worldkit import camera
    return camera.frame_check(ctx.scene, track_name=track, rule=rule, window=tuple(window) if window else None, log=ctx.log)
