"""Character plug-ins (worldkit.characters): cast any person or creature (MPFB people of every age and build, CC0 rigged
packs, AI characters auto-rigged), animate them (CMU clips, pack clips, procedural gaits, generated or captured
motion), drive faces from a phone capture, and turn cast characters into crowd agents. Licences follow what a use
brings in: AI kinds and non-commercial motions are labelled, and refused by commercial specs."""
import json
import os
import re

from ..registry import P, register

PEOPLE = "CC0 (MakeHuman assets) + GPL-3.0 (MPFB code)"


def _motions_root():
    from .. import config
    return os.environ.get("WORLDKIT_MOTIONS", os.path.join(config.DATA, "motions"))


def _motion_licence(motion):
    """Licence of a motion folder ($WORLDKIT_MOTIONS/<name>/info.json), or of a CMU id / pack clip / gait."""
    if isinstance(motion, str):
        p = os.path.join(_motions_root(), motion, "info.json")
        if os.path.exists(p):
            try:
                inf = json.load(open(p))
            except (OSError, ValueError):
                return "unknown"
            if inf.get("commercial") is False:
                return f"non-commercial: {inf.get('license', 'motion')}"
            return "Apache-2.0" if "MediaPipe" in inf.get("generator", "") else \
                "NVIDIA Open Model License" if "Kimodo" in inf.get("generator", "") else inf.get("license", "unknown")
    if isinstance(motion, (list, tuple)) or (isinstance(motion, str) and re.match(r"^\d+_\d+$", motion)):
        return "CMU mocap"                               # free for any use incl. commercial (mocap.cs.cmu.edu), no resale
    return "CC0 (pack clips) / procedural"


def _cast_licence(params):
    kind = params.get("kind", "human")
    base = {"human": PEOPLE, "pack": "CC0 (Quaternius)", "mesh": "own", "ai": "MIT (TRELLIS, UniRig)"}.get(kind, "unknown")
    if kind == "ai" and params.get("export") == "textured-noncommercial":
        base = "non-commercial: nvdiffrast (TRELLIS textured bake)"
    m = params.get("motion")
    if m is not None and str(_motion_licence(m)).startswith("non-commercial"):
        return _motion_licence(m)
    return base


def _frames(ctx, frames):
    if frames:
        return tuple(int(f) for f in frames)
    t0, t1 = ctx.span
    return int(round(t0 * ctx.fps)), int(round(t1 * ctx.fps)) + 1


def _place(ch, location, rotation_z):
    import math
    if location is not None:
        ch.rig.location = tuple(location)
    if rotation_z is not None:
        ch.rig.rotation_euler.z = math.radians(rotation_z)


@register("characters.cast", doc="Cast one character: kind human (MPFB person from a preset: man, woman, girl, boy, "
          "child, toddler, teen_*, elder_*; age in years, build, ancestry), pack (CC0 rigged glTF, e.g. Quaternius donkey), "
          "ai (TRELLIS model, UniRig or procedural auto-rig) or mesh (any mesh, auto-rigged); optionally animated at once. "
          "Result: the Character (rig, meshes, clips); later steps use @<id>.",
          params={"kind": P("str", "human", choices=("human", "pack", "ai", "mesh")),
                  "preset": P("str", "woman", doc="human: a worldkit.characters PRESETS kind"),
                  "age_years": P("float", None, range=(1, 90)), "build": P("str", None, doc="slim, heavy, muscular, frail..."),
                  "ancestry": P("any", None, doc="ANCESTRY name or {african, asian, caucasian}"),
                  "spec": P("dict", {}, doc="extra spec keys (pack/ai: name, height, body; human: costume keys)"),
                  "costume": P("str", None, doc="costume plug-in module, e.g. worldkit.kits.egypt_ok.costume_family"),
                  "face": P("bool", False, doc="load the 52 ARKit face units (humans)"),
                  "seed": P("int", 0), "name": P("str", None), "location": P("vec3", None), "rotation_z": P("float", None),
                  "motion": P("any", None, doc="animate at once: CMU id, recipe, pack clip, gait or motion folder"),
                  "export": P("str", "vertex-colors", choices=("vertex-colors", "textured-noncommercial"),
                              doc="ai: how the model was exported (decides its licence)")},
          cost="cpu-build", licence="CC0 (MakeHuman, Quaternius) / MIT (TRELLIS, UniRig) / non-commercial motions",
          licence_for=_cast_licence, ai=False,
          example={"kind": "human", "preset": "woman", "age_years": 30, "costume": "worldkit.kits.egypt_ok.costume_family",
                   "location": [2, 0, 0], "motion": "07_01"})
def cast(ctx, kind, preset, age_years, build, ancestry, spec, costume, face, seed, name, location, rotation_z, motion, export):
    from worldkit import characters as CH
    if kind == "human":
        sp = CH.human_spec(preset, seed, age_years=age_years, build=build, ancestry=ancestry, **spec)
    else:
        sp = dict(spec)
    ch = CH.cast(kind, sp, seed=seed, name=name or ctx.step_id, costume=costume, face=face)
    _place(ch, location, rotation_z)
    if motion is not None:
        CH.animate(ch, motion, _frames(ctx, None))
    return ch


@register("characters.animate", doc="Play a motion on a cast character, looped over the shot (or `frames`): a CMU id "
          "or agents recipe (humanoids), a pack clip name (walk, idle, eating...), a procedural gait (walk, trot, idle) "
          "for creatures, or a motion folder from scripts/motiongen.sh / pose_capture.py / videomocap.sh.",
          params={"character": P("ref", doc="@<characters.cast step>"), "motion": P("any"),
                  "frames": P("list", None, items="int"), "phase": P("int", 0), "scale": P("float", 1.0, range=(0.2, 5))},
          cost="cpu-build", licence="CMU mocap / CC0 (pack clips) / procedural / per motion folder",
          licence_for=lambda p: _motion_licence(p.get("motion")), example={"character": "@donkey", "motion": "walk"})
def animate(ctx, character, motion, frames, phase, scale):
    from worldkit import characters as CH
    ch = ctx.results.get(character[1:]) if isinstance(character, str) and character.startswith("@") else character
    act, L, v = CH.animate(ch, motion, _frames(ctx, frames), phase=phase, scale=scale)
    return {"action": act, "cycle": L, "speed": v}


@register("characters.face", doc="Drive a human's face from a phone video capture (scripts/face_capture.py: MediaPipe "
          "blendshapes, Apache-2.0) through the 52 ARKit face units (MakeHuman faceunits01, CC0); head turn optional.",
          params={"character": P("ref"), "capture": P("path", doc="face_capture.py JSON"), "frame_start": P("int", None),
                  "gain": P("float", 1.0, range=(0, 3)), "smooth": P("int", 2, range=(0, 10)), "head": P("bool", True)},
          cost="cpu-build", licence="CC0 (faceunits01) + Apache-2.0 (MediaPipe)",
          example={"character": "@narrator", "capture": "captures/hook_face.json"})
def face(ctx, character, capture, frame_start, gain, smooth, head):
    from worldkit import characters as CH
    ch = ctx.results.get(character[1:]) if isinstance(character, str) and character.startswith("@") else character
    if not (ch.info["body"]["mesh"].data.shape_keys and "jawOpen" in ch.info["body"]["mesh"].data.shape_keys.key_blocks):
        CH.face_units(ch)
    return CH.face_keys(ch, capture, frame_start=frame_start or _frames(ctx, None)[0], gain=gain, smooth=smooth,
                        head_bone="Head" if head else None)


@register("characters.crowd_role", doc="Turn cast characters (any kind: donkeys, dogs, AI creatures, pack people) into "
          "crowd agents of a role playing one motion, so worldkit.agents places them like people (instances, no twins, "
          "walkers travel). Run after the agents library is loaded.",
          params={"role": P("str"), "characters": P("list", items="ref"), "motion": P("any", "walk"),
                  "phases": P("int", 3, range=(1, 12)), "walker": P("bool", None, nullable=True)},
          cost="cpu-build", licence="procedural",           # copies of cast characters: licensed by characters.cast
          example={"role": "donkey_walk", "characters": ["@donkey"], "motion": "walk", "phases": 3})
def crowd_role(ctx, role, characters, motion, phases, walker):
    from worldkit import characters as CH
    chars = [ctx.results.get(c[1:]) if isinstance(c, str) and c.startswith("@") else c for c in characters]
    return CH.register(role, chars, motion, phases=phases, walker=walker)


@register("characters.place", doc="Place instances of an agent role (people roles or characters.crowd_role ones): "
          "[[x, y, facing_degrees], ...]; walkers travel along their facing over the shot.",
          params={"role": P("str"), "points": P("list", items="list"), "seed": P("int", 0), "scale": P("float", 1.0)},
          cost="free", licence="procedural", example={"role": "donkey_walk", "points": [[3, 0, 90], [6, 2, 90]]})
def place(ctx, role, points, seed, scale):
    import math
    from worldkit import agents as AG
    out = []
    for i, p in enumerate(points):
        x, y = p[0], p[1]
        f = math.radians(p[2]) if len(p) > 2 else 0.0
        out.append(AG.person(role, (x, y, p[3] if len(p) > 3 else 0.0), f, seed=seed + i, scale=scale,
                             frames=_frames(ctx, None)))
    return out
