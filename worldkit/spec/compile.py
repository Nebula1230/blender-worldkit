"""Compile video.yaml into what the rest of the pipeline reads, all from one spec (never hand-edited again):

    video.resolved.json   the normalised spec (defaults, includes, $refs, steps, frames): Blender builds from it
    job.json              scripts/job.py manifest: shots, frames, per-shot quality, env, bundle (make_bundle.py)
    reel.json             the post kit's spec (post/reelspec.py): segments, story shots, voice, overlay, music, sound
    reel.<format>.json    one more per extra meta.formats entry (same shots, its size and out_dir)
    video_scene.py        the render.py entry: builds a shot of video.resolved.json through worldkit.shot
    CREDITS.spec.md       every plug-in and asset with its licence; non-commercial ones labelled

    from worldkit.spec import compile as C
    res, paths = C.compile_spec("video.yaml")              # paths written; res.problems -> nothing written
"""
import json
import os

from . import load as L
from . import validate as V

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCENE_STUB = '''"""{name}: built from video.resolved.json (compiled from {source} by scripts/video.py; do not edit).
render.py contract: build(quality, args) with --seg <shot id>."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from worldkit.spec import project
except ImportError:                                            # run by hand: point at the engine
    sys.path.insert(0, os.environ.get("WORLDKIT_REPO", {repo!r}))
    from worldkit.spec import project


def build(quality, args):
    return project.build(os.path.join(HERE, "video.resolved.json"), quality, args)
'''


def check(spec_path, extra_plugins=()):
    """Load + validate: a validate.Result (problems, warnings, data)."""
    return V.resolve(L.load(spec_path), extra_plugins)


def _drop_none(d):
    return {k: v for k, v in d.items() if v is not None}


def job(data, scene="video_scene.py", source="video.yaml", extra_files=()):
    meta, render, assets = data["meta"], data["render"], data["assets"]
    name, fps = meta["name"], meta["fps"]
    shots = []
    for s in data["shots"]:
        f0, f1 = s["frames"]
        sh = {"id": s["id"], "scene": scene, "args": ["--seg", s["id"]] + list(s.get("args") or []), "frames": f"{f0}-{f1}"}
        if s.get("quality"):
            sh["quality"] = dict(s["quality"])
        shots.append(sh)
    total = max(s["span"][1] for s in data["shots"])
    per = [s["frames"][1] - s["frames"][0] + 1 for s in data["shots"]]
    env = {k: str(v) for k, v in (render.get("env") or {}).items()}
    env["WORLDKIT_ALLOW_LICENSES"] = ",".join(assets.get("licences") or ["cc0"])
    if assets.get("ai"):
        env["WORLDKIT_ALLOW_AI"] = "1"
    if assets.get("use") == "personal":
        env["WORLDKIT_ALLOW_NONCOMMERCIAL"] = "1"
    m = {"name": name, "type": render.get("type") or f"spec video, {len(shots)} shots, {total:g} s",
         "out": meta["out"], "quality": dict(render.get("quality") or {}),
         "preview_every": render.get("preview_every") or max(1, (sum(per) // max(1, len(per))) // 3), "shots": shots,
         "env": env}
    for k in ("look_every", "final_every", "jobs", "look_jobs", "after", "budget"):
        if render.get(k) is not None:
            m[k] = render[k]
    if render.get("final_without_realism"):
        m["final_without_realism"] = True
    elif "realism.py" in str(render.get("after") or ""):
        # the realism pass redraws the final at 720x1280: its guide renders at gpu_guide (job.py refuses heavier)
        if m["quality"].get("final", "gpu_final") in ("gpu_final", "gpu_max"):
            m["quality"]["final"] = "gpu_guide"
        for sh in shots:
            if (sh.get("quality") or {}).get("final") in ("gpu_final", "gpu_max"):
                sh["quality"] = dict(sh["quality"], final="gpu_guide")
    b = dict(data.get("bundle") or {})
    files = [source, "video.resolved.json", "job.json", "reel.json", scene, "CREDITS.spec.md"] + \
        [f"reel.{f['id']}.json" for f in meta["formats"][1:]] + list(data.get("plugins") or []) + list(extra_files)
    files = [f for f in files if not os.path.isabs(f)]           # outside the video folder: not bundled
    b["files"] = files + [f for f in (b.get("files") or []) if f not in files]
    b["prefix"] = b.get("prefix") or name
    b["out"] = b.get("out") or f"out_build/{name}_gpu_bundle.tar.gz"
    m["bundle"] = b
    return m


def reel(data, fmt=None):
    """reel.json for one format (default: the first)."""
    meta, post = data["meta"], dict(data.get("post") or {})
    fmt = fmt or meta["formats"][0]
    first = fmt is meta["formats"][0] or fmt.get("id") == meta["formats"][0].get("id")
    name = meta["name"]
    shots, segs = data["shots"], []
    story = []
    for i, s in enumerate(shots):
        tr = s.get("transition") or {"type": "cut"}
        out = {"type": tr.get("type", "cut")}
        if out["type"] != "cut":
            out["dur"] = tr.get("dur", 0.5)
        segs.append({"seg": s["id"], "span": list(s["span"]), "out": out})
        t0 = s["span"][0]
        dur = (shots[i + 1]["span"][0] - t0) if i + 1 < len(shots) else s["span"][1] - t0
        beats = s.get("beats")
        if beats:
            left = dur
            for j, b in enumerate(beats):
                d = b.get("dur", left) if j + 1 < len(beats) else left
                story.append(_drop_none({"id": b.get("id") or f"{s['id']}_{j + 1}", "seg": s["id"], "dur": round(d, 3),
                                         "voice": _voice(b.get("voice")), "text": b.get("text"), "label": b.get("label")}))
                left -= d
        else:
            story.append(_drop_none({"id": s["id"], "seg": s["id"], "dur": round(dur, 3), "voice": s.get("voice"),
                                     "text": s.get("text"), "label": s.get("label")}))
    r = {"name": name if first else f"{name}_{fmt['id']}", "fps": meta["fps"], "size": list(fmt["size"]),
         "out_dir": f"out/{name}/post" if first else f"out/{name}/post_{fmt['id']}", "frames": "{seg}/frames/f_*.png",
         "narrator": post.pop("narrator", None) or {"voice": "bm_george", "lang": "en-gb"},
         "segments": segs, "shots": story, "overlay": post.pop("overlay", None) or {}, "music": post.pop("music", None) or {}}
    cues = [c for s in shots for c in (s.get("sound") or [])]
    snd = dict(post.pop("sound", None) or {})
    if cues:
        snd["cues"] = list(snd.get("cues") or []) + cues
    if snd:
        r["sound"] = snd
    for k, v in post.items():                                 # voice, mix, edit, grade, tools, frames, out_dir...
        r[k] = v
    if not first:
        r["size"] = list(fmt["size"])
    return r


def _voice(v):
    if isinstance(v, str):
        return [0.2, v]
    if isinstance(v, dict):
        extra = {k: v[k] for k in ("speed", "emphasis") if k in v}
        return [float(v.get("at", 0.2)), v.get("text", "")] + ([extra] if extra else [])
    return v


def credits_md(data):
    use = data["assets"].get("use", "commercial")
    lines = [f"# Licences: {data['meta']['name']}", "",
             f"assets.use: **{use}**" + (" (personal video: non-commercial items allowed, labelled below)"
                                         if use == "personal" else " (every item allows commercial use)"), "",
             "| Kind | Name | Licence | Class | AI |", "|---|---|---|---|---|"]
    for it in data.get("licences") or []:
        cls = it["class"]
        label = "**NON-COMMERCIAL**" if cls == "noncommercial" else "**unknown**" if cls == "unknown" else cls
        lines.append(f"| {it['kind']} | {it['name']} | {it['licence']} | {label} | {'yes' if it.get('ai') else ''} |")
    return "\n".join(lines) + "\n"


def _rel(p, base):
    """p relative to base when it lies inside base (bundles move), else absolute."""
    r = os.path.relpath(os.path.abspath(p), base)
    return os.path.abspath(p) if r.startswith("..") else r


def compile_spec(spec_path, out_dir=None, extra_plugins=()):
    """(validate.Result, {name: path}); nothing is written when the spec has problems."""
    res = check(spec_path, extra_plugins)
    if not res.ok:
        return res, {}
    spec_dir = os.path.dirname(os.path.abspath(spec_path))
    out_dir = os.path.abspath(out_dir or spec_dir)
    os.makedirs(out_dir, exist_ok=True)
    data = res.data
    # project plug-in files and the source, relative to the output folder (bundles move)
    data["plugins"] = [_rel(p if os.path.isabs(p) else os.path.join(spec_dir, p), out_dir)
                       for p in data.get("plugins") or []]
    source = _rel(os.path.abspath(spec_path), out_dir)
    data["source"] = source
    paths = {}

    def write(name, obj, text=False):
        p = os.path.join(out_dir, name)
        with open(p, "w") as fh:
            if text:
                fh.write(obj)
            else:
                json.dump(obj, fh, indent=1)
                fh.write("\n")
        paths[name] = p

    write("video.resolved.json", data)
    write("job.json", job(data, source=source))
    write("reel.json", reel(data))
    for f in data["meta"]["formats"][1:]:
        write(f"reel.{f['id']}.json", reel(data, f))
    write("video_scene.py", SCENE_STUB.format(name=data["meta"]["name"], source=source, repo=REPO), text=True)
    write("CREDITS.spec.md", credits_md(data), text=True)
    return res, paths
