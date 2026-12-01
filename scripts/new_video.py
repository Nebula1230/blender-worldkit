#!/usr/bin/env python3
"""Start a new video: a folder with one working scene file per shot and its job manifest.

    python3 scripts/new_video.py alien                       # ./alien, 6 shots of 5 s at 30 fps
    python3 scripts/new_video.py alien --shots 8 --seconds 4 --fps 30 --dir /teamspace/studios/this_studio
    python3 scripts/new_video.py nile --template reel --shots 10 --seconds 7   # a reel: worldkit.shot project,
                                                       # SCENARIO.md, job.json (+ bundle), reel.json (post spec)

Creates:
    alien/
      job.json            manifest: shots, frames, preview/final quality (scripts/job.py reads it)
      shots/A.py ... F.py one scene per shot, already wired to the GPU presets; each renders a
                          placeholder world until you replace build_world()
      README.md           how to render it

Render it (the same job command as every other video):
    cd alien && python3 <repo>/scripts/job.py --preview     # stills first
    cd alien && python3 <repo>/scripts/job.py               # full render
    or from anywhere: WORLDKIT_JOB=/path/to/alien/job.json python3 <repo>/scripts/job.py

Keep video folders outside this repo (it is public): your scenes, assets and licensed motion files
stay private; the manifest points to them by path.
"""
import argparse
import json
import os
import string
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SHOT = '''"""Shot {sid} of "{name}" (frames {start}-{end}, {fps} fps). Rendered by scripts/job.py via render_scene.sh.

Replace build_world() with the real shot. Everything else (GPU presets, look, frame range) is wired.
"""
import math
import os
import sys

import bpy

try:                                          # run through scripts/job.py: worldkit is already importable
    from worldkit import finish, volumes      # (also: crowd, scatter, polyhaven as ph, people)
except ImportError:                           # run by hand: $WORLDKIT_REPO, else where it was created
    sys.path.insert(0, os.environ.get("WORLDKIT_REPO", {repo!r}))
    from worldkit import finish, volumes


def opt(args, key, default):
    return type(default)(args[args.index(key) + 1]) if key in args else default


def build_world(sc):
    """PLACEHOLDER: a ground, a sun and sky, one object. Replace with the real shot."""
    bpy.ops.mesh.primitive_plane_add(size=400)
    bpy.ops.mesh.primitive_ico_sphere_add(radius=2, subdivisions=5, location=(0, 0, 2))
    sky = bpy.data.worlds.new("sky")
    sky.use_nodes = True
    st = sky.node_tree.nodes.new("ShaderNodeTexSky")      # physical sky (Nishita)
    st.sun_elevation, st.sun_rotation = math.radians(20), math.radians(140)
    sky.node_tree.links.new(st.outputs[0], sky.node_tree.nodes["Background"].inputs[0])
    sky.node_tree.nodes["Background"].inputs[1].default_value = 0.2
    sc.world = sky
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.angle = 5.0, math.radians(1.0)
    sun.rotation_euler = (math.radians(70), 0, math.radians(140))
    sc.collection.objects.link(sun)
    volumes.haze_box("haze", (-200, 200, -200, 200, 0, 30), density=0.004)


def camera(sc, start, end):
    """A slow push-in; replace with the shot's real move (keys every few frames, or a path)."""
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 28
    tgt = bpy.data.objects.new("Target", None)
    sc.collection.objects.link(tgt)
    tgt.location = (0, 0, 2)
    tr = cam.constraints.new("TRACK_TO")
    tr.target, tr.track_axis, tr.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    for f, loc in ((start, (0, -16, 3)), (end, (0, -9, 2.4))):
        cam.location = loc
        cam.keyframe_insert("location", frame=f)
    return cam


def build(quality, args):
    """worldkit/render.py contract: build the shot for `quality` and return the scene."""
    start, end = opt(args, "--start", {start}), opt(args, "--end", {end})
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = {fps}
    sc.frame_start, sc.frame_end = start, end
    build_world(sc)
    cam = camera(sc, start, end)
    finish.render_preset(sc, quality)        # gpu_preview / gpu_final / gpu_max (Cycles on the GPU)
    if quality == "gpu_preview":
        volumes.set_quality(0.5)
    finish.look(sc, bloom=0.2)
    return sc
'''

README = """# {name}

{n} shots, {sec} s each at {fps} fps ({total} frames, {dur:.0f} s). Created by blender-worldkit `scripts/new_video.py`.

- `job.json`: the manifest. Edit shot frames, quality (`gpu_preview` / `gpu_final` / `gpu_max`) and arguments here.
- `shots/<id>.py`: one scene per shot. Replace `build_world()` and `camera()`; keep `build(quality, args)`.

Render (from this folder, the job finds `./job.json`):

```bash
python3 {repo}/scripts/job.py --plan       # what would run
python3 {repo}/scripts/job.py --preview    # a few stills per shot
python3 {repo}/scripts/job.py              # full render → out/{name}/final/<shot>/frames
```

As a Lightning AI Job: `cd {folder} && WORLDKIT_OUT_ROOT=/teamspace/studios/this_studio python3 {repo}/scripts/job.py`
"""


TEMPLATES = os.path.join(REPO, "scripts", "templates")


def reel_spec(name, spans, fps):
    """The post-production spec (post/reelcut.py, overlay, music): one voice line and title per shot to edit."""
    ids = list(spans)
    return {"name": name, "fps": fps, "out_dir": f"out/{name}/post", "frames": "{seg}/frames/f_*.png",
            "narrator": {"voice": "bm_george", "lang": "en-gb"},
            "segments": [{"seg": k, "span": list(spans[k]), "out": {"type": "cut"}} for k in ids],
            "shots": [{"id": k.lower(), "seg": k, "dur": round(spans[k][1] - spans[k][0], 3),
                       "voice": [0.2, f"Voice line for shot {k}."], "text": f"SHOT {k}"} for k in ids],
            "overlay": {}, "music": {}}


def make_reel(a, folder):
    """--template reel: one worldkit.shot project (scene.py), SCENARIO.md, job.json (+ bundle), reel.json."""
    from string import Template
    ids = [string.ascii_uppercase[i] for i in range(a.shots)]
    spans = {sid: (round(i * a.seconds, 3), round((i + 1) * a.seconds, 3)) for i, sid in enumerate(ids)}
    dur = a.shots * a.seconds
    sub = dict(NAME=a.name, FPS=a.fps, REPO=REPO, N=a.shots, DUR=f"{dur:g}",
               SPANS="{" + ", ".join(f'"{k}": ({v[0]}, {v[1]})' for k, v in spans.items()) + "}",
               ROWS="\n".join(f"| {i + 1} | {spans[k][0]:g}-{spans[k][1]:g} s | | | | | | | |" for i, k in enumerate(ids)))
    for fn in ("scene.py", "SCENARIO.md", "README.md"):
        with open(os.path.join(TEMPLATES, "reel", fn)) as fh:
            text = Template(fh.read()).safe_substitute(sub)
        with open(os.path.join(folder, fn), "w") as fh:
            fh.write(text)
    shots = [{"id": k, "scene": "scene.py", "args": ["--seg", k],
              "frames": f"{round(spans[k][0] * a.fps)}-{round(spans[k][1] * a.fps) - 1}"} for k in ids]
    manifest = {"name": a.name, "type": f"reel, {a.shots} shots, {dur:g} s", "out": f"out/{a.name}",
                "quality": {"preview": "gpu_preview", "final": "gpu_final"},
                "preview_every": max(1, int(a.seconds * a.fps) // 3), "shots": shots,
                "bundle": {"root": ".", "prefix": a.name, "out": f"out_build/{a.name}_gpu_bundle.tar.gz",
                           "files": ["scene.py", "job.json", "reel.json", "*.py"], "dirs": [], "licensed": {}, "private": [],
                           "exclude": ["*/__pycache__/*", "*.blend1"]}}
    with open(os.path.join(folder, "job.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    with open(os.path.join(folder, "reel.json"), "w") as fh:
        json.dump(reel_spec(a.name, spans, a.fps), fh, indent=1)
    print(f"created {folder}: SCENARIO.md, scene.py ({a.shots} shots), job.json, reel.json, README.md")
    print(f"next: write SCENARIO.md, then fill scene.py; build check: see README.md")


def main():
    ap = argparse.ArgumentParser(description="Start a new video: shot scenes + job manifest.")
    ap.add_argument("--template", choices=("shots", "reel"), default="shots",
                    help="shots: one scene file per shot (default); reel: one worldkit.shot project + scenario + post spec")
    ap.add_argument("name")
    ap.add_argument("--shots", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=5.0, help="seconds per shot")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dir", default=os.getcwd(), help="parent folder (keep it outside the public repo)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing folder's files")
    a = ap.parse_args()
    if not 1 <= a.shots <= 26:
        sys.exit("--shots must be 1..26 (shots are named A..Z)")
    folder = os.path.join(os.path.abspath(a.dir), a.name)
    if os.path.exists(os.path.join(folder, "job.json")) and not a.force:
        sys.exit(f"{folder}/job.json exists (use --force to overwrite)")
    if os.path.commonpath([folder, REPO]) == REPO:
        print("note: this folder is inside the blender-worldkit repo, which is public; prefer --dir outside it")
    if a.template == "reel":
        os.makedirs(folder, exist_ok=True)
        return make_reel(a, folder)
    os.makedirs(os.path.join(folder, "shots"), exist_ok=True)
    per = int(round(a.seconds * a.fps))
    shots = []
    for i in range(a.shots):
        sid = string.ascii_uppercase[i]
        start, end = 1 + i * per, (i + 1) * per
        path = os.path.join(folder, "shots", f"{sid}.py")
        with open(path, "w") as fh:
            fh.write(SHOT.format(sid=sid, name=a.name, start=start, end=end, fps=a.fps, repo=REPO))
        shots.append({"id": sid, "scene": f"shots/{sid}.py", "frames": f"{start}-{end}",
                      "args": ["--start", str(start), "--end", str(end)]})
    manifest = {"name": a.name, "type": f"video, {a.shots} shots x {a.seconds:g} s",
                "out": f"out/{a.name}", "quality": {"preview": "gpu_preview", "final": "gpu_final"},
                "preview_every": max(1, per // 3), "shots": shots}
    with open(os.path.join(folder, "job.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    total = per * a.shots
    with open(os.path.join(folder, "README.md"), "w") as fh:
        fh.write(README.format(name=a.name, n=a.shots, sec=f"{a.seconds:g}", fps=a.fps, total=total,
                               dur=total / a.fps, repo=REPO, folder=folder))
    print(f"created {folder}: job.json, {a.shots} shot scenes (shots/A.py ...), README.md")
    print(f"next: cd {folder} && python3 {REPO}/scripts/job.py --plan")


if __name__ == "__main__":
    main()
