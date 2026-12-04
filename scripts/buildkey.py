#!/usr/bin/env python3
"""Build keys: reuse a built scene across look / preview / final when nothing that shapes the build changed.

    python3 scripts/buildkey.py reuse OUT SCENE.py QUALITY [-- scene args]   # link a matching sibling build into OUT
    python3 scripts/buildkey.py check OUT_A OUT_B                            # same build? (and why not)

`worldkit/render.py build` records in scene.json what the build depended on ("build_inputs"):
  - the scene file, its args and the quality (or the quality's build class, see below);
  - a hash of every Python module the build imported outside Blender/site-packages (engine + project), plus the
    .json/.yaml/.csv files next to the scene and any paths in the scene module's BUILD_INPUTS;
  - the git commits of those repos (information only: the file hashes decide);
  - the environment that may change the build: every WORLDKIT_* variable except the render-time ones below,
    the names in $WORLDKIT_BUILD_ENV (job.py puts the manifest's "env" keys there, e.g. PYRAMID_TEX_RES) and the
    names in the scene module's BUILD_ENV.
and "build_key", a hash of all that.

Before building shot X for a mode, render_scene.sh calls `reuse`: it looks at out/<name>/{look,preview,final}/X/,
re-hashes the recorded files, compares args/quality/env with now, and on a full match hard-links (or copies)
scene.blend and copies scene.json/tracks.json/CREDITS.md/fingerprint.json into OUT ("reused build from look/X").
Anything different -> a normal build; --rebuild always builds.

Quality: by default the quality name is part of the key (a scene may branch on it). A scene module that only
lets finish.render_preset() depend on the quality declares `BUILD_QUALITY_INDEPENDENT = True`; its builds are then
keyed by the quality's build class ("gpu" for gpu_preview/gpu_fast/gpu_final, but gpu_max/gpu_hero apart since
they may bake displacement and dicing; `= "all"` puts every gpu_* quality in one class: the preview a team approved
is the very scene the final renders), and the render jobs apply the target preset's resolution, samples, noise
threshold and bounces at render time (render.py device, WORLDKIT_RENDER_QUALITY).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

MODES = ("look", "preview", "final")
# environment that only steers rendering/scheduling, never the scene's content
RUNTIME_ENV = {
    "WORLDKIT_JOB", "WORLDKIT_OUT_ROOT", "WORLDKIT_MAX_JOBS", "WORLDKIT_VRAM_CAP", "WORLDKIT_VRAM_MARGIN_MB",
    "WORLDKIT_VRAM_EST_FACTOR", "WORLDKIT_VRAM_KERNEL_MB", "WORLDKIT_VRAM_ADAPTIVE_FACTOR", "WORLDKIT_VRAM_ESTIMATE",
    "WORLDKIT_RAM_FREE_MIN", "WORLDKIT_RAM_RESERVE_GB", "WORLDKIT_PROBE", "WORLDKIT_GPU_SLOTS", "WORLDKIT_SHARED_GPU",
    "WORLDKIT_HW_PROFILE", "WORLDKIT_FAKE_SMI", "WORLDKIT_LOOK_SCALE", "WORLDKIT_LOOK_SPP", "WORLDKIT_LOOK_EVERY",
    "WORLDKIT_STAGGER_S", "WORLDKIT_POLL_S", "WORLDKIT_WATCHDOG_PCT", "WORLDKIT_WATCHDOG_S",
    "WORLDKIT_CORES_PER_RENDER", "WORLDKIT_PIN_GPUS", "WORLDKIT_MAX_PARALLEL_SHOTS", "WORLDKIT_JOBS_PER_SHOT",
    "WORLDKIT_PREBUILD_MIN_GB", "WORLDKIT_BUILD_ENV", "WORLDKIT_RENDER_QUALITY", "WORLDKIT_FINGERPRINT",
    "WORLDKIT_SLOTS", "WORLDKIT_SLOT_MEM", "WORLDKIT_BLENDER", "WORLDKIT_FRAME_PATTERN",
}
NOT_INPUTS = {"job.json", "scene.json", "vram_history.json"}      # manifests and outputs: not build inputs
SIDE_FILES = ("tracks.json", "CREDITS.md", "fingerprint.json")


def quality_class(q, independent=True):
    """The build class of a quality: gpu_preview / gpu_fast / gpu_guide / gpu_final share one; gpu_max / gpu_hero stay apart
    unless the scene declares BUILD_QUALITY_INDEPENDENT = "all" (nothing it builds depends on the quality: dicing,
    volume steps, texture caps, resolution and samples are all set at render time, render.render_quality)."""
    if q in ("gpu_preview", "gpu_fast", "gpu_guide", "gpu_final") or (independent == "all" and str(q).startswith("gpu")):
        return "gpu"
    return q


def file_hash(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()[:16]


def env_names(extra=()):
    names = {k for k in os.environ if k.startswith("WORLDKIT_") and k not in RUNTIME_ENV}
    names |= {n.strip() for n in os.environ.get("WORLDKIT_BUILD_ENV", "").split(",") if n.strip()}
    names |= set(extra or ())
    return sorted(names)


def _git(path):
    try:
        d = path if os.path.isdir(path) else os.path.dirname(path)
        r = subprocess.run(["git", "-C", d, "rev-parse", "--show-toplevel", "HEAD"], capture_output=True,
                           text=True, timeout=10)
        top, head = r.stdout.split()[:2]
        return top, head[:12]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def inputs(scene, args, quality, files, env_extra=(), independent=False):
    """What a build depended on (written by render.py, compared by `reuse`)."""
    scene = os.path.realpath(scene)
    sdir = os.path.dirname(scene)
    data = [os.path.join(sdir, f) for f in sorted(os.listdir(sdir))
            if os.path.splitext(f)[1].lower() in (".json", ".yaml", ".yml", ".csv") and f not in NOT_INPUTS] \
        if os.path.isdir(sdir) else []
    allf = sorted({os.path.realpath(f) for f in list(files) + data + [scene] if f and os.path.isfile(f)})
    commits = {}
    for f in (scene, os.path.abspath(__file__)):
        g = _git(f)
        if g:
            commits[g[0]] = g[1]
    return {"scene": scene, "args": [str(a) for a in args], "quality": quality,
            "quality_key": quality_class(quality, independent) if independent else quality,
            "independent": independent if independent == "all" else bool(independent),
            "files": {f: file_hash(f) for f in allf},
            "env": {n: os.environ.get(n) for n in env_names(env_extra)}, "commits": commits}


def key(inp):
    core = {k: inp[k] for k in ("scene", "args", "quality_key", "files", "env")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:20]


def compare(inp, scene, args, quality):
    """None if a build with these recorded inputs is valid now for (scene, args, quality); else the reason."""
    if not inp:
        return "no build_inputs in scene.json (older build)"
    if os.path.realpath(scene) != inp["scene"]:
        return "another scene file"
    if [str(a) for a in args] != inp["args"]:
        return f"args differ ({inp['args']} vs {[str(a) for a in args]})"
    qk = quality_class(quality, inp.get("independent")) if inp.get("independent") else quality
    if qk != inp["quality_key"]:
        return f"quality {inp['quality']} vs {quality}"
    for f, h in inp["files"].items():
        if file_hash(f) != h:
            return f"{os.path.basename(f)} changed"
    names = set(inp["env"]) | set(env_names())
    for n in sorted(names):
        if os.environ.get(n) != inp["env"].get(n):
            return f"env {n}: {inp['env'].get(n)!r} then, {os.environ.get(n)!r} now"
    return None


def _meta(d):
    try:
        return json.load(open(os.path.join(d, "scene.json")))
    except (OSError, ValueError):
        return None


def find(out, scene, args, quality):
    """(sibling dir, None) for a reusable build of this shot under another mode, else (None, reasons)."""
    out = os.path.abspath(out)
    shot, mode_dir = os.path.basename(out), os.path.dirname(out)
    root, why = os.path.dirname(mode_dir), []
    for mode in MODES:
        d = os.path.join(root, mode, shot)
        if d == out or not os.path.exists(os.path.join(d, "scene.blend")):
            continue
        m = _meta(d)
        if not m:
            continue
        r = compare(m.get("build_inputs"), scene, args, quality)
        if r is None:
            return d, None
        why.append(f"{mode}/{shot}: {r}")
    return None, why


def link(src, out, quality):
    """Hard-link (or copy) src's build into out; scene.json gets this out's frame pattern and the render quality."""
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "scene.blend")
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(os.path.join(src, "scene.blend"), dst)
    except OSError:
        shutil.copy2(os.path.join(src, "scene.blend"), dst)
    for f in SIDE_FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(out, f))
    m = _meta(src)
    pat = os.environ.get("WORLDKIT_FRAME_PATTERN") or os.path.join(out, "frames", "f_" + "#" * max(
        1, os.path.basename(m["pattern"]).count("#")))
    m["pattern"], m["reused_from"] = pat, src
    for k in ("vram_measured_mb", "vram_measured", "vram_estimate_at_measure", "vram_oom_floor_mb"):
        m.pop(k, None)                            # measured under another mode's render size: not ours
    if quality != m.get("quality"):
        m["render_quality"] = quality
        bd0 = m.get("vram_breakdown") or {}
        cap = _texture_cap(quality)
        if not cap and bd0.get("textures_uncapped_mb") and bd0.get("textures_mb") is not None and \
                bd0["textures_uncapped_mb"] > bd0["textures_mb"] and m.get("vram_estimate_mb"):
            # built under a preview's texture cap, rendered without it: the full textures go to the GPU
            m["vram_estimate_mb"] = round(m["vram_estimate_mb"] + bd0["textures_uncapped_mb"] - bd0["textures_mb"])
            bd0["textures_mb"] = bd0["textures_uncapped_mb"]
        res = _preset_res(quality, m.get("res"))
        if res and res != m.get("res"):          # film/denoise/compositor scale with the pixels
            s = res[0] * res[1] / max(1, m["res"][0] * m["res"][1])
            bd = m.get("vram_breakdown") or {}
            delta = sum(bd.get(k, 0) for k in ("film_mb", "denoise_mb", "compositor_mb")) * (s - 1)
            for k in ("film_mb", "denoise_mb", "compositor_mb"):
                if k in bd:
                    bd[k] = round(bd[k] * s)
            if m.get("vram_estimate_mb"):
                m["vram_estimate_mb"] = round(m["vram_estimate_mb"] + delta)
            m["res"] = res
    with open(os.path.join(out, "scene.json"), "w") as fh:
        json.dump(m, fh, indent=1)
    os.makedirs(os.path.dirname(pat), exist_ok=True)
    return m


def _texture_cap(quality):
    """worldkit/finish.py TEXTURE_LIMIT[quality] read from the source (no Blender), None when uncapped."""
    import ast
    try:
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worldkit",
                                "finish.py"), encoding="utf-8").read()
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TEXTURE_LIMIT" for t in node.targets):
                return ast.literal_eval(node.value).get(quality)
    except (OSError, SyntaxError, ValueError):
        pass
    return None


def _preset_res(quality, cur):
    """The preset's resolution in the build's orientation (read from worldkit/finish.py without Blender)."""
    import re
    try:
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worldkit",
                                "finish.py")).read()
        m = re.search(r'"%s":\s*\(\((\d+),\s*(\d+)\)' % re.escape(quality), src)
        w, h = int(m.group(1)), int(m.group(2))
    except (OSError, AttributeError, ValueError):
        return None
    if cur and cur[0] > cur[1]:
        w, h = max(w, h), min(w, h)
    return [w, h]


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["reuse"] and len(a) >= 4:
        out, scene, quality = a[1], a[2], a[3]
        args = a[a.index("--") + 1:] if "--" in a else []
        src, why = find(out, scene, args, quality)
        if src:
            link(src, out, quality)
            print(f"REUSED {os.path.basename(os.path.dirname(src))}/{os.path.basename(src)}")
            return 0
        for w in why or []:
            print(f"no reuse: {w}")
        return 1
    if a[:1] == ["check"] and len(a) == 3:
        ma, mb = _meta(a[1]), _meta(a[2])
        if not (ma and mb):
            print("missing scene.json")
            return 2
        r = compare(ma.get("build_inputs"), mb["build_inputs"]["scene"], mb["build_inputs"]["args"],
                    mb["build_inputs"]["quality"])
        print("same build" if r is None else f"different: {r}")
        return 0 if r is None else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
