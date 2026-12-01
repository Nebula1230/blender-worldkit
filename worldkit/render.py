"""Build-once / render-many driver (run inside Blender by scripts/render_scene.sh).

  build   blender -b --python worldkit/render.py -- build SCENE.py OUT QUALITY [scene args...]
          imports SCENE.py, calls its `build(quality, args)` (which returns the bpy Scene, already
          finished: presets, look, camera), then saves OUT/scene.blend + OUT/scene.json.
  device  blender -b -y OUT/scene.blend --python worldkit/render.py -s A -e B -a -- device [SCALE]
          (used by each render job) re-enables the GPU, which is a user preference, not saved
          in the .blend, and optionally scales the resolution for quick tests.

A scene module only has to define:

    def build(quality, args):          # quality: "gpu_final", "gpu_max", "preview", ...
        ...build the world, call finish.render_preset(scene, quality), finish.look(...)...
        return scene

The saved .blend renders with `use_overwrite=False` + `use_placeholder=True`: every job renders
the whole frame range and skips frames another job has claimed, so N jobs balance themselves
and a crashed run resumes where it stopped (render_scene.sh removes empty placeholders first).
"""
import importlib.util
import json
import os
import sys
import time

import bpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _load(path):
    spec = importlib.util.spec_from_file_location("worldkit_scene", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                  # scene modules may hand themselves to worldkit.shot.run
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


def build(scene_path, out, quality, args):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    sc = _load(scene_path).build(quality, args)
    if sc is None:
        sc = bpy.context.scene
    if quality.startswith("gpu") and os.environ.get("WORLDKIT_FREEZE", "1") != "0":
        from worldkit import gpu                  # no per-frame CPU work that would leave the GPU idle
        gpu.freeze_for_gpu(sc)
    r = sc.render
    pattern = os.environ.get("WORLDKIT_FRAME_PATTERN", os.path.join(out, "frames", "f_####"))
    os.makedirs(os.path.dirname(pattern), exist_ok=True)
    r.filepath = pattern
    r.use_file_extension = True
    r.image_settings.file_format = "PNG"
    r.use_overwrite = False          # skip finished frames (resume)
    r.use_placeholder = True         # claim a frame before rendering it (parallel jobs)
    try:
        from worldkit import assets
        cp = assets.write_credits(out, sc)
        if cp:
            print("CREDITS", cp, flush=True)
    except Exception as e:
        print(f"[render] credits not written ({type(e).__name__}: {e})", flush=True)
    try:
        from worldkit import track
        tp = track.write(out, sc)
        if tp:
            print("TRACKS", tp, flush=True)
    except Exception as e:
        print(f"[render] tracks not written ({type(e).__name__}: {e})", flush=True)
    if os.environ.get("WORLDKIT_FINGERPRINT") == "1":
        from worldkit import fingerprint                # compare builds without rendering (refactors)
        print("FINGERPRINT", fingerprint.write(out, sc), flush=True)
    bpy.ops.file.make_paths_absolute()
    blend = os.path.join(out, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)
    meta = {"scene": os.path.abspath(scene_path), "quality": quality, "args": args,
            "frame_start": sc.frame_start, "frame_end": sc.frame_end, "frame_step": sc.frame_step,
            "fps": sc.render.fps, "engine": r.engine, "res": [r.resolution_x, r.resolution_y],
            "samples": getattr(sc.cycles, "samples", None) if r.engine == "CYCLES" else None,
            "pattern": pattern, "build_s": round(time.time() - t0, 1)}
    with open(os.path.join(out, "scene.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("BUILD", json.dumps(meta), flush=True)


def device(scale=None):
    from worldkit import gpu
    sc = bpy.context.scene
    if sc.render.engine == "CYCLES" and sc.cycles.device == "GPU":
        if gpu.require_gpu() is None:      # CPU on purpose (WORLDKIT_ALLOW_CPU=1)
            sc.cycles.device = "CPU"
    if scale:
        sc.render.resolution_percentage = int(scale)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "build":
        try:
            build(argv[1], argv[2], argv[3], argv[4:])
        except BaseException:                      # Blender would exit 0 after a script error: make it fail
            import traceback
            traceback.print_exc()
            print("BUILD FAILED", flush=True)
            sys.stdout.flush()
            os._exit(1)
    elif argv and argv[0] == "device":
        # Blender runs this script where --python appears, then its own -s/-e/-a flags
        device(argv[1] if len(argv) > 1 and argv[1].isdigit() else None)
    else:
        raise SystemExit("usage: render.py -- build SCENE.py OUT QUALITY [args] | device [SCALE]")
