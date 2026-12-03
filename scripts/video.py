#!/usr/bin/env python3
"""One CLI for a video written as one YAML spec (worldkit/spec). System Python with PyYAML (`pip install pyyaml`);
Blender only ever reads the compiled JSON.

    python3 scripts/video.py check video.yaml          # schema + plug-ins + licences; errors name the file and line
    python3 scripts/video.py compile video.yaml [-o DIR]   # -> video.resolved.json, job.json, reel.json, video_scene.py
    python3 scripts/video.py plan video.yaml           # shots, frames, steps by stage, camera chain, licences
    python3 scripts/video.py build video.yaml A [--quality gpu_preview] [--out DIR] [--fingerprint]
                                                       # headless CPU build of shot A through worldkit/render.py, in
                                                       # a Blender slot (scripts/blender_slot.sh); never renders
    python3 scripts/video.py bundle video.yaml [--list]    # the GPU bundle (make_bundle.py on the compiled job.json)
    python3 scripts/video.py catalogue [--out docs/catalogue.md] [--json]   # every plug-in, from the registry

Render on the GPU machine as for any video: `python3 scripts/job.py path/to/job.json --preview`.
Blender: --blender, $WORLDKIT_BLENDER, $BLENDER, $WORLDKIT_TOOLS/blender/blender (else <repo>/tools), ~/Documents/engineering-reels/tools/blender-4.5.17-linux-x64/blender, PATH.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from worldkit import registry as R  # noqa: E402
from worldkit.spec import catalogue, compile as C, load as L  # noqa: E402

SUMMARY = ("SHOT", "BUILD", "TERRAIN", "FINGERPRINT", "TRACKS", "CREDITS", "SKY", "[hero]", "[lighting]",
           "[medieval_cairo]", "Traceback", "Error", "error", "FAILED", "StepError")


def _check(spec, quiet=False):
    try:
        res = C.check(spec)
    except L.LoadError as e:
        print(f"error   {e}")
        return None
    if not quiet or not res.ok:
        print(res.report())
    return res


def cmd_check(a):
    res = _check(a.spec)
    if res is None or not res.ok or (a.strict and res.warnings):
        return 1
    d = res.data
    print(f"ok: {d['meta']['name']}, {len(d['shots'])} shots, {max(s['span'][1] for s in d['shots']):g} s at "
          f"{d['meta']['fps']} fps, {len({u for u, _, _ in res.uses})} plug-ins, assets.use {d['assets']['use']}")
    return 0


def cmd_compile(a):
    try:
        res, paths = C.compile_spec(a.spec, a.out)
    except L.LoadError as e:
        print(f"error   {e}")
        return 1
    if not res.ok:
        print(res.report())
        return 1
    if res.warnings:
        print("\n".join(f"warning {w}" for w in res.warning_lines()))
    for k, p in paths.items():
        print(f"wrote {p}")
    return 0


def cmd_plan(a):
    res = _check(a.spec, quiet=True)
    if res is None or not res.ok:
        return 1
    d = res.data
    m = d["meta"]
    print(f"== {m['name']}: {len(d['shots'])} shots, {m['fps']} fps, formats "
          f"{', '.join(f['id'] + ' ' + 'x'.join(map(str, f['size'])) for f in m['formats'])}; assets.use {d['assets']['use']}")
    if d["kits"]:
        print(f"   kits: {', '.join(d['kits'])}")
    for s in d["shots"]:
        q = ", ".join(f"{k} {v}" for k, v in s["quality"].items()) or "default quality"
        print(f"-- shot {s['id']}: {s['span'][0]:g}-{s['span'][1]:g} s, frames {s['frames'][0]}-{s['frames'][1]}, "
              f"world {s['world'] or '-'}, {q}, out {s['transition']['type']}")
        for stage in R.STAGES:
            sts = [st for st in s["steps"] if st["stage"] == stage]
            if sts:
                print(f"   {stage:<12} " + ", ".join(f"{st['id']}" + (f"={st['use']}" if st["id"] != st["use"] else "")
                                                  for st in sts))
            if stage == "shot" and s["camera"]:
                print(f"   {'camera':<12} " + " -> ".join(c["use"] for c in s["camera"]))
        if s["config"]:
            print(f"   {'config':<12} " + ", ".join(f"{k}={v}" for k, v in s["config"].items()))
    nc = [x for x in d["licences"] if x["class"] != "commercial"]
    print(f"licences: {len(d['licences'])} items" + (f", not commercial: {', '.join(x['name'] for x in nc)}" if nc else
                                                       ", all allow commercial use"))
    return 0


def blender_path(arg=None):
    for c in (arg, os.environ.get("WORLDKIT_BLENDER"), os.environ.get("BLENDER"),
              os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "blender", "blender"),
              os.path.expanduser("~/Documents/engineering-reels/tools/blender-4.5.17-linux-x64/blender"), shutil.which("blender")):
        if c and os.path.exists(c):
            return c
    sys.exit("video.py build: Blender not found (--blender, $WORLDKIT_BLENDER)")


def cmd_build(a):
    out_dir = os.path.abspath(a.compiled or os.path.dirname(os.path.abspath(a.spec)))
    res, paths = C.compile_spec(a.spec, out_dir)
    if not res.ok:
        print(res.report())
        return 1
    shots = [s["id"] for s in res.data["shots"]]
    todo = shots if a.shot == "all" else a.shot.split(",")
    for sid in todo:
        if sid not in shots:
            print(f"error   no shot {sid!r} (shots: {', '.join(shots)})")
            return 1
    job = json.load(open(paths["job.json"]))
    env = dict(job.get("env") or {}, WORLDKIT_ALLOW_CPU="1")
    if a.fingerprint:
        env["WORLDKIT_FINGERPRINT"] = "1"
    blender = blender_path(a.blender)
    rc_all = 0
    for sid in todo:
        out = os.path.abspath(os.path.join(a.out or os.path.join(out_dir, "out_build", res.data["meta"]["name"]), sid))
        os.makedirs(out, exist_ok=True)
        log = os.path.join(out, "build.log")
        cmd = [os.path.join(REPO, "scripts", "blender_slot.sh"), "env"] + [f"{k}={v}" for k, v in env.items()] + \
            [blender, "-b", "--python-exit-code", "1", "--python", os.path.join(REPO, "worldkit", "render.py"), "--",
             "build", paths["video_scene.py"], out, a.quality, "--seg", sid]
        print(f"== build {sid} ({a.quality}) -> {out}  [log {log}]", flush=True)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=out_dir)
        for line in open(log, errors="replace"):
            if line.startswith(SUMMARY) or "step " in line[:60]:
                print("   " + line.rstrip()[:240])
        print(f"== {sid}: {'ok' if rc == 0 else f'FAILED (exit {rc})'}")
        rc_all = rc_all or rc
    return rc_all


def _make_bundle():
    spec = importlib.util.spec_from_file_location("make_bundle", os.path.join(REPO, "scripts", "make_bundle.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_bundle(a):
    res, paths = C.compile_spec(a.spec, a.out)
    if not res.ok:
        print(res.report())
        return 1
    mb = _make_bundle()
    argv = sys.argv
    try:
        sys.argv = ["make_bundle.py", paths["job.json"]] + (["--list"] if a.list else [])
        mb.main()
    finally:
        sys.argv = argv
    return 0


def cmd_catalogue(a):
    R.load_plugins(kits="all")
    if a.json:
        print(json.dumps(R.list_plugins(), indent=1, default=str))
        return 0
    out = a.out or os.path.join(REPO, "docs", "catalogue.md")
    with open(out, "w") as fh:
        fh.write(catalogue.markdown())
    print(f"wrote {out}: {len(R.names())} plug-ins")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py", description="Video spec CLI (worldkit/spec).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="validate a spec")
    p.add_argument("spec")
    p.add_argument("--strict", action="store_true", help="warnings fail too")
    p = sub.add_parser("compile", help="write video.resolved.json, job.json, reel.json, video_scene.py")
    p.add_argument("spec")
    p.add_argument("-o", "--out", help="output folder (default: next to the spec)")
    p = sub.add_parser("plan", help="what each shot builds")
    p.add_argument("spec")
    p = sub.add_parser("build", help="headless CPU build of shots (no render), in a Blender slot")
    p.add_argument("spec")
    p.add_argument("shot", help="a shot id, A,B or all")
    p.add_argument("--quality", default="gpu_preview")
    p.add_argument("--out", help="build output root (default <spec dir>/out_build/<name>)")
    p.add_argument("--compiled", help="where the compiled files go (default: next to the spec)")
    p.add_argument("--blender")
    p.add_argument("--fingerprint", action="store_true", help="also write OUT/fingerprint.json")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("bundle", help="the GPU bundle of the compiled job.json")
    p.add_argument("spec")
    p.add_argument("-o", "--out")
    p.add_argument("--list", action="store_true")
    p = sub.add_parser("catalogue", help="docs/catalogue.md from the registry")
    p.add_argument("--out")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "compile": cmd_compile, "plan": cmd_plan, "build": cmd_build, "bundle": cmd_bundle,
            "catalogue": cmd_catalogue}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
