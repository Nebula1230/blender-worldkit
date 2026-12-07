#!/usr/bin/env python3
"""The asset modeling stage from the command line (worldkit/modeling.py does the Blender work).

    python3 scripts/assets.py check  ASSETS_SRC                       # the list: plug-ins, params, roles, sizes
    python3 scripts/assets.py build  ASSETS_SRC OUT [--only a,b]      # model, deepen, QA, store (Blender, CPU)
    python3 scripts/assets.py sheet  OUT [--only a,b] [--jobs N|auto] [--dry]   # review views (GPU) + ASSET_SHEET.png
    python3 scripts/assets.py contact OUT                             # redo ASSET_SHEET.png from the rendered views
    python3 scripts/assets.py status --job job.json                   # approved / latest / verdict per asset
    python3 scripts/assets.py approve --job job.json a,b | --all-ok    # pin them in <project>/assets.lock.json

ASSETS_SRC: a .py file with an ASSETS table or a .json file of the same shape (worldkit/modeling.py docstring).
On the GPU machine: `job.py job.json --assets` runs build + sheet + the contact sheet and packs the results
(the library units come back with them); job.json "assets": the ASSETS_SRC path, relative to job.json.
The laptop builds through scripts/blender_slot.sh (memory cap) and never renders: `sheet --dry` sets up only.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "post"))


def blender():
    for p in (os.environ.get("BLENDER"),
              os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "blender", "blender")):
        if p and os.path.exists(p):
            return p
    import glob
    import shutil
    found = sorted(glob.glob(os.path.expanduser("~/Documents/engineering-reels/tools/blender-*/blender")))
    return (found[-1] if found else None) or shutil.which("blender") or sys.exit("no Blender: set BLENDER=/path")


def run_blender(args, slot=True):
    cmd = [blender(), "-b", "--python-exit-code", "1", "--python", os.path.join(REPO, "worldkit", "modeling.py"),
           "--"] + args
    if slot and os.environ.get("WORLDKIT_GPU_MACHINE") != "1" and os.path.exists(os.path.join(HERE, "blender_slot.sh")):
        cmd = [os.path.join(HERE, "blender_slot.sh")] + cmd
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


SHEET_JOBS = 3          # Blender processes sharing one GPU for the review views (--jobs auto on a GPU machine)
PREBUILT_FILES = ("assets.blend", "assets.json", "ASSETS.md", "BUILD.json")   # what a review run takes from a laptop build


def prebuilt_problems(stamp, engine, project, only=None):
    """Why a laptop build (its OUT/BUILD.json `stamp`, modeling.build_stamp) cannot stand in for the GPU machine's
    own build in a review run at commits `engine` / `project`; [] when it can. The run must stay what the commits
    make: the same commits, no uncommitted change, every file packed inside the .blend, every asset asked for built
    (and built without error)."""
    out = []
    if not stamp:
        return ["no BUILD.json: rebuild it with scripts/assets.py build (the engine writes it)"]
    for side, want in (("engine", engine), ("project", project)):
        got = stamp.get(side) or {}
        if got.get("commit") != want:
            out.append(f"{side} built at {str(got.get('commit'))[:12]}, the launch is at {str(want)[:12]}: rebuild")
        if got.get("dirty"):
            out.append(f"{side} had uncommitted changes when it was built: commit, then rebuild")
    if stamp.get("external"):
        out.append(f"{len(stamp['external'])} file(s) outside the .blend (not packed): "
                   + ", ".join(stamp["external"][:3]))
    built = set(stamp.get("built") or [])
    missing = sorted(set(only or stamp.get("assets") or []) - built)
    if missing:
        out.append(f"not built (or failed): {', '.join(missing)}")
    if not only and stamp.get("only"):
        out.append(f"built with --only {','.join(stamp['only'])}: the run asks for every asset")
    return out


def sheet_parts(out, only=None, jobs=1):
    """The assets to render split into at most `jobs` groups of balanced cost (heaviest first: a set seen from
    inside costs ~18 per review frame, any other asset 2), so several Blender processes share one GPU: while one
    loads the file, syncs the scene or writes images (CPU), another renders."""
    rep = json.load(open(os.path.join(out, "assets.json")))
    names = [n for n, r in rep.items() if "error" not in r and (not only or n in only)]

    def cost(n):
        e = rep[n].get("entry") or {}
        rf = e.get("review_frame")
        frames = len(rf) if isinstance(rf, (list, tuple)) else 1
        return 18 * frames if e.get("role") == "set" else 2     # SET_REVIEW views: ~15 s each, 3 cameras
    parts = [[] for _ in range(max(1, min(jobs, len(names))))]
    load = [0] * len(parts)
    for n in sorted(names, key=cost, reverse=True):
        i = load.index(min(load))
        parts[i].append(n)
        load[i] += cost(n)
    return [p for p in parts if p]


def run_sheet(out, only=None, jobs=1, dry=False):
    """Render the review views with `jobs` Blender processes at once (sheet_parts), then merge their views.json /
    views_flat.json. Returns the worst exit code."""
    parts = sheet_parts(out, only, jobs)
    if len(parts) <= 1:
        names = parts[0] if parts else []
        return run_blender(["sheet", out] + (["--only", ",".join(names)] if only else []) + (["--dry"] if dry else []))
    procs = []
    for i, names in enumerate(parts):
        cmd = [blender(), "-b", "--python-exit-code", "1", "--python", os.path.join(REPO, "worldkit", "modeling.py"),
               "--", "sheet", out, "--only", ",".join(names), "--part", str(i)] + (["--dry"] if dry else [])
        if os.environ.get("WORLDKIT_GPU_MACHINE") != "1" and os.path.exists(os.path.join(HERE, "blender_slot.sh")):
            cmd = [os.path.join(HERE, "blender_slot.sh")] + cmd
        log = open(os.path.join(out, f"sheet_{i}.log"), "w")
        print(f"+ sheet part {i}: {', '.join(names)} (log {log.name})", flush=True)
        procs.append((i, names, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    rc = 0
    views, flat = {}, {}
    for i, names, pr, log in procs:
        code = pr.wait()
        log.close()
        rc = max(rc, code)
        for name, into in ((f"views_{i}.json", views), (f"views_flat_{i}.json", flat)):
            p = os.path.join(out, name)
            if os.path.exists(p):
                into.update(json.load(open(p)))
                os.remove(p)
        tail = open(os.path.join(out, f"sheet_{i}.log"), errors="replace").read().splitlines()
        print(f"== sheet part {i} ({', '.join(names)}): exit {code}", flush=True)
        for line in tail:
            if line.startswith(("[modeling]", "Traceback", "RuntimeError", "Error")) or "FLAT VIEW" in line:
                print("   " + line, flush=True)
        if code:
            print("\n".join("   " + x for x in tail[-30:]), flush=True)
    json.dump(views, open(os.path.join(out, "views.json"), "w"), indent=1)
    if not dry:
        json.dump(flat, open(os.path.join(out, "views_flat.json"), "w"), indent=1)
    return rc


def project_of(job):
    """(assets source path, project dir holding assets.lock.json) from a job.json."""
    m = json.load(open(job))
    src = m.get("assets")
    if not src:
        sys.exit(f'{job}: no "assets" entry (the path of the ASSETS list, relative to job.json)')
    src = src if os.path.isabs(src) else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(job)), src))
    return src, os.path.dirname(src)


def cmd_check(src):
    from worldkit import modeling, registry
    registry.load_plugins(kits="all", paths=modeling.project_plugins(src))
    assets = modeling.load_assets(src) if src.endswith(".json") else _assets_without_bpy(src)
    errs = modeling.validate(assets)
    print("\n".join(errs) if errs else f"{len(assets)} asset(s) OK: {', '.join(assets)}")
    return 1 if errs else 0


def _assets_without_bpy(src):
    """An ASSETS table from a .py file that may import Blender modules at the top: read the literal."""
    import ast
    tree = ast.parse(open(src).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ASSETS" for t in node.targets):
            return ast.literal_eval(node.value)
    sys.exit(f"{src}: no literal ASSETS = {{...}} table")


def contact(out, views=None):
    """OUT/ASSET_SHEET.png: one row per asset (its review views), labelled with the verdict and size."""
    import reelpost
    views = views or json.load(open(os.path.join(out, "views.json")))
    # paths written on the GPU machine: found again under this OUT folder (the sheet can be redone anywhere)
    views = {n: [p if os.path.exists(p) else os.path.join(out, "views", n, os.path.basename(p)) for p in ps]
             for n, ps in views.items()}
    rep = json.load(open(os.path.join(out, "assets.json")))
    cells, texts = [], []
    cols = 6                                            # rows of six; a library of pieces wraps over several rows
    row = 0
    for name, paths in views.items():
        q = rep[name]["qa"]
        texts.append((row, 0, f"{name}: {q['verdict']}, {q.get('tris', 0):,} tris, {q.get('dims')} m"))
        n = max(1, (len(paths) + cols - 1) // cols) * cols
        for k in range(n):
            cells.append(paths[k] if k < len(paths) else None)
        row += n // cols
    blank = os.path.join(out, "views", "_blank.png")
    if any(c is None for c in cells):
        first = next(c for c in cells if c)
        subprocess.run([reelpost.FFMPEG, "-v", "error", "-y", "-i", first, "-vf", "geq=r=24:g=24:b=24",
                        "-frames:v", "1", blank], check=True)
        cells = [c or blank for c in cells]
    if not cells or not all(os.path.exists(c) for c in cells):
        print("contact sheet skipped: views not rendered", flush=True)
        return None
    dst = os.path.join(out, "ASSET_SHEET.png")
    work = os.path.join(out, "views")
    reelpost.sheet(cells, cols, 360, 360, 36, texts, dst, work, "asset_sheet")
    return dst


def cmd_status(job):
    from worldkit import library as lib, modeling
    src, proj = project_of(job)
    assets = modeling.load_assets(src) if src.endswith(".json") else _assets_without_bpy(src)
    lock = modeling.read_lock(proj)
    print(f"{'asset':24s} {'approved':16s} {'latest':16s} verdict")
    for name in assets:
        try:
            it = lib.get(f"model/{name}")
            latest, verdict = f"@{it['version']}", (it.get("params") or {}).get("qa_verdict", "?")
        except KeyError:
            latest, verdict = "-", "not built"
        print(f"{name:24s} {(lock.get(name) or {}).get('ref', '-'):16s} {latest:16s} {verdict}")
    return 0


def cmd_approve(job, names, all_ok=False, note=""):
    from worldkit import library as lib, modeling
    src, proj = project_of(job)
    assets = modeling.load_assets(src) if src.endswith(".json") else _assets_without_bpy(src)
    if all_ok:
        names = []
        for n in assets:
            try:
                if (lib.get(f"model/{n}").get("params") or {}).get("qa_verdict") == "ok":
                    names.append(n)
            except KeyError:
                pass
    unknown = [n.split("@")[0] for n in names if n.split("@")[0] not in assets]
    if unknown:
        sys.exit(f"not in the asset list: {', '.join(unknown)}")
    lock = modeling.approve(proj, names, note)
    print(f"approved {len(names)}: {', '.join(names) or '-'} -> {modeling.lock_path(proj)} ({len(lock)} in all)")
    return 0


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        print(__doc__)
        return 2
    cmd, rest = a[0], a[1:]

    def opt(name):
        return rest[rest.index(name) + 1] if name in rest and rest.index(name) + 1 < len(rest) else None
    only = opt("--only")
    extra = ["--only", only] if only else []
    if "--only" in rest:                                        # names after --only are one comma-separated word
        after = rest[rest.index("--only") + 2:]
        stray = [x for x in after if not x.startswith("--") and x not in (opt("--jobs"), opt("--job"), opt("--note"))]
        if stray:
            sys.exit(f"{cmd}: {' '.join(stray)} after --only {only}: give the names comma-separated "
                     f"(--only {','.join([only] + stray)})")
    if cmd == "check":
        return cmd_check(rest[0])
    if cmd == "build":
        return run_blender(["build", os.path.abspath(rest[0]), os.path.abspath(rest[1])] + extra)
    if cmd == "sheet":
        out = os.path.abspath(rest[0])
        jobs = opt("--jobs") or ("auto" if os.environ.get("WORLDKIT_GPU_MACHINE") == "1" else "1")
        jobs = SHEET_JOBS if jobs == "auto" else int(jobs)
        rc = run_sheet(out, set(only.split(",")) if only else None, jobs, dry="--dry" in rest)
        if rc == 0 and "--dry" not in rest:
            print("SHEET", contact(out), flush=True)
        return rc
    if cmd == "contact":                                    # redo OUT/ASSET_SHEET.png from rendered views
        print("SHEET", contact(os.path.abspath(rest[0])))
        return 0
    if cmd == "status":
        return cmd_status(opt("--job"))
    if cmd == "approve":
        names = [x for x in rest if not x.startswith("--") and x != opt("--job") and x != opt("--note")]
        return cmd_approve(opt("--job"), ",".join(names).split(",") if names else [], "--all-ok" in rest,
                           opt("--note") or "")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
