#!/usr/bin/env python3
"""The asset modeling stage from the command line (worldkit/modeling.py does the Blender work).

    python3 scripts/assets.py check  ASSETS_SRC                       # the list: plug-ins, params, roles, sizes
    python3 scripts/assets.py build  ASSETS_SRC OUT [--only a,b]      # model, deepen, QA, store (Blender, CPU)
    python3 scripts/assets.py sheet  OUT [--only a,b] [--dry]          # review views (GPU) + OUT/ASSET_SHEET.png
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
    if cmd == "check":
        return cmd_check(rest[0])
    if cmd == "build":
        return run_blender(["build", os.path.abspath(rest[0]), os.path.abspath(rest[1])] + extra)
    if cmd == "sheet":
        out = os.path.abspath(rest[0])
        rc = run_blender(["sheet", out] + extra + (["--dry"] if "--dry" in rest else []))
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
