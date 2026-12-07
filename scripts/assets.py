#!/usr/bin/env python3
"""The asset modeling stage from the command line (worldkit/modeling.py does the Blender work).

    python3 scripts/assets.py check  ASSETS_SRC                       # the list: plug-ins, params, roles, sizes
    python3 scripts/assets.py build  ASSETS_SRC OUT [--only a,b]      # model, deepen, QA, store (Blender, CPU)
    python3 scripts/assets.py sheet  OUT [--only a,b] [--jobs N|auto] [--dry] [--fresh]   # review views (GPU) +
                                      # ASSET_SHEET.png; resumes: views this build already rendered are kept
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
import re
import subprocess
import sys
import time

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


SHEET_MAX = 6           # most Blender processes on one machine for the review views (--jobs auto)
SHEET_HEADROOM = 1.4    # a worker is added only if the card and the RAM hold one more this much bigger than
                        # the biggest so far (the next asset it takes may be heavier; 1.15 crashed a 16 GB card)
SHEET_POLL = 2.0        # seconds between two looks at the workers
PREBUILT_FILES = ("assets.blend", "assets.json", "ASSETS.md", "BUILD.json")   # what a review run takes from a laptop build


def commit_tree(d, commit):
    """The git tree (content) of `commit` in the repo at `d`; "" when git can't tell."""
    r = subprocess.run(["git", "-C", d, "rev-parse", f"{commit}^{{tree}}"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def draft_note(drift, report, only=None):
    """The JOB_REPORT / ASSETS.md lines of a draft review: why its build is not the launch commits' and the exact
    library versions it shows, to approve as name@v (a plain name pins the latest version, maybe another build)."""
    refs = [r.get("ref") for n, r in sorted((report or {}).items()) if r.get("ref") and (not only or n in only)]
    return ["**DRAFT review**: this build is not the launch commits' build:"] + [f"  - {d}" for d in drift] + \
        ["  Approve only what you saw, by version: " + (", ".join(x.split("/", 1)[-1] for x in refs) or "-")]


def prebuilt_drift(stamp, engine, project, trees=None):
    """How a laptop build differs from what the launch commits make ([] = it is their build): the same files (the
    stamp's tree equals the launch commit's tree in `trees` {"engine", "project"}: a build made on uncommitted files
    that were then committed as they were is that commit's build), or else the same commits, clean."""
    out = []
    for side, want in (("engine", engine), ("project", project)):
        got = stamp.get(side) or {}
        tree = (trees or {}).get(side)
        if tree and got.get("tree") == tree:
            continue                                     # the very files the launch commit holds
        if got.get("commit") != want:
            out.append(f"{side} built at {str(got.get('commit'))[:12]}, the launch is at {str(want)[:12]}: rebuild")
        if got.get("dirty"):
            out.append(f"{side} had uncommitted changes when it was built: commit, then rebuild")
    return out


def prebuilt_problems(stamp, engine, project, only=None, trees=None, draft=False):
    """Why a laptop build (its OUT/BUILD.json `stamp`, modeling.build_stamp) cannot stand in for the GPU machine's
    own build in a review run at commits `engine` / `project`; [] when it can: no drift from the commits
    (prebuilt_drift), every file packed inside the .blend, every asset asked for built (and built without error).
    draft: the drift is allowed (a quick look at a build that the commits did not make; the report says so and names
    the library versions it shows, see draft_note); a build that cannot render still is not."""
    if not stamp:
        return ["no BUILD.json: rebuild it with scripts/assets.py build (the engine writes it)"]
    out = [] if draft else prebuilt_drift(stamp, engine, project, trees)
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


def sheet_done(out, names):
    """The review views already rendered from THIS build, kept across machines (a run's outputs are pushed to
    storage every WK_SYNC_EVERY s and pulled back by `cloud.py launch --resume`): the merged views.json and the
    per-worker views_<i>.json an interrupted worker left (written after every asset). An asset counts when every
    one of its images exists and is newer than OUT/assets.blend (a rebuild rewrites it: older views are stale).
    Returns (views {name: [paths]}, flat {path: spread}); the per-worker files read are removed (merged here)."""
    blend = os.path.join(out, "assets.blend")
    if not os.path.exists(blend):
        return {}, {}
    t_build = os.path.getmtime(blend)
    seen, flat = {}, {}
    files = [f for f in sorted(os.listdir(out)) if re.fullmatch(r"views(_\d+)?\.json", f)]
    for f in files:
        try:
            seen.update(json.load(open(os.path.join(out, f))))
        except (OSError, ValueError):
            pass
        fp = os.path.join(out, f.replace("views", "views_flat", 1))
        try:
            flat.update(json.load(open(fp)))
        except (OSError, ValueError):
            pass
    for f in files:
        if f != "views.json":
            os.remove(os.path.join(out, f))
            fp = os.path.join(out, f.replace("views", "views_flat", 1))
            if os.path.exists(fp):
                os.remove(fp)

    def at(n, p):                                   # as recorded, else under OUT/views/<name>/ (another machine's
        q = p if os.path.isabs(p) else os.path.join(out, p)            # absolute path: fetched or pulled here)
        return q if os.path.exists(q) else os.path.join(out, "views", n, os.path.basename(p))
    views = {}
    for n, ps in seen.items():
        here = [at(n, p) for p in ps]
        if n in names and here and all(os.path.exists(p) and os.path.getmtime(p) >= t_build for p in here):
            views[n] = here
    moved = {p: at(n, p) for n, ps in seen.items() if n in views for p in ps}
    return views, {moved[p]: v for p, v in flat.items() if p in moved}


def sheet_queue(out, only=None, skip=()):
    """The shared review queue (worldkit/modeling.py claim): one empty file per asset in OUT/sheet_queue, named
    "<rank>_<name>", heaviest first (sheet_parts' cost), so the first worker takes a set seen from inside and the
    memory measured on it is the most any asset will need; `skip`: assets already rendered (sheet_done). Returns
    (queue dir, names: every asset of the sheet, skipped ones included)."""
    names = [n for part in sheet_parts(out, only, 1) for n in part]
    q = os.path.join(out, "sheet_queue")
    import shutil
    shutil.rmtree(q, ignore_errors=True)
    os.makedirs(q)
    for k, n in enumerate(names):
        if n not in skip:
            open(os.path.join(q, f"{k:04d}_{n}"), "w").close()
    return q, names


def queue_left(q):
    return len([f for f in os.listdir(q) if f != "taken" and not f.startswith(".")]) if os.path.isdir(q) else 0


def may_add(running, warm, left, cap, free_vram_mb, free_ram_mb, per_vram_mb, per_ram_mb, cores_left=None):
    """Whether the review sheet starts one more Blender worker now (the --jobs auto scheduler, run_sheet): every
    running worker has rendered (its memory is measured, no load still to come), assets are still waiting, the
    count is under the cap, and the card and the RAM hold one more worker as big as the biggest so far
    (SHEET_HEADROOM). A worker that loads, syncs or writes images keeps the CPU busy while another renders: more
    workers, a busier GPU, until memory says stop."""
    if running >= cap or left <= 0 or warm < running:
        return False
    if running == 0:
        return True
    if cores_left is not None and cores_left < 1:
        return False
    if per_vram_mb is None or per_ram_mb is None:
        return False
    return free_vram_mb >= SHEET_HEADROOM * per_vram_mb and free_ram_mb >= SHEET_HEADROOM * per_ram_mb


def _rendered(log_path):
    """Images a worker has written so far (Blender prints "Saved: '<path>'" after each)."""
    try:
        return open(log_path, errors="replace").read().count("Saved:")
    except OSError:
        return 0


def _vm_hwm_mb(pid):
    """Peak resident memory of a process and its children (MB), from /proc; 0 if unreadable."""
    tot = 0
    pids = [pid]
    while pids:
        p = pids.pop()
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmHWM:"):
                    tot += int(line.split()[1]) // 1024
            for t in os.listdir(f"/proc/{p}/task"):
                pids += [int(c) for c in open(f"/proc/{p}/task/{t}/children").read().split()]
        except (OSError, ValueError):
            pass
    return tot


def _sheet_cmd(out, i, q, only, dry):
    cmd = [blender(), "-b", "--python-exit-code", "1", "--python", os.path.join(REPO, "worldkit", "modeling.py"),
           "--", "sheet", out, "--queue", q, "--part", str(i)] + \
          (["--only", ",".join(sorted(only))] if only else []) + (["--dry"] if dry else [])
    if os.environ.get("WORLDKIT_GPU_MACHINE") != "1" and os.path.exists(os.path.join(HERE, "blender_slot.sh")):
        cmd = [os.path.join(HERE, "blender_slot.sh")] + cmd
    return cmd


def run_sheet(out, only=None, jobs=1, dry=False, poll=SHEET_POLL, fresh=False):
    """Render the review views with Blender workers sharing one queue (sheet_queue; each takes the next asset
    when it is free, so none waits on a slow part while the others idle), then merge their views_<i>.json /
    views_flat_<i>.json (written after every asset). jobs: an int starts that many workers at once; "auto" starts
    one, measures it once it has rendered, and adds workers while may_add says the machine holds one more as big as
    the biggest worker so far (its own VRAM peak, nvidia-smi per process; the card total over the workers when the
    container hides PIDs).
    A worker that dies: what it finished is kept; the asset it was on is retried once, ALONE, after the queue is
    done and every other worker has exited (2026-12-07: six workers on a 16 GB card, the Escher room hit "illegal
    memory access" and was simply missing); no worker is added after a crash. Resumes: assets whose views this
    build already rendered (sheet_done: an earlier machine of the run, pushed to storage as it went) are kept, not
    rendered again, unless `fresh`. Returns 0 when every asset has its views, else the crash's exit code (1 if
    none)."""
    all_names = [n for part in sheet_parts(out, only, 1) for n in part]
    kept, kept_flat = ({}, {}) if fresh or dry else sheet_done(out, set(all_names))
    if kept:
        print(f"== resume: {len(kept)} asset(s) already rendered from this build: {', '.join(sorted(kept))}",
              flush=True)
    q, names = sheet_queue(out, only, set(kept))
    if not queue_left(q):
        workers_needed = False
    else:
        workers_needed = True
    auto = jobs == "auto"
    cap = min(len(names), SHEET_MAX) if auto else max(1, min(int(jobs), len(names) or 1))
    hw = None
    if auto:
        import gpuplan
        hw = gpuplan.detect(out)
        cap = max(1, min(cap, (hw.get("cpu_cores") or 4) // 4 or 1))
        base_used = sum(gpuplan.live_used(hw).values())
        total = sum(g["vram_mb"] for g in hw["gpus"])
        margin = sum(gpuplan.margin_mb(g["vram_mb"]) for g in hw["gpus"])
        if not hw["gpus"]:
            cap = 1
    workers, done = [], []
    per_vram = per_ram = None
    peak_pid = {}                                       # worker pid -> its VRAM peak (MiB) seen so far
    retried, pending, failed = set(), [], {}            # crashed assets: to retry alone / failed twice (-> exit)
    alone = False

    def start():
        i = len(workers) + len(done)
        log = open(os.path.join(out, f"sheet_{i}.log"), "w")
        pr = subprocess.Popen(_sheet_cmd(out, i, q, only, dry), stdout=log, stderr=subprocess.STDOUT)
        print(f"+ sheet worker {i} ({queue_left(q)} asset(s) waiting{', alone: a retry' if alone else ''}, "
              f"log {log.name})", flush=True)
        workers.append((i, pr, log))

    def taken_by(i):
        t = os.path.join(q, "taken")
        return [f.split("_", 1)[1].rsplit(".", 1)[0] for f in sorted(os.listdir(t) if os.path.isdir(t) else [])
                if f.rsplit(".", 1)[-1] == str(i)]                 # in the order taken (rank)

    def finished_by(i):
        p = os.path.join(out, f"views_{i}.json")
        try:
            return set(json.load(open(p)))
        except (OSError, ValueError):
            return set()
    if workers_needed:
        start()
        if not auto:
            while len(workers) < cap and queue_left(q):
                start()
    while workers or pending:
        for w in list(workers):
            i, pr, log = w
            code = pr.poll()
            if code is None:
                continue
            workers.remove(w)
            log.close()
            done.append((i, code))
            if code:
                lost = [n for n in taken_by(i) if n not in finished_by(i)]
                for n in lost:
                    if n in retried:
                        failed[n] = code
                        print(f"   worker {i} died (exit {code}) on {n} again, alone: not rendered", flush=True)
                    else:
                        retried.add(n)
                        pending.append(n)
                        print(f"   worker {i} died (exit {code}) on {n}: retried alone once the others are done",
                              flush=True)
                cap = max(1, len(workers))              # memory proved short: no more workers than now
        if not workers and (queue_left(q) or pending) and (done[-1][1] == 0 or taken_by(done[-1][0])):
            if not queue_left(q):                       # the queue is done: the crashed ones, one worker alone
                for k, n in enumerate(pending):
                    open(os.path.join(q, f"{k:04d}_{n}"), "w").close()
                pending.clear()
                alone = True
            start()
        elif not workers and pending:                   # a crash at start-up with nothing taken: give up on them
            for n in pending:
                failed[n] = done[-1][1] or 1
            pending.clear()
        if auto and workers and not alone and not failed and not retried:
            warm = sum(1 for i, _, _ in workers if _rendered(os.path.join(out, f"sheet_{i}.log")) > 0)
            free_vram = 0
            if warm == len(workers):                    # all rendered: each holds its scene on the card
                used = sum(gpuplan.live_used(hw).values())
                apps = gpuplan.live_apps()
                for _, pr, _ in workers:
                    if pr.pid in apps:
                        peak_pid[pr.pid] = max(peak_pid.get(pr.pid, 0), apps[pr.pid])
                mine = [peak_pid[pr.pid] for _, pr, _ in workers if pr.pid in peak_pid]
                per_vram = max([per_vram or 0] + (mine if len(mine) == len(workers)
                                                  else [(used - base_used) / len(workers)]))
                per_ram = max([per_ram or 0] + [_vm_hwm_mb(pr.pid) for _, pr, _ in workers])
                free_vram = total - margin - used
            if may_add(len(workers), warm, queue_left(q), cap, free_vram, gpuplan.ram_free_now(hw), per_vram,
                       per_ram):
                print(f"   adding a worker: {per_vram:.0f} MB VRAM / {per_ram:.0f} MB RAM for the biggest so far, "
                      f"{free_vram:.0f} MB VRAM free", flush=True)
                start()
        if workers:
            time.sleep(poll)
    views, flat = dict(kept), dict(kept_flat)
    for i, code in sorted(done):
        for name, into in ((f"views_{i}.json", views), (f"views_flat_{i}.json", flat)):
            p = os.path.join(out, name)
            if os.path.exists(p):
                into.update(json.load(open(p)))
                os.remove(p)
        tail = open(os.path.join(out, f"sheet_{i}.log"), errors="replace").read().splitlines()
        print(f"== sheet worker {i} ({', '.join(taken_by(i)) or 'nothing'}): exit {code}", flush=True)
        for line in tail:
            if line.startswith(("[modeling]", "Traceback", "RuntimeError", "Error")) or "FLAT VIEW" in line:
                print("   " + line, flush=True)
        if code:
            print("\n".join("   " + x for x in tail[-30:]), flush=True)
    missing = sorted(set(names) - set(views))
    rc = 0
    if missing:
        rc = max([c for _, c in done if c] + list(failed.values()) + [1])
        print(f"   not rendered: {', '.join(missing)}", flush=True)
    print(f"== review sheet: {len(views)}/{len(names)} asset(s), {len(done)} worker(s)"
          + (f", {len(retried)} retried alone" if retried else ""), flush=True)
    json.dump(views, open(os.path.join(out, "views.json"), "w"), indent=1)
    if not dry:
        json.dump(flat, open(os.path.join(out, "views_flat.json"), "w"), indent=1)
    import shutil
    shutil.rmtree(q, ignore_errors=True)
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
        jobs = jobs if jobs == "auto" else int(jobs)
        rc = run_sheet(out, set(only.split(",")) if only else None, jobs, dry="--dry" in rest,
                       fresh="--fresh" in rest)
        vp = os.path.join(out, "views.json")
        if "--dry" not in rest and os.path.exists(vp) and json.load(open(vp)):
            print("SHEET", contact(out), flush=True)            # what rendered, even if an asset is missing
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
