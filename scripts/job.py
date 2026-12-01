#!/usr/bin/env python3
"""One fixed command for every video: the job finds out what to render from a manifest.

    python3 scripts/job.py                      # detect the manifest, render it (final quality)
    python3 scripts/job.py --preview            # same video, preview quality, a few stills per shot (+ still checks)
    python3 scripts/job.py --look --only E,F    # art-direction pass: ~360p, 8 spp + denoiser, no motion blur,
                                                # every 15th frame -> out/<name>/look/<shot>/ (+ STILLCHECK.md)
    python3 scripts/job.py --look --rebuild     # rebuild the scenes first (after a code change)
    python3 scripts/job.py jobs/yard_test.json  # a specific manifest
    python3 scripts/job.py --list               # the manifests available
    python3 scripts/job.py --plan               # print what would run, render nothing
    python3 scripts/job.py --only A,D           # some shots only
    python3 scripts/job.py --every 2 --quality gpu_fast --jobs 2
                                                # override the manifest: every 2nd frame (fill the gaps with
                                                # RIFE: post/reelpost.py --step 2), a quality preset, a fixed
                                                # number of parallel renders (skips the tuning probe)
    python3 scripts/job.py --no-prebuild        # don't build the next shot on the CPU while one renders
    python3 scripts/job.py --look --pack        # also pack everything into one archive (scripts/results.py)
    python3 scripts/job.py --parallel-shots 2   # 2 shots at once on the GPU(s), 1 render each
                                                # (WORLDKIT_JOBS_PER_SHOT=2 for 2 each)

Detection order (the first that exists wins):
  1. the manifest path given on the command line
  2. $WORLDKIT_JOB (a path, or a name in jobs/: WORLDKIT_JOB=pyramid_gpu)
  3. ./job.json in the current directory
  4. jobs/active.json in the repo (a copy or symlink of the manifest you want next)

So a Lightning AI Job (or any scheduler) keeps the same command forever, and you choose the video by
setting WORLDKIT_JOB or by pointing jobs/active.json at another manifest.

Manifest (JSON):
{
  "name": "yard-test",
  "type": "test",                               # free text, shown in the plan and the report
  "out": "out/yard-test",                       # relative to $WORLDKIT_OUT_ROOT or the current dir
  "quality": {"preview": "gpu_preview", "final": "gpu_final"},
  "preview_every": 12,                          # preview renders every Nth frame of each shot
  "look_every": 15,                             # optional: the look pass's step (default 15); "look_jobs": 1
  "final_every": 1,                             # optional: final renders every Nth frame (2 = half the time)
  "jobs": "auto",                               # optional: parallel renders per shot (a number skips tuning)
  "env": {"WORLDKIT_POLYHAVEN": "/data/polyhaven"},   # optional extra environment
  "shots": [
    {"id": "yard", "scene": "worldkit/examples/yard.py", "frames": "1-48",
     "args": ["--crowd", "300", "--haze", "--end", "48"], "quality": {"final": "gpu_max"}}
  ],
  "after": "python3 post/reelpost.py {out}/yard/frames {out}/yard.mp4 --step 1"   # optional, final only
}
Scene paths are resolved against the manifest's folder first, then the repo root.
"""
import glob
import json
import os
import shlex
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(REPO, "jobs")


def find_manifest(arg):
    cands = []
    if arg:
        cands.append(("command line", arg))
    env = os.environ.get("WORLDKIT_JOB")
    if env:
        cands.append(("$WORLDKIT_JOB", env))
        cands.append(("$WORLDKIT_JOB (name)", os.path.join(JOBS, env if env.endswith(".json") else env + ".json")))
    cands.append(("./job.json", os.path.join(os.getcwd(), "job.json")))
    cands.append(("jobs/active.json", os.path.join(JOBS, "active.json")))
    for how, path in cands:
        if os.path.isfile(path):
            return how, os.path.realpath(path)
    raise SystemExit("job.py: no manifest found. Give one (python3 scripts/job.py jobs/NAME.json), set "
                     "WORLDKIT_JOB, or create jobs/active.json. Available:\n  " + "\n  ".join(list_manifests()))


def list_manifests():
    out = []
    for p in sorted(glob.glob(os.path.join(JOBS, "*.json"))):
        if os.path.basename(p) == "active.json":
            continue
        try:
            m = json.load(open(p))
            out.append(f"{os.path.relpath(p, REPO)}: {m.get('name', '?')} ({m.get('type', '?')}, {len(m.get('shots', []))} shots)")
        except (OSError, ValueError) as e:
            out.append(f"{os.path.relpath(p, REPO)}: unreadable ({e})")
    return out


def resolve(path, base):
    if os.path.isabs(path):
        return path
    for root in (base, REPO):
        p = os.path.join(root, path)
        if os.path.exists(p):
            return os.path.realpath(p)
    return os.path.join(base, path)


def frames_count(rng):
    a, b = (int(x) for x in rng.split("-"))
    return b - a + 1


def _mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0.0


def main():
    args = sys.argv[1:]
    if "--list" in args:
        print("\n".join(list_manifests()) or "no manifests in jobs/")
        return
    mode = "look" if "--look" in args else "preview" if "--preview" in args else "final"
    plan_only = "--plan" in args
    valued = ("--only", "--every", "--quality", "--jobs", "--parallel-shots")

    def opt(name):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None
    only = set(opt("--only").split(",")) if opt("--only") else None
    every_cli, quality_cli, jobs_cli = opt("--every"), opt("--quality"), opt("--jobs")
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in valued)]
    how, path = find_manifest(pos[0] if pos else None)
    m = json.load(open(path))
    base = os.path.dirname(path)
    out_root = os.environ.get("WORLDKIT_OUT_ROOT", os.getcwd())
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = out if os.path.isabs(out) else os.path.join(out_root, out)
    env = dict(os.environ, **{k: str(v) for k, v in m.get("env", {}).items()})
    shots = [s for s in m["shots"] if only is None or s["id"] in only]

    print(f"== job: {m.get('name')} ({m.get('type', 'video')}), manifest {path} [found via {how}]")
    print(f"   mode {mode}, {len(shots)} shot(s), output {out}"
          + (f", every {every_cli} frames" if every_cli else "") + (f", quality {quality_cli}" if quality_cli else "")
          + (f", {jobs_cli} parallel render(s)" if jobs_cli else ""))
    cmds = []
    for s in shots:
        q = quality_cli or (s.get("quality") or {}).get(mode) or m.get("quality", {}).get(mode) or \
            (m.get("quality", {}).get("preview") if mode == "look" else None) or \
            ("gpu_preview" if mode in ("preview", "look") else "gpu_final")
        if mode == "look":                                   # tiny frames: one job, no tuning probe
            jobs = jobs_cli or str(s.get("look_jobs", m.get("look_jobs", 2)))
        else:
            jobs = jobs_cli or str(s.get("jobs", m.get("jobs", "auto")))
        cmd = [os.path.join(REPO, "scripts", "render_scene.sh"), resolve(s["scene"], base),
               "--quality", q, "--out", os.path.join(out, mode, s["id"]), "--jobs", jobs]
        if s.get("frames"):
            cmd += ["--frames", s["frames"]]
        if mode == "look":
            every = every_cli or s.get("look_every", m.get("look_every", 15))
            cmd += ["--look"]
        elif mode == "preview":
            every = every_cli or s.get("preview_every", m.get("preview_every", 12))
            cmd += ["--stillcheck"]
        else:
            every = every_cli or s.get("final_every", m.get("final_every", 1))
        if int(every) > 1 or mode == "look":
            cmd += ["--every", str(every)]
        if "--rebuild" in args:
            cmd += ["--rebuild"]
        if s.get("args"):
            cmd += ["--"] + [str(a) for a in s["args"]]
        cmds.append((s["id"], q, cmd))
        print(f"   shot {s['id']:>6}: {q:<12} frames {s.get('frames', 'scene range'):<10} {os.path.relpath(cmd[1], REPO) if cmd[1].startswith(REPO) else cmd[1]}")
    if plan_only:
        return

    t0 = time.time()
    results = []
    # pipeline: while shot i renders on the GPU, shot i+1's scene builds on the CPU (render_scene.sh --build-only),
    # so the GPU never waits for a build except the first. --no-prebuild turns it off.
    prebuild = "--no-prebuild" not in args
    pending = {}                                             # shot id -> Popen of its background build

    def start_build(i):
        if not prebuild or i >= len(cmds):
            return
        sid, _, cmd = cmds[i]
        sh_out = cmd[cmd.index("--out") + 1]
        if os.path.exists(os.path.join(sh_out, "scene.blend")) or sid in pending:
            return
        need = float(os.environ.get("WORLDKIT_PREBUILD_MIN_GB", "16"))
        if _mem_available_gb() < need:
            print(f"   prebuild of {sid} skipped: less than {need:.0f} GB of RAM free", flush=True)
            return
        os.makedirs(os.path.join(sh_out, "logs"), exist_ok=True)
        bcmd = cmd[:cmd.index("--") if "--" in cmd else len(cmd)] + ["--build-only"] + (cmd[cmd.index("--"):] if "--" in cmd else [])
        log = open(os.path.join(sh_out, "logs", "prebuild.log"), "w")
        pending[sid] = subprocess.Popen(bcmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"   building shot {sid} in the background (CPU) while the GPU renders", flush=True)

    # --parallel-shots N: N shots at once on the same GPU(s) (each with WORLDKIT_JOBS_PER_SHOT renders, default 1,
    # instead of the auto probe): while one shot's renders wait on the CPU (posing crowds), another's keep the GPU busy
    par = int(opt("--parallel-shots") or m.get("parallel_shots", 1))
    if par > 1:
        per = os.environ.get("WORLDKIT_JOBS_PER_SHOT", "1")
        queue, running = list(cmds), []
        print(f"\n   {par} shots in parallel, {per} render(s) each", flush=True)
        while queue or running:
            while queue and len(running) < par:
                sid, q, cmd = queue.pop(0)
                cmd = list(cmd)
                if "--jobs" in cmd and cmd[cmd.index("--jobs") + 1] == "auto":
                    cmd[cmd.index("--jobs") + 1] = per
                sh_out = cmd[cmd.index("--out") + 1]
                os.makedirs(os.path.join(sh_out, "logs"), exist_ok=True)
                fh = open(os.path.join(sh_out, "logs", "run.log"), "w")
                print(f"\n######## shot {sid} ({q}) started (log: {fh.name})", flush=True)
                running.append((sid, q, subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT), time.time(), fh))
            time.sleep(5)
            for r in list(running):
                if r[2].poll() is not None:
                    running.remove(r)
                    r[4].close()
                    results.append((r[0], r[1], r[2].returncode, time.time() - r[3]))
                    print(f"   shot {r[0]} {'done' if r[2].returncode == 0 else f'FAILED ({r[2].returncode})'} "
                          f"in {(time.time() - r[3]) / 60:.1f} min", flush=True)
    else:
        for i, (sid, q, cmd) in enumerate(cmds):
            if sid in pending:
                p = pending.pop(sid)
                if p.poll() is None:
                    print(f"\n   waiting for shot {sid}'s background build...", flush=True)
                if p.wait() != 0:
                    print(f"   background build of {sid} failed (see its logs/prebuild.log); building it now", flush=True)
                else:
                    cmd = [c for c in cmd if c != "--rebuild"]   # just built: --rebuild must not build it twice
            print(f"\n######## shot {sid} ({q})", flush=True)
            t = time.time()
            start_build(i + 1)
            rc = subprocess.call(cmd, env=env)
            results.append((sid, q, rc, time.time() - t))
            if rc != 0:
                print(f"shot {sid} failed (exit {rc}); continuing with the next shot", flush=True)
    if mode == "final" and m.get("after") and all(r[2] == 0 for r in results):
        cmd = m["after"].format(out=os.path.join(out, mode), repo=REPO)
        print(f"\n######## after: {cmd}", flush=True)
        results.append(("after", "-", subprocess.call(cmd, shell=True, env=env, cwd=base), 0))

    lines = [f"# Job report: {m.get('name')} ({mode})", "", f"- Manifest: `{path}` (found via {how})",
             f"- Output: `{os.path.join(out, mode)}`", "", "| Shot | Quality | Result | Time |", "|---|---|---|---|"]
    for sid, q, rc, dt in results:
        rep = os.path.join(out, mode, sid, "REPORT.md")
        still = os.path.join(out, mode, sid, "STILLCHECK.md")
        lines.append(f"| {sid} | {q} | {'ok' if rc == 0 else f'FAILED ({rc})'} | {dt / 60:.1f} min"
                     + (f" ([report]({rep}))" if os.path.exists(rep) else "")
                     + (f" ([stills]({still}))" if os.path.exists(still) else "") + " |")
    lines += ["", f"Total: {(time.time() - t0) / 60:.1f} min"]
    os.makedirs(os.path.join(out, mode), exist_ok=True)
    with open(os.path.join(out, mode, "JOB_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if "--pack" in args or (m.get("results") or {}).get("auto_pack"):
        try:                                                 # one archive to download and re-import (results.py)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import results as _res
            arc = _res.pack(path, mode, out_root=out_root)
            print(f"\nRESULTS {arc}\n  download it, then on the laptop: python3 <engine>/scripts/results.py import "
                  f"{os.path.basename(arc)} --job <project>/job.json", flush=True)
        except BaseException as e:                           # packing never fails the run
            print(f"results not packed ({type(e).__name__}: {e})", flush=True)
    sys.exit(0 if all(r[2] == 0 for r in results) else 1)


if __name__ == "__main__":
    main()
