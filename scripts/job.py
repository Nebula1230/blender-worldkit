#!/usr/bin/env python3
"""One fixed command for every video: the job finds out what to render from a manifest.

    python3 scripts/job.py                      # detect the manifest, render it (final quality)
    python3 scripts/job.py --preview            # same video, preview quality, a few stills per shot (+ still checks)
    python3 scripts/job.py --look --only E,F    # art-direction pass: ~360p, 16 spp + denoiser, no motion blur,
                                                # every 15th frame -> out/<name>/look/<shot>/ (+ STILLCHECK.md)
    python3 scripts/job.py --look --rebuild     # rebuild the scenes first (after a code change)
    python3 scripts/job.py jobs/yard_test.json  # a specific manifest
    python3 scripts/job.py --list               # the manifests available
    python3 scripts/job.py --plan               # print what would run, render nothing
    python3 scripts/job.py --only A,D           # some shots only
    python3 scripts/job.py --every 2 --quality gpu_fast --jobs 2
                                                # override the manifest: every 2nd frame (fill the gaps with
                                                # RIFE: post/reelpost.py --step 2), a quality preset, a fixed
                                                # number of render workers per shot (no automatic growth)
    python3 scripts/job.py --no-prebuild        # don't build the next shot on the CPU while one renders
    python3 scripts/job.py --preview --build-only   # only build every shot's scene (CPU machine, no GPU), in
                                                # parallel; the render run on the GPU then reuses them at once
    python3 scripts/job.py --look --pack        # also pack everything into one archive (scripts/results.py)
    python3 scripts/job.py --parallel-shots 2   # at most 2 shots at once on the GPU(s), 1 render each
                                                # (WORLDKIT_JOBS_PER_SHOT=2 for 2 each); a shot starts only
                                                # when its memory fits next to the running ones
    python3 scripts/job.py --parallel-shots 1   # one shot at a time (the automatic plan may run several)
    python3 scripts/job.py --probe --every 2 --only D,E
                                                # measure before paying for a final: 2 frames from the middle of
                                                # each shot at final quality, one shot and one render at a time,
                                                # into the final's folder (they count as final frames, and their
                                                # memory feeds the final's plan); no GPU side tasks, no "after";
                                                # OUT/final/PROBE.md = the hours and cost the final still needs
                                                # (scripts/costplan.py, WK_PRICE = $/h)
    python3 scripts/job.py --no-after           # render, but not the manifest's "after" step (e.g. the realism
                                                # pass on a machine without its tools: it runs later, elsewhere)
    python3 scripts/job.py --after-only         # only the "after" step, on the frames already in the output
                                                # (cloud.py launch --seed brings them from earlier runs): no build,
                                                # no render (a fresh build would drop frames older than it), no
                                                # GPU side tasks; with --only A,B the after step gets {only}
    python3 scripts/job.py --after "CMD"        # this run's after step instead of the manifest's ({out}, {only}...;
                                                # e.g. only the upscale pass on frames the realism pass already made)
    python3 scripts/job.py --skip-task gen3d    # a GPU side task not to run (cloud.py launch passes it when the
                                                # task's "creates" outputs are already in the local project)

Automatic plan (scripts/gpuplan.py, printed at the start and in JOB_REPORT.md): without --jobs/--parallel-shots
the job reads the machine (GPU model, count, VRAM; CPU cores; RAM; disk) and each shot's memory per render
(measured on an earlier run > the build's estimate > the manifest's "vram_gb"/"weight" label), then decides the
workers each shot starts with and how many shots run at once. Several shots start only while their renders fit by
estimate and by live free VRAM (nvidia-smi), a lighter shot may go before a heavy one that does not fit yet, a card
that stays above 97 % VRAM with several renders stops receiving work. Workers render ONE frame at a time from the
shot's queue, so while shots run, job.py adds a worker to any running shot (gpuplan.Governor: mean GPU utilisation
under 85 %, room for the measured VRAM per worker, CPU and RAM allow) or lets one exit after its frame (CPU
saturated, VRAM tight), by writing the shot's OUT/queue/control.json. Out of GPU memory never stops the job: inside
a shot one worker less, then lighter fallbacks for the frame, then the frame is marked failed (listed below with
the exact command that re-renders only those frames); a shot that ran out of memory next to others is re-queued
with one fewer parallel shot. A re-run of the same command resumes (frames on disk are skipped).
Explicit --jobs N, --parallel-shots N, manifest "jobs"/"parallel_shots" and WORLDKIT_MAX_JOBS etc. always win.
Builds are shared between modes when nothing changed (scripts/buildkey.py: look -> preview reuses the build).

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
  "jobs": "auto",                               # optional: render workers per shot (a number fixes it)
  "parallel_shots": "auto",                     # optional: shots at once (a number = at most that many)
  "vram_hints": {"textures": "set MYPROJECT_TEX_RES=2k"},   # optional: advice printed with out-of-memory warnings
  "env": {"WORLDKIT_POLYHAVEN": "/data/polyhaven"},   # optional extra environment
  "shots": [
    {"id": "yard", "scene": "worldkit/examples/yard.py", "frames": "1-48",
     "args": ["--crowd", "300", "--haze", "--end", "48"], "quality": {"final": "gpu_max"},
     "vram_gb": 6}                              # optional: peak per render before any build ("weight": heavy|
                                                # medium|light = 10/7/4 GB); a build estimate or a measure wins
  ],
  "after": "python3 post/reelpost.py {out}/yard/frames {out}/yard.mp4 --step 1"   # optional, final only
}
Scene paths are resolved against the manifest's folder first, then the repo root.
"""
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(REPO, "jobs")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpuplan  # noqa: E402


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


def expand(cmd, project, out_dir, only=None):
    """Placeholders in a command from the manifest (gpu_tasks, queue.d, --queue, "after"): {repo} = the engine root,
    {project} / {manifest_dir} = the job.json folder, {out} = this mode's output folder, {only} = the shots of
    --only, comma-separated ("" without --only: every shot; e.g. "realism.py auto {out} --shots '{only}'" runs the
    realism pass on the shots chosen, so it can start on the finished shots while others still render). Only these
    names are replaced, so shell syntax (${VAR}, $VAR, JSON braces) passes through untouched."""
    for k, v in (("{repo}", REPO), ("{project}", project), ("{manifest_dir}", project), ("{out}", out_dir),
                 ("{only}", ",".join(sorted(only or ())))):
        cmd = cmd.replace(k, v)
    return cmd


HEAVY_FINALS = ("gpu_final", "gpu_max")


def realism_follows(m):
    """The manifest's "after" step is the AI realism pass (post/realism.py): the final frames are its guide."""
    return "realism.py" in str(m.get("after") or "")


def realism_quality_errors(m, shots, mode, quality_cli=None):
    """Shots whose final quality is a full-resolution one (gpu_final, gpu_max) while the realism pass redraws them:
    ["A: gpu_max", ...]; [] when fine or when the manifest says "final_without_realism": true."""
    if mode != "final" or not realism_follows(m) or m.get("final_without_realism"):
        return []
    out = []
    for s in shots:
        q = quality_cli or (s.get("quality") or {}).get("final") or m.get("quality", {}).get("final") or "gpu_final"
        if q in HEAVY_FINALS:
            out.append(f"{s['id']}: {q}")
    return out


def task_outputs_ready(t, base):
    """A gpu_task's "creates" is satisfied: its outputs are already there, so the task need not run (2026-12-04: the
    3D-model task ran on two realism machines of the same video). "creates": a glob or a list of globs relative to
    the job.json folder, each matching at least one non-empty file; or {"for_each": "<glob of inputs>",
    "path": "<output path with {stem}>"}: one output per input (e.g. a model.glb per photo). No "creates": False."""
    c = t.get("creates")
    if not c:
        return False

    def full(p):
        return p if os.path.isabs(p) else os.path.join(base, p)

    def present(p):
        return any(os.path.isfile(f) and os.path.getsize(f) > 0 for f in glob.glob(full(p)))
    if isinstance(c, dict):
        ins = sorted(glob.glob(full(c["for_each"])))
        return bool(ins) and all(present(c["path"].replace("{stem}", os.path.splitext(os.path.basename(i))[0]))
                                 for i in ins)
    return all(present(p) for p in ([c] if isinstance(c, str) else c))


class GpuTasks:
    """Non-render GPU work (TRELLIS models, foley, autorig, voices...) that fills idle GPU time.

    Sources: the manifest's "gpu_tasks" [{"id", "cmd", "vram_gb", "priority", "env", "after", "creates"}],
    `--queue "<cmd>"`
    (repeatable) and task files in <manifest dir>/queue.d/ (*.json with the same keys, or *.sh with optional
    "# vram_gb: N" / "# priority: N" lines), re-read while the job runs. A task starts when its card has been under
    WORLDKIT_TASK_IDLE_PCT (30 %) for WORLDKIT_TASK_IDLE_S (20 s) and fits by estimate and live free VRAM without
    stopping the next shot's planned renders from fitting (gpuplan.task_card). Tasks run to completion, log to
    OUT/<mode>/tasks/<id>.log, are retried once after an out-of-memory error, and are listed in JOB_REPORT.md.
    A task whose "creates" outputs already exist (task_outputs_ready), or named by --skip-task, counts as done
    without running.
    Commands may use {repo} (engine root), {project} / {manifest_dir} (the job.json folder) and {out} (this mode's
    output folder); environment variables work through the shell as usual."""

    def __init__(self, m, base, env, log_dir, cli_cmds, hw, enabled=True, skip=()):
        self.base, self.env, self.log_dir, self.hw = base, env, log_dir, hw
        self.skip = set(skip)
        self.todo, self.running, self.done, self.files = [], [], [], set()
        self.meter = gpuplan.IdleMeter()
        self.enabled = enabled
        if not enabled:
            return
        for i, t in enumerate(m.get("gpu_tasks") or []):
            self.add(dict(t, id=t.get("id") or f"task{i + 1}"), "manifest")
        for i, c in enumerate(cli_cmds):
            self.add({"id": f"queue{i + 1}", "cmd": c}, "--queue")
        self.scan()

    def add(self, t, src):
        t = dict(t)
        t.setdefault("vram_gb", float(os.environ.get("WORLDKIT_TASK_VRAM_GB", "8")))
        t.setdefault("priority", 0)
        t["after"] = [t["after"]] if isinstance(t.get("after"), str) else list(t.get("after") or [])
        t["src"], t["tries"], t["n"] = src, 0, len(self.todo) + len(self.done) + len(self.running)
        if t.get("cmd"):                                     # {repo} {project} {manifest_dir} {out}
            t["cmd"] = expand(str(t["cmd"]), self.base, os.path.dirname(self.log_dir))
        if t["id"] in self.skip or task_outputs_ready(t, self.base):
            why = "skipped: " + ("--skip-task" if t["id"] in self.skip else "its outputs are already there")
            self.done.append(dict(t, rc=0, dt=0.0, why=why))
            print(f"   GPU task {t['id']} {why}", flush=True)
            return
        self.todo.append(t)

    def scan(self):
        qd = os.path.join(self.base, "queue.d")
        if not self.enabled or not os.path.isdir(qd):
            return
        for f in sorted(os.listdir(qd)):
            p = os.path.join(qd, f)
            if p in self.files or not os.path.isfile(p):
                continue
            try:
                if f.endswith(".json"):
                    t = json.load(open(p))
                elif f.endswith(".sh"):
                    t = {"cmd": "bash " + shlex.quote(p)}
                    for line in open(p):
                        for k in ("vram_gb", "priority"):
                            if line.startswith(f"# {k}:"):
                                t[k] = float(line.split(":", 1)[1])
                else:
                    continue
            except (OSError, ValueError) as e:
                print(f"   queue.d/{f} skipped ({e})", flush=True)
                self.files.add(p)
                continue
            self.files.add(p)
            self.add(dict(t, id=t.get("id") or os.path.splitext(f)[0]), "queue.d")
            print(f"   GPU task {self.todo[-1]['id']} queued from queue.d/{f}", flush=True)

    def pending(self):
        return bool(self.todo or self.running)

    def reserved(self):
        out = {}
        for t in self.running:
            out[t["card"]] = out.get(t["card"], 0) + t["vram_gb"] * 1024
        return out

    def _ready(self):
        ok = {t["id"] for t in self.done if t["rc"] == 0}
        bad = {t["id"] for t in self.done if t["rc"] != 0}
        for t in list(self.todo):
            if any(a in bad for a in t["after"]):
                self.todo.remove(t)
                self.done.append(dict(t, rc=None, why=f"not run: {', '.join(a for a in t['after'] if a in bad)} failed"))
        return sorted((t for t in self.todo if all(a in ok for a in t["after"])), key=lambda t: (-t["priority"], t["n"]))

    def reap(self):
        for t in list(self.running):
            if t["p"].poll() is None:
                continue
            self.running.remove(t)
            t["fh"].close()
            rc, dt = t["p"].returncode, time.time() - t["t"]
            oom = rc != 0 and bool(gpuplan.OOM_RE.search(open(t["log"], errors="replace").read()))
            if oom and t["tries"] < 2:
                print(f"   GPU task {t['id']} ran out of GPU memory: queued again (one retry)", flush=True)
                t["retried"] = True
                self.todo.append({k: v for k, v in t.items() if k not in ("p", "fh")})
                continue
            why = ("ok" if rc == 0 else f"FAILED ({rc}{', out of GPU memory' if oom else ''})") + \
                (" after a retry" if t.get("retried") else "")
            self.done.append(dict({k: v for k, v in t.items() if k not in ("p", "fh")}, rc=rc, dt=dt, why=why))
            print(f"   GPU task {t['id']} {why} in {dt / 60:.1f} min", flush=True)

    def tick(self, now, live, baseline, reserved, next_need=None, next_want=1, hot=(), force_idle=False):
        """Reap finished tasks, pick up queue.d, start at most one task. reserved: renders' MiB per card."""
        self.reap()
        self.scan()
        if not self.hw["gpus"]:
            return
        util = gpuplan.live_util(self.hw)
        if util:                                             # no readings (a what-if profile): never idle
            self.meter.feed(now, util)
        for t in self._ready():
            mb = t["vram_gb"] * 1024
            c = gpuplan.task_card(mb, self.hw, live, baseline, reserved, self.reserved(), next_need, next_want, hot)
            if c is None or not (force_idle or self.meter.idle(c, now)):
                continue
            os.makedirs(self.log_dir, exist_ok=True)
            t["log"] = os.path.join(self.log_dir, f"{t['id']}.log")
            t["fh"] = open(t["log"], "a")
            t["tries"] += 1
            t["card"], t["t"] = c, time.time()
            tenv = dict(self.env, **{k: str(v) for k, v in (t.get("env") or {}).items()})
            tenv["CUDA_VISIBLE_DEVICES"] = str(c)
            t["p"] = subprocess.Popen(t["cmd"], shell=True, cwd=self.base, env=tenv, stdout=t["fh"],
                                      stderr=subprocess.STDOUT)
            self.todo.remove(t)
            self.running.append(t)
            print(f"   GPU task {t['id']} started on card {c} (~{t['vram_gb']:g} GB, GPU idle; log {t['log']})",
                  flush=True)
            return

    def finish(self, poll):
        """End of the run: the GPU is free; run what fits, report what never can."""
        if not self.pending():
            return
        print(f"\n   GPU tasks after the renders: {len(self.todo)} waiting, {len(self.running)} running", flush=True)
        while True:
            live = gpuplan.live_used(self.hw) if self.hw["gpus"] else {}
            self.tick(time.time(), live, {}, {}, force_idle=True)
            if self.running:
                time.sleep(poll)
                continue
            for t in self.todo:                              # nothing could start with the GPU free
                why = "not run: no GPU" if not self.hw["gpus"] else \
                    (f"not run: waits for {', '.join(t['after'])}" if t["after"] else
                     f"not run: needs {t['vram_gb']:g} GB, more than a card's free budget")
                self.done.append(dict(t, rc=None, why=why))
            self.todo = []
            return

    def report(self):
        if not self.done:
            return []
        lines = ["", "## GPU tasks", "", "| Task | Source | VRAM | Card | Result | Time |", "|---|---|---|---|---|---|"]
        for t in self.done:
            lines.append(f"| {t['id']} | {t['src']} | {t['vram_gb']:g} GB | {t.get('card', '-')} | {t['why']} | "
                         + (f"{t['dt'] / 60:.1f} min" if t.get("dt") is not None else "-") + " |")
        return lines


def shot_status(r):
    """The running shot's controller state (OUT/queue/status.json, scripts/gpuplan.py ShotRunner), if it is this run's."""
    try:
        st = json.load(open(os.path.join(r["out"], "queue", "status.json")))
    except (OSError, ValueError):
        return None
    return st if st.get("t", 0) >= r["t"] - 1 and not st.get("finished") else None


def shot_has_unclaimed(r):
    """A running shot still has frames nobody claimed (another worker there would have work)."""
    st = shot_status(r)
    return bool(st and (st.get("unclaimed") or 0) > 0)


MEMORY_HELD = ("does not fit yet", "waits for RAM")


def render_work_waiting(queue, pending, cmds, running, held=None, free_mb=None):
    """Could one more render slot be used now? Yes when a queued shot is built (scene.json, its build not running)
    or a running shot has frames nobody claimed. No while every queued shot is still building: the GPU waits for
    the CPU then, and growing render slots only inflates the plan (2026-12-03: 35 slots for an idle GPU).
    No either when memory, not slots, is what holds the work back (2026-12-04: 92 slots while E, F and G waited
    with "does not fit yet" on a full 24 GB card): a built shot the last admission pass held for memory (`held`:
    shot -> why it waits) does not count, nor a running shot with free frames whose render needs more than any
    card has free (`free_mb`: card -> MiB free for renders)."""
    held = held or {}
    for i in queue:
        sid, _, cmd = cmds[i]
        if sid not in pending and held.get(sid) not in MEMORY_HELD and \
                os.path.exists(os.path.join(cmd[cmd.index("--out") + 1], "scene.json")):
            return True
    for r in running:
        if not shot_has_unclaimed(r):
            continue
        if free_mb is None:
            return True
        _, per = shot_load(r)
        if not per or max(free_mb.values(), default=0) >= per:
            return True
    return False


def shot_load(r):
    """(cards of the shot's live workers, MiB per worker): from its status (measured once a worker is steady), else
    what it was admitted with."""
    st = shot_status(r)
    if st is None:
        return list(r["slots"]), r["need"]
    cards = [w["card"] for w in st["workers"] if w.get("card") is not None]
    return cards, max(st.get("peak_mb") or 0, st.get("need_mb") or 0) or r["need"]


def set_control(r, target, why, card=None, stop_card=None):
    """job.py -> a running shot's controller: run `target` workers (the next one on `card`)."""
    p = os.path.join(r["out"], "queue", "control.json")
    with open(p + ".tmp", "w") as fh:
        json.dump({"target": target, "card": card, "stop_card": stop_card, "why": why, "t": time.time()}, fh)
    os.replace(p + ".tmp", p)


def rerender_cmd(cmd, frames, env_vars):
    """The exact command that re-renders only these frames of a shot (frames on disk are skipped anyway)."""
    cmd = list(cmd)
    i = cmd.index("--") if "--" in cmd else len(cmd)
    cmd[i:i] = ["--frame-list", ",".join(map(str, frames))]
    cmd = [c for c in cmd if c != "--rebuild"]
    pre = ["env"] + [f"{k}={v}" for k, v in sorted(env_vars.items())] if env_vars else []
    return shlex.join(pre + cmd)


def oom_event(sid, sh_out):
    try:
        n = len(json.load(open(os.path.join(sh_out, "failed_frames.json"))).get("failed", []))
    except (OSError, ValueError):
        n = "some"
    return (f"shot {sid}: out of GPU memory even with 1 render and every fallback: {n} frame(s) failed, the rest of "
            f"the shot and the next shots went on (see its oom.txt; re-render command under Failed frames; lower the "
            f"texture resolution, e.g. 2k, or the samples)")


def _mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0.0


def build_to_stop(pending, low, starved, now, last_stop, hold=60.0):
    """The background build to stop (the newest), or None: free RAM under the floor (`low`), or a render waiting for
    RAM (`starved`: renders first, the GPU is what is paid for) at most once per `hold` seconds."""
    if not pending:
        return None
    if low or (starved and now - last_stop > hold):
        return pending[-1]
    return None


def shot_environment(shot, base_env):
    """A shot's own environment on top of the job's: the noise rung it needed last run (job.json noise_rung, written
    by results.py learn), so its workers start clean instead of climbing the ladder again."""
    return dict(base_env, WORLDKIT_NOISE_START=str(int(shot["noise_rung"]))) if shot.get("noise_rung") else base_env


WEIGHT_BUILD_MIN = {"heavy": 15.0, "medium": 7.0, "light": 4.0}


def build_cost_s(shot, sh_out):
    """How long this shot's build is expected to take (s): measured on an earlier build (scene.json build_steps
    "scene", else build_s), else the manifest's "build_min", else its "weight" label (heavy 15 / medium 7 / light
    4 min), else 7 min. Builds start longest first, so the last one to finish is a short one and the GPU is not left
    waiting at the end of the run (2026-12-03: shot G finished building 54 min after the others had rendered)."""
    try:
        meta = json.load(open(os.path.join(sh_out, "scene.json")))
        st = (meta.get("build_steps") or {}).get("scene") or meta.get("build_s")
        if st:
            return float(st)
    except (OSError, ValueError):
        pass
    if shot.get("build_min"):
        return 60.0 * float(shot["build_min"])
    return 60.0 * WEIGHT_BUILD_MIN.get(str(shot.get("weight", "")).lower(), 7.0)


def longest_first(cmds, shots):
    """Build order: the SHORTEST expected build first (the GPU gets a scene to render within minutes), then the
    others longest first (the last build to finish is a short one: no GPU idle at the end). Stable for equal costs."""
    by_id = {s["id"]: s for s in shots}
    cost = [build_cost_s(by_id.get(sid, {}), c[c.index("--out") + 1]) for sid, _, c in cmds]
    order = sorted(range(len(cmds)), key=lambda i: (-cost[i], i))
    if len(order) > 2:
        first = min(range(len(cmds)), key=lambda i: (cost[i], i))
        order = [first] + [i for i in order if i != first]
    return order


def build_peak_gb(sh_out, shot=None):
    """RAM one build of this shot needs at its peak: 1.25 x the peak RSS its last build measured (scene.json
    build_rss_mb) + 0.5 GB, else WORLDKIT_BUILD_RAM_GB (6: the preview's builds peaked at 2.3-5.2 GB, 2026-12-03).
    Not the render's RAM estimate (ram_estimate_mb), which said 10 GB for builds that used 5 and halved the builds."""
    dflt = float(os.environ.get("WORLDKIT_BUILD_RAM_GB", "6"))
    try:
        rss = json.load(open(os.path.join(sh_out, "scene.json"))).get("build_rss_mb")
    except (OSError, ValueError):
        rss = None
    if rss:
        return max(2.0, 1.25 * rss / 1024.0 + 0.5)
    if shot and shot.get("build_ram_gb"):                    # measured by an earlier run (results.py learn)
        return max(2.0, float(shot["build_ram_gb"]))
    return dflt


def build_all(cmds, env, max_builds=None, shots=()):
    """--build-only: render_scene.sh --build-only for every shot, several at once: one core each (a build is mostly
    single-threaded Python; cores - 1, one left for the system), as many as the RAM holds at their measured peaks
    (build_peak_gb, 4 GB kept free), at most WORLDKIT_MAX_BUILDS; each start waits for its peak in free RAM.
    Returns the number of failed builds (the exit code)."""
    cores = os.cpu_count() or 2
    try:
        tot = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal:")) / 1024 ** 2
    except (OSError, StopIteration):
        tot = 16.0
    by_id = {s["id"]: s for s in shots}
    peaks = {sid: build_peak_gb(cmd[cmd.index("--out") + 1], by_id.get(sid)) for sid, _, cmd in cmds}
    per = max(peaks.values()) if peaks else float(os.environ.get("WORLDKIT_BUILD_RAM_GB", "6"))
    cap = max(1, min(int(max_builds or 64), max(1, cores - 1), int(max(0.0, tot - 4.0) // per)))
    env = dict(env, WORLDKIT_ALLOW_CPU=env.get("WORLDKIT_ALLOW_CPU", "1"))
    print(f"\n== build only: {len(cmds)} shot(s), up to {cap} at once ({cores} cores, {tot:.0f} GB RAM)", flush=True)
    todo, running, failed, t0 = [cmds[i] for i in longest_first(cmds, list(shots))], {}, [], time.time()
    while todo or running:
        for sid in list(running):
            p, ts = running[sid]
            if p.poll() is not None:
                running.pop(sid)
                ok = p.returncode == 0
                failed += [] if ok else [sid]
                print(f"   {sid}: {'built' if ok else 'FAILED (see its logs/build.log)'} in {(time.time() - ts) / 60:.1f} min",
                      flush=True)
        while todo and len(running) < cap and (not running or _mem_available_gb() >= peaks.get(todo[0][0], per) + 2.0):
            sid, q, cmd = todo.pop(0)
            out = cmd[cmd.index("--out") + 1]
            os.makedirs(os.path.join(out, "logs"), exist_ok=True)
            bcmd = cmd[:cmd.index("--") if "--" in cmd else len(cmd)] + ["--build-only"] + \
                (cmd[cmd.index("--"):] if "--" in cmd else [])
            log = open(os.path.join(out, "logs", "prebuild.log"), "w")
            running[sid] = (subprocess.Popen(bcmd, env=env, stdout=log, stderr=subprocess.STDOUT), time.time())
            print(f"   {sid}: building", flush=True)
        time.sleep(float(os.environ.get("WORLDKIT_POLL_S", "5")))
    print(f"== build only: {len(cmds) - len(failed)}/{len(cmds)} built in {(time.time() - t0) / 60:.1f} min"
          + (f"; failed: {', '.join(failed)}" if failed else ""), flush=True)
    return len(failed)


def _util_text(u):
    return (f"mean {u['mean']:.0f} %, busy {u['busy']:.0%} of the time, peak {u['peak']:.0f} %, "
            f"{u['mem_peak_mib']:.0f} MiB, {u['samples']} samples") if u else "not sampled (no nvidia-smi)"


def prebuilt_check(path, aout, only, draft=False):
    """0 when OUT/assets holds a laptop build (cloud.py launch --prebuilt) made from this checkout's files (same tree, or same commits and clean),
    self-contained and covering `only`; else print why and return 2 (the run stops: nothing unreproducible is
    rendered)."""
    import assets as _assets
    p = os.path.join(aout, "BUILD.json")
    stamp = json.load(open(p)) if os.path.exists(p) else None

    def head(d):
        r = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip()
    proj = os.path.dirname(os.path.abspath(path))
    trees = {"engine": _assets.commit_tree(REPO, "HEAD"), "project": _assets.commit_tree(proj, "HEAD")}
    probs = _assets.prebuilt_problems(stamp, head(REPO), head(proj), sorted(only) if only else None, trees, draft)
    if draft and stamp:
        drift = _assets.prebuilt_drift(stamp, head(REPO), head(proj), trees)
        rp = os.path.join(aout, "assets.json")
        note = _assets.draft_note(drift, json.load(open(rp)) if os.path.exists(rp) else {}, only)
        with open(os.path.join(aout, "DRAFT.md"), "w") as fh:
            fh.write("\n".join(note) + "\n")
        for x in note:
            print(f"--prebuilt: {x}", flush=True)
    missing = [f for f in _assets.PREBUILT_FILES if not os.path.exists(os.path.join(aout, f))]
    if missing:
        probs.append(f"missing from the run: {', '.join(missing)}")
    for x in probs:
        print(f"--prebuilt: {x}", flush=True)
    return 2 if probs else 0


def run_assets(m, path, out, out_root, env, only, args):
    """job.py --assets: model, deepen and check every asset of the manifest's "assets" list (worldkit/modeling.py,
    CPU), render each one's review views (GPU), lay out OUT/assets/ASSET_SHEET.png and pack the run (the library
    units it made come back with it). --only names assets. --prebuilt: OUT/assets already holds the laptop's build
    (cloud.py launch --prebuilt): it is checked (prebuilt_check), not rebuilt. JOB_REPORT.md records the build and
    sheet times and the GPU's utilisation over the sheet (worldkit.gpu.Utilization). Returns the exit code."""
    src = m.get("assets")
    if not src:
        print('--assets: the manifest has no "assets" entry (the ASSETS list, relative to job.json)', flush=True)
        return 2
    src = src if os.path.isabs(src) else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), src))
    aout = os.path.join(out, "assets")
    os.makedirs(aout, exist_ok=True)
    t0 = time.time()
    tool = os.path.join(REPO, "scripts", "assets.py")
    extra = ["--only", ",".join(sorted(only))] if only else []
    env = dict(env, WORLDKIT_GPU_MACHINE=env.get("WORLDKIT_GPU_MACHINE", "1"))
    print(f"== assets: {src} -> {aout}", flush=True)
    sys.path.insert(0, REPO)
    from worldkit import gpu as _gpu
    if "--prebuilt" in args:                                # the laptop's build, checked again here
        draft = "--draft" in args
        rc, how = prebuilt_check(path, aout, only, draft), "prebuilt (DRAFT: not the launch commits' build)" \
            if draft else "prebuilt"
    else:
        rc, how = subprocess.call([sys.executable, tool, "build", src, aout] + extra, env=env), "built here"
    t_build = time.time() - t0
    print(f"== assets: {how}, {t_build:.0f} s", flush=True)
    util = {}
    if rc == 0 or (how == "built here" and os.path.exists(os.path.join(aout, "assets.json"))):
        t1 = time.time()
        with _gpu.Utilization() as u:
            rc2 = subprocess.call([sys.executable, tool, "sheet", aout] + extra, env=env)
        util, t_sheet = u.summary, time.time() - t1
        rc = rc or rc2
        print(f"== sheet: {t_sheet:.0f} s, GPU {_util_text(util)}", flush=True)
    with open(os.path.join(aout, "JOB_REPORT.md"), "w") as fh:
        fh.write(f"# Job report: {m.get('name')} (assets)\n\n- exit {rc}, {(time.time() - t0) / 60:.1f} min\n"
                 f"- build: {how}, {t_build:.0f} s; sheet GPU {_util_text(util)}\n"
                 f"- see ASSETS.md (QA) and ASSET_SHEET.png (review), then on the laptop: "
                 f"python3 <engine>/scripts/assets.py approve --job <project>/job.json NAMES\n")
        dp = os.path.join(aout, "DRAFT.md")
        if os.path.exists(dp):
            fh.write("\n" + open(dp).read())
    if "--pack" in args or (m.get("results") or {}).get("auto_pack"):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import results as _res
            arc = _res.pack(path, "assets", out_root=out_root, since=t0)
            print(f"\nRESULTS {arc}", flush=True)
        except BaseException as e:                          # packing never fails the run
            print(f"results not packed ({type(e).__name__}: {e})", flush=True)
    return rc


def main():
    args = sys.argv[1:]
    if "--list" in args:
        print("\n".join(list_manifests()) or "no manifests in jobs/")
        return
    probe = "--probe" in args                                # a final, measured on 2 frames per shot
    after_only, no_after = "--after-only" in args, "--no-after" in args
    if after_only and (no_after or probe):
        sys.exit("--after-only runs only the after step: not with --no-after or --probe")
    mode = "look" if "--look" in args else "preview" if "--preview" in args else "final"
    if mode == "final" and not probe and os.environ.get("WORLDKIT_ASSET_VERSIONS", "approved") != "approved":
        sys.exit("WORLDKIT_ASSET_VERSIONS=latest shows unapproved assets: previews only, never a final")
    if (probe or after_only) and mode != "final":
        sys.exit(f"{'--probe' if probe else '--after-only'} works on the final: not with --look or --preview")
    plan_only = "--plan" in args
    valued = ("--only", "--every", "--quality", "--jobs", "--parallel-shots", "--queue", "--skip-task", "--after")

    def opt(name):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None
    only = set(opt("--only").split(",")) if opt("--only") else None
    every_cli, quality_cli, jobs_cli = opt("--every"), opt("--quality"), opt("--jobs")
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in valued)]
    how, path = find_manifest(pos[0] if pos else None)
    # the code this job builds must be the code we think it is: the engine and the manifest's repository are git
    # checkouts at their upstream (pulled when behind and clean), else NO-GO (scripts/codecheck.py; 2026-12-03: a
    # copied project folder from the day before rendered a whole preview without the audit fixes)
    if os.environ.get("WORLDKIT_CODECHECK", "1") != "0":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import codecheck
        print("== code", flush=True)
        mdir = os.path.dirname(os.path.abspath(path))
        try:                                                 # job.json "repository": the URL the fix commands use
            hint = json.load(open(path)).get("repository")
        except (OSError, ValueError):
            hint = None
        ok, res = codecheck.check_all([REPO, mdir], hints={mdir: hint},
                                      pull=not plan_only and os.environ.get("WORLDKIT_AUTO_PULL", "1") != "0")
        if ok and any(r["pulled"] for r in res) and os.environ.get("WORLDKIT_REEXEC") != "1":
            # this process still runs the code it started with (job.py, gpuplan): start again on the pulled code
            print("   code pulled: restarting the job on it", flush=True)
            sys.stdout.flush()
            os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, WORLDKIT_REEXEC="1"))
        if not ok:
            print("NO-GO: the code above is not current; fix it (commands above) or set WORLDKIT_ALLOW_STALE=1",
                  flush=True)
            sys.exit(3)
    m = json.load(open(path))
    if opt("--after") is not None:          # this run's after step instead of the manifest's (same placeholders)
        m["after"] = opt("--after")
    base = os.path.dirname(path)
    out_root = os.environ.get("WORLDKIT_OUT_ROOT", os.getcwd())
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = out if os.path.isabs(out) else os.path.join(out_root, out)
    env = dict(os.environ, **{k: str(v) for k, v in m.get("env", {}).items()})
    # the manifest's env shapes the builds: part of the build key (scripts/buildkey.py)
    env["WORLDKIT_BUILD_ENV"] = ",".join(sorted(set(filter(None, os.environ.get("WORLDKIT_BUILD_ENV", "").split(",")))
                                                | set(m.get("env", {}))))
    if m.get("assets"):                                     # builds deepen what the approved assets' kits make
        asrc = m["assets"] if os.path.isabs(m["assets"]) else \
            os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), m["assets"]))
        env.setdefault("WORLDKIT_ASSET_LIST", asrc)
        env.setdefault("WORLDKIT_ASSET_DIR", os.path.dirname(asrc))
    if "--assets" in args:                                  # the asset modeling stage, not the shots
        sys.exit(run_assets(m, path, out, out_root, env, only, args))
    shots = [s for s in m["shots"] if only is None or s["id"] in only]
    if after_only:
        if not m.get("after"):
            sys.exit("--after-only: the manifest has no \"after\" step")
        shots = []                                           # the frames are there: build and render nothing

    print(f"== job: {m.get('name')} ({m.get('type', 'video')}), manifest {path} [found via {how}]")
    print(f"   mode {mode}, {len(shots)} shot(s), output {out}"
          + (f", every {every_cli} frames" if every_cli else "") + (f", quality {quality_cli}" if quality_cli else "")
          + (f", {jobs_cli} parallel render(s)" if jobs_cli else ""))
    bad = realism_quality_errors(m, shots, mode, quality_cli)
    if bad:
        sys.exit("final quality: the realism pass redraws these frames at 720x1280, so they render at gpu_guide "
                 "(2026-12-04: a gpu_final night cost $3.49 for frames it redrew):\n  " + "\n  ".join(bad) +
                 "\n  set the final quality to gpu_guide, or \"final_without_realism\": true in the manifest")
    cmds = []
    explicit_jobs = {}
    for s in shots:
        q = quality_cli or (s.get("quality") or {}).get(mode) or m.get("quality", {}).get(mode) or \
            (m.get("quality", {}).get("preview") if mode == "look" else None) or \
            ("gpu_preview" if mode in ("preview", "look") else "gpu_final")
        if mode == "look":                                   # tiny frames: workers by the live load like any shot
            jobs = jobs_cli or str(s.get("look_jobs", m.get("look_jobs", "auto")))
        else:
            jobs = jobs_cli or str(s.get("jobs", m.get("jobs", "auto")))
        if probe:
            jobs = "1"                                       # alone on the card: the cost of one render
        if jobs.isdigit():
            explicit_jobs[s["id"]] = int(jobs)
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
        if probe:
            cmd += ["--probe"]
        if s.get("args"):
            cmd += ["--"] + [str(a) for a in s["args"]]
        cmds.append((s["id"], q, cmd))
    shot_by_out = {c[c.index("--out") + 1]: s for s, (_, _, c) in zip(shots, cmds)}

    def shot_env(sid, base_env):
        return shot_environment(next((x for x in shots if x["id"] == sid), {}), base_env)
        print(f"   shot {s['id']:>6}: {q:<12} frames {s.get('frames', 'scene range'):<10} {os.path.relpath(cmd[1], REPO) if cmd[1].startswith(REPO) else cmd[1]}")
    par_opt = "1" if probe else opt("--parallel-shots") or str(m.get("parallel_shots", "auto"))
    explicit_lanes = int(par_opt) if par_opt.isdigit() else None
    dirs = {sid: cmd[cmd.index("--out") + 1] for sid, _, cmd in cmds}
    hw = gpuplan.detect(out_root)
    gplan = gpuplan.plan(m, dirs, mode, hw, explicit_jobs, explicit_lanes, {s["id"] for s in shots})
    plan_text = gpuplan.text(gplan)
    print(plan_text, flush=True)
    # a probe measures renders alone, and --after-only runs the after step only: no side tasks there
    tasks = GpuTasks(m, base, env, os.path.join(out, mode, "tasks"),
                     [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--queue"], hw,
                     enabled=not probe and not after_only,
                     skip=[args[i + 1] for i, a in enumerate(args[:-1]) if a == "--skip-task"])
    if tasks.todo:
        print(f"   GPU side tasks: {', '.join(t['id'] for t in tasks.todo)} (start when the GPU idles and they fit)",
              flush=True)
    if plan_only:
        return
    if "--build-only" in args:
        # build every shot's scene and stop (no render, no GPU needed: e.g. on a cheap many-core CPU machine whose
        # disk the GPU machine then uses): builds in parallel up to cores/2 and the RAM at their peak; scenes
        # already built from the same inputs are kept (build keys), so a later render starts at once
        sys.exit(build_all(cmds, env, os.environ.get("WORLDKIT_MAX_BUILDS"), shots))
    poll = float(os.environ.get("WORLDKIT_POLL_S", "5"))

    t0 = time.time()
    results = []
    unbuilt = [sid for sid, _, c in cmds if not os.path.exists(os.path.join(c[c.index("--out") + 1], "scene.json"))]
    if hw["gpus"] and unbuilt:                               # paid GPU time spent waiting for CPU builds
        print(f"   ! {len(unbuilt)}/{len(cmds)} scene(s) still to build on this GPU machine ({', '.join(unbuilt)}): the "
              f"GPU waits while they build; build them first on a CPU machine (job.py --build-only) to pay only for "
              f"rendering", flush=True)
    # the whole run's GPU load (what is paid for), not only each shot's render window: JOB_REPORT "GPU over the run"
    run_log = os.path.join(out, mode, "gpu_run.csv")
    tel = None
    if hw["gpus"] or os.environ.get("WORLDKIT_FAKE_SMI"):
        os.makedirs(os.path.dirname(run_log), exist_ok=True)
        try:
            os.remove(run_log)
        except OSError:
            pass
        tel = subprocess.Popen([sys.executable, os.path.join(REPO, "scripts", "gpuplan.py"), "--telemetry", run_log],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    events = []                                              # out-of-memory backoffs, watchdog, admissions
    # pipeline: while shot i renders on the GPU, shot i+1's scene builds on the CPU (render_scene.sh --build-only),
    # so the GPU never waits for a build except the first. --no-prebuild turns it off.
    prebuild = "--no-prebuild" not in args
    pending = {}                                             # shot id -> Popen of its background build

    def out_of(cmd):
        return cmd[cmd.index("--out") + 1]

    ram_state = {"blocked": False, "last_stop": 0.0}         # renders first: a render waiting for RAM stops a build

    def render_headroom_gb():
        """RAM one more render worker needs (renders come first: the GPU is what is paid for): the biggest per-render
        RAM of the running shots and of the built shots waiting, else WORLDKIT_RENDER_RAM_GB (8; a preview worker
        measured 7.7 GB, 2026-12-03)."""
        try:
            run_, queue_ = list(running), list(queue)
        except NameError:                                    # one shot at a time (no elastic loop): no renders known
            run_, queue_ = [], []
        vals = [r["ram"] / 1024.0 for r in run_ if r.get("ram")]
        for i in queue_:
            sid_, _, c_ = cmds[i]
            if os.path.exists(os.path.join(out_of(c_), "scene.json")) and sid_ not in pending:
                try:
                    vals.append(gpuplan.shot_info(sid_, shot_def.get(sid_, {}), out_of(c_), mode == "look")["ram_mb"]
                                / 1024.0)
                except Exception:                            # noqa: BLE001
                    pass
        return max(vals) if vals else float(os.environ.get("WORLDKIT_RENDER_RAM_GB", "8"))

    def start_build(i):
        if not prebuild or i >= len(cmds):
            return False
        sid, _, cmd = cmds[i]
        sh_out = out_of(cmd)
        if os.path.exists(os.path.join(sh_out, "scene.blend")) or sid in pending:
            return False
        # RAM a build needs (its measured estimate from an earlier build of the shot, else 6 GB) + a 4 GB reserve,
        # on top of the builds already running (their RAM is already counted out of MemAvailable)
        # its peak + a 4 GB reserve + what the builds already running will still grow by (they start small)
        # + the RAM of one more render worker: a build never takes what the next render needs (2026-12-03: 4 builds +
        # renders held 28.x of 29 GB)
        need = float(os.environ.get("WORLDKIT_PREBUILD_MIN_GB", 0)) or \
            (_build_ram_gb(sh_out) + 2.0 + 0.6 * sum(_build_ram_gb(out_of(c)) for x, _, c in cmds if x in pending)
             + (render_headroom_gb() if hw["gpus"] else 0.0))
        if _mem_available_gb() < need and not hw_profile:
            print(f"   prebuild of {sid} skipped: less than {need:.0f} GB of RAM free", flush=True)
            return False
        os.makedirs(os.path.join(sh_out, "logs"), exist_ok=True)
        bcmd = cmd[:cmd.index("--") if "--" in cmd else len(cmd)] + ["--build-only"] + (cmd[cmd.index("--"):] if "--" in cmd else [])
        log = open(os.path.join(sh_out, "logs", "prebuild.log"), "w")
        pending[sid] = subprocess.Popen(bcmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"   building shot {sid} in the background (CPU) while the GPU renders", flush=True)
        return True

    hw_profile = bool(os.environ.get("WORLDKIT_HW_PROFILE"))

    def _build_ram_gb(sh_out):
        return build_peak_gb(sh_out, shot_by_out.get(sh_out))

    def _mem_total_gb():
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
        except OSError:
            pass
        return float(hw.get("ram_free_mb", 16384)) / 1024

    def _builds_cap(hw):
        """Builds at once, never more than the machine holds at their PEAK: a build is mostly one core of Python, so
        cores / 2 (the other half feeds the GPU renders; the CPU meter also stops new builds above its high mark),
        the RAM total minus an 8 GB reserve for the renders divided by the heaviest build's measured peak
        (build_peak_gb), at most WORLDKIT_MAX_BUILDS (default: no extra cap), at least 1. Each start also needs its
        peak in free RAM right now (start_build) and the RAM watchdog stops the newest build under 3 GB free.
        (2026-12-02: 4 builds + renders filled 29.1 of 29.9 GB; 2026-12-03: 2 builds at once on 8 cores / 29 GB left
        half the CPU and 13 GB idle while the GPU waited 2 h for scenes.)"""
        cap = int(os.environ.get("WORLDKIT_MAX_BUILDS", "64"))
        per = max([_build_ram_gb(out_of(c)) for _, _, c in cmds] or [6.0])
        reserve = max(8.0, 2.0 * render_headroom_gb()) if hw.get("gpus") else 4.0   # two render workers' RAM first
        by_ram = int(max(0.0, _mem_total_gb() - reserve) // per)
        return max(1, min(cap, int(hw.get("cpu_cores", 2)) // 2, by_ram))
    lanes = gplan["lanes"]
    if lanes > 1 or (not explicit_lanes and hw["gpus"] and len(cmds) > 1):   # elastic: may grow from 1
        # several shots at once: a shot starts when its renders fit next to the running ones (estimate + live VRAM);
        # a lighter shot further down the queue may go first; unknown shots are built first to learn their need
        rows = {r["id"]: r for r in gplan["shots"]}
        shot_def = {s["id"]: s for s in shots}
        baseline = gpuplan.live_used(hw) if hw["gpus"] else {}
        wd = gpuplan.Watchdog()
        cpr = max(1.0, float(os.environ.get("WORLDKIT_CORES_PER_RENDER", "2")))
        cpu_total = max(1, int(hw.get("cpu_cores", 1) // cpr))
        ram0 = hw.get("ram_free_mb", 0) - float(os.environ.get("WORLDKIT_RAM_RESERVE_GB", "4")) * 1024
        per_cli = os.environ.get("WORLDKIT_JOBS_PER_SHOT")
        cpu_meter, elastic = gpuplan.CpuMeter(), gpuplan.Elastic()
        gov = gpuplan.Governor()                             # workers of running shots, frame by frame
        queue, running, built_skip, hot_seen, done_builds = list(range(len(cmds))), [], set(), set(), set()
        print(f"\n   up to {lanes} shots at once ({gplan['lanes_why']})", flush=True)
        held = {}                                            # last admission pass: shot ahead -> why it waits
        while queue or running:
            now = time.time()
            live = gpuplan.live_used(hw) if hw["gpus"] else {}
            reserved, on_card, n_workers = {}, {}, 0
            for r in running:
                cards, per = shot_load(r)
                n_workers += len(cards)
                for c in cards:
                    reserved[c] = reserved.get(c, 0) + per
                    on_card[c] = on_card.get(c, 0) + 1
            for g in hw["gpus"]:
                wd.feed(now, g["index"], live.get(g["index"], 0), g["vram_mb"], on_card.get(g["index"], 0))
            hot = wd.hot(now)
            for c in hot - hot_seen:
                events.append(f"watchdog: card {c} above {100 * wd.high:.0f} % VRAM for {wd.hold:.0f} s with "
                              f"{on_card.get(c, 0)} renders: no new work there until it cools down")
                print("   " + events[-1], flush=True)
            hot_seen = set(hot)
            for c, mb in tasks.reserved().items():           # GPU side tasks hold memory too
                reserved[c] = reserved.get(c, 0) + mb
            if queue:                                        # renders first: tasks never block the next shot
                nsid, _, ncmd = cmds[queue[0]]
                ninfo = gpuplan.shot_info(nsid, shot_def[nsid], out_of(ncmd), mode == "look")
                nneed = ninfo["need_mb"]
                nwant = max(1, -(-gpuplan.renders_alone(nneed, hw, ninfo["ram_mb"])["renders"] // lanes)) \
                    if nneed else 1
            else:
                nneed, nwant = None, 1
            tasks.tick(now, live, baseline, {c: v - tasks.reserved().get(c, 0) for c, v in reserved.items()},
                       nneed, nwant, hot)
            started = False
            if not explicit_lanes and hw["gpus"]:            # parallelism follows the GPU's live load
                cpu_meter.sample()
                util_now = gpuplan.live_util(hw)
                elastic.feed(now, util_now, cpu_meter.busy)
                gov.feed(now, util_now, cpu_meter.busy)
                # more render slots only when a render can use them: a built shot waiting, or a running shot with
                # frames nobody has claimed; while every queued shot is still building, the GPU waits for the CPU
                # and extra slots are noise (2026-12-03: 35 slots, "up to 11 shots", GPU idle 2 h)
                free = {g["index"]: gpuplan.budget_mb(g) - max(0, live.get(g["index"], 0) -
                                                                baseline.get(g["index"], 0)) for g in hw["gpus"]}
                d = elastic.step(now, can_grow=render_work_waiting(queue, pending, cmds, running, held, free))
                if d > 0:
                    if queue and lanes < gpuplan.lanes_cap(len(cmds)):
                        lanes += 1
                    events.append(f"GPU under {elastic.target:.0f} % for {elastic.hold:g} s, CPU "
                                  f"{100 * (cpu_meter.busy or 0):.0f} %: +1 render slot ({cpu_total + elastic.boost}"
                                  f" in all), up to {lanes} shots at once")
                    print("   " + events[-1], flush=True)
                elif d < 0:
                    lanes = max(gplan["lanes"], lanes - 1)
                    events.append(f"CPU above {elastic.cpu_high:.0f} % for {elastic.hold:g} s: -1 render slot "
                                  f"({cpu_total + elastic.boost} in all), up to {lanes} shots at once")
                    print("   " + events[-1], flush=True)
            # RAM watchdog: builds grow after they start; when free RAM falls under WORLDKIT_RAM_MIN_GB (3), the newest
            # background build is stopped and re-queued (it restarts when RAM allows) instead of the system killing
            # the whole job
            low = _mem_available_gb() < float(os.environ.get("WORLDKIT_RAM_MIN_GB", "3"))
            starved = ram_state["blocked"] or (gov.why or "").startswith("RAM")   # a render waits for RAM
            sid = None if hw_profile else build_to_stop(list(pending), low, starved, now, ram_state["last_stop"])
            if sid is not None:
                ram_state["last_stop"] = now
                try:
                    pending[sid].terminate()
                    pending[sid].wait(timeout=60)
                except Exception:                            # noqa: BLE001
                    pending[sid].kill()
                pending.pop(sid)
                events.append((f"RAM under {os.environ.get('WORLDKIT_RAM_MIN_GB', '3')} GB free" if low else
                               "a render waits for RAM (renders first)") + f": background build of {sid} stopped and "
                              f"re-queued")
                print("   " + events[-1], flush=True)
            for sid in list(pending):                       # finished background builds
                if pending[sid].poll() is not None:
                    if pending[sid].returncode != 0:
                        print(f"   background build of {sid} failed (see its logs/prebuild.log); it builds when it "
                              f"starts", flush=True)
                        built_skip.add(sid)
                    else:
                        done_builds.add(sid)
                    pending.pop(sid)
            # builds in parallel: a preview renders few frames, so building scenes (CPU) is most of the job; as many
            # builds at once as cores, RAM and the CPU load allow (WORLDKIT_MAX_BUILDS caps it), unbuilt shots in order
            if prebuild:
                cap = _builds_cap(hw)
                busy = cpu_meter.busy if hw["gpus"] else None
                order = longest_first(cmds, shots)            # longest builds first: no long build at the end
                if ram_state["blocked"]:                      # a render waits for RAM: no new build takes it
                    order = []
                for i in [j for j in order if j in queue]:
                    if len(pending) >= cap or (pending and busy is not None and busy * 100 >= elastic.cpu_high):
                        break
                    sid = cmds[i][0]
                    if sid in pending or sid in built_skip or os.path.exists(os.path.join(out_of(cmds[i][2]), "scene.blend")):
                        continue
                    if not start_build(i):
                        if not pending:
                            built_skip.add(sid)              # cannot prebuild (RAM): it builds when it starts
                        break
            blocked = any(r.get("block") for r in running)
            if queue and len(running) < lanes and not blocked:
                n_run = n_workers
                ram_left = ram0 - sum(len(shot_load(r)[0]) * r["ram"] for r in running)
                if hw["gpus"] and not hw_profile:
                    ram_left = min(ram_left, gpuplan.ram_free_now(hw) -
                                   float(os.environ.get("WORLDKIT_RAM_RESERVE_GB", "4")) * 1024)
                held = {}                                    # shot ahead in the queue -> why it waits
                ram_state["blocked"] = False
                for qi, i in enumerate(queue):
                    sid, q, cmd = cmds[i]
                    if sid in pending:
                        held[sid] = "building"
                        continue                             # its build is running: never build twice
                    sh_out = out_of(cmd)
                    built = os.path.exists(os.path.join(sh_out, "scene.json")) and \
                        os.path.exists(os.path.join(sh_out, "scene.blend"))
                    if not built and prebuild and (pending or running) and sid not in built_skip:
                        held[sid] = "not built yet"
                        continue                             # build it first (prebuild) to learn its memory
                    info = gpuplan.shot_info(sid, shot_def[sid], sh_out, mode == "look")
                    need, rr = info["need_mb"], info["ram_mb"]
                    ej = explicit_jobs.get(sid) or (int(per_cli) if per_cli and per_cli.isdigit() else None) or \
                        (1 if explicit_lanes else None)
                    if not hw["gpus"]:
                        slots, block = [], False             # no GPU memory to protect (CPU test runs)
                    elif need is None:
                        if running:
                            held[sid] = "memory unknown"
                            continue
                        slots, block = [], True              # unknown and alone: it plans itself after its build
                    else:
                        fit = gpuplan.renders_alone(need, hw, rr)["renders"]
                        want = ej or max(1, -(-(fit + elastic.boost) // lanes))   # elastic slots go to new starts
                        slots = gpuplan.admit(need, want, hw, reserved, live, baseline, hot,
                                              cpu_total + elastic.boost - n_run, ram_left, rr,
                                              min_renders=ej or 1) if hw["gpus"] \
                            else []
                        block = False
                        if not slots:
                            if rr and ram_left < rr:             # this render waits for RAM: builds give way
                                ram_state["blocked"] = True
                                held[sid] = "waits for RAM"
                                if running:
                                    continue
                            if running:
                                held[sid] = "does not fit yet"
                                continue                     # does not fit next to the running shots yet
                            avail = {g["index"]: gpuplan.budget_mb(g) for g in hw["gpus"] if g["index"] not in hot} \
                                or {g["index"]: gpuplan.budget_mb(g) for g in hw["gpus"]}
                            slots = gpuplan.assign(ej or 1, avail, need) if hw["gpus"] else []
                            block = not hw["gpus"]
                    cmd = list(cmd)
                    auto = ej is None and bool(hw["gpus"])          # workers then follow the live load (job.py)
                    if slots and cmd[cmd.index("--jobs") + 1] == "auto" and not auto:
                        cmd[cmd.index("--jobs") + 1] = str(len(slots))
                    if built and "--rebuild" in cmd and sid in done_builds:
                        cmd.remove("--rebuild")
                    senv = shot_env(sid, dict(env) if block else dict(env, WORLDKIT_SHARED_GPU="1"))
                    if slots:
                        senv["WORLDKIT_GPU_SLOTS"] = ",".join(map(str, slots))
                    if auto:
                        senv["WORLDKIT_WORKER_CONTROL"] = "1"
                    os.makedirs(os.path.join(sh_out, "logs"), exist_ok=True)
                    fh = open(os.path.join(sh_out, "logs", "run.log"), "a")
                    why = (f"{len(slots)} render(s) on card(s) {','.join(map(str, slots))}, ~{need / 1024:.1f} GB "
                           f"each ({info['source']})") if need and slots else \
                        ("memory unknown: alone, plans after its build" if block else "no GPU")
                    if qi:
                        why += "; ahead of " + ", ".join(f"{cmds[j][0]} ({held.get(cmds[j][0], 'waiting')})"
                                                         for j in queue[:qi])
                    print(f"\n######## shot {sid} ({q}) started: {why} (log: {fh.name})", flush=True)
                    running.append({"sid": sid, "q": q, "i": i, "slots": slots, "need": need or 0, "ram": rr,
                                    "block": block, "overlap": bool(running), "t": time.time(), "fh": fh,
                                    "out": sh_out, "auto": auto,
                                    "p": subprocess.Popen(cmd, env=senv, stdout=fh, stderr=subprocess.STDOUT)})
                    for r in running:
                        r["overlap"] = r["overlap"] or len(running) > 1
                    queue.pop(qi)
                    started = True
                    break                                    # one start per tick: live numbers catch up
            if not started and not explicit_lanes and hw["gpus"]:
                # frame-level parallelism: one worker more (or less) in ANY running shot, from the live load
                live_now = gpuplan.live_used(hw)
                states = {}
                for r in running:
                    st = shot_status(r)
                    if st is not None:
                        states[st["id"]] = (r, dict(st, fixed=st.get("fixed") or not r["auto"]))
                ram_now = gpuplan.ram_free_now(hw) if not hw_profile else hw.get("ram_free_mb")
                act = gov.decide(now, [v[1] for v in states.values()], hw, live_now, ram_now)
                if act and act["shot"] in states:
                    r, st = states[act["shot"]]
                    n = len([w for w in st["workers"] if w.get("state") != "stopping"])
                    if act["action"] == "add":
                        set_control(r, n + 1, act["why"], card=act["card"])
                    else:
                        set_control(r, max(1, n - 1), act["why"], stop_card=act["card"])
                    events.append(f"shot {r['sid']}: {'+1' if act['action'] == 'add' else '-1'} worker on card "
                                  f"{act['card']} ({act['why']})")
                    print("   " + events[-1], flush=True)
            time.sleep(poll)
            for r in list(running):
                if len(running) > 1:
                    r["overlap"] = True
                if r["p"].poll() is None:
                    continue
                running.remove(r)
                r["fh"].close()
                rc, dt = r["p"].returncode, time.time() - r["t"]
                if rc == gpuplan.OOM_EXIT and r["overlap"] and lanes > 1:
                    lanes -= 1
                    queue.insert(0, r["i"])
                    events.append(f"shot {r['sid']}: out of GPU memory next to other shots → at most {lanes} "
                                  f"shot(s) at once from now on; re-queued (only its missing frames render again)")
                    print("   " + events[-1], flush=True)
                    continue
                if rc == gpuplan.OOM_EXIT:
                    events.append(oom_event(r["sid"], r["out"]))
                    print("   " + events[-1], flush=True)
                results.append((r["sid"], r["q"], rc, dt))
                print(f"   shot {r['sid']} {'done' if rc == 0 else f'FAILED ({rc})'} in {dt / 60:.1f} min", flush=True)
        for p in pending.values():
            p.wait()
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
            proc = subprocess.Popen(cmd, env=shot_env(sid, env))
            nxt = None
            if i + 1 < len(cmds):
                ni = gpuplan.shot_info(cmds[i + 1][0], shots[i + 1], out_of(cmds[i + 1][2]), mode == "look")
                nxt = (ni["need_mb"], gpuplan.renders_alone(ni["need_mb"], hw, ni["ram_mb"])["renders"]
                       if ni["need_mb"] else 1)
            while proc.poll() is None:                       # GPU side tasks fill the idle windows
                if tasks.pending() and hw["gpus"]:
                    ci = gpuplan.shot_info(sid, shots[i], out_of(cmd), mode == "look")
                    cur = (ci["need_mb"], gpuplan.renders_alone(ci["need_mb"], hw, ci["ram_mb"])["renders"]) \
                        if ci["need_mb"] else None
                    # renders first: room is kept for this shot's renders (still building, or backing off after
                    # an OOM) and for the next shot's, whichever needs more
                    keep = max([x for x in (cur, nxt) if x and x[0]], key=lambda x: x[0] * x[1], default=(None, 1))
                    tasks.tick(time.time(), gpuplan.live_used(hw), {}, {}, keep[0], keep[1])
                time.sleep(poll if tasks.pending() else 0.2)
            rc = proc.returncode
            results.append((sid, q, rc, time.time() - t))
            if rc == gpuplan.OOM_EXIT:
                events.append(oom_event(sid, out_of(cmd)))
                print("   " + events[-1], flush=True)
            elif rc != 0:
                print(f"shot {sid} failed (exit {rc}); continuing with the next shot", flush=True)
    tasks.finish(poll)
    if mode == "final" and not probe and not no_after and m.get("after") and all(r[2] == 0 for r in results):
        cmd = expand(m["after"], base, os.path.join(out, mode), only)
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
    if tel is not None:
        tel.terminate()
        try:
            tel.wait(timeout=10)
        except subprocess.TimeoutExpired:
            tel.kill()
    lines += ["", f"Total: {(time.time() - t0) / 60:.1f} min"]
    lines += gpuplan.run_util_lines(gpuplan.read_gpu_log(run_log), results)
    lines += ["", "## GPU plan", "", "```", plan_text, "```"]
    lines += tasks.report()
    by_sid = {sid: cmd for sid, _, cmd in cmds}
    failed_l, degraded_l = [], []
    for sid, _, _, _ in results:
        if sid not in by_sid:
            continue
        try:
            ff = json.load(open(os.path.join(out, mode, sid, "failed_frames.json")))
        except (OSError, ValueError):
            continue
        bad = sorted(set(ff.get("failed", [])) | set(ff.get("missing", [])))
        if bad:
            failed_l += [f"- shot {sid}: {len(bad)} frame(s) {bad[:60]}" +
                         (f" ({len(ff.get('failed', []))} out of GPU memory at every fallback)" if ff.get("failed")
                          else "") + ":", "", "  ```", "  " + rerender_cmd(by_sid[sid], bad, m.get("env") or {}),
                         "  ```"]
        if ff.get("degraded"):
            degraded_l.append(f"- shot {sid}: " + ", ".join(
                f"{f} ({gpuplan.DEGRADE.get(int(v), v)})" for f, v in sorted(ff["degraded"].items(),
                                                                             key=lambda x: int(x[0]))))
    if failed_l:
        lines += ["", "## Failed frames", "", "Re-render only them (or re-run this job: frames on disk are skipped):",
                  ""] + failed_l
    if degraded_l:
        lines += ["", "## Degraded frames", "", "Rendered with a lighter fallback after running out of GPU memory "
                  "with one render:", ""] + degraded_l
    oom = [(sid, os.path.join(out, mode, sid, "oom.txt")) for sid, _, _, _ in results]
    oom = [(sid, [l.strip() for l in open(f) if l.strip()]) for sid, f in oom if os.path.exists(f)]
    if events or oom:
        lines += ["", "## Events", ""] + [f"- {e}" for e in events]
        lines += [f"- shot {sid}: {l}" for sid, ls in oom for l in ls]
    os.makedirs(os.path.join(out, mode), exist_ok=True)
    if probe:                                                # what the final still costs, from these measures
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import costplan
        price = float(os.environ["WK_PRICE"]) if re.fullmatch(r"[0-9.]+", os.environ.get("WK_PRICE", "")) else None
        ptext = costplan.markdown(costplan.plan(m, [os.path.join(out, mode)], int(every_cli) if every_cli else None,
                                                price))
        with open(os.path.join(out, mode, "PROBE.md"), "w") as fh:
            fh.write(ptext)
        lines += ["", ptext.replace("# Cost of the final render", "## Cost of the final render")]
    with open(os.path.join(out, mode, "JOB_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if "--pack" in args or (m.get("results") or {}).get("auto_pack"):
        try:                                                 # one archive to download and re-import (results.py)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import results as _res
            arc = _res.pack(path, mode, out_root=out_root, since=t0)     # + the library units this run made
            print(f"\nRESULTS {arc}\n  download it, then on the laptop: python3 <engine>/scripts/results.py import "
                  f"{os.path.basename(arc)} --job <project>/job.json", flush=True)
        except BaseException as e:                           # packing never fails the run
            print(f"results not packed ({type(e).__name__}: {e})", flush=True)
    sys.exit(0 if all(r[2] == 0 for r in results) else 1)


if __name__ == "__main__":
    main()
