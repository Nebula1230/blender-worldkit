#!/usr/bin/env python3
"""GPU plan: how many renders per shot and how many shots at once, for whatever machine this runs on.

    python3 scripts/gpuplan.py [job.json] [--mode final|preview|look] [--only A,B] [--hw L4] [--json]
                                        # print the plan (works without a GPU: says so)
    python3 scripts/gpuplan.py --hw A100-80 job.json     # what-if: plan for another machine
    python3 scripts/gpuplan.py --profiles                 # the built-in hardware profiles (--hw NAME)

Used by scripts/job.py (the plan at the start of a run, admission of parallel shots, workers of running shots) and
scripts/render_scene.sh (workers to start with, the shot's controller --render, telemetry, report, measured VRAM);
worldkit/render.py's workers run worker_loop() on the shot's frame queue. Pure Python,
no Blender: the per-shot VRAM estimate comes from the build (worldkit/render.py writes scene.json
"vram_estimate_mb" + "vram_breakdown"); a measured peak from an earlier run beats it, and a manifest label
("vram_gb": 9 or "weight": "heavy"|"medium"|"light" = 10/7/4 GB per render) is used before any build.

Rules (all MiB; env overrides in brackets):
  budget per card   = VRAM - max(margin [WORLDKIT_VRAM_MARGIN_MB=1536], (1 - cap [WORLDKIT_VRAM_CAP=0.90]) x VRAM)
                      - memory other processes already hold on it
  need per render   = measured peak (scaled up if the scene grew since) | build estimate x 1.15
                      [WORLDKIT_VRAM_EST_FACTOR] | manifest label | unknown; never below an earlier OOM's floor
  renders per card  = clamp(floor(budget / need), 0, class max)   (class table below: compute saturation)
  renders per shot  = sum over cards (pinned) or the minimum (WORLDKIT_PIN_GPUS=0), then capped by CPU cores
                      / [WORLDKIT_CORES_PER_RENDER=2], free RAM / RAM per render, [WORLDKIT_MAX_JOBS]; at least 1
  workers           = the shot STARTS with that many (staggered, each checked against live free VRAM); then, frame
                      by frame, the Governor adds a worker to any running shot while the GPU's mean utilisation stays
                      under 85 %, the card has room for the MEASURED peak per worker (+ its transient spike), and CPU
                      and RAM allow; it lets one exit after its frame when the CPU saturates or VRAM gets tight
                      (ShotRunner standalone, job.py across shots). No start probe. Out of memory: a ladder that never
                      stops the job (one worker less, then lighter fallbacks for the frame, then failed frames listed).
  parallel shots    = starts at max(2, number of GPUs) within the CPU cores, then ELASTIC (Elastic): one more render
                      slot / shot each time the GPUs stay under 85 % utilisation for 30 s while the CPU is not
                      saturated, one less when the CPU stays saturated [WORLDKIT_GPU_TARGET_PCT, WORLDKIT_ADAPT_S,
                      WORLDKIT_CPU_HIGH_PCT, cap WORLDKIT_MAX_PARALLEL_SHOTS]; a shot starts only when its renders
                      fit next to the running ones, by estimate AND by live free VRAM (nvidia-smi); a lighter shot
                      further down the queue may go first
"""
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIB_PER_GB = 1024
WEIGHTS_GB = {"heavy": 10, "medium": 7, "light": 4}
OOM_EXIT = 75                     # render_scene.sh exit code: out of GPU memory even with one render

# GPU class table: name pattern -> label, renders per card beyond which more processes stop adding throughput
# (they only hide the CPU gaps between frames), and the renders assumed when nothing is known about a shot yet.
CLASSES = [
    (r"H100|H200|GH200", "H100", 6, 3),
    (r"A100", "A100", 6, 3),                      # 40 GB cards are capped by VRAM long before 6
    (r"L40", "L40", 5, 3),
    (r"RTX ?A6000|6000 Ada|A40\b", "48 GB workstation", 5, 3),
    (r"A10G|\bA10\b", "A10G", 4, 2),
    (r"\bL4\b", "L4", 4, 2),
    (r"4090|5090|3090", "RTX 24 GB+", 4, 2),
    (r"V100", "V100", 3, 2),
    (r"\bT4\b", "T4", 3, 1),
]

# Hardware profiles for what-if plans and tests (--hw NAME or WORLDKIT_HW_PROFILE=NAME|path.json).
# Typical cloud shapes; a JSON file with the same keys describes any other machine.
def _gpus(name, mib, n=1):
    return [{"index": i, "name": name, "vram_mb": mib, "used_mb": 0} for i in range(n)]


PROFILES = {
    "none": {"gpus": [], "cpu_cores": 8, "ram_mb": 32768, "ram_free_mb": 28000, "disk_free_gb": 200},
    "T4": {"gpus": _gpus("Tesla T4", 15360), "cpu_cores": 8, "ram_mb": 32768, "ram_free_mb": 29000, "disk_free_gb": 200},
    "2xT4": {"gpus": _gpus("Tesla T4", 15360, 2), "cpu_cores": 16, "ram_mb": 65536, "ram_free_mb": 60000,
             "disk_free_gb": 200},
    "L4": {"gpus": _gpus("NVIDIA L4", 23034), "cpu_cores": 8, "ram_mb": 32768, "ram_free_mb": 29000, "disk_free_gb": 200},
    "A10G": {"gpus": _gpus("NVIDIA A10G", 23028), "cpu_cores": 8, "ram_mb": 32768, "ram_free_mb": 29000,
             "disk_free_gb": 200},
    "A100-40": {"gpus": _gpus("NVIDIA A100-SXM4-40GB", 40960), "cpu_cores": 12, "ram_mb": 87040,
                "ram_free_mb": 80000, "disk_free_gb": 400},
    "A100-80": {"gpus": _gpus("NVIDIA A100-SXM4-80GB", 81920), "cpu_cores": 12, "ram_mb": 174080,
                "ram_free_mb": 165000, "disk_free_gb": 400},
    "H100": {"gpus": _gpus("NVIDIA H100 80GB HBM3", 81559), "cpu_cores": 26, "ram_mb": 204800,
             "ram_free_mb": 195000, "disk_free_gb": 400},
}


def _env_f(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def _env_i(name):
    v = os.environ.get(name)
    return int(v) if v and v.strip().isdigit() else None


# ---------------------------------------------------------------- hardware
def gpu_class(name, vram_mb):
    for pat, label, mx, default in CLASSES:
        if re.search(pat, name or "", re.I):
            if label == "A100" and vram_mb < 60 * 1024:
                mx = 4
            return {"label": label, "max_renders": mx, "default_renders": default}
    gb = vram_mb / MIB_PER_GB
    return {"label": f"unknown {gb:.0f} GB", "max_renders": int(max(1, min(6, gb // 6))),
            "default_renders": int(max(1, min(4, gb // 10)))}


def _cgroup_cores():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    return None


def _meminfo():
    tot = avail = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                tot = int(line.split()[1]) // 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) // 1024
    except OSError:
        pass
    try:                                                  # containers: the cgroup limit is the real one
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        if lim != "max":
            lim = int(lim) // 2 ** 20
            used = int(open("/sys/fs/cgroup/memory.current").read()) // 2 ** 20
            tot, avail = min(tot or lim, lim), min(avail or lim, lim - used)
    except (OSError, ValueError):
        pass
    return tot, avail


def load_profile(spec):
    if spec in PROFILES:
        hw = json.loads(json.dumps(PROFILES[spec]))
        hw["source"] = f"profile {spec}"
        return hw
    hw = json.load(open(spec))
    hw.setdefault("source", f"profile {spec}")
    return hw


def _smi(query):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20, env=dict(os.environ, LC_ALL="C"))
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [[x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


def detect(path_for_disk=None):
    """The machine: GPUs (index, name, VRAM, used), CPU cores, RAM, free disk. WORLDKIT_HW_PROFILE fakes it."""
    prof = os.environ.get("WORLDKIT_HW_PROFILE")
    if prof:
        return load_profile(prof)
    gpus = []
    rows = _smi("index,name,memory.total,memory.used") or []
    for row in rows:
        try:
            gpus.append({"index": int(row[0]), "name": row[1], "vram_mb": int(float(row[2])),
                         "used_mb": int(float(row[3]))})
        except (IndexError, ValueError):
            pass
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis and gpus and all(x.strip().isdigit() for x in vis.split(",")):
        keep = [int(x) for x in vis.split(",")]
        gpus = [g for g in gpus if g["index"] in keep]      # keep nvidia-smi indices: jobs pin by them
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    cg = _cgroup_cores()
    tot, avail = _meminfo()
    try:
        disk = shutil.disk_usage(path_for_disk or os.getcwd()).free / 1e9
    except OSError:
        disk = 0.0
    return {"gpus": gpus, "cpu_cores": min(cores, cg) if cg else cores, "ram_mb": tot, "ram_free_mb": avail,
            "disk_free_gb": round(disk, 1), "source": "nvidia-smi" if gpus else "no NVIDIA GPU (nvidia-smi)"}


def live_used(hw):
    """Used VRAM per card index right now (nvidia-smi, or the fake file of a test)."""
    fake = os.environ.get("WORLDKIT_FAKE_SMI")
    if fake:
        try:
            d = json.load(open(fake))
            return {int(k): int(v) for k, v in d.get("used", {}).items()}
        except (OSError, ValueError):
            return {g["index"]: g.get("used_mb", 0) for g in hw["gpus"]}
    if str(hw.get("source", "")).startswith("profile"):
        return {g["index"]: g.get("used_mb", 0) for g in hw["gpus"]}
    rows = _smi("index,memory.used") or []
    out = {}
    for row in rows:
        try:
            out[int(row[0])] = int(float(row[1]))
        except (IndexError, ValueError):
            pass
    return out


def live_util(hw):
    """GPU utilisation (%) per card index right now (nvidia-smi, or the fake file of a test)."""
    fake = os.environ.get("WORLDKIT_FAKE_SMI")
    if fake:
        try:
            return {int(k): float(v) for k, v in json.load(open(fake)).get("util", {}).items()}
        except (OSError, ValueError):
            return {}
    if str(hw.get("source", "")).startswith("profile"):
        return {}
    out = {}
    for row in _smi("index,utilization.gpu") or []:
        try:
            out[int(row[0])] = float(row[1])
        except (IndexError, ValueError):
            pass
    return out


def ram_free_now(hw):
    if str(hw.get("source", "")).startswith("profile"):
        return hw.get("ram_free_mb", 0)
    return _meminfo()[1]


# ---------------------------------------------------------------- budgets and needs
def margin_mb(vram_mb):
    return max(_env_f("WORLDKIT_VRAM_MARGIN_MB", 1536), (1 - _env_f("WORLDKIT_VRAM_CAP", 0.90)) * vram_mb)


def budget_mb(gpu, others_mb=None):
    """What renders may use on this card: VRAM - margin - what other processes hold."""
    others = gpu.get("used_mb", 0) if others_mb is None else others_mb
    return max(0, gpu["vram_mb"] - margin_mb(gpu["vram_mb"]) - others)


def label_mb(shot):
    if not shot:
        return None
    if shot.get("vram_gb") is not None:
        return float(shot["vram_gb"]) * MIB_PER_GB
    w = str(shot.get("weight", "")).lower()
    return WEIGHTS_GB[w] * MIB_PER_GB if w in WEIGHTS_GB else None


def look_scale(meta):
    pct = _env_f("WORLDKIT_LOOK_SCALE", 33)
    res = meta.get("res") or [1080, 1920]
    return max(0.05, min(1.0, round(pct * 1920 / max(res)) / 100.0))


def shot_need(meta=None, hist=None, shot=None, look=False):
    """(MiB per render, source) with the precedence measured > build estimate > manifest label. None if unknown.

    meta: the shot's scene.json (may carry vram_estimate_mb, vram_breakdown, vram_measured_mb, vram_estimate_at_measure)
    hist: the shot's entry in vram_history.json (measured_mb, estimate_mb, oom_floor_mb)
    """
    meta, hist = meta or {}, hist or {}
    est = meta.get("vram_estimate_mb")
    need, src = None, None
    meas = meta.get("vram_measured_mb") or hist.get("measured_mb")
    if meas:
        then = meta.get("vram_estimate_at_measure") or hist.get("estimate_mb")
        grow = (est / then) if (est and then and est > then) else 1.0   # the scene grew since: scale up
        need, src = meas * grow, "measured" + (f" x{grow:.2f} (scene grew)" if grow > 1.0 else "")
    elif est:
        need, src = est * _env_f("WORLDKIT_VRAM_EST_FACTOR", 1.15), "estimate"
        if look:                                         # look pass renders ~1/3 size: film buffers shrink
            b = meta.get("vram_breakdown") or {}
            s = look_scale(meta)
            film = sum(b.get(k, 0) for k in ("film_mb", "denoise_mb", "compositor_mb"))
            need -= film * (1 - s * s)
            src += f" (look {round(100 * s)} %)"
    elif label_mb(shot):
        need, src = label_mb(shot), "label " + (f"{shot['vram_gb']} GB" if shot.get("vram_gb") is not None
                                                 else str(shot.get("weight")))
    floor = hist.get("oom_floor_mb") or meta.get("vram_oom_floor_mb")
    if floor and (need is None or floor > need):
        need, src = floor, "out-of-memory floor from an earlier run"
    return (round(need) if need else None), src


def ram_per_render(meta, need=None):
    if meta and meta.get("ram_estimate_mb"):
        return meta["ram_estimate_mb"]
    return max(3072, round(need or 0))       # unknown: Cycles keeps a host copy of everything on the card


# ---------------------------------------------------------------- renders per shot
def assign(n, avail, need, taken=None):
    """Greedy: give each of n renders to the card with the most room left (avail: {card: MiB}).
    Returns the card list (prefix-stable, so assign(k) == assign(n)[:k])."""
    taken = dict(taken or {})
    out = []
    for _ in range(n):
        if not avail:
            break
        c = max(sorted(avail), key=lambda c: (avail[c] - taken.get(c, 0) * (need or 0), -taken.get(c, 0)))
        out.append(c)
        taken[c] = taken.get(c, 0) + 1
    return out


def renders_alone(need, hw, ram_render=None, pinned=None):
    """How many renders of one shot fit on this machine, alone. Returns a dict with renders, per-card fits,
    the limiting factor and warnings."""
    gpus = hw["gpus"]
    pinned = (os.environ.get("WORLDKIT_PIN_GPUS", "1") != "0") if pinned is None else pinned
    if not gpus:
        return {"renders": 1, "fits": {}, "limit": "no GPU", "warnings": []}
    fits, warns = {}, []
    for g in gpus:
        cls = gpu_class(g["name"], g["vram_mb"])
        if need:
            fits[g["index"]] = int(max(0, min(cls["max_renders"], budget_mb(g) // need)))
        else:
            fits[g["index"]] = cls["default_renders"]
    total = sum(fits.values()) if pinned else min(fits.values())
    limit = "VRAM" if need else "class default (no estimate yet)"
    caps = []
    cpr = max(1.0, _env_f("WORLDKIT_CORES_PER_RENDER", 2))
    caps.append((max(1, int(hw.get("cpu_cores", 1) // cpr)), "CPU cores"))
    rr = ram_render or ram_per_render(None, need)
    ram_free = hw.get("ram_free_mb", 0) - _env_f("WORLDKIT_RAM_RESERVE_GB", 4) * MIB_PER_GB
    if hw.get("ram_free_mb"):
        caps.append((max(1, int(ram_free // rr)), "RAM"))
    if _env_i("WORLDKIT_MAX_JOBS"):
        caps.append((_env_i("WORLDKIT_MAX_JOBS"), "WORLDKIT_MAX_JOBS"))
    n = total
    for cap, why in caps:
        if cap < n:
            n, limit = cap, why
    if all(not f for f in fits.values()):
        g = max(gpus, key=lambda g: budget_mb(g))
        warns.append(f"needs ~{need / 1024:.1f} GB per render, more than the {budget_mb(g) / 1024:.1f} GB budget of "
                     f"a {g['name']}: out-of-memory risk even with 1 render")
    return {"renders": max(1, n), "fits": fits, "limit": limit, "warnings": warns}


# ---------------------------------------------------------------- history (measured peaks)
def history_path(out_dir):
    return os.path.join(os.path.dirname(os.path.abspath(out_dir)), "vram_history.json")


def history_key(out_dir, meta, look=False):
    res = meta.get("res") or ["?", "?"]
    return f"{os.path.basename(os.path.abspath(out_dir))}|{meta.get('quality', '?')}|{res[0]}x{res[1]}" + \
        ("|look" if look else "")


def load_history(out_dir):
    try:
        return json.load(open(history_path(out_dir)))
    except (OSError, ValueError):
        return {}


def save_history(out_dir, key, entry):
    h = load_history(out_dir)
    h[key] = dict(h.get(key, {}), **entry)
    tmp = history_path(out_dir) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(h, fh, indent=1, sort_keys=True)
    os.replace(tmp, history_path(out_dir))


def calibrate(meta, out_dir):
    """Build time (render.py): copy the measured peak of an earlier run of this shot into the new scene.json."""
    e = load_history(out_dir).get(history_key(out_dir, meta))
    if e and e.get("measured_mb"):
        meta["vram_measured_mb"] = e["measured_mb"]
        meta["vram_estimate_at_measure"] = e.get("estimate_mb")
        meta["vram_measured"] = {k: e.get(k) for k in ("source", "gpu", "when", "renders_per_card")}
    if e and e.get("oom_floor_mb"):
        meta["vram_oom_floor_mb"] = e["oom_floor_mb"]
    return meta


def _read_meta(out_dir):
    try:
        return json.load(open(os.path.join(out_dir, "scene.json")))
    except (OSError, ValueError):
        return {}


def measure(out_dir, render_t0=None, slots=None):
    """Per-render VRAM peak of the last run: per-process (gpu_apps.csv) when nvidia-smi lists processes, else the
    busiest card's rise over its baseline divided by the renders on it (skipped when shots share the GPU)."""
    apps = os.path.join(out_dir, "gpu_apps.csv")
    peak = 0
    if os.path.exists(apps):
        for line in open(apps):
            try:
                peak = max(peak, int(float(line.split(",")[1])))
            except (IndexError, ValueError):
                pass
    if peak:
        return peak, "per process"
    try:                                                    # the shot's controller: card rise / live workers
        wk = json.load(open(os.path.join(out_dir, "workers.json")))
        if wk.get("peak_mb"):
            return int(wk["peak_mb"]), "card total / live workers"
    except (OSError, ValueError):
        pass
    if os.environ.get("WORLDKIT_SHARED_GPU") == "1":
        return None, "shared GPU (several shots at once): no per-process numbers"
    log = os.path.join(out_dir, "gpu_log.csv")
    if not os.path.exists(log):
        return None, "no gpu_log.csv"
    base, top = {}, {}
    for line in open(log):
        row = [x.strip() for x in line.split(",")]
        try:
            ts = time.mktime(time.strptime(row[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
            mem, idx = float(row[2]), int(row[4]) if len(row) > 4 and row[4] else 0
        except (IndexError, ValueError):
            continue
        if render_t0 and ts < render_t0:
            base[idx] = min(base.get(idx, mem), mem)
            continue
        base.setdefault(idx, mem)
        top[idx] = max(top.get(idx, 0), mem)
    if not top:
        return None, "no samples"
    slots = slots or [0]
    per = [(top[i] - base.get(i, 0)) / max(1, slots.count(i)) for i in top if slots.count(i)]
    return (round(max(per)), "card total / renders") if per else (None, "no samples")


def record(out_dir, look=False, render_t0=None, slots=None, gpu=None):
    meta = _read_meta(out_dir)
    if not meta:
        return None
    mb, src = measure(out_dir, render_t0, slots)
    if not mb:
        return None
    entry = {"measured_mb": mb, "source": src, "estimate_mb": meta.get("vram_estimate_mb"), "gpu": gpu,
             "when": time.strftime("%Y-%m-%d %H:%M"), "renders_per_card": max(slots.count(c) for c in set(slots))
             if slots else 1}
    save_history(out_dir, history_key(out_dir, meta, look), entry)
    if not look:                                            # scene.json describes the full-size render
        meta["vram_measured_mb"], meta["vram_estimate_at_measure"] = mb, meta.get("vram_estimate_mb")
        meta["vram_measured"] = {k: entry[k] for k in ("source", "gpu", "when", "renders_per_card")}
        with open(os.path.join(out_dir, "scene.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
    return mb


# ---------------------------------------------------------------- out-of-memory scan and backoff
OOM_RE = re.compile(r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|OUT_OF_MEMORY|cuMemAlloc[^\n]*fail|"
                    r"System is out of GPU|Failed to allocate[^\n]*(device|GPU)|hipErrorOutOfMemory", re.I)
FRAME_RE = re.compile(r"\bFra:\s*(\d+)")


def oom_scan(out_dir, slots, archive=None, hw=None, look=False):
    """After a render pass: find renders that ran out of GPU memory (Cycles/CUDA/OptiX messages in logs/job_*.log),
    remove the frames they were on and every empty placeholder, archive the logs, and drop one render from the
    card that failed. Returns {"oom", "events", "frames", "cards", "slots"}."""
    meta = _read_meta(out_dir)
    pattern = meta.get("pattern") or os.path.join(out_dir, "frames", "f_####")
    fdir = os.path.dirname(pattern)
    pref, digits = os.path.basename(pattern).split("#")[0], os.path.basename(pattern).count("#") or 4
    events, frames, cards = 0, set(), []
    logs = os.path.join(out_dir, "logs")
    names = sorted(f for f in os.listdir(logs) if re.fullmatch(r"job_\d+\.log", f)) if os.path.isdir(logs) else []
    for name in names:
        k = int(re.findall(r"\d+", name)[0])
        cur, hit = None, False
        for line in open(os.path.join(logs, name), errors="replace"):
            m = FRAME_RE.search(line)
            if m:
                cur = int(m.group(1))
            if OOM_RE.search(line):
                hit = True
                events += 1
                if cur is not None:
                    frames.add(cur)
        if hit and slots and k < len(slots):
            cards.append(slots[k])
        elif hit:
            cards.append(0)
    for f in frames:                                         # a frame written during an OOM may be black
        p = os.path.join(fdir, f"{pref}{f:0{digits}d}.png")
        if os.path.exists(p):
            os.remove(p)
    if os.path.isdir(fdir):
        for f in os.listdir(fdir):
            p = os.path.join(fdir, f)
            if os.path.isfile(p) and os.path.getsize(p) == 0:
                os.remove(p)
    new = list(slots or [])
    if events and new:
        c = cards[0] if cards else new[-1]
        if c in new:
            del new[len(new) - 1 - new[::-1].index(c)]        # one fewer render on the card that failed
        else:
            new.pop()
    if events and archive and names:
        dst = os.path.join(logs, archive)
        os.makedirs(dst, exist_ok=True)
        for name in names:
            os.replace(os.path.join(logs, name), os.path.join(dst, name))
    if events:
        n_card = max(1, (slots or [0]).count(cards[0] if cards else 0))
        hw = hw or detect()
        g = next((g for g in hw["gpus"] if g["index"] == (cards[0] if cards else 0)), None)
        if g and meta:                    # n renders did not fit on this card: each needs more than VRAM / n
            save_history(out_dir, history_key(out_dir, meta, look),
                         {"oom_floor_mb": round(g["vram_mb"] / n_card) + 1,
                          "oom_when": time.strftime("%Y-%m-%d %H:%M")})
    return {"oom": bool(events), "events": events, "frames": sorted(frames), "cards": cards, "slots": new}


# ---------------------------------------------------------------- live admission (parallel shots)
class Watchdog:
    """A card whose VRAM stays above `high` (0.97) for `hold_s` (20 s) while several renders run on it is 'hot':
    no new work goes there until it cools down."""

    def __init__(self, high=None, hold_s=None):
        self.high = _env_f("WORLDKIT_WATCHDOG_PCT", 97) / 100 if high is None else high
        self.hold = _env_f("WORLDKIT_WATCHDOG_S", 20) if hold_s is None else hold_s
        self.since = {}

    def feed(self, t, card, used, total, renders):
        if renders >= 2 and total and used / total > self.high:
            self.since.setdefault(card, t)
        else:
            self.since.pop(card, None)

    def hot(self, t):
        return {c for c, t0 in self.since.items() if t - t0 >= self.hold}


def admit(need, want, hw, reserved, live, baseline, hot=(), cpu_left=None, ram_left=None, ram_render=None,
          min_renders=1):
    """Cards for up to `want` renders of a shot needing `need` MiB each, or [] if not even `min_renders` fit.
    Room on a card = VRAM - margin - max(baseline + reserved by running shots, live used now)."""
    avail = {}
    for g in hw["gpus"]:
        c = g["index"]
        if c in hot:
            continue
        used = max(baseline.get(c, 0) + reserved.get(c, 0), live.get(c, 0))
        avail[c] = g["vram_mb"] - margin_mb(g["vram_mb"]) - used
    n = want
    if cpu_left is not None:
        n = min(n, cpu_left)
    if ram_left is not None and ram_render:
        n = min(n, int(ram_left // ram_render))
    out, taken = [], {}
    for _ in range(max(0, n)):
        c = max(sorted(avail), key=lambda c: avail[c] - taken.get(c, 0) * need, default=None)
        if c is None or avail[c] - taken.get(c, 0) * need < need:
            break
        out.append(c)
        taken[c] = taken.get(c, 0) + 1
    return out if len(out) >= max(1, min_renders) else []


def lanes_max(hw, n_shots, explicit=None, cpu_bound=False):
    """Shots at once. cpu_bound (look passes, or a run whose GPU sits mostly idle): the CPU is the limit, so as
    many as the cores allow; otherwise max(2, GPUs). Memory admission still applies to every start."""
    if explicit:
        return max(1, explicit)
    if not hw["gpus"] or n_shots < 2:
        return 1
    cap = _env_i("WORLDKIT_MAX_PARALLEL_SHOTS")
    cpr = max(1.0, _env_f("WORLDKIT_CORES_PER_RENDER", 2))
    n = max(2, len(hw["gpus"]), int(hw.get("cpu_cores", 1) // cpr) if cpu_bound else 0)
    n = min(n, max(1, int(hw.get("cpu_cores", 1) // cpr)), n_shots)
    return max(1, min(n, cap) if cap else n)


def lanes_cap(n_shots):
    """The most shots the automatic (elastic) plan may run at once: every shot, unless capped."""
    cap = _env_i("WORLDKIT_MAX_PARALLEL_SHOTS")
    return max(1, min(n_shots, cap) if cap else n_shots)


# ---------------------------------------------------------------- automatic parallelism from the live load
class CpuMeter:
    """Busy fraction (0..1) of all CPUs between two samples (/proc/stat). WORLDKIT_FAKE_CPU: a file holding a busy %
    (tests). None when unknown."""

    def __init__(self):
        self.prev, self.busy = None, None

    def sample(self):
        fake = os.environ.get("WORLDKIT_FAKE_CPU")
        if fake:
            try:
                self.busy = float(open(fake).read().strip()) / 100.0
            except (OSError, ValueError):
                self.busy = None
            return self.busy
        try:
            with open("/proc/stat") as fh:
                v = [int(x) for x in fh.readline().split()[1:9]]
        except (OSError, ValueError):
            return None
        idle, total = v[3] + (v[4] if len(v) > 4 else 0), sum(v)
        if self.prev and total > self.prev[0]:
            self.busy = 1.0 - (idle - self.prev[1]) / (total - self.prev[0])
        self.prev = (total, idle)
        return self.busy


class Elastic:
    """Parallelism set by the GPU's own load, not a fixed number: one more render slot (and, when every running
    shot is full, one more shot at once) each time every card stayed under `target` % utilisation
    [WORLDKIT_GPU_TARGET_PCT=85] for `hold` s [WORLDKIT_ADAPT_S=30] while the CPU was not saturated
    [WORLDKIT_CPU_HIGH_PCT=92]; one slot less when the CPU stays saturated (renders then only fight for cores).
    Memory admission (estimates + live VRAM, RAM) still decides whether a start fits. Without utilisation readings
    it never grows."""

    def __init__(self, target=None, hold=None, cpu_high=None):
        self.target = _env_f("WORLDKIT_GPU_TARGET_PCT", 85) if target is None else target
        self.hold = _env_f("WORLDKIT_ADAPT_S", 30) if hold is None else hold
        self.cpu_high = _env_f("WORLDKIT_CPU_HIGH_PCT", 92) if cpu_high is None else cpu_high
        self.under_since = self.hot_since = None
        self.last, self.boost = None, 0

    def feed(self, t, util, cpu_busy):
        # the MEAN utilisation over the hold window decides: renders are bursty (0 % while a frame syncs on the CPU,
        # 99 % while it traces), so a per-sample rule never saw an "idle" card even at a 40 % average
        if util:
            self._hist = [(tt, u) for tt, u in getattr(self, "_hist", []) if t - tt <= self.hold] + \
                [(t, max(util.values()))]
        under = bool(util) and (sum(u for _, u in self._hist) / len(self._hist) < self.target)
        self.under_since = (self.under_since if self.under_since is not None else t) if under else None
        hot = cpu_busy is not None and cpu_busy * 100.0 >= self.cpu_high
        self.hot_since = (self.hot_since if self.hot_since is not None else t) if hot else None
        if self.last is None:
            self.last = t

    def step(self, t, can_grow=True):
        """+1 (more work fits on the GPU), -1 (the CPU is saturated) or 0, at most once per `hold` seconds."""
        if self.last is not None and t - self.last < self.hold:
            return 0
        if self.hot_since is not None and t - self.hot_since >= self.hold and self.boost > 0:
            self.boost -= 1
            self.last = t
            return -1
        if can_grow and self.hot_since is None and self.under_since is not None and t - self.under_since >= self.hold:
            self.boost += 1
            self.last = self.under_since = t
            return 1
        return 0


# ---------------------------------------------------------------- live readings (one nvidia-smi call per sample)
def _fake_smi():
    fake = os.environ.get("WORLDKIT_FAKE_SMI")
    if not fake:
        return None
    try:
        return json.load(open(fake))
    except (OSError, ValueError):
        return {}


def live_sample(hw):
    """(used MiB per card, utilisation % per card) right now, in one nvidia-smi call (or the fake file of a test)."""
    d = _fake_smi()
    if d is not None:
        return ({int(k): int(float(v)) for k, v in d.get("used", {}).items()},
                {int(k): float(v) for k, v in d.get("util", {}).items()})
    if str(hw.get("source", "")).startswith("profile"):
        return {g["index"]: g.get("used_mb", 0) for g in hw["gpus"]}, {}
    used, util = {}, {}
    for row in _smi("index,memory.used,utilization.gpu") or []:
        try:
            used[int(row[0])], util[int(row[0])] = int(float(row[1])), float(row[2])
        except (IndexError, ValueError):
            pass
    return used, util


CYCLES_MEM_RE = re.compile(r"\| Mem:([\d.]+)M, Peak:([\d.]+)M")


def log_gpu_mb(path, tail=65536):
    """GPU memory of a render from its own Blender log: Cycles prints the device memory it holds in every status line
    ('... | Time:00:09.34 | Mem:7776.52M, Peak:7788.39M | ...'); the last one is the frame in progress. Plus the CUDA
    context [WORLDKIT_CUDA_CONTEXT_MB=600], which Cycles does not count. None before the first status line."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - tail))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    m = None
    for m in CYCLES_MEM_RE.finditer(text):
        pass
    return round(float(m.group(2)) + _env_f("WORLDKIT_CUDA_CONTEXT_MB", 600)) if m else None


def oom_floor_mb(vram_mb, others_mb, n):
    """What one render of a shot needs at least, after n of its renders ran out of memory on a card where other shots
    held others_mb: more than the room left to them, shared."""
    return round((vram_mb - max(0, others_mb or 0)) / max(1, n)) + 1


def worker_mb(workers, apps, live, baseline, log_mb=None, slack_mb=512):
    """Device memory per worker pid (MiB), from the per-process numbers, checked against the cards. 2026-12-04, Vast
    container: nvidia-smi gave each of two renders 11702 MiB while the whole card used 11809: every process reads as
    the card's total. Admission then saw 11.7 GB a render (no third render in 12 GB free), and a shot alone next to
    other shots looked like it held the whole card (its out-of-memory floor became 24 GB). The numbers are taken as
    inflated when the processes add up to more than the cards use (the renders of one card, or every process
    nvidia-smi lists, other shots' included); a worker then gets the memory its own Blender log reports (`log_mb`:
    worker -> MiB or None), else the card's rise shared between the processes on it. Cards fixed that way are listed
    under "inflated"."""
    out, inflated, cards = {}, [], {}
    for w in workers:
        mb = apps.get(w["p"].pid)
        if mb:
            out[w["p"].pid] = mb
            cards.setdefault(w["card"], []).append(w)
    everywhere = bool(live) and sum(apps.values()) > sum(live.values()) + slack_mb
    for c, ws in cards.items():
        if c not in live:
            continue
        # one process counts too (2026-12-04, shot E: a lone render read 22,050 MiB for the whole run on a card
        # using 11,080; the second worker never started and the number was saved as the shot's measure)
        if not everywhere and not sum(out[w["p"].pid] for w in ws) > live[c] + slack_mb:
            continue
        procs = max(len(ws), len(apps) if len(live) == 1 else 0)
        share = round(max(0, live[c] - baseline.get(c, 0)) / procs)
        for w in ws:
            own = log_mb(w) if log_mb else None
            out[w["p"].pid] = own or share
        inflated.append(c)
    if inflated:
        out["inflated"] = inflated
    return out


def live_apps():
    """Device memory per process id (MiB) right now (nvidia-smi --query-compute-apps). Empty when the container hides
    host PIDs: callers then fall back to card totals."""
    d = _fake_smi()
    if d is not None:
        return {int(k): int(float(v)) for k, v in d.get("apps", {}).items()}
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20, env=dict(os.environ, LC_ALL="C"))
    except (OSError, subprocess.SubprocessError):
        return {}
    out = {}
    for line in r.stdout.splitlines():
        try:
            pid, mb = (x.strip() for x in line.split(",")[:2])
            out[int(pid)] = out.get(int(pid), 0) + int(float(mb))
        except ValueError:
            pass
    return out


def rss_mb(pid):
    """Resident host memory of a process (MiB), 0 if unknown."""
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _ts(t=None):
    t = time.time() if t is None else t
    return time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1000):03d}"


def telemetry_rows(cpu_busy=None):
    """gpu_log.csv lines of one sample, one per card: timestamp, GPU util %, VRAM used MiB, power W, card,
    CPU busy %, RAM used MiB, RAM available MiB. Numbers always with dots (C locale), whatever the machine's locale."""
    tot, avail = _meminfo()
    cpu = "" if cpu_busy is None else f"{100.0 * cpu_busy:.1f}"
    d = _fake_smi()
    if d is not None:
        ts, used, util = _ts(), d.get("used", {}), d.get("util", {})
        rows = [[ts, f"{float(util.get(k, 0)):.0f}", f"{float(used.get(k, 0)):.0f}", "0.00", str(k)]
                for k in sorted(set(used) | set(util), key=int)]
    else:
        rows = _smi("timestamp,utilization.gpu,memory.used,power.draw,index") or []
    return [", ".join([*(x.strip() for x in r[:5]), cpu, str(tot - avail), str(avail)]) for r in rows]


def telemetry_loop(path, interval=None):
    """render_scene.sh's sampler: telemetry_rows() every `interval` s (WORLDKIT_TELEMETRY_S=2) until killed."""
    interval = _env_f("WORLDKIT_TELEMETRY_S", 2) if interval is None else interval
    meter = CpuMeter()
    meter.sample()
    while True:
        time.sleep(interval)
        rows = telemetry_rows(meter.sample())
        if rows:
            with open(path, "a") as fh:
                fh.write("\n".join(rows) + "\n")


def run_util_summary(rows):
    """{"minutes", "mean", "busy_share" (samples >= 50 %), "idle_share" (< 5 %)} of a whole run's telemetry rows
    (read_gpu_log), averaged over cards; None without rows."""
    if not rows:
        return None
    t = [r["t"] for r in rows]
    u = [r["util"] for r in rows]
    return {"minutes": (max(t) - min(t)) / 60.0, "mean": sum(u) / len(u),
            "busy_share": sum(x >= 50 for x in u) / len(u), "idle_share": sum(x < 5 for x in u) / len(u)}


def run_util_lines(rows, results=None, target=None):
    """JOB_REPORT lines: the GPU's load over the whole run against WORLDKIT_GPU_TARGET (70 %), and why it is low."""
    s = run_util_summary(rows)
    if s is None:
        return []
    target = _env_f("WORLDKIT_GPU_TARGET", 70.0) if target is None else target
    ok = s["mean"] >= target
    L = ["", "## GPU over the run", "",
         f"- {s['minutes']:.0f} min sampled: mean {s['mean']:.0f} % (target {target:.0f} %), busy (>= 50 %) "
         f"{100 * s['busy_share']:.0f} % of the time, idle (< 5 %) {100 * s['idle_share']:.0f} % of the time"
         + (" — **on target**" if ok else " — **under target**")]
    if not ok and s["idle_share"] > 0.3:
        L.append("- the GPU mostly waited: build the scenes on a CPU machine first (`job.py --build-only` on the "
                 "Studio) so this run only renders, and see each shot's REPORT.md per-frame phases (CPU sync vs GPU)")
    return L


def read_gpu_log(path, t0=None, t1=None):
    """Rows of gpu_log.csv as dicts (t, util, mem, card, cpu, ram_used), optionally only inside [t0, t1]."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        row = [x.strip() for x in line.split(",")]
        try:
            t = time.mktime(time.strptime(row[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
            r = {"t": t, "util": float(row[1]), "mem": float(row[2]),
                 "card": int(row[4]) if len(row) > 4 and row[4] else 0}
        except (IndexError, ValueError):
            continue
        r["cpu"] = float(row[5]) if len(row) > 5 and row[5] else None
        r["ram_used"] = float(row[6]) if len(row) > 6 and row[6] else None
        if (t0 is None or t >= int(t0)) and (t1 is None or t <= t1 + 1):
            out.append(r)
    return out


# ---------------------------------------------------------------- frame queue: render workers claim single frames
# OUT/queue/ (one per shot):
#   frames.json      the frames of this run and the output pattern (written once by the controller)
#   claim_<frame>    created with O_CREAT|O_EXCL by the worker that renders it ({pid, host, worker, t}); removed when
#                    the frame is saved. A claim whose process is dead (same host) or older than
#                    WORLDKIT_CLAIM_TIMEOUT_S (another host) is stale: the next worker takes it over (re-queued).
#   levels.json      the controller's out-of-memory fallbacks: {"base": L, "frames": {f: L}, "failed": [f...]}
#   w<k>.json        worker k's state (loading / rendering / exit / oom / failed), frames done
#   stop_w<k>        the controller asks worker k to exit after its current frame
#   frames.jsonl     one line per saved frame: worker, card, level, seconds per phase
#   control.json     job.py's target for this shot (workers, card for the next one)
#   status.json      the controller's state for job.py (workers, VRAM measured, frames left)
# A frame is done when its output file exists and is not empty: frames already on disk are never rendered again.
DEGRADE = {1: "texture limit 2048", 2: "texture limit 1024", 3: "texture limit 1024 + 1/4 samples"}
MAX_LEVEL = max(DEGRADE)
WK_RE = re.compile(r"^WKFRAME (start|done|oom|failed) (-?\d+)")
STAT_RE = re.compile(r"Fra:\s*(-?\d+)\b.*?\|\s*Time:\s*([\d:.]+)\s*\|(.*)$")


def frame_path(pattern, f):
    """Blender's output path for frame f: the run of # replaced by the zero-padded number (4 digits appended when
    the pattern has none), plus .png."""
    m = list(re.finditer(r"#+", pattern))
    if not m:
        return f"{pattern}{f:04d}.png"
    a = m[-1]
    return f"{pattern[:a.start()]}{f:0{a.end() - a.start()}d}{pattern[a.end():]}.png"


def frame_list(meta, fs, fe, every=1):
    step = int(every) if int(every) > 1 else (meta.get("frame_step", 1) or 1)
    return list(range(int(fs), int(fe) + 1, step))


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError):
        return True
    try:                                                  # an exited child not yet reaped is a zombie: dead
        return open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


class FrameQueue:
    def __init__(self, out):
        self.out = os.path.abspath(out)
        self.dir = os.path.join(self.out, "queue")
        d = json.load(open(os.path.join(self.dir, "frames.json")))
        self.frames, self.pattern = [int(f) for f in d["frames"]], d["pattern"]
        self.host = socket.gethostname()
        self.timeout = _env_f("WORLDKIT_CLAIM_TIMEOUT_S", 7200)
        self._lv, self._lv_m = {"base": 0, "frames": {}, "failed": []}, None

    @staticmethod
    def setup(out, frames, pattern):
        """A new run of the shot: the frame list; empty placeholders and stale claims removed (a re-run resumes),
        last run's fallbacks, stop requests and states cleared. Claims of live workers stay."""
        qd = os.path.join(os.path.abspath(out), "queue")
        os.makedirs(qd, exist_ok=True)
        os.makedirs(os.path.dirname(frame_path(pattern, 0)), exist_ok=True)
        with open(os.path.join(qd, "frames.json.tmp"), "w") as fh:
            json.dump({"frames": list(frames), "pattern": pattern}, fh)
        os.replace(os.path.join(qd, "frames.json.tmp"), os.path.join(qd, "frames.json"))
        q = FrameQueue(out)
        for f in q.frames:
            p = q.path(f)
            try:
                if os.path.getsize(p) == 0:
                    os.remove(p)
            except OSError:
                pass
        for name in os.listdir(qd):
            p = os.path.join(qd, name)
            if name.startswith("claim_") and not name.endswith(".steal"):
                if q._stale(p):
                    q._unlink(p)
            elif name.startswith(("stop_w", "claim_")) or name in ("levels.json", "control.json", "status.json",
                                                                    "frames.jsonl") or re.fullmatch(r"w\d+\.json", name):
                q._unlink(p)
        return q

    @staticmethod
    def _unlink(p):
        try:
            os.remove(p)
        except OSError:
            pass

    def path(self, f):
        return frame_path(self.pattern, f)

    def is_done(self, f):
        try:
            return os.path.getsize(self.path(f)) > 0
        except OSError:
            return False

    def _claim_path(self, f):
        return os.path.join(self.dir, f"claim_{f}")

    def levels(self):
        p = os.path.join(self.dir, "levels.json")
        try:
            m = os.path.getmtime(p)
            if m != self._lv_m:
                d = json.load(open(p))
                self._lv = {"base": int(d.get("base", 0)), "frames": {int(k): int(v) for k, v in
                                                                         d.get("frames", {}).items()},
                            "failed": [int(x) for x in d.get("failed", [])]}
                self._lv_m = m
        except (OSError, ValueError):
            pass
        return self._lv

    def set_levels(self, lv):
        p = os.path.join(self.dir, "levels.json")
        with open(p + ".tmp", "w") as fh:
            json.dump({"base": lv["base"], "frames": {str(k): v for k, v in lv["frames"].items()},
                       "failed": sorted(lv["failed"])}, fh)
        os.replace(p + ".tmp", p)
        self._lv, self._lv_m = lv, None

    def level_of(self, f, lv=None):
        lv = lv or self.levels()
        return max(lv["base"], lv["frames"].get(f, 0))

    def _create(self, c, worker):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            json.dump({"pid": os.getpid(), "host": self.host, "worker": worker, "t": time.time()}, fh)
        return True

    def claim_info(self, c):
        try:
            return json.load(open(c))
        except (OSError, ValueError):
            return None

    def _stale(self, c):
        info = self.claim_info(c)
        try:
            age = time.time() - os.path.getmtime(c)
        except OSError:
            return False                                  # gone: nothing to take over
        if not info:
            return age > 60                               # being written, or a crash in the middle of writing it
        if info.get("host") == self.host:
            return not _alive(info.get("pid"))
        return age > self.timeout

    def _steal(self, c, worker):
        lk = c + ".steal"                                 # one stealer at a time: never two owners of a frame
        try:
            os.close(os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lk) > 60:
                    self._unlink(lk)
            except OSError:
                pass
            return False
        try:
            if not self._stale(c):
                return False
            self._unlink(c)
            return self._create(c, worker)
        finally:
            self._unlink(lk)

    def claim(self, worker, level=0):
        """The next frame for this worker (its fallback level only), claimed atomically, or None when none is left."""
        lv = self.levels()
        failed = set(lv["failed"])
        for f in self.frames:
            if f in failed or self.level_of(f, lv) != level or self.is_done(f):
                continue
            c = self._claim_path(f)
            if not self._create(c, worker) and not self._steal(c, worker):
                continue
            if self.is_done(f):                           # saved by another worker between the check and the claim
                self._unlink(c)
                continue
            return f
        return None

    def release(self, f):
        self._unlink(self._claim_path(f))

    def drop(self, f):
        """A frame that went wrong (out of memory: it may be black): its output removed, its claim released."""
        self._unlink(self.path(f))
        self.release(f)

    def done(self, f, rec=None):
        if rec is not None:
            with open(os.path.join(self.dir, "frames.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        self.release(f)

    def claims(self):
        out = {}
        for name in os.listdir(self.dir):
            if name.startswith("claim_") and not name.endswith(".steal"):
                try:
                    out[int(name[6:])] = self.claim_info(os.path.join(self.dir, name)) or {}
                except ValueError:
                    pass
        return out

    def counts(self, level=None):
        """done / claimed / unclaimed / failed frames (unclaimed: of that fallback level only, when given)."""
        lv, cl = self.levels(), self.claims()
        failed = set(lv["failed"])
        n = {"done": 0, "claimed": 0, "unclaimed": 0, "failed": 0, "by_level": {}}
        for f in self.frames:
            if self.is_done(f):
                n["done"] += 1
            elif f in failed:
                n["failed"] += 1
            elif f in cl:
                n["claimed"] += 1
            else:
                L = self.level_of(f, lv)
                n["by_level"][L] = n["by_level"].get(L, 0) + 1
                if level is None or L == level:
                    n["unclaimed"] += 1
        return n

    def state(self, k, **kv):
        p = os.path.join(self.dir, f"w{k}.json")
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            d = {}
        d.update(kv, t=time.time())
        with open(p + ".tmp", "w") as fh:
            json.dump(d, fh)
        os.replace(p + ".tmp", p)

    def read_state(self, k):
        try:
            return json.load(open(os.path.join(self.dir, f"w{k}.json")))
        except (OSError, ValueError):
            return {}

    def ask_stop(self, k):
        open(os.path.join(self.dir, f"stop_w{k}"), "w").close()

    def should_stop(self, k):
        return os.path.exists(os.path.join(self.dir, f"stop_w{k}"))

    def records(self):
        out = []
        p = os.path.join(self.dir, "frames.jsonl")
        if os.path.exists(p):
            for line in open(p):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out


def _secs(s):
    v = 0.0
    for part in s.split(":"):
        v = v * 60 + float(part)
    return v


BVH_RE = re.compile(r"Updating Geometry BVH .* \d+/(\d+)")


def frame_phases(text, frame):
    """Scene sync and path tracing of one frame from Blender's status lines ('Fra:N ... | Time:MM:SS.ss | ... |
    status', Time counted from the start of the frame's render): sync = until the first sample, trace = first sample
    to 'Finished' (path tracing + denoiser), engine = until 'Finished'."""
    first = fin = None
    bvh = 0
    for line in text.splitlines():
        m = STAT_RE.search(line)
        if not m or int(m.group(1)) != frame:
            continue
        st, t = m.group(3).split("|")[-1].strip(), _secs(m.group(2))
        g = BVH_RE.search(m.group(3))
        if g:                                              # 'Updating Geometry BVH <name> i/N': N rebuilt this frame
            bvh = max(bvh, int(g.group(1)))
        if first is None and re.match(r"(Sample|Rendered|Path Tracing|Rendering)\b", st):
            first = t
        if st.startswith("Finished"):
            fin = t
    out = {}
    if first is not None:
        out["sync_s"] = round(first, 3)
        if fin is not None:
            out["trace_s"] = round(max(0.0, fin - first), 3)
    if fin is not None:
        out["engine_s"] = round(fin, 3)
    if bvh:
        out["bvh_n"] = bvh
    return out


def _flush_c():
    """Flush C stdio (Blender's own messages) so the log on disk is complete before it is scanned."""
    try:
        import ctypes
        ctypes.CDLL(None).fflush(None)
    except Exception:
        pass


def _read_from(path, pos):
    if not path:
        return "", pos
    try:
        with open(path, errors="replace") as fh:
            fh.seek(pos)
            text = fh.read()
            return text, fh.tell()
    except OSError:
        return "", pos


def worker_loop(out, k, render, log=None, level=0):
    """One render worker (a Blender process, worldkit/render.py worker): claim a frame, render it, record its timing,
    until no frame of its fallback level is left or the controller asks it to stop. render(f) renders and saves
    frame f and returns handler timestamps {"pre", "post", "write"} (render_pre / render_post / render_write).
    Out of GPU memory (Cycles/CUDA/OptiX messages in its own log): the frame is removed and re-queued, exit 75."""
    q = FrameQueue(out)
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    q.state(k, state="loading", pid=os.getpid(), level=level, frames_done=0, card=card, t_start=time.time())
    _flush_c()
    _, pos = _read_from(log, 0)
    n = 0
    while True:
        if q.should_stop(k):
            print(f"WKFRAME stop {k}", flush=True)
            break
        f = q.claim(k, level)
        if f is None:
            break
        q.state(k, state="loading" if n == 0 else "rendering", frame=f)
        print(f"WKFRAME start {f} worker {k} level {level}", flush=True)
        t0 = time.time()
        err = None
        try:
            marks = render(f) or {}
        except Exception as e:                            # bpy.ops raises when the render reports an error
            marks, err = {}, e
            print(f"render error on frame {f}: {type(e).__name__}: {e}", flush=True)
        t1 = time.time()
        sys.stdout.flush()
        _flush_c()
        text, pos = _read_from(log, pos)
        if OOM_RE.search(text) or (err is not None and OOM_RE.search(str(err))):
            q.drop(f)
            print(f"WKFRAME oom {f}", flush=True)
            q.state(k, state="oom", frame=f)
            return OOM_EXIT
        if err is not None or not q.is_done(f):
            q.drop(f)                                     # nothing (or a broken frame) saved: re-queued
            print(f"WKFRAME failed {f}", flush=True)
            q.state(k, state="failed", frame=f)
            return 1
        rec = {"frame": f, "worker": k, "card": card, "level": level, "t0": round(t0, 3),
               "total_s": round(t1 - t0, 3), "first": n == 0, **frame_phases(text, f)}
        pre, post, wr = marks.get("pre"), marks.get("post"), marks.get("write")
        if pre:
            rec["prep_s"] = round(pre - t0, 3)
        if pre and post:
            rec["render_s"] = round(post - pre, 3)          # engine: sync + path tracing + denoise + compositor
            if "engine_s" in rec:
                rec["comp_s"] = round(max(0.0, post - pre - rec["engine_s"]), 3)
        if post and wr:
            rec["save_s"] = round(wr - post, 3)
        rec.update(marks.get("extra") or {})                # e.g. the noise ladder: speckle, noise_rung
        q.done(f, rec)
        n += 1
        print(f"WKFRAME done {f} {t1 - t0:.2f}s", flush=True)
        q.state(k, state="rendering", frame=None, frames_done=n, **({"first_done": time.time()} if n == 1 else {}))
    q.state(k, state="exit", frame=None, frames_done=n)
    return 0


def log_frames(path):
    """(frames a worker was on when it stopped without saving them, out-of-memory messages) from its log: the WKFRAME
    markers, else Blender's 'Fra:' lines."""
    started, ended, cur, oom, oom_frames = [], set(), None, 0, set()
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return [], 0, []
    for line in lines:
        m = WK_RE.match(line)
        if m:
            f = int(m.group(2))
            if m.group(1) == "start":
                started.append(f)
                cur = f
            else:
                ended.add(f)
                if m.group(1) == "oom":
                    oom_frames.add(f)
            continue
        m = FRAME_RE.search(line)
        if m and not started:
            cur = int(m.group(1))
        if OOM_RE.search(line):
            oom += 1
            if cur is not None:
                oom_frames.add(cur)
    open_frames = [f for f in started if f not in ended]
    return open_frames, oom, sorted(oom_frames | (set(open_frames) if oom else set()))


# ---------------------------------------------------------------- workers per shot from the live load
class Governor:
    """Adds or removes render workers of running shots from live measurements, at frame granularity (a worker joins
    a running shot and claims its next free frame; a worker asked to stop exits after its current frame).

    add one worker (to the shot with the most frames left per worker) when, over the last `hold` s
    [WORLDKIT_WORKER_HOLD_S=15] since the last change and the last scene load:
      - every candidate card's mean GPU utilisation < `target` % [WORLDKIT_GPU_TARGET_PCT=85],
      - CPU busy mean < `cpu_high` % [WORLDKIT_CPU_HIGH_PCT=92] and still under it with one more worker
        (busy x (n+1)/n),
      - live free VRAM on the card >= the shot's measured peak per worker + its transient spike (peak - steady),
        or the plan's need before anything is measured; loading workers keep the rest of their peak reserved,
      - free RAM - [WORLDKIT_RAM_RESERVE_GB=4] >= RAM per worker (measured RSS, else the build's estimate),
      - no worker is loading its scene (scene-load peaks never stack), the shot is not still ramping up,
        it has >= [WORLDKIT_MIN_FRAMES_PER_WORKER=2] unclaimed frames, and caps allow (out-of-memory cap per card,
        [WORLDKIT_MAX_JOBS] per shot, [WORLDKIT_MAX_WORKERS_PER_GPU=8] per card);
    stop one worker (after its frame) when a card's VRAM is above VRAM - margin/2 (tight), or when the CPU stayed
    saturated over the window (then no growth back above that count for [WORLDKIT_WORKER_COOLDOWN_S=4 x hold]).
    At most one change per [WORLDKIT_WORKER_GAP_S=5] s. Without utilisation readings it never adds."""

    def __init__(self, target=None, hold=None, cpu_high=None, gap=None, cooldown=None):
        self.target = _env_f("WORLDKIT_GPU_TARGET_PCT", 85) if target is None else target
        self.hold = _env_f("WORLDKIT_WORKER_HOLD_S", 15) if hold is None else hold
        self.cpu_high = _env_f("WORLDKIT_CPU_HIGH_PCT", 92) if cpu_high is None else cpu_high
        self.gap = _env_f("WORLDKIT_WORKER_GAP_S", 5) if gap is None else gap
        self.cooldown = _env_f("WORLDKIT_WORKER_COOLDOWN_S", 4 * self.hold) if cooldown is None else cooldown
        self.samples, self.last, self.t_first = [], -1e18, None
        self.ceiling, self.ceiling_until = None, 0
        self.why = ""

    def feed(self, t, util, cpu_busy):
        if self.t_first is None:
            self.t_first = t
        self.samples.append((t, dict(util or {}), cpu_busy))
        keep = t - 3 * max(self.hold, 1)
        while self.samples and self.samples[0][0] < keep:
            self.samples.pop(0)

    def window(self, t, since):
        """(mean util per card, mean CPU busy 0..1 or None, full) over [max(t - hold, since), t]."""
        a = max(t - self.hold, since)
        win = [s for s in self.samples if s[0] >= a]
        full = self.t_first is not None and t - max(since, self.t_first) >= self.hold and bool(win)
        util = {}
        for _, u, _ in win:
            for c, v in u.items():
                util.setdefault(c, []).append(v)
        cpus = [c for _, _, c in win if c is not None]
        return ({c: sum(v) / len(v) for c, v in util.items()}, (sum(cpus) / len(cpus)) if cpus else None, full)

    @staticmethod
    def _active(s):
        return [w for w in s["workers"] if w.get("state") != "stopping"]

    def decide(self, t, shots, hw, live, ram_free=None):
        """{"action": "add"|"stop", "shot", "card", "why"} or None. shots: status dicts of the running shots
        (ShotRunner.status())."""
        if t - self.last < self.gap or not hw["gpus"]:
            return None
        live = live or {}
        auto = [s for s in shots if not s.get("fixed")]
        # 1. VRAM tight: one worker less on that card (the shot with the most workers there keeps at least one)
        for g in hw["gpus"]:
            c = g["index"]
            thr = g["vram_mb"] - margin_mb(g["vram_mb"]) / 2
            if live.get(c, 0) > thr:
                if any(w.get("state") == "stopping" and w["card"] == c for s in shots for w in s["workers"]):
                    continue      # a worker there already ends after its frame: its memory is not freed yet.
                    #               2026-12-04, shot G: 3 renders filled 24 GB, the 1st stop was followed by a 2nd
                    #               6 s later (the 1st still held its memory), and G went on with 1 render of 3
                cand = [s for s in auto if len(self._active(s)) > 1 and any(w["card"] == c for w in self._active(s))]
                if cand:
                    s = max(cand, key=lambda s: sum(1 for w in self._active(s) if w["card"] == c))
                    self.last = t
                    return {"action": "stop", "shot": s["id"], "card": c,
                            "why": f"VRAM tight on card {c}: {live.get(c, 0)} MiB > {thr:.0f}"}
        since = max([self.last] + [s.get("settled_t") or 0 for s in shots])
        util, cpu, full = self.window(t, since)
        n_all = sum(len(self._active(s)) for s in shots)
        # 2. CPU saturated over the window: one worker less (the shot that needs it least)
        if full and cpu is not None and 100 * cpu >= self.cpu_high:
            cand = [s for s in auto if len(self._active(s)) > 1]
            if cand:
                s = min(cand, key=lambda s: s.get("unclaimed", 0) / max(1, len(self._active(s))))
                self.last = t
                self.ceiling, self.ceiling_until = n_all - 1, t + self.cooldown
                return {"action": "stop", "shot": s["id"], "card": self._active(s)[-1]["card"],
                        "why": f"CPU {100 * cpu:.0f} % >= {self.cpu_high:.0f} % for {self.hold:g} s"}
            self.why = "CPU saturated"
            return None
        # 3. add
        if not full or not util:
            self.why = "waiting for a full window of readings" if util or not full else "no GPU utilisation readings"
            return None
        if any(w.get("state") in ("loading", "starting") for s in shots for w in s["workers"]):
            self.why = "a worker is loading its scene"
            return None
        if self.ceiling is not None and t < self.ceiling_until and n_all >= self.ceiling:
            self.why = f"CPU ceiling {self.ceiling} worker(s) until the cool-down ends"
            return None
        if cpu is not None and n_all and (100 * cpu >= self.cpu_high or 100 * cpu * (n_all + 1) / n_all > self.cpu_high):
            self.why = f"CPU {100 * cpu:.0f} %: one more worker would saturate it"
            return None
        min_frames = max(1, int(_env_f("WORLDKIT_MIN_FRAMES_PER_WORKER", 2)))
        per_gpu = int(_env_f("WORLDKIT_MAX_WORKERS_PER_GPU", 8))
        mx = _env_i("WORLDKIT_MAX_JOBS")
        on_card = {}
        for s in shots:
            for w in self._active(s):
                on_card[w["card"]] = on_card.get(w["card"], 0) + 1
        cand = [s for s in auto if s.get("unclaimed", 0) >= min_frames and not s.get("ramping")
                and (not mx or len(self._active(s)) < mx)]
        cand.sort(key=lambda s: -s.get("unclaimed", 0) / max(1, len(self._active(s))))
        self.why = "no shot has frames enough left" if not cand else ""
        for s in cand:
            peak = s.get("peak_mb") or s.get("need_mb")
            if not peak:
                self.why = f"shot {s['id']}: memory per worker unknown"
                continue
            steady = s.get("steady_mb") or peak
            req = peak + max(0, peak - steady)
            if ram_free is not None and s.get("ram_mb") and \
                    ram_free - _env_f("WORLDKIT_RAM_RESERVE_GB", 4) * MIB_PER_GB < s["ram_mb"]:
                self.why = f"RAM: {ram_free} MiB free, {s['ram_mb']} MiB per worker"
                continue
            rooms = []
            for g in hw["gpus"]:
                c = g["index"]
                if util.get(c) is None or util[c] >= self.target:
                    self.why = f"GPU {util.get(c, 0):.0f} % >= {self.target:.0f} %"
                    continue
                cap = (s.get("cap") or {}).get(str(c), (s.get("cap") or {}).get(c))
                mine = sum(1 for w in self._active(s) if w["card"] == c)
                if (cap is not None and mine >= cap) or on_card.get(c, 0) >= per_gpu:
                    self.why = f"card {c}: worker cap"
                    continue
                room = g["vram_mb"] - margin_mb(g["vram_mb"]) - live.get(c, 0)
                if room < req:
                    self.why = f"card {c}: {room:.0f} MiB free < {req:.0f} needed"
                    continue
                rooms.append((room, c))
            if rooms:
                room, c = max(rooms)
                self.last = t
                return {"action": "add", "shot": s["id"], "card": c,
                        "why": f"GPU {util[c]:.0f} % < {self.target:.0f} %, CPU "
                               f"{'?' if cpu is None else f'{100 * cpu:.0f}'} %, {room / 1024:.1f} GB free >= "
                               f"{req / 1024:.1f} GB ({'measured' if s.get('peak_mb') else 'estimated'} per worker)"}
        return None


class ShotRunner:
    """The render step of one shot (render_scene.sh -> gpuplan.py --render): starts Blender workers on the frame
    queue, keeps the number of workers where the governor (standalone) or job.py (WORLDKIT_WORKER_CONTROL=1) puts
    it, measures VRAM per worker, and never lets the shot stop on a GPU problem:

      out of memory (a worker's log): its frame is removed and re-queued, the card gets one worker less (cap), the
        per-worker need is raised to the observed peak; down to one worker. One worker still out of memory: that
        frame is retried by a fresh worker with a lighter fallback (DEGRADE levels 1..3: Simplify texture limit
        2048, 1024, then 1/4 samples), recorded as degraded; two frames failing at a level move the rest of the
        shot to the next level. Still out of memory at the last level: the frame is marked failed, the shot goes on.
      crash: its claim is re-queued, a new worker starts (WORLDKIT_WORKER_RETRIES=3 crashes per shot). Until a worker
        finishes a frame again, the shot is suspect: one replacement at a time, no growth (a scene that keeps
        crashing never spends its retries on parallel starts).
      hang: no log output and no frame for WORLDKIT_HANG_S (900) s -> killed, its frame re-queued (counts as a crash).
    Exit 0 (every frame done), 75 (frames failed out of GPU memory), 1 (frames missing after crashes)."""

    def __init__(self, out, frames, blender, jobs="auto", start=1, slots=None, look=False, scale=None, hw=None,
                 external=None, shot_id=None):
        self.out = os.path.abspath(out)
        self.hw = hw or detect(self.out)
        self.meta = _read_meta(self.out)
        self.fixed = str(jobs).isdigit()
        self.target = int(jobs) if self.fixed else max(1, int(start or 1))
        self.start_n = self.target
        self.slots = list(slots or [])
        self.blender, self.look, self.scale = blender, look, scale
        self.external = (os.environ.get("WORLDKIT_WORKER_CONTROL") == "1") if external is None else external
        self.id = shot_id or os.path.basename(self.out)
        self.q = FrameQueue.setup(self.out, frames, self.meta.get("pattern") or os.path.join(self.out, "frames",
                                                                                              "f_####"))
        info = shot_info(self.id, None, self.out, look)
        self.need, self.need_src, self.ram_est = info["need_mb"], info["source"], info["ram_mb"]
        self.gpus = {g["index"]: g for g in self.hw["gpus"]}
        self.pin = len(self.gpus) > 1 and os.environ.get("WORLDKIT_PIN_GPUS", "1") != "0"
        self.cap = {}                                   # card -> workers allowed after out-of-memory events
        self.workers, self.done_workers = [], []
        self.k = 0
        self.t0 = time.time()
        self.events, self.oom_lines = [], []
        self.crashes = self.hangs = 0
        self.suspect = False                            # a crash/hang since the last frame finished
        self.retries = int(_env_f("WORLDKIT_WORKER_RETRIES", 3))
        self.hang_s = _env_f("WORLDKIT_HANG_S", 900)
        self.stagger = _env_f("WORLDKIT_STAGGER_S", 10)
        self.tick = _env_f("WORLDKIT_CTRL_TICK_S", 1)
        self.smi_every = _env_f("WORLDKIT_SMI_S", 2)
        self.gov = Governor()
        self.cpu = CpuMeter()
        self.cpu.sample()
        self.live, self.util, self.apps = {}, {}, {}
        self.inflated = set()                           # cards whose per-process numbers are the card's total
        self.baseline = live_sample(self.hw)[0] if self.gpus else {}
        self.peak_card = 0
        self.single_oom = {}                            # level -> frames out of memory with one worker
        self.degraded, self.failed = {}, []
        self.max_running = 0
        self.last_spawn = 0
        self.settled_t = 0
        self.ctrl_m = None
        self.shared_oom = False
        self.next_card = None
        self.stop_card = None
        os.makedirs(os.path.join(self.out, "logs"), exist_ok=True)
        for f in os.listdir(os.path.join(self.out, "logs")):   # last run's worker logs (the report reads this run's)
            if re.fullmatch(r"job_\d+\.log", f):
                os.remove(os.path.join(self.out, "logs", f))
        self.apps_csv = open(os.path.join(self.out, "gpu_apps.csv"), "a")

    # ------------------------------------------------------------ bookkeeping
    def event(self, text, show=True):
        n = len(self.active())
        self.events.append({"t": round(time.time() - self.t0, 1), "event": text, "workers": n})
        if show:
            print(f"[workers +{time.time() - self.t0:.0f}s] {text} ({n} running)", flush=True)

    def active(self):
        return [w for w in self.workers if not w["stopping"]]

    def lv(self):
        return self.q.levels()

    def on_card(self, c, level=None):
        return [w for w in self.active() if w["card"] == c and (level is None or w["level"] == level)]

    def card_cap(self, c):
        return self.cap.get(c, 10 ** 6)

    def total_cap(self):
        if not self.gpus:
            return 10 ** 6
        return sum(min(self.card_cap(c), 10 ** 6) for c in self.gpus)

    # ------------------------------------------------------------ workers
    def spawn(self, card, level, why):
        k = self.k
        self.k += 1
        log = os.path.join(self.out, "logs", f"job_{k}.log")
        cmd = [self.blender, "-b", "-y", os.path.join(self.out, "scene.blend"), "--python-exit-code", "1",
               "--python", os.path.join(REPO, "worldkit", "render.py"), "--", "worker", "--id", str(k),
               "--log", log, "--level", str(level)]
        if self.scale:
            cmd += ["--scale", str(self.scale)]
        if self.look:
            cmd += ["--look"]
        env = dict(os.environ)
        if self.pin and card is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(card)
        fh = open(log, "w")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        w = {"k": k, "card": card, "level": level, "p": p, "fh": fh, "log": log, "t": time.time(),
             "stopping": False, "first_done": None, "progress": time.time(), "log_size": 0, "frames_done": 0,
             "cur": None, "peak": 0, "steady": [], "rss": 0, "killed": False}
        self.workers.append(w)
        self.last_spawn = time.time()
        self.max_running = max(self.max_running, len(self.active()))
        self.event(f"start worker {k} on card {card}" + (f" at fallback {level} ({DEGRADE[level]})" if level else "")
                   + f": {why}")
        return w

    def stop_one(self, card=None, why=""):
        cand = [w for w in self.active() if card is None or w["card"] == card] or self.active()
        if len(self.active()) <= 1 or not cand:
            return False
        w = cand[-1]
        w["stopping"] = True
        self.q.ask_stop(w["k"])
        self.event(f"stop worker {w['k']} after its frame: {why}")
        return True

    def _held_claims(self, w):
        pid = w["p"].pid
        return [f for f, info in self.q.claims().items() if info.get("pid") == pid]

    def reap(self):
        for w in list(self.workers):
            rc = w["p"].poll()
            if rc is None:
                continue
            self.workers.remove(w)
            w["fh"].close()
            w["rc"] = rc
            self.done_workers.append(w)
            open_frames, n_oom, oom_frames = log_frames(w["log"])
            if rc == OOM_EXIT or n_oom:
                self.on_oom(w, oom_frames or open_frames)
            elif rc != 0:
                held = self._held_claims(w)
                for f in held:
                    self.q.drop(f)                       # half-written output removed, claim re-queued
                if w["killed"]:
                    self.hangs += 1
                else:
                    self.crashes += 1
                self.suspect = True
                self.event(f"worker {w['k']} {'killed (no progress)' if w['killed'] else f'failed (exit {rc})'}; "
                           f"frame(s) {held or open_frames or '-'} re-queued (see {os.path.relpath(w['log'], self.out)})")
            else:
                self.event(f"worker {w['k']} finished ({w['frames_done']} frame(s))", show=False)
            for f in self._held_claims(w):
                self.q.release(f)

    def on_oom(self, w, frames):
        c, L = w["card"], w["level"]
        n = len(self.on_card(c, None)) + 1                 # the renders that were on this card, this one included
        for f in self._held_claims(w):                     # still its own (it died before re-queueing): a black
            self.q.drop(f)                                 # frame may be on disk. Never touch a frame another
                                                           # worker has claimed or finished since.
        if w["peak"] and (not self.need or w["peak"] > self.need):
            self.need, self.need_src = w["peak"], "observed peak at an out-of-memory"
        arch = os.path.join(self.out, "logs", "oom")
        os.makedirs(arch, exist_ok=True)
        try:
            os.replace(w["log"], os.path.join(arch, os.path.basename(w["log"])))
        except OSError:
            pass
        fr = " ".join(map(str, frames)) or "?"
        others = 0
        if os.environ.get("WORLDKIT_SHARED_GPU") == "1" and self.gpus:
            used = live_sample(self.hw)[0].get(c, 0)            # what other shots hold on this card right now
            others = used - sum(w2["cur"] or 0 for w2 in self.on_card(c))
        g = self.gpus.get(c)
        if g and self.meta:
            # n renders of this shot did not fit in what the card had left for them: each needs more than (VRAM -
            # the other shots' memory) / n. 2026-12-04: F ran out with 1 render next to C and G, and a floor of
            # VRAM / 1 (24 GB) then ran it alone, one render on a card it used a third of
            save_history(self.out, history_key(self.out, self.meta, self.look),
                         {"oom_floor_mb": oom_floor_mb(g["vram_mb"], others, n),
                          "oom_when": time.strftime("%Y-%m-%d %H:%M")})
        if n == 1 and others > 1024:
            self.shared_oom = True
            for w2 in self.active():                         # every worker ends after its current frame
                w2["stopping"] = True
                self.q.ask_stop(w2["k"])
            line = (f"out of GPU memory with 1 render next to other shots ({others} MiB of theirs on card {c}; "
                    f"frames {fr} re-queued): this shot ends here, job.py runs it again with fewer shots at once")
        elif n > 1:
            self.cap[c] = n - 1
            line = (f"out of GPU memory with {n} render(s) on card {c} (frames {fr} re-queued) → {n - 1} render(s), "
                    f"need per render raised to {self.need or '?'} MiB")
        else:
            self.cap[c] = 1
            lv = self.lv()
            lv = {"base": lv["base"], "frames": dict(lv["frames"]), "failed": list(lv["failed"])}
            parts = []
            for f in frames or []:
                if L >= MAX_LEVEL:
                    lv["failed"].append(f)
                    parts.append(f"frame {f} failed even at fallback {L} ({DEGRADE[L]})")
                else:
                    lv["frames"][f] = L + 1
                    parts.append(f"frame {f} → fallback {L + 1} ({DEGRADE[L + 1]})")
                self.single_oom[L] = self.single_oom.get(L, 0) + 1
            if not frames and L < MAX_LEVEL:                # out of memory while loading: the whole shot steps down
                lv["base"] = max(lv["base"], L + 1)
                parts.append(f"scene load → fallback {L + 1} for the rest of the shot")
            elif self.single_oom.get(L, 0) >= 2 and lv["base"] <= L < MAX_LEVEL:
                lv["base"] = L + 1
                parts.append(f"{self.single_oom[L]} frames at this level → fallback {L + 1} ({DEGRADE[L + 1]}) "
                             f"for the rest of the shot")
            self.q.set_levels(lv)
            line = f"out of GPU memory with 1 render (card {c}, level {L}): " + "; ".join(parts)
        self.oom_lines.append(f"{time.strftime('%F %T')} {line}")
        with open(os.path.join(self.out, "oom.txt"), "a") as fh:
            fh.write(self.oom_lines[-1] + "\n")
        self.event(line)

    # ------------------------------------------------------------ readings
    def sample(self, now):
        if not self.gpus:
            return
        self.live, self.util = live_sample(self.hw)
        self.apps = live_apps()
        busy = self.cpu.sample()
        self.gov.feed(now, self.util, busy)
        rows = []
        per = worker_mb(self.workers, self.apps, self.live, self.baseline, lambda w: log_gpu_mb(w["log"]))
        for c in per.pop("inflated", []):
            if c not in self.inflated:
                self.inflated.add(c)
                self.event(f"card {c}: nvidia-smi gives each render the card's total (a container): memory per "
                           f"render read from its Blender log (else the card's rise shared between the renders)")
        for w in self.workers:
            mb = per.get(w["p"].pid)
            if mb:
                w["cur"], w["peak"] = mb, max(w["peak"], mb)
                if w["first_done"]:
                    w["steady"].append(mb)
                rows.append(f"{w['p'].pid},{mb}")
            r = rss_mb(w["p"].pid)
            w["rss"] = max(w["rss"], r)
        if rows:
            self.apps_csv.write("\n".join(rows) + "\n")
            self.apps_csv.flush()
        elif self.workers and os.environ.get("WORLDKIT_SHARED_GPU") != "1":   # no per-process numbers: card totals
            for c in {w["card"] for w in self.workers}:
                n = len([w for w in self.workers if w["card"] == c])
                rise = (self.live.get(c, 0) - self.baseline.get(c, 0)) / max(1, n)
                self.peak_card = max(self.peak_card, rise)

    def measured(self):
        steady = [sorted(w["steady"])[len(w["steady"]) // 2] for w in self.workers + self.done_workers if w["steady"]]
        peak = max([w["peak"] for w in self.workers + self.done_workers] + [0]) or round(self.peak_card) or None
        return (max(steady) if steady else None), peak

    def follow(self, now):
        for w in self.workers:
            st = self.q.read_state(w["k"])
            n = st.get("frames_done", 0)
            if n != w["frames_done"]:
                if n > w["frames_done"]:
                    self.suspect = False                    # a frame finished: the scene renders after all
                w["frames_done"], w["progress"] = n, now
            if n and not w["first_done"]:
                w["first_done"] = now
                self.settled_t = now
            try:
                size = os.path.getsize(w["log"])
            except OSError:
                size = w["log_size"]
            if size != w["log_size"]:
                w["log_size"], w["progress"] = size, now
            if not w["killed"] and now - w["progress"] > self.hang_s:
                w["killed"] = True
                self.event(f"worker {w['k']}: no log output and no frame for {self.hang_s:g} s (GPU hang?) → killed")
                try:
                    w["p"].send_signal(signal.SIGTERM)
                    time.sleep(0.5)
                    if w["p"].poll() is None:
                        w["p"].kill()
                except OSError:
                    pass

    def status(self):
        steady, peak = self.measured()
        n = self.q.counts(self.lv()["base"])
        rss = max([w["rss"] for w in self.workers + self.done_workers] + [0])
        return {"id": self.id, "fixed": self.fixed, "target": self.target, "ramping": len(self.active()) < self.target,
                "workers": [{"k": w["k"], "card": w["card"], "level": w["level"], "pid": w["p"].pid,
                             "state": "stopping" if w["stopping"] else ("rendering" if w["first_done"] else "loading"),
                             "mb": w["cur"], "peak_mb": w["peak"] or None} for w in self.workers],
                "unclaimed": n["unclaimed"], "done": n["done"], "failed": n["failed"],
                "need_mb": self.need, "need_source": self.need_src, "steady_mb": steady, "peak_mb": peak,
                "ram_mb": rss if rss > 500 else self.ram_est, "cap": {str(c): v for c, v in self.cap.items()},
                "settled_t": self.settled_t, "t": time.time()}

    def write_status(self, st):
        p = os.path.join(self.q.dir, "status.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(st, fh)
        os.replace(p + ".tmp", p)

    def control(self):
        p = os.path.join(self.q.dir, "control.json")
        try:
            m = os.path.getmtime(p)
            if m == self.ctrl_m:
                return
            self.ctrl_m = m
            d = json.load(open(p))
        except (OSError, ValueError):
            return
        t = int(d.get("target", self.target))
        if t != self.target:
            self.event(f"job.py: {self.target} → {t} worker(s)" + (f" ({d['why']})" if d.get("why") else ""))
        self.target = t
        self.next_card = d.get("card")
        self.stop_card = d.get("stop_card")

    # ------------------------------------------------------------ decisions
    def room(self, c):
        g = self.gpus[c]
        steady, peak = self.measured()
        p = peak or self.need or 0
        loading = sum(max(0, p - (w["cur"] or 0)) for w in self.on_card(c) if not w["first_done"])
        return g["vram_mb"] - margin_mb(g["vram_mb"]) - self.live.get(c, 0) - loading, p

    def pick_card(self, level):
        if not self.gpus:
            return None
        i = len(self.active())
        if self.next_card is not None and int(self.next_card) in self.gpus:
            c, self.next_card = int(self.next_card), None
            if len(self.on_card(c)) < self.card_cap(c):
                return c
        if i < len(self.slots) and self.slots[i] in self.gpus and len(self.on_card(self.slots[i])) < \
                self.card_cap(self.slots[i]):
            return self.slots[i]
        ok = [c for c in self.gpus if len(self.on_card(c)) < self.card_cap(c)]
        return max(ok, key=lambda c: (self.room(c)[0], -len(self.on_card(c)))) if ok else None

    def manage(self, now):
        lv = self.lv()
        base = lv["base"]
        counts = self.q.counts()
        by_level = counts["by_level"]
        # workers of an older base level have nothing left to claim: they exit by themselves
        base_left = by_level.get(base, 0)
        base_workers = [w for w in self.active() if w["level"] == base]
        if not self.fixed and not self.external and self.gpus and not any(w["level"] > base for w in self.workers):
            st = self.status()
            act = self.gov.decide(now, [st], self.hw, self.live, ram_free_now(self.hw))
            if act and act["action"] == "add":
                self.target, self.next_card = len(self.active()) + 1, act["card"]
                self.event(f"+1 worker: {act['why']}")
            elif act and act["action"] == "stop":
                self.target = max(1, len(self.active()) - 1)
                self.stop_one(act["card"], act["why"])
        if self.external:
            self.control()
        self.target = max(1, min(self.target, self.total_cap()))
        # fewer workers wanted: the newest stops after its frame
        while len(self.active()) > self.target and self.stop_one(self.stop_card, f"target {self.target}"):
            pass
        if self.workers and any(not w["first_done"] for w in self.active()) and now - self.last_spawn < self.stagger:
            return                                          # stagger: scene loads (and their VRAM peaks) one by one
        if self.crashes + self.hangs > self.retries or self.shared_oom:
            return                                          # a scene that keeps crashing: no new workers
        if self.suspect and self.active():
            return                                          # crashed since the last frame: one replacement at a time
        # base-level frames first, then the frames that fell back to a lighter level (one fresh worker, alone)
        waiting = [w for w in self.active() if not w["frames_done"] and self.q.read_state(w["k"]).get("frame") is None]
        if base_left > len(waiting) and len(self.active()) < self.target:
            first = not self.workers
            c = self.pick_card(base)
            if self.gpus and c is None:
                return
            if not first and not self.fixed and self.gpus:
                room, need = self.room(c)
                busy = self.cpu.busy
                if room < need or (busy is not None and 100 * busy >= self.gov.cpu_high):
                    if any(not w["first_done"] for w in self.active()):
                        return                              # a scene is loading: decide once it has settled
                    why = f"{room / 1024:.1f} GB VRAM free < {need / 1024:.1f} GB" if room < need else \
                        f"CPU {100 * busy:.0f} %"
                    self.event(f"start count {self.target} → {len(self.active())} ({why})")
                    self.target = len(self.active())
                    return
            self.spawn(c, base, "first worker" if first else f"target {self.target}")
            return
        if base_left == 0 and not base_workers and not self.workers:
            higher = sorted(L for L, n in by_level.items() if n and L > base)
            if higher:
                self.spawn(self.pick_card(higher[0]), higher[0], f"{by_level[higher[0]]} frame(s) at this fallback")

    def finished(self):
        if self.workers:
            return False
        n = self.q.counts()
        left = sum(n["by_level"].values())
        return left == 0 or self.crashes + self.hangs > self.retries or self.shared_oom

    def run(self):
        total = len(self.q.frames)
        n = self.q.counts()
        print(f"render {total} frame(s): {n['done']} already on disk; "
              f"{'fixed ' if self.fixed else 'start '}{self.target} worker(s)"
              + (" (job.py adjusts)" if self.external and not self.fixed else
                 "" if self.fixed else " (more while the GPU has room, fewer when the CPU saturates)"), flush=True)
        last_smi = 0
        while True:
            now = time.time()
            self.reap()
            if now - last_smi >= self.smi_every:
                self.sample(now)
                last_smi = now
            self.follow(now)
            if self.finished():
                break
            self.manage(now)
            self.write_status(self.status())
            time.sleep(self.tick)
        return self.finish()

    def finish(self):
        n = self.q.counts()
        lv = self.lv()
        recs = self.q.records()
        self.degraded = {r["frame"]: r.get("level", 0) for r in recs if r.get("level")}
        missing = [f for f in self.q.frames if not self.q.is_done(f)]
        failed = [f for f in missing if f in set(lv["failed"])]
        steady, peak = self.measured()
        summary = {"start": self.start_n, "max": self.max_running, "end": self.last_count(), "fixed": self.fixed,
                   "events": self.events, "oom": self.oom_lines, "degraded": self.degraded, "failed": failed,
                   "missing": missing, "steady_mb": steady, "peak_mb": peak, "need_mb": self.need,
                   "need_source": self.need_src, "crashes": self.crashes, "hangs": self.hangs,
                   "workers": [{"k": w["k"], "card": w["card"], "level": w["level"], "rc": w.get("rc"),
                                "frames": w["frames_done"], "start": round(w["t"] - self.t0, 1)}
                               for w in self.done_workers], "frames": len(self.q.frames), "done": n["done"]}
        with open(os.path.join(self.out, "workers.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        with open(os.path.join(self.out, "failed_frames.json"), "w") as fh:
            json.dump({"failed": failed, "missing": missing, "degraded": self.degraded}, fh)
        self.write_status(dict(self.status(), finished=True))
        self.apps_csv.close()
        if failed or (self.shared_oom and missing):
            print(f"{len(failed)} frame(s) failed even with 1 render and every fallback: {failed}" if failed else
                  f"out of GPU memory next to other shots: {len(missing)} frame(s) left for a run alone", flush=True)
            return OOM_EXIT
        if missing:
            print(f"{len(missing)} frame(s) missing after {self.crashes} crash(es), {self.hangs} hang(s): "
                  f"{missing[:40]}", flush=True)
            return 1
        return 0

    def last_count(self):
        """Workers that were rendering base-level frames at the end (the count the shot settled on)."""
        ev = [e["workers"] for e in self.events if e["event"].startswith(("start worker", "stop worker", "+1",
                                                                         "out of GPU"))]
        return max(1, min(ev[-1], self.total_cap())) if ev else self.start_n


# ---------------------------------------------------------------- render report (REPORT.md)
def _median(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def noise_lines(recs, limit=None):
    """REPORT.md lines for the render workers' noise ladder (worldkit/render.py): isolated-pixel share per frame
    before / after, the rung that cleaned it, frames still speckled at the last rung."""
    limit = limit if limit is not None else _env_f("WORLDKIT_SPECKLE_MAX", 0.5)
    rs = [r for r in recs if r.get("speckle") is not None]
    if not rs:
        return []
    v2 = [r for r in rs if r.get("noise_ladder") == 2]
    up = [r for r in rs if r.get("noise_climbs")] if v2 else [r for r in rs if r.get("noise_rung")]
    bad = [r for r in rs if r["speckle"] > limit]
    L = ["", f"**Noise** (isolated pixels, limit {limit:g} %): first renders "
         f"{min(r.get('speckle_first', r['speckle']) for r in rs):.2f}-{max(r.get('speckle_first', r['speckle']) for r in rs):.2f} %, "
         f"final {min(r['speckle'] for r in rs):.2f}-{max(r['speckle'] for r in rs):.2f} %"]
    if up:
        top = max(r["noise_rung"] for r in up)
        L.append(f"- noise ladder: {len(up)} frame(s) rendered again, up to rung {top} " +
                 ("(1 despeckle, 2 2x samples / no early stop, 3 4x samples + clamps + finer volumes)" if v2 else
                  "(1 more samples / no early stop, 2 4x samples + clamps + finer volumes, 3 despeckle)") +
                 ": the cause shows in the rung that cleaned it")
    if v2:
        hist = {}
        for r in v2:
            hist[r["noise_rung"]] = hist.get(r["noise_rung"], 0) + 1
        if any(k for k in hist):
            L.append("- frames per rung: " + ", ".join(f"rung {k}: {v}" for k, v in sorted(hist.items())))
    if bad:
        L.append(f"- **still speckled** at the last rung: frames {', '.join(str(r['frame']) for r in bad[:20])}")
    return L


def write_report(out, fs, fe, every, t_render0, t_render, quality, total, scale="", plan_why="", frames=None):
    """OUT/REPORT.md: frames, throughput, workers (start / most at once / timeline), per-frame phases (scene sync vs
    path tracing vs compositor + save, first frame = scene load apart), GPU/CPU/RAM over the render window,
    out-of-memory ladder, degraded and failed frames."""
    meta = _read_meta(out)
    fs, fe, t_render = int(fs), int(fe), int(t_render)
    want = frames or frame_list(meta, fs, fe, every)
    pat = meta.get("pattern") or os.path.join(out, "frames", "f_####")

    def ok(f):
        try:
            return os.path.getsize(frame_path(pat, f)) > 0
        except OSError:
            return False
    done = [f for f in want if ok(f)]
    missing = [f for f in want if f not in done]
    try:
        wk = json.load(open(os.path.join(out, "workers.json")))
    except (OSError, ValueError):
        wk = {}
    recs = []
    p = os.path.join(out, "queue", "frames.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    times, gpu_line = [], ""
    logs = sorted(glob_logs(out))
    for log in logs:
        txt = open(log, errors="replace").read()
        times += [int(m) * 60 + float(s) for m, s in re.findall(r"Time: (\d+):(\d+\.\d+) \(Saving", txt)]
        gpu_line = gpu_line or next((ln for ln in txt.splitlines() if ln.startswith("GPU ")), "")
    rows = read_gpu_log(os.path.join(out, "gpu_log.csv"), t_render0, int(t_render0) + t_render if t_render0 else None)
    rendered = len(recs) or len(times)
    res = meta.get("res") or ["?", "?"]
    jobs = f"{wk.get('max', '?')} at most (started with {wk.get('start', '?')}, ended with {wk.get('end', '?')})" \
        if wk else "?"
    L = ["# Render report", "",
         f"- Scene: `{meta.get('scene')}` ({quality}), build {meta.get('build_s', '?')} s"
         + (" (" + ", ".join(f"{k} {v:.0f} s" for k, v in sorted((meta.get("build_steps") or {}).items(),
                                                                 key=lambda kv: -kv[1]) if v >= 1) + ")"
            if meta.get("build_steps") else "")
         + (f", peak RAM {meta['build_rss_mb'] / 1024:.1f} GB" if meta.get("build_rss_mb") else ""),
         f"- Resolution: {res[0]}x{res[1]}" + (f" at {scale} %" if scale else "") +
         f", engine {meta.get('engine')}, samples {meta.get('samples')}",
         f"- Device: {gpu_line[4:] if gpu_line else 'see logs'}",
         f"- Parallel jobs: {jobs}" + ("" if wk.get("fixed") else "; workers follow the live GPU/CPU/VRAM load"),
         "", "| Measure | Value |", "|---|---|",
         f"| Frames wanted / done / missing | {len(want)} / {len(done)} / {len(missing)} |",
         f"| Frames rendered this run | {rendered} |",
         f"| Render wall time | {t_render} s |"]
    L.append(f"| Per frame, one job (avg render time) | {sum(times) / len(times):.1f} s |" if times else
             "| Per frame, one job | n/a |")
    steady = [r["total_s"] for r in recs if not r.get("first")]
    first = [r["total_s"] for r in recs if r.get("first")]
    if steady:
        L.append(f"| Per frame, one worker, steady (median, first frame excluded) | {_median(steady):.1f} s |")
    if first:
        L.append(f"| First frame of a worker (scene load + frame, median) | {_median(first):.1f} s |")
    L.append(f"| **Throughput (all jobs)** | **{t_render / rendered:.1f} s per frame** |" if rendered else
             "| Throughput | n/a |")
    if rows:
        util = [r["util"] for r in rows]
        cpu = [r["cpu"] for r in rows if r["cpu"] is not None]
        ram = [r["ram_used"] for r in rows if r["ram_used"] is not None]
        L += [f"| GPU utilisation mean / max (render window) | {sum(util) / len(util):.0f} % / {max(util):.0f} % |",
              f"| VRAM peak | {max(r['mem'] for r in rows):.0f} MiB |"]
        if cpu:
            L.append(f"| CPU busy mean / max | {sum(cpu) / len(cpu):.0f} % / {max(cpu):.0f} % |")
        if ram:
            L.append(f"| RAM used max | {max(ram) / 1024:.1f} GB |")
    est, bd = meta.get("vram_estimate_mb"), meta.get("vram_breakdown") or {}
    if est:
        parts = ", ".join(f"{k[:-3]} {v}" for k, v in bd.items() if k.endswith("_mb") and v)
        L += ["", f"- VRAM per render: estimate {est} MiB ({parts})" +
              (f", measured {meta['vram_measured_mb']} MiB ({(meta.get('vram_measured') or {}).get('source')})"
               if meta.get("vram_measured_mb") else "")]
    if wk.get("steady_mb") or wk.get("peak_mb"):
        L.append(f"- VRAM per worker this run: steady {wk.get('steady_mb') or '?'} MiB, peak {wk.get('peak_mb') or '?'}"
                 f" MiB (planned {wk.get('need_mb') or '?'} MiB, {wk.get('need_source')})")
    if plan_why:
        L.append(f"- Plan: {plan_why}")
    if recs:                                               # where a frame's time goes
        ph = [("prep_s", "frame change (CPU)"), ("sync_s", "scene sync (CPU)"), ("trace_s", "path tracing + denoise (GPU)"),
              ("comp_s", "compositor"), ("save_s", "save PNGs (CPU)")]
        st = [r for r in recs if not r.get("first")] or recs
        med = {k: _median([r.get(k) for r in st]) for k, _ in ph}
        L += ["", "## Per-frame timing", "",
              f"Median over {len(st)} frame(s){' (first frame of each worker excluded: scene load)' if steady else ''}:",
              "", "| Phase | Seconds |", "|---|---|"]
        L += [f"| {name} | {med[k]:.2f} |" for k, name in ph if med[k] is not None]
        L.append(f"| whole frame | {_median([r['total_s'] for r in st]):.2f} |")
        nb = _median([r.get("bvh_n") for r in st])
        if nb:                                             # static geometry should not be rebuilt every frame
            L.append(f"\nGeometry BVHs rebuilt per frame (median): {nb:.0f} (only deforming or animated geometry "
                     f"should be; gpu.static_deform_off)")
        cpu_s = sum(med[k] or 0 for k in ("prep_s", "sync_s", "save_s"))
        if med["trace_s"] is not None:
            verdict = "CPU-bound: the GPU waits for scene sync and saving; parallel workers hide it until the CPU " \
                "saturates" if cpu_s > med["trace_s"] else "GPU-bound: path tracing dominates; more workers add " \
                "little once the GPU is busy"
            L += ["", f"Verdict: **{verdict}** (CPU {cpu_s:.1f} s vs GPU {med['trace_s']:.1f} s per frame)."]
    if wk.get("events"):
        L += ["", "## Workers", "", "| Time (s) | Event | Running |", "|---|---|---|"]
        L += [f"| {e['t']} | {e['event']} | {e['workers']} |" for e in wk["events"][-60:]]
    ev = wk.get("oom") if wk else None                     # this run's events (oom.txt keeps every run's)
    if ev is None and os.path.exists(os.path.join(out, "oom.txt")):
        ev = [ln.strip() for ln in open(os.path.join(out, "oom.txt")) if ln.strip()]
    if ev:
        L += ["", f"**Out of GPU memory** ({len(ev)} event(s) this run, all runs in oom.txt; started with "
              f"{wk.get('start', '?')} render(s), finished with {wk.get('end', '?')}):"] + [f"- {ln}" for ln in ev[-8:]]
    L += noise_lines(recs)
    if wk.get("degraded"):
        dg = wk["degraded"]
        L += ["", f"**Degraded frames** ({len(dg)}, rendered with a lighter fallback after running out of GPU memory "
              f"alone): " + ", ".join(f"{f} ({DEGRADE.get(int(v), v)})" for f, v in sorted(dg.items(),
                                                                                         key=lambda x: int(x[0])))]
    if wk.get("failed"):
        L += ["", f"**Failed frames** ({len(wk['failed'])}, out of GPU memory even at the lightest fallback): "
              f"{wk['failed'][:60]} — re-render only them with `--frame-list "
              f"{','.join(map(str, wk['failed']))}` (see JOB_REPORT.md)."]
    if wk.get("crashes") or wk.get("hangs"):
        L.append(f"- Worker crashes {wk.get('crashes', 0)}, hangs killed {wk.get('hangs', 0)} (their frames were "
                 f"re-queued)")
    L += ["", f"Total wall time: {total} s"]
    if missing:
        L += ["", f"**Missing frames** ({len(missing)}): {missing[:40]}{' …' if len(missing) > 40 else ''} — "
              f"re-run to resume."]
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(L) + "\n")
    return "\n".join(L)


def glob_logs(out):
    d = os.path.join(out, "logs")
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in os.listdir(d) if re.fullmatch(r"job_\d+\.log", f)]


# ---------------------------------------------------------------- GPU side tasks (TRELLIS, foley, autorig...)
class IdleMeter:
    """A card is idle when every utilisation sample of the last `hold_s` (20 s) is under `pct` (30 %)."""

    def __init__(self, pct=None, hold_s=None):
        self.pct = _env_f("WORLDKIT_TASK_IDLE_PCT", 30) if pct is None else pct
        self.hold = _env_f("WORLDKIT_TASK_IDLE_S", 20) if hold_s is None else hold_s
        self.since = {}

    def feed(self, t, util):
        for c, u in util.items():
            if u < self.pct:
                self.since.setdefault(c, t)
            else:
                self.since.pop(c, None)

    def idle(self, card, t):
        return card in self.since and t - self.since[card] >= self.hold

    def mean_low(self, t):
        """All cards idle (the run is CPU-bound right now)."""
        return bool(self.since) and all(t - t0 >= self.hold for t0 in self.since.values())


def task_card(task_mb, hw, live, baseline, reserved, tasks_mb, next_need=None, next_want=1, hot=()):
    """The card a GPU side task may start on now, or None. It must fit next to everything running (estimate and
    live VRAM), and it must not stop the next shot's planned renders from fitting once the current renders end
    (renders always have priority)."""
    best = None
    for g in hw["gpus"]:
        c = g["index"]
        if c in hot:
            continue
        top = g["vram_mb"] - margin_mb(g["vram_mb"])
        room = top - max(live.get(c, 0), baseline.get(c, 0) + reserved.get(c, 0) + tasks_mb.get(c, 0))
        if room >= task_mb and (best is None or room > best[1]):
            best = (c, room)
    if best is None:
        return None
    if next_need:
        fits = 0
        for g in hw["gpus"]:
            c = g["index"]
            later = g["vram_mb"] - margin_mb(g["vram_mb"]) - baseline.get(c, 0) - tasks_mb.get(c, 0) - \
                (task_mb if c == best[0] else 0)
            fits += max(0, int(later // next_need))
        if fits < max(1, next_want):
            return None
    return best[0]


# ---------------------------------------------------------------- the whole plan
def shot_dirs(manifest_path, m, mode):
    out_root = os.environ.get("WORLDKIT_OUT_ROOT", os.getcwd())
    out = m.get("out", os.path.join("out", m.get("name", "job")))
    out = out if os.path.isabs(out) else os.path.join(out_root, out)
    return {s["id"]: os.path.join(out, mode, s["id"]) for s in m["shots"]}


def shot_info(sid, shot, out_dir, look=False):
    """Need, source and RAM per render of one shot from its build, an earlier build in another mode, history, label."""
    meta = _read_meta(out_dir)
    hist = load_history(out_dir).get(history_key(out_dir, meta, look)) if meta else None
    need, src = shot_need(meta, hist, shot, look)
    if (not meta or not meta.get("vram_estimate_mb")) and not (src or "").startswith("measured"):
        base = os.path.dirname(os.path.dirname(out_dir))       # out/<name>/<other mode>/<shot>/scene.json
        for mode in ("final", "preview", "look"):
            other = _read_meta(os.path.join(base, mode, sid))
            if other.get("vram_estimate_mb") and os.path.join(base, mode, sid) != out_dir:
                n2, s2 = shot_need(other, None, None, look)
                if n2 and (need is None or src.startswith("label")):
                    need, src, meta = n2, f"{s2} of the {mode} build", other
                break
    return {"need_mb": need, "source": src or "unknown", "ram_mb": ram_per_render(meta, need),
            "breakdown": meta.get("vram_breakdown") if meta else None, "built": bool(meta)}


def plan(m, dirs, mode="final", hw=None, explicit_jobs=None, explicit_lanes=None, only=None):
    """The plan for a manifest on a machine. explicit_jobs: {shot id: N} given by the user (CLI/manifest)."""
    hw = hw or detect()
    shots = [s for s in m["shots"] if only is None or s["id"] in only]
    look = mode == "look"
    rows, warns = [], []
    hints = m.get("vram_hints") or {}
    for s in shots:
        info = shot_info(s["id"], s, dirs[s["id"]], look)
        r = renders_alone(info["need_mb"], hw, info["ram_mb"])
        ej = (explicit_jobs or {}).get(s["id"])
        fit = r["renders"]
        if ej:
            renders, probe, why = int(ej), None, "explicit"
        elif not hw["gpus"]:
            renders, probe, why = 1, None, "no GPU: 1 render"
        elif not info["need_mb"]:
            renders, probe, why = fit, None, f"decided after the build (class default {fit})"
        elif look:
            renders, probe, why = fit, None, f"look pass, no probe; limit: {r['limit']}"
        else:
            renders, probe, why = fit, None, f"start {fit}, then workers follow the GPU load; limit: {r['limit']}"
        for w in r["warnings"]:
            b = info["breakdown"] or {}
            top = max(("textures_mb", "geometry_mb", "volumes_mb", "film_mb"), key=lambda k: b.get(k, 0)) \
                if b else None
            tip = hints.get(top[:-3]) if top else None
            tip = tip or {"textures_mb": "lower texture resolution (e.g. 2k)", "geometry_mb":
                          "decimate or instance the heaviest meshes", "volumes_mb": "coarser volumes",
                          "film_mb": "fewer render passes"}.get(top, "lower texture resolution or fewer samples")
            warns.append(f"shot {s['id']}: {w}; " + (f"{top[:-3]} are {b[top] / 1024:.1f} GB of it; " if top else "")
                         + f"consider {tip}")
        if info["need_mb"] and hw["gpus"]:
            g = hw["gpus"][0]
            per = r["fits"].get(g["index"], 0)
            if 0 < per <= 1 and len(shots) > 1:
                warns.append(f"shot {s['id']} needs ~{info['need_mb'] / 1024:.1f} GB per render: "
                             f"1 per {gpu_class(g['name'], g['vram_mb'])['label']}")
        rows.append({"id": s["id"], "need_mb": info["need_mb"], "source": info["source"], "ram_mb": info["ram_mb"],
                     "renders": renders, "fits": r["fits"], "probe": probe, "why": why, "built": info["built"]})
    lanes = lanes_max(hw, len(shots), explicit_lanes, cpu_bound=look)
    lane_why = "explicit" if explicit_lanes else ("one shot at a time" if lanes == 1 else
                                                  f"up to {lanes}; a shot starts only when its memory fits")
    if hw["gpus"] and lanes > 1 and not explicit_lanes:
        known = [r for r in rows if r["need_mb"]]
        if len(known) >= 2:
            pair = max(sorted(r["need_mb"] for r in known)[:2])
            if all(budget_mb(g) < 2 * pair for g in hw["gpus"]) and len(hw["gpus"]) == 1:
                lane_why += "; the two lightest shots don't fit together: in practice one at a time"
    disk_need = sum(frames_of(s) for s in shots) * (1.5 if look else 4.0) / 1024
    if hw.get("disk_free_gb") and disk_need > hw["disk_free_gb"] * 0.9:
        warns.append(f"frames need ~{disk_need:.0f} GB of disk, {hw['disk_free_gb']:.0f} GB free")
    if not hw["gpus"]:
        warns.append("no NVIDIA GPU found: CPU run (WORLDKIT_ALLOW_CPU=1), 1 render per shot, shots in sequence")
    return {"hw": hw, "mode": mode, "shots": rows, "lanes": lanes, "lanes_why": lane_why, "warnings": warns}


def frames_of(shot):
    try:
        a, b = (int(x) for x in str(shot.get("frames", "")).split("-"))
        return b - a + 1
    except ValueError:
        return 120


def hw_line(hw):
    if not hw["gpus"]:
        g = "no NVIDIA GPU"
    else:
        names = {}
        for x in hw["gpus"]:
            k = f"{x['name']} {x['vram_mb'] / 1024:.0f} GB [{gpu_class(x['name'], x['vram_mb'])['label']}]"
            names[k] = names.get(k, 0) + 1
        g = ", ".join(f"{n} x {k}" for k, n in names.items())
    return (f"{g}; {hw.get('cpu_cores', '?')} CPU cores, {hw.get('ram_mb', 0) / 1024:.0f} GB RAM "
            f"({hw.get('ram_free_mb', 0) / 1024:.0f} free), {hw.get('disk_free_gb', 0):.0f} GB disk free "
            f"({hw.get('source', '')})")


def text(p):
    hw = p["hw"]
    L = [f"== GPU plan ({p['mode']}): {hw_line(hw)}"]
    if hw["gpus"]:
        g = hw["gpus"][0]
        L.append(f"   budget per card: {budget_mb(g) / 1024:.1f} GB (VRAM - max({_env_f('WORLDKIT_VRAM_MARGIN_MB', 1536) / 1024:.1f}"
                 f" GB, {100 * (1 - _env_f('WORLDKIT_VRAM_CAP', 0.90)):.0f} %) - {g.get('used_mb', 0) / 1024:.1f} GB in use)")
    L.append(f"   {'shot':<8}{'need/render':<13}{'source':<34}{'renders':<9}decision")
    for r in p["shots"]:
        need = f"{r['need_mb'] / 1024:.1f} GB" if r["need_mb"] else "?"
        L.append(f"   {r['id']:<8}{need:<13}{r['source'][:33]:<34}{r['renders']:<9}{r['why']}")
    L.append(f"   parallel shots: {p['lanes']} ({p['lanes_why']})")
    for w in p["warnings"]:
        L.append(f"   ! {w}")
    return "\n".join(L)


# ---------------------------------------------------------------- CLI
def _arg(args, name, default=None):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def _sh(**kv):
    return "\n".join(f"{k}={json.dumps(str(v)) if not isinstance(v, int) else v}" for k, v in kv.items())


def cli_shot(args):
    """render_scene.sh, after the build: PLAN_JOBS (workers to start with) / PLAN_SLOTS / PLAN_WHY as shell
    assignments. No probe: the shot's controller (--render) measures and adds or removes workers while it renders."""
    out = _arg(args, "--shot")
    look = "--look" in args
    hw = detect(out)
    info = shot_info(os.path.basename(out), None, out, look)
    r = renders_alone(info["need_mb"], hw, info["ram_mb"])
    fixed = _arg(args, "--jobs")
    avail = {g["index"]: budget_mb(g) for g in hw["gpus"]}
    pre = os.environ.get("WORLDKIT_GPU_SLOTS")
    pre = [int(x) for x in pre.split(",") if x.strip().isdigit()] if pre else None
    if fixed and fixed.isdigit():
        n, why = int(fixed), "explicit"
    elif not hw["gpus"]:
        n, why = 1, "no GPU"
    elif pre:
        n, why = len(pre), f"start {len(pre)} (job.py admission), then by GPU load; limit {r['limit']}"
    else:
        n, why = r["renders"], f"start {r['renders']}, then by GPU load; limit {r['limit']}"
        if not info["need_mb"]:
            why += " (no VRAM estimate)"
    slots = pre if pre else assign(n, avail, info["need_mb"] or 1)
    need = f"{info['need_mb'] / 1024:.1f} GB per render ({info['source']})" if info["need_mb"] else "unknown"
    print(_sh(PLAN_JOBS=n, PLAN_SLOTS=",".join(map(str, slots)), PLAN_NGPU=len(hw["gpus"]),
              PLAN_WHY=f"{why}; need {need}; fits per card {r['fits']}"))
    for w in r["warnings"]:
        print(f"echo {json.dumps('  ! ' + w)}")


def cli_render(args):
    """render_scene.sh step 3: the shot's workers on the frame queue (ShotRunner). Exit 0 / 75 / 1."""
    out = _arg(args, "--render")
    meta = _read_meta(out)
    fl = _arg(args, "--frame-list")
    if fl:
        frames = sorted({int(x) for x in re.split(r"[,\s]+", fl) if x.strip().lstrip("-").isdigit()})
    else:
        fs, fe = (_arg(args, "--frames-range") or f"{meta['frame_start']}-{meta['frame_end']}").split("-")
        frames = frame_list(meta, fs, fe, _arg(args, "--every", "1"))
    slots = [int(x) for x in (_arg(args, "--slots", "") or "").split(",") if x.strip().isdigit()]
    cpu = "--cpu" in args
    hw = {"gpus": [], "cpu_cores": os.cpu_count() or 1, "source": "CPU run"} if cpu else detect(out)
    r = ShotRunner(out, frames, _arg(args, "--blender"), _arg(args, "--jobs", "auto"),
                   int(_arg(args, "--start", "1") or 1), slots, "--look" in args, _arg(args, "--scale") or None, hw)
    return r.run()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--profiles" in args:
        for k, v in PROFILES.items():
            print(f"{k:<8} {hw_line(dict(v, source='profile'))}")
        return 0
    if _arg(args, "--hw"):
        os.environ["WORLDKIT_HW_PROFILE"] = _arg(args, "--hw")
    if "--count" in args:
        print(len(detect()["gpus"]))
        return 0
    if _arg(args, "--shot"):
        cli_shot(args)
        return 0
    if _arg(args, "--render"):
        return cli_render(args)
    if _arg(args, "--telemetry"):
        telemetry_loop(_arg(args, "--telemetry"))
        return 0
    if _arg(args, "--report"):
        fl = _arg(args, "--frame-list")
        print(write_report(_arg(args, "--report"), _arg(args, "--fs"), _arg(args, "--fe"), _arg(args, "--every", "1"),
                           float(_arg(args, "--t0", "0")) or None, _arg(args, "--t-render", "0"),
                           _arg(args, "--quality", "?"), _arg(args, "--total", "?"), _arg(args, "--scale", ""),
                           _arg(args, "--why", ""),
                           sorted(int(x) for x in fl.split(",") if x.strip().lstrip("-").isdigit()) if fl else None))
        return 0
    if _arg(args, "--oom-scan"):
        slots = [int(x) for x in (_arg(args, "--slots", "") or "").split(",") if x.strip().isdigit()]
        r = oom_scan(_arg(args, "--oom-scan"), slots, _arg(args, "--archive"), look="--look" in args)
        print(_sh(OOM=int(r["oom"]), OOM_EVENTS=r["events"], OOM_FRAMES=" ".join(map(str, r["frames"])),
                  OOM_CARDS=",".join(map(str, r["cards"])), NEW_SLOTS=",".join(map(str, r["slots"]))))
        return 0
    if _arg(args, "--record"):
        slots = [int(x) for x in (_arg(args, "--slots", "") or "").split(",") if x.strip().isdigit()]
        t0 = _arg(args, "--t0")
        hw = detect()
        mb = record(_arg(args, "--record"), "--look" in args, float(t0) if t0 else None, slots,
                    hw["gpus"][0]["name"] if hw["gpus"] else None)
        print(f"measured VRAM per render: {mb} MiB" if mb else "measured VRAM per render: not available")
        return 0
    valued = ("--mode", "--only", "--hw")
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in valued)]
    hw = detect()
    if not pos:
        cand = os.environ.get("WORLDKIT_JOB") or ("job.json" if os.path.exists("job.json") else None)
        pos = [cand] if cand and os.path.exists(cand) else []
    if not pos:
        print(f"== machine: {hw_line(hw)}")
        if hw["gpus"]:
            for g in hw["gpus"]:
                c = gpu_class(g["name"], g["vram_mb"])
                print(f"   GPU {g['index']}: budget {budget_mb(g) / 1024:.1f} GB, class {c['label']}: up to "
                      f"{c['max_renders']} renders, {c['default_renders']} when nothing is known")
        else:
            print("   no NVIDIA GPU: renders would run on the CPU (WORLDKIT_ALLOW_CPU=1), one at a time")
        print("   give a job.json for the per-shot plan")
        return 0
    m = json.load(open(pos[0]))
    mode = _arg(args, "--mode", "final")
    only = set(_arg(args, "--only").split(",")) if _arg(args, "--only") else None
    ej = {s["id"]: s.get("jobs", m.get("jobs")) for s in m["shots"]
          if str(s.get("jobs", m.get("jobs", "auto"))).isdigit()}
    p = plan(m, shot_dirs(pos[0], m, mode), mode, hw, ej, m.get("parallel_shots") if str(
        m.get("parallel_shots", "")).isdigit() else None, only)
    print(json.dumps(p, indent=1, default=str) if "--json" in args else text(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
