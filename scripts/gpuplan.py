#!/usr/bin/env python3
"""GPU plan: how many renders per shot and how many shots at once, for whatever machine this runs on.

    python3 scripts/gpuplan.py [job.json] [--mode final|preview|look] [--only A,B] [--hw L4] [--json]
                                        # print the plan (works without a GPU: says so)
    python3 scripts/gpuplan.py --hw A100-80 job.json     # what-if: plan for another machine
    python3 scripts/gpuplan.py --profiles                 # the built-in hardware profiles (--hw NAME)

Used by scripts/job.py (the plan at the start of a run, admission of parallel shots, out-of-memory backoff) and
scripts/render_scene.sh (renders per shot after the build, GPU pinning, OOM scan, measured VRAM). Pure Python,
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
  probe             = only when more than one render fits and no recent tune.txt says the answer; bounds 1..fit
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
import subprocess
import sys
import time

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
                           capture_output=True, text=True, timeout=20)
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


def tune_reuse(out_dir, fit):
    """The job count of the last probe in OUT/tune.txt, if it is newer than the build and still fits."""
    tune, blend = os.path.join(out_dir, "tune.txt"), os.path.join(out_dir, "scene.blend")
    if not (os.path.exists(tune) and os.path.exists(blend)) or os.path.getmtime(tune) < os.path.getmtime(blend):
        return None
    last = None
    for line in open(tune, errors="replace"):
        m = re.search(r"→ (\d+) parallel job", line)
        if m:
            last = int(m.group(1))
    return last if last and last <= fit else None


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
        under = bool(util) and all(u < self.target for u in util.values())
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
            reuse = tune_reuse(dirs[s["id"]], fit)
            if reuse:
                renders, probe, why = reuse, None, "from the last probe (tune.txt)"
            elif fit > 1 and _env_f("WORLDKIT_PROBE", 1) != 0:
                renders, probe, why = fit, (1, fit), f"probe 1..{fit}; limit: {r['limit']}"
            else:
                renders, probe, why = fit, None, f"limit: {r['limit']}"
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
    """render_scene.sh, after the build: PLAN_JOBS / PLAN_PROBE_HI / PLAN_SLOTS / PLAN_WHY as shell assignments."""
    out = _arg(args, "--shot")
    look = "--look" in args
    hw = detect(out)
    meta = _read_meta(out)
    info = shot_info(os.path.basename(out), None, out, look)
    r = renders_alone(info["need_mb"], hw, info["ram_mb"])
    fixed = _arg(args, "--jobs")
    avail = {g["index"]: budget_mb(g) for g in hw["gpus"]}
    if fixed and fixed.isdigit():
        n, hi, why = int(fixed), 0, "explicit"
    elif not hw["gpus"]:
        n, hi, why = 1, 0, "no GPU"
    else:
        n = r["renders"]
        reuse = None if look else tune_reuse(out, n)
        if reuse:
            n, hi, why = reuse, 0, "reusing the last probe (tune.txt)"
        elif look or n <= 1 or _env_f("WORLDKIT_PROBE", 1) == 0:
            hi, why = 0, f"{n} render(s), no probe; limit {r['limit']}"
        else:
            hi, why = n, f"probe 1..{n}; limit {r['limit']}"
        if not info["need_mb"]:
            why += " (no VRAM estimate)"
    pre = os.environ.get("WORLDKIT_GPU_SLOTS")
    slots = [int(x) for x in pre.split(",") if x.strip().isdigit()] if pre else \
        assign(max(n, hi), avail, info["need_mb"] or 1)
    need = f"{info['need_mb'] / 1024:.1f} GB per render ({info['source']})" if info["need_mb"] else "unknown"
    print(_sh(PLAN_JOBS=n, PLAN_PROBE_HI=hi, PLAN_SLOTS=",".join(map(str, slots)), PLAN_NGPU=len(hw["gpus"]),
              PLAN_WHY=f"{why}; need {need}; fits per card {r['fits']}"))
    for w in r["warnings"]:
        print(f"echo {json.dumps('  ! ' + w)}")
    _ = meta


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
