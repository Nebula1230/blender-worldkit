"""GPU plan: the math with fake hardware, and job.py runs with a fake Blender (no GPU, no Blender needed).

The fake Blender writes scene.json/scene.blend on "build" and, on a render, registers its memory on its card
(CUDA_VISIBLE_DEVICES) in a shared state folder; a render whose card's total exceeds FAKE_VRAM_MB prints Cycles'
out-of-memory message on the frame it was on and exits, like a real one. The fake nvidia-smi numbers
(WORLDKIT_FAKE_SMI) are the sum of the running renders.
"""
import json
import os
import re
import subprocess
import sys
import textwrap
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import buildkey  # noqa: E402
import gpuplan as G  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("WORLDKIT_"):
            monkeypatch.delenv(k, raising=False)


def hw(name):
    return G.load_profile(name)


# ---------------------------------------------------------------- plan math
def test_budget_and_classes():
    t4, l4, a80 = hw("T4")["gpus"][0], hw("L4")["gpus"][0], hw("A100-80")["gpus"][0]
    assert G.budget_mb(t4) == 15360 - 1536                     # 1.5 GB margin beats 10 % on a T4
    assert G.budget_mb(a80) == pytest.approx(81920 * 0.9)      # 10 % beats 1.5 GB on an A100
    assert G.gpu_class("Tesla T4", 15360)["label"] == "T4"
    assert G.gpu_class("NVIDIA A100-SXM4-40GB", 40960)["max_renders"] == 4
    assert G.gpu_class("NVIDIA A100-SXM4-80GB", 81920)["max_renders"] == 6
    assert G.gpu_class("Mystery 48GB", 49152)["label"].startswith("unknown")


@pytest.mark.parametrize("prof,need,renders,limit", [
    ("T4", 14 * 1024, 1, "VRAM"),          # 14 GB does not fit a T4's 13.5 GB budget: 1 + a warning
    ("T4", 5 * 1024, 2, "VRAM"),
    ("L4", 5 * 1024, 4, "VRAM"),           # floor(21.2 / 5) = 4 = class max
    ("L4", 3 * 1024, 4, "VRAM"),           # 7 would fit; class max 4 (and 8 cores / 2 = 4)
    ("A100-80", 6 * 1024, 6, "VRAM"),      # class max 6 (CPU allows 6)
    ("2xT4", 5 * 1024, 4, "VRAM"),         # 2 per card, pinned
    ("none", 5 * 1024, 1, "no GPU"),
])
def test_renders_alone(prof, need, renders, limit):
    r = G.renders_alone(need, hw(prof), ram_render=4096)
    assert r["renders"] == renders
    assert r["limit"] == limit


def test_renders_limits_and_overrides(monkeypatch):
    h = hw("A100-80")
    h["cpu_cores"] = 4                                          # 4 cores / 2 per render = 2
    assert G.renders_alone(4096, h, 4096)["renders"] == 2
    assert G.renders_alone(4096, h, 4096)["limit"] == "CPU cores"
    h = hw("A100-80")
    h["ram_free_mb"] = 4 * 1024 + 3 * 8000                      # reserve 4 GB, 8 GB per render -> 3
    assert G.renders_alone(4096, h, 8000)["renders"] == 3
    monkeypatch.setenv("WORLDKIT_MAX_JOBS", "2")
    assert G.renders_alone(4096, hw("A100-80"), 4096)["renders"] == 2
    monkeypatch.setenv("WORLDKIT_PIN_GPUS", "0")                # unpinned: every render on every card
    monkeypatch.delenv("WORLDKIT_MAX_JOBS")
    assert G.renders_alone(5 * 1024, hw("2xT4"), 4096)["renders"] == 2
    assert G.renders_alone(14 * 1024, hw("T4"), 4096)["warnings"]


def test_need_precedence():
    shot = {"vram_gb": 9, "weight": "light"}
    assert G.shot_need(None, None, shot) == (9216, "label 9 GB")
    assert G.shot_need(None, None, {"weight": "heavy"})[0] == 10240
    meta = {"vram_estimate_mb": 4000}
    assert G.shot_need(meta, None, shot) == (4600, "estimate")              # estimate x 1.15 beats the label
    assert G.shot_need(meta, {"measured_mb": 3000, "estimate_mb": 4000}, shot)[0] == 3000   # measured wins
    grown = G.shot_need({"vram_estimate_mb": 5000}, {"measured_mb": 3000, "estimate_mb": 4000}, shot)
    assert grown[0] == 3750 and "grew" in grown[1]
    assert G.shot_need(meta, {"oom_floor_mb": 8000}, shot)[0] == 8000       # never below an OOM floor
    assert G.shot_need(None, None, None) == (None, None)


def test_assign_most_room_first_and_prefix_stable():
    avail = {0: 13000, 1: 13000}
    s = G.assign(4, avail, 5000)
    assert sorted(s) == [0, 0, 1, 1] and s[:2] in ([0, 1], [1, 0])
    assert G.assign(3, avail, 5000) == s[:3]
    assert G.assign(2, {0: 4000, 1: 13000}, 3000) == [1, 1]     # the card with room gets both


def test_admit_live_and_estimate():
    h = hw("L4")                                                 # budget 21191
    assert len(G.admit(5000, 4, h, {}, {}, {})) == 4
    assert len(G.admit(5000, 4, h, {0: 10000}, {}, {})) == 2       # 2 renders of a running shot reserved
    assert len(G.admit(5000, 4, h, {}, {0: 15000}, {})) == 1       # live usage higher than reservations
    assert G.admit(5000, 4, h, {}, {0: 18000}, {}) == []
    assert G.admit(5000, 2, h, {0: 12000}, {}, {}, min_renders=2) == []   # explicit counts are not shrunk
    assert G.admit(5000, 4, h, {}, {}, {}, hot={0}) == []
    assert len(G.admit(5000, 4, h, {}, {}, {}, cpu_left=1)) == 1


def test_lanes_and_plan_without_gpu(tmp_path):
    assert G.lanes_max(hw("L4"), 5) == 2
    assert G.lanes_max(hw("L4"), 1) == 1
    assert G.lanes_max(hw("none"), 5) == 1
    assert G.lanes_max(hw("2xT4"), 5) == 2
    assert G.lanes_max(hw("T4"), 5, explicit=3) == 3
    m = {"name": "t", "shots": [{"id": "A", "frames": "1-10", "vram_gb": 14}, {"id": "B", "frames": "1-10"}]}
    dirs = {"A": str(tmp_path / "final" / "A"), "B": str(tmp_path / "final" / "B")}
    p = G.plan(m, dirs, "final", hw("none"))
    txt = G.text(p)
    assert "no NVIDIA GPU" in txt and all(r["renders"] == 1 for r in p["shots"])
    p = G.plan(dict(m, vram_hints={"textures": "set X_TEX_RES=2k"}), dirs, "final", hw("T4"))
    assert p["shots"][0]["renders"] == 1 and p["shots"][1]["why"].startswith("decided after the build")
    assert any("out-of-memory risk" in w for w in p["warnings"])
    p = G.plan(m, dirs, "final", hw("T4"), explicit_jobs={"A": 2}, explicit_lanes=1)
    assert p["shots"][0]["renders"] == 2 and p["shots"][0]["why"] == "explicit" and p["lanes"] == 1


def test_cli_prints_plan_without_gpu(tmp_path):
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"name": "t", "out": str(tmp_path / "out"), "shots": [{"id": "A", "weight": "heavy"}]}))
    env = {k: v for k, v in os.environ.items() if not k.startswith("WORLDKIT_")}
    env["PATH"] = "/usr/bin:/bin"                               # no nvidia-smi
    out = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "gpuplan.py"), str(job)], env=env,
                         capture_output=True, text=True).stdout
    assert "no NVIDIA GPU" in out and "GPU plan" in out
    out = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "gpuplan.py"), str(job), "--hw", "2xT4"],
                         env=env, capture_output=True, text=True).stdout
    assert "2 x Tesla T4" in out and "label heavy" in out


def test_watchdog():
    w = G.Watchdog(high=0.97, hold_s=20)
    w.feed(0, 0, 15000, 15360, 2)
    assert w.hot(10) == set()
    w.feed(21, 0, 15000, 15360, 2)
    assert w.hot(21) == {0}
    w.feed(22, 0, 15000, 15360, 1)                              # one render left: not the watchdog's business
    assert w.hot(30) == set()


def _scene(tmp, shot="S", pattern=None):
    out = tmp / "final" / shot
    (out / "logs").mkdir(parents=True)
    (out / "frames").mkdir()
    meta = {"pattern": str(out / "frames" / "f_####"), "quality": "gpu_final", "res": [1080, 1920],
            "vram_estimate_mb": 3000}
    (out / "scene.json").write_text(json.dumps(meta))
    return out


def test_oom_scan_backoff_and_floor(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", "L4")
    out = _scene(tmp_path)
    (out / "logs" / "job_0.log").write_text("Fra:1 Mem:10M\nSaved: f_0001.png\nFra:3 Mem:12M\nSaved\n")
    (out / "logs" / "job_1.log").write_text(
        "Fra:2 Mem:10M | Rendering\nCUDA error: Out of memory in cuMemAlloc_v2(&device_pointer, size)\n"
        "Error: System is out of GPU memory\n")
    (out / "logs" / "job_2.log").write_text("Fra:4\nFailed to allocate 2 GB on the GPU device\n")
    for f, body in ((1, "png"), (2, "black"), (3, "png"), (4, "")):
        (out / "frames" / f"f_{f:04d}.png").write_text(body)
    r = G.oom_scan(str(out), [0, 0, 0], archive="oom_try0")
    assert r["oom"] and r["events"] == 3 and r["frames"] == [2, 4]
    assert r["slots"] == [0, 0]                                   # one render fewer on card 0
    assert sorted(os.listdir(out / "frames")) == ["f_0001.png", "f_0003.png"]
    assert not list((out / "logs").glob("job_*.log")) and (out / "logs" / "oom_try0").is_dir()
    hist = json.load(open(G.history_path(str(out))))
    assert hist["S|gpu_final|1080x1920"]["oom_floor_mb"] == 23034 // 3 + 1
    assert G.oom_scan(str(out), [0, 0])["oom"] is False


def test_measure_and_calibrate(tmp_path, monkeypatch):
    out = _scene(tmp_path)
    (out / "gpu_log.csv").write_text("2026/12/01 10:00:00.000, 0, 500, 30, 0\n2026/12/01 10:00:10.000, 99, 9500, 70, 0\n")
    assert G.measure(str(out), slots=[0, 0]) == (4500, "card total / renders")
    (out / "gpu_apps.csv").write_text("123,4100\n124,4300\n")
    assert G.measure(str(out), slots=[0, 0]) == (4300, "per process")
    assert G.record(str(out), slots=[0, 0], gpu="NVIDIA L4") == 4300
    meta = {"quality": "gpu_final", "res": [1080, 1920], "vram_estimate_mb": 3200}
    G.calibrate(meta, str(out))                                    # the next build of the shot
    assert meta["vram_measured_mb"] == 4300 and meta["vram_estimate_at_measure"] == 3000
    assert G.shot_need(meta)[0] == round(4300 * 3200 / 3000)


def test_buildkey_compare(tmp_path, monkeypatch):
    scene = tmp_path / "scene.py"
    scene.write_text("def build(q, a): pass\n")
    mod = tmp_path / "helper.py"
    mod.write_text("X = 1\n")
    monkeypatch.setenv("WORLDKIT_BUILD_ENV", "TEX")
    monkeypatch.setenv("TEX", "4k")
    inp = buildkey.inputs(str(scene), ["--seg", "A"], "gpu_preview", [str(mod)])
    assert buildkey.compare(inp, str(scene), ["--seg", "A"], "gpu_preview") is None
    assert "args" in buildkey.compare(inp, str(scene), ["--seg", "B"], "gpu_preview")
    assert "quality" in buildkey.compare(inp, str(scene), ["--seg", "A"], "gpu_final")
    monkeypatch.setenv("TEX", "2k")
    assert "TEX" in buildkey.compare(inp, str(scene), ["--seg", "A"], "gpu_preview")
    monkeypatch.setenv("TEX", "4k")
    monkeypatch.setenv("WORLDKIT_MAX_JOBS", "3")                 # render-time only: still the same build
    assert buildkey.compare(inp, str(scene), ["--seg", "A"], "gpu_preview") is None
    mod.write_text("X = 2\n")
    assert "helper.py changed" in buildkey.compare(inp, str(scene), ["--seg", "A"], "gpu_preview")
    ind = buildkey.inputs(str(scene), [], "gpu_preview", [], independent=True)
    assert buildkey.compare(ind, str(scene), [], "gpu_final") is None      # opt-in: same build class
    assert buildkey.compare(ind, str(scene), [], "gpu_max") is not None
    every = buildkey.inputs(str(scene), [], "gpu_preview", [], independent="all")    # one build for every gpu_*
    for q in ("gpu_final", "gpu_max", "gpu_hero"):
        assert buildkey.compare(every, str(scene), [], q) is None, q
    assert buildkey.compare(every, str(scene), [], "final") is not None            # not the CPU qualities


def test_buildkey_reuse_at_a_final_lifts_the_preview_texture_cap(tmp_path):
    src, out = tmp_path / "preview" / "A", tmp_path / "final" / "A"
    src.mkdir(parents=True)
    (src / "scene.blend").write_bytes(b"blend")
    meta = {"quality": "gpu_preview", "res": [1080, 1920], "pattern": str(src / "frames" / "f_####"),
            "vram_estimate_mb": 9000, "vram_breakdown": {"textures_mb": 1100, "textures_uncapped_mb": 4200}}
    (src / "scene.json").write_text(json.dumps(meta))
    m = buildkey.link(str(src), str(out), "gpu_max")
    assert m["render_quality"] == "gpu_max" and m["vram_estimate_mb"] == 12100
    assert m["vram_breakdown"]["textures_mb"] == 4200


# ---------------------------------------------------------------- job.py with a fake Blender
FAKE = r'''#!/usr/bin/env python3
import fcntl, json, os, sys, time
st = os.environ["FAKE_STATE"]
a = sys.argv[1:]
def gate(kind):
    """Wait until calls.log has a line starting with each of $FAKE_GATE_<kind> ("A|B": both) (orders events without
    wall-clock timing)."""
    pat = os.environ.get("FAKE_GATE_" + kind)
    t0 = time.time()
    while pat and time.time() - t0 < 120:
        p = os.path.join(st, "calls.log")
        lines = open(p).read().splitlines() if os.path.exists(p) else []
        if all(any(line.startswith(q) for line in lines) for q in pat.split("|")):
            return
        time.sleep(0.05)
    if pat:
        log("GATE_TIMEOUT", kind)
def log(*x):
    with open(os.path.join(st, "calls.log"), "a") as fh:
        fh.write(" ".join(str(v) for v in x) + "\n")
def locked(fn):
    with open(os.path.join(st, "lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        return fn()
def table():
    p = os.path.join(st, "running.json")
    return json.load(open(p)) if os.path.exists(p) else {}
def save(t):
    json.dump(t, open(os.path.join(st, "running.json"), "w"))
    used, util = {}, {c: 0 for c in os.environ.get("FAKE_CARDS", "0").split(",")}
    for v in t.values():
        used[v["card"]] = used.get(v["card"], 0) + v["mb"]
        util[v["card"]] = max(util.get(v["card"], 0), v.get("util", 95))
    apps = {pid: v["mb"] for pid, v in t.items()}
    tmp = os.path.join(st, "smi.json.tmp")
    json.dump({"used": used, "util": util, "apps": apps}, open(tmp, "w"))
    os.replace(tmp, os.path.join(st, "smi.json"))
tail = a[a.index("--") + 1:] if "--" in a else []
if a[:1] == ["--task"]:                       # a GPU side task (TRELLIS, foley...) holding memory for a while
    name, mb, secs = a[1], int(a[2]), float(a[3])
    flag = os.path.join(st, "oom_" + name)
    if a[4:5] == ["oom_once"] and not os.path.exists(flag):
        open(flag, "w").close()
        log("TOOM", name, time.time())
        print("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
        sys.exit(1)
    me, card = str(os.getpid()), os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    locked(lambda: save(dict(table(), **{me: {"card": card, "mb": mb, "shot": name, "t": time.time(), "util": 60}})))
    log("TSTART", name, card, time.time())
    time.sleep(secs)
    gate("TASK_" + name)
    log("TEND", name, card, time.time())
    locked(lambda: save({k: v for k, v in table().items() if k != me}))
    sys.exit(0)
if tail[:1] == ["build"]:
    scene, out, quality, sargs = tail[1], tail[2], tail[3], tail[4:]
    log("BSTART", os.path.basename(out), quality, time.time())
    time.sleep(float(os.environ.get("FAKE_BUILD_S", "0.3")))
    gate("BUILD")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    sys.path.insert(0, os.environ["FAKE_REPO"] + "/scripts")
    import buildkey
    inp = buildkey.inputs(scene, sargs, quality, [])
    shot = os.path.basename(out)
    est = json.loads(os.environ.get("FAKE_EST", "{}")).get(shot)
    meta = {"scene": scene, "quality": quality, "args": sargs, "engine": "CYCLES", "res": [1080, 1920],
            "samples": 1, "build_s": 0, "frame_start": 1, "frame_end": int(os.environ.get("FAKE_FRAMES", "4")),
            "frame_step": 1, "fps": 30, "pattern": os.path.join(out, "frames", "f_####"),
            "build_inputs": inp, "build_key": buildkey.key(inp)}
    if est:
        meta.update(vram_estimate_mb=est, vram_breakdown={"textures_mb": est // 2, "film_mb": 200},
                    ram_estimate_mb=2000)
    open(os.path.join(out, "scene.blend"), "w").write("blend")
    json.dump(meta, open(os.path.join(out, "scene.json"), "w"))
    log("BUILD", shot, quality, time.time())
    print("BUILD {}")
    sys.exit(0)
blend = a[a.index("-y") + 1]
out = os.path.dirname(blend)
shot = os.path.basename(out)
meta = json.load(open(os.path.join(out, "scene.json")))
sys.path.insert(0, os.environ["FAKE_REPO"] + "/scripts")
import gpuplan
def opt(name, default=None):
    return tail[tail.index(name) + 1] if name in tail else default
assert tail[:1] == ["worker"], tail
k, wlog, level = int(opt("--id")), opt("--log"), int(opt("--level", "0"))
card = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
true = json.loads(os.environ.get("FAKE_TRUE", "{}")).get(shot) or meta.get("vram_estimate_mb") or 1000
factor = json.loads(os.environ.get("FAKE_DEGRADE", '{"1": 0.8, "2": 0.6, "3": 0.5}')).get(str(level), 1.0)
steady = int(true * factor)
peak = int(steady * float(os.environ.get("FAKE_PEAK", "1.0")))      # scene load: a transient peak, then steady
late = json.loads(os.environ.get("FAKE_LATE", "{}")).get(shot)      # memory that only shows up from frame 2 on
util = float(os.environ.get("FAKE_UTIL", "95"))
vram = int(os.environ.get("FAKE_VRAM_MB", "23034"))
me = str(os.getpid())
def reg(mb):
    def f():
        t = table()
        t[me] = dict(t.get(me, {"t": time.time()}), card=card, mb=mb, shot=shot, util=util)
        save(t)
    locked(f)
reg(peak)
log("START", shot, card, time.time(), me, level)
def over():
    t = table()
    order = sorted(t.items(), key=lambda kv: kv[1]["t"])
    tot = 0
    for pid, v in order:
        if v["card"] == card:
            tot += v["mb"]
        if pid == me:
            return tot > vram
    return False
def once(name):
    flag = os.path.join(st, "once_" + name)
    if os.path.exists(flag):
        return False
    open(flag, "w").close()
    return True
n_done = [0]
def render(f):
    p = gpuplan.frame_path(meta["pattern"], f)
    if os.environ.get("FAKE_CRASH") == f"{shot}:{f}" and once(f"crash_{shot}_{f}"):
        open(p, "w").write("half")                      # a crash in the middle of writing the frame
        log("CRASH", shot, f, me)
        os._exit(3)
    if os.environ.get("FAKE_GPU_GONE") == shot:          # the card disappeared: every render of this shot dies
        log("CRASH", shot, f, me)
        os._exit(1)
    if os.environ.get("FAKE_HANG") == f"{shot}:{f}" and once(f"hang_{shot}_{f}"):
        log("HANG", shot, f, me)
        time.sleep(1000)
    fs = float(os.environ.get("FAKE_FRAME_S", "0.25"))
    t0 = time.time()
    print(f"Fra:{f} Mem:10M (Peak 10M) | Time:00:00.01 | Mem:0.00M, Peak:0.00M | Scene, ViewLayer | Synchronizing object | x", flush=True)
    time.sleep(fs * 0.6)
    print(f"Fra:{f} Mem:10M (Peak 10M) | Time:00:{0.6 * fs:05.2f} | Mem:1M, Peak:1M | Scene, ViewLayer | Sample 1/1", flush=True)
    if late and n_done[0] >= 1:
        reg(late)
    time.sleep(fs * 0.4)
    print(f"Fra:{f} Mem:10M (Peak 10M) | Time:00:{fs:05.2f} | Mem:1M, Peak:1M | Scene, ViewLayer | Finished", flush=True)
    if locked(over):
        print("CUDA error: Out of memory in cuMemAlloc_v2(&device_pointer, size)", flush=True)
        print("Error: System is out of GPU memory", flush=True)
        open(p, "w").write("black")                     # Cycles may still save a black frame
        log("OOM", shot, f, me, level)
        return {}
    post = time.time()
    open(p, "w").write(f"png {shot} {f}" + (f" fallback {level}" if level else ""))
    print(f"Saved: '{p}'", flush=True)
    print(f"Time: 00:{time.time() - t0:05.2f} (Saving: 00:00.01)", flush=True)
    log("FRAME", shot, f, me, level)
    n_done[0] += 1
    if n_done[0] == 1 and not late:
        reg(steady)
    cs = os.environ.get("FAKE_CPU_SET", "")                 # "S1:6:99": rendering frame 6 of S1 saturates the CPU
    if cs and cs.split(":")[:2] == [shot, str(f)]:
        open(os.environ["WORLDKIT_FAKE_CPU"], "w").write(cs.split(":")[2])
    return {"pre": t0, "post": post, "write": time.time()}
rc = gpuplan.worker_loop(out, k, render, wlog, level)
gate("RENDER_END")
log("END", shot, card, time.time(), me)
locked(lambda: save({kk: v for kk, v in table().items() if kk != me}))
sys.exit(rc)
'''


@pytest.fixture
def fake(tmp_path):
    st = tmp_path / "state"
    st.mkdir()
    exe = tmp_path / "fakeblender"
    exe.write_text(FAKE)
    exe.chmod(0o755)

    def run(shots, *args, profile="L4", vram=None, est=None, true=None, manifest_extra=None, env_extra=None,
            frames=4, mode_args=()):
        m = {"name": "fk", "out": str(tmp_path / "out"), "quality": {"final": "gpu_final", "preview": "gpu_preview"},
             "shots": [dict({"scene": "scene.py", "frames": f"1-{frames}"}, **s) for s in shots]}
        m.update(manifest_extra or {})
        (tmp_path / "scene.py").write_text("def build(q, a): pass\n")
        (tmp_path / "job.json").write_text(json.dumps(m))
        prof = dict(G.PROFILES[profile]) if isinstance(profile, str) else profile
        if vram:
            prof["gpus"] = [dict(g, vram_mb=vram) for g in prof["gpus"]]
        (tmp_path / "hw.json").write_text(json.dumps(prof))
        cpu_default = tmp_path / "cpu_default"
        cpu_default.write_text("50")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("WORLDKIT_", "FAKE_"))}
        env.update({"BLENDER": str(exe), "FAKE_STATE": str(st), "FAKE_REPO": REPO, "FAKE_FRAMES": str(frames),
                    "WORLDKIT_HW_PROFILE": str(tmp_path / "hw.json"), "WORLDKIT_FAKE_SMI": str(st / "smi.json"),
                    "WORLDKIT_POLL_S": "0.2", "WORLDKIT_STAGGER_S": "0.1", "WORLDKIT_CTRL_TICK_S": "0.05",
                    "WORLDKIT_CODECHECK": "0",                     # tmp manifests are not git checkouts
                    "WORLDKIT_SMI_S": "0.05", "WORLDKIT_TELEMETRY_S": "0.2", "WORLDKIT_WORKER_HOLD_S": "0.4",
                    "WORLDKIT_WORKER_GAP_S": "0.2", "WORLDKIT_FAKE_CPU": str(cpu_default),
                    "FAKE_VRAM_MB": str(prof["gpus"][0]["vram_mb"] if prof["gpus"] else 10 ** 6),
                    "FAKE_EST": json.dumps(est or {}), "FAKE_TRUE": json.dumps(true or {}),
                    "PATH": "/usr/bin:/bin"})
        env["FAKE_CARDS"] = ",".join(str(g["index"]) for g in prof["gpus"]) or "0"
        (st / "smi.json").write_text(json.dumps({"used": {}, "util": {c: 0 for c in env["FAKE_CARDS"].split(",")}}))
        env.update(env_extra or {})
        run.env = env
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "job.py"), str(tmp_path / "job.json"),
                            *mode_args, *args], env=env, capture_output=True, text=True, timeout=300)
        calls = (st / "calls.log").read_text().splitlines() if (st / "calls.log").exists() else []
        return r, calls

    run.tmp = tmp_path
    return run


def intervals(calls):
    """shot -> (first START, last END) of its renders."""
    iv = {}
    for line in calls:
        p = line.split()
        if p[0] in ("START", "END"):
            a, b = iv.get(p[1], (1e18, 0))
            t = float(p[3])
            iv[p[1]] = (min(a, t), b) if p[0] == "START" else (a, max(b, t))
    return iv


def renders(calls):
    """[(start, end)] of every render process."""
    st, out = {}, []
    for line in calls:
        p = line.split()
        if p[0] == "START":
            st[p[4]] = float(p[3])
        elif p[0] == "END" and p[4] in st:
            out.append((st.pop(p[4]), float(p[3])))
    return out


def overlap(iv, x, y):
    return iv[x][0] < iv[y][1] and iv[y][0] < iv[x][1]


def report(fake, mode="final"):
    return (fake.tmp / "out" / mode / "JOB_REPORT.md").read_text()


def test_fake_auto_plan_printed_and_applied(fake):
    r, calls = fake([{"id": "S1"}, {"id": "S2"}, {"id": "S3"}], est={"S1": 5000, "S2": 5000, "S3": 5000},
                    frames=10, env_extra={"FAKE_FRAME_S": "0.4"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "== GPU plan (final): 1 x NVIDIA L4" in r.stdout
    assert "parallel shots: 2" in r.stdout and "up to 2 shots at once" in r.stdout
    rep = report(fake)
    assert "## GPU plan" in rep and "NVIDIA L4" in rep
    iv = intervals(calls)
    assert overlap(iv, "S1", "S2")                              # the plan ran two shots side by side
    started = re.findall(r"shot (S\d) \(gpu_final\) started: (\d) render", r.stdout)
    assert started and all(int(n) >= 1 for _, n in started)
    assert sum(1 for c in calls if c.startswith("BUILD")) == 3   # each shot built once (prebuild)
    assert "out of GPU memory" not in r.stdout


def test_fake_explicit_flags_override(fake):
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], "--jobs", "1", "--parallel-shots", "1",
                    est={"S1": 3000, "S2": 3000})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "parallel shots: 1 (explicit)" in r.stdout
    assert re.search(r"S1\s+\?\s+unknown\s+1\s+explicit", r.stdout)   # nothing built yet when the plan prints
    iv = intervals(calls)
    assert not overlap(iv, "S1", "S2")
    assert sum(1 for c in calls if c.startswith("START S1")) == 1   # exactly one render, no probe
    run_log = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "Parallel jobs: 1" in run_log


def test_fake_heavy_shots_never_overlap_on_16gb_budget(fake):
    # VRAM 18204 MiB -> budget 16384 (16 GB): heavy + heavy = 20 GB never fits, heavy + light = 14 GB does
    shots = [{"id": "H1", "weight": "heavy"}, {"id": "H2", "weight": "heavy"}, {"id": "L1", "weight": "light"}]
    r, calls = fake(shots, "--parallel-shots", "2", profile="T4", vram=18204,
                    true={"H1": 10240, "H2": 10240, "L1": 4096}, frames=14)
    assert r.returncode == 0, r.stdout + r.stderr
    iv = intervals(calls)
    assert not overlap(iv, "H1", "H2")
    assert overlap(iv, "H1", "L1")                              # the light shot went ahead of H2
    # the light shot starts ahead of a heavy one (built first: shortest build first; or H2 does not fit next to H1)
    assert re.search(r"shot L1 .*started: .*ahead of .*H2 \((building|not built yet|does not fit yet)\)", r.stdout)
    assert "label heavy" in r.stdout


def frames_of(fake, shot, mode="final"):
    d = fake.tmp / "out" / mode / shot / "frames"
    return {f.name: f.read_text() for f in sorted(d.glob("*.png"))}


def rendered(calls, shot):
    """frame -> number of times it was saved."""
    n = {}
    for c in calls:
        p = c.split()
        if p[0] == "FRAME" and p[1] == shot:
            n[int(p[2])] = n.get(int(p[2]), 0) + 1
    return n


def test_fake_oom_backoff_inside_a_shot(fake):
    # rung 1: an explicit 4 workers while each really needs 9 GB on a 23 GB card -> the 3rd and 4th run out of memory;
    # their frames are removed and re-queued, the card gets fewer workers, the survivors finish every frame
    r, calls = fake([{"id": "S1"}], "--jobs", "4", est={"S1": 3000}, true={"S1": 9000}, frames=24)
    assert r.returncode == 0, r.stdout + r.stderr
    oom = (fake.tmp / "out" / "final" / "S1" / "oom.txt").read_text()
    steps = [(int(a), int(b)) for a, b in re.findall(r"with (\d) render\(s\) on card 0 .*?→ (\d) render", oom)]
    assert steps and steps[0][0] >= 3 and all(b == a - 1 for a, b in steps), oom   # one worker less per event
    assert "need per render raised to 9000" in oom
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "Out of GPU memory" in rep and "missing | 24 / 24 / 0" in rep.replace("Frames wanted / done / missing",
                                                                               "missing")
    assert "## Events" in report(fake) and f"with {steps[0][0]} render(s)" in rep
    fr = frames_of(fake, "S1")
    assert len(fr) == 24 and all(v.startswith("png S1") for v in fr.values())     # no black frame kept
    assert all(n == 1 for n in rendered(calls, "S1").values()) and len(rendered(calls, "S1")) == 24
    hist = json.load(open(fake.tmp / "out" / "final" / "vram_history.json"))
    assert hist["S1|gpu_final|1080x1920"]["oom_floor_mb"] > 23034 // 4


def test_fake_oom_auto_memory_grows_after_start(fake):
    # auto: 4 workers fit by every reading at start (3 GB each), then each grows to 9 GB from its 2nd frame: the shot
    # backs off (cap per card, need raised to the observed peak) without stopping, and never re-adds past the cap
    r, calls = fake([{"id": "S1"}], est={"S1": 3000}, frames=30,
                    env_extra={"FAKE_LATE": json.dumps({"S1": 9000}), "FAKE_FRAME_S": "0.3"})
    assert r.returncode == 0, r.stdout + r.stderr
    out = fake.tmp / "out" / "final" / "S1"
    oom = (out / "oom.txt").read_text()
    assert "out of GPU memory with" in oom and "re-queued" in oom
    wk = json.load(open(out / "workers.json"))
    assert wk["need_mb"] >= 9000 and wk["missing"] == [] and wk["failed"] == []
    assert len(frames_of(fake, "S1")) == 30 and all(n == 1 for n in rendered(calls, "S1").values())


def test_fake_oom_ladder_degraded_frames(fake):
    # rung 2-3: one worker alone still runs out of memory (26 GB on a 23 GB card): each such frame is retried by a
    # fresh worker with a lighter fallback (texture limit 2048: 0.8 x in the fake); two frames at a level move the
    # rest of the shot to that fallback; the shot finishes, every frame recorded as degraded
    r, calls = fake([{"id": "S1"}], est={"S1": 3000}, true={"S1": 26000}, frames=6)
    assert r.returncode == 0, r.stdout + r.stderr
    out = fake.tmp / "out" / "final" / "S1"
    oom = (out / "oom.txt").read_text()
    assert "out of GPU memory with 1 render" in oom and "fallback 1 (texture limit 2048)" in oom
    assert "for the rest of the shot" in oom
    fr = frames_of(fake, "S1")
    assert len(fr) == 6 and all(v.endswith("fallback 1") for v in fr.values())
    rep = (out / "REPORT.md").read_text()
    assert "**Degraded frames** (6" in rep and "texture limit 2048" in rep
    jr = report(fake)
    assert "## Degraded frames" in jr and "| S1 | gpu_final | ok |" in jr
    assert all(n == 1 for n in rendered(calls, "S1").values())


def test_fake_oom_ladder_failed_frames_job_continues_and_rerender(fake):
    # rung 4: out of memory even at the last fallback (60 GB, 0.5 x = 30 GB > 23 GB): the frames are marked failed,
    # the next shot still renders, JOB_REPORT.md lists them with the exact command that re-renders only them
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], "--parallel-shots", "1", est={"S1": 3000, "S2": 1000},
                    true={"S1": 60000, "S2": 1000}, frames=4)
    assert r.returncode == 1
    assert "S1: out of GPU memory even with 1 render and every fallback: 4 frame(s) failed" in r.stdout
    jr = report(fake)
    assert "| S2 | gpu_final | ok |" in jr and "| S1 | gpu_final | FAILED (75) |" in jr
    assert "## Failed frames" in jr and "--frame-list 1,2,3,4" in jr
    oom = (fake.tmp / "out" / "final" / "S1" / "oom.txt").read_text()
    for lv in (1, 2, 3):
        assert f"fallback {lv}" in oom
    assert "failed even at fallback 3" in oom
    assert "**Failed frames** (4" in (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert len(frames_of(fake, "S2")) == 4
    # the exact command from the report, once the scene fits (here: the fake's true need lowered)
    import shlex
    cmd = next(line.strip() for line in jr.splitlines() if "--frame-list 1,2,3,4" in line)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WORLDKIT_", "FAKE_"))}
    env.update(fake.env, FAKE_TRUE=json.dumps({"S1": 3000}))
    rr = subprocess.run(shlex.split(cmd), env=env, capture_output=True, text=True, timeout=120)
    assert rr.returncode == 0, rr.stdout + rr.stderr
    fr = frames_of(fake, "S1")
    assert len(fr) == 4 and all(v == f"png S1 {i}" for i, v in zip(range(1, 5), fr.values()))


def test_fake_oom_between_shots_backs_off_lanes(fake):
    # estimates say 3 GB, each render really needs 13 GB: two shots side by side overflow a 23 GB L4
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], est={"S1": 3000, "S2": 3000}, true={"S1": 13000, "S2": 13000},
                    frames=6, env_extra={"FAKE_FRAME_S": "0.4"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "out of GPU memory next to other shots → at most 1 shot(s) at once" in r.stdout
    rep = report(fake)
    assert "re-queued" in rep and "| S1 | gpu_final | ok |" in rep and "| S2 | gpu_final | ok |" in rep
    for s in ("S1", "S2"):
        frames = list((fake.tmp / "out" / "final" / s / "frames").glob("*.png"))
        assert len(frames) == 6 and all(f.stat().st_size > 0 for f in frames)


def test_fake_build_reuse_across_modes(fake):
    env = {"WORLDKIT_PROBE": "0"}
    extra = {"env": {"TEX": "4k"}}
    r, calls = fake([{"id": "X"}], mode_args=("--look",), manifest_extra=extra, env_extra=env, est={"X": 2000})
    assert r.returncode == 0, r.stdout + r.stderr
    r, calls = fake([{"id": "X"}], mode_args=("--preview",), manifest_extra=extra, env_extra=env, est={"X": 2000})
    assert r.returncode == 0, r.stdout + r.stderr
    builds = [c for c in calls if c.startswith("BUILD")]
    assert len(builds) == 1                                      # preview reused look's build
    log = (fake.tmp / "out" / "preview" / "X" / "logs" / "run.log")
    text = log.read_text() if log.exists() else r.stdout
    assert "reused build from look/X" in text
    pm = json.load(open(fake.tmp / "out" / "preview" / "X" / "scene.json"))
    assert pm["pattern"].startswith(str(fake.tmp / "out" / "preview" / "X"))
    assert len(list((fake.tmp / "out" / "preview" / "X" / "frames").glob("*.png"))) > 0
    # the build env changes: no reuse
    import shutil
    shutil.rmtree(fake.tmp / "out" / "preview")
    r, calls = fake([{"id": "X"}], mode_args=("--preview",), manifest_extra={"env": {"TEX": "2k"}}, env_extra=env,
                    est={"X": 2000})
    assert r.returncode == 0, r.stdout + r.stderr
    assert len([c for c in calls if c.startswith("BUILD")]) == 2
    text = (fake.tmp / "out" / "preview" / "X" / "logs" / "prebuild.log").read_text() \
        if (fake.tmp / "out" / "preview" / "X" / "logs" / "prebuild.log").exists() else r.stdout
    assert "no reuse: look/X: env TEX: '4k' then, '2k' now" in text + r.stdout


def test_task_card_and_idle_meter():
    h = hw("L4")                                                 # budget 21191
    assert G.task_card(4096, h, {}, {}, {}, {}) == 0
    assert G.task_card(4096, h, {0: 18000}, {}, {}, {}) is None   # live memory says no
    assert G.task_card(4096, h, {}, {}, {0: 3 * 5750}, {}) is None   # running renders' estimates say no
    assert G.task_card(4096, h, {}, {}, {}, {}, next_need=3450, next_want=4) == 0     # 17095 left: 4 x 3450 fit
    assert G.task_card(4096, h, {}, {}, {}, {0: 4096}, next_need=3450, next_want=4) is None   # 2nd would block
    assert G.task_card(4096, hw("2xT4"), {0: 9000}, {}, {}, {}) == 1                  # the card with most room
    m = G.IdleMeter(pct=30, hold_s=20)
    m.feed(0, {0: 10})
    assert not m.idle(0, 19)
    m.feed(19, {0: 12})
    assert m.idle(0, 20)
    m.feed(21, {0: 80})
    assert not m.idle(0, 41)


def test_fake_gpu_tasks_fill_idle_windows_only(fake):
    """Ordered by events (calls.log order), not wall time: the fake build waits until 'small' has started, 'small'
    runs until the renders have started, and the renders finish only after 'small' ended. So there is an idle window
    (the build, until 'small' keeps the GPU busy), a window where 'medium' fits in memory but the GPU is busy (the
    renders), and the end of the run. A running task counts as GPU load (60 %), so tasks do not pile up."""
    fb = str(fake.tmp / "fakeblender")
    (fake.tmp / "queue.d").mkdir()
    (fake.tmp / "queue.d" / "extra.json").write_text(json.dumps({"cmd": f"{fb} --task extra 1024 0.2", "vram_gb": 1}))
    tasks = [{"id": "small", "cmd": f"{fb} --task small 4096 0.2 oom_once", "vram_gb": 4, "priority": 2},
             {"id": "medium", "cmd": f"{fb} --task medium 4096 0.2", "vram_gb": 4, "priority": 1},
             {"id": "huge", "cmd": f"{fb} --task huge 19968 0.2", "vram_gb": 19.5},
             {"id": "after_huge", "cmd": f"{fb} --task after_huge 1024 0.2", "vram_gb": 1, "after": "huge"},
             {"id": "toobig", "cmd": f"{fb} --task toobig 1024 0.2", "vram_gb": 40}]
    r, calls = fake([{"id": "S1"}], "--queue", f"{fb} --task cli 2048 0.2",
                    est={"S1": 3000}, frames=16, manifest_extra={"gpu_tasks": tasks},
                    env_extra={"FAKE_BUILD_S": "0", "FAKE_FRAME_S": "0.3", "WORLDKIT_PROBE": "0",
                               "WORLDKIT_TASK_IDLE_S": "0.4", "WORLDKIT_TASK_VRAM_GB": "2",
                               "FAKE_GATE_BUILD": "TSTART small", "FAKE_GATE_TASK_small": "START S1",
                               "FAKE_GATE_RENDER_END": "TEND small"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not [c for c in calls if c.startswith("GATE_TIMEOUT")], calls   # every window really happened

    def first(prefix):
        return next(i for i, c in enumerate(calls) if c.startswith(prefix))

    def last(prefix):
        return max(i for i, c in enumerate(calls) if c.startswith(prefix))
    build, first_render, last_render = first("BUILD S1"), first("START S1"), last("END S1")
    # idle window: the first try (out of memory) and its retry both ran while the shot was still building
    assert first("TOOM small") < first("TSTART small") < build < first_render
    for t in ("medium", "cli", "extra", "huge"):              # nothing else started while small or renders ran
        assert first("TSTART " + t) > last_render
    # busy window: 'small' ended while the renders ran, so 'medium' fitted in memory, yet it waited for the end
    assert first_render < first("TEND small") < last_render < first("TSTART medium")
    assert last_render < first("TSTART huge") < first("TEND huge") < first("TSTART after_huge")
    # renders first: while renders were pending, running tasks never held more than budget - 4 renders
    budget = 23034 - max(1536, 0.1 * 23034)
    limit = budget - 4 * 3000 * 1.15
    held, mb = {}, {"small": 4096, "medium": 4096, "cli": 2048, "extra": 1024, "huge": 19968, "after_huge": 1024}
    medium_fitted_while_busy = False
    for i, c in enumerate(calls[:last_render]):
        p = c.split()
        if p[0] == "TSTART":
            held[p[1]] = mb[p[1]]
        elif p[0] == "TEND":
            held.pop(p[1], None)
        assert sum(held.values()) <= limit, (c, held)
        if i > first_render and sum(held.values()) + mb["medium"] <= limit:
            medium_fitted_while_busy = True
    assert medium_fitted_while_busy                           # so 'medium' waited because the GPU was busy
    assert "Parallel jobs: 4" in (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert sum(1 for c in calls if c.startswith("START S1")) == 4             # the renders were never squeezed
    rep = report(fake)
    assert "## GPU tasks" in rep
    assert re.search(r"\| small \| manifest \| 4 GB \| 0 \| ok after a retry", rep)
    assert re.search(r"\| extra \| queue.d \|.*\| ok", rep) and re.search(r"\| queue1 \| --queue \|.*\| ok", rep)
    assert re.search(r"\| toobig \|.*not run: needs 40 GB", rep)


# ---------------------------------------------------------------- elastic parallelism (GPU load driven)
def test_elastic_grows_on_idle_gpu_and_shrinks_on_saturated_cpu():
    e = G.Elastic(target=85, hold=10, cpu_high=92)
    e.feed(0, {0: 20}, 0.5)
    assert e.step(5) == 0                                        # not idle long enough
    e.feed(10, {0: 30}, 0.5)
    assert e.step(10) == 1 and e.boost == 1                      # 10 s under 85 %, CPU fine: +1
    e.feed(15, {0: 30}, 0.5)
    assert e.step(15) == 0                                       # at most one step per hold
    for t in range(16, 22):                                      # GPU busy for real (mean over the window > 85 %)
        e.feed(t, {0: 95}, 0.5)
    assert e.step(21) == 0                                       # GPU busy: no growth
    e.feed(30, {0: 40}, 0.97)
    e.feed(41, {0: 40}, 0.97)
    assert e.step(41) == -1 and e.boost == 0                     # CPU saturated for 10 s: -1
    assert e.step(60, can_grow=False) == 0
    e2 = G.Elastic(target=85, hold=1)
    e2.feed(0, {}, None)
    e2.feed(5, {}, None)
    assert e2.step(5) == 0                                       # no utilisation readings: never grows


def test_cpu_meter_reads_proc_stat_and_fake(tmp_path, monkeypatch):
    m = G.CpuMeter()
    m.sample()
    b = m.sample()
    assert b is None or 0.0 <= b <= 1.0
    f = tmp_path / "cpu"
    f.write_text("40")
    monkeypatch.setenv("WORLDKIT_FAKE_CPU", str(f))
    assert G.CpuMeter().sample() == pytest.approx(0.4)


def test_fake_elastic_runs_more_renders_than_cores_allow_when_gpu_idles(fake):
    """4 cores / 2 per render = 2 renders by the static rule; the GPU stays at 0 % and the CPU at 40 %: the job adds
    render slots and shots until every shot runs at once."""
    prof = dict(G.PROFILES["L4"], cpu_cores=4)
    cpu = fake.tmp / "cpu"
    cpu.write_text("40")
    shots = [{"id": f"S{i}"} for i in range(1, 6)]
    r, calls = fake(shots, profile=prof, est={s["id"]: 3000 for s in shots}, frames=30,
                    env_extra={"FAKE_FRAME_S": "0.15", "WORLDKIT_ADAPT_S": "0.4", "WORLDKIT_FAKE_CPU": str(cpu),
                               "WORLDKIT_PROBE": "0"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "+1 render slot" in r.stdout
    rs = renders(calls)
    peak = max(sum(1 for a, b in rs if a <= t < b) for t, _ in rs)
    assert peak > 2, r.stdout[-4000:]


def test_fake_elastic_holds_when_cpu_saturated(fake):
    prof = dict(G.PROFILES["L4"], cpu_cores=4)
    cpu = fake.tmp / "cpu"
    cpu.write_text("99")
    shots = [{"id": f"S{i}"} for i in range(1, 5)]
    r, calls = fake(shots, profile=prof, est={s["id"]: 3000 for s in shots}, frames=20,
                    env_extra={"FAKE_FRAME_S": "0.1", "WORLDKIT_ADAPT_S": "0.3", "WORLDKIT_FAKE_CPU": str(cpu),
                               "WORLDKIT_PROBE": "0"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "+1 render slot" not in r.stdout
    rs = renders(calls)
    assert max(sum(1 for a, b in rs if a <= t < b) for t, _ in rs) <= 2


# ---------------------------------------------------------------- frame queue (claims)
def _queue(tmp_path, n=20):
    out = tmp_path / "shot"
    (out / "frames").mkdir(parents=True)
    (out / "scene.json").write_text(json.dumps({"pattern": str(out / "frames" / "f_####")}))
    return out, G.FrameQueue.setup(str(out), list(range(1, n + 1)), str(out / "frames" / "f_####"))


def _claimer(out, k, res):
    q = G.FrameQueue(out)
    got = []
    while True:
        f = q.claim(k)
        if f is None:
            break
        open(q.path(f), "w").write(f"png {f}")
        q.done(f, {"frame": f, "worker": k})
        got.append(f)
    res.put(got)


def test_queue_claims_each_frame_exactly_once(tmp_path):
    import multiprocessing as mp
    out, q = _queue(tmp_path, 300)
    ctx = mp.get_context("fork")
    res = ctx.Queue()
    ps = [ctx.Process(target=_claimer, args=(str(out), k, res)) for k in range(8)]
    for p in ps:
        p.start()
    got = [res.get(timeout=60) for _ in ps]
    for p in ps:
        p.join()
    allf = [f for g in got for f in g]
    assert sorted(allf) == list(range(1, 301))                  # none twice, none lost
    assert sum(1 for g in got if g) > 1                          # really shared between workers
    assert q.counts()["done"] == 300 and not q.claims()


def test_queue_skips_done_and_requeues_stale_claims(tmp_path):
    out, q = _queue(tmp_path, 6)
    (out / "frames" / "f_0001.png").write_text("png")            # on disk: never rendered again
    (out / "frames" / "f_0002.png").write_text("")               # empty placeholder of a crash: removed by setup
    q = G.FrameQueue.setup(str(out), list(range(1, 7)), str(out / "frames" / "f_####"))
    assert not (out / "frames" / "f_0002.png").exists()
    dead = subprocess.Popen(["true"])
    dead.wait()
    qd = out / "queue"
    (qd / "claim_2").write_text(json.dumps({"pid": dead.pid, "host": q.host, "worker": 9, "t": 0}))       # dead
    (qd / "claim_3").write_text(json.dumps({"pid": os.getpid(), "host": q.host, "worker": 8, "t": 0}))    # alive
    (qd / "claim_4").write_text(json.dumps({"pid": 1, "host": "other-box", "worker": 7, "t": 0}))         # fresh, far
    (qd / "claim_5").write_text(json.dumps({"pid": 1, "host": "other-box", "worker": 6, "t": 0}))
    os.utime(qd / "claim_5", (1, 1))                                                                     # timed out
    q2 = G.FrameQueue(str(out))
    got = []
    while True:
        f = q2.claim(0)
        if f is None:
            break
        got.append(f)
    assert got == [2, 5, 6]                                      # dead and timed-out claims re-queued
    assert q2.counts()["claimed"] == 5 and q2.counts()["unclaimed"] == 0
    q2.drop(2)                                                   # an out-of-memory frame: output removed, re-queued
    assert q2.claim(0) == 2
    lv = {"base": 0, "frames": {6: 1}, "failed": [5]}
    q2.set_levels(lv)
    for f in (2, 6):
        q2.release(f)
    q3 = G.FrameQueue(str(out))
    assert q3.claim(0) == 2 and q3.claim(0) is None and q3.claim(1, level=1) == 6   # levels and failed respected


def test_worker_loop_render_errors(tmp_path):
    """A render that raises (bpy.ops turns an error report into RuntimeError): out of memory -> exit 75, anything else
    -> exit 1; either way the frame is re-queued and nothing half-written stays."""
    out, q = _queue(tmp_path, 3)
    log = tmp_path / "w.log"
    log.write_text("")

    def oom(f):
        open(q.path(f), "w").write("black")
        raise RuntimeError("Error: System is out of GPU memory")
    assert G.worker_loop(str(out), 0, oom, str(log)) == G.OOM_EXIT
    assert q.counts()["unclaimed"] == 3 and not (out / "frames" / "f_0001.png").exists()

    def boom(f):
        raise RuntimeError("Error: CUDA illegal address")
    assert G.worker_loop(str(out), 1, boom, str(log)) == 1
    assert q.counts()["unclaimed"] == 3 and not q.claims()

    def good(f):
        open(q.path(f), "w").write(f"png {f}")
        return {"pre": time.time(), "post": time.time(), "write": time.time()}
    assert G.worker_loop(str(out), 2, good, str(log)) == 0
    recs = q.records()
    assert [r["frame"] for r in recs] == [1, 2, 3] and recs[0]["first"] and not recs[1]["first"]
    assert {"prep_s", "render_s", "save_s", "total_s"} <= set(recs[0])
    assert q.read_state(2)["state"] == "exit" and q.read_state(2)["frames_done"] == 3


def test_frame_path_and_list():
    assert G.frame_path("/x/f_####", 7) == "/x/f_0007.png"
    assert G.frame_path("/x/f_##_v", 7) == "/x/f_07_v.png"
    assert G.frame_path("/x/f_", 7) == "/x/f_0007.png"
    assert G.frame_list({"frame_step": 2}, 1, 9) == [1, 3, 5, 7, 9]
    assert G.frame_list({"frame_step": 2}, 1, 9, 4) == [1, 5, 9]


# ---------------------------------------------------------------- governor (workers of running shots)
def _shot(sid="S", n=1, state="rendering", card=0, **kv):
    d = {"id": sid, "fixed": False, "workers": [{"card": card, "state": state, "mb": 3000} for _ in range(n)],
         "unclaimed": 20, "need_mb": 9000, "steady_mb": 3000, "peak_mb": 3500, "ram_mb": 2000, "cap": {},
         "settled_t": 0}
    d.update(kv)
    return d


def _gov(samples, cpu=0.4, **kv):
    g = G.Governor(target=85, hold=10, cpu_high=92, gap=0, **kv)
    for t in range(0, 11):
        g.feed(t, {0: samples}, cpu)
    return g


def test_governor_adds_on_idle_gpu_with_measured_room():
    h = hw("L4")
    g = _gov(40)
    a = g.decide(10, [_shot()], h, {0: 3000}, 29000)
    assert a["action"] == "add" and a["card"] == 0 and "measured" in a["why"]
    # bursty utilisation (0 / 99 between frames): the MEAN decides, not the last sample
    g = G.Governor(target=85, hold=10, gap=0)
    for t in range(0, 11):
        g.feed(t, {0: 99 if t % 3 == 0 else 0}, 0.3)
    assert g.decide(10, [_shot()], h, {0: 3000}, 29000)["action"] == "add"


@pytest.mark.parametrize("why,shots,live,util,cpu,ram", [
    ("gpu busy", [_shot()], {0: 3000}, 95, 0.4, 29000),
    ("vram", [_shot(peak_mb=9000, steady_mb=8000)], {0: 12000}, 40, 0.4, 29000),     # 20731 - 12000 < 9000 + 1000
    ("cpu now", [_shot()], {0: 3000}, 40, 0.95, 29000),
    ("cpu projected", [_shot(n=2)], {0: 6000}, 40, 0.70, 29000),                    # 70 % x 3/2 > 92 %
    ("ram", [_shot()], {0: 3000}, 40, 0.4, 5000),                                    # 5000 - 4096 < 2000
    ("loading", [_shot(state="loading")], {0: 3000}, 40, 0.4, 29000),
    ("few frames", [_shot(unclaimed=1)], {0: 3000}, 40, 0.4, 29000),
    ("oom cap", [_shot(cap={"0": 1})], {0: 3000}, 40, 0.4, 29000),
    ("fixed", [_shot(fixed=True)], {0: 3000}, 40, 0.4, 29000),
    ("ramping", [_shot(ramping=True)], {0: 3000}, 40, 0.4, 29000),
])
def test_governor_does_not_add(why, shots, live, util, cpu, ram):
    a = _gov(util, cpu).decide(10, shots, hw("L4"), live, ram)
    assert a is None or a["action"] != "add", (why, a)


def test_governor_window_and_stops():
    h = hw("L4")
    g = G.Governor(target=85, hold=10, gap=0)
    g.feed(0, {0: 10}, 0.3)
    g.feed(5, {0: 10}, 0.3)
    assert g.decide(5, [_shot()], h, {0: 3000}, 29000) is None          # window not full yet
    g = _gov(40, cpu=0.97)
    a = g.decide(10, [_shot("A", n=3, unclaimed=30), _shot("B", n=2, unclaimed=4)], h, {0: 15000}, 29000)
    assert a["action"] == "stop" and a["shot"] == "B" and "CPU" in a["why"]   # the shot that needs it least
    for t in range(11, 30):
        g.feed(t, {0: 40}, 0.3)
    assert g.decide(30, [_shot("A", n=3), _shot("B", n=1)], h, {0: 12000}, 29000) is None   # cool-down ceiling
    g = _gov(40)
    a = g.decide(10, [_shot("A", n=3)], h, {0: 22500}, 29000)           # above VRAM - margin / 2
    assert a["action"] == "stop" and "VRAM tight" in a["why"]
    assert _gov(40).decide(10, [_shot("A", n=1)], h, {0: 22500}, 29000) is None   # never below one worker
    assert G.Governor(hold=1, gap=0).decide(5, [_shot()], h, {0: 0}) is None     # no readings: never adds


# ---------------------------------------------------------------- observability
LOG = """Fra:30 Mem:9171.76M (Peak 9416.96M) | Time:00:02.49 | Mem:7775.86M, Peak:7775.86M | Scene, ViewLayer | Initializing
Fra:30 Mem:9205.95M (Peak 9416.96M) | Time:00:06.30 | Mem:7775.86M, Peak:7775.86M | Scene, ViewLayer | Waiting for render to start
Fra:30 Mem:9205.95M (Peak 9416.96M) | Time:00:06.41 | Mem:7775.86M, Peak:7775.86M | Scene, ViewLayer | Sample 1/32
Fra:30 Mem:9225.88M (Peak 9416.96M) | Time:00:09.34 | Mem:7776.52M, Peak:7788.39M | Scene, ViewLayer | Finished
Fra:30 Mem:9225.88M (Peak 9416.96M) | Time:00:09.34 | Compositing
"""


def test_frame_phases_from_blender_status_lines():
    p = G.frame_phases(LOG, 30)
    assert p == {"sync_s": 6.41, "trace_s": 2.93, "engine_s": 9.34}
    assert G.frame_phases(LOG, 31) == {}


def test_frame_phases_count_geometry_bvh_rebuilds():
    """Shot E, 2026-12-04: static houses and terrain tiles were rebuilt every frame (2925 a frame)."""
    log = ("Fra:1114 Mem:7362.01M (Peak 7960.93M) | Time:00:10.01 | Mem:1894.13M, Peak:2494.83M | Scene, ViewLayer | "
           "Updating Geometry BVH house07_beam 31/2925 | Building BVH\n"
           "Fra:1114 Mem:7362.01M (Peak 7960.93M) | Time:00:12.50 | Mem:1894.13M, Peak:2494.83M | Scene, ViewLayer | "
           "Updating Geometry BVH valley_E_3_4 1200/2925 | Building BVH\n"
           "Fra:1114 Mem:7362.01M (Peak 7960.93M) | Time:00:24.00 | Mem:1894.13M, Peak:2494.83M | Scene, ViewLayer | "
           "Sample 1/48\n"
           "Fra:1114 Mem:7362.01M (Peak 7960.93M) | Time:00:25.00 | Mem:1894.13M, Peak:2494.83M | Scene, ViewLayer | "
           "Finished\n")
    assert G.frame_phases(log, 1114) == {"sync_s": 24.0, "trace_s": 1.0, "engine_s": 25.0, "bvh_n": 2925}


def test_telemetry_rows_cpu_ram_and_dots(tmp_path, monkeypatch):
    smi = tmp_path / "smi.json"
    smi.write_text(json.dumps({"used": {"0": 9500}, "util": {"0": 42.0}}))
    monkeypatch.setenv("WORLDKIT_FAKE_SMI", str(smi))
    monkeypatch.setenv("LC_ALL", "fr_FR.UTF-8")                  # a comma-decimal locale changes nothing
    rows = G.telemetry_rows(0.375)
    assert len(rows) == 1
    cols = [c.strip() for c in rows[0].split(",")]
    assert len(cols) == 8 and cols[1:5] == ["42", "9500", "0.00", "0"] and cols[5] == "37.5"
    assert int(cols[6]) > 0 and int(cols[7]) > 0
    log = tmp_path / "gpu_log.csv"
    log.write_text("\n".join(rows) + "\n2026/12/01 10:00:00.000, 0, 500, 30, 0\n")
    r = G.read_gpu_log(str(log))
    assert r[0]["cpu"] == 37.5 and r[0]["mem"] == 9500 and r[1]["cpu"] is None      # old 5-column lines still read


def test_report_timing_verdict_and_timeline(tmp_path):
    out, q = _queue(tmp_path, 4)
    for f in range(1, 5):
        (out / "frames" / f"f_{f:04d}.png").write_text("png")
        q.done(f, {"frame": f, "worker": f % 2, "total_s": 30.0 if f < 3 else 10.0, "first": f < 3, "prep_s": 0.1,
                   "sync_s": 4.0, "trace_s": 3.0, "comp_s": 0.5, "save_s": 0.4})
    (out / "workers.json").write_text(json.dumps({"start": 1, "max": 2, "end": 2, "events": [
        {"t": 0.0, "event": "start worker 0 on card 0: first worker", "workers": 1},
        {"t": 31.0, "event": "+1 worker: GPU 30 % < 85 %", "workers": 1},
        {"t": 31.0, "event": "start worker 1 on card 0: target 2", "workers": 2}], "steady_mb": 7800,
        "peak_mb": 9500, "need_mb": 9216, "need_source": "label 9 GB", "degraded": {}, "failed": []}))
    txt = G.write_report(str(out), 1, 4, 1, None, 60, "gpu_preview", 70)
    assert "Parallel jobs: 2 at most (started with 1, ended with 2)" in txt
    assert "steady (median, first frame excluded) | 10.0 s" in txt and "scene load + frame, median) | 30.0 s" in txt
    assert "| scene sync (CPU) | 4.00 |" in txt and "| path tracing + denoise (GPU) | 3.00 |" in txt
    assert "CPU-bound" in txt and "## Workers" in txt and "+1 worker: GPU 30 %" in txt
    assert "steady 7800 MiB, peak 9500 MiB" in txt


# ---------------------------------------------------------------- dynamic workers with the fake Blender
def starts_after_first_frame(calls, shot):
    first = next(i for i, c in enumerate(calls) if c.startswith(f"FRAME {shot}"))
    return [c for c in calls[first:] if c.startswith(f"START {shot}")]


def test_fake_workers_added_mid_shot_when_gpu_idles(fake):
    """The label says 12 GB (1 render fits at start), the first worker measures 3 GB steady and the GPU sits at
    30 %: workers join the RUNNING shot one by one, each claiming the next free frames."""
    cpu = fake.tmp / "cpu"
    cpu.write_text("30")                                         # 30 % with one worker: 60 % projected with two
    r, calls = fake([{"id": "S1"}], est={"S1": 12000}, true={"S1": 3000}, frames=60,
                    env_extra={"FAKE_UTIL": "30", "FAKE_FRAME_S": "0.15", "WORLDKIT_FAKE_CPU": str(cpu)})
    assert r.returncode == 0, r.stdout + r.stderr
    late = starts_after_first_frame(calls, "S1")
    assert len(late) >= 1, calls[:20]                            # added while the shot was rendering
    assert all(n == 1 for n in rendered(calls, "S1").values()) and len(rendered(calls, "S1")) == 60
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "+1 worker: GPU 30 % < 85 %" in rep and "measured per worker" in rep
    assert "started with 1" in rep and "## Per-frame timing" in rep
    wk = json.load(open(fake.tmp / "out" / "final" / "S1" / "workers.json"))
    assert wk["max"] >= 2 and wk["steady_mb"] == 3000


def test_fake_no_workers_added_when_vram_tight(fake):
    r, calls = fake([{"id": "S1"}], est={"S1": 12000}, true={"S1": 12000}, frames=20,
                    env_extra={"FAKE_UTIL": "30", "FAKE_FRAME_S": "0.1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum(1 for c in calls if c.startswith("START S1")) == 1
    assert "+1 worker" not in (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()


def test_fake_no_workers_added_when_cpu_saturated(fake):
    cpu = fake.tmp / "cpu"
    cpu.write_text("97")
    r, calls = fake([{"id": "S1"}], est={"S1": 12000}, true={"S1": 3000}, frames=20,
                    env_extra={"FAKE_UTIL": "30", "FAKE_FRAME_S": "0.1", "WORLDKIT_FAKE_CPU": str(cpu)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum(1 for c in calls if c.startswith("START S1")) == 1


def test_fake_cpu_saturation_lets_workers_exit_after_their_frame(fake):
    """4 workers start (3 GB each fit), then the CPU saturates at frame 10: workers are asked to stop and exit after
    their current frame, never below one; every frame is still rendered exactly once."""
    cpu = fake.tmp / "cpu"
    cpu.write_text("40")
    r, calls = fake([{"id": "S1"}], est={"S1": 3000}, frames=60,
                    env_extra={"FAKE_UTIL": "95", "FAKE_FRAME_S": "0.1", "WORLDKIT_FAKE_CPU": str(cpu),
                               "FAKE_CPU_SET": "S1:10:99"})
    assert r.returncode == 0, r.stdout + r.stderr
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "stop worker" in rep and "CPU 99 %" in rep
    assert all(n == 1 for n in rendered(calls, "S1").values()) and len(rendered(calls, "S1")) == 60


def test_fake_explicit_jobs_never_grow(fake):
    r, calls = fake([{"id": "S1"}], "--jobs", "2", est={"S1": 3000}, frames=30,
                    env_extra={"FAKE_UTIL": "10", "FAKE_FRAME_S": "0.1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum(1 for c in calls if c.startswith("START S1")) == 2


def test_fake_job_adds_workers_to_running_shots(fake):
    """Two shots side by side (job.py governs): both start small from their 9 GB estimates; measured at 3 GB with an
    idle GPU, job.py adds workers to the running shots."""
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], est={"S1": 8000, "S2": 8000}, true={"S1": 3000, "S2": 3000},
                    frames=60, env_extra={"FAKE_UTIL": "20", "FAKE_FRAME_S": "0.15"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.search(r"shot S\d: \+1 worker on card 0", r.stdout), r.stdout[-3000:]
    assert "+1 worker on card 0" in report(fake)
    assert any(starts_after_first_frame(calls, s) for s in ("S1", "S2"))
    for s in ("S1", "S2"):
        assert len(rendered(calls, s)) == 60 and all(n == 1 for n in rendered(calls, s).values())


def test_fake_crash_requeues_its_frame(fake):
    r, calls = fake([{"id": "S1"}], "--jobs", "2", est={"S1": 3000}, frames=12,
                    env_extra={"FAKE_CRASH": "S1:5"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(c.startswith("CRASH S1 5") for c in calls)
    n = rendered(calls, "S1")
    assert sorted(n) == list(range(1, 13)) and all(v == 1 for v in n.values())
    assert frames_of(fake, "S1")["f_0005.png"] == "png S1 5"        # the half-written frame was replaced
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "Worker crashes 1" in rep
    rows = [ln for ln in rep.splitlines() if re.match(r"\| [\d.]+ \| (start worker|worker \d+ failed)", ln)]
    fail = next(i for i, ln in enumerate(rows) if "failed" in ln)
    assert any(ln.rstrip(" |").endswith("| 2") for ln in rows[fail + 1:] if "start worker" in ln), rows
    # one crash, then a frame finished: the shot is trusted again, back to 2 workers


def test_fake_hang_watchdog_kills_and_requeues(fake):
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=6,
                    env_extra={"FAKE_HANG": "S1:3", "WORLDKIT_HANG_S": "1.5"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(c.startswith("HANG S1 3") for c in calls)
    assert sorted(rendered(calls, "S1")) == list(range(1, 7))
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "no log output and no frame for 1.5 s" in rep and "hangs killed 1" in rep


def test_fake_rerun_resumes(fake):
    """A re-run of the same command: frames on disk are skipped, a dead worker's claim is re-queued."""
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=8)
    assert r.returncode == 0, r.stdout + r.stderr
    out = fake.tmp / "out" / "final" / "S1"
    for f in (3, 7):
        (out / "frames" / f"f_{f:04d}.png").unlink()
    (out / "frames" / "f_0008.png").write_text("")                # a crash's empty placeholder
    dead = subprocess.Popen(["true"])
    dead.wait()
    import socket
    (out / "queue" / "claim_7").write_text(json.dumps({"pid": dead.pid, "host": socket.gethostname(), "t": 0}))
    (fake.tmp / "state" / "calls.log").unlink()
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=8)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(rendered(calls, "S1")) == [3, 7, 8]
    assert "already on disk" in (out / "logs" / "run.log").read_text() if (out / "logs" / "run.log").exists() \
        else True


def test_fake_job_report_has_the_gpu_load_over_the_run(fake):
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=4,
                    env_extra={"WORLDKIT_TELEMETRY_S": "0.1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "## GPU over the run" in report(fake)


def test_fake_frames_of_an_older_build_are_not_resumed(fake):
    """A scene built again (code changed): frames and passes rendered from the older build are removed and rendered
    again, never kept by the resume (2026-12-03: a preview had rendered day-old scenes)."""
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=6)
    assert r.returncode == 0, r.stdout + r.stderr
    out = fake.tmp / "out" / "final" / "S1"
    (out / "passes" / "depth").mkdir(parents=True, exist_ok=True)
    (out / "passes" / "depth" / "f_0001.png").write_text("old")
    import time as _t
    old = _t.time() - 3600
    for p in list((out / "frames").glob("*.png")) + [out / "passes" / "depth" / "f_0001.png"]:
        os.utime(p, (old, old))
    (out / "scene.blend").unlink()                                  # the next run builds it again
    (fake.tmp / "state" / "calls.log").unlink()
    r, calls = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=6)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(rendered(calls, "S1")) == [1, 2, 3, 4, 5, 6]
    assert not (out / "passes" / "depth" / "f_0001.png").exists()
    logs = r.stdout + ((out / "logs" / "run.log").read_text() if (out / "logs" / "run.log").exists() else "")
    assert "older build of this scene" in logs


def test_fake_outputs_identical_whatever_the_worker_count(fake):
    r, _ = fake([{"id": "S1"}], "--jobs", "1", est={"S1": 3000}, frames=16)
    assert r.returncode == 0
    one = frames_of(fake, "S1")
    import shutil
    shutil.rmtree(fake.tmp / "out")
    r, calls = fake([{"id": "S1"}], est={"S1": 3000}, frames=16, env_extra={"FAKE_UTIL": "20"})
    assert r.returncode == 0
    assert len({c.split()[4] for c in calls if c.startswith("START S1")}) > 1     # really several workers
    assert frames_of(fake, "S1") == one and len(one) == 16


def test_fake_gpu_gone_shot_ends_job_goes_on(fake):
    """Every worker of S1 dies (a card that disappeared, a driver gone): after WORLDKIT_WORKER_RETRIES the shot stops
    starting workers, its frames are listed with the re-render command, and the next shot still renders."""
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], "--parallel-shots", "1", est={"S1": 3000, "S2": 3000}, frames=4,
                    env_extra={"FAKE_GPU_GONE": "S1", "WORLDKIT_WORKER_RETRIES": "2"})
    assert r.returncode == 1
    jr = report(fake)
    assert "| S1 | gpu_final | FAILED (1) |" in jr and "| S2 | gpu_final | ok |" in jr
    assert "## Failed frames" in jr and "--frame-list 1,2,3,4" in jr
    assert len(frames_of(fake, "S2")) == 4 and not frames_of(fake, "S1")
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    # A loaded machine may start a 2nd worker before the 1st dies (not a retry): judge the events, not the count.
    ev = [("start" if "| start worker" in ln else "fail") for ln in rep.splitlines()
          if re.match(r"\| [\d.]+ \| (start worker|worker \d+ failed)", ln)]
    starts = sum(1 for c in calls if c.startswith("START S1"))
    first_fail = ev.index("fail")
    assert ev.count("start") == starts and ev.count("fail") == starts           # every worker of S1 died
    after = ev[first_fail:]
    assert 1 <= after.count("start") <= 2                                       # at most 2 retries after a crash
    third = [i for i, e in enumerate(ev) if e == "fail"][2]
    assert "start" not in ev[third:]                                            # crashes > retries: no more
    running = 0                                                                 # suspect (no frame since a crash):
    for i, e in enumerate(ev):                                                  # each retry starts alone
        running += 1 if e == "start" else -1
        assert not (e == "start" and i > first_fail and running > 1), ev
    assert "Missing frames** (4)" in rep and f"Worker crashes {starts}" in rep


def test_fake_gpu_task_placeholders(fake):
    """{repo} {project} {manifest_dir} {out} are filled in every task command (manifest, queue.d, --queue) and in
    "after"; shell variables still pass through."""
    (fake.tmp / "queue.d").mkdir()
    probe = 'test -f {repo}/scripts/job.py && echo "{repo}|{project}|{manifest_dir}|{out}|$HOME" > {out}/%s.txt'
    (fake.tmp / "queue.d" / "qd.json").write_text(json.dumps({"cmd": probe % "qd", "vram_gb": 1}))
    tasks = [{"id": "gen", "cmd": "{project}/fakeblender --task gen 512 0.1 && " + probe % "gen", "vram_gb": 1}]
    r, calls = fake([{"id": "S1"}], "--queue", probe % "cli", est={"S1": 2000}, frames=2,
                    manifest_extra={"gpu_tasks": tasks, "after": "echo {repo} > {out}/after.txt"})
    assert r.returncode == 0, r.stdout + r.stderr
    out = fake.tmp / "out" / "final"
    for name in ("gen", "qd", "cli"):
        repo, project, mdir, o, home = (out / f"{name}.txt").read_text().strip().split("|")
        assert (repo, project, mdir, o) == (REPO, str(fake.tmp), str(fake.tmp), str(out)) and home == os.environ["HOME"]
    assert any(c.startswith("TSTART gen") for c in calls)            # {project}/fakeblender really ran
    assert (out / "after.txt").read_text().strip() == REPO
    assert re.search(r"\| gen \| manifest \|.*\| ok", report(fake))


def test_elastic_judges_bursty_utilisation_by_its_mean():
    e = G.Elastic(target=85, hold=10, cpu_high=92)
    for k in range(12):                                       # 0 % / 99 % every other sample: mean ~50 %
        e.feed(k, {0: 99.0 if k % 2 else 0.0}, 0.5)
    assert e.step(11) == 1
    e2 = G.Elastic(target=85, hold=10, cpu_high=92)
    for k in range(12):                                       # busy for real: mean ~95 %
        e2.feed(k, {0: 99.0 if k % 3 else 88.0}, 0.5)
    assert e2.step(11) == 0


def job_mem_total_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024 ** 2
    return 16.0


def test_fake_builds_run_in_parallel(fake):
    """Previews render few frames: building scenes is most of the job, so several build at once (cores/2, RAM)."""
    prof = dict(G.PROFILES["L4"], cpu_cores=8)
    shots = [{"id": f"S{i}"} for i in range(1, 6)]
    r, calls = fake(shots, profile=prof, est={s["id"]: 3000 for s in shots}, frames=2,
                    env_extra={"FAKE_BUILD_S": "1.0", "FAKE_FRAME_S": "0.05", "WORLDKIT_PROBE": "0"})
    assert r.returncode == 0, r.stdout + r.stderr
    ev = sorted(((float(p[3]), 1 if p[0] == "BSTART" else -1) for p in (c.split() for c in calls)
                 if p[0] in ("BSTART", "BUILD")), key=lambda e: (e[0], e[1]))
    live = peak = 0
    for _, d in ev:
        live += d
        peak = max(peak, live)
    # 8 cores / 2 = 4, RAM (this machine's total - 8 GB) / 6 GB default peak: at least 3 on a 30 GB machine
    want = min(4, max(1, int((job_mem_total_gb() - 8.0) // 6.0)))
    assert peak >= min(3, want), f"builds overlapped at most {peak} (cap {want})"


def test_fake_builds_never_exceed_ram(fake):
    """A build's peak RAM bigger than half the machine: one build at a time (2026-12-02: 4 builds filled 29 GB)."""
    prof = dict(G.PROFILES["L4"], cpu_cores=16)
    shots = [{"id": f"S{i}"} for i in range(1, 5)]
    r, calls = fake(shots, profile=prof, est={s["id"]: 3000 for s in shots}, frames=2,
                    env_extra={"FAKE_BUILD_S": "0.8", "FAKE_FRAME_S": "0.05", "WORLDKIT_PROBE": "0",
                               "WORLDKIT_BUILD_RAM_GB": "1000"})
    assert r.returncode == 0, r.stdout + r.stderr
    ev = sorted(((float(p[3]), 1 if p[0] == "BSTART" else -1) for p in (c.split() for c in calls)
                 if p[0] in ("BSTART", "BUILD")), key=lambda e: (e[0], e[1]))
    live = peak = 0
    for _, d in ev:
        live += d
        peak = max(peak, live)
    assert peak <= 1, f"{peak} builds at once with a 1000 GB build peak"


def test_fake_build_only_builds_every_shot_and_renders_nothing(fake):
    shots = [{"id": f"S{i}"} for i in range(1, 5)]
    r, calls = fake(shots, "--build-only", est={s["id"]: 3000 for s in shots}, frames=2, mode_args=("--preview",),
                    env_extra={"FAKE_BUILD_S": "0.5", "WORLDKIT_PROBE": "0"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum(1 for c in calls if c.startswith("BUILD ")) == 4      # every shot built once
    assert not any(c.startswith("START") for c in calls)            # nothing rendered
    assert "4/4 built" in r.stdout


def _w(pid, card=0):
    return {"p": type("P", (), {"pid": pid})(), "card": card}


def test_worker_memory_when_each_process_reads_as_the_card_total():
    """2026-12-04, Vast container: two renders at 11702 MiB each, the card at 11809 in all. Each render is the card's
    rise shared between them, not 11.7 GB (which kept a third render out of 12 GB free)."""
    per = G.worker_mb([_w(6434), _w(6982)], {6434: 11702, 6982: 11702}, {0: 11809}, {0: 9})
    assert per == {6434: 5900, 6982: 5900, "inflated": [0]}


def test_worker_memory_of_a_lone_render_reading_twice_the_card():
    """2026-12-04, shot E on a Vast 4090: the only render read 22,050 MiB for the whole run while the card used
    11,080 (Cycles: 8,014 peak). One process is inflated too: the second worker never started otherwise."""
    per = G.worker_mb([_w(42742)], {42742: 22050}, {0: 11080}, {0: 437})
    assert per == {42742: 10643, "inflated": [0]}                                 # the card's rise, no log
    per = G.worker_mb([_w(42742)], {42742: 22050}, {0: 11080}, {0: 437}, lambda w: 8014 + 600)
    assert per == {42742: 8614, "inflated": [0]}                                  # its Blender log wins


def test_worker_memory_kept_when_the_numbers_add_up():
    per = G.worker_mb([_w(1), _w(2), _w(3, card=1)], {1: 5000, 2: 6000, 3: 9000}, {0: 11200, 1: 9100}, {})
    assert per == {1: 5000, 2: 6000, 3: 9000}
    assert G.worker_mb([_w(1)], {1: 11702}, {0: 11809}, {}) == {1: 11702}       # one render: its number is right
    assert G.worker_mb([_w(1), _w(2)], {1: 11702, 2: 11702}, {}, {}) == {1: 11702, 2: 11702}   # no card reading


def test_worker_memory_from_the_blender_log_when_a_lone_render_reads_as_the_card(tmp_path):
    """F alone in its shot next to C and G: nvidia-smi gave it the card's 23 GB; its log says what Cycles holds."""
    log = tmp_path / "job_0.log"
    log.write_text("Fra:30 Mem:9225.88M (Peak 9416.96M) | Time:00:09.34 | Mem:7176.52M, Peak:7188.39M | Scene\n"
                   "Fra:31 Mem:9225.88M (Peak 9416.96M) | Time:00:02.10 | Mem:7576.52M, Peak:7788.39M | Scene\n")
    assert G.log_gpu_mb(str(log)) == 7788 + 600
    assert G.log_gpu_mb(str(tmp_path / "none.log")) is None
    f = _w(7)
    f["log"] = str(log)
    apps = {7: 23400, 8: 23400, 9: 23400}                                        # F, and two renders of other shots
    per = G.worker_mb([f], apps, {0: 23400}, {0: 0}, lambda w: G.log_gpu_mb(w["log"]))
    assert per == {7: 8388, "inflated": [0]}
    assert G.worker_mb([f], apps, {0: 23400}, {0: 0})[7] == 7800                 # no log yet: a third of the rise


def test_oom_floor_counts_only_the_room_the_shot_had():
    """2026-12-04: F ran out with 1 render next to C and G (16 GB of theirs): a floor of 24 GB then ran F alone."""
    assert G.oom_floor_mb(24564, 16000, 1) == 8565
    assert G.oom_floor_mb(23034, 0, 3) == 23034 // 3 + 1


def test_governor_waits_for_a_stopping_worker_before_stopping_another():
    """2026-12-04, shot G: 3 renders filled the 24 GB card; a 2nd stop came 6 s after the 1st, while the 1st still
    held its memory, and G went on with 1 render where 2 fitted."""
    h = hw("L4")
    s = _shot("G", n=2)
    s["workers"].append({"card": 0, "state": "stopping", "mb": 8000})
    assert _gov(40).decide(10, [s], h, {0: 22500}, 29000) is None
    a = _gov(40).decide(10, [_shot("G", n=2)], h, {0: 22500}, 29000)   # once it is gone, still tight: one less
    assert a["action"] == "stop"
