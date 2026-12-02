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


def test_tune_reuse(tmp_path):
    out = _scene(tmp_path)
    (out / "scene.blend").write_text("")
    os.utime(out / "scene.blend", (1, 1))
    (out / "tune.txt").write_text("jobs 1: ...\n→ 3 parallel job(s)\n")
    assert G.tune_reuse(str(out), 4) == 3
    assert G.tune_reuse(str(out), 2) is None                     # no longer fits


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
    json.dump({"used": used, "util": util}, open(os.path.join(st, "smi.json"), "w"))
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
pat = a[a.index("-o") + 1] if "-o" in a else meta["pattern"]
s, e = int(a[a.index("-s") + 1]), int(a[a.index("-e") + 1])
j = int(a[a.index("-j") + 1]) if "-j" in a else 1
card = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
mb = json.loads(os.environ.get("FAKE_TRUE", "{}")).get(shot) or meta.get("vram_estimate_mb") or 1000
vram = int(os.environ.get("FAKE_VRAM_MB", "23034"))
me = str(os.getpid())
locked(lambda: save(dict(table(), **{me: {"card": card, "mb": mb, "shot": shot, "t": time.time()}})))
log("START", shot, card, time.time(), me)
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
rc = 0
for f in range(s, e + 1, j):
    p = pat.replace("####", f"{f:04d}") + ".png"
    if os.path.exists(p):
        continue
    open(p, "w").close()
    print(f"Fra:{f} Mem:10M | Synchronizing object", flush=True)
    time.sleep(float(os.environ.get("FAKE_FRAME_S", "0.25")))
    if locked(over):
        print("CUDA error: Out of memory in cuMemAlloc_v2(&device_pointer, size)", flush=True)
        print("Error: System is out of GPU memory", flush=True)
        break
    open(p, "w").write("png")
    print(f"Saved: '{p}'", flush=True)
gate("RENDER_END")
log("END", shot, card, time.time(), me)
locked(lambda: save({k: v for k, v in table().items() if k != me}))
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
        env = {k: v for k, v in os.environ.items() if not k.startswith(("WORLDKIT_", "FAKE_"))}
        env.update({"BLENDER": str(exe), "FAKE_STATE": str(st), "FAKE_REPO": REPO, "FAKE_FRAMES": str(frames),
                    "WORLDKIT_HW_PROFILE": str(tmp_path / "hw.json"), "WORLDKIT_FAKE_SMI": str(st / "smi.json"),
                    "WORLDKIT_POLL_S": "0.2", "WORLDKIT_STAGGER_S": "0.1",
                    "FAKE_VRAM_MB": str(prof["gpus"][0]["vram_mb"] if prof["gpus"] else 10 ** 6),
                    "FAKE_EST": json.dumps(est or {}), "FAKE_TRUE": json.dumps(true or {}),
                    "PATH": "/usr/bin:/bin"})
        env["FAKE_CARDS"] = ",".join(str(g["index"]) for g in prof["gpus"]) or "0"
        (st / "smi.json").write_text(json.dumps({"used": {}, "util": {c: 0 for c in env["FAKE_CARDS"].split(",")}}))
        env.update(env_extra or {})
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
                    true={"H1": 10240, "H2": 10240, "L1": 4096}, frames=6)
    assert r.returncode == 0, r.stdout + r.stderr
    iv = intervals(calls)
    assert not overlap(iv, "H1", "H2")
    assert overlap(iv, "H1", "L1")                              # the light shot went ahead of H2
    assert re.search(r"shot L1 .*started: .*ahead of H2", r.stdout)
    assert "label heavy" in r.stdout


def test_fake_oom_backoff_inside_a_shot(fake):
    # the estimate lies (3 GB) while each render really needs 9 GB: 4 renders on 23 GB -> the 3rd and 4th run out
    # of memory; the 2 survivors keep going, the frames the others were on are removed and rendered again
    r, calls = fake([{"id": "S1"}], "--parallel-shots", "1", est={"S1": 3000}, true={"S1": 9000}, frames=24,
                    env_extra={"WORLDKIT_PROBE": "0"})
    assert r.returncode == 0, r.stdout + r.stderr
    oom = (fake.tmp / "out" / "final" / "S1" / "oom.txt").read_text()
    assert "with 4 render(s)" in oom and "→ 3 render(s)" in oom
    rep = (fake.tmp / "out" / "final" / "S1" / "REPORT.md").read_text()
    assert "Out of GPU memory" in rep and "finished with 3" in rep and "missing | 24 / 24 / 0" in rep.replace(
        "Frames wanted / done / missing", "missing")
    assert "## Events" in report(fake) and "out of GPU memory with 4" in report(fake)
    frames = list((fake.tmp / "out" / "final" / "S1" / "frames").glob("*.png"))
    assert len(frames) == 24 and all(f.stat().st_size > 0 for f in frames)
    hist = json.load(open(fake.tmp / "out" / "final" / "vram_history.json"))
    assert hist["S1|gpu_final|1080x1920"]["oom_floor_mb"] > 23034 // 4


def test_fake_oom_with_one_render_stops_the_shot(fake):
    r, calls = fake([{"id": "S1"}, {"id": "S2"}], "--parallel-shots", "1", est={"S1": 3000, "S2": 1000},
                    true={"S1": 30000, "S2": 1000}, env_extra={"WORLDKIT_PROBE": "0"})
    assert r.returncode == 1
    assert "S1: out of GPU memory even with 1 render: stopped" in r.stdout
    assert "| S2 | gpu_final | ok |" in report(fake)
    assert "| S1 | gpu_final | FAILED (75) |" in report(fake)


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
                    est={"S1": 3000}, frames=8, manifest_extra={"gpu_tasks": tasks},
                    env_extra={"FAKE_BUILD_S": "0", "FAKE_FRAME_S": "0.05", "WORLDKIT_PROBE": "0",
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
    e.feed(21, {0: 95}, 0.5)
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
