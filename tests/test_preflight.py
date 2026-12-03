"""scripts/preflight.py: every check on small fake projects (good and broken job.json / reel.json), no Blender, no
numpy, no GPU. Blender, pytest and the tool Pythons are faked through preflight.run; tool folders, parked envs and
Kokoro files live in tmp dirs."""
import json
import os
import stat
import sys
import zipfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import preflight as P  # noqa: E402

SCENE = '''import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import helper  # noqa: E402,F401
FPS = 30
SPANS = dict(A=(0.0, 2.0), B=(2.0, 4.0))
TEX = os.path.join(os.path.dirname(HERE), "assets", "tex.png")
VERSION = "v2"
CACHE = os.environ.get("X_CACHE") or os.path.join(os.path.dirname(HERE), "cache")


def build(quality, args):
    if os.environ.get("NIGHT") == "1":
        import nightsky  # noqa: F401   (a branch most builds never take)
    return None
'''


class FakeRun:
    """Stands in for subprocess: Blender --version / the GPU probe / builds, pytest, `python -c import ...`."""

    def __init__(self, blender="Blender 4.5.17 LTS", gpu='["OPTIX", ["NVIDIA L4"]]', py_ok=True, pytest_rc=0,
                 on_build=None):
        self.blender, self.gpu, self.py_ok, self.pytest_rc, self.on_build = blender, gpu, py_ok, pytest_rc, on_build
        self.calls = []

    def __call__(self, cmd, timeout=None, env=None, cwd=None):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        if "--version" in cmd:
            return (0, self.blender + "\n") if self.blender else (1, "boom")
        if "--python-expr" in cmd:
            return 0, f"Blender quit\nPREFLIGHT_GPU {self.gpu}\n"
        if "pytest" in cmd:
            return self.pytest_rc, ("12 passed in 3.1s" if self.pytest_rc == 0 else
                                    "FAILED tests/test_x.py::test_y - assert 1\n1 failed, 11 passed in 3.2s")
        if "-c" in cmd:
            return (0, "") if self.py_ok else (1, "ModuleNotFoundError: No module named 'kokoro_onnx'")
        if "build" in cmd:
            i = cmd.index("build")
            return self.on_build(cmd[i + 2], cmd) if self.on_build else (0, "")
        return 0, ""


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith(("WORLDKIT_", "REEL_")) or k in ("BLENDER", "CONDA_EXE"):
            monkeypatch.delenv(k, raising=False)
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("WORLDKIT_CODECHECK", "0")                   # tmp jobs are not git checkouts (test_codecheck.py)
    monkeypatch.setenv("WORLDKIT_TOOLS", str(tools))
    monkeypatch.setenv("WORLDKIT_PARKED", str(tmp_path / "parked"))
    ff = tmp_path / "bin" / "ffmpeg"
    ff.parent.mkdir()
    ff.write_text("#!/bin/sh\n")
    bl = tmp_path / "bin" / "blender"
    bl.write_text("#!/bin/sh\n")
    for f in (ff, bl):
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("WORLDKIT_FFMPEG", str(ff))
    monkeypatch.setenv("BLENDER", str(bl))
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "kokoro-v1.0.onnx").write_bytes(b"x")
    with zipfile.ZipFile(voices / "voices-v1.0.bin", "w") as z:
        z.writestr("bm_george.npy", b"x")
        z.writestr("af_heart.npy", b"x")
    monkeypatch.setenv("REEL_VOICES", str(voices))
    monkeypatch.setattr(P, "conda_env_python", lambda name: None)
    monkeypatch.setattr(P, "run", FakeRun())
    P._CACHE.pop("make_bundle", None)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) if not isinstance(data, str) else data)
    return str(path)


def job_data(**over):
    j = {"name": "t", "type": "test", "out": "out/t", "quality": {"preview": "gpu_preview", "final": "gpu_final"},
         "env": {"WORLDKIT_PASSES": "1"},
         "shots": [{"id": "A", "scene": "../blender/scene.py", "args": ["--seg", "A"], "frames": "0-59", "vram_gb": 6},
                   {"id": "B", "scene": "../blender/scene.py", "args": ["--seg", "B"], "frames": "60-119",
                    "vram_gb": 6, "weight": "medium"}],
         "bundle": {"root": "../..", "prefix": "proj", "out": "proj/out_build/b.tar.gz",
                    "files": ["proj/blender/*.py", "proj/gpu/job.json", "proj/cache/agents_v2.blend"],
                    "dirs": ["proj/assets"], "exclude": ["*/__pycache__/*"]}}
    j.update(over)
    return j


def reel_data(**over):
    r = {"name": "t", "fps": 30, "size": [1080, 1920], "out_dir": "out_reel",
         "voice": {"speed": [1.0, 1.2, 0.04]},
         "segments": [{"seg": "A", "span": [0, 2], "out": {"type": "cut"}}, {"seg": "B", "span": [2, 4]}],
         "shots": [{"id": "a", "seg": "A", "dur": 2.0, "voice": [0.1, "A short line here."]},
                   {"id": "b", "seg": "B", "dur": 2.0, "voice": [0.1, "Another short line."]}],
         "music": {"bpm": 100, "progression": [{"name": "Dm", "bass": 38, "pad": [50, 53, 57], "arp": [62, 65, 69]}],
                   "curves": {"pad": [[0, 0.5], ["b.end", 0.2]]}, "layers": [{"type": "pad"}]},
         "sound": {"sources": {"thud": {"procedural": "thud"}}, "cues": [{"sound": "thud", "at": "b+0.5"}]},
         "continuity": {"reference": "A", "classes": {"ground": 1.0}, "sequences": [["A", "B"]]}}
    r.update(over)
    return r


@pytest.fixture
def project(tmp_path):
    """A good project: proj/{blender/scene.py, helper.py, nightsky.py, assets/tex.png, cache/agents_v1|2.blend,
    gpu/job.json, reel.json}. make(job=..., reel=..., scene=...) rewrites pieces; returns (job path, spec path)."""
    root = tmp_path / "proj"

    def make(job=None, reel=None, scene=SCENE):
        write(root / "blender" / "scene.py", scene)
        write(root / "blender" / "helper.py", "X = 1\n")
        write(root / "blender" / "nightsky.py", "Y = 2\n")
        (root / "assets").mkdir(parents=True, exist_ok=True)
        (root / "assets" / "tex.png").write_bytes(b"png")
        (root / "cache").mkdir(exist_ok=True)
        (root / "cache" / "agents_v1.blend").write_bytes(b"1")
        (root / "cache" / "agents_v2.blend").write_bytes(b"2")
        jp = write(root / "gpu" / "job.json", job if job is not None else job_data())
        sp = write(root / "reel.json", reel if reel is not None else reel_data())
        return jp, sp
    make.root = root
    return make


def run_pf(jp, sp=None, **kw):
    rep, ctx, path = P.preflight(jp, sp, **kw)
    return rep


def st(rep, check):
    return rep.status(check)


def why(rep, check):
    return " | ".join(r["reason"] for r in rep.find(check))


# ====================================================================== the good project
def test_good_project_is_go_and_writes_the_report(project):
    jp, sp = project()
    rep, ctx, path = P.preflight(jp, sp)
    fails = rep.of(status=P.FAIL)
    assert rep.go, fails
    assert not rep.of(status=P.WARN), rep.of(status=P.WARN)
    for check in ("manifest", "shot A", "shot B", "quality presets", "frames vs timing", "bundle section", "reel.json",
                  "post fragments", "shots / segments", "voice a", "voice b", "voice engine", "music", "sound cues",
                  "continuity", "completeness", "make_bundle --list", "licences", "blender", "ffmpeg",
                  "kokoro models", "voice python", "tool envs", "disk (frames)", "disk (bundle)"):
        assert st(rep, check) == P.PASS, (check, rep.find(check))
    assert st(rep, "pytest suite") == P.SKIP and st(rep, "headless build") == P.SKIP
    assert st(rep, "cycles gpu") == P.SKIP and st(rep, "video.yaml") == P.SKIP
    assert path == os.path.join(os.path.dirname(jp), "out", "t", "PREFLIGHT.md")
    md = open(path).read()
    assert "**GO**" in md and "| frames vs timing | PASS |" in md
    data = json.load(open(os.path.join(os.path.dirname(path), "preflight.json")))
    assert data["go"] is True and data["counts"]["FAIL"] == 0 and len(data["checks"]) == len(rep.rows)


def test_main_exit_codes_and_out(project, tmp_path):
    jp, sp = project()
    out = tmp_path / "rep" / "PF.md"
    assert P.main([jp, "--spec", sp, "--out", str(out)]) == 0
    assert out.exists() and (tmp_path / "rep" / "PF.json").exists()
    bad = job_data()
    bad["shots"][0]["quality"] = {"final": "gpu_ultra"}
    jp, sp = project(job=bad)
    assert P.main([jp, "--spec", sp, "--out", str(out)]) == 1
    assert "**NO-GO**" in out.read_text() and "## Blockers" in out.read_text()


def test_spec_found_next_to_or_above_the_job(project):
    jp, sp = project()
    assert P.Ctx(jp).spec_path == sp                         # proj/reel.json, the job is in proj/gpu/


# ====================================================================== 1. engine
def test_engine_tests_flag(project, monkeypatch):
    jp, sp = project()
    assert st(run_pf(jp, sp), "pytest suite") == P.SKIP
    assert st(run_pf(jp, sp, tests=True), "pytest suite") == P.PASS
    monkeypatch.setattr(P, "run", FakeRun(pytest_rc=1))
    rep = run_pf(jp, sp, tests=True)
    assert st(rep, "pytest suite") == P.FAIL and "1 failed" in why(rep, "pytest suite")


# ====================================================================== 2. job.json
def shot_fail(project, mutate, check="shot A", expect=P.FAIL, contains=None):
    j = job_data()
    mutate(j)
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    assert st(rep, check) == expect, rep.find(check)
    if contains:
        assert contains in why(rep, check), why(rep, check)
    return rep


@pytest.mark.parametrize("mutate,check,expect,contains", [
    (lambda j: j["shots"][0].update(scene="../blender/nope.py"), "shot A", P.FAIL, "not found"),
    (lambda j: j["shots"][0].update(frames="0..59"), "shot A", P.FAIL, "expected \"A-B\""),
    (lambda j: j["shots"][0].update(frames="59-0"), "shot A", P.FAIL, "start after end"),
    (lambda j: j["shots"][0].update(vram_gb=200), "shot A", P.FAIL, "more than any card"),
    (lambda j: j["shots"][0].update(vram_gb=-1), "shot A", P.FAIL, "positive"),
    (lambda j: j["shots"][0].update(weight="huge"), "shot A", P.FAIL, "heavy, medium or light"),
    (lambda j: j["shots"][0].update(weight="heavy", vram_gb=3), "shot A", P.WARN, "does not match"),
    (lambda j: j["shots"][0].pop("vram_gb"), "shot A", P.WARN, "no vram_gb"),
    (lambda j: j["shots"][0].update(args="--seg A"), "shot A", P.FAIL, "args must be a list"),
    (lambda j: j["shots"][0].update(jobs=0), "shot A", P.FAIL, "jobs must be"),
    (lambda j: j["shots"][0].update(sceen="x"), "shot A", P.WARN, "unknown keys"),
    (lambda j: j["shots"][1].update(id="A"), "shot A (#2)", P.FAIL, "duplicate id"),
    (lambda j: j["shots"][0].update(quality={"final": "gpu_ultra"}), "quality presets", P.FAIL, "gpu_ultra"),
    (lambda j: j.update(quality={"final": "nope"}), "quality presets", P.FAIL, "quality.final"),
    (lambda j: j["shots"][0].update(frames="0-99"), "frames vs timing", P.FAIL, "A 0-99 vs 0-59"),
    (lambda j: j["shots"][0].update(frames="0-60"), "frames vs timing", P.WARN, "off by 1-2"),
    (lambda j: j.update(after="python3 x.py {out} {name}"), "after", P.FAIL, "{name}"),
    (lambda j: j.update(after="python3 x.py {out}/final {repo}"), "after", P.PASS, None),
    (lambda j: j.update(results={"extra": "x"}), "results", P.FAIL, "list of folders"),
    (lambda j: j.update(results={"extra": ["../made_later"], "auto_pack": True}), "results", P.PASS, "does not exist yet"),
    (lambda j: j.update(parallel_shots=-2), "parallel_shots", P.FAIL, "positive integer"),
    (lambda j: j.update(env={"A": [1]}), "env", P.FAIL, "scalar"),
    (lambda j: j.update(shotz=[]), "manifest keys", P.WARN, "did you mean 'shots'"),
    (lambda j: j["bundle"]["files"].append("proj/nothing/*.py"), "bundle section", P.FAIL, "no match"),
    (lambda j: j["bundle"]["dirs"].append("proj/missing_dir"), "bundle section", P.FAIL, "dirs missing"),
    (lambda j: j["bundle"].update(root="../../../nowhere_at_all"), "bundle section", P.FAIL, "does not exist"),
    (lambda j: j["bundle"].update(privat=[]), "bundle section", P.WARN, "did you mean 'private'"),
    (lambda j: j.pop("bundle"), "bundle section", P.WARN, "no \"bundle\" section"),
])
def test_job_checks(project, mutate, check, expect, contains):
    shot_fail(project, mutate, check, expect, contains)


def test_job_unreadable_and_empty(project, tmp_path):
    jp, sp = project()
    open(jp, "w").write("{not json")
    rep = run_pf(jp, sp)
    assert st(rep, "manifest") == P.FAIL and not rep.go
    rep = shot_fail(project, lambda j: j.update(shots=[]), "shots", P.FAIL)
    assert "non-empty" in why(rep, "shots")


def test_scene_without_build_function(project):
    jp, sp = project(scene="SPANS = {}\n")
    rep = run_pf(jp, sp)
    assert st(rep, "shot A") == P.FAIL and "defines no build" in why(rep, "shot A")


def test_spans_followed_through_an_alias(project, tmp_path):
    scene = SCENE.replace("SPANS = dict(A=(0.0, 2.0), B=(2.0, 4.0))", "import story as ST\nSPANS = ST.SPANS")
    jp, sp = project(scene=scene)
    write(project.root / "blender" / "story.py", "SPANS = {'A': (0.0, 2.0), 'B': (2.0, 4.0)}\n")
    spans, fps = P.scan_spans(str(project.root / "blender" / "scene.py"))
    assert spans == {"A": (0.0, 2.0), "B": (2.0, 4.0)} and fps == 30
    assert st(run_pf(jp, sp), "frames vs timing") == P.PASS


def test_frames_from_reel_segments_without_spans(project):
    scene = SCENE.replace("SPANS = dict(A=(0.0, 2.0), B=(2.0, 4.0))", "")
    jp, sp = project(scene=scene)
    rep = run_pf(jp, sp)
    assert st(rep, "frames vs timing") == P.PASS and "reel" not in why(rep, "frames vs timing")
    r = reel_data()
    r["segments"][1]["span"] = [2, 5]
    r["shots"][1]["dur"] = 3.0
    jp, sp = project(reel=r, scene=scene)
    rep = run_pf(jp, sp)
    assert st(rep, "frames vs timing") == P.FAIL and "reel.json segment B" in why(rep, "frames vs timing")


def test_spans_vs_reel_segments_disagree(project):
    r = reel_data()
    r["segments"][0]["span"] = [0, 2.5]
    jp, sp = project(reel=r)
    assert st(run_pf(jp, sp), "SPANS vs reel.json") == P.WARN


def test_gpu_task_checks(project):
    rep = shot_fail(project, lambda j: j.update(gpu_tasks=[{"id": "t1", "cmd": "bash ../nope.sh", "vram_gb": 4}]),
                    "gpu_task t1", P.FAIL, "not found")
    rep = shot_fail(project, lambda j: j.update(gpu_tasks=[{"id": "t1", "cmd": f"bash {REPO}/scripts/gen3d.sh a b",
                                                            "after": "t0"}]), "gpu_task t1", P.FAIL, "no such task")
    # {repo} works only when scripts/job.py fills it: the check reads job.py, so it follows the engine
    expect = P.PASS if P._task_substitutes() else P.FAIL
    shot_fail(project, lambda j: j.update(gpu_tasks=[{"id": "t1", "cmd": "bash {repo}/scripts/gen3d.sh a b",
                                                      "vram_gb": 8}]), "gpu_task t1", expect)
    shot_fail(project, lambda j: j.update(gpu_tasks=[{"id": "t1", "cmd": f"bash {REPO}/scripts/gen3d.sh a b",
                                                      "vram_gb": 8}]), "gpu_task t1", P.PASS)
    shot_fail(project, lambda j: j.update(gpu_tasks=[{"id": "t1"}]), "gpu_task t1", P.FAIL, "no cmd")
    shot_fail(project, lambda j: j.update(gpu_tasks={"id": "x"}), "gpu_tasks", P.FAIL)


def test_queue_d_tasks_are_checked(project):
    jp, sp = project()
    write(project.root / "gpu" / "queue.d" / "a.json", {"id": "qa", "cmd": "bash ../missing.sh"})
    write(project.root / "gpu" / "queue.d" / "b.json", "{oops")
    rep = run_pf(jp, sp)
    assert st(rep, "gpu_task qa") == P.FAIL and "queue.d/a.json" in why(rep, "gpu_task qa")
    assert st(rep, "gpu_task b.json") == P.FAIL


def test_task_substitution_detection_reads_job_py(tmp_path, monkeypatch):
    fake = tmp_path / "scripts"
    fake.mkdir()
    (fake / "job.py").write_text("class GpuTasks:\n    def go(self, t):\n        return t['cmd']\n")
    monkeypatch.setattr(P, "SCRIPTS", str(fake))
    assert P._task_substitutes() is False
    (fake / "job.py").write_text("class GpuTasks:\n    def go(self, t):\n        return t['cmd'].format(repo=REPO)\n")
    assert P._task_substitutes() is True


# ---------------------------------------------------------------------- plan
def test_plan_every_shot_fits_one_render(project):
    j = job_data()
    j["shots"][0]["vram_gb"] = 30
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    plan_row = [r for r in rep.rows if r["section"] == "plan" and r["check"] == "shot A"][0]
    assert plan_row["status"] == P.FAIL and "budget of a NVIDIA L4" in plan_row["reason"] and not rep.go
    assert [r for r in rep.rows if r["section"] == "plan" and r["check"] == "shot B"][0]["status"] == P.PASS
    j = job_data()
    j["shots"][0]["vram_gb"] = 30
    jp, sp = project(job=j)
    rep = run_pf(jp, sp, hw="A100-80")
    assert [r for r in rep.rows if r["section"] == "plan" and r["check"] == "shot A"][0]["status"] == P.PASS


def test_plan_gpu_task_too_big(project):
    j = job_data(gpu_tasks=[{"id": "big", "cmd": f"bash {REPO}/scripts/gen3d.sh a b", "vram_gb": 40}])
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    rows = [r for r in rep.rows if r["section"] == "plan" and r["check"] == "gpu_task big"]
    assert rows and rows[0]["status"] == P.FAIL and "never starts" in rows[0]["reason"]


def test_plan_unknown_memory_warns(project):
    j = job_data()
    for s in j["shots"]:
        s.pop("vram_gb")
        s.pop("weight", None)
    jp, sp = project(job=j)
    rows = [r for r in run_pf(jp, sp).rows if r["section"] == "plan" and r["check"] == "shot A"]
    assert rows[0]["status"] == P.WARN and "memory unknown" in rows[0]["reason"]


# ====================================================================== 3. reel.json
def reel_check(project, mutate, check, expect, contains=None, job=None):
    r = reel_data()
    mutate(r)
    jp, sp = project(reel=r, job=job)
    rep = run_pf(jp, sp)
    assert st(rep, check) == expect, rep.find(check)
    if contains:
        assert contains in why(rep, check), why(rep, check)
    return rep


@pytest.mark.parametrize("mutate,check,expect,contains", [
    (lambda r: r.update(musik={}), "reel.json", P.WARN, "did you mean 'music'"),
    (lambda r: r.pop("segments"), "reel.json", P.FAIL, "missing segments"),
    (lambda r: r["segments"].append({"seg": "C", "span": [4, 6]}), "shots / segments", P.FAIL, "no job shot renders"),
    (lambda r: r["shots"][0].update(seg="Z"), "shots / segments", P.FAIL, "segment 'Z' does not exist"),
    (lambda r: r["shots"][0].update(voice=[3.0, "late"]), "shots / segments", P.FAIL, "outside the shot"),
    (lambda r: r["segments"][0].update(out={"type": "spin"}), "shots / segments", P.FAIL, "transition 'spin'"),
    (lambda r: r["shots"][1].update(dur=1.0), "shots / segments", P.WARN, "segments end at 4"),
    (lambda r: r.update(overlay={"components": [{"type": "sparkle"}]}), "post fragments", P.FAIL, "unknown overlay"),
    (lambda r: r.update(overlay={"components": [{"type": "hook", "titel": "x"}]}), "post fragments", P.WARN, "titel"),
    (lambda r: r["music"]["layers"].append({"type": "kazoo"}), "music", P.FAIL, "unknown layer type 'kazoo'"),
    (lambda r: r["music"]["layers"].append({"type": "arp"}), "music", P.FAIL, "curve 'arp' not in music.curves"),
    (lambda r: r["music"]["layers"].append({"type": "hit", "at": "nowhere+1"}), "music", P.FAIL, "does not resolve"),
    (lambda r: r["music"].update(style="disco"), "music", P.FAIL, "unknown style"),
    (lambda r: r["music"].update(master={"reverb": {"ir": "missing.wav"}}), "music", P.FAIL, "reverb.ir"),
    (lambda r: r["music"].update(maqam={"name": "zzz"}), "music", P.FAIL, "maqam 'zzz'"),
    (lambda r: r["music"]["layers"].append({"type": "darbuka", "curve": "pad", "rhythm": "polka"}), "music", P.FAIL,
     "rhythm 'polka'"),
    (lambda r: r["music"]["layers"].append({"type": "sample", "curve": "pad", "sound": "theremin"}), "music", P.FAIL,
     "no procedural generator"),
    (lambda r: r["music"]["layers"].append({"type": "ney", "curve": "pad", "colour": 1}), "music", P.WARN,
     "ignores: colour"),
    (lambda r: r["music"]["progression"].append({"name": "X", "bass": 30}), "music", P.FAIL, "needs bass, pad, arp"),
    (lambda r: r["sound"]["cues"].append({"sound": "thud", "at": "zz"}), "sound cues", P.FAIL, "does not resolve"),
    (lambda r: r["sound"]["cues"].append({"sound": "laser", "at": 1}), "sound cues", P.FAIL, "'laser'"),
    (lambda r: r["voice"].update(narrator="opera"), "narrator preset", P.FAIL, "unknown preset 'opera'"),
    (lambda r: r["voice"].update(narrator="documentary"), "narrator preset", P.PASS, None),
    (lambda r: r["voice"].update(narrator={"pitch": -1, "reverb": 2}), "narrator preset", P.WARN, "unknown keys"),
    (lambda r: r.update(narrator="documentary"), "voice engine", P.FAIL, "must be a mapping"),
    (lambda r: r.update(narrator={"voice": "af_heart", "lang": "en-us"}), "voice engine", P.PASS, "af_heart"),
    (lambda r: r["voice"].update(engine="espeak"), "voice engine", P.FAIL, "unknown"),
    (lambda r: r["voice"].update(speed=[1.2, 1.0, 0.04]), "voice speed", P.FAIL, None),
    (lambda r: r["continuity"].update(sequences=[["A", "Q"]]), "continuity", P.FAIL, "does not render: Q"),
    (lambda r: r["continuity"].update(reference="Z"), "continuity", P.FAIL, "reference 'Z'"),
    (lambda r: r["continuity"].update(classes={"rocks": 1}), "continuity", P.FAIL, "classes rocks unknown"),
    (lambda r: r.update(overlay={"components": [{"type": "inset", "src": "map.svg"}]}), "overlay assets", P.FAIL,
     "map.svg not found"),
    (lambda r: r.update(overlay={"components": [{"type": "label", "show": {"shots": ["zz"]}}]}), "overlay assets",
     P.FAIL, "unknown shots zz"),
    (lambda r: r.update(overlay={"components": [{"type": "label", "show": {"from": "a+", "to": "nope"}}]}),
     "overlay assets", P.FAIL, "does not resolve"),
    (lambda r: r.update(overlay={"theme": {"fonts": [{"family": "X", "src": "fonts/x.woff2"}]}, "components": []}),
     "overlay assets", P.FAIL, "fonts/x.woff2 not found"),
    (lambda r: r.update(realism={"shots": {"A": {"prompt": "x"}}, "modle": "x"}), "realism", P.FAIL, "unknown key"),
    (lambda r: r.update(realism={"shots": {"Q": {"prompt": "x"}}}), "realism", P.FAIL, "not job shots"),
    (lambda r: r.update(realism={"model": "wan21-vace-1.3b", "shots": {"A": {"prompt": "x"}}}), "realism", P.PASS, None),
])
def test_reel_checks(project, mutate, check, expect, contains):
    reel_check(project, mutate, check, expect, contains)


def test_continuity_without_class_pass_warns(project):
    j = job_data(env={})
    reel_check(project, lambda r: None, "continuity", P.WARN, "WORLDKIT_PASSES", job=j)


def test_realism_memory_vs_card(project):
    rep = reel_check(project, lambda r: r.update(realism={"model": "wan21-vace-14b", "shots": {}}), "realism", P.PASS)
    assert st(rep, "realism model memory") == P.FAIL                      # 40 GB on a 22.5 GB L4
    rep = reel_check(project, lambda r: r.update(realism={"model": "wan21-vace-14b-fp8"}), "realism", P.PASS)
    assert st(rep, "realism model memory") == P.WARN                      # 22 GB: above the 20.2 GB budget
    assert "ComfyUI" in why(rep, "env ComfyUI")                           # the realism pass needs its env
    assert st(rep, "env ComfyUI") == P.SKIP                               # laptop target: checked on the GPU


def test_no_reel_spec(project, tmp_path):
    jp, _ = project()
    os.remove(project.root / "reel.json")
    rep = run_pf(jp)
    assert st(rep, "reel.json") == P.WARN and rep.go


# ---------------------------------------------------------------------- voice word rate
def test_voice_slots_follow_reelcut():
    spec = reel_data()
    spec["shots"][0]["voice"] = [0.5, "one two three"]
    spec["voice"]["gap"] = 0.2
    slots = P.voice_slots(spec)
    assert [(s[0], s[2], s[3]) for s in slots] == [("a", 0.5, 1.9), ("b", 2.1, 4.0)]   # gap before the next line
    assert P.words("World's oldest diary? Blocks like this one.") == 7
    assert P.words("Two and a half tonnes... and 2.3 million") == 9


@pytest.mark.parametrize("text,expect", [
    ("A short line here.", P.PASS),                                           # 4 words / 1.78 s = 2.2 w/s
    ("Six quick words fit in here.", P.WARN),                                 # 6 / 1.78 = 3.4 w/s: rushed
    ("This line has far too many words to be spoken in under two seconds even fast.", P.FAIL),
])
def test_voice_word_rate(project, text, expect):
    rep = reel_check(project, lambda r: r["shots"][0].update(voice=[0.1, text]), "voice a", expect)
    assert "words/s" in why(rep, "voice a")


def test_voice_line_options_and_ellipsis_pause(project):
    # 8 words fit at max speed 1.2 (8 / 4.2 = 1.9 s) only without pauses; two "..." of 0.5 s push it over
    text = "Then... the casing went... to build Cairo, all gone"
    rep = reel_check(project, lambda r: (r["shots"][0].update(dur=2.5, voice=[0.0, text]),
                                         r["segments"][0].update(span=[0, 2.5]),
                                         r["segments"][1].update(span=[2.5, 4.5])), "voice a", P.WARN)
    rep = reel_check(project, lambda r: (r["shots"][0].update(dur=2.5, voice=[0.0, text, {"ellipsis_pause": 0.5}]),
                                         r["segments"][0].update(span=[0, 2.5]),
                                         r["segments"][1].update(span=[2.5, 4.5])), "voice a", P.FAIL)
    assert "does not fit" in why(rep, "voice a")


def test_voice_measured_from_last_run(project):
    jp, sp = project()
    out = project.root / "out_reel"
    write(out / "timeline.json", {"voice": [[0.1, 1.88, "A short line here.", "a"], [2.1, 4.0, "Another short line.", "b"]]})
    write(out / "voice_lines.json", [[0.1, 1.42, "line_01.wav"], [2.1, 1.3, "line_02.wav"]])
    assert "last voice run: 1.42 s" in why(run_pf(jp, sp), "voice a")


# ====================================================================== 4. video.yaml
VIDEO = """meta: {name: t, fps: 30}
worlds:
  street:
    sky: noon
    steps:
      - {use: core.plane, id: ground, size: 50}
shots:
  - id: A
    dur: 3
    world: street
    camera: {keys: [[0, [0, -10, 2], [0, 0, 2], 35], [3, [0, -6, 2], [0, 0, 2], 40]]}
"""


def test_video_yaml_checked(project):
    pytest.importorskip("yaml")
    jp, sp = project()
    write(project.root / "video.yaml", VIDEO)
    rep = run_pf(jp, sp)
    assert st(rep, "video.yaml") == P.PASS, why(rep, "video.yaml")
    write(project.root / "video.yaml", VIDEO.replace("core.plane", "core.plnae"))
    rep = run_pf(jp, sp)
    assert st(rep, "video.yaml") == P.FAIL and "core.plnae" in why(rep, "video.yaml")


# ====================================================================== 5. bundle
def bundle_check(project, mutate, expect, contains=None, scene=SCENE, check="completeness"):
    j = job_data()
    mutate(j)
    jp, sp = project(job=j, scene=scene)
    rep = run_pf(jp, sp)
    assert st(rep, check) == expect, rep.find(check)
    if contains:
        assert contains in why(rep, check), why(rep, check)
    return rep


def test_bundle_missing_data_file(project):
    bundle_check(project, lambda j: j["bundle"].update(dirs=[]), P.FAIL, "proj/assets/tex.png (scene.py:8)")


def test_bundle_missing_imported_module(project):
    bundle_check(project, lambda j: j["bundle"].update(files=["proj/blender/scene.py", "proj/blender/nightsky.py",
                                                              "proj/gpu/job.json", "proj/cache/agents_v2.blend"]),
                 P.FAIL, "proj/blender/helper.py (imported by the scene)")


def test_bundle_conditional_import_only_warns(project):
    rep = bundle_check(project, lambda j: j["bundle"].update(files=["proj/blender/scene.py", "proj/blender/helper.py",
                                                                    "proj/gpu/job.json", "proj/cache/agents_v2.blend"]),
                       P.WARN, "nightsky.py (imported by the scene under an if / try)")
    assert rep.go


def test_bundle_manifest_itself(project):
    bundle_check(project, lambda j: j["bundle"].update(files=["proj/blender/*.py", "proj/cache/agents_v2.blend"]),
                 P.FAIL, "the manifest itself")


def test_bundle_stale_and_missing_cache(project):
    bundle_check(project, lambda j: j["bundle"]["files"].__setitem__(2, "proj/cache/agents_v1.blend"), P.FAIL,
                 "agents_v2.blend (the bundle ships v1)")
    rep = bundle_check(project, lambda j: j["bundle"]["files"].pop(2), P.WARN, "rebuilt on the GPU")
    assert "proj/cache/agents_v2.blend" in why(rep, "completeness")


def test_bundle_cache_version_from_module_constant(project, tmp_path):
    # VERSION = "v1" in the scene: v1 is the one needed even though v2 exists
    scene = SCENE.replace('VERSION = "v2"', 'VERSION = "v1"')
    bundle_check(project, lambda j: j["bundle"]["files"].__setitem__(2, "proj/cache/agents_v1.blend"), P.PASS,
                 scene=scene)


def test_bundle_gpu_task_inputs(project):
    jp, sp = project()
    (project.root / "photos").mkdir()
    (project.root / "photos" / "a.jpg").write_bytes(b"j")
    rep = bundle_check(project, lambda j: j.update(gpu_tasks=[{"id": "g", "cmd": f"bash {REPO}/scripts/gen3d.sh "
                                                               "../photos ../made3d", "vram_gb": 8}]),
                       P.FAIL, "proj/photos (input of gpu_task g)")
    assert "made3d" not in why(rep, "completeness")                      # an output that does not exist yet


def test_bundle_chatterbox_reference_must_ship(project):
    j = job_data()
    jp, sp = project(job=j)
    (project.root / "voice").mkdir()
    (project.root / "voice" / "ref.wav").write_bytes(b"RIFF")
    r = reel_data()
    r["voice"].update(engine="chatterbox", reference="voice/ref.wav")
    write(project.root / "reel.json", r)
    rep = run_pf(jp, sp)
    assert st(rep, "completeness") == P.FAIL and "chatterbox reference voice" in why(rep, "completeness")
    j["bundle"]["files"].append("proj/voice/ref.wav")
    write(project.root / "gpu" / "job.json", j)
    assert st(run_pf(jp, sp), "completeness") == P.PASS


def test_bundle_skipped_on_the_gpu_machine(project):
    jp, sp = project()
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "completeness") == P.SKIP


# ---------------------------------------------------------------------- licences
def add_model(project, licence, name="m1"):
    d = project.root / "assets" / "models" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.glb").write_bytes(b"g")
    write(d / "info.json", {"license": licence})


@pytest.mark.parametrize("licence,use,expect,contains", [
    ("CC0", None, P.PASS, "1 commercial"),
    ("CC-BY-NC-4.0", None, P.FAIL, "non-commercial"),
    ("CC-BY-NC-4.0", "personal", P.WARN, "non-commercial"),
    ("CC-BY-4.0", None, P.WARN, "credit line"),
    ("?", None, P.FAIL, "unknown licence"),
])
def test_licences_vs_assets_use(project, licence, use, expect, contains):
    jp, sp = project()
    add_model(project, licence)
    rep = run_pf(jp, sp, use=use)
    assert st(rep, "licences") == expect, rep.find("licences")
    assert contains in why(rep, "licences")


def test_assets_use_sources(project):
    jp, sp = project()
    assert P.asset_use(P.Ctx(jp, sp)) == ("commercial", "default (no assets.use anywhere)")
    r = reel_data(assets={"use": "personal"})
    jp, sp = project(reel=r)
    assert P.asset_use(P.Ctx(jp, sp))[0] == "personal"
    j = job_data(gpu_tasks=[{"id": "g", "cmd": f"bash {REPO}/scripts/gen3d.sh a b",
                             "env": {"WORLDKIT_ALLOW_NONCOMMERCIAL": "1"}}])
    jp, sp = project(job=j)
    assert P.asset_use(P.Ctx(jp, sp)) == ("personal", "gpu_task g sets WORLDKIT_ALLOW_NONCOMMERCIAL=1")
    rep = run_pf(jp, sp, use="commercial")
    assert st(rep, "licences") == P.FAIL and "non-commercial outputs" in why(rep, "licences")


def test_private_bundle(project):
    ext = project.root / "external" / "mixamo"
    ext.mkdir(parents=True)
    (ext / "walk.fbx").write_bytes(b"f")
    bundle_check(project, lambda j: j["bundle"]["dirs"].append("proj/external"), P.PASS)
    jp, sp = project(job=job_data())
    j = job_data()
    j["bundle"]["dirs"].append("proj/external")
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    assert st(rep, "licences") == P.FAIL and "not be flagged private" in why(rep, "licences")
    j = job_data()
    j["bundle"]["private"] = ["proj/external/mixamo/*.fbx -> proj/assets/mixamo/"]
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    assert st(rep, "private bundle") == P.PASS and st(rep, "licences") == P.PASS
    assert "(private)" in why(rep, "make_bundle --list")


# ====================================================================== 6. tools
def test_blender_version_and_missing(project, monkeypatch):
    jp, sp = project()
    monkeypatch.setattr(P, "run", FakeRun(blender="Blender 4.2.3 LTS"))
    assert st(run_pf(jp, sp), "blender") == P.WARN
    monkeypatch.setattr(P, "run", FakeRun(blender=None))
    assert st(run_pf(jp, sp), "blender") == P.FAIL
    monkeypatch.setenv("BLENDER", "/nonexistent/blender")
    monkeypatch.setattr(P, "blender_candidates", lambda target: ["/nonexistent/blender"])
    rep = run_pf(jp, sp)
    assert st(rep, "blender") == P.FAIL and "no Blender" in why(rep, "blender")


def test_cycles_gpu_device_on_the_gpu_target(project, monkeypatch):
    jp, sp = project()
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "cycles gpu") == P.PASS and "OPTIX" in why(rep, "cycles gpu")
    monkeypatch.setattr(P, "run", FakeRun(gpu="null"))
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "cycles gpu") == P.FAIL and not rep.go
    monkeypatch.setattr(P, "run", FakeRun(gpu='["HIP", ["AMD"]]'))
    assert st(run_pf(jp, sp, target="gpu", hw="L4"), "cycles gpu") == P.WARN


def test_ffmpeg_missing(project, monkeypatch):
    jp, sp = project()
    monkeypatch.delenv("WORLDKIT_FFMPEG")
    monkeypatch.setattr(P, "which", lambda n: None)
    monkeypatch.setattr(P, "POST", str(project.root / "no_post"))
    monkeypatch.setattr(P, "REPO", str(project.root / "no_repo"))
    assert st(run_pf(jp, sp), "ffmpeg") == P.FAIL
    assert st(run_pf(jp, sp, target="gpu", hw="L4"), "ffmpeg") == P.WARN


def test_kokoro_models_and_voice(project, monkeypatch, tmp_path):
    jp, sp = project()
    rep = reel_check(project, lambda r: r["voice"].update(voice="xx_nobody"), "kokoro models", P.FAIL, "xx_nobody")
    os.remove(tmp_path / "voices" / "kokoro-v1.0.onnx")
    rep = run_pf(jp, sp)
    assert st(rep, "kokoro models") == P.FAIL and "kokoro-v1.0.onnx" in why(rep, "kokoro models")
    assert st(run_pf(jp, sp, target="gpu", hw="L4"), "kokoro models") == P.WARN     # the voice is made on the laptop
    monkeypatch.delenv("REEL_VOICES")
    assert "no Kokoro model folder" in why(run_pf(jp, sp), "kokoro models")


def test_voice_python_lacks_modules(project, monkeypatch):
    jp, sp = project()
    monkeypatch.setattr(P, "run", FakeRun(py_ok=False))
    rep = run_pf(jp, sp)
    assert st(rep, "voice python") == P.FAIL and "kokoro_onnx" in why(rep, "voice python")


def test_chatterbox_reference_voice(project, monkeypatch, tmp_path):
    jp, sp = project()
    rep = reel_check(project, lambda r: r["voice"].update(engine="chatterbox", reference="voice/nobody"),
                     "reference voice", P.FAIL, "neither a file")
    lib = tmp_path / "library"
    item = lib / "voice" / "deep_uk" / "v1"
    item.mkdir(parents=True)
    (item / "deep_uk.wav").write_bytes(b"RIFF")
    write(item / "item.json", {"kind": "voice", "name": "deep_uk", "version": 1, "licence": "public domain (LibriVox)",
                               "licence_class": "commercial", "files": ["deep_uk.wav"], "deps": []})
    from worldkit import library
    monkeypatch.setattr(library, "ROOT", str(lib))
    rep = reel_check(project, lambda r: r["voice"].update(engine="chatterbox", reference="voice/deep_uk"),
                     "reference voice", P.PASS, "library voice/deep_uk@1")
    assert st(rep, "voice python") == P.PASS                             # chatterbox modules (faked) present
    monkeypatch.setattr(P, "run", FakeRun(py_ok=False))
    jp2, sp2 = jp, sp
    assert st(run_pf(jp2, sp2), "voice python") == P.WARN                # chatterbox runs on the GPU machine
    assert st(run_pf(jp2, sp2, target="gpu", hw="L4"), "voice python") == P.FAIL


def test_parked_env_detection(project, tmp_path):
    j = job_data(gpu_tasks=[{"id": "g", "cmd": f"bash {REPO}/scripts/gen3d.sh ../assets ../made3d", "vram_gb": 8}])
    jp, sp = project(job=j)
    rep = run_pf(jp, sp)
    assert st(rep, "env gen3d") == P.SKIP                                # laptop: the env lives on the GPU machine
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "env gen3d") == P.FAIL and "gen3d_setup.sh" in rep.find("env gen3d")[0]["fix"]
    parked = tmp_path / "parked"
    parked.mkdir()
    (parked / "gen3d.path").write_text("/somewhere/envs/gen3d\n")
    (parked / "gen3d.tar.zst").write_bytes(b"z")
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    row = rep.find("env gen3d")[0]
    assert row["status"] == P.FAIL and "parked" in row["reason"]
    assert row["fix"] == "bash scripts/studio_files.sh unpark gen3d"
    py = tmp_path / "tools" / "gen3d" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    (tmp_path / "tools" / "gen3d" / "PYTHON").write_text(str(py) + "\n")
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "env gen3d") == P.PASS


def test_env_status_conda_and_toolenv(tmp_path, monkeypatch):
    assert P.env_status("nothing_here") == ("missing", None)
    monkeypatch.setattr(P, "conda_env_python", lambda name: "/c/envs/gvhmr/bin/python" if name == "gvhmr" else None)
    assert P.env_status("gvhmr") == ("ok", "/c/envs/gvhmr/bin/python")


def test_conda_env_lookup(tmp_path, monkeypatch):
    conda = tmp_path / "mf" / "bin" / "conda"
    conda.parent.mkdir(parents=True)
    conda.write_text("")
    env_py = tmp_path / "mf" / "envs" / "wk-unirig" / "bin" / "python"
    env_py.parent.mkdir(parents=True)
    env_py.write_text("")
    monkeypatch.setenv("CONDA_EXE", str(conda))
    import importlib
    real = importlib.reload(P).conda_env_python      # the autouse fixture replaced it: use the module's own
    try:
        assert real("unirig") == str(env_py)
        assert real("gvhmr") is None
    finally:
        importlib.reload(P)


def test_foley_needs_mmaudio(project):
    rep = reel_check(project, lambda r: r["sound"].update(foley={"enabled": True}), "sound cues", P.PASS)
    assert rep.find("env MMAudio") and st(rep, "env MMAudio") == P.SKIP


def test_disk_for_frames(project, tmp_path):
    jp, sp = project()
    prof = dict(P.gpuplan.PROFILES["L4"], disk_free_gb=0.0001)
    p = write(tmp_path / "tiny.json", prof)
    rep = run_pf(jp, sp, hw=p)
    assert st(rep, "disk (frames)") == P.FAIL and "GB of" not in why(rep, "disk (frames)")
    j = job_data()
    for s in j["shots"]:
        s["frames"] = "0-59"
    ctx = P.Ctx(*project(job=j))
    # 2 shots x (60 final + 5 preview) frames; 1080x1920 final and preview; class passes +60 %
    want = 2 * (60 * 1080 * 1920 * 2 + 5 * 1080 * 1920 * 2) * 1.6 / 1e9
    assert P.frames_disk_gb(ctx) == pytest.approx(want)


# ====================================================================== 7. build
def fake_out(d, sid="A", vram=4000, issues=(), log="", counts=None, fp=None):
    os.makedirs(d, exist_ok=True)
    write_path = lambda n, x: open(os.path.join(d, n), "w").write(json.dumps(x))  # noqa: E731
    write_path("scene.json", {"engine": "CYCLES", "res": [1080, 1920], "frame_start": 0, "frame_end": 59,
                              "build_s": 12.0, "vram_estimate_mb": vram})
    write_path("sceneqa.json", {"issues": list(issues), "counts": {}})
    open(os.path.join(d, "build.log"), "w").write(log)
    for name, data in ((os.path.join("passes", "classes", "class_ids.json"), counts and {"classes": {}, "counts": counts}),
                       ("fingerprint.json", fp)):
        p = os.path.join(d, name)
        if data is None:
            if os.path.exists(p):
                os.remove(p)                                 # a previous fake build's file
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_path(name, data)


FP = {"types": {"MESH": 3}, "objects": 3, "mesh_faces": 100, "materials": ["a"], "collections": {}, "camera": {},
      "frames": [0, 59, 1], "tracks_sha": None}


def evaluate(project, **kw):
    jp, sp = project()
    ctx = P.Ctx(jp, sp)
    rep = P.Report()
    d = os.path.join(ctx.job_out, "preflight", "A")
    rc = kw.pop("rc", 0)
    fake_out(d, **kw)
    P.evaluate_build(ctx, rep, "A", d, rc, "Traceback: boom" if rc else "")
    return rep, ctx


def test_build_outputs_clean(project):
    rep, _ = evaluate(project, log="lookdev: 12/12 materials calibrated to the palette\n",
                      counts={"ground": 40, "monument": 50, "other": 10}, fp=FP)
    for c in ("shot A build", "shot A sceneqa", "shot A lookdev", "shot A class coverage", "shot A fingerprint",
              "shot A vram"):
        assert st(rep, c) == P.PASS, rep.find(c)


def test_build_failed(project):
    rep, _ = evaluate(project, rc=1)
    assert st(rep, "shot A build") == P.FAIL and "boom" in why(rep, "shot A build")


def test_build_sceneqa_blockers_and_warnings(project, monkeypatch):
    rep, _ = evaluate(project, issues=[{"kind": "floating", "object": "man.003", "frame": 10, "hint": "lift"},
                                       {"kind": "horizon_centre", "object": "Camera", "frame": None, "hint": "x"}])
    assert st(rep, "shot A sceneqa") == P.FAIL and "floating man.003 @ 10" in why(rep, "shot A sceneqa")
    rep, _ = evaluate(project, issues=[{"kind": "horizon_centre", "object": "Camera", "frame": None, "hint": "x"}])
    assert st(rep, "shot A sceneqa") == P.WARN
    monkeypatch.setenv("WORLDKIT_PREFLIGHT_BLOCKERS", "horizon_centre")
    rep, _ = evaluate(project, issues=[{"kind": "horizon_centre", "object": "Camera", "frame": None, "hint": "x"}])
    assert st(rep, "shot A sceneqa") == P.FAIL


def test_build_worldqa_peopleqa_files(project):
    jp, sp = project()
    ctx = P.Ctx(jp, sp)
    d = os.path.join(ctx.job_out, "preflight", "A")
    fake_out(d)
    write_p = lambda n, x: open(os.path.join(d, n), "w").write(json.dumps(x))  # noqa: E731
    write_p("peopleqa.json", {"issues": [{"kind": "twins", "object": "w1", "frame": 3, "value": 0.1, "hint": "h"}]})
    rep = P.Report()
    P.evaluate_build(ctx, rep, "A", d)
    assert st(rep, "shot A sceneqa") == P.WARN and "peopleqa.json" in why(rep, "shot A sceneqa")


def test_build_lookdev_not_evaluable(project):
    rep, _ = evaluate(project, log="x\nlookdev: 10/12 materials calibrated to the palette; not evaluable: rope, cloth\n")
    assert st(rep, "shot A lookdev") == P.WARN and "rope" in why(rep, "shot A lookdev")


@pytest.mark.parametrize("other,expect", [(5, P.PASS), (30, P.WARN), (60, P.FAIL)])
def test_build_class_coverage(project, other, expect):
    rep, _ = evaluate(project, counts={"ground": 100 - other, "other": other})
    assert st(rep, "shot A class coverage") == expect


def test_build_fingerprint_vs_baseline(project):
    jp, sp = project()
    write(project.root / "gpu" / "baseline" / "A.json", dict(FP, objects=4, types={"MESH": 4}))
    rep, _ = evaluate(project, fp=FP)
    assert st(rep, "shot A fingerprint") == P.WARN and "objects: 4 -> 3" in why(rep, "shot A fingerprint")
    write(project.root / "gpu" / "baseline" / "A.json", FP)
    rep, _ = evaluate(project, fp=FP)
    assert st(rep, "shot A fingerprint") == P.PASS and "identical" in why(rep, "shot A fingerprint")
    rep, _ = evaluate(project)
    assert st(rep, "shot A fingerprint") == P.WARN


@pytest.mark.parametrize("vram,expect", [(4000, P.PASS), (17500, P.WARN), (30000, P.FAIL)])
def test_build_vram_vs_card(project, vram, expect):
    rep, _ = evaluate(project, vram=vram)                               # x1.15 vs the L4's 20.2 GB budget
    assert st(rep, "shot A vram") == expect, why(rep, "shot A vram")


def test_build_vram_above_the_label(project):
    rep, _ = evaluate(project, vram=9000)                               # 10.1 GB vs the shot's 6 GB label
    assert st(rep, "shot A vram") == P.WARN and "label says 6.0 GB" in why(rep, "shot A vram")


def test_build_runs_through_the_blender_slot(project, monkeypatch):
    jp, sp = project()

    def on_build(out_dir, cmd):
        fake_out(out_dir, issues=[], log="lookdev: 3/3 materials calibrated to the palette\n", fp=FP)
        return 0, "BUILD ok"
    fr = FakeRun(on_build=on_build)
    monkeypatch.setattr(P, "run", fr)
    rep = run_pf(jp, sp, build="A")
    builds = [c for c in fr.calls if "build" in c]
    assert len(builds) == 1 and builds[0][0].endswith("blender_slot.sh") and "WORLDKIT_ALLOW_CPU=1" in builds[0]
    assert builds[0][builds[0].index("build") + 3] == "gpu_final" and builds[0][-2:] == ["--seg", "A"]
    assert st(rep, "shot A build") == P.PASS and st(rep, "shot A sceneqa") == P.PASS
    fr.calls.clear()
    rep = run_pf(jp, sp, build="all", target="gpu", hw="L4")
    builds = [c for c in fr.calls if "build" in c]
    assert len(builds) == 2 and not builds[0][0].endswith("blender_slot.sh")
    rep = run_pf(jp, sp, build="Z")
    assert st(rep, "headless build") == P.FAIL and "no shot Z" in why(rep, "headless build")


# ====================================================================== the report itself
def test_a_crashing_check_is_a_fail_not_a_crash(project, monkeypatch):
    jp, sp = project()

    def boom(ctx, rep):
        raise RuntimeError("kaput")
    monkeypatch.setattr(P, "check_music", boom)
    rep = run_pf(jp, sp)
    row = rep.find("preflight itself")[0]
    assert row["status"] == P.FAIL and "kaput" in row["reason"]


def test_markdown_escapes_pipes():
    rep = P.Report()
    rep.add("job", "x", P.FAIL, "a | b", "c | d")
    md = rep.markdown("t", {"target": "laptop"})
    assert "a \\| b" in md and "**NO-GO**" in md and "## Blockers" in md


# ====================================================================== remaining branches
def test_pytest_missing(project, monkeypatch):
    jp, sp = project()

    def no_pytest(cmd, timeout=None, env=None, cwd=None):
        return (1, "/usr/bin/python3: No module named pytest") if "pytest" in cmd else FakeRun()(cmd)
    monkeypatch.setattr(P, "run", no_pytest)
    rep = run_pf(jp, sp, tests=True)
    assert st(rep, "pytest suite") == P.FAIL and "pip install pytest" in rep.find("pytest suite")[0]["fix"]


@pytest.mark.parametrize("mutate,check,expect", [
    (lambda j: j.update(preview_every=0), "preview_every", P.FAIL),
    (lambda j: j.update(vram_hints=["x"]), "vram_hints", P.FAIL),
    (lambda j: j.update(vram_hints={"texturez": "2k"}), "vram_hints", P.WARN),
    (lambda j: j.update(results={"auto_pack": True, "keep": 1}), "results", P.WARN),
    (lambda j: j.update(after=["a"]), "after", P.FAIL),
    (lambda j: j["bundle"].update(map={"nothing/*.bvh": "proj/x/"}), "bundle section", P.WARN),
    (lambda j: j["bundle"].update(files="proj/*.py"), "bundle section", P.FAIL),
])
def test_more_job_checks(project, mutate, check, expect):
    shot_fail(project, mutate, check, expect)


def test_plan_without_gpu_and_plan_warnings(project, tmp_path):
    jp, sp = project()
    rep = run_pf(jp, sp, hw="none")
    assert st(rep, "machine") == P.WARN and "--hw" in rep.find("machine")[0]["fix"]
    p = write(tmp_path / "tiny.json", dict(P.gpuplan.PROFILES["L4"], disk_free_gb=0.0001))
    rep = run_pf(jp, sp, hw=p)
    assert st(rep, "plan warning") == P.WARN and "disk" in why(rep, "plan warning")


def test_music_bed_file(project):
    reel_check(project, lambda r: r["music"]["layers"].append({"type": "bed", "file": "{out}/bed.wav"}), "music",
               P.WARN, "bed {out}/bed.wav not found")
    reel_check(project, lambda r: r["music"]["layers"].append({"type": "bed", "file": "x.wav", "required": True}),
               "music", P.FAIL, "bed x.wav not found")


def test_overlay_kit_not_installed(project, monkeypatch, tmp_path):
    monkeypatch.setattr(P, "POST", str(tmp_path / "post"))
    r = reel_data(overlay={"components": [{"type": "label"}]})
    jp, sp = project(reel=r)
    rep = run_pf(jp, sp)
    assert st(rep, "overlay assets") == P.FAIL and "inter-latin-400-normal.woff2" in why(rep, "overlay assets")
    assert "puppeteer-core" in why(rep, "overlay assets")
    assert st(run_pf(jp, sp, target="gpu", hw="L4"), "overlay assets") == P.WARN      # post runs on the laptop
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    for w in (400, 600, 800):
        (fonts / f"inter-latin-{w}-normal.woff2").write_bytes(b"f")
    (tmp_path / "post" / "overlay" / "node_modules" / "puppeteer-core").mkdir(parents=True)
    monkeypatch.setenv("REEL_FONTS", str(fonts))
    assert st(run_pf(jp, sp), "overlay assets") == P.PASS


def test_video_yaml_without_pyyaml(project, monkeypatch):
    jp, sp = project()
    write(project.root / "video.yaml", VIDEO)
    monkeypatch.setitem(sys.modules, "yaml", None)
    rep = run_pf(jp, sp)
    assert st(rep, "video.yaml") == P.WARN and "pip install pyyaml" in rep.find("video.yaml")[0]["fix"]


def test_reel_json_must_ship_with_a_realism_pass(project):
    r = reel_data(realism={"model": "wan21-vace-1.3b", "shots": {"A": {"prompt": "x"}}})
    jp, sp = project(reel=r)
    assert st(run_pf(jp, sp), "reel.json shipped") == P.WARN
    j = job_data()
    j["bundle"]["files"].append("proj/reel.json")
    jp, sp = project(job=j, reel=r)
    assert st(run_pf(jp, sp), "reel.json shipped") is None


def test_licensed_folder_filter(project):
    for i, lic in enumerate(("cc0", "by")):
        d = project.root / "models" / f"m{i}"
        d.mkdir(parents=True, exist_ok=True)
        write(d / "info.json", {"license": lic})
    rep = bundle_check(project, lambda j: j["bundle"].update(licensed={"proj/models": ["cc0"]}), P.PASS)
    assert st(rep, "licensed folders") == P.WARN and "proj/models/m1" in why(rep, "licensed folders")


def test_bad_assets_use_value(project):
    jp, sp = project(reel=reel_data(assets={"use": "sometimes"}))
    assert st(run_pf(jp, sp), "assets.use") == P.FAIL


def test_chatterbox_without_reference(project):
    reel_check(project, lambda r: r["voice"].update(engine="chatterbox"), "reference voice", P.WARN, "default voice")


def test_realism_models_on_the_gpu_machine(project, tmp_path):
    realism = P._mod("realism")
    r = reel_data(realism={"model": "wan21-vace-1.3b", "shots": {"A": {"prompt": "x"}}})
    jp, sp = project(reel=r)
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "env ComfyUI") == P.FAIL and st(rep, "realism models") == P.FAIL
    comfy = tmp_path / "tools" / "ComfyUI"
    for sub, name in (("", "main.py"), ("models/diffusion_models", realism.MODELS["wan21-vace-1.3b"]["unet"][0]),
                      ("models/text_encoders", realism.CLIP), ("models/vae", realism.VAE)):
        (comfy / sub).mkdir(parents=True, exist_ok=True)
        (comfy / sub / name).write_bytes(b"w")
    py = comfy / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "env ComfyUI") == P.PASS and st(rep, "realism models") == P.PASS, why(rep, "realism models")


def test_realism_auto_after_the_final_installs_what_is_missing(project):
    """job.json after = post/realism.py auto: a missing ComfyUI or Wan model is installed by the pass itself (WARN)."""
    r = reel_data(realism={"model": "wan21-vace-1.3b", "shots": {"A": {"prompt": "x"}}})
    j = job_data()
    j["after"] = "python3 {repo}/post/realism.py auto {out} --spec {project}/reel.json"
    jp, sp = project(job=j, reel=r)
    rep = run_pf(jp, sp, target="gpu", hw="L4")
    assert st(rep, "env ComfyUI") == P.WARN and st(rep, "realism models") == P.WARN


def test_build_without_sceneqa_or_estimate(project):
    jp, sp = project()
    ctx = P.Ctx(jp, sp)
    d = os.path.join(ctx.job_out, "preflight", "A")
    fake_out(d)
    os.remove(os.path.join(d, "sceneqa.json"))
    meta = json.load(open(os.path.join(d, "scene.json")))
    meta.pop("vram_estimate_mb")
    json.dump(meta, open(os.path.join(d, "scene.json"), "w"))
    rep = P.Report()
    P.evaluate_build(ctx, rep, "A", d)
    assert st(rep, "shot A sceneqa") == P.WARN and st(rep, "shot A vram") == P.WARN
    assert st(rep, "shot A lookdev") == P.SKIP and st(rep, "shot A class coverage") == P.SKIP


def test_say_time_expressions_follow_the_engine(project):
    import inspect
    has_say = "says" in inspect.signature(P._mod("reelspec").when).parameters
    assert P.voice_says(reel_data()) == {"a": 0.1, "b": 2.1}
    reel_check(project, lambda r: r["music"].update(silences=[["b.say-0.1", "b.say+0.05"]]), "music",
               P.PASS if has_say else P.FAIL)
    reel_check(project, lambda r: r["sound"].update(silences=[["b.say-0.1", "b.say+0.3"]]), "sound cues",
               P.PASS if has_say else P.FAIL)
    reel_check(project, lambda r: (r["shots"][1].pop("voice"), r["sound"].update(silences=[["b.say", "b.end"]])),
               "sound cues", P.FAIL)                                     # shot b has no voice line


def test_realism_model_choice_counts_time(project, monkeypatch, tmp_path):
    """auto model: chosen by the time budget on the target card, with the chunk count and the estimates."""
    monkeypatch.setenv("WORLDKIT_REALISM_BENCH", str(tmp_path / "no_bench.json"))
    r = reel_data(realism={"model": "auto", "shots": {"A": {"prompt": "x"}, "B": {"prompt": "y"}}})
    jp, sp = project(reel=r)
    rep = run_pf(jp, sp, hw="L4")
    w = why(rep, "realism model choice")
    assert "chunk(s)" in w and "budget" in w and "wan21-vace-1.3b" in w
