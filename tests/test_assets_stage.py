"""The asset modeling stage outside Blender: list validation, approval lock, CLI checks, job/cloud wiring."""
import json
import os
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))


def test_validate_asset_list(registry):
    from worldkit import modeling as M
    good = {"block": dict(plugin="egypt_ok.block", size=[1.3, 1.0, 0.85], role="hero", params={"chisel": True}),
            "sledge": dict(plugin="egypt_ok.sledge", dims=[4.6, 1.5, 1.4])}
    assert M.validate(good) == []
    bad = {"a": dict(plugin="egypt_ok.block", role="giant"),                       # builder without size, bad role
           "b": dict(plugin="nope.thing"), "c": dict(plugin="egypt_ok.sledge", params={"facnig": 1.0}),
           "d": dict(plugin="egypt_ok.crew_mark"), "e": dict(plugin="egypt_ok.sledge", dims=[1, 2]),
           "f": dict(plugin="egypt_ok.sledge", enhance={"bevvel": 1}), "g": {"size": [1, 1, 1]}}
    text = "\n".join(M.validate(bad))
    for frag in ("a: role 'giant'", "a: builder egypt_ok.block needs a size", "b: no plug-in 'nope.thing'",
                 "facnig", "d: egypt_ok.crew_mark is a strokes", "e: dims must be 3", "f: unknown enhance key",
                 "g: needs a 'plugin'"):
        assert frag in text, frag


def test_texel_need_and_roles():
    from worldkit import modeling as M
    assert M.texel_need({"role": "hero"}, [1.3, 1.0, 0.85]) == 1600 / 1.3
    assert M.texel_need({"screen_px": 300}, [2.0, 1.0, 0.5]) == 150
    assert M.role_of({}) == M.ROLES["prop"]


def test_approve_pins_versions(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(tmp_path / "lib"))
    import importlib
    from worldkit import library as lib
    importlib.reload(lib)
    from worldkit import modeling as M
    f = tmp_path / "unit.blend"
    f.write_bytes(b"x")
    lib.add("model", "jar", files=[str(f)], params={"qa_verdict": "ok"})
    lib.add("model", "jar", files=[str(f)], params={"qa_verdict": "warn"})
    lock = M.approve(str(tmp_path), ["jar"])
    assert lock["jar"]["ref"] == "model/jar@2" and lock["jar"]["qa"] == "warn"
    lock = M.approve(str(tmp_path), ["model/jar@1"])
    assert M.read_lock(str(tmp_path))["jar"]["ref"] == "model/jar@1"
    importlib.reload(lib)


def test_cli_check_reads_a_py_list_without_blender(tmp_path):
    src = tmp_path / "assets.py"
    src.write_text("import bpy  # Blender-only modules are fine: the table is read as a literal\n"
                   "ASSETS = {'block': {'plugin': 'egypt_ok.block', 'size': [1.3, 1.0, 0.85], 'role': 'hero'}}\n")
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "assets.py"), "check", str(src)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "1 asset(s) OK" in r.stdout, r.stdout + r.stderr


def test_job_and_cloud_know_the_assets_mode():
    import cloud
    assert cloud.MODES["assets"] == ["--assets"]
    src = open(os.path.join(REPO, "scripts", "job.py")).read()
    assert "def run_assets(" in src and '"--assets" in args' in src


def test_sheet_parts_balance_the_heavy_sets(tmp_path):
    import assets as A
    rep = {"room": {"entry": {"role": "set", "review_frame": [0, 200]}}, "hall": {"entry": {"role": "set"}},
           "books": {"entry": {"role": "prop"}}, "crane": {"entry": {"role": "hero"}},
           "portal": {"entry": {"role": "prop"}}, "broken": {"entry": {}, "error": "x"}}
    (tmp_path / "assets.json").write_text(json.dumps(rep))
    parts = A.sheet_parts(str(tmp_path), None, 3)
    assert len(parts) == 3 and parts[0] == ["room"]                 # the heaviest set alone
    assert sorted(sum(parts, [])) == ["books", "crane", "hall", "portal", "room"]
    assert "broken" not in sum(parts, [])
    assert A.sheet_parts(str(tmp_path), {"crane"}, 3) == [["crane"]]
    assert len(A.sheet_parts(str(tmp_path), None, 1)) == 1


class FakeWorker:
    """A review-sheet worker (modeling.py sheet --queue) without Blender: one poll loads, then each poll claims and
    "renders" one asset from the shared queue (a Saved: line in its log, its scene on the fake card, views_<i>.json
    rewritten after every asset like the real one), and exits when the queue is empty.
    die_after: {worker: n} exit 137 after n assets, before taking another (n = 0: a crash at start-up).
    die_on: {asset: k} the next k workers that take this asset crash while rendering it (CUDA "illegal memory
    access"). heavy: {asset: MiB} that asset's VRAM (else per_mb), reported per process like nvidia-smi."""
    smi = None
    per_mb = 0
    die_after = {}
    die_on = {}
    heavy = {}
    started = []
    live = 0
    live_at_start = []

    def __init__(self, cmd, stdout=None, stderr=None):
        from worldkit import modeling as M
        self.M, self.cmd, self.log = M, cmd, stdout
        self.out, self.i = cmd[cmd.index("sheet") + 1], cmd[cmd.index("--part") + 1]
        self.q = cmd[cmd.index("--queue") + 1]
        self.t, self.views, self.code = 0, {}, None
        self.pid, self.mb = 4_000_000 + len(FakeWorker.started), 0
        assert "--dry" not in cmd and "--only" not in cmd
        FakeWorker.started.append(self.i)
        FakeWorker.live += 1
        FakeWorker.live_at_start.append(FakeWorker.live)

    def _card(self, mb):
        """This process now holds `mb` MiB on the fake card (0: it exited)."""
        if self.smi:
            s = json.load(open(self.smi))
            s["used"]["0"] += mb - self.mb
            apps = s.setdefault("apps", {})
            if mb:
                apps[str(self.pid)] = mb
            else:
                apps.pop(str(self.pid), None)
            json.dump(s, open(self.smi, "w"))
        self.mb = mb

    def _exit(self, code):
        self.code = code
        self._card(0)
        FakeWorker.live -= 1
        return code

    def _save(self):
        json.dump(self.views, open(os.path.join(self.out, f"views_{self.i}.json"), "w"))
        flat = {p: 0.001 for p in self.views.get("crane", [])}
        json.dump(flat, open(os.path.join(self.out, f"views_flat_{self.i}.json"), "w"))

    def poll(self):
        if self.code is not None:
            return self.code
        self.t += 1
        if self.t == 1:
            return None                                     # loading the file
        if len(self.views) == self.die_after.get(self.i, -1):
            return self._exit(137)
        n = self.M.claim(self.q, self.i)
        if n is None:
            self._save()
            return self._exit(0)
        self._card(max(self.mb, self.heavy.get(n, self.per_mb)))   # its scene now held on the card
        if self.die_on.get(n, 0) > 0:
            self.die_on[n] -= 1
            return self._exit(137)                          # died rendering n: n never saved
        img = os.path.join(self.out, "views", n, f"{n}.png")
        os.makedirs(os.path.dirname(img), exist_ok=True)
        open(img, "w").close()
        self.views[n] = [img]
        self.log.write(f"Saved: '{img}'\n")
        self.log.flush()
        self._save()
        return None


def _fake_sheet(tmp_path, monkeypatch, names, **kw):
    import assets as A
    rep = {n: {"entry": {"role": "set" if n.startswith("room") else "prop"}} for n in names}
    (tmp_path / "assets.json").write_text(json.dumps(rep))
    (tmp_path / "assets.blend").write_text("build")                  # the build: older than any view
    os.utime(tmp_path / "assets.blend", (time.time() - 3600, time.time() - 3600))
    FakeWorker.started, FakeWorker.die_after, FakeWorker.smi, FakeWorker.per_mb = [], {}, None, 0
    FakeWorker.die_on, FakeWorker.heavy, FakeWorker.live, FakeWorker.live_at_start = {}, {}, 0, []
    for k, v in kw.items():
        setattr(FakeWorker, k, v)
    monkeypatch.setattr(A.subprocess, "Popen", FakeWorker)
    monkeypatch.setattr(A, "blender", lambda: "blender")          # the command is only built, never run: no Blender
    monkeypatch.setenv("WORLDKIT_GPU_MACHINE", "1")
    return A


def test_run_sheet_merges_the_workers(tmp_path, monkeypatch):
    """Workers share one queue (each takes the next asset when free) and write views_<i>.json /
    views_flat_<i>.json; the parent merges them into the files the contact sheet and the run's results read."""
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books", "crane"))
    assert A.run_sheet(str(tmp_path), None, 3, poll=0) == 0
    assert FakeWorker.started == ["0", "1", "2"]
    views = json.loads((tmp_path / "views.json").read_text())
    assert sorted(views) == ["books", "crane", "room"]
    assert json.loads((tmp_path / "views_flat.json").read_text()) == {str(tmp_path / "views/crane/crane.png"): 0.001}
    assert not list(tmp_path.glob("views_[0-9]*.json")) and not (tmp_path / "sheet_queue").exists()


def test_sheet_queue_is_heaviest_first_and_claimed_once(tmp_path):
    """The queue lists a set seen from inside first (the first worker's memory is the most any asset needs);
    two workers taking turns never get the same asset, and an empty queue says None."""
    import assets as A
    from worldkit import modeling as M
    rep = {"cup": {"entry": {}}, "room": {"entry": {"role": "set", "review_frame": [1, 9]}},
           "hall": {"entry": {"role": "set"}}, "bad": {"error": "x"}}
    (tmp_path / "assets.json").write_text(json.dumps(rep))
    q, names = A.sheet_queue(str(tmp_path), None)
    assert names == ["room", "hall", "cup"] and A.queue_left(q) == 3
    got = [M.claim(q, w) for w in ("0", "1", "0")]
    assert got == ["room", "hall", "cup"] and M.claim(q, "1") is None and A.queue_left(q) == 0
    assert sorted(os.listdir(os.path.join(q, "taken"))) == ["0000_room.0", "0001_hall.1", "0002_cup.0"]
    q, names = A.sheet_queue(str(tmp_path), {"cup", "hall"})                # a fresh queue, only those
    assert names == ["hall", "cup"] and not os.path.exists(os.path.join(q, "taken"))


def test_sheet_scheduler_adds_workers_while_memory_holds():
    """may_add: a worker starts only when every running one has rendered (its memory measured), assets wait,
    the cap allows it, and VRAM and RAM hold one more as big as the biggest so far."""
    import assets as A
    assert A.may_add(0, 0, 5, 6, 0, 0, None, None)                         # the first one: always
    assert not A.may_add(0, 0, 0, 6, 0, 0, None, None)                     # nothing to render
    assert A.may_add(2, 2, 5, 6, 12000, 40000, 5000, 6000)
    assert not A.may_add(2, 1, 5, 6, 12000, 40000, 5000, 6000)             # one still loading
    assert not A.may_add(2, 2, 5, 6, 5500, 40000, 5000, 6000)              # the card: 5500 < 1.15 x 5000
    assert not A.may_add(2, 2, 5, 6, 12000, 6500, 5000, 6000)              # the RAM
    assert not A.may_add(6, 6, 5, 6, 90000, 90000, 5000, 6000)             # the cap
    assert not A.may_add(2, 2, 0, 6, 90000, 90000, 5000, 6000)             # the queue is empty
    assert not A.may_add(2, 2, 5, 6, 90000, 90000, None, None)             # not measured yet


def test_run_sheet_auto_fills_the_card(tmp_path, monkeypatch):
    """--jobs auto on a 24 GB card: one worker, then one more each time all have rendered and the card holds
    another (5 GB each, margin 2.4 GB): 4 workers, never a 5th; every asset rendered once."""
    smi = tmp_path / "smi.json"
    smi.write_text(json.dumps({"used": {"0": 0}}))
    hwp = tmp_path / "hw.json"
    hwp.write_text(json.dumps({"gpus": [{"index": 0, "name": "RTX 4090", "vram_mb": 24576, "used_mb": 0}],
                               "cpu_cores": 32, "ram_mb": 65536, "ram_free_mb": 50000, "disk_free_gb": 100}))
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", str(hwp))
    monkeypatch.setenv("WORLDKIT_FAKE_SMI", str(smi))
    names = ["room_a", "room_b"] + [f"prop{k:02d}" for k in range(16)]
    A = _fake_sheet(tmp_path, monkeypatch, names, smi=str(smi), per_mb=5000)
    assert A.run_sheet(str(tmp_path), None, "auto", poll=0) == 0
    assert FakeWorker.started == ["0", "1", "2", "3"]
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == sorted(names)


def test_run_sheet_retries_a_crashed_asset_alone(tmp_path, monkeypatch):
    """2026-12-07: a worker crashed on the Escher room (CUDA illegal memory access, six workers on a 16 GB card) and
    the room was simply missing. Now what the worker finished is kept, the asset it was on is retried once, alone,
    after the queue is done; the run succeeds if the retry does."""
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books", "crane"), die_on={"books": 1})
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 0
    assert FakeWorker.started == ["0", "1", "2"]                   # 0 dies on books, 1 takes crane, 2 retries books
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == ["books", "crane", "room"]


def test_run_sheet_reports_an_asset_that_crashes_twice(tmp_path, monkeypatch):
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books", "crane"), die_on={"books": 2})
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 137
    assert FakeWorker.started == ["0", "1", "2"]                   # one retry, not more
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == ["crane", "room"]


def test_run_sheet_does_not_restart_a_start_up_crash(tmp_path, monkeypatch):
    """A worker that dies before taking anything is not restarted (no endless loop)."""
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books"), die_after={"0": 0})
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 137
    assert FakeWorker.started == ["0"]


def test_run_sheet_retry_waits_for_the_others(tmp_path, monkeypatch):
    """Several workers: the crashed asset is retried by a worker running alone on the card (the others have
    exited), and nothing the other workers rendered is lost."""
    names = ["room_a", "room_b"] + [f"prop{k}" for k in range(6)]
    A = _fake_sheet(tmp_path, monkeypatch, names, die_on={"room_b": 1})
    assert A.run_sheet(str(tmp_path), None, 3, poll=0) == 0
    assert FakeWorker.live_at_start[-1] == 1                       # the retry started alone
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == sorted(names)


def test_run_sheet_resumes_what_this_build_rendered(tmp_path, monkeypatch):
    """A run that stopped part-way (a crash twice, a machine gone; its outputs were pushed as it went and come back
    with launch --resume): the next sheet renders only what is missing, keeps the rest, and a rebuild
    (assets.blend newer than the views) or --fresh renders everything again."""
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books", "crane"), die_on={"books": 2})
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 137
    FakeWorker.started = []
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 0
    assert FakeWorker.started == ["0"]                               # one worker, for books only
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == ["books", "crane", "room"]
    assert not (tmp_path / "sheet_queue").exists()
    FakeWorker.started = []
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 0 and FakeWorker.started == []   # all there: no worker
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == ["books", "crane", "room"]
    FakeWorker.started = []
    assert A.run_sheet(str(tmp_path), None, 1, poll=0, fresh=True) == 0 and FakeWorker.started == ["0"]
    os.utime(tmp_path / "assets.blend", (time.time() + 60, time.time() + 60))   # rebuilt: every view is stale
    FakeWorker.started = []
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 0 and FakeWorker.started == ["0"]


def test_run_sheet_resumes_an_interrupted_worker(tmp_path, monkeypatch):
    """The machine went away mid-sheet: views_<i>.json (written after every asset, pushed to storage) still list
    what that worker finished; they are kept, with their images found under OUT/views/<name>/ even when the
    recorded path was another machine's."""
    A = _fake_sheet(tmp_path, monkeypatch, ("room", "books", "crane"))
    img = tmp_path / "views" / "room" / "room.png"
    img.parent.mkdir(parents=True)
    img.write_text("")
    (tmp_path / "views_3.json").write_text(json.dumps({"room": ["/workspace/out/assets/views/room/room.png"]}))
    assert A.run_sheet(str(tmp_path), None, 1, poll=0) == 0
    assert FakeWorker.started == ["0"]
    v = json.loads((tmp_path / "views.json").read_text())
    assert sorted(v) == ["books", "crane", "room"] and v["room"] == [str(img)]
    assert not (tmp_path / "views_3.json").exists()


def test_run_sheet_auto_sizes_by_the_biggest_worker(tmp_path, monkeypatch):
    """--jobs auto sizes the next worker by the biggest worker's own VRAM (nvidia-smi per process), not the
    average: a 8 GB room next to a 3 GB one leaves room for 2 workers on 24 GB, not 3."""
    smi = tmp_path / "smi.json"
    smi.write_text(json.dumps({"used": {"0": 0}, "apps": {}}))
    hwp = tmp_path / "hw.json"
    hwp.write_text(json.dumps({"gpus": [{"index": 0, "name": "RTX 4090", "vram_mb": 24576, "used_mb": 0}],
                               "cpu_cores": 32, "ram_mb": 65536, "ram_free_mb": 50000, "disk_free_gb": 100}))
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", str(hwp))
    monkeypatch.setenv("WORLDKIT_FAKE_SMI", str(smi))
    names = ["room_a", "room_b"] + [f"prop{k:02d}" for k in range(8)]
    A = _fake_sheet(tmp_path, monkeypatch, names, smi=str(smi), per_mb=3000, heavy={"room_a": 8000})
    assert A.run_sheet(str(tmp_path), None, "auto", poll=0) == 0
    assert FakeWorker.started == ["0", "1"]
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == sorted(names)


def test_run_sheet_adds_no_worker_after_a_crash(tmp_path, monkeypatch):
    """A crash means memory was short: --jobs auto stops growing (the retry still runs, alone)."""
    smi = tmp_path / "smi.json"
    smi.write_text(json.dumps({"used": {"0": 0}, "apps": {}}))
    hwp = tmp_path / "hw.json"
    hwp.write_text(json.dumps({"gpus": [{"index": 0, "name": "RTX 4090", "vram_mb": 24576, "used_mb": 0}],
                               "cpu_cores": 32, "ram_mb": 65536, "ram_free_mb": 50000, "disk_free_gb": 100}))
    monkeypatch.setenv("WORLDKIT_HW_PROFILE", str(hwp))
    monkeypatch.setenv("WORLDKIT_FAKE_SMI", str(smi))
    names = ["room_a"] + [f"prop{k:02d}" for k in range(12)]
    A = _fake_sheet(tmp_path, monkeypatch, names, smi=str(smi), per_mb=2000, die_on={"prop00": 1})
    assert A.run_sheet(str(tmp_path), None, "auto", poll=0) == 0
    assert FakeWorker.live_at_start[-1] == 1 and max(FakeWorker.live_at_start) <= 2
    assert sorted(json.loads((tmp_path / "views.json").read_text())) == sorted(names)


def test_sheet_workers_reuse_the_synced_scene():
    """A set's cameras and frames render in one worker with Cycles' persistent data on (the BVH and textures
    stay synced between its views), and workers take assets from the shared queue."""
    src = open(os.path.join(REPO, "worldkit", "modeling.py")).read()
    assert "use_persistent_data = True" in src and "claim(queue" in src and '"--queue"' in src


def test_sheet_renders_on_the_gpu():
    """The review sheet put Cycles' preferences on OptiX but left scene.cycles.device on CPU: every view rendered
    on the rented machine's CPU (12 s a book, 90 s a room on an RTX 4090, 2026-12-06). The sheet entry sets the
    scene's device and every render loop asserts it."""
    src = open(os.path.join(REPO, "worldkit", "modeling.py")).read()
    assert "gpu.use_gpu(bpy.context.scene)" in src and "gpu.assert_on_gpu(sc)" in src
    g = open(os.path.join(REPO, "worldkit", "gpu.py")).read()
    assert 'sc.cycles.device = "GPU" if info else "CPU"' in g
    # every engine module that renders sets the scene's device (render.device / finish presets / gpu.use_gpu)
    for dp, _, fs in os.walk(os.path.join(REPO, "worldkit")):
        for f in fs:
            if f.endswith(".py") and "examples" not in dp:
                t = open(os.path.join(dp, f)).read()
                if "ops.render.render(" in t:
                    assert any(k in t for k in ("use_gpu(", "assert_on_gpu(", "def device(")), f


def test_wet_names_are_words():
    src = open(os.path.join(REPO, "worldkit", "worldqa.py")).read()
    ns = {}
    exec(src[src.index("def is_wet_name"):src.index("def wet_materials")], ns)
    f = ns["is_wet_name"]
    assert f("wet_floor") and f("Wet Sand") and f("river_wet.001") and f("wet")
    assert not f("WetFloorSign_01") and not f("sweater") and not f("Wetland")


def _stamp(**kw):
    s = {"engine": {"commit": "e1", "dirty": False}, "project": {"commit": "p1", "dirty": False},
         "assets": ["crane", "room"], "built": ["crane", "room"], "only": None, "external": []}
    s.update(kw)
    return s


def test_prebuilt_problems_keep_the_run_reproducible():
    """A laptop build stands in for the machine's (no ~40 s CPU rebuild on a paid GPU, 2026-12-06) only when it is
    what the launch commits make: same commits, clean, packed, every asked asset built."""
    import assets as A
    assert A.prebuilt_problems(_stamp(), "e1", "p1") == []
    assert A.prebuilt_problems(_stamp(only=["room"], built=["room"]), "e1", "p1", ["room"]) == []
    cases = {"no BUILD.json": A.prebuilt_problems(None, "e1", "p1"),
             "engine built at": A.prebuilt_problems(_stamp(), "e2", "p1"),
             "project had uncommitted": A.prebuilt_problems(_stamp(project={"commit": "p1", "dirty": True}), "e1", "p1"),
             "outside the .blend": A.prebuilt_problems(_stamp(external=["/home/x/tex.jpg"]), "e1", "p1"),
             "not built": A.prebuilt_problems(_stamp(built=["crane"]), "e1", "p1", ["room"]),
             "asks for every asset": A.prebuilt_problems(_stamp(only=["room"], built=["room"]), "e1", "p1")}
    for frag, probs in cases.items():
        assert any(frag in p for p in probs), (frag, probs)


def test_prebuilt_build_made_before_its_commit_matches_it():
    """2026-12-07: a build made on uncommitted files, committed as they were, was refused (commit label + dirty) and
    cost a 47 min laptop rebuild that changed nothing. Same tree = same build; a different tree still falls back to
    the commit rule."""
    import assets as A
    dirty = _stamp(project={"commit": "p0", "dirty": True, "tree": "T1"})
    assert A.prebuilt_problems(dirty, "e1", "p1", trees={"project": "T1"}) == []
    probs = A.prebuilt_problems(dirty, "e1", "p1", trees={"project": "T2"})
    assert any("project built at" in p for p in probs) and any("uncommitted" in p for p in probs)
    assert A.prebuilt_problems(dirty, "e1", "p1") != []                 # no launch tree: the commit rule


def test_draft_review_allows_drift_not_an_unusable_build():
    """2026-12-07: a full laptop build made before a 3-room edit was refused and the user asked for the review
    without a rebuild: --draft takes the drift (printed, DRAFT.md), never a build that can't render."""
    import assets as A
    drifted = _stamp(project={"commit": "p0", "dirty": True})
    assert A.prebuilt_problems(drifted, "e1", "p1") != []
    assert A.prebuilt_problems(drifted, "e1", "p1", draft=True) == []
    assert A.prebuilt_drift(drifted, "e1", "p1") and A.prebuilt_drift(_stamp(), "e1", "p1") == []
    for bad in (dict(external=["/x.jpg"]), dict(built=["crane"])):
        assert A.prebuilt_problems(_stamp(**bad), "e1", "p1", ["room"], draft=True) != []
    assert A.prebuilt_problems(None, "e1", "p1", draft=True) != []
    note = A.draft_note(["project built at p0"], {"room": {"ref": "model/room@11"}, "x": {}}, ["room"])
    assert note[0].startswith("**DRAFT") and "room@11" in note[-1]


def test_repo_state_tree_equals_the_commit_that_records_the_files(tmp_path):
    """The stamp's tree for uncommitted changes is the tree of the commit made from them next, and asking for it
    changes nothing in the repo (no stash entry, the files and the index as they were)."""
    import subprocess
    from worldkit import modeling as M
    import assets as A

    def g(*a):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q")
    (tmp_path / "rooms.py").write_text("BROOM = 1\n")
    g("add", "-A")
    g("commit", "-qm", "a")
    clean = M.repo_state(str(tmp_path / "rooms.py"))
    assert clean["dirty"] is False and clean["tree"] == A.commit_tree(str(tmp_path), "HEAD")
    (tmp_path / "rooms.py").write_text("BROOM = 2\n")
    st = M.repo_state(str(tmp_path))
    assert st["dirty"] and st["commit"] == clean["commit"] and st["tree"] != clean["tree"]
    assert g("stash", "list") == "" and (tmp_path / "rooms.py").read_text() == "BROOM = 2\n"
    assert g("status", "--porcelain") == "M rooms.py"
    g("commit", "-qam", "b")
    assert A.commit_tree(str(tmp_path), "HEAD") == st["tree"]


def test_prebuilt_plan_lands_where_the_job_reads(tmp_path, monkeypatch):
    """cloud.py puts the build at runs/<run>/out/<manifest out>/assets: the machine pulls runs/<run>/out to its
    output root and job.py --assets reads <out root>/<out>/assets."""
    import assets as A
    import cloud
    for f in A.PREBUILT_FILES:
        (tmp_path / f).write_text("{}")
    (tmp_path / "BUILD.json").write_text(json.dumps(_stamp()))
    parts, files = cloud.prebuilt_plan({"name": "loop_room"}, str(tmp_path), "e1", "p1", ["--only", "crane,room"])
    assert parts == ["out", "loop_room", "assets"] and len(files) == len(A.PREBUILT_FILES)
    src = open(os.path.join(REPO, "scripts", "job.py")).read()
    assert 'aout = os.path.join(out, "assets")' in src and 'm.get("out", os.path.join("out", m.get("name", "job")))' in src
    import pytest
    with pytest.raises(SystemExit):
        cloud.prebuilt_plan({"name": "x"}, str(tmp_path), "e2", "p1", [])            # other commit: refused
    with pytest.raises(SystemExit):
        cloud.prebuilt_plan({"name": "x", "out": "/abs"}, str(tmp_path), "e1", "p1", [])


def test_job_rechecks_the_prebuilt_on_the_machine(tmp_path):
    """job.py --assets --prebuilt checks the stamp against the machine's checkouts before rendering anything."""
    import job
    def head(d):
        return subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    proj = tmp_path / "proj"
    proj.mkdir()
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / "job.json").write_text("{}")
    subprocess.run(["git", "-C", str(proj), "add", "."], check=True)
    subprocess.run(["git", "-C", str(proj), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
                   check=True)
    aout = tmp_path / "assets"
    aout.mkdir()
    import assets as A
    for f in A.PREBUILT_FILES:
        (aout / f).write_text("{}")
    good = _stamp(engine={"commit": head(REPO), "dirty": False}, project={"commit": head(str(proj)), "dirty": False})
    (aout / "BUILD.json").write_text(json.dumps(good))
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 0
    (aout / "BUILD.json").write_text(json.dumps(dict(good, project={"commit": "old", "dirty": False})))
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 2
    # a draft review takes the drifted build, writes why and the versions it shows
    (aout / "BUILD.json").write_text(json.dumps(dict(good, project={"commit": "old", "dirty": True})))
    (aout / "assets.json").write_text(json.dumps({"room": {"ref": "model/room@11"}, "crane": {"ref": "model/crane@3"}}))
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}, draft=True) == 0
    note = (aout / "DRAFT.md").read_text()
    assert "DRAFT review" in note and "project built at old" in note and "room@11" in note and "crane" not in note
    (aout / "BUILD.json").write_text(json.dumps(good))
    os.remove(aout / "assets.blend")
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}) == 2
    assert job.prebuilt_check(str(proj / "job.json"), str(aout), {"room"}, draft=True) == 2   # unusable: still refused


def test_gpu_utilization_summary():
    from worldkit import gpu
    s = gpu.summarize_utilization(["0, 300", "95, 2100", "100, 2200", "garbage", "40, 1800"])
    assert s == {"mean": 58.8, "busy": 0.5, "peak": 100.0, "mem_peak_mib": 2200.0, "samples": 4}
    assert gpu.summarize_utilization([]) == {}
    with gpu.Utilization() as u:                       # no GPU here: an empty summary, never an error
        pass
    assert isinstance(u.summary, dict)


def test_set_reviews_render_the_delivery_frame():
    """Set reviews render 1080 px wide (9:16) and finely sampled: at 720 px / 64 samples the GPU idled (2026-12-06)."""
    from worldkit import modeling as M
    assert M.SET_REVIEW[0] >= 1080 and M.SET_REVIEW[1] >= 256 and M.REVIEW == (720, 64)


def test_unit_ref_latest_for_previews(tmp_path, monkeypatch):
    """2026-12-07: a preview of the current rooms either showed the old approved units or rebuilt every new room on
    the paid GPU machine's CPU (GPU idle). WORLDKIT_ASSET_VERSIONS=latest shows the newest unit whose QA did not
    fail; the default stays the approved one."""
    from worldkit import library as lib
    from worldkit import modeling as M
    monkeypatch.setattr(lib, "ROOT", str(tmp_path))
    for v, verdict in ((1, "ok"), (2, "warn"), (3, "error")):
        d = tmp_path / "model" / "room" / f"v{v}"
        d.mkdir(parents=True)
        (d / "item.json").write_text(json.dumps({"kind": "model", "name": "room", "version": v,
                                                 "params": {"qa_verdict": verdict}, "files": []}))
    lock = {"room": {"ref": "model/room@1"}}
    assert M.unit_ref("room", lock, "approved") == "model/room@1"
    assert M.unit_ref("room", lock, "latest") == "model/room@2"           # v3 failed QA
    assert M.unit_ref("room", {}, "latest") == "model/room@2"
    assert M.unit_ref("hall", {}, "latest") is None and M.unit_ref("room", {}, "approved") is None
    monkeypatch.setenv("WORLDKIT_ASSET_VERSIONS", "newest")
    with pytest.raises(ValueError):
        M.unit_ref("room", lock)


def test_final_refuses_latest_asset_versions(tmp_path):
    """Unapproved units never reach a final: job.py stops before anything runs."""
    (tmp_path / "job.json").write_text(json.dumps({"name": "x", "shots": [{"id": "A", "scene": "s.py"}]}))
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "job.py"), str(tmp_path / "job.json")],
                       capture_output=True, text=True, cwd=tmp_path,
                       env=dict(os.environ, WORLDKIT_ASSET_VERSIONS="latest", WORLDKIT_OUT_ROOT=str(tmp_path)))
    assert r.returncode != 0 and "never a final" in r.stderr


def test_library_follows_the_data_root(tmp_path):
    """2026-12-07: a GPU machine pulls the engine data to $WORLDKIT_DATA (/opt/worldkit/data) but the library looked
    in <engine>/data/library: every unit was "not found" and the preview failed. The library (and every data path)
    follows WORLDKIT_DATA; WORLDKIT_LIBRARY still wins."""
    code = "import sys; sys.path.insert(0, %r); from worldkit import library; print(library.ROOT)" % REPO
    env = {k: v for k, v in os.environ.items() if k not in ("WORLDKIT_LIBRARY", "WORLDKIT_DATA")}
    run = lambda **e: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                     env=dict(env, **e)).stdout.strip()
    assert run(WORLDKIT_DATA=str(tmp_path)) == str(tmp_path / "library")
    assert run(WORLDKIT_DATA=str(tmp_path), WORLDKIT_LIBRARY="/x/lib") == "/x/lib"
    assert run() == os.path.join(REPO, "data", "library")


def test_no_data_path_skips_the_data_root():
    """Guard for the class: engine code never joins <engine>/data/... without $WORLDKIT_DATA on the same line."""
    import re
    bad = []
    for d in ("worldkit", "scripts", "post"):
        for root, _dirs, files in os.walk(os.path.join(REPO, d)):
            for f in files:
                if not f.endswith(".py") or f == "config.py":
                    continue
                p = os.path.join(root, f)
                for i, line in enumerate(open(p, errors="replace"), 1):
                    if re.search(r'join\((REPO|ENGINE|engine|HERE|ROOT_DIR)\s*,\s*"data"', line) \
                            and "WORLDKIT_DATA" not in line:
                        bad.append(f"{os.path.relpath(p, REPO)}:{i}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_unit_ref_missing_pin_is_named(tmp_path, monkeypatch):
    """An approved unit missing from the library fails with where it looked; "latest" with no unit at all builds
    live (None) instead of falling back to a pin that is not there."""
    from worldkit import library as lib
    from worldkit import modeling as M
    monkeypatch.setattr(lib, "ROOT", str(tmp_path))
    with pytest.raises(KeyError, match="not in the library"):
        M.unit_ref("room", {"room": {"ref": "model/room@8"}}, "approved")
    assert M.unit_ref("room", {"room": {"ref": "model/room@8"}}, "latest") is None
