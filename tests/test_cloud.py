"""Cloud runs (scripts/cloud.py, scripts/cloud_boot.sh, docker/): the pure parts, no network, no Vast, no Docker."""
import datetime
import json
import os
import re
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import cloud as C  # noqa: E402


def test_read_kv_and_r2_conf(tmp_path, monkeypatch):
    p = tmp_path / "r2"
    p.write_text("# keys\nexport R2_ACCESS_KEY_ID=abc\nR2_SECRET_ACCESS_KEY = 'def'\n\n"
                 "R2_ENDPOINT=https://x.r2.cloudflarestorage.com\nR2_BUCKET=worldkit\n")
    p.chmod(0o600)
    c = C.r2_conf(str(p))
    assert c["R2_ACCESS_KEY_ID"] == "abc" and c["R2_SECRET_ACCESS_KEY"] == "def" and c["R2_BUCKET"] == "worldkit"
    env = C.rclone_env(c)
    assert env["RCLONE_CONFIG_WK_TYPE"] == "s3" and env["RCLONE_CONFIG_WK_PROVIDER"] == "Cloudflare"
    assert env["RCLONE_CONFIG_WK_NO_CHECK_BUCKET"] == "true"          # a bucket-scoped token cannot list buckets
    p.write_text("R2_ACCESS_KEY_ID=abc\n")
    with pytest.raises(SystemExit):
        C.r2_conf(str(p))


def test_local_store_is_an_alias_remote(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_CLOUD_STORE_DIR", str(tmp_path))
    c = C.store_conf()
    assert c["LOCAL_DIR"] == str(tmp_path)
    assert C.rclone_env(c) == {"RCLONE_CONFIG": "/dev/null", "RCLONE_CONFIG_WK_TYPE": "alias",
                               "RCLONE_CONFIG_WK_REMOTE": str(tmp_path)}


def test_vast_query():
    q = C.vast_query("RTX_4090", disk_gb=80)
    assert "gpu_name=RTX_4090" in q and "disk_space>=80" in q and "reliability>0.99" in q and "verified=true" in q
    q = C.vast_query("RTX 4090, L40S", min_vram=24, datacenter=True, extra="geolocation in [FR,DE]")
    assert "gpu_name in [RTX_4090,L40S]" in q and "gpu_ram>=24 " in q and "datacenter=true" in q   # Vast: GB
    assert q.endswith("geolocation in [FR,DE]")
    assert "cpu_ram>=64 " in q and "cpu_cores_effective>=16 " in q                # the default host minimums
    q = C.vast_query("RTX_4090", min_ram=0, min_cpus=0)
    assert "cpu_ram" not in q and "cpu_cores" not in q
    assert "num_gpus=1 " in C.vast_query("RTX_4090")
    q = C.vast_query("RTX_4090", gpus=4)                       # a final split over 4 cards (2026-12-08)
    assert "num_gpus=4 " in q and "num_gpus=1" not in q
    with pytest.raises(ValueError):
        C.vast_query(gpus=0)
    assert C.main.__code__ and "--gpus" in open(C.__file__).read()


def test_rank_counts_bandwidth_and_storage():
    cheap_gpu_dear_bw = {"id": 1, "dph_total": 0.30, "inet_down_cost": 0.05, "inet_up_cost": 0.05, "storage_cost": 0.1}
    dearer_gpu_free_bw = {"id": 2, "dph_total": 0.35, "inet_down_cost": 0.0, "inet_up_cost": 0.0, "storage_cost": 0.1}
    # 2 h, 10 GB in, 3 GB out: 0.60 + 0.65 vs 0.70 + 0
    ranked = C.rank([cheap_gpu_dear_bw, dearer_gpu_free_bw], hours=2, down_gb=10, up_gb=3, disk_gb=80)
    assert [o["id"] for o in ranked] == [2, 1]
    assert C.estimate(dearer_gpu_free_bw, 2, 10, 3, 80) == pytest.approx(0.70 + 80 * 0.1 * 2 / 720)
    bid = {"id": 3, "dph_total": 0.4, "min_bid": 0.2}
    assert C.estimate(bid, 1, 0, 0, 0, interruptible=True) == pytest.approx(0.2)


def test_run_id_and_env_arg():
    t = datetime.datetime(2026, 12, 3, 14, 5, 9, tzinfo=datetime.timezone.utc)
    assert C.run_id("Pyramid GPU", "look", t) == "pyramid-gpu-look-20261203-140509"
    assert C.env_arg({"WK_RUN": "a-1", "RCLONE_CONFIG_WK_ENDPOINT": "https://x.r2.cloudflarestorage.com"}) == \
        "-e WK_RUN=a-1 -e RCLONE_CONFIG_WK_ENDPOINT=https://x.r2.cloudflarestorage.com"
    with pytest.raises(ValueError):
        C.env_arg({"WK_RUN": "a b"})                               # would split in Vast's docker options
    with pytest.raises(ValueError):
        C.env_arg({"WK_RUN": "x;rm -rf /"})


def test_boot_cmd_fetches_this_runs_boot_and_becomes_it(tmp_path):
    """Vast's args mode runs `bash -c boot_cmd()` as the container: the boot script must replace that shell (exec),
    in the foreground, so the container lives as long as it does and a stop's SIGTERM reaches its trap."""
    cmd = C.boot_cmd()
    assert "$WK_BUCKET/runs/$WK_RUN/boot.sh" in cmd and "exec bash" in cmd and "nohup" not in cmd
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "rclone").write_text('#!/usr/bin/env bash\n[[ "$1" == copyto ]] && echo "$2" > "$TMPD/src" && '
                                   'printf \'echo "pid $$"; echo "args $*"\\n\' > "$3"\n')
    (bindir / "rclone").chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", TMPD=str(tmp_path), WK_BUCKET="bk", WK_RUN="r1",
               WK_BOOT=str(tmp_path / "boot.sh"))
    out = subprocess.run(["bash", "-c", cmd + '\necho "never: exec replaced this shell"', ], env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0 and (tmp_path / "src").read_text().strip() == "wk:bk/runs/r1/boot.sh"
    assert out.stdout.startswith("pid ") and "never" not in out.stdout


def test_vast_rents_in_args_mode(monkeypatch):
    """No --ssh: Vast's ssh mode rebuilt the image on every rental (apt-get from the host's mirror: 30 min stuck on
    2026-12-04). The global options go first: --args takes every token after it."""
    calls = []
    monkeypatch.setattr(C, "vastai_bin", lambda: "vastai")
    monkeypatch.setattr(C.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0, stdout='{"success": true, "new_contract": 7}', stderr=""))
    C.Vast("KEY").create(123, "img:tag", 80, "-e A=1", "the boot", "run1", bid=0.3)
    argv = calls[0]
    assert argv[:4] == ["vastai", "--api-key", "KEY", "--raw"] and "--ssh" not in argv and "--onstart-cmd" not in argv
    assert argv[-5:] == ["--entrypoint", "bash", "--args", "-c", "the boot"]
    assert argv.index("--bid_price") < argv.index("--args") and "--cancel-unavail" in argv


def _git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True,
                   env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                            GIT_COMMITTER_EMAIL="t@t"))


def test_input_plan_skips_what_git_carries(tmp_path):
    repo = tmp_path / "reels"
    (repo / "vid" / "gpu").mkdir(parents=True)
    (repo / "vid" / "blender").mkdir()
    (repo / "vid" / "assets" / "polyhaven").mkdir(parents=True)
    (repo / "assets" / "external" / "mixamo").mkdir(parents=True)
    (repo / "vid" / "blender" / "scene.py").write_text("x = 1\n")                 # tracked: git brings it
    (repo / "vid" / "assets" / "polyhaven" / "rock.jpg").write_bytes(b"jpg")      # untracked asset
    (repo / "assets" / "external" / "mixamo" / "walk.fbx").write_bytes(b"fbx")    # private, mapped elsewhere
    job = {"name": "vid", "bundle": {"root": "../..", "prefix": "vid",
                                     "files": ["vid/blender/*.py", "vid/gpu/job.json"],
                                     "dirs": ["vid/assets/polyhaven"],
                                     "private": ["assets/external/mixamo/*.fbx -> vid/assets/mixamo/"]}}
    jp = repo / "vid" / "gpu" / "job.json"
    jp.write_text(json.dumps(job))
    _git(repo, "init", "-q")
    _git(repo, "add", "vid/blender/scene.py", "vid/gpu/job.json")
    _git(repo, "commit", "-qm", "init")
    root_rel, items = C.input_plan(str(jp))
    assert root_rel == "."
    dests = sorted(arc for _, arc in items)
    assert dests == ["vid/assets/mixamo/walk.fbx", "vid/assets/polyhaven/rock.jpg"]
    staged = tmp_path / "stage"
    C.stage(items, str(staged))
    assert (staged / "vid/assets/mixamo/walk.fbx").read_bytes() == b"fbx"


def test_boot_script_parses_and_reads_every_run_field():
    boot = os.path.join(ROOT, "scripts", "cloud_boot.sh")
    subprocess.run(["bash", "-n", boot], check=True)
    text = open(boot).read()
    for key in ("engine", "project", "job", "job_args", "data_prefix", "inputs_prefix", "inputs_root", "max_hours"):
        assert f'd["{key}"]' in text, key                         # the spec cloud.py writes is what boot reads
    src = open(os.path.join(ROOT, "scripts", "cloud.py")).read()
    for key in ("data_prefix", "inputs_prefix", "inputs_root", "max_hours", "job_args"):
        assert f'"{key}":' in src, key


def _tag_tree(tmp_path):
    import shutil
    root = tmp_path / "repo"
    shutil.copytree(os.path.join(ROOT, "scripts"), root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(ROOT, "assets", "vendor"), root / "assets" / "vendor")
    (root / "docker").mkdir()
    shutil.copy(os.path.join(ROOT, "docker", "Dockerfile"), root / "docker" / "Dockerfile")
    return root


def test_image_tags_change_only_for_the_targets_built_from_the_change(tmp_path):
    """A change to one tool's setup (or to a later stage) must not change the tags of the images before it: else a
    Wan or motion tweak would force a rebuild of every image."""
    sys.path.insert(0, os.path.join(ROOT, "docker"))
    import tag as T
    root = _tag_tree(tmp_path)
    df = str(root / "docker" / "Dockerfile")
    tags = lambda: {t: T.tag(t, df, str(root))[0] for t in ("render", "gen3d", "ai")}
    t0 = tags()
    (root / "scripts" / "motiongen_setup.sh").write_text("# changed\n")             # copied by ai only
    t1 = tags()
    assert t1["render"] == t0["render"] and t1["gen3d"] == t0["gen3d"] and t1["ai"] != t0["ai"]
    (root / "scripts" / "gen3d_setup.sh").write_text("# changed\n")                 # gen3d and what builds on it
    t2 = tags()
    assert t2["render"] == t0["render"] and t2["gen3d"] != t1["gen3d"] and t2["ai"] != t1["ai"]
    text = open(df).read()
    open(df, "w").write(text.replace("FROM gen3d AS ai\n", "FROM gen3d AS ai\n# a comment\n"))
    assert tags() == t2                                                               # comments do not count
    open(df, "w").write(text.replace("--only motion", "--only motion --personal"))
    t3 = tags()
    assert t3["render"] == t2["render"] and t3["gen3d"] == t2["gen3d"] and t3["ai"] != t2["ai"]


def test_every_copy_source_exists_and_is_hashed():
    sys.path.insert(0, os.path.join(ROOT, "docker"))
    import tag as T
    _, files = T.tag("ai")
    assert "scripts/gpu_cloud_setup.sh" in files and "scripts/motiongen_setup.sh" in files
    assert not any("__pycache__" in f for f in files)


def test_launch_options_after_the_manifest_and_job_args_after_dashes(monkeypatch):
    seen = {}
    monkeypatch.setattr(C, "cmd_launch", lambda a: seen.update(vars(a)) or 0)
    C.main(["launch", "job.json", "--look", "--provider", "docker", "--gpu", "L40S", "--", "--only", "E,F"])
    assert seen["job"] == "job.json" and seen["look"] and seen["provider"] == "docker" and seen["gpu"] == "L40S"
    assert seen["job_args"] == ["--only", "E,F"]


def test_sync_follows_links_in_engine_data(tmp_path, monkeypatch):
    """data/mocap/cmu was a symlink to the reels' clips: rclone skips links by default, so 40 clips never reached
    the GPU machine (which then had only the image's 14)."""
    calls = []

    class FakeStore:
        def path(self, *p):
            return "wk:b/" + "/".join(p)

        def copy(self, src, dst, excludes=(), extra=()):
            calls.append((src, dst, list(extra)))
    C.do_sync(FakeStore(), None, ["hf/**"])
    assert calls and "--copy-links" in calls[0][2]


T0 = datetime.datetime(2026, 12, 3, 12, 0, tzinfo=datetime.timezone.utc).timestamp()


def _iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()


def _rec(**kw):
    r = {"rented": _iso(T0), "max_hours": 12, "bid": None,
         "pricing": {"price": 0.40, "down_gb": 10, "up_gb": 2, "disk": 80, "inet_down_cost": 0.01,
                     "inet_up_cost": 0.02, "storage_cost": 0.15}}
    r.update(kw)
    return r


def test_bill_from_real_times():
    # machine ended 2.5 h after renting: 2.5 x 0.40 + (10 x 0.01 + 2 x 0.02) + 80 x 0.15 x 2.5 / 720
    b = C.bill(_rec(), {"ended": _iso(T0 + 2.5 * 3600)})
    assert b["hours"] == pytest.approx(2.5) and b["compute"] == pytest.approx(1.0)
    assert b["bandwidth"] == pytest.approx(0.14) and b["storage"] == pytest.approx(80 * 0.15 * 2.5 / 720, abs=1e-3)
    assert b["total"] == pytest.approx(1.18, abs=0.01)
    assert C.bill(_rec(), None, now=T0 + 3600)["hours"] == pytest.approx(1.0)      # still running: up to now
    assert C.bill(_rec(ended=_iso(T0 + 1800)), None)["hours"] == pytest.approx(0.5)  # destroyed by the guard
    assert C.bill({"rented": _iso(T0)}) is None                                    # docker run: no pricing


@pytest.mark.parametrize("status,finished,state,minutes,action,why", [
    (None, None, None, 5, "gone", "no longer exists"),
    (None, None, "loading", 10, "wait", "starting"),
    (None, None, "loading", 20, "destroy", "never started"),                       # silent: grace 0 here
    ({"time": 0, "phase": "running"}, None, "running", 50, "destroy", "heartbeat stopped"),
    ({"time": 47, "phase": "running", "frames": 3}, None, "running", 50, "wait", "running"),
    ({"time": 45, "phase": "done"}, "DONE", "running", 50, "destroy", "self-destroy did not happen"),
    ({"time": 12 * 60 + 40, "phase": "running"}, None, "running", 12 * 60 + 41, "destroy", "time cap"),
    ({"time": 49, "phase": "running"}, None, "offline", 50, "destroy", "offline"),
    ({"time": 49, "phase": "running"}, None, "exited", 50, "destroy", "did not finish"),
])
def test_watch_decision(status, finished, state, minutes, action, why):
    st = dict(status, time=_iso(T0 + status["time"] * 60)) if status else None
    got, reason, _ = C.watch_decision(_rec(), st, finished, state, T0 + minutes * 60, grace_min=0)
    assert got == action and why in reason, reason


def test_watch_waits_the_grace_then_destroys():
    now = T0 + 6 * 60
    msg = "b52e5eea86aa: Retrying in 1 second"                                    # the first real run's stuck pull
    a, why, host = C.watch_decision(_rec(), None, None, "loading", now, msg=msg)
    assert a == "error" and "image pull fails" in why and "3 min" in why and host
    assert C.watch_decision(_rec(), None, None, "loading", now + 120, msg=msg, err_since=now)[0] == "error"
    a, why, host = C.watch_decision(_rec(), None, None, "loading", now + 180, msg=msg, err_since=now)
    assert a == "destroy" and host
    assert C.watch_decision(_rec(), None, None, "loading", now, msg="Downloading 1.2GB/3.5GB")[0] == "wait"
    st = {"time": _iso(now - 60), "phase": "running"}                            # booted: pull messages are old news
    assert C.watch_decision(_rec(), st, None, "running", now, msg="Retrying in 1 second")[0] == "wait"
    st = {"time": _iso(now - 6 * 60), "phase": "running"}                         # stale heartbeat: error, then destroy
    assert C.watch_decision(_rec(), st, None, "running", now + 9 * 60)[0] == "error"
    assert C.watch_decision(_rec(), st, None, "running", now + 9 * 60, err_since=now + 5 * 60)[0] == "destroy"


def test_watch_gives_an_advancing_pull_time():
    """The 47 GB ai image outlasted boot_min while every layer still completed: alive, not the host's fault."""
    msg = "e519f05c9dcf: Pull complete"
    now = T0 + 20 * 60                                                            # past boot_min (15)
    assert C.watch_decision(_rec(), None, None, "loading", now, msg=msg, moved=now - 60)[0] == "wait"
    a, why, host = C.watch_decision(_rec(), None, None, "loading", now, msg=msg, moved=now - 16 * 60)
    assert a == "error" and "unchanged for 16 min" in why and host                # stalled: the host's pull
    late = T0 + (C.PULL_MAX_MIN + 1) * 60                                         # advancing, but too slow to keep
    assert C.watch_decision(_rec(), None, None, "loading", late, msg=msg, moved=late - 60)[0] == "error"
    assert C.watch_decision(_rec(), None, None, "loading", now, msg="", moved=now - 60)[0] == "error"   # no message
    assert C.watch_decision(_rec(), None, None, "loading", T0 + 10 * 60, msg=msg)[0] == "wait"         # within boot


def test_watch_leaves_a_paused_interruptible_machine():
    st = {"time": _iso(T0), "phase": "running"}
    assert C.watch_decision(_rec(bid=0.2), st, None, "stopped", T0 + 90 * 60)[0] == "wait"
    a, _, host = C.watch_decision(_rec(), st, None, "stopped", T0 + 90 * 60, grace_min=0)
    assert a == "destroy" and not host                                    # on-demand: stuck, billing; ours, not the host's


def test_watch_loop_counts_the_grace_across_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    C.save_run("r1", dict(_rec(), instance=9, rented=_iso(time.time() - 60), offer={"id": 1, "machine_id": 5}))

    class Store:
        def __init__(self, conf):
            pass

        def cat(self, *a):
            return None

        def exists(self, *a):
            return False
    destroyed, clock = [], [time.time()]
    monkeypatch.setattr(C, "Store", Store)
    monkeypatch.setattr(C, "store_conf", lambda: {})
    monkeypatch.setattr(C, "_destroy", lambda rec: destroyed.append(rec["instance"]))
    monkeypatch.setattr(C, "machine_state", lambda rec: ("loading", "abc: Retrying in 5 seconds"))
    monkeypatch.setattr(C.time, "time", lambda: clock[0])
    monkeypatch.setattr(C.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    C.main(["watch", "r1", "--interval", "60"])                           # error at t, t+1, t+2 min; destroyed at t+3
    assert destroyed == [9] and C.load_runs()["r1"]["ended"]
    assert {"m5", "o1"} <= set(json.load(open(tmp_path / "bad_hosts.json")))   # the host is skipped next time


def test_r2_key_file_checks_the_values_and_stays_private(tmp_path):
    ep = "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com"
    t = C.r2_text("a" * 32, "b" * 64, ep + "/worldkit", "")                      # bucket pasted inside the endpoint
    assert "R2_ENDPOINT=" + ep + "\n" in t and "R2_BUCKET=worldkit\n" in t
    assert "R2_ENDPOINT=https://x1.eu.r2.cloudflarestorage.com" in C.r2_text("a" * 32, "b" * 64,
                                                                             "https://x1.eu.r2.cloudflarestorage.com", "wk-01")
    for bad in (("a" * 32, "b" * 64, "x1.r2.cloudflarestorage.com", "wk"), ("a" * 32, "b" * 64, ep, "My Bucket"),
                ("short", "b" * 64, ep, "worldkit"), ("a" * 32, "b" * 59, ep, "worldkit")):   # 59: a cut paste
        with pytest.raises(ValueError):
            C.r2_text(*bad)
    p = tmp_path / "conf" / "r2"
    C.write_secret(str(p), t)
    assert (p.stat().st_mode & 0o777) == 0o600 and C.r2_conf(str(p))["R2_BUCKET"] == "worldkit"


def test_download_size_follows_links_and_skips_excluded(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "clip.bvh").write_bytes(b"x" * 1000)
    data = tmp_path / "data"
    (data / "mocap").mkdir(parents=True)
    (data / "mocap" / "cmu").symlink_to(shared)                    # like data/mocap/cmu -> the reels' clips
    (data / "hf").mkdir()
    (data / "hf" / "model.bin").write_bytes(b"y" * 5000)           # excluded from the upload
    assert C.du_gb([str(data)], ["hf/**"]) == pytest.approx(1000 / 1e9)
    assert C.du_gb([str(data)]) == pytest.approx(6000 / 1e9)


class _R:
    def __init__(self, rc, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_missing_object_is_not_an_unreachable_store(monkeypatch):
    """Measured on R2 (2026-12-03): a missing object answers rc 0 with nothing; no network answers rc 5. A guard that
    read "no network" as "missing" would destroy a working machine (no heartbeat) or drop a live one."""
    st = C.Store.__new__(C.Store)
    st.bucket = "b"
    for rc, out, want in ((0, "x\n", "x\n"), (0, "", None), (3, "", None), (4, "", None)):
        monkeypatch.setattr(st, "run", lambda *a, rc=rc, out=out, **k: _R(rc, out))
        assert st.cat("runs", "r", "status.json") == want
    monkeypatch.setattr(st, "run", lambda *a, **k: _R(5, "", "dial tcp: i/o timeout"))
    with pytest.raises(C.CloudError):
        st.cat("runs", "r", "status.json")
    with pytest.raises(C.CloudError):
        st.exists("runs", "r", "DONE")


def test_gone_means_absent_from_a_successful_instance_list():
    assert C.vast_state_in([{"id": 7, "actual_status": "running"}], "7") == "running"
    assert C.vast_state_in([{"id": 8, "actual_status": "running"}], 7) is None
    assert C.vast_state_in([], 7) is None


def test_watch_does_nothing_while_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    C.save_run("r1", {"provider": "vast", "instance": 7, "rented": "2026-12-03T10:00:00+00:00", "max_hours": 12,
                      "ended": None, "pricing": {"price": 0.4}})

    class Offline:
        def __init__(self, *a):
            pass

        def cat(self, *a):
            raise C.CloudError("storage unreachable")

        exists = cat
    destroyed = []
    monkeypatch.setattr(C, "Store", Offline)
    monkeypatch.setattr(C, "store_conf", lambda: {})
    monkeypatch.setattr(C, "_destroy", lambda rec: destroyed.append(rec))
    monkeypatch.setattr(C, "machine_state", lambda rec: (_ for _ in ()).throw(C.CloudError("vast unreachable")))
    C.main(["watch", "r1", "--once"])
    assert destroyed == [] and not C.load_runs()["r1"]["ended"]          # still watched, nothing decided


def test_vast_destroy_confirms_and_verifies(monkeypatch):
    v = C.Vast.__new__(C.Vast)
    calls, listed = [], [[{"id": 7}], []]
    monkeypatch.setattr(v, "run", lambda *a, raw=True: calls.append(a) or "destroying instance 7.")
    monkeypatch.setattr(v, "instances", lambda: listed.pop(0) if len(listed) > 1 else listed[0])
    v.destroy(7, checks=3, wait=0)
    assert calls[0] == ("destroy", "instance", "7", "-y")               # no "[y/N]" prompt left unanswered
    monkeypatch.setattr(v, "instances", lambda: [{"id": 7}])             # "Aborted." and still running
    with pytest.raises(C.CloudError):
        v.destroy(7, checks=2, wait=0)


def test_a_failed_host_is_skipped_next_time(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    rec = {"offer": {"id": 61536516, "machine_id": 4242}}
    assert C.mark_bad_host(rec, "no heartbeat", "r1") == ["m4242", "o61536516"]
    bad = C.bad_hosts()
    assert C.is_bad({"id": 1, "machine_id": 4242}, bad)                 # same machine, new offer
    assert C.is_bad({"id": 61536516, "machine_id": None}, bad)
    assert not C.is_bad({"id": 2, "machine_id": 7}, bad)


RCLONE_LOCAL = os.path.join(ROOT, "tools", "rclone", "rclone")


def _boot(tmp_path, on_run_json=""):
    """Run cloud_boot.sh against a local folder store, with a fake curl (records the self-destroy) and an rclone
    wrapper that runs `on_run_json` (shell, $PPID = the boot script) when the run spec is fetched."""
    if not os.path.exists(RCLONE_LOCAL):
        pytest.skip("rclone not installed (scripts/cloud_setup.sh --rclone-only)")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "curl").write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/curl.calls\n')
    (bin_ / "rclone").write_text(f'#!/bin/bash\ncase "$*" in *run.json*) {on_run_json} ;; esac\n'
                                 f'exec {RCLONE_LOCAL} "$@"\n')
    for f in ("curl", "rclone"):
        os.chmod(bin_ / f, 0o755)
    store = tmp_path / "store"
    (store / "b" / "runs" / "r1").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", WK_WORKDIR=str(tmp_path / "w"), WK_BUCKET="b",
               WK_RUN="r1", WK_HEARTBEAT="1", RCLONE_CONFIG="/dev/null", RCLONE_CONFIG_WK_TYPE="alias",
               RCLONE_CONFIG_WK_REMOTE=str(store), CONTAINER_ID="123", CONTAINER_API_KEY="k")
    p = subprocess.run(["bash", os.path.join(ROOT, "scripts", "cloud_boot.sh")], env=env, capture_output=True,
                       text=True, timeout=60)
    calls = tmp_path / "curl.calls"
    run = store / "b" / "runs" / "r1"
    beat = (run / "status.json").stat().st_mtime if (run / "status.json").exists() else None
    import time
    time.sleep(2.5)                                                       # an orphaned heartbeat would beat again
    after = (run / "status.json").stat().st_mtime if (run / "status.json").exists() else None
    return p, (calls.read_text() if calls.exists() else ""), run, beat == after


def test_boot_destroys_the_machine_when_it_ends(tmp_path):
    p, calls, run, quiet = _boot(tmp_path)                                # no run.json: the run fails at once
    assert p.returncode == 2, p.stdout
    assert (run / "FAILED").exists() and "destroying instance 123" in (run / "boot.log").read_text()
    assert calls.count("DELETE") == 1 and "/instances/123/" in calls
    assert quiet


def test_boot_crash_still_destroys(tmp_path):
    p, calls, run, quiet = _boot(tmp_path, on_run_json="kill -HUP $PPID")  # the script dies outside any finish call
    assert "ended unexpectedly" in p.stdout, p.stdout
    assert (run / "FAILED").exists()
    assert calls.count("DELETE") == 1
    assert quiet                                                          # the heartbeat died with it


def test_boot_marks_pushed_and_clears_an_earlier_machines_markers(tmp_path):
    # 2026-12-04: a run died in the model-cache upload after its final push: PUSHED says its outputs are final
    run = tmp_path / "store" / "b" / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "PUSHED").write_text("0")                                     # left by an earlier machine of the run
    (run / "FAILED").write_text("1")
    marks = tmp_path / "marks.txt"
    p, calls, run, quiet = _boot(tmp_path, on_run_json=f"ls {run} > {marks}")
    assert "PUSHED" not in marks.read_text() and "FAILED" not in marks.read_text()   # cleared before the run starts
    assert (run / "PUSHED").exists() and (run / "FAILED").exists()       # this machine's own, at its end


def _fetch_store(markers, monkeypatch, tmp_path, gone):
    class Fake:
        def __init__(self, conf):
            self.ran = []

        def exists(self, *p):
            return p[-1] in markers or p[-1] == "out"

        def cat(self, *p):
            return json.dumps({"mode": "final"}) if p[-1] == "run.json" else None

        def path(self, *p):
            return "wk:" + "/".join(p)

        def run(self, *a, **k):
            self.ran.append(a)
    monkeypatch.setattr(C, "Store", Fake)
    monkeypatch.setattr(C, "store_conf", lambda: {})
    monkeypatch.setattr(C, "STATE", str(tmp_path))
    monkeypatch.setattr(C, "machine_state", lambda rec: (None if gone else "exited", ""))
    C.save_run("r1", {"instance": 7, "job": str(tmp_path / "job.json")})


def test_fetch_imports_a_pushed_run_once_its_machine_is_gone(monkeypatch, tmp_path, capsys):
    _fetch_store({"PUSHED"}, monkeypatch, tmp_path, gone=True)
    assert C.main(["fetch", "r1"]) == 1                                  # past the gate: looks for the archive
    out = capsys.readouterr().out
    assert "(no DONE marker): importing them" in out and "no results archive yet" in out


def test_fetch_waits_while_a_pushed_runs_machine_still_exists(monkeypatch, tmp_path):
    _fetch_store({"PUSHED"}, monkeypatch, tmp_path, gone=False)           # still uploading the model cache
    with pytest.raises(SystemExit):
        C.main(["fetch", "r1"])
    _fetch_store(set(), monkeypatch, tmp_path, gone=True)                 # no PUSHED: the outputs may be partial
    with pytest.raises(SystemExit):
        C.main(["fetch", "r1"])


def test_boot_sigterm_pushes_but_keeps_the_machine(tmp_path):
    p, calls, run, quiet = _boot(tmp_path, on_run_json="kill -TERM $PPID")  # host stops the container: it resumes
    assert p.returncode == 143, p.stdout
    assert "DELETE" not in calls and not (run / "FAILED").exists() and not (run / "DONE").exists()
    assert json.load(open(run / "status.json"))["phase"] == "stopped"
    assert quiet


import cloud_mail as M  # noqa: E402


def test_mail_settings_are_checked_and_survive_the_env():
    text = ("SMTP_HOST=smtp.gmail.com\nSMTP_PORT=587\nSMTP_USER=me@example.com\nSMTP_PASS=p@ss w/rd=\"x\n"
            "MAIL_TO=a@example.com, b@example.org\n")
    c = M.check(M.parse(text))
    assert c["SMTP_SECURITY"] == "starttls" and c["MAIL_FROM"] == "me@example.com"
    assert M.recipients(c) == ["a@example.com", "b@example.org"]
    v = M.encode(text)
    assert C.env_arg({"WK_MAIL": v})                                       # any password passes Vast's --env
    assert M.decode(v)["SMTP_PASS"] == 'p@ss w/rd="x'
    assert M.check(dict(c, SMTP_PORT="465", SMTP_SECURITY=""))["SMTP_SECURITY"] == "ssl"
    for bad in ({"SMTP_PORT": "abc"}, {"MAIL_TO": "nobody"}, {"SMTP_PASS": ""}, {"SMTP_HOST": "smtp gmail"}):
        with pytest.raises(ValueError):
            M.check(dict(c, **bad))


class _FakeSmtp:
    """A plain SMTP server on localhost that keeps what it receives."""

    def __init__(self):
        import socket
        import threading
        self.got, self.sock = [], socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            rf, f = conn.makefile("rb"), conn.makefile("wb")
            f.write(b"220 fake\r\n"); f.flush()
            data = None
            for raw in iter(rf.readline, b""):
                line = raw.decode(errors="replace").rstrip("\r\n")
                if data is not None:
                    if line == ".":
                        self.got.append("\n".join(data)); data = None
                        f.write(b"250 ok\r\n"); f.flush()
                    else:
                        data.append(line)
                    continue
                cmd = line[:4].upper()
                if cmd in ("EHLO", "HELO"):
                    f.write(b"250 fake\r\n")
                elif cmd == "DATA":
                    data = []; f.write(b"354 go\r\n")
                elif cmd == "QUIT":
                    f.write(b"221 bye\r\n"); f.flush(); break
                else:
                    f.write(b"250 ok\r\n")
                f.flush()
            conn.close()


def test_mail_send_reaches_the_server():
    srv = _FakeSmtp()
    M.send({"SMTP_HOST": "127.0.0.1", "SMTP_PORT": str(srv.port), "SMTP_SECURITY": "none", "SMTP_USER": "m@x.io",
            "SMTP_PASS": "-", "MAIL_TO": "you@x.io"}, "[worldkit] DONE r1", "all good")
    assert len(srv.got) == 1 and "Subject: [worldkit] DONE r1" in srv.got[0] and "all good" in srv.got[0]


def test_boot_emails_the_result_before_destroying(tmp_path, monkeypatch):
    srv = _FakeSmtp()
    store_run = tmp_path / "store" / "b" / "runs" / "r1"
    store_run.mkdir(parents=True)
    (store_run / "mail.py").write_text(open(os.path.join(ROOT, "scripts", "cloud_mail.py")).read())
    monkeypatch.setenv("WK_MAIL", M.encode(f"SMTP_HOST=127.0.0.1\nSMTP_PORT={srv.port}\nSMTP_SECURITY=none\n"
                                           "SMTP_USER=m@x.io\nSMTP_PASS=-\nMAIL_TO=you@x.io\n"))
    monkeypatch.setenv("WK_PRICE", "0.40")
    p, calls, run, _ = _boot(tmp_path)                                    # no run.json: FAILED, exit 2
    assert p.returncode == 2 and "mail: sent" in p.stdout, p.stdout
    assert len(srv.got) == 1
    import email
    msg = email.message_from_string(srv.got[0])
    m = msg.get_payload(decode=True).decode()
    assert msg["Subject"] == "[worldkit] FAILED r1"
    assert "Result:   FAILED" in m and "could not fetch the run" in m and "exit 2" in m
    assert "fetch r1" in m and "compute" in m
    assert calls.count("DELETE") == 1                                     # and then it destroyed itself


def test_tag_parent_names_the_stage_built_from():
    tagpy = os.path.join(ROOT, "docker", "tag.py")
    run = lambda t: subprocess.run([sys.executable, tagpy, t, "--parent"], capture_output=True, text=True).stdout.split()
    import importlib.util
    spec = importlib.util.spec_from_file_location("tagmod", tagpy)
    tagmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tagmod)
    assert run("gen3d") == ["render", tagmod.tag("render")[0]]                # gen3d builds on the render image
    assert run("ai") == ["gen3d", tagmod.tag("gen3d")[0]]


def test_smoke_script_covers_every_target():
    text = open(os.path.join(ROOT, "docker", "smoke.sh")).read()
    subprocess.run(["bash", "-n", os.path.join(ROOT, "docker", "smoke.sh")], check=True)
    stages = re.findall(r"^FROM \S+ AS (\w+)", open(os.path.join(ROOT, "docker", "Dockerfile")).read(), re.M)
    for t in [s for s in stages if s != "base"]:
        assert re.search(rf"^\s*{t}\)", text, re.M), f"docker/smoke.sh has no check for target {t}"


def test_ai_tools_never_change_the_render_image():
    """render hashes (copies) only its own setup files: an AI tool change (ai_setup.sh, gen3d_setup.sh...) must not
    give render a new tag, which would rebuild and re-push it and every image built on it."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tagmod", os.path.join(ROOT, "docker", "tag.py"))
    tagmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tagmod)
    render = set(tagmod.tag("render")[1])
    for f in ("scripts/ai_setup.sh", "scripts/gen3d_setup.sh", "scripts/autorig_setup.sh", "scripts/motiongen_setup.sh"):
        assert f not in render, f"render copies {f}"
    assert "scripts/ai_setup.sh" in tagmod.tag("ai")[1]
    code = "\n".join(l for l in open(os.path.join(ROOT, "scripts", "gpu_cloud_setup.sh")).read().splitlines()
                     if not l.lstrip().startswith("#"))                        # its code, not its usage text
    for tool in ("ComfyUI", "MMAudio", "make_env", "torch_index"):              # the core script installs no AI tool
        assert tool not in code, tool


def test_seed_copies_earlier_outputs_in_order(tmp_path, monkeypatch):
    """launch --seed: the realism run starts from the night run's frames (A Q B J) and the render run's (C-I), copied
    inside storage; a later seed wins for the same file."""
    monkeypatch.setenv("WORLDKIT_CLOUD_STORE_DIR", str(tmp_path / "store"))
    try:
        st = C.Store(C.store_conf())
    except SystemExit:
        pytest.skip("no rclone here")
    root = tmp_path / "store" / "worldkit" / "runs"
    for run, files in (("night", {"A/f_0000.png": "night", "C/f_0600.png": "night-final"}),
                       ("render", {"C/f_0600.png": "guide", "D/f_0780.png": "guide"})):
        (root / run).mkdir(parents=True)
        (root / run / "run.json").write_text("{}")
        for rel, text in files.items():
            f = root / run / "out" / "final" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
    assert C.seed_outputs(st, "real", ["night", "render"], dry=True) == ["night", "render"]
    assert not (root / "real").exists()                                   # a dry run copies nothing
    C.seed_outputs(st, "real", ["night", "render"])
    out = root / "real" / "out" / "final"
    assert (out / "A" / "f_0000.png").read_text() == "night" and (out / "D" / "f_0780.png").read_text() == "guide"
    assert (out / "C" / "f_0600.png").read_text() == "guide"              # the later seed wins
    with pytest.raises(SystemExit):
        C.seed_outputs(st, "real", ["nope"])


def test_seed_uploads_a_local_output_folder_where_the_job_writes(tmp_path, monkeypatch):
    """2026-12-08: a fetched final's storage is purged; its frames, on the laptop, seed an upscale run. They land
    under the run's outputs at the same place as in the job's local tree (the machine's WORLDKIT_OUT_ROOT)."""
    monkeypatch.setenv("WORLDKIT_CLOUD_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.delenv("WORLDKIT_OUT_ROOT", raising=False)
    try:
        st = C.Store(C.store_conf())
    except SystemExit:
        pytest.skip("no rclone here")
    proj = tmp_path / "proj"
    final = proj / "out" / "loop" / "final"
    (final / "A" / "frames").mkdir(parents=True)
    (final / "A" / "frames" / "f_0000.png").write_text("frame")
    (proj / "job.json").write_text("{}")
    assert C.local_seed(str(final), str(proj / "job.json")) == "out/loop/final"
    with pytest.raises(SystemExit):
        C.local_seed(str(tmp_path), str(proj / "job.json"))                      # outside the job's tree
    with pytest.raises(SystemExit):
        C.seed_outputs(st, "up", [str(final)])                                   # no job (a resume)
    C.seed_outputs(st, "up", [str(final)], dry=True, job_path=str(proj / "job.json"))
    root = tmp_path / "store" / "worldkit" / "runs"
    assert not (root / "up").exists()
    C.seed_outputs(st, "up", [str(final)], job_path=str(proj / "job.json"))
    assert (root / "up" / "out" / "out" / "loop" / "final" / "A" / "frames" / "f_0000.png").read_text() == "frame"


def test_launch_skips_side_tasks_whose_outputs_are_local(tmp_path):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "jar.jpg").write_bytes(b"jpg")
    m = {"gpu_tasks": [{"id": "gen3d", "cmd": "x", "creates": {"for_each": "photos/*.jpg",
                                                                "path": "models/{stem}/model.glb"}},
                       {"id": "other", "cmd": "y"}]}
    job_path = str(tmp_path / "job.json")
    assert C.skip_tasks(m, job_path) == []
    (tmp_path / "models" / "jar").mkdir(parents=True)
    (tmp_path / "models" / "jar" / "model.glb").write_bytes(b"glb")
    assert C.skip_tasks(m, job_path) == ["--skip-task", "gen3d"]
    assert C.skip_tasks(m, job_path, ["--skip-task", "gen3d"]) == []


@pytest.mark.parametrize("flags, bid", [([], None), (["--interruptible"], True), (["--on-demand"], False)])
def test_launch_rents_bid_machines_by_default(monkeypatch, flags, bid):
    seen = {}
    monkeypatch.setattr(C, "cmd_launch", lambda a: seen.update(vars(a)) or 0)
    C.main(["launch", "job.json", "--final", *flags])
    assert seen["interruptible"] is bid                       # None: decided by the mode (bid_machine)


def test_bid_machines_except_asset_reviews():
    assert C.bid_machine("final") is True and C.bid_machine("preview") is True
    assert C.bid_machine("assets") is False                   # short, and an outbid machine costs a relaunch
    assert C.bid_machine("assets", True) is True and C.bid_machine("final", False) is False


def _boot_part(start, end):
    text = open(os.path.join(ROOT, "scripts", "cloud_boot.sh")).read()
    return text[text.index(start):text.index(end, text.index(start)) + len(end)]


def test_boot_reads_the_budget_and_the_frames_the_job_wants(tmp_path):
    py = _boot_part("import json, re, shlex, sys", "print(\"JOB_ARGS=(")
    py = py[:py.rindex("\n")]                                    # up to the JOB_ARGS line (bash quoting follows)
    run = tmp_path / "run.json"
    d = {"engine": {"dir": "e", "branch": "b", "commit": "c"}, "project": {"dir": "p", "branch": "b", "commit": "c"},
         "job": "j.json", "data_prefix": "d", "inputs_prefix": "i", "inputs_root": ".", "max_hours": 2,
         "mode": "final", "budget": 2.5, "job_args": ["--final", "--every", "2", "--only", "F,G", "--no-after"]}
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert "BUDGET=2.5" in out and "EVERY=2" in out and "ONLY=F,G" in out and "MODE=final" in out
    d.pop("budget")
    d["job_args"] = ["--final"]
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert "BUDGET=''" in out and "EVERY=''" in out and "NO_RENDER=''" in out
    d["job_args"] = ["--final", "--after-only", "--only", "F,G"]
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert "NO_RENDER=1" in out
    d["env"] = {"WORLDKIT_UPSCALE_BENCH": "3b,7b", "WK_RUN": "other", "lower": "x", "A": "it's"}
    run.write_text(json.dumps(d))
    out = subprocess.run([sys.executable, "-c", py, str(run)], capture_output=True, text=True, check=True).stdout
    assert "export WORLDKIT_UPSCALE_BENCH=3b,7b" in out and "export A='it'\"'\"'s'" in out
    assert "WK_RUN" not in out and "lower" not in out                 # the boot's own names, bad names: dropped


def test_launch_env_values_are_checked():
    assert C.job_env(["WORLDKIT_UPSCALE_BENCH=3b,7b", "X=a=b"]) == {"WORLDKIT_UPSCALE_BENCH": "3b,7b", "X": "a=b"}
    for bad in (["lower=1"], ["NOEQUALS"], ["WK_RUN=x"], ["RCLONE_CONFIG=/x"], ["PATH=/x"]):
        with pytest.raises(SystemExit):
            C.job_env(bad)


def test_boot_budget_check_calls_budget_py_with_the_run(tmp_path):
    fn = _boot_part("budget_check() {", "\n}")
    seen = tmp_path / "args.txt"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "python3").write_text(f'#!/bin/bash\necho "$@" > {seen}\ncp {seen} {seen}.first 2>/dev/null\n'
                                    f'echo "\\$1.20 of \\$2.5 projected"\n')
    (bindir / "python3").chmod(0o755)
    script = (f'log() {{ echo "LOG $*"; }}\n{fn}\nW={tmp_path}; ENGINE=/eng; JOB=/p/job.json; MODE=final; BUDGET=2.5\n'
              f'EVERY=2; ONLY=F,G; NO_RENDER=1; WK_PRICE=0.45; WK_MAIL=x\nbudget_check\ncat "$W/budget"\n'
              f'BUDGET=""; rm -f {seen}; budget_check; test ! -e {seen} && echo NO-BUDGET-NO-CALL\n')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin"))
    assert "$1.20 of $2.5 projected" in r.stdout and "NO-BUDGET-NO-CALL" in r.stdout, r.stdout + r.stderr
    args = (tmp_path / "args.txt.first").read_text()
    for part in ("/eng/scripts/budget.py check", "--price 0.45", "--budget 2.5", "--every 2", "--only F,G", "--no-render",
                 f"--mail {tmp_path}/mail.py", "--mode final", "--job /p/job.json"):
        assert part in args, (part, args)


def test_boot_model_cache_fills_comfyui_and_keeps_new_models(tmp_path):
    """2026-12-04: each realism machine downloaded Wan (~32 GB) from Hugging Face for 15-25 paid minutes."""
    head = _boot_part("WK_MODEL_CACHE=", '--include "*.gguf")')
    funcs = _boot_part("models_in() {", "\n}") + "\n" + _boot_part("models_out() {", "\n}")
    calls = tmp_path / "rclone.txt"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "rclone").write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
    (bindir / "rclone").chmod(0o755)
    tools = tmp_path / "tools"

    def run(make_comfy):
        if make_comfy:
            (tools / "ComfyUI" / "models").mkdir(parents=True, exist_ok=True)
        calls.unlink(missing_ok=True)
        script = (f'log() {{ echo "LOG $*"; }}\nRCLONE=(rclone -q)\nWK_BUCKET=bk\nWORLDKIT_TOOLS={tools}\n{head}\n'
                  f'{funcs}\nmodels_in\nmodels_out\n')
        subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True,
                       env=dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin"))
        return calls.read_text().splitlines() if calls.exists() else []

    assert run(False) == []                                      # a render machine: no ComfyUI, no model traffic
    got = run(True)
    models = str(tools / "ComfyUI" / "models")
    assert got[0].startswith(f"-q copy wk:bk/model-cache {models}") and "--include *.safetensors" in got[0]
    assert got[1].startswith("-q copyto wk:bk/model-cache/realism_bench.json")      # the shared card speeds
    assert got[2].startswith(f"-q copy {models} wk:bk/model-cache --ignore-existing --min-size 1M")
    assert len(got) == 3                                         # no speed measured here: nothing to merge back


def test_boot_merges_the_realism_bench_into_the_shared_one(tmp_path):
    funcs = _boot_part("models_out() {", "\nPY\n") + _boot_part('  "${RCLONE[@]}" copyto "$W/realism_bench.shared', "\n}")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    store = tmp_path / "store"
    store.mkdir()
    (store / "realism_bench.json").write_text(json.dumps({"NVIDIA L40S": {"speed": 0.5}, "NVIDIA GeForce RTX 4090":
                                                         {"speed": 0.1}}))
    # a fake rclone over a folder: "copyto SRC DST", wk:x/model-cache being the store folder
    fake = "\n".join(['#!/bin/bash',
                      'args=(); for a in "$@"; do [[ $a == -q ]] || args+=("$a"); done',
                      '[[ ${args[0]} == copyto ]] || exit 0',
                      'm() { echo "${1/wk:x\\/model-cache/STORE}"; }',
                      'cp "$(m "${args[1]}")" "$(m "${args[2]}")"', ""]).replace("STORE", str(store))
    (bindir / "rclone").write_text(fake)
    (bindir / "rclone").chmod(0o755)
    (tmp_path / "tools" / "ComfyUI" / "models").mkdir(parents=True)
    (tmp_path / "realism_bench.json").write_text(json.dumps({"NVIDIA GeForce RTX 4090": {"speed": 0.24}}))
    script = "\n".join(['log() { echo "LOG $*"; }', "RCLONE=(rclone -q)", f"W={tmp_path}",
                        "WK_MODEL_CACHE=wk:x/model-cache", f"COMFY_MODELS={tmp_path}/tools/ComfyUI/models",
                        "MODEL_FILES=()", funcs, "models_out", ""])
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                       env=dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin"))
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.load(open(store / "realism_bench.json"))
    assert got == {"NVIDIA L40S": {"speed": 0.5}, "NVIDIA GeForce RTX 4090": {"speed": 0.24}}


def test_ai_offers_rank_by_dollars_per_realism_chunk():
    bench = {"NVIDIA GeForce RTX 4090": {"speed": 0.6}}
    sp, src = C.realism_speed(bench, "RTX 4090", 24)
    assert src == "measured" and abs(sp - 0.6 / 2.5) < 1e-9       # 24 GB: the 14B streams from RAM (offload)
    sp48, src48 = C.realism_speed(bench, "L40S", 48)
    assert src48 == "table" and sp48 == 0.5                       # 48 GB: no offload, table speed until measured
    offers = [{"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.40}, {"id": 2, "gpu_name": "L40S", "dph_total": 0.80}]
    speed = {1: sp / sp48, 2: 1.0}
    ranked = C.rank(offers, 1.0, 0, 0, 0, speed=lambda o: speed[o["id"]])
    assert [o["id"] for o in ranked] == [2, 1]                    # $0.80 / 0.5 beats $0.40 / 0.24
    assert [o["id"] for o in C.rank(offers, 1.0, 0, 0, 0)] == [1, 2]   # by price alone: the 4090


def test_default_target_runs_render_and_realism_on_one_machine():
    m = {"after": "python3 {repo}/post/realism.py auto {out} --shots '{only}'"}
    assert C.default_target(m, "final") == "ai"
    assert C.default_target(m, "final", ["--no-after"]) == "render"           # realism later, elsewhere
    assert C.default_target(m, "look") == "render"
    assert C.default_target({"after": "python3 post/reelpost.py x"}, "final") == "render"
    assert C.default_target({}, "final") == "render"


def test_run_end_email_shows_the_setup_before_the_job(tmp_path):
    line = next(ln for ln in open(os.path.join(ROOT, "scripts", "cloud_boot.sh")) if 'echo "Setup:' in ln)
    (tmp_path / "started").write_text("2026-12-04T12:19:00Z\n")
    (tmp_path / "job_started").write_text("2026-12-04T12:28:30Z\n")
    r = subprocess.run(["bash", "-c", f"W={tmp_path}\n{line}"], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "Setup:    10 min before the job started (boot, image, data, model cache)"
    (tmp_path / "job_started").unlink()
    assert subprocess.run(["bash", "-c", f"W={tmp_path}\n{line}"], capture_output=True, text=True).stdout == ""


def test_watch_names_an_outbid_bid_machine_and_does_not_blame_the_host():
    """2026-12-04: a bid machine stayed "created" 25 min with its image loaded: outbid, not a broken host."""
    msg = "Successfully loaded ghcr.io/nebula1230/worldkit-env:ai-fb6f12631093"
    a, why, host = C.watch_decision(_rec(bid=0.367), None, None, "created", T0 + 25 * 60, msg=msg, grace_min=0)
    assert a == "destroy" and "outbid" in why and host is False
    a, why, host = C.watch_decision(_rec(bid=0.367), None, None, "created", T0 + 5 * 60, msg=msg)
    assert a == "wait"                                            # still within the boot time
    a, why, host = C.watch_decision(_rec(), None, None, "created", T0 + 25 * 60, msg=msg, grace_min=0)
    assert a == "destroy" and "outbid" not in why                 # on-demand: the old reading


def test_default_budget_is_two_dollars_a_video():
    """2026-12-04: the target per video is $2; launch warns against it unless --budget or job.json says otherwise."""
    assert C.DEFAULT_BUDGET == 2.0
    src = open(os.path.join(ROOT, "scripts", "cloud.py")).read()
    assert 'm.get("budget", DEFAULT_BUDGET)' in src


def test_conclude_bills_to_the_last_heartbeat_when_the_end_was_not_recorded(monkeypatch):
    """2026-12-05: the laptop was offline for 3 h; when it found the machine gone, "now" billed 3.35 h for a
    22-minute run. The last heartbeat is the end when the machine did not record one."""
    saved = {}
    rec = {"rented": "2026-12-05T17:06:00Z", "pricing": {"price": 0.4, "disk": 80, "storage_cost": 0.1}}
    monkeypatch.setattr(C, "load_runs", lambda: {"r": dict(rec)})
    monkeypatch.setattr(C, "save_run", lambda run, upd: saved.update(upd))

    class St:
        def cat(self, *a):
            return json.dumps({"ended": "", "time": "2026-12-05T17:28:05Z"})
    C.conclude("r", St())
    assert saved["ended"] == "2026-12-05T17:28:05Z" and saved["bill"]["hours"] < 0.4


def test_bundle_is_pinned_at_the_launched_commit(tmp_path):
    """A commit made while a launch uploads must not change what the machine checks out (2026-12-06 failure)."""
    import subprocess
    import cloud
    repo = tmp_path / "r"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    def commit(msg):
        (repo / "f.txt").write_text(msg)
        subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg],
                       check=True)
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    launched = commit("one")
    commit("two")                                          # pushed while the launch was uploading
    out = cloud.bundle_at(str(repo), "main", launched, str(tmp_path / "p.bundle"))
    clone = tmp_path / "c"
    subprocess.run(["git", "clone", "-q", "-b", "main", out, str(clone)], check=True)
    head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == launched


def test_profiles_rank_machines_by_what_the_work_needs():
    """A review (CPU-bound loads and syncs) and a render (GPU-bound) pick different machines: a 4090 on an old Xeon
    wins a render but loses a review to a slower card on a current CPU; cards too slow for the run are dropped."""
    old_4090 = {"id": 1, "gpu_name": "RTX 4090", "cpu_name": "Xeon® E5-2695 v4 ", "dph_total": 0.43}
    tr_4000 = {"id": 2, "gpu_name": "RTX 4000Ada", "cpu_name": "AMD Ryzen Threadripper PRO 5975WX 32-Cores",
               "dph_total": 0.22}
    p40 = {"id": 3, "gpu_name": "Tesla P40", "cpu_name": "Xeon® Gold 6146 ", "dph_total": 0.10}
    odd = {"id": 4, "gpu_name": "Mystery GPU", "cpu_name": "Unknown CPU", "dph_total": 0.2, "total_flops": 41.3}
    assert C.gpu_speed(old_4090) == (1.0, "table") and C.gpu_speed(odd) == (pytest.approx(0.3), "flops")
    assert C.cpu_speed(old_4090) == 0.45 and C.cpu_speed(tr_4000) == 0.78 and C.cpu_speed(odd) == C.CPU_UNKNOWN
    assert C.cpu_speed({"cpu_name": "AMD EPYC 7B12 64-Core Processor"}) == 0.6           # letters in the model
    assert C.cpu_speed({"cpu_name": "Xeon® Gold 6248R "}) == 0.6                         # 2nd gen, not 4th
    assert C.cpu_speed({"cpu_name": "Xeon® Gold 5418Y"}) == 0.78
    offers = [old_4090, tr_4000, p40]
    for profile, best in (("review", 2), ("render", 1)):
        keep, work, line = C.profile_offers(profile, offers, hours=0.2, max_hours=1.0)
        assert [o["id"] for o in keep] == [1, 2], (profile, line)                        # the P40: too slow
        assert C.rank(keep, 0.2, 0, 0, 0, speed=work)[0]["id"] == best, profile
    keep, _w, _l = C.profile_offers("render", [tr_4000], hours=0.5, max_hours=1.0)
    assert not keep                                                                       # 0.5 h / 0.36 > 80 % of 1 h
    assert C.profile_of("assets", "render") == "review" and C.profile_of("final", "render") == "render"
    assert C.profile_of("preview", "gen3d") == "gen3d" and C.profile_of("final", "ai", "x:ai-1") == "ai"


def test_status_line_says_what_is_known():
    # 2026-12-07: fetch purges the run's storage, then `status` read "no status yet (the machine is starting)" for a
    # finished preview, taken for a job that never ran
    beat = {"phase": "done", "time": "2026-12-07T21:38:03Z", "frames": 3, "detail": "exit 0"}
    fetched = {"fetched": "2026-12-07T21:38:38+00:00", "result": "DONE"}
    line = C.status_line("r", fetched, None, None, beat)
    assert "finished and fetched 2026-12-07T21:38" in line and "done at" in line and "[DONE]" in line
    assert "starting" not in line
    assert "finished and fetched" in C.status_line("r", {"fetched": "2026-12-07T21:38:38"}, None, None, None)
    assert "never reported" in C.status_line("r", {"instance": 1}, None, None, None, gone=True)
    assert "starting" in C.status_line("r", {"instance": 1}, None, None, None, gone=False)
    running = C.status_line("r", {"fetched": "x"}, dict(beat, phase="render"), None)       # a --partial fetch
    assert running.startswith("run r: render at") and "fetched" not in running
    assert C.status_line("r", {}, beat, "FAILED").endswith("[FAILED]")


def test_an_outbid_machine_reads_paused_and_is_waited_for():
    # 2026-12-07: the loop_room final's bid machine, outbid 2 min after renting, read "exited" and was destroyed
    outbid = {"id": 1, "actual_status": "exited", "cur_state": "stopped", "intended_status": "stopped", "is_bid": True}
    crashed = {"id": 1, "actual_status": "exited", "cur_state": "running", "intended_status": "running"}
    assert C.vast_machine_state(outbid) == "paused"
    assert C.vast_machine_state(crashed) == "exited"
    assert C.vast_machine_state(dict(outbid, actual_status="running")) == "running"      # resumed
    assert C.vast_state_in([outbid], 1) == "paused"
    st = {"time": _iso(T0 + 49 * 60), "phase": "data"}
    a, why, _ = C.watch_decision(_rec(bid=0.22), st, None, "paused", T0 + 50 * 60, grace_min=0)
    assert a == "wait" and "paused by the host" in why
    assert C.watch_decision(_rec(), st, None, "exited", T0 + 50 * 60, grace_min=0)[0] == "destroy"


def test_a_finished_runs_bill_ends_at_its_last_heartbeat():
    # 2026-12-08: the guard slept with the laptop; the last heartbeat had no end time and status billed a 1.7 h run
    # until the next morning ($11.63 for $2.81)
    beat = {"time": _iso(T0 + 1.7 * 3600), "phase": "running"}
    assert C.bill(_rec(), beat, now=T0 + 7 * 3600, finished=True)["hours"] == pytest.approx(1.7)
    assert C.bill(_rec(), beat, now=T0 + 7 * 3600)["hours"] == pytest.approx(7.0)          # still running: up to now
    assert C.bill(_rec(), dict(beat, ended=_iso(T0 + 1.8 * 3600)), now=T0 + 7 * 3600,
                  finished=True)["hours"] == pytest.approx(1.8)                            # its own end time wins
