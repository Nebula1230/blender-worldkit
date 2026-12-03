"""Cloud runs (scripts/cloud.py, scripts/cloud_boot.sh, docker/): the pure parts, no network, no Vast, no Docker."""
import datetime
import json
import os
import re
import subprocess
import sys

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
    assert "gpu_name in [RTX_4090,L40S]" in q and "gpu_ram>=24576" in q and "datacenter=true" in q
    assert q.endswith("geolocation in [FR,DE]")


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


def test_onstart_fetches_this_runs_boot():
    cmd = C.onstart_cmd()
    assert "$WK_BUCKET/runs/$WK_RUN/boot.sh" in cmd and "nohup bash /root/wk_boot.sh" in cmd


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


def test_build_inputs_match_dockerfile_copies():
    """docker/build.sh hashes the files the Dockerfile copies: a COPY added without the hash input would give an
    image whose tag does not change when that file does."""
    df = open(os.path.join(ROOT, "docker", "Dockerfile")).read()
    copies = set()
    for m in re.finditer(r"^COPY ((?:[^\n]*\\\n)*[^\n]*)$", df, re.M):
        parts = m.group(1).replace("\\\n", " ").split()
        copies.update(p for p in parts[:-1] if not p.startswith("--"))
    sh = open(os.path.join(ROOT, "docker", "build.sh")).read()
    inputs = set(re.search(r"INPUTS=\(([^)]*)\)", sh).group(1).split()) - {"docker/Dockerfile"}
    dirs = set(re.search(r"find ([^-]*) -type f", sh).group(1).split())
    assert {c for c in copies if not c.endswith("/")} == inputs
    assert {c.rstrip("/") for c in copies if c.endswith("/")} == dirs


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
    (None, None, "loading", 30, "destroy", "never started"),                       # image pull failed, host broken
    ({"time": 0, "phase": "running"}, None, "running", 50, "destroy", "heartbeat stopped"),
    ({"time": 45, "phase": "running", "frames": 3}, None, "running", 50, "wait", "running"),
    ({"time": 45, "phase": "done"}, "DONE", "running", 50, "destroy", "self-destroy did not happen"),
    ({"time": 12 * 60 + 40, "phase": "running"}, None, "running", 12 * 60 + 41, "destroy", "time cap"),
])
def test_watch_decision(status, finished, state, minutes, action, why):
    st = dict(status, time=_iso(T0 + status["time"] * 60)) if status else None
    got, reason = C.watch_decision(_rec(), st, finished, state, T0 + minutes * 60)
    assert got == action and why in reason


def test_watch_leaves_a_paused_interruptible_machine():
    st = {"time": _iso(T0), "phase": "running"}
    assert C.watch_decision(_rec(bid=0.2), st, None, "stopped", T0 + 90 * 60)[0] == "wait"
    assert C.watch_decision(_rec(), st, None, "stopped", T0 + 90 * 60)[0] == "destroy"    # on-demand: stuck, billing
