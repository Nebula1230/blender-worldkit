"""scripts/codecheck.py on real throw-away git repositories (a bare origin + clones, no network): a job never
builds old or unknown code silently (2026-12-03: a copied project folder from the day before rendered a whole
preview without the audit fixes)."""
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import codecheck  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("WORLDKIT_"):
            monkeypatch.delenv(k, raising=False)


def git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture
def repos(tmp_path):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    a = tmp_path / "a"
    git(tmp_path, "clone", "-q", str(origin), str(a))
    git(a, "checkout", "-q", "-b", "main")
    (a / "scene.py").write_text("v = 1\n")
    git(a, "add", ".")
    git(a, "commit", "-q", "-m", "one")
    git(a, "push", "-q", "-u", "origin", "main")
    b = tmp_path / "b"                                     # the machine that will build
    git(tmp_path, "clone", "-q", str(origin), str(b))
    return origin, a, b


def _advance(a, text="v = 2\n"):
    (a / "scene.py").write_text(text)
    git(a, "commit", "-q", "-am", "next")
    git(a, "push", "-q")


def test_current_checkout_passes(repos):
    _, _, b = repos
    r = codecheck.check(str(b))
    assert r["status"] == "PASS" and r["behind"] == 0 and not r["pulled"]


def test_behind_and_clean_is_pulled(repos):
    _, a, b = repos
    _advance(a)
    r = codecheck.check(str(b))
    assert r["status"] == "PASS" and r["pulled"]
    assert (b / "scene.py").read_text() == "v = 2\n"


def test_behind_without_pull_is_no_go(repos):
    _, a, b = repos
    _advance(a)
    r = codecheck.check(str(b), pull=False)
    assert r["status"] == "FAIL" and "behind" in r["why"] and "git pull --ff-only" in r["fix"]


def test_behind_with_local_changes_is_no_go(repos):
    _, a, b = repos
    _advance(a)
    (b / "scene.py").write_text("v = 99\n")
    r = codecheck.check(str(b))
    assert r["status"] == "FAIL" and "changed file" in r["why"] and "git stash" in r["fix"]
    assert (b / "scene.py").read_text() == "v = 99\n"          # never overwritten


def test_local_changes_only_warn(repos):
    _, _, b = repos
    (b / "scene.py").write_text("v = 5\n")
    r = codecheck.check(str(b))
    assert r["status"] == "WARN" and r["dirty"] == 1


def test_diverged_is_no_go(repos):
    _, a, b = repos
    _advance(a)
    (b / "other.py").write_text("x = 1\n")
    git(b, "add", ".")
    git(b, "commit", "-q", "-m", "local")
    r = codecheck.check(str(b))
    assert r["status"] == "FAIL" and "diverged" in r["why"]


def test_a_copied_folder_is_no_go_with_the_commands_to_fix_it(tmp_path):
    copy = tmp_path / "reels"
    copy.mkdir()
    (copy / "scene.py").write_text("v = 0\n")
    r = codecheck.check(str(copy), remote_hint="https://example.invalid/reels.git")
    assert r["status"] == "FAIL" and "not a git checkout" in r["why"]
    assert "git checkout -q -f -B main origin/main" in r["fix"]
    assert any("https://example.invalid/reels.git" in line for line in r["fix"])


def test_allow_stale_turns_fail_into_warn(tmp_path, monkeypatch):
    copy = tmp_path / "reels"
    copy.mkdir()
    monkeypatch.setenv("WORLDKIT_ALLOW_STALE", "1")
    ok, res = codecheck.check_all([str(copy)], log=lambda m: None)
    assert ok and res[0]["status"] == "WARN"


def test_check_all_checks_a_repository_once(repos):
    _, _, b = repos
    (b / "sub").mkdir()
    ok, res = codecheck.check_all([str(b), str(b / "sub")], log=lambda m: None)
    assert ok and len(res) == 1


def test_fetch_failure_only_warns(repos):
    origin, _, b = repos
    os.rename(origin, str(origin) + ".gone")
    r = codecheck.check(str(b))
    assert r["status"] == "WARN" and "fetch failed" in r["why"]


def test_job_restarts_itself_after_pulling_code():
    """job.py runs the code it started with: after codecheck pulls, it must exec itself again (once)."""
    src = open(os.path.join(REPO, "scripts", "job.py"), encoding="utf-8").read()
    i = src.index("codecheck.check_all(")
    tail = src[i:i + 900]
    assert "os.execve(" in tail and "WORLDKIT_REEXEC" in tail and 'r["pulled"]' in tail
