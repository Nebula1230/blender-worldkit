#!/usr/bin/env python3
"""Is the code a job is about to build the code we think it is? One check per repository (the engine and the
project holding the job manifest), run by job.py before anything builds and by preflight.py.

    python3 scripts/codecheck.py [DIR ...] [--no-pull] [--no-fetch]      # exit 0 = GO, 1 = NO-GO

Per repository:
  - not a git checkout (a copied bundle, an old upload): FAIL, its version cannot be known
    (2026-12-03: the Studio's project folder was a copy of 2026-12-01 and a whole preview rendered day-old scenes
    with every audit fix missing; `git pull` in the job command failed on it, so it was removed and nothing said so);
  - behind its upstream and clean: pulled (git pull --ff-only) unless --no-pull / WORLDKIT_AUTO_PULL=0, then PASS;
  - behind with local changes, or diverged: FAIL (pull or stash by hand);
  - local changes not behind: WARN (the build uses uncommitted code);
  - the fetch fails (no network): WARN, compared with the last known upstream.
WORLDKIT_ALLOW_STALE=1 turns every FAIL into a WARN (an offline machine on purpose).
Pure Python + git; no Blender.
"""
import os
import subprocess
import sys

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(cwd, *args, timeout=30):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C"))
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)


def toplevel(path):
    """The git checkout holding `path`, else None (a folder that is not under git)."""
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    rc, out, _ = _git(d, "rev-parse", "--show-toplevel")
    return out if rc == 0 and out else None


def fix_commands(path, remote_url=None):
    """Shell lines that turn a copied folder into a checkout of its repository (the copy's files are replaced)."""
    url = remote_url or "<repository url>"
    return [f"cd {path}", "git init -q", f"git remote add origin {url}", "git fetch -q origin",
            "git checkout -q -f -B main origin/main"]


def check(path, pull=True, fetch=True, remote_hint=None):
    """{"path", "status": PASS|WARN|FAIL, "why", "head", "branch", "upstream", "behind", "ahead", "dirty", "pulled",
    "fix": [shell lines]}"""
    r = {"path": path, "status": "PASS", "why": "", "head": None, "branch": None, "upstream": None, "behind": 0,
         "ahead": 0, "dirty": 0, "pulled": False, "fix": []}
    top = toplevel(path)
    if top is None:
        r.update(status="FAIL", why="not a git checkout: its version cannot be known (an old copy or bundle?)",
                 fix=fix_commands(path, remote_hint))
        return r
    r["path"] = top
    _, r["head"], _ = _git(top, "rev-parse", "--short=12", "HEAD")
    _, r["branch"], _ = _git(top, "rev-parse", "--abbrev-ref", "HEAD")
    rc, up, _ = _git(top, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if rc != 0 or not up:
        rc2, remotes, _ = _git(top, "remote")
        if rc2 == 0 and "origin" in remotes.split() and r["branch"] not in (None, "HEAD"):
            rc3, _, _ = _git(top, "rev-parse", "--verify", "-q", f"origin/{r['branch']}")
            up = f"origin/{r['branch']}" if rc3 == 0 else None
        else:
            up = None
    r["upstream"] = up
    _, st, _ = _git(top, "status", "--porcelain", "--untracked-files=no")
    r["dirty"] = len([l for l in st.splitlines() if l.strip()])
    if up is None:
        r.update(status="WARN", why="no upstream branch to compare with (detached HEAD or no remote)")
        return r
    if fetch:
        remote, _, ref = up.partition("/")
        rc, _, err = _git(top, "fetch", "-q", remote, ref, timeout=60)
        if rc != 0:
            r["why"] = f"fetch failed ({err.splitlines()[-1] if err else 'no network?'}): compared with the last known {up}"
            r["status"] = "WARN"
    rc, counts, _ = _git(top, "rev-list", "--left-right", "--count", f"HEAD...{up}")
    if rc == 0 and counts:
        a, b = (int(x) for x in counts.split())
        r["ahead"], r["behind"] = a, b
    if r["behind"] and not r["ahead"] and not r["dirty"] and pull:
        rc, _, err = _git(top, "pull", "-q", "--ff-only", timeout=120)
        if rc == 0:
            _, r["head"], _ = _git(top, "rev-parse", "--short=12", "HEAD")
            r.update(pulled=True, why=f"was {r['behind']} commit(s) behind {up}: pulled to {r['head']}", behind=0)
            return r
        r.update(status="FAIL", why=f"{r['behind']} commit(s) behind {up} and the pull failed: {err[-200:]}",
                 fix=[f"cd {top}", "git pull --ff-only"])
        return r
    if r["behind"] and r["ahead"]:
        r.update(status="FAIL", why=f"diverged from {up} ({r['ahead']} ahead, {r['behind']} behind)",
                 fix=[f"cd {top}", f"git log --oneline HEAD...{up}", "# then rebase or reset by hand"])
    elif r["behind"]:
        r.update(status="FAIL", why=f"{r['behind']} commit(s) behind {up}" + (
            f" with {r['dirty']} changed file(s)" if r["dirty"] else "") + ": the build would use old code",
            fix=[f"cd {top}"] + (["git stash"] if r["dirty"] else []) + ["git pull --ff-only"])
    elif r["dirty"]:
        r.update(status="WARN", why=f"{r['dirty']} uncommitted file(s): the build uses code no commit records")
    return r


def check_all(paths, pull=True, fetch=True, log=print, hints=None):
    """check() every distinct repository; logs one line each. Returns (ok, results). ok is False on any FAIL unless
    WORLDKIT_ALLOW_STALE=1."""
    hints = hints or {}
    seen, res = set(), []
    for p in paths:
        top = toplevel(p) or os.path.abspath(p)
        if top in seen:
            continue
        seen.add(top)
        r = check(p, pull=pull, fetch=fetch, remote_hint=hints.get(p))
        if r["status"] == "FAIL" and os.environ.get("WORLDKIT_ALLOW_STALE") == "1":
            r["status"], r["why"] = "WARN", r["why"] + " (WORLDKIT_ALLOW_STALE=1)"
        res.append(r)
        tag = {"PASS": "ok  ", "WARN": "WARN", "FAIL": "FAIL"}[r["status"]]
        log(f"   code {tag} {r['path']}: {r['head'] or '-'} on {r['branch'] or '-'}"
            + (f" ({r['why']})" if r["why"] else ""))
        for line in r["fix"]:
            log(f"        {line}")
    return all(r["status"] != "FAIL" for r in res), res


def main(argv):
    paths = [a for a in argv if not a.startswith("--")] or [ENGINE, os.getcwd()]
    ok, _ = check_all(paths, pull="--no-pull" not in argv and os.environ.get("WORLDKIT_AUTO_PULL", "1") != "0",
                      fetch="--no-fetch" not in argv)
    print("GO" if ok else "NO-GO: fix the code above (or WORLDKIT_ALLOW_STALE=1 to build it anyway)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
