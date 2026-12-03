#!/usr/bin/env python3
"""One file per GPU run, and one command to put it back: frames, reports, screen tracks, still checks and any
assets the run generated (AI models, rigs, motions), packed with a manifest that says where each part belongs.

On the GPU machine (job.py --pack does this at the end of a run):
    python3 scripts/results.py pack job.json --mode look            # -> out/<name>/<name>_look_results.tar
On the laptop, after downloading the archive:
    python3 scripts/results.py import pyramid_look_results.tar --job path/to/job.json [--dry-run]
    python3 scripts/results.py list   pyramid_look_results.tar
    python3 scripts/results.py learn  pyramid_preview_results.tar --job path/to/job.json   # measurements -> job.json

What goes in:
  - out/<name>/<mode>/** (frames, REPORT.md, JOB_REPORT.md, tracks.json, STILLCHECK.md, scene.json, CREDITS.md,
    fingerprint.json, gpu_log.csv, logs), without scene.blend (big, rebuilt in minutes) unless --with-blend;
  - the extra folders listed in job.json "results": {"extra": ["../assets/gen3d", ...]} (relative to job.json),
    e.g. models generated on the GPU, so the laptop and later runs reuse them.
On import every file goes back to the same place relative to the job (frames under the local out root:
$WORLDKIT_OUT_ROOT or the job's folder); identical files are skipped, changed ones are replaced (--keep to never
replace). The manifest records the engine and project git commits of the run.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time

SKIP = (".blend1", ".pyc")


def _git(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _job(job_path):
    m = json.load(open(job_path))
    base = os.path.dirname(os.path.abspath(job_path))
    name = m.get("name", "job")
    out = m.get("out", os.path.join("out", name))
    return m, base, name, out


def _out_dir(base, out, out_root=None):
    if os.path.isabs(out):
        return out
    return os.path.join(out_root or os.environ.get("WORLDKIT_OUT_ROOT") or base, out)


def pack(job_path, mode, dest=None, with_blend=False, out_root=None):
    """Pack one run (look / preview / final) of the job: returns the archive path."""
    m, base, name, out = _job(job_path)
    run_dir = os.path.join(_out_dir(base, out, out_root), mode)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"results: nothing to pack, {run_dir} does not exist")
    entries = []                                           # (abs path, kind, relative path)
    for dp, _, fs in os.walk(run_dir):
        for f in fs:
            if f.endswith(SKIP) or (f.endswith(".blend") and not with_blend):
                continue
            p = os.path.join(dp, f)
            entries.append((p, "run", os.path.relpath(p, run_dir)))
    for extra in (m.get("results") or {}).get("extra", []):
        root = os.path.normpath(os.path.join(base, extra))
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.endswith(SKIP):
                    continue
                p = os.path.join(dp, f)
                entries.append((p, "extra:" + extra, os.path.relpath(p, root)))
    engine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest = {"name": name, "mode": mode, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "engine_commit": _git(engine), "project_commit": _git(base), "out": out,
                "files": [{"kind": k, "path": r, "size": os.path.getsize(p), "sha1": _sha1(p)} for p, k, r in entries]}
    dest = dest or os.path.join(_out_dir(base, out, out_root), f"{name}_{mode}_results.tar")
    with tarfile.open(dest, "w") as tf:                    # PNG/EXR/GLB are compressed already: plain tar
        data = json.dumps(manifest, indent=1).encode()
        ti = tarfile.TarInfo("MANIFEST.json")
        ti.size = len(data)
        ti.mtime = int(time.time())
        tf.addfile(ti, io.BytesIO(data))
        for p, k, r in entries:
            tf.add(p, arcname=os.path.join("run" if k == "run" else "extra/" + k.split(":", 1)[1].strip("./").replace("/", "__"), r))
    size = os.path.getsize(dest)
    print(f"packed {len(entries)} files ({size / 1e6:.0f} MB) -> {dest}")
    return dest


def _members(archive):
    tf = tarfile.open(archive)
    manifest = json.load(tf.extractfile("MANIFEST.json"))
    return tf, manifest


def list_(archive):
    _, man = _members(archive)
    kinds = {}
    for f in man["files"]:
        kinds.setdefault(f["kind"], [0, 0])
        kinds[f["kind"]][0] += 1
        kinds[f["kind"]][1] += f["size"]
    print(f"{man['name']} / {man['mode']} packed {man['created']} (engine {man['engine_commit']}, project {man['project_commit']})")
    for k, (n, s) in kinds.items():
        print(f"  {k}: {n} files, {s / 1e6:.1f} MB")


def import_(archive, job_path, dry=False, keep=False, out_root=None):
    tf, man = _members(archive)
    m, base, name, out = _job(job_path)
    if man["name"] != name:
        print(f"note: archive is for '{man['name']}', the job is '{name}'")
    run_dir = os.path.join(_out_dir(base, out, out_root), man["mode"])
    stats = {"new": 0, "same": 0, "replaced": 0, "kept": 0}
    for f in man["files"]:
        if f["kind"] == "run":
            dest = os.path.join(run_dir, f["path"])
            arc = os.path.join("run", f["path"])
        else:
            extra = f["kind"].split(":", 1)[1]
            dest = os.path.join(os.path.normpath(os.path.join(base, extra)), f["path"])
            arc = os.path.join("extra/" + extra.strip("./").replace("/", "__"), f["path"])
        if os.path.exists(dest):
            if _sha1(dest) == f["sha1"]:
                stats["same"] += 1
                continue
            if keep:
                stats["kept"] += 1
                continue
            stats["replaced"] += 1
        else:
            stats["new"] += 1
        if dry:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        src = tf.extractfile(arc)
        with open(dest + ".part", "wb") as fh:
            fh.write(src.read())
        os.replace(dest + ".part", dest)
    print(("would import" if dry else "imported") + f" {man['name']}/{man['mode']}: "
          + ", ".join(f"{v} {k}" for k, v in stats.items()) + f"  (frames under {run_dir})")


def _read(tf, name):
    try:
        f = tf.extractfile(name)
        return f.read().decode("utf-8", "replace") if f else None
    except KeyError:
        return None


def measured(archive):
    """{shot: {"build_min", "build_ram_gb", "vram_gb", "noise_rung"}} measured by a run (only what it measured;
    shots whose frames did not all render are left out). Pure: reads the archive only."""
    tf, man = _members(archive)
    shots = sorted({f["path"].split("/", 1)[0] for f in man["files"] if f["kind"] == "run" and "/" in f["path"]})
    out = {}
    for sid in shots:
        meta = json.loads(_read(tf, f"run/{sid}/scene.json") or "{}")
        wk = json.loads(_read(tf, f"run/{sid}/workers.json") or "{}")
        if wk and (wk.get("failed") or wk.get("missing")):
            continue
        r = {}
        st = (meta.get("build_steps") or {}).get("scene") or meta.get("build_s")
        if st:
            r["build_min"] = max(1, int(-(-float(st) // 60)))                       # whole minutes, rounded up
        if meta.get("build_rss_mb"):
            r["build_ram_gb"] = round(-(-meta["build_rss_mb"] * 1.25 / 1024 // 0.5) * 0.5, 1)
        peak = wk.get("peak_mb") or wk.get("steady_mb")
        if peak:
            r["vram_gb"] = round(-(-peak * 1.05 / 1024 // 0.5) * 0.5, 1)           # per render, +5 %, 0.5 GB steps
        rungs = []
        for line in (_read(tf, f"run/{sid}/queue/frames.jsonl") or "").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("noise_rung") is not None:
                rungs.append(int(rec["noise_rung"]))
        if rungs:
            r["noise_rung"] = max(rungs)
        if r:
            out[sid] = r
    return out, man


def learn(archive, job_path, dry=False):
    """Write what a run measured into the job manifest's shots (build_min, build_ram_gb, vram_gb, noise_rung) and a
    top-level "learned" note (run mode, date, commits), so the next run starts from measured numbers: workers per
    card, build order and RAM, each shot's noise rung. Commit job.json and the GPU machine pulls it (codecheck).
    Returns {shot: {key: (old, new)}}."""
    got, man = measured(archive)
    m = json.load(open(job_path))
    changes = {}
    for s in m.get("shots", []):
        for k, v in (got.get(s["id"]) or {}).items():
            if s.get(k) != v:
                changes.setdefault(s["id"], {})[k] = (s.get(k), v)
                s[k] = v
    if changes:
        m["learned"] = {"mode": man.get("mode"), "date": time.strftime("%Y-%m-%d"), "commits": {"engine": man.get("engine_commit"),
                                                                              "project": man.get("project_commit")},
                        "keys": ["build_min", "build_ram_gb", "vram_gb", "noise_rung"]}
    for sid, ch in sorted(changes.items()):
        print(f"   {sid}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in ch.items()))
    if not changes:
        print("   nothing new: the manifest already has these measurements")
    elif not dry:
        with open(job_path + ".tmp", "w") as fh:
            fh.write(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
        os.replace(job_path + ".tmp", job_path)
        print(f"learned {sum(len(c) for c in changes.values())} value(s) into {job_path}: commit it")
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("job")
    p.add_argument("--mode", default="final", choices=("look", "preview", "final"))
    p.add_argument("--out")
    p.add_argument("--with-blend", action="store_true")
    i = sub.add_parser("import")
    i.add_argument("archive")
    i.add_argument("--job", required=True)
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--keep", action="store_true", help="never replace a local file that differs")
    lst = sub.add_parser("list")
    lst.add_argument("archive")
    ln = sub.add_parser("learn", help="write the run's measurements into job.json (build_min, vram_gb, ...)")
    ln.add_argument("archive")
    ln.add_argument("--job", required=True)
    ln.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.job, a.mode, a.out, a.with_blend)
    elif a.cmd == "import":
        import_(a.archive, a.job, a.dry_run, a.keep)
    elif a.cmd == "learn":
        learn(a.archive, a.job, a.dry_run)
    else:
        list_(a.archive)


if __name__ == "__main__":
    sys.exit(main())
