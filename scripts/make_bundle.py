#!/usr/bin/env python3
"""Pack what a GPU machine needs for one video into a tarball, from the manifest's "bundle" section.

    python3 scripts/make_bundle.py path/to/job.json            # -> the tarball named in the manifest
    python3 scripts/make_bundle.py path/to/job.json --list     # print what would go in, write nothing

Delta uploads (a slow uplink): ship only what the GPU machine does not have yet.
    python3 scripts/make_bundle.py --index /teamspace/studios/this_studio/reels > have.json   # on the GPU machine
    python3 scripts/make_bundle.py path/to/job.json --have have.json   # here: <out>_delta.tar.gz, changed files only
    python3 scripts/make_bundle.py path/to/job.json --delta            # vs the last full bundle built here
                                                                       #   (<out>.index.json, written by every full build)
Unpack a delta like the full bundle (tar -xzf ... -C reels): it only adds and overwrites files.

Manifest (job.json) section:
  "bundle": {
    "root": "../..",                       # paths below are relative to this (itself relative to the manifest)
    "prefix": "pyramid",                   # top folder inside the tarball (unpack into the GPU machine's reels/)
    "out": "pyramid/out_build/pyramid_gpu_bundle.tar.gz",
    "files": ["pyramid/blender/*.py", "pyramid/geometry.py", "pyramid/gpu/job.json"],
    "dirs": ["pyramid/assets/polyhaven", "pyramid/assets/dem"],
    "map": {"assets/mocap/cmu/*.bvh": "pyramid/assets/cmu/"},      # source glob -> destination folder
    "licensed": {"pyramid/assets/sketchfab": ["cc0"]},              # model folders with info.json: allowed licences
    "private": ["assets/external/mixamo/*.fbx -> pyramid/assets/mixamo/"],   # licensed to you: keep the bundle private
    "exclude": ["*/__pycache__/*", "*.blend1"]
  }
Paths inside the tarball keep their path relative to `root` unless mapped. WORLDKIT_BUNDLE_LICENSES=cc0,by widens
every "licensed" filter (credit lines needed). The bundle is private whenever "private" is non-empty.
"""
import fnmatch
import glob
import hashlib
import json
import os
import sys
import tarfile


def _excluded(path, patterns):
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def collect(manifest_path):
    m = json.load(open(manifest_path))
    b = m.get("bundle")
    if not b:
        raise SystemExit(f"make_bundle: no \"bundle\" section in {manifest_path}")
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(manifest_path)), b.get("root", ".")))
    prefix = b.get("prefix", "")
    excl = b.get("exclude", ["*/__pycache__/*"])
    items = []                                                  # (source abs path, arcname)

    def arc(rel):
        rel = os.path.normpath(rel)
        if prefix and rel.split(os.sep)[0] == prefix:
            return rel
        return os.path.join(prefix, rel) if prefix else rel

    for pat in b.get("files", []):
        hits = sorted(glob.glob(os.path.join(root, pat)))
        if not hits:
            print(f"   (no match: {pat})")
        for p in hits:
            if os.path.isfile(p) and not _excluded(p, excl):
                items.append((p, arc(os.path.relpath(p, root))))
    for d in b.get("dirs", []):
        for dp, _, fs in os.walk(os.path.join(root, d)):
            for f in fs:
                p = os.path.join(dp, f)
                if not _excluded(p, excl):
                    items.append((p, arc(os.path.relpath(p, root))))
    for src, dst in b.get("map", {}).items():
        for p in sorted(glob.glob(os.path.join(root, src))):
            items.append((p, os.path.join(dst, os.path.basename(p))))
    allow_env = os.environ.get("WORLDKIT_BUNDLE_LICENSES")
    for d, allowed in b.get("licensed", {}).items():
        allowed = allow_env.split(",") if allow_env else allowed
        for sub in sorted(glob.glob(os.path.join(root, d, "*/"))):
            try:
                lic = json.load(open(os.path.join(sub, "info.json"))).get("license", "?")
            except (OSError, ValueError):
                lic = "?"
            if lic not in allowed:
                print(f"   licence {lic!r} not allowed: {os.path.relpath(sub, root)} left out")
                continue
            for dp, _, fs in os.walk(sub):
                for f in fs:
                    p = os.path.join(dp, f)
                    items.append((p, arc(os.path.relpath(p, root))))
    for spec in b.get("private", []):
        src, _, dst = (s.strip() for s in spec.partition("->"))
        for p in sorted(glob.glob(os.path.join(root, src))):
            items.append((p, os.path.join(dst, os.path.basename(p)) if dst else arc(os.path.relpath(p, root))))
    seen, out = set(), []
    for p, a in items:
        if a not in seen:
            seen.add(a)
            out.append((p, a))
    # "out" (the tarball) is optional: scripts/cloud.py uses the same list without building a tarball
    return (os.path.join(root, b["out"]) if b.get("out") else None), out, bool(b.get("private"))


def fingerprint(path, chunk=1 << 20):
    """Size + hash of the first and last MiB: fast on GB of textures, and any re-export changes it."""
    n = os.path.getsize(path)
    h = hashlib.sha1(str(n).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(chunk))
        if n > 2 * chunk:
            fh.seek(-chunk, os.SEEK_END)
            h.update(fh.read(chunk))
    return f"{n}:{h.hexdigest()[:16]}"


def index(root):
    """{path relative to root: fingerprint} of every file under root (what a GPU machine already has)."""
    root = os.path.abspath(root)
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            if os.path.isfile(p) and not os.path.islink(p):
                out[os.path.relpath(p, root)] = fingerprint(p)
    return out


def _opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv) else None


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--index":
        json.dump(index(sys.argv[2] if len(sys.argv) > 2 else "."), sys.stdout, separators=(",", ":"))
        print()
        return
    target, items, private = collect(sys.argv[1])
    if target is None and "--list" not in sys.argv:
        raise SystemExit(f"make_bundle: the \"bundle\" section of {sys.argv[1]} has no \"out\" (the tarball to write)")
    full_index = {a: fingerprint(p) for p, a in items}
    have_file = _opt("--have") or (target + ".index.json" if "--delta" in sys.argv else None)
    if have_file:
        if not os.path.exists(have_file):
            raise SystemExit(f"make_bundle: no index {have_file} (build a full bundle first, or pass --have FILE)")
        have = json.load(open(have_file))
        items = [(p, a) for p, a in items if have.get(a) != full_index[a]]
        target = target.replace(".tar.gz", "") + "_delta.tar.gz"
    size = sum(os.path.getsize(p) for p, _ in items)
    if "--list" in sys.argv:
        for p, a in items:
            print(a)
        print(f"{len(items)} files, {size / 1e6:.0f} MB")
        return
    if have_file and not items:
        print("make_bundle: the GPU machine already has everything: nothing to upload")
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with tarfile.open(target, "w:gz") as tf:
        for p, a in items:
            tf.add(p, arcname=a)
    if not have_file:                                       # what a full bundle ships: the base of later --delta
        with open(target + ".index.json", "w") as fh:
            json.dump(full_index, fh, separators=(",", ":"))
    print(f"{target}: {len(items)} files, {os.path.getsize(target) / 1e6:.0f} MB"
          + (f" (only what {os.path.basename(have_file)} lacks)" if have_file else "")
          + ("  (contains licensed files: keep it private)" if private else ""))


if __name__ == "__main__":
    main()
