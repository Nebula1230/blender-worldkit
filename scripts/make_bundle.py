#!/usr/bin/env python3
"""Pack what a GPU machine needs for one video into a tarball, from the manifest's "bundle" section.

    python3 scripts/make_bundle.py path/to/job.json            # -> the tarball named in the manifest
    python3 scripts/make_bundle.py path/to/job.json --list     # print what would go in, write nothing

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
    return os.path.join(root, b["out"]), out, bool(b.get("private"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    target, items, private = collect(sys.argv[1])
    size = sum(os.path.getsize(p) for p, _ in items)
    if "--list" in sys.argv:
        for p, a in items:
            print(a)
        print(f"{len(items)} files, {size / 1e6:.0f} MB")
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with tarfile.open(target, "w:gz") as tf:
        for p, a in items:
            tf.add(p, arcname=a)
    print(f"{target}: {len(items)} files, {os.path.getsize(target) / 1e6:.0f} MB"
          + ("  (contains licensed files: keep it private)" if private else ""))


if __name__ == "__main__":
    main()
