#!/usr/bin/env python3
"""The tag of one image target, read from docker/Dockerfile itself: a hash of the target's stage chain (its stage
and every stage it builds FROM, comments left out) and of every file those stages COPY. So a target's tag changes
exactly when what it is built from changes: a change in a later stage (ai) or in a file only it copies leaves the
earlier targets' tags (render) as they are.

    python3 docker/tag.py render           # -> render-<12 hex>
    python3 docker/tag.py gen3d --files    # the files hashed, one per line
    python3 docker/tag.py gen3d --parent   # -> render render-<12 hex> (the stage it builds FROM, and its tag)
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCKERFILE = os.path.join(ROOT, "docker", "Dockerfile")


def stages(text):
    """(preamble, {name: (parent, body)}) in file order; body excludes comment lines; continuation lines joined."""
    text = re.sub(r"\\\n", " ", text)
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    pre, out, cur = [], {}, None
    for line in lines:
        m = re.match(r"FROM\s+(\S+)(?:\s+AS\s+(\S+))?", line, re.I)
        if m:
            cur = m.group(2) or f"_stage{len(out)}"
            out[cur] = (m.group(1), [line])
        elif cur is None:
            pre.append(line)
        else:
            out[cur][1].append(line)
    return pre, out


def chain(st, target):
    if target not in st:
        raise SystemExit(f"tag.py: no stage {target!r} in {DOCKERFILE} (stages: {', '.join(st)})")
    names = []
    n = target
    while n in st:
        names.insert(0, n)
        n = st[n][0]
    return names


def copied(lines):
    """Sources of the COPY lines (no --from copies: they read another stage, not the build context)."""
    srcs = []
    for line in lines:
        parts = line.split()
        if parts[0].upper() != "COPY" or any(p.startswith("--from") for p in parts):
            continue
        srcs += [p for p in parts[1:-1] if not p.startswith("--")]
    return srcs


def files(srcs, root=ROOT):
    out = []
    for s in srcs:
        p = os.path.join(root, s)
        if os.path.isdir(p):
            for d, dirs, fs in os.walk(p):
                dirs[:] = sorted(x for x in dirs if x != "__pycache__")
                out += sorted(os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith(".pyc"))
        elif os.path.isfile(p):
            out.append(os.path.relpath(p, root))
        else:
            raise SystemExit(f"tag.py: COPY source {s} does not exist")
    return out


def tag(target, dockerfile=DOCKERFILE, root=ROOT):
    pre, st = stages(open(dockerfile).read())
    names = chain(st, target)
    h = hashlib.sha256()
    for line in pre:
        h.update(line.encode() + b"\n")
    fl = []
    for n in names:
        for line in st[n][1]:
            h.update(line.encode() + b"\n")
        fl += files(copied(st[n][1]), root)
    for f in fl:
        h.update(f.encode() + b"\0")
        with open(os.path.join(root, f), "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return f"{target}-{h.hexdigest()[:12]}", fl


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if "--parent" in sys.argv:                    # the stage this target builds FROM (empty for an external image)
        _, st = stages(open(DOCKERFILE).read())
        chain(st, sys.argv[1])
        par = st[sys.argv[1]][0]
        print(f"{par} {tag(par)[0]}" if par in st else "")
        sys.exit(0)
    t, fl = tag(sys.argv[1])
    print("\n".join(fl) if "--files" in sys.argv else t)
