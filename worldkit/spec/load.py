"""Load video.yaml: YAML (PyYAML, system Python; Blender never parses YAML) -> plain dicts and lists, with the file
and line of every value kept in a side table, top-level `include:` files merged, and spec references resolved.

    from worldkit.spec import load
    doc = load.load("video.yaml")          # load.Doc: .data (dict), .where(path) -> "video.yaml:23", .base (folder)

Includes: `include: [common.yaml, ../kits.yaml]` (relative to the including file) are loaded first, then this file
is deep-merged over them (mappings merge, everything else is replaced).

References (resolved here, at compile time, against the spec itself):
    $hero.block              -> heroes.block                 (singular aliases: hero, world, shot, format)
    $world.giza.terrain      -> worlds.giza, its step with id "terrain" (or the key "terrain")
    $vars.wall_len           -> vars.wall_len                (any section works: $meta.fps, $assets.use ...)
A string that is exactly a reference is replaced by a copy of the target (any type); "$$x" is a literal "$x".
A `- $world.giza.terrain` list item that resolves to a list is spliced in. "@id" strings are left alone: they
are results of earlier build steps, resolved in Blender.
"""
import copy
import os

ALIASES = {"hero": "heroes", "world": "worlds", "shot": "shots", "format": "formats", "var": "vars", "kit": "kits"}


class LoadError(Exception):
    pass


def _yaml():
    try:
        import yaml
    except ImportError:                                   # pragma: no cover
        raise LoadError("PyYAML is needed to read a video spec: `pip install pyyaml` (system Python; "
                        "Blender reads the compiled video.resolved.json and never needs it)")
    return yaml


class Doc:
    def __init__(self, data, lines, path):
        self.data, self.lines, self.path = data, lines, path
        self.base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()

    def where(self, path):
        """'file:line' of the deepest known prefix of `path` (a tuple into the data)."""
        path = tuple(path or ())
        for n in range(len(path), -1, -1):
            loc = self.lines.get(path[:n])
            if loc:
                return f"{os.path.basename(loc[0])}:{loc[1]}"
        return os.path.basename(self.path or "spec")


def _convert(node, path, fname, lines, yaml):
    lines[path] = (fname, node.start_mark.line + 1)
    if isinstance(node, yaml.MappingNode):
        out = {}
        for kn, vn in node.value:
            if kn.tag == "tag:yaml.org,2002:merge":           # << anchors
                merged = _convert(vn, path, fname, lines, yaml)
                for m in (merged if isinstance(merged, list) else [merged]):
                    for k, v in m.items():
                        out.setdefault(k, v)
                continue
            k = yaml.constructor.SafeConstructor().construct_object(kn, deep=True)
            if isinstance(k, bool):
                raise LoadError(f"{fname}:{kn.start_mark.line + 1}: key {kn.value!r} reads as a boolean in YAML "
                                f"(on/off/yes/no): quote it or use another name")
            if isinstance(k, (list, dict)):
                raise LoadError(f"{fname}:{kn.start_mark.line + 1}: mapping keys must be scalars")
            if k in out:
                raise LoadError(f"{fname}:{kn.start_mark.line + 1}: duplicate key {k!r}")
            lines[path + (k,)] = (fname, kn.start_mark.line + 1)
            out[k] = _convert(vn, path + (k,), fname, lines, yaml)
            lines[path + (k,)] = (fname, kn.start_mark.line + 1)
        return out
    if isinstance(node, yaml.SequenceNode):
        return [_convert(v, path + (i,), fname, lines, yaml) for i, v in enumerate(node.value)]
    return yaml.constructor.SafeConstructor().construct_object(node, deep=True)


def parse(text, fname="<string>"):
    """(data, lines) of one YAML document."""
    yaml = _yaml()
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise LoadError(f"{fname}:{mark.line + 1 if mark else '?'}: YAML error: {getattr(e, 'problem', e)}")
    lines = {}
    if node is None:
        return {}, lines
    data = _convert(node, (), fname, lines, yaml)
    if not isinstance(data, dict):
        raise LoadError(f"{fname}:1: a video spec is a mapping (meta:, shots:, ...)")
    return data, lines


def merge(base, over):
    """Deep-merge `over` into `base`: mappings merge, everything else is replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = merge(base[k], v) if k in base else v
        return out
    return over


def merge_lines(bl, ol, over):
    """Line table of merge(base, over): over's lines win; base lines under a value over replaced are dropped."""
    def val(p):
        cur = over
        for k in p:
            cur = cur[k]
        return cur
    out = dict(bl)
    for p in ol:
        try:
            v = val(p)
        except (KeyError, IndexError, TypeError):
            continue
        if not isinstance(v, dict):
            for q in [q for q in out if len(q) > len(p) and q[:len(p)] == p]:
                del out[q]
    out.update(ol)
    return out


def load_file(path, _stack=()):
    path = os.path.abspath(os.path.expanduser(path))
    if path in _stack:
        raise LoadError(f"include loop: {' -> '.join(os.path.basename(p) for p in _stack + (path,))}")
    if not os.path.exists(path):
        raise LoadError(f"spec not found: {path}")
    with open(path) as fh:
        data, lines = parse(fh.read(), path)
    inc = data.pop("include", None)
    if inc is None:
        return data, lines
    if isinstance(inc, str):
        inc = [inc]
    if not isinstance(inc, list):
        f, ln = lines.get(("include",), (path, 1))
        raise LoadError(f"{os.path.basename(f)}:{ln}: include: expected a list of files")
    base, bl = {}, {}
    for i, rel in enumerate(inc):
        p = rel if os.path.isabs(os.path.expanduser(rel)) else os.path.join(os.path.dirname(path), rel)
        try:
            d, l = load_file(p, _stack + (path,))
        except LoadError as e:
            f, ln = lines.get(("include", i), (path, 1))
            raise LoadError(f"{os.path.basename(f)}:{ln}: in include {rel!r}: {e}")
        bl = merge_lines(bl, l, d)
        base = merge(base, d)
    lines = {p: l for p, l in lines.items() if p[:1] != ("include",)}
    return merge(base, data), merge_lines(bl, lines, data)


# ------------------------------------------------------------------ $references
def _lookup(data, ref):
    parts = ref.split(".")
    head = ALIASES.get(parts[0], parts[0])
    if head not in data:
        raise KeyError(f"${ref}: no section {parts[0]!r}")
    cur, trail = data[head], [head]
    for part in parts[1:]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, dict) and isinstance(cur.get("steps"), list) and _by_id(cur["steps"], part) is not None:
            cur = _by_id(cur["steps"], part)
        elif isinstance(cur, list) and _by_id(cur, part) is not None:
            cur = _by_id(cur, part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            have = list(cur) if isinstance(cur, dict) else [_sid(x) for x in cur] if isinstance(cur, list) else []
            raise KeyError(f"${ref}: {'.'.join(trail)} has no {part!r}" +
                           (f" (has: {', '.join(str(h) for h in have if h is not None)})" if have else ""))
        trail.append(part)
    return cur


def _sid(x):
    if isinstance(x, dict):
        if "id" in x:
            return x["id"]
        if len(x) == 1:
            k, v = next(iter(x.items()))
            if isinstance(v, dict) and "id" in v:
                return v["id"]
    return None


def _by_id(items, key):
    for x in items:
        if _sid(x) == key:
            return x
    return None


def is_ref(v):
    return isinstance(v, str) and v.startswith("$") and not v.startswith("$$") and len(v) > 1 and " " not in v


def resolve_refs(data, problems=None, _path=(), _root=None, _depth=0):
    """Replace "$a.b.c" strings by copies of their targets (recursively). Problems go to `problems`
    [(path, message)] (raised as KeyError when None)."""
    root = data if _root is None else _root
    if _depth > 40:
        raise RecursionError(f"reference loop at {_path}")

    def one(v, p):
        if is_ref(v):
            try:
                tgt = copy.deepcopy(_lookup(root, v[1:]))
            except KeyError as e:
                if problems is None:
                    raise
                problems.append((p, str(e.args[0])))
                return v
            return resolve_refs(tgt, problems, p, root, _depth + 1)
        if isinstance(v, str) and v.startswith("$$"):
            return v[1:]
        return resolve_refs(v, problems, p, root, _depth + 1) if isinstance(v, (dict, list)) else v

    if isinstance(data, dict):
        return {k: one(v, _path + (k,)) for k, v in data.items()}
    if isinstance(data, list):
        out = []
        for i, v in enumerate(data):
            r = one(v, _path + (i,))
            if is_ref(v) and isinstance(r, list):
                out.extend(r)                                 # a list reference inside a list is spliced in
            else:
                out.append(r)
        return out
    return one(data, _path) if _depth == 0 else data


def load(path):
    data, lines = load_file(path)
    return Doc(data, lines, os.path.abspath(os.path.expanduser(path)))


def loads(text, fname="video.yaml"):
    """A spec from a string (tests). Includes resolve against the current directory."""
    data, lines = parse(text, fname)
    if "include" in data:
        raise LoadError("loads(): include needs a file (use load())")
    return Doc(data, lines, fname)
