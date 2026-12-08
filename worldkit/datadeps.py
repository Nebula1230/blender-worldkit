"""What a build reads from the engine data (WORLDKIT_DATA), so a paid GPU machine downloads only that.

2026-12-08: every cloud run pulled the whole data folder (9.3 GB: every project's library units, every Poly Haven
asset) whatever it built. render.py build now records, in scene.json "data_inputs", the data units the build
touched; cloud.py launch turns the local builds' records into the run's pull plan (run.json "data") and the
machine's boot pulls only those (cloud_boot.sh).

Recorded (start() .. stop()):
  - every file Python opened and every directory it listed under the data root (an audit hook: json indexes, glTF
    and FBX importers, numpy files, os.listdir / scandir / glob);
  - every existence probe on a data path (os.path.exists / isdir / isfile / getsize, wrapped while recording): code
    that falls back when an asset is absent would otherwise build differently on a machine that did not pull it;
  - every file Blender's data still points to at the end of the build (bpy.data.file_path_map: images, linked or
    appended libraries, volumes, sounds, fonts...).
Each path is widened to its unit, so another quality's textures (2k vs 4k) of the same asset come with it:
library/<kind>/<name>, polyhaven/<asset>, sketchfab/<id>, <dir>/<name> elsewhere; a top-level file stays a file.
A listing of a folder above unit level (library/<kind>, polyhaven) is kept as that folder: what is in it may decide
the scene, so the machine must see all of it.

On a machine that pulled only a plan (WORLDKIT_DATA_PARTIAL=1), a build that touches data that is not there stops
with "DATA MISSING <paths>" before saving (check_partial): the boot pulls the whole data and runs the job again,
so a gap in the plan costs a rebuild, never a silent fallback in a paid render.
"""
import fnmatch
import os
import re
import sys

UNIT_DEPTH = {"library": 3}          # library/<kind>/<name>[/v<n>]; everything else <top>/<name>
DEFAULT_DEPTH = 2
VERSION = re.compile(r"^v\d+$")
META = "item.json"                   # a library version's description: what resolving "latest" reads of each
LIST_EVENTS = {"os.listdir", "os.scandir", "glob.glob", "glob.glob/2"}

_state = {"on": False, "root": None, "roots": (), "paths": set(), "listed": set()}
_hooked = []
_PROBES = ("exists", "isdir", "isfile", "getsize")
_orig = {}


def _root():
    from worldkit import config
    return os.path.realpath(config.DATA)


def _rel(path):
    root = _state["root"]
    try:
        raw = os.fsdecode(os.fspath(path))
    except (TypeError, ValueError):
        return None
    if not raw.startswith(_state["roots"]):                  # cheap: most paths are not data paths
        return None
    p = os.path.realpath(raw)
    if p == root or not p.startswith(root + os.sep):
        return None
    return os.path.relpath(p, root).replace(os.sep, "/")


def _hook(event, args):
    if not _state["on"] or not args:
        return
    if event == "open":
        rel = _rel(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else None
        if rel:
            _state["paths"].add(rel)
    elif event in LIST_EVENTS:
        a = args[0]
        if event.startswith("glob"):                      # a pattern: its fixed directory part
            a = os.path.dirname(str(a).split("*")[0].split("?")[0].split("[")[0])
        if isinstance(a, (str, bytes, os.PathLike)):
            rel = _rel(a)
            if rel:
                _state["listed"].add(rel)


def _probe(name):
    f = _orig[name]

    def wrapped(path, *a, **kw):
        if _state["on"]:
            rel = _rel(path) if isinstance(path, (str, bytes, os.PathLike)) else None
            if rel:
                _state["paths"].add(rel)
        return f(path, *a, **kw)
    wrapped.__wrapped__ = f
    return wrapped


def start():
    """Begin recording (render.py build calls it first). The audit hook stays installed (it records only while on);
    the existence probes are wrapped until stop()."""
    from worldkit import config
    root = _root()
    _state.update(on=True, root=root, roots=tuple({root, os.path.abspath(config.DATA)}), paths=set(), listed=set())
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked.append(True)
    for n in _PROBES:
        if n not in _orig:
            _orig[n] = getattr(os.path, n)
            setattr(os.path, n, _probe(n))


def unit(rel):
    """A data path -> the unit pulled for it. A library item's version is its own unit (2026-12-08: the loop room's
    room units held 12-14 versions each, 6.4 GB, for one approved version of ~85 MB each), and a version's
    item.json alone stays a file (resolving a reference reads every version's): "library/model/chair/v3/x.glb" ->
    "library/model/chair/v3", "library/model/chair/v1/item.json" -> itself, "polyhaven/oak/1k/x.jpg" ->
    "polyhaven/oak"."""
    parts = rel.split("/")
    depth = UNIT_DEPTH.get(parts[0], DEFAULT_DEPTH)
    if parts[0] == "library" and len(parts) == depth:       # the item folder probed (library._versions: isdir)
        return f"{rel}/*/{META}"
    if parts[0] == "library" and len(parts) > depth and VERSION.match(parts[depth]):
        if len(parts) == depth + 2 and parts[-1] == META:
            return rel
        return "/".join(parts[:depth + 1])
    return "/".join(parts[:depth])


def units(paths, listed=()):
    """Sorted unit list from touched paths and listed folders. A folder listed above unit level is kept whole (what
    is in it may decide the scene); a library item's folder listed (its versions) brings every version's item.json
    ("library/<kind>/<name>/*/item.json"), not the versions' files."""
    out = {unit(p) for p in paths}
    for d in listed:
        parts = d.split("/")
        depth = UNIT_DEPTH.get(parts[0], DEFAULT_DEPTH)
        if len(parts) < depth:
            out.add(d)
        elif parts[0] == "library" and len(parts) == depth:
            out.add(f"{d}/*/{META}")
        else:
            out.add(unit(d))
    keep = set()
    for u in sorted(out, key=len):                       # a folder kept whole covers its units
        if not any(covered(u, [k]) for k in keep):
            keep.add(u)
    return sorted(keep)


def merge(*plans):
    """Union of unit lists, without re-mapping (patterns stay patterns); a unit another covers is dropped."""
    keep = set()
    for u in sorted({u for p in plans for u in p}, key=len):
        if not any(covered(u, [k]) for k in keep):
            keep.add(u)
    return sorted(keep)


def blender_paths():
    """Files Blender's data points to (relative to the data root), when inside Blender."""
    try:
        import bpy
    except ImportError:
        return set()
    out = set()
    try:
        fmap = bpy.data.file_path_map(include_libraries=True)
    except Exception:                                     # noqa: BLE001 (an old Blender)
        return out
    for paths in fmap.values():
        for p in paths:
            rel = _rel(bpy.path.abspath(p))
            if rel:
                out.add(rel)
    return out


def stop():
    """End recording: {"units": [...], "missing": [...], "listed": [...]} (missing: touched paths not on disk)."""
    _state["on"] = False
    for n, f in list(_orig.items()):
        setattr(os.path, n, f)
        del _orig[n]
    paths = set(_state["paths"]) | blender_paths()
    root = _state["root"] or _root()
    missing = sorted(p for p in paths | _state["listed"] if not os.path.exists(os.path.join(root, p)))
    return {"units": units(paths, _state["listed"]), "missing": missing, "listed": sorted(_state["listed"]),
            "paths": sorted(paths)}


def covered(rel, plan):
    """Is a data path inside the pulled plan (a unit, a folder kept whole, or a pattern such as a library item's
    "*/item.json"; a listed library item folder is covered by its item.json pattern)?"""
    for u in plan:
        if rel == u or rel.startswith(u + "/") or rel + "/*/" + META == u:
            return True
        if "*" in u and fnmatch.fnmatchcase(rel, u) and rel.count("/") == u.count("/"):
            return True
    return False


def gaps(rec, plan):
    """What a build on a partially pulled machine touched outside the plan: missing paths and listed folders that
    the plan does not cover (a path missing inside a pulled unit is missing upstream too: optional, not a gap)."""
    return sorted({p for p in rec.get("missing", []) if not covered(p, plan)}
                  | {d for d in rec.get("listed", []) if not covered(d, plan)})


def check_partial(rec):
    """On a machine that pulled only the plan (WORLDKIT_DATA_PARTIAL=1, WORLDKIT_DATA_PLAN = the plan's unit list,
    one per line): stop the build when it touched data outside the plan; the boot then pulls all and reruns."""
    if os.environ.get("WORLDKIT_DATA_PARTIAL") != "1":
        return
    try:
        plan = [x.strip() for x in open(os.environ["WORLDKIT_DATA_PLAN"]) if x.strip()]
    except (KeyError, OSError):
        plan = []
    bad = gaps(rec, plan)
    if bad:
        print("DATA MISSING " + " ".join(bad[:20]), flush=True)
        raise SystemExit(75)
