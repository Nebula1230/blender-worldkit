"""The asset library: everything a video generates or captures, saved as the smallest reusable units, composed
by recipes. A polished character is not one blob: it is a body, a head, hair, each garment, each prop, each
motion, each face performance, and a small "character" recipe that lists them. Any later video can reuse any
single unit, or swap one (another motion, another headcloth) without regenerating the rest.

    from worldkit import library as lib
    lib.add("motion", "haul_lead", files=["clip.json"], tags=["egypt", "haul"], licence="CMU", source={...})
    lib.add("character", "gang_leader", recipe={"body": "body/worker_07", "head": "head/headcloth_02",
            "garments": ["garment/kilt_pleated", "garment/belt_knot"], "props": ["prop/brush_reed"],
            "motions": {"paint": "motion/paint_mark"}, "face": "face/gang_leader_lines"})
    lib.search("headcloth", kind="head")       # -> [Item]
    lib.resolve("character/gang_leader")        # the recipe with every unit's path and metadata, deps first
    # inside Blender: lib.save_blend(...) / lib.load_blend(...) write/append the units' datablocks

Layout: <root>/<kind>/<name>/item.json (+ the unit's files: .blend, .glb, .json, .npz, .wav, thumb.png).
root = $WORLDKIT_LIBRARY, else <data root>/library ($WORLDKIT_DATA, else <engine>/data). index.json is rebuilt from the item files (never edited).
Versions: "kind/name" is the latest; "kind/name@3" a fixed version (each add keeps older versions).
Every unit records its licence and class (commercial / noncommercial / unknown, see worldkit.registry), its
source (procedural code + params, prompt, image, capture video, download URL) and its dependencies, so the
licence switch of a video applies to everything it pulls from the library.
"""
import fnmatch
import json
import os
import shutil
import time

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# $WORLDKIT_LIBRARY, else <data root>/library with the data root of worldkit.config ($WORLDKIT_DATA: a GPU machine
# pulls the engine data to /opt/worldkit/data, not into the engine checkout; 2026-12-07 a preview found no unit)
ROOT = os.environ.get("WORLDKIT_LIBRARY") or os.path.join(os.environ.get("WORLDKIT_DATA") or os.path.join(ENGINE, "data"),
                                                          "library")

# unit kinds (the smallest reusable pieces) and recipe kinds (compositions of units)
UNITS = ("body", "head", "hair", "garment", "prop", "material", "texture", "motion", "face", "rig", "model",
         "creature", "decal", "strokes", "sky", "lightrig", "camera_move", "terrain", "vegetation", "volume",
         "sound", "music_layer", "overlay", "realism_preset", "grade", "voice")
RECIPES = ("character", "crowd_role", "set", "world", "shot_template")
KINDS = UNITS + RECIPES


class Item(dict):
    @property
    def id(self):
        return f"{self['kind']}/{self['name']}"

    @property
    def dir(self):
        return os.path.join(ROOT, self["kind"], self["name"], f"v{self['version']}")

    def path(self, fname):
        return os.path.join(self.dir, fname)


def _split(ref):
    ref = ref.strip()
    kind, _, rest = ref.partition("/")
    name, _, ver = rest.partition("@")
    if kind not in KINDS or not name:
        raise ValueError(f"library: bad reference {ref!r} (expected kind/name[@version], kind in {', '.join(KINDS)})")
    return kind, name, int(ver) if ver else None


def _versions(kind, name):
    d = os.path.join(ROOT, kind, name)
    if not os.path.isdir(d):
        return []
    return sorted(int(v[1:]) for v in os.listdir(d) if v.startswith("v") and v[1:].isdigit()
                  and os.path.exists(os.path.join(d, v, "item.json")))


def get(ref):
    """An Item by reference ("motion/haul_lead" or "motion/haul_lead@2"); KeyError if missing."""
    kind, name, ver = _split(ref)
    vs = _versions(kind, name)
    if not vs or (ver is not None and ver not in vs):
        raise KeyError(f"library: {ref} not found in {ROOT}")
    v = ver if ver is not None else vs[-1]
    with open(os.path.join(ROOT, kind, name, f"v{v}", "item.json")) as fh:
        return Item(json.load(fh))


def exists(ref):
    try:
        get(ref)
        return True
    except (KeyError, ValueError):
        return False


def _licence_class(lic):
    try:
        from . import registry
        return registry.licence_class(lic)
    except Exception:
        return "unknown" if not lic else "commercial"


def add(kind, name, files=(), tags=(), licence=None, source=None, deps=(), params=None, recipe=None, note="",
        thumb=None, move=False):
    """Store a new version of kind/name. files: paths copied (or moved) into the item folder. recipe: for recipe
    kinds, a dict of slot -> reference(s) (validated: every unit must exist). Returns the Item."""
    if kind not in KINDS:
        raise ValueError(f"library: unknown kind {kind!r}")
    if "/" in name or "@" in name:
        raise ValueError(f"library: bad name {name!r}")
    deps = list(deps)
    if recipe is not None:
        if kind not in RECIPES:
            raise ValueError(f"library: only recipe kinds ({', '.join(RECIPES)}) take a recipe")
        for ref in _refs(recipe):
            get(ref)                                            # fails clearly when a unit is missing
            deps.append(ref)
    v = (_versions(kind, name) or [0])[-1] + 1
    it = Item(kind=kind, name=name, version=v, tags=sorted(set(tags)), licence=licence,
              licence_class=_licence_class(licence), source=source or {}, deps=sorted(set(deps)),
              params=params or {}, recipe=recipe, note=note, created=time.strftime("%Y-%m-%d %H:%M:%S"), files=[])
    # a recipe's licence class is the most restrictive of its units
    if recipe is not None:
        classes = [get(r)["licence_class"] for r in it["deps"]] + [it["licence_class"] if licence else "commercial"]
        it["licence_class"] = "noncommercial" if "noncommercial" in classes else ("unknown" if "unknown" in classes else "commercial")
    os.makedirs(it.dir, exist_ok=True)
    for f in list(files) + ([thumb] if thumb else []):
        dest = os.path.join(it.dir, "thumb" + os.path.splitext(f)[1] if f == thumb else os.path.basename(f))
        (shutil.move if move else shutil.copy2)(f, dest)
        it["files"].append(os.path.basename(dest))
    with open(it.path("item.json"), "w") as fh:
        json.dump(it, fh, indent=1)
    rebuild_index()
    return it


def _refs(recipe):
    out = []
    if isinstance(recipe, str):
        return [recipe] if "/" in recipe else []
    if isinstance(recipe, dict):
        for v in recipe.values():
            out += _refs(v)
    elif isinstance(recipe, (list, tuple)):
        for v in recipe:
            out += _refs(v)
    return out


def resolve(ref, _seen=None):
    """The item and all its units, dependencies first (each once): [Item, ...]."""
    _seen = _seen if _seen is not None else {}
    it = get(ref)
    out = []
    for d in it.get("deps", []):
        if d not in _seen:
            out += resolve(d, _seen)
    if it.id not in _seen:
        _seen[it.id] = True
        out.append(it)
    return out


def items(kind=None):
    if not os.path.isdir(ROOT):
        return []
    out = []
    for k in sorted(os.listdir(ROOT)):
        if k not in KINDS or (kind and k != kind):
            continue
        for n in sorted(os.listdir(os.path.join(ROOT, k))):
            vs = _versions(k, n)
            if vs:
                out.append(get(f"{k}/{n}@{vs[-1]}"))
    return out


def search(query="", kind=None, tags=(), licence_class=None):
    """Items whose name, tags, note or source text contain every word of `query` (or match a glob)."""
    words = [w.lower() for w in query.split()]
    out = []
    for it in items(kind):
        hay = " ".join([it["name"], " ".join(it.get("tags", [])), it.get("note", ""),
                        json.dumps(it.get("source", {}))]).lower()
        if words and not all(w in hay or fnmatch.fnmatch(it["name"], w) for w in words):
            continue
        if tags and not set(tags) <= set(it.get("tags", [])):
            continue
        if licence_class and it.get("licence_class") != licence_class:
            continue
        out.append(it)
    return out


def rebuild_index():
    idx = [{"id": it.id, "version": it["version"], "tags": it.get("tags", []), "licence_class": it.get("licence_class"),
            "deps": it.get("deps", []), "note": it.get("note", "")} for it in items()]
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, "index.json"), "w") as fh:
        json.dump({"root": ROOT, "count": len(idx), "items": idx}, fh, indent=1)
    return idx


def check_use(refs, use="commercial"):
    """Licence problems for a video that uses these references (with every unit they pull): [(id, class)]."""
    bad = []
    for r in refs:
        for it in resolve(r):
            if use == "commercial" and it.get("licence_class") != "commercial":
                bad.append((it.id, it.get("licence_class")))
    return bad


# ------------------------------------------------------------------ inside Blender
def save_blend(kind, name, datablocks, fname="unit.blend", **meta):
    """Write the given datablocks (objects, materials, actions, collections, node groups...) into a .blend unit."""
    import bpy
    import tempfile
    tmp = os.path.join(tempfile.mkdtemp(prefix="wklib_"), fname)
    bpy.data.libraries.write(tmp, set(datablocks), fake_user=True, compress=True)
    return add(kind, name, files=[tmp], move=True, **meta)


def load_blend(ref, link=False, collection=None):
    """Append (or link) every datablock of a .blend unit; returns {'objects': [...], 'materials': [...], ...}."""
    import bpy
    it = get(ref)
    blend = next((it.path(f) for f in it["files"] if f.endswith(".blend")), None)
    if blend is None:
        raise KeyError(f"library: {ref} has no .blend file")
    got = {}
    with bpy.data.libraries.load(blend, link=link) as (src, dst):
        for attr in ("objects", "materials", "actions", "collections", "node_groups", "images", "meshes", "armatures"):
            setattr(dst, attr, list(getattr(src, attr)))
            got[attr] = getattr(dst, attr)
    sc = bpy.context.scene
    target = collection or sc.collection
    for ob in got.get("objects", []):
        if ob is not None and ob.name not in target.objects and not ob.users_collection:
            target.objects.link(ob)
    return got


def main():
    import argparse
    ap = argparse.ArgumentParser(description="worldkit asset library (units + recipes)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--kind")
    s.add_argument("--tag", action="append", default=[])
    sub.add_parser("list")
    sh = sub.add_parser("show")
    sh.add_argument("ref")
    sub.add_parser("index")
    a = ap.parse_args()
    if a.cmd in ("search", "list"):
        for it in search(getattr(a, "query", ""), getattr(a, "kind", None), getattr(a, "tag", [])):
            print(f"{it.id}@{it['version']:<3} {it.get('licence_class', '?'):<14} {','.join(it.get('tags', []))}  {it.get('note', '')}")
    elif a.cmd == "show":
        for it in resolve(a.ref):
            print(f"{it.id}@{it['version']}  [{it.get('licence_class')}]  files: {', '.join(it['files'])}")
    else:
        print(f"{len(rebuild_index())} items in {ROOT}")


if __name__ == "__main__":
    main()
