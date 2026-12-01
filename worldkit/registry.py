"""The plug-in registry: every capability of the engine, a kit or a project is a named, documented, validated
callable, discovered by `load_plugins` instead of imported by hand. Pure Python: nothing here imports bpy, so a
video spec can be validated and the catalogue written outside Blender.

    from worldkit.registry import register, P

    @register("water.river", doc="A silty river surface over a flat object or bounds.",
              params={"bounds": P("bounds", doc="x0, x1, y0, y1, z"),
                      "style": P("str", "silty", choices=("silty", "clear")),
                      "wave_height": P("float", 0.10, range=(0, 2))},
              cost="cpu-build", licence="procedural", stage="ground",
              example={"bounds": [-200, 200, -40, 40, 0.0]})
    def river(ctx, bounds, style, wave_height):          # ctx: worldkit.spec.project.StepCtx (scene, results, log)
        from worldkit import water                       # import Blender modules inside the call
        return water.river(tuple(bounds), style=style, wave_height=wave_height)

    registry.load_plugins()                               # engine plug-ins (worldkit/plugins/*.py)
    registry.load_plugins(kits=["egypt_ok"], paths=["~/reels/nile/plugins.py"])
    params, errors = registry.validate("water.river", {"bounds": [0, 1, 0, 1, 0], "stlye": "x"})
    # errors: ["unknown parameter 'stlye' (did you mean 'style'?)", ...]

Kinds:
    step      a build step (Blender), fn(ctx, **params) -> result (an object, a dict of objects, anything); it runs
              in a shot stage (`stage`, default "shot"), and later steps reference its result as "@<step id>"
    camera    fn(ctx, **params) -> camera keys; ctx.keys holds the keys so far (a chain: keys -> path -> follow)
    builder   fn(ctx, size, **params) -> a mesh object, origin bottom centre (hero builders)
    strokes   fn(ctx, **params) -> brush strokes for worldkit.decal (painted marks)
    post      a post-production fragment (reel.json): fn(ctx, **params) -> the fragment (default: params); checked
              at compile time, never run in Blender
    setup     fn(ctx, **params): kit configuration, run once before the shot (stage "setup")

Licences: `licence` says what a plug-in brings into the video (code it runs, assets it loads), e.g. "procedural",
"CC0", "MIT", "CC0/CC-BY (filtered)", "non-commercial: SMPL". `licence_class()` sorts them into commercial,
noncommercial and unknown; `video.py check` refuses noncommercial and unknown ones in a spec with
`assets.use: commercial`.
"""
import difflib
import importlib
import importlib.util
import os
import pkgutil
import re
import sys

KINDS = ("step", "camera", "builder", "strokes", "post", "setup")
STAGES = ("setup", "shot", "after_shot", "after_camera", "ground", "water", "detail", "scatter", "preset", "atmosphere")
COSTS = ("free", "cpu-build", "cpu-heavy", "network", "gpu", "gpu-heavy", "post")
TYPES = ("any", "int", "float", "number", "bool", "str", "list", "dict", "vec2", "vec3", "color", "area", "bounds",
         "keys", "time", "obj", "ref", "strokes", "path")
class Missing:
    def __repr__(self):
        return "REQUIRED"


REQUIRED = Missing()


class SpecError(Exception):
    """A list of problems, each (path, message). path is a tuple into the spec (("shots", 0, "steps", 1, "x"))."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(f"{fmt_path(p)}: {m}" for p, m in self.problems))


def fmt_path(path):
    out = ""
    for k in path or ():
        out += f"[{k}]" if isinstance(k, int) else (f".{k}" if out else str(k))
    return out or "<root>"


# ------------------------------------------------------------------ parameter schema
class Param:
    """One parameter: type (see TYPES), default (REQUIRED if absent), range (lo, hi) for numbers, choices,
    items (the element type of a list), doc, nullable (None allowed)."""

    def __init__(self, type="any", default=REQUIRED, range=None, choices=None, doc="", items=None, nullable=None):
        if type not in TYPES:
            raise ValueError(f"unknown parameter type {type!r} (types: {', '.join(TYPES)})")
        self.type, self.default, self.range, self.choices, self.doc, self.items = type, default, range, choices, doc, items
        self.nullable = (default is None) if nullable is None else nullable

    @property
    def required(self):
        return self.default is REQUIRED

    def to_dict(self):
        d = {"type": self.type}
        if not self.required:
            d["default"] = self.default
        for k in ("range", "choices", "items"):
            if getattr(self, k) is not None:
                d[k] = list(getattr(self, k)) if isinstance(getattr(self, k), tuple) else getattr(self, k)
        if self.doc:
            d["doc"] = self.doc
        return d


P = Param


def _as_param(v):
    if isinstance(v, Param):
        return v
    if isinstance(v, dict) and "type" in v:
        return Param(**v)
    return Param(_infer(v), v)                               # a bare default


def _infer(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, (list, tuple)):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return "any"


def is_runtime_ref(v):
    """"@id" / "@id.attr": the result of an earlier step, resolved in Blender."""
    return isinstance(v, str) and v.startswith("@") and not v.startswith("@@") and len(v) > 1


_NUM = (int, float)
_TIME = re.compile(r"^\s*[A-Za-z_]\w*(\.end)?(\s*[+-]\s*(\d+(\.\d*)?|\.\d+))*\s*$")


def _isnum(v):
    return isinstance(v, _NUM) and not isinstance(v, bool)


def _nums(v, n):
    return isinstance(v, (list, tuple)) and len(v) in (n if isinstance(n, tuple) else (n,)) and \
        all(_isnum(x) or is_runtime_ref(x) for x in v)


def check_value(p, v, name="value"):
    """Problems (list of messages) for value v against Param p; [] when it fits."""
    if v is None:
        return [] if p.nullable or p.type == "any" else [f"{name}: null is not allowed (type {p.type})"]
    if is_runtime_ref(v) or p.type == "any":
        return []
    t = p.type
    ok = True
    if t == "int":
        ok = isinstance(v, int) and not isinstance(v, bool)
    elif t in ("float", "number"):
        ok = _isnum(v)
    elif t == "bool":
        ok = isinstance(v, bool)
    elif t in ("str", "path"):
        ok = isinstance(v, str)
    elif t == "list":
        ok = isinstance(v, (list, tuple))
    elif t == "dict":
        ok = isinstance(v, dict)
    elif t == "vec2":
        ok = _nums(v, 2)
    elif t == "vec3":
        ok = _nums(v, 3)
    elif t == "color":
        ok = _nums(v, (3, 4))
    elif t == "area":
        ok = _nums(v, 4)
    elif t == "bounds":
        ok = _nums(v, (5, 6))
    elif t == "time":
        ok = _isnum(v) or (isinstance(v, str) and bool(_TIME.match(v)))
    elif t == "keys":
        ok = isinstance(v, (list, tuple)) and all(_key_ok(k) for k in v)
    elif t in ("obj", "ref"):
        ok = isinstance(v, str)
    elif t == "strokes":
        ok = isinstance(v, (str, list))
    if not ok:
        return [f"{name}: expected {t}, got {_show(v)}"]
    out = []
    if p.range is not None and _isnum(v):
        lo, hi = p.range
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            out.append(f"{name}: {v} is out of range [{lo}, {hi}]")
    if p.choices is not None and not isinstance(v, (list, dict)) and v not in p.choices:
        sug = difflib.get_close_matches(str(v), [str(c) for c in p.choices], 1)
        out.append(f"{name}: {v!r} is not one of {list(p.choices)}" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
    if p.items is not None and isinstance(v, (list, tuple)):
        ip = _as_param(p.items) if not isinstance(p.items, str) else Param(p.items)
        for i, x in enumerate(v):
            out += check_value(ip, x, f"{name}[{i}]")
    return out


def _key_ok(k):
    """A camera key: [t, [cx, cy, cz], [tx, ty, tz], lens] or the flat 8 numbers of camera.key()."""
    if isinstance(k, dict):
        return "t" in k and "cam" in k and "tgt" in k
    if not isinstance(k, (list, tuple)):
        return False
    if len(k) == 8:
        return all(_isnum(x) for x in k)
    return len(k) == 4 and _isnum(k[0]) and _nums(k[1], 3) and _nums(k[2], 3) and _isnum(k[3])


def _show(v):
    s = repr(v)
    return s if len(s) < 60 else s[:57] + "..."


# ------------------------------------------------------------------ the registry
class Plugin:
    def __init__(self, name, fn, params, kind, stage, cost, licence, doc, example, strict, ai, source, licence_for=None):
        self.name, self.fn, self.params, self.kind, self.stage = name, fn, params, kind, stage
        self.licence_for = licence_for
        self.cost, self.licence, self.doc, self.example, self.strict, self.ai = cost, licence, doc, example, strict, ai
        self.source = source

    @property
    def namespace(self):
        return self.name.split(".")[0]

    def describe(self):
        return {"name": self.name, "kind": self.kind, "stage": self.stage, "cost": self.cost, "licence": self.licence,
                "ai": self.ai, "doc": self.doc, "params": {k: p.to_dict() for k, p in self.params.items()},
                "example": self.example, "source": self.source}

    def licence_of(self, params=None):
        """The licence of one use: licence_for(params) when the plug-in declares it (e.g. per export mode)."""
        if self.licence_for is not None and params is not None:
            try:
                return self.licence_for(params)
            except Exception:
                return self.licence
        return self.licence

    def __call__(self, *a, **kw):
        return self.fn(*a, **kw)


_REG = {}
_LOADED = set()


def register(name, params=None, *, kind="step", stage=None, cost="cpu-build", licence="procedural", doc="",
             example=None, strict=True, ai=False, licence_for=None):
    """Decorator: register `fn` under `name` ("namespace.capability"). params: {name: Param | {type...} | default}.
    strict=False lets unknown parameters through with a warning (open schemas, e.g. post fragments).
    licence_for(params) -> licence, when one use's licence depends on its parameters."""
    if not re.match(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$", name):
        raise ValueError(f"plug-in name {name!r}: use lower-case 'namespace.name' (dots, digits, underscores)")
    if kind not in KINDS:
        raise ValueError(f"{name}: kind {kind!r} not in {KINDS}")
    for c in str(cost).split(","):
        if c.strip() not in COSTS:
            raise ValueError(f"{name}: cost {c!r} not in {COSTS}")
    if stage is None:
        stage = {"setup": "setup"}.get(kind, "shot")
    if stage not in STAGES:
        raise ValueError(f"{name}: stage {stage!r} not in {STAGES}")
    ps = {k: _as_param(v) for k, v in (params or {}).items()}

    def deco(fn):
        src = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}"
        old = _REG.get(name)
        if old is not None and old.source != src:
            raise ValueError(f"plug-in {name!r} registered twice: {old.source} and {src}")
        _REG[name] = Plugin(name, fn, ps, kind, stage, cost, licence,
                            (doc or (fn.__doc__ or "").strip().split("\n\n")[0]).strip(), example, strict, ai, src,
                            licence_for)
        return fn
    return deco


def get(name):
    """The plug-in, or KeyError with the closest names."""
    p = _REG.get(name)
    if p is None:
        sug = difflib.get_close_matches(name, list(_REG), 3)
        raise KeyError(f"unknown plug-in {name!r}" + (f" (did you mean {', '.join(sug)}?)" if sug else ""))
    return p


lookup = get


def exists(name):
    return name in _REG


def names(kind=None, namespace=None):
    return sorted(n for n, p in _REG.items() if (kind is None or p.kind == kind) and
                  (namespace is None or p.namespace == namespace))


def plugins(kind=None):
    return [_REG[n] for n in names(kind)]


def list_plugins(kind=None):
    return [p.describe() for p in plugins(kind)]


def validate(name, params, path=()):
    """(params with defaults filled, problems [(path, message)], warnings [(path, message)])."""
    problems, warnings = [], []
    try:
        pl = get(name)
    except KeyError as e:
        return dict(params or {}), [(tuple(path), str(e.args[0]))], []
    params = dict(params or {})
    if not isinstance(params, dict):
        return {}, [(tuple(path), f"{name}: parameters must be a mapping")], []
    out = {}
    for k, v in params.items():
        p = pl.params.get(k)
        if p is None:
            sug = difflib.get_close_matches(str(k), list(pl.params), 1)
            msg = f"unknown parameter {k!r} for {name}" + (f" (did you mean {sug[0]!r}?)" if sug else "") + \
                (f"; parameters: {', '.join(pl.params)}" if not sug and pl.params else "")
            (problems if pl.strict else warnings).append((tuple(path) + (k,), msg))
            out[k] = v
            continue
        for m in check_value(p, v, k):
            problems.append((tuple(path) + (k,), f"{name}: {m}"))
        out[k] = v
    for k, p in pl.params.items():
        if k not in out:
            if p.required:
                problems.append((tuple(path), f"{name}: missing required parameter {k!r}" + (f" ({p.doc})" if p.doc else "")))
            else:
                out[k] = p.default
    return out, problems, warnings


def check(name, params, path=()):
    """validate() that raises SpecError; returns the filled params."""
    out, problems, _ = validate(name, params, path)
    if problems:
        raise SpecError(problems)
    return out


# ------------------------------------------------------------------ licences
_PERMISSIVE = ("procedural", "cc0", "public domain", "public-domain", "pd", "mit", "apache-2.0", "apache", "bsd",
               "bsd-2-clause", "bsd-3-clause", "isc", "zlib", "mpl-2.0", "ofl", "unlicense", "gpl", "gpl-2.0", "gpl-3.0",
               "gpl-3.0-or-later", "lgpl", "lgpl-3.0", "cc-by", "cc-by-4.0", "cc-by-3.0", "cc-by-sa", "cc-by-sa-4.0",
               "cc0/cc-by (filtered)", "own", "engine", "cmu mocap", "cmu", "nvidia open model license",
               "mixamo", "adobe mixamo")


def licence_class(lic):
    """'commercial' (usable in a commercial video, maybe with a credit line), 'noncommercial' or 'unknown'.
    Several licences joined with '+' / ',' / ';' (code + assets) take the most restrictive class."""
    if lic is None:
        return "unknown"
    s = str(lic).strip().lower()
    if not s or s in ("?", "unknown", "none"):
        return "unknown"
    if s.startswith(("non-commercial", "noncommercial", "personal")) or re.search(r"(^|[^a-z])nc([^a-z]|$)", s) \
            or "non-commercial" in s or "research only" in s:
        return "noncommercial"
    parts = [x.strip() for x in re.split(r"[+,;]", s) if x.strip()]
    classes = []
    for x in parts:
        x = re.sub(r"\s*\(.*\)$", "", x).strip()
        alts = [a.strip() for a in x.split("/")]             # "CC0/CC-BY": any of them (per asset, filtered)
        classes.append("commercial" if all(a in _PERMISSIVE or a.startswith(("cc0", "cc-by", "public domain"))
                                           for a in alts) else "unknown")
    return "unknown" if "unknown" in classes else "commercial"


# ------------------------------------------------------------------ discovery
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KITS_DIR = os.path.join(REPO, "worldkit", "kits")


def kit_names():
    """Kits that ship a plugins.py."""
    if not os.path.isdir(KITS_DIR):
        return []
    return sorted(d for d in os.listdir(KITS_DIR) if os.path.exists(os.path.join(KITS_DIR, d, "plugins.py")))


def _load_file(path, modname):
    path = os.path.abspath(os.path.expanduser(path))
    if path in _LOADED:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(f"plug-in file not found: {path}")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    _LOADED.add(path)


def load_plugins(packages=("worldkit.plugins",), kits=(), paths=()):
    """Import plug-in modules so they register: every module of each package (default: the engine's
    worldkit/plugins/), each kit's worldkit/kits/<kit>/plugins.py (loaded by path, so a kit package that needs
    Blender at import still registers outside it; kits="all" loads every kit), and project plugins.py files."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    for pkg in packages or ():
        mod = importlib.import_module(pkg)
        for info in pkgutil.iter_modules(mod.__path__):
            if not info.name.startswith("_"):
                importlib.import_module(f"{pkg}.{info.name}")
    if kits == "all":
        kits = kit_names()
    for k in kits or ():
        p = os.path.join(KITS_DIR, k, "plugins.py")
        if not os.path.exists(p):
            raise FileNotFoundError(f"kit {k!r} has no plug-ins ({p}); kits with plug-ins: {', '.join(kit_names())}")
        _load_file(p, f"worldkit_kit_plugins_{k}")
    for p in paths or ():
        stem = re.sub(r"\W", "_", os.path.abspath(os.path.expanduser(p)))
        _load_file(p, f"worldkit_project_plugins_{stem[-60:]}")
    return names()


def _reset():
    """Tests only: forget every plug-in and loaded file (modules stay imported: reload them to re-register)."""
    _REG.clear()
    _LOADED.clear()
    for m in [m for m in sys.modules if m.startswith(("worldkit.plugins.", "worldkit_kit_plugins_", "worldkit_project_plugins_"))]:
        del sys.modules[m]
