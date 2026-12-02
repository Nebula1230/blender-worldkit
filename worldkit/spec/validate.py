"""Check a loaded spec against the schema and the plug-in registry, and normalise it into the resolved form that
compile.py writes (video.resolved.json) and project.py builds. Errors name the YAML file and line.

    from worldkit.spec import load, validate
    res = validate.resolve(load.load("video.yaml"))
    if res.problems: print(res.report())                   # "video.yaml:23: shots[1].steps[0]: unknown parameter ..."
    res.data                                               # the resolved spec (JSON-ready)

Resolved shot:
    {"id", "span": [t0, t1], "frames": [f0, f1], "world", "config": {...CONFIG...}, "quality": {...}, "args": [...],
     "steps": [{"id", "use", "stage", "params", "at"}], "camera": [{"id", "use", "params", "at"}],
     "heroes": [name, ...], "transition": {"type", "dur"}, "story": [{id, dur, voice, text, label}], "sound": [...]}
"""
import copy
import difflib
import os
import re

from .. import registry as R
from . import load as L
from . import schema as S

RUNTIME_BUILTINS = ("scene", "camera", "hero")


class Result:
    def __init__(self, doc):
        self.doc = doc
        self.problems, self.warnings = [], []
        self.data = None
        self.used = {}                                     # plug-in name -> first path where it is used
        self.uses = []                                     # (plug-in name, path, params) of every use

    def err(self, path, msg):
        self.problems.append((tuple(path), msg))

    def warn(self, path, msg):
        self.warnings.append((tuple(path), msg))

    def _fmt(self, items):
        return [f"{self.doc.where(p)}: {R.fmt_path(p)}: {m}" for p, m in items]

    def errors(self):
        return self._fmt(self.problems)

    def warning_lines(self):
        return self._fmt(self.warnings)

    def report(self):
        out = [f"error   {x}" for x in self.errors()] + [f"warning {x}" for x in self.warning_lines()]
        return "\n".join(out) if out else "ok"

    @property
    def ok(self):
        return not self.problems


# ------------------------------------------------------------------ field tables
def fields(res, table, d, path, strict=True, what="section"):
    """Fill defaults and check types of a mapping against a table of Params."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        res.err(path, f"{what}: expected a mapping, got {type(d).__name__}")
        return {k: copy.deepcopy(p.default) for k, p in table.items() if not p.required}
    out = {}
    for k, v in d.items():
        p = table.get(k)
        if p is None:
            sug = difflib.get_close_matches(str(k), list(table), 1)
            msg = f"unknown key {k!r} in {what}" + (f" (did you mean {sug[0]!r}?)" if sug else "")
            (res.err if strict else res.warn)(tuple(path) + (k,), msg)
            out[k] = v
            continue
        for m in R.check_value(p, v, k):
            res.err(tuple(path) + (k,), m)
        out[k] = v
    for k, p in table.items():
        if k not in out:
            if p.required:
                res.err(path, f"{what}: missing required key {k!r}" + (f" ({p.doc})" if p.doc else ""))
            else:
                out[k] = copy.deepcopy(p.default)
    return out


# ------------------------------------------------------------------ steps
def _step(res, item, path, kinds, default_stage=None):
    """One step item -> {"id", "use", "stage", "params", "at"} (or None)."""
    if isinstance(item, str):
        use, raw = item, {}
    elif isinstance(item, dict) and "use" in item:
        use, raw = item["use"], {k: v for k, v in item.items() if k != "use"}
    elif isinstance(item, dict) and len(item) == 1 and "." in str(next(iter(item))):
        use, raw = next(iter(item.items()))
        raw = dict(raw or {}) if isinstance(raw, dict) or raw is None else None
        if raw is None:
            res.err(path, f"{use}: parameters must be a mapping")
            return None
        path = tuple(path) + (use,)
    else:
        res.err(path, "a step is `- use: <plug-in>` (+ parameters), `- <plug-in>: {...}` or `- <plug-in>`")
        return None
    if not isinstance(use, str):
        res.err(tuple(path) + ("use",), "use: expected a plug-in name")
        return None
    sid, stage = raw.pop("id", None), raw.pop("stage", None)
    raw.pop("doc", None)
    if "with" in raw:
        params = raw.pop("with") or {}
        for k in raw:
            res.err(tuple(path) + (k,), f"{use}: parameters go either inline or under with:, not both")
        if not isinstance(params, dict):
            res.err(tuple(path) + ("with",), f"{use}: with: expected a mapping")
            return None
    else:
        params = raw
    if not R.exists(use):
        sug = difflib.get_close_matches(use, R.names(), 3)
        res.err(tuple(path) + ("use",) if isinstance(item, dict) and "use" in item else path,
                f"unknown plug-in {use!r}" + (f" (did you mean {', '.join(sug)}?)" if sug else ""))
        return None
    pl = R.get(use)
    if pl.kind not in kinds:
        res.err(path, f"{use} is a {pl.kind} plug-in; expected {' or '.join(kinds)} here")
        return None
    params, probs, warns = R.validate(use, params, path)
    for p, m in probs:
        res.err(p, m)
    for p, m in warns:
        res.warn(p, m)
    stage = stage or default_stage or pl.stage
    if stage not in R.STAGES:
        res.err(tuple(path) + ("stage",), f"stage {stage!r} not in {list(R.STAGES)}")
    res.used.setdefault(use, tuple(path))
    res.uses.append((use, tuple(path), params))
    return {"id": sid, "use": use, "stage": stage, "params": params, "at": list(path)}


def _steps(res, items, path, kinds=("step", "setup")):
    if items is None:
        return []
    if not isinstance(items, list):
        res.err(path, "steps: expected a list")
        return []
    out = []
    for i, it in enumerate(items):
        s = _step(res, it, tuple(path) + (i,), kinds)
        if s:
            out.append(s)
    return out


def _ids(res, steps):
    """Give every step a unique id (default: its plug-in name, then name#2, name#3...)."""
    taken = {st["id"] for st in steps if st["id"]}
    seen = set()
    for st in steps:
        if st["id"]:
            if st["id"] in seen:
                res.err(tuple(st["at"]), f"duplicate step id {st['id']!r}")
            seen.add(st["id"])
    for st in steps:
        if not st["id"]:
            sid, n = st["use"], 1
            while sid in taken:
                n += 1
                sid = f"{st['use']}#{n}"
            st["id"] = sid
            taken.add(sid)
    return steps


def _refs(v):
    if R.is_runtime_ref(v):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _refs(x)
    elif isinstance(v, list):
        for x in v:
            yield from _refs(x)


def ref_target(ref, ids):
    """The step id a "@id.attr" reference points at (longest id prefix), or None."""
    body = ref[1:]
    best = None
    for i in ids:
        if body == i or body.startswith(i + "."):
            if best is None or len(i) > len(best):
                best = i
    return best


# ------------------------------------------------------------------ the whole spec
def resolve(doc, extra_plugins=()):
    res = Result(doc)
    raw = doc.data
    for k in raw:
        if k not in S.SECTIONS:
            sug = difflib.get_close_matches(str(k), S.SECTIONS, 1)
            res.err((k,), f"unknown section {k!r}" + (f" (did you mean {sug[0]!r}?)" if sug else "") +
                    f"; sections: {', '.join(S.SECTIONS)}")
    refs = []
    data = L.resolve_refs(raw, refs)
    for p, m in refs:
        res.err(p, m)

    # plug-ins: engine, kits, project files
    kits = data.get("kits") or {}
    if isinstance(kits, list):
        kits = {k: {} for k in kits}
    if not isinstance(kits, dict):
        res.err(("kits",), "kits: a list of kit names or a mapping kit -> options")
        kits = {}
    plugin_files = list(data.get("plugins") or [])
    if os.path.exists(os.path.join(doc.base, "plugins.py")) and "plugins.py" not in plugin_files:
        plugin_files.append("plugins.py")
    plugin_files += list(extra_plugins)
    R.load_plugins()
    for k in kits:
        try:
            R.load_plugins(packages=(), kits=[k])
        except FileNotFoundError as e:
            res.err(("kits", k), str(e))
        except Exception as e:                                       # a broken kit file: say so, keep checking
            res.err(("kits", k), f"kit plug-ins failed to load: {type(e).__name__}: {e}")
    for i, f in enumerate(plugin_files):
        p = f if os.path.isabs(os.path.expanduser(f)) else os.path.join(doc.base, f)
        try:
            R.load_plugins(packages=(), paths=[p])
        except Exception as e:
            res.err(("plugins", i), f"project plug-ins {f!r} failed to load: {type(e).__name__}: {e}")

    meta = fields(res, S.META, data.get("meta"), ("meta",), what="meta")
    name = meta.get("name") or "video"
    if not re.match(r"^[A-Za-z0-9][\w.-]*$", str(name)):
        res.err(("meta", "name"), f"name {name!r}: letters, digits, '_', '-', '.' only (it names folders)")
    fps = meta["fps"] if isinstance(meta.get("fps"), int) else 30
    formats = []
    for i, f in enumerate(meta.get("formats") or [{"id": "reel", "aspect": "9:16"}]):
        fp = ("meta", "formats", i)
        f = fields(res, S.FORMAT, f, fp, what="format")
        if f.get("aspect") not in S.ASPECTS and not f.get("size"):
            res.err(fp + ("aspect",), f"aspect {f.get('aspect')!r}: one of {list(S.ASPECTS)}, or give size: [w, h]")
        f["size"] = list(f.get("size") or S.ASPECTS.get(f.get("aspect"), [1080, 1920]))
        formats.append(f)
    meta["formats"] = formats
    meta["out"] = meta.get("out") or f"out/{name}"

    assets = fields(res, S.ASSETS, data.get("assets"), ("assets",), what="assets")
    items = []
    for i, it in enumerate(assets.get("items") or []):
        items.append(fields(res, S.ASSET_ITEM, it, ("assets", "items", i), what="asset"))
    assets["items"] = items

    # kit configuration -> setup steps
    kit_steps = []
    for k, opts in kits.items():
        if opts:
            cfg_name = f"{k}.configure"
            if not R.exists(cfg_name):
                res.err(("kits", k), f"kit {k!r} takes no options (no {cfg_name} plug-in)")
                continue
            s = _step(res, {"use": cfg_name, **opts}, ("kits", k), ("setup",))
            if s:
                s["id"] = cfg_name
                kit_steps.append(s)

    # worlds
    worlds_raw = data.get("worlds") or {}
    if not isinstance(worlds_raw, dict):
        res.err(("worlds",), "worlds: a mapping name -> {steps, config, sky}")
        worlds_raw = {}
    worlds = {}

    def world(wn, path, stack=()):
        if wn in worlds:
            return worlds[wn]
        if wn not in worlds_raw:
            sug = difflib.get_close_matches(str(wn), list(worlds_raw), 1)
            res.err(path, f"unknown world {wn!r}" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
            return None
        if wn in stack:
            res.err(("worlds", wn), f"world extends loop: {' -> '.join(stack + (wn,))}")
            return None
        w = fields(res, S.WORLD, worlds_raw[wn], ("worlds", wn), what=f"world {wn}")
        steps = _steps(res, w.get("steps"), ("worlds", wn, "steps"))
        cfg = dict(w.get("config") or {})
        if w.get("sky"):
            cfg.setdefault("sky", w["sky"])
        if w.get("extends"):
            base = world(w["extends"], ("worlds", wn, "extends"), stack + (wn,))
            if base:
                steps = copy.deepcopy(base["steps"]) + steps
                cfg = {**base["config"], **cfg}
        worlds[wn] = {"steps": steps, "config": cfg, "doc": w.get("doc")}
        return worlds[wn]

    for wn in worlds_raw:
        world(wn, ("worlds", wn))

    # heroes
    heroes_raw = data.get("heroes") or {}
    heroes = {}
    for hn, h in (heroes_raw.items() if isinstance(heroes_raw, dict) else []):
        heroes[hn] = fields(res, S.HERO, h, ("heroes", hn), what=f"hero {hn}")
        heroes[hn]["name"] = heroes[hn].get("name") or hn

    # cast: carried; a `use` plug-in is checked
    cast = data.get("cast") or {}
    for cn, c in (cast.items() if isinstance(cast, dict) else []):
        if isinstance(c, dict) and c.get("use"):
            _step(res, c, ("cast", cn), ("step", "setup"))

    # shots
    shots_raw = data.get("shots")
    if not isinstance(shots_raw, list) or not shots_raw:
        res.err(("shots",), "shots: a list of at least one shot")
        shots_raw = []
    shots, prev_end, prev_overlap, ids_seen = [], 0.0, 0.0, set()
    for i, sh in enumerate(shots_raw):
        sp = ("shots", i)
        s = fields(res, S.SHOT, sh, sp, what="shot")
        sid = str(s.get("id") or f"S{i + 1}")
        if not re.match(r"^[A-Za-z_][\w]*$", sid):
            res.err(sp + ("id",), f"shot id {sid!r}: a letter or '_', then letters, digits, '_' (time expressions use it)")
        if sid in ids_seen:
            res.err(sp + ("id",), f"duplicate shot id {sid!r}")
        ids_seen.add(sid)
        tr = s.get("transition") or "cut"
        tr = {"type": tr} if isinstance(tr, str) else dict(tr) if isinstance(tr, dict) else {"type": "cut"}
        tr.setdefault("dur", 0.0 if tr.get("type", "cut") == "cut" else 0.5)
        if s.get("span"):
            t0, t1 = map(float, s["span"])
        elif s.get("dur"):
            t0 = prev_end - prev_overlap
            t1 = t0 + float(s["dur"])
        else:
            res.err(sp, f"shot {sid}: give span: [t0, t1] or dur: seconds")
            t0, t1 = prev_end, prev_end + 1.0
        if t1 <= t0:
            res.err(sp + ("span",), f"shot {sid}: span ends before it starts ({t0} -> {t1})")
        prev_end, prev_overlap = t1, float(tr.get("dur") or 0.0)

        wcfg, steps = {}, []
        if s.get("world"):
            w = world(s["world"], sp + ("world",))
            if w:
                steps += copy.deepcopy(w["steps"])
                wcfg = dict(w["config"])
        steps += _steps(res, s.get("steps"), sp + ("steps",))
        cfg = {**wcfg, **(s.get("config") or {})}
        if s.get("sky"):
            cfg["sky"] = s["sky"]
        fields(res, S.CONFIG, cfg, sp + ("config",), strict=False, what="config")

        # heroes: make (or adopt) in the shot stage, finish after the camera
        hero_names = []
        hv = s.get("hero")
        for j, h in enumerate(hv if isinstance(hv, list) else [hv] if hv else []):
            hp = sp + (("hero", j) if isinstance(hv, list) else ("hero",))
            if isinstance(h, str):
                if h not in heroes:
                    sug = difflib.get_close_matches(h, list(heroes), 1)
                    res.err(hp, f"unknown hero {h!r}" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
                    continue
                hd = copy.deepcopy(heroes[h])
            elif isinstance(h, dict):
                base = h.get("use")
                if base and base not in heroes:
                    sug = difflib.get_close_matches(str(base), list(heroes), 1)
                    res.err(hp + ("use",), f"unknown hero {base!r}" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
                    continue
                filled = fields(res, S.HERO, h, hp, what="hero")
                hd = copy.deepcopy(heroes[base]) if base else filled
                for k, v in h.items():
                    if k == "mark" and isinstance(v, dict) and isinstance(hd.get("mark"), dict):
                        hd["mark"] = {**hd["mark"], **v}
                    else:
                        hd[k] = v
                hd["name"] = h.get("name") or base or "hero"
            else:
                res.err(hp, "hero: a hero name or a mapping")
                continue
            hn = hd["name"]
            hero_names.append(hn)
            mark = hd.get("mark")
            if mark is not None:
                mark = fields(res, S.MARK, mark, hp + ("mark",), what="mark")
                st = mark.get("strokes")
                if isinstance(st, str):
                    if not R.exists(st):
                        res.err(hp + ("mark", "strokes"), f"unknown strokes plug-in {st!r}")
                    elif R.get(st).kind != "strokes":
                        res.err(hp + ("mark", "strokes"), f"{st} is a {R.get(st).kind} plug-in, not strokes")
                    else:
                        res.used.setdefault(st, hp + ("mark",))
            if hd.get("from"):
                mk = {"use": "hero.adopt", "id": f"hero.{hn}", "name": hn, "object": hd["from"], "face": hd["face"],
                      "size": hd.get("size") if _explicit_size(h, heroes_raw) else None, "mark": mark}
            else:
                if not hd.get("builder"):
                    res.err(hp, f"hero {hn}: give builder: <builder plug-in> or from: \"@step.object\"")
                    continue
                b = hd["builder"]
                if not R.exists(b) or R.get(b).kind != "builder":
                    res.err(hp + ("builder",), f"{b!r} is not a builder plug-in (builders: {', '.join(R.names('builder'))})")
                    continue
                bparams, probs, _ = R.validate(b, hd.get("params") or {}, hp + ("params",))
                for p, m in probs:
                    res.err(p, m)
                res.used.setdefault(b, hp)
                mk = {"use": "hero.make", "id": f"hero.{hn}", "name": hn, "builder": b, "params": bparams,
                      "size": hd["size"], "face": hd["face"], "mark": mark}
            st_make = _step(res, mk, hp, ("step",))
            fin = _step(res, {"use": "hero.finish", "id": f"hero.{hn}.finish", "stage": "after_camera",
                              "hero": f"@hero.{hn}", "focus": hd["focus"], "fstop": hd["fstop"], "track": hd["track"]},
                        hp, ("step",))
            if st_make:
                steps.append(st_make)
            if fin:
                steps.append(fin)
        for j, c in enumerate(s.get("cards") or []):
            cp = sp + ("cards", j)
            c = dict(c) if isinstance(c, dict) else {"kind": c}
            if c.get("subject", "@hero") == "@hero" and hero_names:
                c["subject"] = f"@hero.{hero_names[0]}"
            st = _step(res, {"use": "lighting.card", "stage": "after_camera", **c}, cp, ("step",))
            if st:
                steps.append(st)
        steps = _ids(res, steps)

        # camera chain
        cam = s.get("camera")
        if cam is None:
            res.err(sp, f"shot {sid}: no camera (camera: {{keys: [[t, [x, y, z], [tx, ty, tz], lens], ...]}})")
            cam_items = []
        elif isinstance(cam, dict) and "use" not in cam and not (len(cam) == 1 and "." in str(next(iter(cam)))):
            cam_items = [{"use": "camera.keys", **cam}]
        else:
            cam_items = cam if isinstance(cam, list) else [cam]
        camera = []
        for j, it in enumerate(cam_items):
            cpth = sp + (("camera", j) if isinstance(cam, list) else ("camera",))
            c = _step(res, it, cpth, ("camera",))
            if c:
                c["stage"] = "shot"
                camera.append(c)

        # references between steps: the target must exist and run earlier
        order = {st: k for k, st in enumerate(R.STAGES)}
        allsteps = kit_steps + steps
        known = {st["id"]: (order.get(st["stage"], 0), k) for k, st in enumerate(allsteps)}
        cam_pos = (order["shot"], len(allsteps))                 # the camera chain ends the shot stage
        for k, st in enumerate(allsteps + camera):
            here = (order.get(st["stage"], 0), k) if k < len(allsteps) else cam_pos
            for ref in _refs(st["params"]):
                body = ref[1:]
                tgt = ref_target(ref, known)
                if tgt is None and body.split(".")[0] in RUNTIME_BUILTINS:
                    if body.split(".")[0] == "hero" and not hero_names:
                        res.err(tuple(st["at"]), f"{st['use']}: {ref}: this shot has no hero")
                    continue
                if tgt is None:
                    sug = difflib.get_close_matches(body.split(".")[0], list(known), 1)
                    res.err(tuple(st["at"]), f"{st['use']}: unknown result {ref}" +
                            (f" (did you mean @{sug[0]}?)" if sug else
                             f" (results: {', '.join('@' + x for x in known) or 'none'})"))
                elif known[tgt] >= here:
                    res.err(tuple(st["at"]), f"{st['use']}: {ref} is not built yet here ({tgt} runs in stage "
                                             f"{R.STAGES[known[tgt][0]]}, after this step)")

        q = s.get("quality")
        if isinstance(q, str):
            q = {"final": q}
        for mode, preset in (q or {}).items():
            if mode not in ("preview", "final", "look"):
                res.err(sp + ("quality", mode), f"quality mode {mode!r}: preview, final or look")
            elif preset not in S.QUALITIES:
                res.warn(sp + ("quality", mode), f"quality {preset!r} is not a known preset ({', '.join(S.QUALITIES)})")

        voice = s.get("voice")
        if isinstance(voice, str):
            voice = [0.2, voice]
        elif isinstance(voice, dict):
            extra = {k: voice[k] for k in ("speed", "emphasis") if k in voice}
            voice = [float(voice.get("at", 0.2)), voice.get("text", "")] + ([extra] if extra else [])
        sound = []
        for j, cue in enumerate(s.get("sound") or []):
            sound.append(_cue(res, cue, sp + ("sound", j), shot=sid))
        shots.append({"id": sid, "span": [round(t0, 6), round(t1, 6)],
                      "frames": [round(t0 * fps), round(t1 * fps) - 1], "world": s.get("world"),
                      "config": cfg, "quality": q or {}, "args": list(s.get("args") or []),
                      "steps": kit_steps + steps, "camera": camera, "heroes": hero_names, "transition": tr,
                      "text": s.get("text"), "label": s.get("label"), "voice": voice, "sound": sound,
                      "beats": s.get("beats"), "doc": s.get("doc"), "at": list(sp)})
    for a, b in zip(shots, shots[1:]):
        if b["span"][0] < a["span"][1] - (a["transition"].get("dur") or 0.0) - 1e-6:
            res.warn(("shots", shots.index(b), "span"), f"shot {b['id']} starts before {a['id']} ends "
                     f"(overlap {a['span'][1] - b['span'][0]:.2f} s > its {a['transition']['type']} {a['transition'].get('dur', 0)} s)")
    total = max((s["span"][1] for s in shots), default=0.0)
    if meta.get("length") and abs(total - float(meta["length"])) > 0.5:
        res.warn(("meta", "length"), f"meta.length {meta['length']} s but the shots end at {total:.2f} s")

    pipeline = fields(res, S.PIPELINE, data.get("pipeline"), ("pipeline",), what="pipeline")
    for j, st in enumerate(pipeline.get("stages") or []):
        if st not in R.STAGES:
            res.err(("pipeline", "stages", j), f"unknown stage {st!r} ({', '.join(R.STAGES)})")
    render = fields(res, S.RENDER, data.get("render"), ("render",), what="render")
    for mode, preset in (render.get("quality") or {}).items():
        if preset not in S.QUALITIES:
            res.warn(("render", "quality", mode), f"quality {preset!r} is not a known preset")
    bundle = fields(res, S.BUNDLE, data.get("bundle"), ("bundle",), what="bundle")
    post = _post(res, data.get("post") or {})

    out = {"version": 1, "source": os.path.basename(doc.path or "video.yaml"), "meta": meta, "assets": assets,
           "kits": kits, "plugins": plugin_files, "vars": data.get("vars") or {}, "worlds": worlds,
           "heroes": heroes, "cast": cast, "shots": shots, "pipeline": pipeline, "post": post, "render": render,
           "bundle": bundle}
    out["licences"] = _licences(res, out)
    res.data = out
    return res


def _explicit_size(h, heroes_raw):
    """An adopted hero keeps its own dims unless the spec gives a size."""
    if isinstance(h, dict):
        return "size" in h or "size" in (heroes_raw.get(h.get("use")) or {})
    return "size" in (heroes_raw.get(h) or {})


# ------------------------------------------------------------------ post fragments
_TIME_KEYS = ("at", "from", "to")


def _cue(res, cue, path, shot=None):
    """A sound cue: shot-relative times (numbers) become time expressions on the shot ("A+1.2")."""
    if not isinstance(cue, dict):
        res.err(path, "a sound cue is a mapping {sound, at | times | every + from/to | bed: true, ...}")
        return {}
    cue = dict(cue)
    if shot is not None:
        for k in _TIME_KEYS:
            if isinstance(cue.get(k), (int, float)) and not isinstance(cue.get(k), bool):
                cue[k] = f"{shot}+{cue[k]:g}" if cue[k] >= 0 else f"{shot}-{-cue[k]:g}"
        if isinstance(cue.get("times"), list):
            cue["times"] = [f"{shot}+{t:g}" if isinstance(t, (int, float)) else t for t in cue["times"]]
        if cue.get("bed"):
            cue.setdefault("from", shot)
            cue.setdefault("to", f"{shot}.end")
    name = "sound.bed" if cue.get("bed") else "sound.cue"
    if R.exists(name):
        _, probs, warns = R.validate(name, cue, path)
        for p, m in probs:
            res.err(p, m)
        for p, m in warns:
            res.warn(p, m)
        res.used.setdefault(name, tuple(path))
    return cue


POST_KEYS = ("name", "fps", "size", "out_dir", "frames", "tools", "narrator", "voice", "grade", "edit", "mix", "music",
             "overlay", "sound", "segments", "shots", "realism", "continuity")


def _post(res, post):
    if not isinstance(post, dict):
        res.err(("post",), "post: a mapping of reel.json sections")
        return {}
    post = copy.deepcopy(post)
    for k in post:
        if k not in POST_KEYS:
            sug = difflib.get_close_matches(str(k), POST_KEYS, 1)
            res.warn(("post", k), f"post.{k} is not a reel.json section the post kit reads" +
                     (f" (did you mean {sug[0]!r}?)" if sug else ""))
    for k in ("segments", "shots"):
        if k in post:
            res.warn(("post", k), f"post.{k} replaces the {k} compiled from the shots")
    for j, c in enumerate(((post.get("overlay") or {}).get("components")) or []):
        p = ("post", "overlay", "components", j)
        t = c.get("type") if isinstance(c, dict) else None
        nm = f"overlay.{t}"
        if not t:
            res.err(p, "an overlay component needs type: (hook, shot_title, captions, label, counter, ...)")
        elif not R.exists(nm):
            sug = difflib.get_close_matches(nm, R.names(namespace="overlay"), 1)
            res.err(p + ("type",), f"unknown overlay component {t!r}" + (f" (did you mean {sug[0][8:]!r}?)" if sug else ""))
        else:
            _, probs, warns = R.validate(nm, {k: v for k, v in c.items() if k != "type"}, p)
            for q, m in probs:
                res.err(q, m)
            for q, m in warns:
                res.warn(q, m)
            res.used.setdefault(nm, p)
    for j, layer in enumerate(((post.get("music") or {}).get("layers")) or []):
        p = ("post", "music", "layers", j)
        t = layer.get("type") if isinstance(layer, dict) else None
        nm = f"music.{t}"
        if not R.exists(nm):
            res.err(p + ("type",), f"unknown music layer {t!r} ({', '.join(n[6:] for n in R.names(namespace='music'))})")
        else:
            _, probs, warns = R.validate(nm, {k: v for k, v in layer.items() if k != "type"}, p)
            for q, m in probs:
                res.err(q, m)
            for q, m in warns:
                res.warn(q, m)
            res.used.setdefault(nm, p)
    snd = post.get("sound") or {}
    for j, cue in enumerate(snd.get("cues") or []):
        snd["cues"][j] = _cue(res, cue, ("post", "sound", "cues", j))
    return post


# ------------------------------------------------------------------ licences
def _licences(res, data):
    """Every plug-in and asset the video uses, with its licence class; commercial use refuses the others."""
    use = data["assets"].get("use", "commercial")
    out = []
    seen = set()
    uses = list(res.uses) + [(n, p, None) for n, p in res.used.items() if n not in {u[0] for u in res.uses}]
    for name, path, params in uses:
        pl = R.get(name)
        lic = pl.licence_of(params)
        if (name, lic) in seen:
            continue
        seen.add((name, lic))
        cls = R.licence_class(lic)
        out.append({"kind": "plug-in", "name": name, "licence": lic, "class": cls, "ai": pl.ai})
        if use == "commercial" and cls != "commercial":
            res.err(path, f"{name}: licence {lic!r} is {cls}: not allowed with assets.use: commercial "
                          f"(set assets.use: personal for a personal video)")
        if pl.ai and not data["assets"].get("ai"):
            res.err(path, f"{name} uses AI-generated assets: set assets.ai: true (they are labelled in the credits)")
    for j, it in enumerate(data["assets"].get("items") or []):
        cls = R.licence_class(it.get("licence"))
        out.append({"kind": "asset", "name": it.get("name"), "licence": it.get("licence"), "class": cls,
                    "ai": bool(it.get("ai")), "source": it.get("source")})
        if use == "commercial" and cls != "commercial":
            res.err(("assets", "items", j), f"asset {it.get('name')!r}: licence {it.get('licence')!r} is {cls}: "
                                            f"not allowed with assets.use: commercial")
        if it.get("ai") and not data["assets"].get("ai"):
            res.err(("assets", "items", j), f"asset {it.get('name')!r} is AI-generated: set assets.ai: true")
    return out
