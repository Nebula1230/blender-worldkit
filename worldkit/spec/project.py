"""The compiled spec (video.resolved.json) as a worldkit.shot project: Blender builds a video from data alone.

    from worldkit.spec import project
    def build(quality, args):                                  # the render.py contract (compile writes this stub
        return project.build("video.resolved.json", quality, args)   # as video_scene.py next to job.json)

The project object has what worldkit.shot.run reads: FPS, SPANS, SHOTS, CONFIG and the hooks setup, after_shot,
after_camera, ground, water, detail, scatter, preset, atmosphere (never `camera`: the default camera stage
animates the keys the shot's camera chain returns). PIPELINE carries the spec's pipeline section (stage order /
skips; skipped stages run no steps).

Each shot runs its steps stage by stage, in spec order within a stage:
    setup        factory-empty scene, fps, plug-ins loaded, licence credits, kit configure, setup steps
    shot         world + shot steps (hero make/adopt among them), then the camera chain -> keys
    after_shot   ... then worldkit.shot's own sky stage (config.sky), the camera animation
    after_camera hero.finish (focus, tracks), light cards, framing checks
    ground, water, detail, scatter, preset, atmosphere
A step's parameters may hold "@id" / "@id.attr" (an earlier result: a dict key, list index or attribute) and the
built-ins "@scene", "@camera", "@hero" (the shot's first hero).
"""
import json
import os
import random
import time

from .. import registry as R
from .validate import ref_target

HOOK_STAGES = ("after_shot", "after_camera", "ground", "water", "detail", "scatter", "preset", "atmosphere")


class StepError(RuntimeError):
    pass


class StepCtx:
    """What a plug-in receives: the scene, the shot (span, fps, quality, cfg), earlier results, helpers."""

    def __init__(self, run, shot_ctx, step=None):
        self.run, self.shot, self.step = run, shot_ctx, step or {}
        self.keys = None

    # shot facts
    @property
    def scene(self):
        import bpy
        return bpy.context.scene

    @property
    def span(self):
        return tuple(self.shot.span)

    @property
    def fps(self):
        return self.shot.fps

    @property
    def quality(self):
        return self.shot.quality

    @property
    def cfg(self):
        return self.shot.cfg

    @property
    def seg(self):
        return self.shot.seg

    @property
    def results(self):
        return self.run.results

    @property
    def heroes(self):
        return self.run.heroes

    @property
    def spec(self):
        return self.run.project.SPEC

    @property
    def step_id(self):
        return self.step.get("id")

    def log(self, *a):
        self.shot.log(f"[{self.step.get('id', '-')}]", *a)

    def rng(self, seed=0):
        """random.Random(seed): plug-ins are deterministic (same spec, same scene)."""
        return random.Random(seed)

    def obj(self, v):
        """A Blender object from an object, a Hero, a {object | hero | root} result, or a name."""
        import bpy
        if v is None or isinstance(v, bpy.types.Object):
            return v
        if hasattr(v, "obj") and hasattr(v, "mark"):
            return v.obj
        if isinstance(v, dict):
            for k in ("object", "hero", "root"):
                if k in v:
                    return self.obj(v[k])
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], bpy.types.Object):
            return v[0]
        if isinstance(v, str):
            ob = bpy.data.objects.get(v)
            if ob is None:
                raise StepError(f"step {self.step.get('id')}: no object named {v!r}")
            return ob
        raise StepError(f"step {self.step.get('id')}: {v!r} is not an object")


class Run:
    """One shot build's state: results by step id, heroes by name."""

    def __init__(self, project):
        self.project = project
        self.results, self.heroes = {}, {}

    def deref(self, v, step):
        if R.is_runtime_ref(v):
            return self._one(v, step)
        if isinstance(v, str) and v.startswith("@@"):
            return v[1:]
        if isinstance(v, dict):
            return {k: self.deref(x, step) for k, x in v.items()}
        if isinstance(v, list):
            return [self.deref(x, step) for x in v]
        return v

    def _one(self, ref, step):
        import bpy
        body = ref[1:]
        tgt = ref_target(ref, self.results)
        if tgt is None:
            head = body.split(".")[0]
            if head == "scene":
                cur, rest = bpy.context.scene, body.split(".")[1:]
            elif head == "camera":
                cur, rest = bpy.context.scene.camera, body.split(".")[1:]
            elif head == "hero" and self.heroes:
                cur, rest = next(iter(self.heroes.values())), body.split(".")[1:]
            else:
                raise StepError(f"step {step.get('id')}: {ref} is not a result yet (results: {', '.join(self.results)})")
        else:
            cur, rest = self.results[tgt], [p for p in body[len(tgt):].split(".") if p]
        for part in rest:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, (list, tuple)) and part.isdigit():
                cur = cur[int(part)]
            elif hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                raise StepError(f"step {step.get('id')}: {ref}: no {part!r} in {type(cur).__name__}")
        return cur


class SpecProject:
    def __init__(self, data, base_dir=None):
        self.SPEC = data
        self.BASE = base_dir or os.getcwd()
        self.FPS = data["meta"]["fps"]
        self.PIPELINE = data.get("pipeline") or {}
        self._shots = {s["id"]: s for s in data["shots"]}
        self.SPANS = {s["id"]: tuple(s["span"]) for s in data["shots"]}
        self.CONFIG = {}
        for s in data["shots"]:
            cfg = dict(s.get("config") or {})
            if any(st["stage"] == "scatter" for st in s["steps"]):
                cfg.setdefault("scatter", True)                    # worldkit.shot calls the scatter hook only then
            self.CONFIG[s["id"]] = cfg
        self.SHOTS = {sid: self._shot_fn(sid) for sid in self.SPANS}
        self.run = None
        self._ctx = None
        for st in HOOK_STAGES:
            setattr(self, st, self._hook(st))

    # ---------------------------------------------------------------- stages
    def _skipped(self, stage):
        return stage in (self.PIPELINE.get("skip") or [])

    def _steps(self, seg, stage):
        return [st for st in self._shots[seg]["steps"] if st["stage"] == stage]

    def _run_step(self, ctx, st):
        pl = R.get(st["use"])
        sc = StepCtx(self.run, ctx, st)
        t0 = time.time()
        try:
            params = self.run.deref(st["params"], st)
            out = pl.fn(sc, **params)
        except Exception as e:
            at = R.fmt_path(st.get("at") or ())
            raise StepError(f"step {st['id']} ({st['use']}) at {at}: {type(e).__name__}: {e}") from e
        self.run.results[st["id"]] = out
        if st["use"].startswith("hero.") and st["id"].startswith("hero.") and "hero" not in self.run.results:
            self.run.results.setdefault("hero", out)
        ctx.log(f"step {st['id']} ({st['use']}) {time.time() - t0:.1f}s")
        return out

    def _stage(self, ctx, stage):
        if self._skipped(stage):
            ctx.log(f"stage {stage} skipped (pipeline)")
            return
        for st in self._steps(ctx.seg, stage):
            self._run_step(ctx, st)

    def _hook(self, stage):
        def hook(ctx, *a):
            self._stage(ctx, stage)
        hook.__name__ = stage
        return hook

    def setup(self, ctx):
        import bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ctx.scene.render.fps = self.FPS
        self._ctx = ctx
        self.run = Run(self)
        a = self.SPEC.get("assets") or {}
        os.environ.setdefault("WORLDKIT_ALLOW_LICENSES", ",".join(a.get("licences") or ["cc0"]))
        if a.get("ai"):
            os.environ.setdefault("WORLDKIT_ALLOW_AI", "1")
        if a.get("use") == "personal":
            os.environ.setdefault("WORLDKIT_ALLOW_NONCOMMERCIAL", "1")
        load(self.SPEC, self.BASE)
        self._credits(ctx)
        self._stage(ctx, "setup")

    def _credits(self, ctx):
        """Non-commercial and AI items of the spec, labelled in OUT/CREDITS.md (worldkit.assets credits)."""
        try:
            from worldkit import assets
        except Exception:
            return
        for it in self.SPEC.get("licences") or []:
            label = []
            if it.get("class") == "noncommercial":
                label.append("NON-COMMERCIAL (personal use only)")
            elif it.get("class") == "unknown":
                label.append("licence unknown")
            if it.get("ai"):
                label.append("AI-generated")
            if label:
                assets.credit(f"{' / '.join(label)}: {it.get('kind')} {it.get('name')} ({it.get('licence')})")

    def _shot_fn(self, seg):
        def build_shot():
            ctx = self._ctx
            self._stage(ctx, "shot")
            sc = StepCtx(self.run, ctx)
            for st in self._shots[seg]["camera"]:
                sc.step = st
                t0 = time.time()
                try:
                    sc.keys = R.get(st["use"]).fn(sc, **self.run.deref(st["params"], st))
                except Exception as e:
                    raise StepError(f"camera {st['use']} at {R.fmt_path(st.get('at') or ())}: {type(e).__name__}: {e}") from e
                ctx.log(f"camera {st['use']} -> {len(sc.keys)} keys {time.time() - t0:.1f}s")
            self.run.results["camera.keys"] = sc.keys
            return sc.keys
        return build_shot


def read(path):
    with open(path) as fh:
        return json.load(fh)


def load(spec, base):
    """Register the plug-ins a resolved spec uses: engine, its kits, its project files (relative to base)."""
    R.load_plugins(kits=list(spec.get("kits") or {}),
                   paths=[p if os.path.isabs(p) else os.path.join(base, p) for p in spec.get("plugins") or []])


def make(path):
    """The worldkit.shot project of a video.resolved.json."""
    path = os.path.abspath(path)
    return SpecProject(read(path), os.path.dirname(path))


def build(path, quality, args):
    """worldkit/render.py contract for a compiled spec: builds the shot named by --seg / --shot."""
    from worldkit import shot
    return shot.run(make(path), quality, list(args))
