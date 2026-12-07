#!/usr/bin/env python3
"""Preflight: is this video correctly configured before it spends GPU time? One command, a GO / NO-GO report.

    python3 scripts/preflight.py path/to/job.json [--spec reel.json] [--target laptop|gpu] [--build [SHOTS]]
                                 [--out PREFLIGHT.md] [--tests] [--hw L4|A100-80|profile.json] [--use personal|commercial]

Exit code 0 = GO (no FAIL), 1 = NO-GO. The report (PREFLIGHT.md + preflight.json, in the job's out folder or next to
--out) lists every check with PASS / WARN / FAIL / SKIP, the reason and the fix. Pure Python, no Blender, no numpy
(Blender runs only for --build and the target's Blender/GPU checks).

Checks, all through the engine's own schemas and validators (nothing re-invented):
  1 engine     --tests: the pytest suite passes (~90 s)
  2 job        job.json schema (shots, scenes, args, frames vs the scene's SPANS (read by AST, never imported) or the
               compiled video / reel.json segments, quality presets of worldkit/finish.py PRESETS, vram labels,
               gpu_tasks commands, results / bundle / after sections); the scripts/gpuplan.py plan on the target
               hardware (L4 profile by default): every shot must fit at least one render per card
  3 reel       reel.json: worldkit/spec/validate.py POST_KEYS and post-fragment schemas (overlay, sound, music via the
               registry), post/music.py's own layer schema (types, curves, time expressions, maqam / rhythms, sample
               sounds, reverb IR, beds), post/realism.py validate(), continuity sequences, shots <-> segments <-> job
               shots, voice lines (words per second per slot: WARN > 2.8, FAIL when a line cannot fit even at the
               voice's max speed), narrator preset, overlay assets and fonts
  4 video      video.yaml (when there is one): scripts/video.py check
  5 bundle     scripts/make_bundle.py's file list vs what the shots reference (scene modules and their imports,
               data files and folders named in their code, versioned caches like agents_v7.blend, gpu_tasks inputs,
               a chatterbox reference voice); licences of what ships (info.json / sidecars, worldkit/registry.py
               licence_class) vs the video's assets.use; licensed files -> the bundle must be private
  6 tools      Blender (4.5 LTS), a Cycles GPU device (gpu target), ffmpeg, the voice engine (Kokoro model files and
               voice, chatterbox, reference voice), the tool environments the job needs (gpu_tasks, realism ComfyUI +
               Wan models, foley MMAudio): a parked env (scripts/studio_files.sh) FAILS with the unpark command;
               disk for the frames (frames x resolution, passes) and for the bundle
  7 build      --build [A,B|all]: headless CPU build of the shots (scripts/blender_slot.sh on the laptop, directly on
               the GPU machine), then OUT/sceneqa.json (+ worldqa.json / peopleqa.json), the lookdev "not evaluable"
               materials, the class pass coverage ("other" share), the fingerprint (vs <job dir>/baseline/<shot>.json)
               and the build's VRAM estimate vs the card budget

Targets: laptop (default) checks what can be checked locally and plans for the GPU profile; gpu runs ON the GPU
machine: real hardware (unless --hw), Cycles device, tool envs, parked envs, real disk.
assets.use: --use, else reel.json "assets.use", else the compiled video.resolved.json, else "personal" when the job
sets WORLDKIT_ALLOW_NONCOMMERCIAL=1 (env or a gpu_task), else commercial.
"""
import argparse
import ast
import contextlib
import difflib
import glob
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")
POST = os.path.join(REPO, "post")
if REPO not in sys.path:
    sys.path.insert(0, REPO)
for _p in (SCRIPTS, POST):
    if _p not in sys.path:
        sys.path.append(_p)

import gpuplan  # noqa: E402

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
SECTIONS = ("engine", "job", "plan", "reel", "video", "bundle", "tools", "build")
WPS_WARN = 2.8                       # words per second of a voice slot above which a line sounds rushed
WPS_FAST = 3.5                       # the fastest Kokoro narration at speed 1.0 (pyramid bm_fable: 2.7-3.5 words/s):
                                     # a line FAILS only when even this rate at the max speed overflows its slot
BLENDER_SERIES = (4, 5)              # scripts/setup.sh pins Blender 4.5.17 LTS
JOB_KEYS = ("name", "type", "out", "quality", "preview_every", "look_every", "final_every", "jobs", "look_jobs",
            "parallel_shots", "vram_hints", "env", "shots", "after", "bundle", "results", "gpu_tasks", "about", "note",
            "source", "repository", "learned")                  # repository: the git URL codecheck's fix commands use
SHOT_KEYS = ("id", "scene", "args", "frames", "quality", "vram_gb", "weight", "jobs", "look_jobs", "preview_every",
             "look_every", "final_every", "note", "about", "build_min", "build_ram_gb", "noise_rung")
TASK_KEYS = ("id", "cmd", "vram_gb", "priority", "env", "after", "note", "about")
BUNDLE_KEYS = ("root", "prefix", "out", "files", "dirs", "map", "licensed", "private", "exclude")
RESULTS_KEYS = ("extra", "auto_pack")
MODES = ("preview", "final", "look")
WEIGHT_BANDS = {"light": (0, 5.5), "medium": (5, 8.5), "heavy": (7.5, 1e9)}   # vram_gb consistent with the label
DATA_EXT = (".blend", ".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tif", ".tiff", ".webp", ".glb", ".gltf", ".fbx",
            ".obj", ".bvh", ".npz", ".npy", ".wav", ".ogg", ".mp3", ".flac", ".json", ".csv", ".abc", ".vdb", ".usd",
            ".usdz", ".ply", ".stl", ".svg")
SKIP_PARTS = ("__pycache__", ".git", "node_modules")
# sceneqa kinds that waste a GPU run (pink textures, a camera inside a wall, people in the air or in the stone,
# a subject cut by the frame). Others are reported as warnings. WORLDKIT_PREFLIGHT_BLOCKERS=a,b overrides.
BLOCKERS = ("missing_image", "camera_inside", "floating", "sunk", "buried", "subject_cut")
# gpu_task script -> the tool environment it needs (scripts/*_setup.sh, scripts/gpu_cloud_setup.sh)
TASK_ENVS = {"gen3d.sh": ("gen3d", "bash scripts/gen3d_setup.sh"), "gen3d.py": ("gen3d", "bash scripts/gen3d_setup.sh"),
             "autorig.sh": ("unirig", "bash scripts/autorig_setup.sh"),
             "videomocap.sh": ("gvhmr", "bash scripts/videomocap_setup.sh"),
             "motiongen.sh": ("kimodo", "bash scripts/motiongen_setup.sh"),
             "face_capture.py": ("mediapipe", "bash scripts/characters_setup.sh"),
             "pose_capture.py": ("mediapipe", "bash scripts/characters_setup.sh"),
             "capture.py": ("mediapipe", "bash scripts/characters_setup.sh"),
             "foley.py": ("MMAudio", "bash scripts/gpu_cloud_setup.sh --with-mmaudio"),
             "realism.py": ("ComfyUI", "bash scripts/gpu_cloud_setup.sh --with-comfyui --with-wan")}
PRIVATE_HINTS = re.compile(r"(^|/)(external|mixamo)(/|$)|\.fbx$", re.I)


# ====================================================================== report
class Report:
    def __init__(self):
        self.rows = []

    def add(self, section, check, status, reason, fix=""):
        self.rows.append({"section": section, "check": check, "status": status, "reason": str(reason),
                          "fix": str(fix or "")})
        return status

    def of(self, section=None, status=None):
        return [r for r in self.rows if (section is None or r["section"] == section) and
                (status is None or r["status"] == status)]

    def status(self, check):
        """Status of the first row named `check` (tests)."""
        for r in self.rows:
            if r["check"] == check:
                return r["status"]
        return None

    def find(self, check):
        return [r for r in self.rows if r["check"] == check]

    @property
    def go(self):
        return not self.of(status=FAIL)

    def counts(self):
        return {s: len(self.of(status=s)) for s in (PASS, WARN, FAIL, SKIP)}

    def markdown(self, title, meta):
        c = self.counts()
        verdict = "GO" if self.go else "NO-GO"
        L = [f"# Preflight: {title} — **{verdict}**", ""]
        L += [f"- {k}: {v}" for k, v in meta.items()]
        L += [f"- checks: {c[PASS]} pass, {c[WARN]} warn, {c[FAIL]} fail, {c[SKIP]} skipped", ""]
        if not self.go:
            L += ["## Blockers", ""] + [f"- **{r['section']} / {r['check']}**: {r['reason']}" +
                                        (f" — fix: {r['fix']}" if r["fix"] else "") for r in self.of(status=FAIL)] + [""]
        for sec in SECTIONS:
            rows = self.of(sec)
            if not rows:
                continue
            L += [f"## {sec}", "", "| Check | Status | Reason | Fix |", "|---|---|---|---|"]
            for r in rows:
                cell = lambda s: s.replace("|", "\\|").replace("\n", " ")  # noqa: E731
                L.append(f"| {cell(r['check'])} | {r['status']} | {cell(r['reason'])} | {cell(r['fix'])} |")
            L.append("")
        return "\n".join(L)


# ====================================================================== small helpers
def run(cmd, timeout=None, env=None, cwd=None):
    """(exit code, stdout+stderr). Tests monkeypatch this to fake Blender, pytest, Pythons."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout} s"
    except OSError as e:
        return 126, str(e)


def which(name):
    return shutil.which(name)


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh), None
    except OSError as e:
        return None, f"cannot read {path}: {e.strerror}"
    except ValueError as e:
        return None, f"{os.path.basename(path)} is not valid JSON: {e}"


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_frames(s):
    m = re.match(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$", str(s))
    return (int(m.group(1)), int(m.group(2))) if m else None


def short(items, n=6):
    items = list(items)
    return ", ".join(map(str, items[:n])) + (f" (+{len(items) - n} more)" if len(items) > n else "")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CACHE = {}


def _mod(name):
    """Engine modules that need no Blender and no numpy, imported once."""
    if name not in _CACHE:
        if name == "make_bundle":
            _CACHE[name] = _load_module("make_bundle", os.path.join(SCRIPTS, "make_bundle.py"))
        else:
            import importlib
            _CACHE[name] = importlib.import_module(name)
    return _CACHE[name]


def _parse(path):
    try:
        with open(path) as fh:
            return ast.parse(fh.read(), path)
    except (OSError, SyntaxError, ValueError):
        return None


def _top_assign(tree, name):
    """The value node of the last top-level `name = ...` (also inside top-level if/try blocks)."""
    found = None
    for node in _top_statements(tree.body):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            found = node.value
    return found


def _top_statements(body):
    for node in body:
        yield node
        if isinstance(node, ast.If):
            yield from _top_statements(node.body)
            yield from _top_statements(node.orelse)
        elif isinstance(node, ast.Try):
            for b in (node.body, node.orelse, node.finalbody):
                yield from _top_statements(b)
            for h in node.handlers:
                yield from _top_statements(h.body)


def _literal(node):
    """ast.literal_eval, plus dict(a=..., b=...) calls."""
    if node is None:
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
        try:
            return {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        except ValueError:
            return None
    try:
        return ast.literal_eval(node)
    except ValueError:
        return None


def engine_constant(rel, name):
    """A literal constant of an engine module that imports bpy or numpy (read by AST, never imported)."""
    key = ("const", rel, name)
    if key not in _CACHE:
        tree = _parse(os.path.join(REPO, rel))
        _CACHE[key] = _literal(_top_assign(tree, name)) if tree else None
    return _CACHE[key]


def presets():
    return engine_constant("worldkit/finish.py", "PRESETS") or {}


def class_names():
    return tuple(engine_constant("worldkit/passes.py", "CLASSES") or ())


def sfx_generators():
    """Procedural sound names of post/sfxgen.py (it imports numpy: read by AST)."""
    key = ("sfxgen",)
    if key not in _CACHE:
        names = set()
        tree = _parse(os.path.join(POST, "sfxgen.py"))
        node = _top_assign(tree, "GENERATORS") if tree else None
        if node is not None:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Tuple) and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                                                      for e in sub.elts):
                    names |= {e.value for e in sub.elts}
        _CACHE[key] = names
    return _CACHE[key]


# ====================================================================== context
class Ctx:
    def __init__(self, job_path, spec_path=None, target="laptop", hw=None, use=None, out=None):
        self.job_path = os.path.abspath(job_path)
        self.base = os.path.dirname(self.job_path)
        self.target = target
        self.job, self.job_err = load_json(self.job_path)
        self.job = self.job if isinstance(self.job, dict) else ({} if self.job is None else None)
        self.out_root = os.environ.get("WORLDKIT_OUT_ROOT") or self.base
        j = self.job or {}
        out = j.get("out", os.path.join("out", str(j.get("name", "job")))) if isinstance(j.get("out", ""), str) \
            else os.path.join("out", "job")
        self.job_out = out if os.path.isabs(out) else os.path.join(self.out_root, out)
        self.spec_path = self._find_spec(spec_path)
        self.spec, self.spec_err = (load_json(self.spec_path) if self.spec_path else (None, None))
        if self.spec is not None and not isinstance(self.spec, dict):
            self.spec, self.spec_err = None, "reel.json: expected a JSON object"
        self.hw_arg = hw
        self.hw = None
        self.use_arg = use
        self.out_arg = out
        self.scene_info = {}                      # scene path -> ScanResult (bundle check)
        self.needs_envs = {}                      # env name -> (why, setup hint)

    def _find_spec(self, arg):
        if arg:
            return os.path.abspath(arg)
        for c in (os.path.join(self.base, "reel.json"), os.path.join(os.path.dirname(self.base), "reel.json")):
            if os.path.isfile(c):
                return c
        return None

    @property
    def shots(self):
        s = (self.job or {}).get("shots")
        return [x for x in s if isinstance(x, dict)] if isinstance(s, list) else []

    @property
    def shot_ids(self):
        return [str(s.get("id")) for s in self.shots if s.get("id") is not None]

    def resolve(self, path):
        """Like scripts/job.py: the manifest's folder first, then the repo root."""
        if os.path.isabs(path):
            return path
        for root in (self.base, REPO):
            p = os.path.join(root, path)
            if os.path.exists(p):
                return os.path.realpath(p)
        return os.path.join(self.base, path)

    def spec_rel(self, p):
        if p is None:
            return None
        p = os.path.expanduser(str(p))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(os.path.dirname(self.spec_path), p))

    def quality(self, shot, mode):
        q = (shot.get("quality") or {}) if isinstance(shot.get("quality"), dict) else {}
        mq = (self.job or {}).get("quality") or {}
        mq = mq if isinstance(mq, dict) else {}
        return q.get(mode) or mq.get(mode) or (mq.get("preview") if mode == "look" else None) or \
            ("gpu_preview" if mode in ("preview", "look") else "gpu_final")

    def machine(self):
        """The hardware the plan is made for: --hw, else (gpu target) this machine when it has NVIDIA GPUs, else L4."""
        if self.hw is None:
            if self.hw_arg:
                self.hw = gpuplan.load_profile(self.hw_arg)
            elif self.target == "gpu":
                hw = gpuplan.detect(self.out_root if os.path.isdir(self.out_root) else None)
                self.hw = hw if hw["gpus"] else dict(gpuplan.load_profile("L4"), source="profile L4 (no NVIDIA GPU here)")
            else:
                self.hw = gpuplan.load_profile("L4")
        return self.hw

    def env_flags(self):
        e = dict((self.job or {}).get("env") or {}) if isinstance((self.job or {}).get("env"), dict) else {}
        return {k: str(v) for k, v in e.items()}


def asset_use(ctx):
    """(use, where it comes from)."""
    if ctx.use_arg:
        return ctx.use_arg, "--use"
    a = (ctx.spec or {}).get("assets") if ctx.spec else None
    if isinstance(a, dict) and a.get("use"):
        return a["use"], "reel.json assets.use"
    for c in (os.path.join(ctx.base, "video.resolved.json"), os.path.join(os.path.dirname(ctx.base), "video.resolved.json")):
        d, _ = load_json(c) if os.path.isfile(c) else (None, None)
        if isinstance(d, dict) and isinstance(d.get("assets"), dict) and d["assets"].get("use"):
            return d["assets"]["use"], os.path.basename(c)
    if ctx.env_flags().get("WORLDKIT_ALLOW_NONCOMMERCIAL") == "1":
        return "personal", "job env WORLDKIT_ALLOW_NONCOMMERCIAL=1"
    for t in (ctx.job or {}).get("gpu_tasks") or []:
        if isinstance(t, dict) and str((t.get("env") or {}).get("WORLDKIT_ALLOW_NONCOMMERCIAL")) == "1":
            return "personal", f"gpu_task {t.get('id')} sets WORLDKIT_ALLOW_NONCOMMERCIAL=1"
    return "commercial", "default (no assets.use anywhere)"


# ====================================================================== 1. engine
def check_engine(ctx, rep, tests=False):
    if not tests:
        rep.add("engine", "pytest suite", SKIP, "not run (it takes ~90 s)", "add --tests")
        return
    t = time.time()
    rc, out = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(REPO, "tests")],
                  timeout=1800, cwd=REPO)
    tail = [ln for ln in out.strip().splitlines() if ln.strip()][-1:] or ["no output"]
    if rc == 0:
        rep.add("engine", "pytest suite", PASS, f"{tail[0]} ({time.time() - t:.0f} s)")
    elif "No module named pytest" in out:
        rep.add("engine", "pytest suite", FAIL, f"pytest is not installed for {sys.executable}",
                f"{sys.executable} -m pip install pytest")
    else:
        fails = [ln for ln in out.splitlines() if ln.startswith(("FAILED", "ERROR"))]
        rep.add("engine", "pytest suite", FAIL, f"{tail[0]}" + (f"; {short(fails, 4)}" if fails else ""),
                f"cd {REPO} && python3 -m pytest -q tests  (fix the engine before rendering)")


def check_code(ctx, rep):
    """The engine and the job's repository are git checkouts at their upstream (scripts/codecheck.py, read-only
    here: job.py pulls when it starts). A copied folder FAILS: its version cannot be known."""
    if os.environ.get("WORLDKIT_CODECHECK", "1") == "0":
        rep.add("engine", "code is current", SKIP, "WORLDKIT_CODECHECK=0")
        return
    try:
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        import codecheck
    except ImportError as e:                                  # pragma: no cover
        rep.add("engine", "code is current", SKIP, f"codecheck not importable ({e})")
        return
    _, res = codecheck.check_all([REPO, ctx.base], pull=False, log=lambda m: None)
    for r in res:
        st = {"PASS": PASS, "WARN": WARN, "FAIL": FAIL}[r["status"]]
        rep.add("engine", f"code is current: {os.path.basename(r['path'])}", st,
                f"{r['head'] or '-'} on {r['branch'] or '-'}" + (f": {r['why']}" if r["why"] else ""),
                " && ".join(r["fix"]) if r["fix"] else "")


# ====================================================================== 2. job.json
def scan_spans(scene_path, key_names=("SPANS",), _depth=0, _seen=None):
    """({seg: (t0, t1)}, fps) from the scene file's SPANS by AST (following `SPANS = MOD.SPANS` /
    `from MOD import SPANS` into the scene's folder), or (None, None)."""
    _seen = _seen or set()
    if _depth > 4 or scene_path in _seen:
        return None, None
    _seen.add(scene_path)
    tree = _parse(scene_path)
    if tree is None:
        return None, None
    fps = _literal(_top_assign(tree, "FPS"))
    node = _top_assign(tree, "SPANS")
    spans = None
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                aliases[a.asname or a.name] = a.name
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                aliases[a.asname or a.name] = (n.module, a.name)
    folder = os.path.dirname(scene_path)
    if node is not None:
        spans = _literal(node)
        if spans is None and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            mod = aliases.get(node.value.id)
            if isinstance(mod, str):
                p = os.path.join(folder, mod.replace(".", os.sep) + ".py")
                if os.path.isfile(p):
                    spans, f2 = scan_spans(p, key_names, _depth + 1, _seen)
                    fps = fps or f2
    elif isinstance(aliases.get("SPANS"), tuple):
        mod = aliases["SPANS"][0]
        p = os.path.join(folder, mod.replace(".", os.sep) + ".py")
        if os.path.isfile(p):
            spans, f2 = scan_spans(p, key_names, _depth + 1, _seen)
            fps = fps or f2
    if not isinstance(spans, dict):
        return None, fps if _num(fps) else None
    ok = {}
    for k, v in spans.items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) for x in v):
            ok[str(k)] = (float(v[0]), float(v[1]))
    return (ok or None), (fps if _num(fps) else None)


def seg_key(shot):
    args = [str(a) for a in (shot.get("args") or [])] if isinstance(shot.get("args"), list) else []
    if "--seg" in args and args.index("--seg") + 1 < len(args):
        return args[args.index("--seg") + 1]
    return str(shot.get("id"))


def span_frames(t0, t1, fps):
    """The frames a span renders (render.py / story: round(t * fps), end exclusive)."""
    return int(round(t0 * fps)), int(round(t1 * fps)) - 1


def _resolved_frames(ctx):
    """{shot id: (f0, f1)} from a compiled video.resolved.json next to the job (video.py compile)."""
    for c in (os.path.join(ctx.base, "video.resolved.json"), os.path.join(os.path.dirname(ctx.base), "video.resolved.json")):
        d, _ = load_json(c) if os.path.isfile(c) else (None, None)
        if isinstance(d, dict) and isinstance(d.get("shots"), list):
            out = {}
            for s in d["shots"]:
                f = s.get("frames") if isinstance(s, dict) else None
                if isinstance(f, list) and len(f) == 2:
                    out[str(s.get("id"))] = (int(f[0]), int(f[1]))
            return out, os.path.basename(c)
    return {}, None


def check_job(ctx, rep):
    S = "job"
    if ctx.job is None or ctx.job_err:
        rep.add(S, "manifest", FAIL, ctx.job_err or "job.json: expected a JSON object", "fix the JSON")
        return
    j = ctx.job
    rep.add(S, "manifest", PASS, f"{ctx.job_path} ({j.get('name', '?')}: {j.get('type', 'video')})")
    unknown = [k for k in j if k not in JOB_KEYS]
    if unknown:
        rep.add(S, "manifest keys", WARN, f"keys scripts/job.py does not read: {short(unknown)}" +
                "".join(f" ({k}: did you mean {difflib.get_close_matches(k, JOB_KEYS, 1)[0]!r}?)"
                        for k in unknown if difflib.get_close_matches(k, JOB_KEYS, 1)),
                "rename or remove them")
    shots = j.get("shots")
    if not isinstance(shots, list) or not shots:
        rep.add(S, "shots", FAIL, "\"shots\" must be a non-empty list", "add the shots: [{id, scene, frames, args}]")
        return
    P = presets()
    # quality presets (manifest + per shot)
    bad_q = []
    mq = j.get("quality", {})
    if not isinstance(mq, dict):
        bad_q.append("quality: expected {\"preview\": ..., \"final\": ...}")
        mq = {}
    for mode, q in mq.items():
        if mode not in MODES:
            bad_q.append(f"quality.{mode}: unknown mode (preview, final, look)")
        elif q not in P:
            bad_q.append(f"quality.{mode} = {q!r}")
    ids, seen = [], set()
    for i, s in enumerate(shots):
        if not isinstance(s, dict):
            rep.add(S, f"shot #{i + 1}", FAIL, "a shot must be an object", "{\"id\", \"scene\", \"frames\", \"args\"}")
            continue
        sid = s.get("id")
        name = f"shot {sid}" if sid is not None else f"shot #{i + 1}"
        probs, warns = [], []
        if sid is None or str(sid) == "":
            probs.append("no id")
        elif str(sid) in seen:
            probs.append(f"duplicate id {sid!r}")
            name = f"shot {sid} (#{i + 1})"
        else:
            seen.add(str(sid))
            ids.append(str(sid))
        extra = [k for k in s if k not in SHOT_KEYS]
        if extra:
            warns.append(f"unknown keys {short(extra)}")
        sc = s.get("scene")
        if not isinstance(sc, str) or not sc:
            probs.append("no scene")
        else:
            p = ctx.resolve(sc)
            if not os.path.isfile(p):
                probs.append(f"scene {sc} not found (looked in {ctx.base} and {REPO})")
            else:
                tree = _parse(p)
                if tree is None:
                    probs.append(f"scene {sc} does not parse as Python")
                elif not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
                    probs.append(f"scene {sc} defines no build(quality, args) (worldkit/render.py calls it)")
        if "args" in s and (not isinstance(s["args"], list) or
                            not all(isinstance(a, (str, int, float)) and not isinstance(a, bool) for a in s["args"])):
            probs.append("args must be a list of strings / numbers")
        if "frames" in s:
            fr = parse_frames(s["frames"])
            if fr is None:
                probs.append(f"frames {s['frames']!r}: expected \"A-B\"")
            elif fr[0] > fr[1] or fr[0] < 0:
                probs.append(f"frames {s['frames']!r}: start after end or negative")
        else:
            warns.append("no frames: the scene's own range renders")
        q = s.get("quality")
        if q is not None:
            if not isinstance(q, dict):
                probs.append("quality must be {\"final\": preset, ...}")
            else:
                for mode, qq in q.items():
                    if mode not in MODES:
                        probs.append(f"quality.{mode}: unknown mode")
                    elif qq not in P:
                        bad_q.append(f"shot {sid} quality.{mode} = {qq!r}")
        v = s.get("vram_gb")
        w = s.get("weight")
        if v is not None:
            if not _num(v) or v <= 0:
                probs.append(f"vram_gb {v!r}: a positive number of GB per render")
            elif v > 80:
                probs.append(f"vram_gb {v} is more than any card (80 GB)")
            elif v < 0.5:
                warns.append(f"vram_gb {v} is below what Cycles alone takes (~1 GB)")
        if w is not None:
            if str(w).lower() not in gpuplan.WEIGHTS_GB:
                probs.append(f"weight {w!r}: heavy, medium or light")
            elif _num(v):
                lo, hi = WEIGHT_BANDS[str(w).lower()]
                if not lo <= v <= hi:
                    warns.append(f"vram_gb {v} does not match weight {w!r} "
                                 f"({gpuplan.WEIGHTS_GB[str(w).lower()]} GB): one of the two is stale")
        if v is None and w is None:
            warns.append("no vram_gb / weight: the plan uses the card's default count until the first build")
        for k in ("preview_every", "look_every", "final_every"):
            if k in s and (not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1):
                probs.append(f"{k} must be a positive integer")
        for k in ("jobs", "look_jobs"):
            if k in s and not (s[k] == "auto" or (isinstance(s[k], int) and not isinstance(s[k], bool) and s[k] >= 1)):
                probs.append(f"{k} must be \"auto\" or a positive integer")
        if probs:
            rep.add(S, name, FAIL, "; ".join(probs + warns), "fix the shot in job.json")
        elif warns:
            rep.add(S, name, WARN, "; ".join(warns), "")
        else:
            rep.add(S, name, PASS, f"{sc}, frames {s.get('frames')}, final {ctx.quality(s, 'final')}, "
                    f"{('%g GB' % v) if _num(v) else w}")
    if bad_q:
        rep.add(S, "quality presets", FAIL, f"not in worldkit/finish.py PRESETS: {short(bad_q)}",
                f"use one of {', '.join(P)}")
    else:
        used = sorted({ctx.quality(s, m) for s in ctx.shots for m in ("preview", "final")})
        rep.add(S, "quality presets", PASS, f"{', '.join(used)} exist in worldkit/finish.py")
    for k in ("preview_every", "look_every", "final_every"):
        if k in j and (not isinstance(j[k], int) or isinstance(j[k], bool) or j[k] < 1):
            rep.add(S, k, FAIL, f"{k} = {j[k]!r}: a positive integer", "")
    for k in ("jobs", "parallel_shots", "look_jobs"):
        if k in j and not (j[k] == "auto" or (isinstance(j[k], int) and not isinstance(j[k], bool) and j[k] >= 1)):
            rep.add(S, k, FAIL, f"{k} = {j[k]!r}: \"auto\" or a positive integer", "")
    env = j.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(v, (str, int, float, bool)) for v in env.values()):
        rep.add(S, "env", FAIL, "env must be {NAME: scalar}", "")
    vh = j.get("vram_hints", {})
    if not isinstance(vh, dict):
        rep.add(S, "vram_hints", FAIL, "vram_hints must be {textures|geometry|volumes|film: advice}", "")
    elif any(k not in ("textures", "geometry", "volumes", "film") for k in vh):
        rep.add(S, "vram_hints", WARN, f"keys gpuplan never reads: {short(k for k in vh if k not in ('textures', 'geometry', 'volumes', 'film'))}",
                "textures, geometry, volumes or film")
    check_frames(ctx, rep)
    check_after(ctx, rep)
    check_tasks(ctx, rep)
    check_results(ctx, rep)
    check_bundle_section(ctx, rep)


def check_frames(ctx, rep):
    """Each shot's frames vs the timing source: the scene's SPANS, else video.resolved.json, else reel.json."""
    S = "job"
    resolved, rname = _resolved_frames(ctx)
    segs = {}
    sfps = (ctx.spec or {}).get("fps", 30) if ctx.spec else 30
    if ctx.spec and isinstance(ctx.spec.get("segments"), list):
        for g in ctx.spec["segments"]:
            if isinstance(g, dict) and isinstance(g.get("span"), list) and len(g["span"]) == 2 and \
                    all(_num(x) for x in g["span"]):
                segs[str(g.get("seg"))] = tuple(float(x) for x in g["span"])
    rows_ok, rows_bad, rows_warn, none = [], [], [], []
    span_vs_spec = []
    for s in ctx.shots:
        fr = parse_frames(s.get("frames", ""))
        if fr is None:
            continue
        sid, key = str(s.get("id")), seg_key(s)
        p = ctx.resolve(s["scene"]) if isinstance(s.get("scene"), str) else None
        spans, fps = scan_spans(p) if p and os.path.isfile(p) else (None, None)
        fps = fps or sfps
        if spans and key in spans:
            want, src = span_frames(*spans[key], fps), f"SPANS[{key!r}] in {os.path.basename(p)}"
            if key in segs and (abs(segs[key][0] - spans[key][0]) > 1e-6 or abs(segs[key][1] - spans[key][1]) > 1e-6):
                span_vs_spec.append(f"{key}: scene {spans[key]} vs reel.json {segs[key]}")
        elif sid in resolved:
            want, src = resolved[sid], rname
        elif key in segs:
            want, src = span_frames(*segs[key], sfps), f"reel.json segment {key}"
        else:
            none.append(sid)
            continue
        d = max(abs(fr[0] - want[0]), abs(fr[1] - want[1]))
        line = f"{sid} {fr[0]}-{fr[1]} vs {want[0]}-{want[1]} ({src})"
        (rows_ok if d == 0 else rows_warn if d <= 2 else rows_bad).append(line)
    if rows_bad:
        rep.add(S, "frames vs timing", FAIL, "frame ranges do not match the shot timing: " + short(rows_bad, 4),
                "set each shot's frames to round(t0 * fps) - round(t1 * fps) - 1 of its span")
    elif rows_warn:
        rep.add(S, "frames vs timing", WARN, "off by 1-2 frames: " + short(rows_warn, 4), "align the frames with the spans")
    elif rows_ok:
        rep.add(S, "frames vs timing", PASS, f"{len(rows_ok)} shot(s) match their spans"
                + (f"; no timing source for {short(none)}" if none else ""))
    else:
        rep.add(S, "frames vs timing", SKIP, "no SPANS, compiled video or reel.json segments to compare with", "")
    if span_vs_spec:
        rep.add(S, "SPANS vs reel.json", WARN, "the scene's spans differ from the post segments: " + short(span_vs_spec, 4),
                "keep story SPANS and reel.json segments identical (the edit cuts at the spec's times)")


def check_after(ctx, rep):
    a = ctx.job.get("after")
    if a is None:
        return
    if not isinstance(a, str):
        rep.add("job", "after", FAIL, "after must be a shell command string", "")
        return
    names = {f[1] for f in __import__("string").Formatter().parse(a) if f[1] is not None}
    bad = sorted(n for n in names if n.split(".")[0].split("[")[0] not in ("out", "repo"))
    if bad:
        rep.add("job", "after", FAIL, f"placeholders job.py does not fill: {short('{' + b + '}' for b in bad)} "
                "(KeyError at the end of the final run)", "only {out} and {repo}; double other braces {{ }}")
    else:
        rep.add("job", "after", PASS, a[:120])


def _task_substitutes():
    """Does scripts/job.py fill {repo} / {out} in gpu_tasks commands? (read from its GpuTasks source, so the check
    follows the engine when it learns it)."""
    path = os.path.join(SCRIPTS, "job.py")
    tree = _parse(path)
    if tree is None:
        return False
    src = open(path).read()
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name == "GpuTasks":
            seg = ast.get_source_segment(src, n) or ""
            return bool(re.search(r"repo\s*=\s*REPO|[\"']\{repo\}[\"']", seg))
    return False


def task_tokens(cmd):
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def check_tasks(ctx, rep):
    S = "job"
    tasks = ctx.job.get("gpu_tasks")
    qd = os.path.join(ctx.base, "queue.d")
    items = []
    if tasks is not None:
        if not isinstance(tasks, list):
            rep.add(S, "gpu_tasks", FAIL, "gpu_tasks must be a list of {id, cmd, vram_gb, priority, env, after}", "")
            return
        items += [(t, "manifest") for t in tasks]
    if os.path.isdir(qd):
        for f in sorted(os.listdir(qd)):
            p = os.path.join(qd, f)
            if f.endswith(".json"):
                d, err = load_json(p)
                items.append((d if isinstance(d, dict) else {"_err": err or "not an object", "id": f}, f"queue.d/{f}"))
            elif f.endswith(".sh"):
                items.append(({"id": os.path.splitext(f)[0], "cmd": "bash " + shlex.quote(p)}, f"queue.d/{f}"))
    if not items:
        return
    subst = _task_substitutes()
    ids = [str(t.get("id") or f"task{i + 1}") for i, (t, _) in enumerate(items) if isinstance(t, dict)]
    for i, (t, src) in enumerate(items):
        if not isinstance(t, dict):
            rep.add(S, f"gpu_task #{i + 1}", FAIL, f"{src}: a task must be an object", "")
            continue
        tid = str(t.get("id") or f"task{i + 1}")
        name = f"gpu_task {tid}"
        probs, warns = [], []
        if t.get("_err"):
            rep.add(S, name, FAIL, f"{src}: {t['_err']}", "fix the JSON")
            continue
        extra = [k for k in t if k not in TASK_KEYS]
        if extra:
            warns.append(f"unknown keys {short(extra)}")
        if ids.count(tid) > 1:
            probs.append(f"duplicate id {tid!r}")
        cmd = t.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            probs.append("no cmd")
            cmd = ""
        if "vram_gb" in t and (not _num(t["vram_gb"]) or t["vram_gb"] <= 0):
            probs.append(f"vram_gb {t['vram_gb']!r}: a positive number")
        if "priority" in t and not _num(t["priority"]):
            probs.append("priority must be a number")
        if "env" in t and not isinstance(t["env"], dict):
            probs.append("env must be {NAME: value}")
        after = [t["after"]] if isinstance(t.get("after"), str) else (t.get("after") or [])
        for a in after:
            if str(a) not in ids:
                probs.append(f"after {a!r}: no such task")
        if re.search(r"\{(repo|out)\}", cmd) and not subst:
            probs.append("cmd uses {repo}/{out} but scripts/job.py runs gpu_tasks commands as written (the shell "
                         "gets a literal '{repo}')")
        real = cmd.replace("{repo}", REPO).replace("{out}", os.path.join(ctx.job_out, "final"))
        toks = task_tokens(real)
        scripts = [x for x in toks if x.endswith((".sh", ".py")) and not x.startswith("-")]
        if not scripts and toks:
            warns.append("no script in cmd (a command on PATH?)")
        for x in scripts:
            p = x if os.path.isabs(x) else os.path.join(ctx.base, x)
            if not os.path.isfile(p):
                probs.append(f"script {x} not found (tasks run in {ctx.base})")
            env = TASK_ENVS.get(os.path.basename(x))
            if env:
                ctx.needs_envs.setdefault(env[0], (f"gpu_task {tid}", env[1]))
        if probs:
            rep.add(S, name, FAIL, f"{src}: " + "; ".join(probs + warns), "fix the task (job.py GpuTasks)")
        else:
            rep.add(S, name, WARN if warns else PASS, f"{src}: {cmd[:100]}" + (f"; {'; '.join(warns)}" if warns else ""))


def check_results(ctx, rep):
    r = ctx.job.get("results")
    if r is None:
        return
    if not isinstance(r, dict):
        rep.add("job", "results", FAIL, "results must be {\"extra\": [folders], \"auto_pack\": true}", "")
        return
    probs, notes = [], []
    unknown = [k for k in r if k not in RESULTS_KEYS]
    if "extra" in r and (not isinstance(r["extra"], list) or not all(isinstance(x, str) for x in r["extra"])):
        probs.append("extra must be a list of folders (relative to job.json)")
    if "auto_pack" in r and not isinstance(r["auto_pack"], bool):
        probs.append("auto_pack must be true or false")
    for x in r.get("extra") or [] if isinstance(r.get("extra"), list) else []:
        if isinstance(x, str) and not os.path.exists(os.path.join(ctx.base, x)):
            notes.append(f"{x} does not exist yet (made by the run)")
    if probs:
        rep.add("job", "results", FAIL, "; ".join(probs), "see scripts/results.py")
    else:
        rep.add("job", "results", WARN if unknown else PASS,
                (f"unknown keys {short(unknown)}; " if unknown else "") +
                f"extra {r.get('extra', [])}, auto_pack {bool(r.get('auto_pack'))}" + (f"; {'; '.join(notes)}" if notes else ""))


def check_bundle_section(ctx, rep):
    b = ctx.job.get("bundle")
    if b is None:
        rep.add("job", "bundle section", WARN if ctx.target == "laptop" else SKIP,
                "no \"bundle\" section: scripts/make_bundle.py cannot pack this video",
                "add bundle {root, prefix, out, files, dirs} (see scripts/make_bundle.py)")
        return
    if not isinstance(b, dict):
        rep.add("job", "bundle section", FAIL, "bundle must be an object", "")
        return
    probs, warns = [], []
    for k in b:
        if k not in BUNDLE_KEYS:
            sug = difflib.get_close_matches(k, BUNDLE_KEYS, 1)
            warns.append(f"unknown key {k!r}" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
    if not isinstance(b.get("out"), str):
        probs.append("out: the tarball path (relative to root) is required")
    for k in ("files", "dirs", "exclude", "private"):
        if k in b and (not isinstance(b[k], list) or not all(isinstance(x, str) for x in b[k])):
            probs.append(f"{k} must be a list of strings")
    for k in ("map", "licensed"):
        if k in b and not isinstance(b[k], dict):
            probs.append(f"{k} must be an object")
    if isinstance(b.get("licensed"), dict):
        for d, allowed in b["licensed"].items():
            if not isinstance(allowed, list):
                probs.append(f"licensed.{d}: a list of allowed licences")
    root = os.path.normpath(os.path.join(ctx.base, str(b.get("root", "."))))
    if not os.path.isdir(root):
        probs.append(f"root {b.get('root')!r} -> {root} does not exist")
    if probs:
        rep.add("job", "bundle section", FAIL, "; ".join(probs + warns), "see scripts/make_bundle.py")
        return
    if ctx.target == "gpu":
        rep.add("job", "bundle section", PASS if not warns else WARN, "valid" + (f"; {'; '.join(warns)}" if warns else ""))
        return
    miss_files = [p for p in b.get("files", []) if not glob.glob(os.path.join(root, p))]
    miss_dirs = [d for d in b.get("dirs", []) if not os.path.isdir(os.path.join(root, d))]
    miss_map = [p for p in (b.get("map") or {}) if not glob.glob(os.path.join(root, p))]
    miss_lic = [d for d in (b.get("licensed") or {}) if not os.path.isdir(os.path.join(root, d))]
    miss_priv = [p.partition("->")[0].strip() for p in b.get("private", [])
                 if not glob.glob(os.path.join(root, p.partition("->")[0].strip()))]
    if miss_files or miss_dirs:
        rep.add("job", "bundle section", FAIL, "; ".join(
            ([f"files with no match: {short(miss_files)}"] if miss_files else []) +
            ([f"dirs missing: {short(miss_dirs)}"] if miss_dirs else []) + warns),
            f"paths are relative to the bundle root {root}")
    elif miss_map or miss_lic or miss_priv or warns:
        rep.add("job", "bundle section", WARN, "; ".join(
            ([f"map sources with no match: {short(miss_map)}"] if miss_map else []) +
            ([f"licensed folders missing: {short(miss_lic)}"] if miss_lic else []) +
            ([f"private sources with no match: {short(miss_priv)}"] if miss_priv else []) + warns), "")
    else:
        rep.add("job", "bundle section", PASS, f"root {root}, {len(b.get('files', []))} file patterns, "
                f"{len(b.get('dirs', []))} folders, {len(b.get('map') or {})} maps, {len(b.get('private', []))} private")


# ---------------------------------------------------------------------- plan
def check_plan(ctx, rep):
    S = "plan"
    if not ctx.shots:
        return
    hw = ctx.machine()
    m = dict(ctx.job)
    m["shots"] = [s for s in ctx.shots if s.get("id") is not None]
    dirs = {str(s["id"]): os.path.join(ctx.job_out, "final", str(s["id"])) for s in m["shots"]}
    m["shots"] = [dict(s, id=str(s["id"])) for s in m["shots"]]
    ej = {s["id"]: s.get("jobs", m.get("jobs")) for s in m["shots"] if str(s.get("jobs", m.get("jobs", "auto"))).isdigit()}
    try:
        p = gpuplan.plan(m, dirs, "final", hw, ej, m.get("parallel_shots") if str(m.get("parallel_shots", "")).isdigit()
                         else None)
    except Exception as e:                                       # noqa: BLE001
        rep.add(S, "gpu plan", FAIL, f"scripts/gpuplan.py plan failed: {type(e).__name__}: {e}", "fix job.json")
        return
    rep.add(S, "machine", PASS if hw["gpus"] else WARN, gpuplan.hw_line(hw),
            "" if hw["gpus"] else "no NVIDIA GPU: give --hw L4 (or the cloud card) to plan for it")
    if not hw["gpus"]:
        return
    budget = max(gpuplan.budget_mb(g) for g in hw["gpus"])
    for r in p["shots"]:
        need = r["need_mb"]
        if need is None:
            rep.add(S, f"shot {r['id']}", WARN, "memory unknown (no label, no build): planned after its build",
                    "add vram_gb to the shot or run --build")
        elif all(not f for f in r["fits"].values()):
            rep.add(S, f"shot {r['id']}", FAIL, f"needs ~{need / 1024:.1f} GB per render ({r['source']}), more than "
                    f"the {budget / 1024:.1f} GB budget of a {hw['gpus'][0]['name']}: out of memory even alone",
                    (ctx.job.get("vram_hints") or {}).get("textures") or "lower the texture resolution, decimate, "
                    "or a bigger card (--hw A100-40)")
        else:
            rep.add(S, f"shot {r['id']}", PASS, f"~{need / 1024:.1f} GB/render ({r['source']}): {r['renders']} "
                    f"render(s), {r['why']}")
    rep.add(S, "parallel shots", PASS, f"{p['lanes']} ({p['lanes_why']})")
    for w in p["warnings"]:
        if "needs ~" in w and "budget" in w:
            continue                                             # already a FAIL row per shot
        rep.add(S, "plan warning", WARN, w, "")
    for t in ctx.job.get("gpu_tasks") or []:
        if isinstance(t, dict) and _num(t.get("vram_gb")) and t["vram_gb"] * 1024 > budget:
            rep.add(S, f"gpu_task {t.get('id')}", FAIL, f"needs {t['vram_gb']:g} GB, more than the "
                    f"{budget / 1024:.1f} GB budget of a card: it never starts", "a bigger card or a smaller model")
        elif isinstance(t, dict) and _num(t.get("vram_gb")):
            rep.add(S, f"gpu_task {t.get('id')}", PASS, f"{t['vram_gb']:g} GB fits the {budget / 1024:.1f} GB budget")


# ====================================================================== 3. reel.json
class _Doc:
    def __init__(self, name):
        self.name = name

    def where(self, path):
        return self.name


def shot_clock(spec):
    """(starts {shot id: s}, durs, total) like post/reelcut.py timeline."""
    t, starts, durs = 0.0, {}, {}
    for s in spec.get("shots") or []:
        if isinstance(s, dict) and s.get("id") is not None and _num(s.get("dur")):
            starts[str(s["id"])] = round(t, 3)
            durs[str(s["id"])] = float(s["dur"])
            t += float(s["dur"])
    return starts, durs, round(t, 3)


def voice_config(spec):
    """The merged voice settings post/reelcut.py uses (VOICE defaults <- narrator <- voice)."""
    rc = _mod("reelcut")
    v = {}
    for k in ("narrator", "voice"):
        if isinstance(spec.get(k), dict):
            v.update(spec[k])
    return rc.merged(rc.VOICE, v)


def voice_slots(spec):
    """[(shot id, text, start, end, line options)] in reelcut's order: each line's slot ends `gap` s before the next."""
    starts, durs, total = shot_clock(spec)
    V = voice_config(spec)
    gap = V.get("gap", 0.12)
    lines = []
    for s in spec.get("shots") or []:
        v = s.get("voice") if isinstance(s, dict) else None
        if isinstance(v, list) and len(v) >= 2 and _num(v[0]) and isinstance(v[1], str) and str(s.get("id")) in starts:
            lines.append([round(starts[str(s["id"])] + v[0], 3), v[1], str(s["id"]), v[2] if len(v) > 2 and
                          isinstance(v[2], dict) else {}])
    lines.sort(key=lambda x: x[0])
    out = []
    for i, (st, text, sid, o) in enumerate(lines):
        end = round(lines[i + 1][0] - gap, 3) if i + 1 < len(lines) else total
        out.append((sid, text, st, end, o))
    return out


def words(text):
    return len(re.findall(r"[A-Za-z0-9\u00C0-\u024F]+(?:['’][A-Za-z]+)?", text))


def line_estimate(text, speed, V, o):
    """Shortest plausible seconds for a line at `speed` (WPS_FAST words/s at 1.0, plus the explicit "..." pauses)."""
    n = words(text)
    ep = o.get("ellipsis_pause", V.get("ellipsis_pause")) or 0
    pauses = len(re.findall(r"\.\.\.|…", text.strip().rstrip(".…"))) * float(ep)
    return n / (WPS_FAST * max(0.1, speed)) + pauses


def last_voice_run(ctx):
    """{line text: seconds} from an earlier `reelcut.py voice` (OUT/timeline.json + OUT/voice_lines.json)."""
    out = os.environ.get("REEL_OUT") or ctx.spec_rel(ctx.spec.get("out_dir", "out_reel"))
    tl, _ = load_json(os.path.join(out, "timeline.json"))
    vl, _ = load_json(os.path.join(out, "voice_lines.json"))
    if not (isinstance(tl, dict) and isinstance(tl.get("voice"), list) and isinstance(vl, list)) or \
            len(tl["voice"]) != len(vl):
        return {}
    return {v[2]: float(x[1]) for v, x in zip(tl["voice"], vl) if isinstance(v, list) and len(v) > 2 and
            isinstance(x, list) and len(x) > 1 and _num(x[1])}


def check_voice_lines(ctx, rep):
    S = "reel"
    V = voice_config(ctx.spec)
    sp = V.get("speed")
    if not (isinstance(sp, list) and len(sp) == 3 and all(_num(x) for x in sp) and sp[0] <= sp[1] and sp[2] > 0):
        rep.add(S, "voice speed", FAIL, f"voice.speed {sp!r}: [start, max, step] with start <= max",
                "e.g. [1.0, 1.2, 0.04]")
        return
    s1 = sp[1]
    slots = voice_slots(ctx.spec)
    if not slots:
        rep.add(S, "voice lines", SKIP, "no voice lines", "")
        return
    measured = last_voice_run(ctx)
    for sid, text, st, end, o in slots:
        slot = end - st
        n = words(text)
        if slot <= 0:
            rep.add(S, f"voice {sid}", FAIL, f"slot {st:.2f}-{end:.2f} s is empty (the next line starts first)",
                    "move the voice offsets or the shot durations")
            continue
        wps = n / slot
        top = max(s1, o.get("speed", 0) if _num(o.get("speed")) else 0)
        est = line_estimate(text, top, V, o)
        msg = f"{n} words in {slot:.2f} s = {wps:.2f} words/s; >= {est:.1f} s at max speed {top:g}" + \
            (f" (last voice run: {measured[text]:.2f} s)" if text in measured else "")
        if est > slot:
            rep.add(S, f"voice {sid}", FAIL, msg + ": does not fit even at max speed",
                    "shorten the line, lengthen the shot, or raise voice.speed's max")
        elif wps > WPS_WARN:
            rep.add(S, f"voice {sid}", WARN, msg + f" (> {WPS_WARN}: rushed)", "trim a few words or give it more time")
        else:
            rep.add(S, f"voice {sid}", PASS, msg)


def check_reel(ctx, rep):
    S = "reel"
    if not ctx.spec_path:
        rep.add(S, "reel.json", SKIP if ctx.target == "gpu" else WARN, "no reel spec (--spec, or reel.json next to the "
                "job or in its parent folder)", "give --spec path/to/reel.json")
        return
    if ctx.spec is None:
        rep.add(S, "reel.json", FAIL, ctx.spec_err or f"{ctx.spec_path} not found", "fix the JSON")
        return
    d = ctx.spec
    v = _mod("worldkit.spec.validate")
    allowed = tuple(v.POST_KEYS) + ("about", "assets", "note")
    missing = [k for k in ("shots", "segments") if not isinstance(d.get(k), list) or not d.get(k)]
    if missing:
        rep.add(S, "reel.json", FAIL, f"{ctx.spec_path}: missing {', '.join(missing)} (post/reelspec.py needs them)",
                "add shots [{id, seg, dur, voice}] and segments [{seg, span}]")
        return
    unknown = [k for k in d if k not in allowed]
    rep.add(S, "reel.json", WARN if unknown else PASS, f"{ctx.spec_path}" + (
        f"; sections the post kit does not read: {short(unknown)}" +
        "".join(f" ({k}: did you mean {difflib.get_close_matches(k, allowed, 1)[0]!r}?)"
                for k in unknown if difflib.get_close_matches(k, allowed, 1)) if unknown else ""),
        "rename or remove them" if unknown else "")
    check_post_fragments(ctx, rep)
    check_shots_segments(ctx, rep)
    check_voice_lines(ctx, rep)
    check_narrator(ctx, rep)
    check_music(ctx, rep)
    check_sound(ctx, rep)
    check_realism(ctx, rep)
    check_continuity(ctx, rep)
    check_overlay(ctx, rep)


def check_post_fragments(ctx, rep):
    """worldkit/spec/validate.py _post on the reel's overlay / sound / music fragments (registry schemas)."""
    S = "reel"
    v, R = _mod("worldkit.spec.validate"), _mod("worldkit.registry")
    R.load_plugins()
    music = _mod("music")
    post = {k: ctx.spec[k] for k in ("overlay", "sound", "music") if isinstance(ctx.spec.get(k), dict)}
    if isinstance(post.get("music"), dict):          # layers only music.py knows: checked by its own schema below
        post["music"] = dict(post["music"], layers=[x for x in post["music"].get("layers") or []
                                                     if not (isinstance(x, dict) and not R.exists(f"music.{x.get('type')}")
                                                             and x.get("type") in music.LAYER)])
    res = v.Result(_Doc(os.path.basename(ctx.spec_path)))
    v._post(res, post)
    hard = [(p, m) for p, m in res.problems if "unknown overlay component" in m or "unknown music layer" in m
            or "needs type" in m]
    soft = [(p, m) for p, m in res.problems if (p, m) not in hard] + list(res.warnings)
    fmt = lambda xs: short((f"{R.fmt_path(p)}: {m}" for p, m in xs), 4)  # noqa: E731
    if hard:
        rep.add(S, "post fragments", FAIL, fmt(hard), "use a registered type (python3 scripts/video.py catalogue)")
    elif soft:
        rep.add(S, "post fragments", WARN, fmt(soft) + " (post schemas are open: worldkit/plugins/post.py)",
                "match the value to the schema, or extend the schema with the post kit")
    else:
        n = len((post.get("overlay") or {}).get("components") or []) + len((post.get("sound") or {}).get("cues") or [])
        rep.add(S, "post fragments", PASS, f"overlay / sound / music fragments valid ({n} components and cues)")


def check_shots_segments(ctx, rep):
    S = "reel"
    d = ctx.spec
    probs, warns = [], []
    segs, seg_ids = {}, []
    for i, g in enumerate(d["segments"]):
        if not isinstance(g, dict) or g.get("seg") is None:
            probs.append(f"segments[{i}]: needs seg")
            continue
        sp = g.get("span")
        if not (isinstance(sp, list) and len(sp) == 2 and all(_num(x) for x in sp) and sp[1] > sp[0]):
            probs.append(f"segment {g['seg']}: span [t0, t1] with t1 > t0")
            continue
        if str(g["seg"]) in segs:
            probs.append(f"duplicate segment {g['seg']}")
        segs[str(g["seg"])] = sp
        seg_ids.append(str(g["seg"]))
        out = g.get("out") or {}
        xf = _mod("reelcut").XFADE
        if isinstance(out, dict) and out.get("type") not in (None, "cut") and out["type"] not in xf and \
                out["type"] not in ((d.get("edit") or {}).get("transitions") or {}):
            probs.append(f"segment {g['seg']}: transition {out['type']!r} unknown (cut, {', '.join(xf)})")
    ids = set()
    starts, durs, total = shot_clock(d)
    for i, s in enumerate(d["shots"]):
        if not isinstance(s, dict) or s.get("id") is None:
            probs.append(f"shots[{i}]: needs id")
            continue
        sid = str(s["id"])
        if sid in ids:
            probs.append(f"duplicate shot {sid}")
        ids.add(sid)
        if not _num(s.get("dur")) or s["dur"] <= 0:
            probs.append(f"shot {sid}: dur must be > 0")
        if s.get("seg") is not None and str(s["seg"]) not in segs:
            probs.append(f"shot {sid}: segment {s['seg']!r} does not exist")
        vo = s.get("voice")
        if vo is not None and not (isinstance(vo, list) and len(vo) >= 2 and _num(vo[0]) and isinstance(vo[1], str)):
            probs.append(f"shot {sid}: voice is [offset s, text, {{options}}]")
        elif vo is not None and _num(s.get("dur")) and not 0 <= vo[0] < s["dur"]:
            probs.append(f"shot {sid}: voice offset {vo[0]} outside the shot (0-{s['dur']})")
        if s.get("seg") is not None and str(s["seg"]) in segs and sid in starts:
            a, b = segs[str(s["seg"])]
            if starts[sid] < a - 0.05 or starts[sid] + durs[sid] > b + 0.05:
                warns.append(f"shot {sid} ({starts[sid]:g}-{starts[sid] + durs[sid]:g} s) runs outside segment "
                             f"{s['seg']} ({a:g}-{b:g} s)")
    if segs:
        end = max(b for _, b in segs.values())
        if abs(end - total) > 1e-6:
            warns.append(f"shots last {total:g} s but segments end at {end:g} s")
    job_ids = set(ctx.shot_ids)
    if job_ids:
        unrendered = [g for g in seg_ids if g not in job_ids]
        unused = [s for s in ctx.shot_ids if s not in segs]
        if unrendered:
            probs.append(f"segments no job shot renders: {short(unrendered)} (the edit has no frames for them)")
        if unused:
            warns.append(f"job shots no segment uses: {short(unused)} (rendered for nothing)")
    if probs:
        rep.add(S, "shots / segments", FAIL, "; ".join(probs + warns), "fix reel.json shots/segments or job.json shots")
    elif warns:
        rep.add(S, "shots / segments", WARN, "; ".join(warns), "")
    else:
        rep.add(S, "shots / segments", PASS, f"{len(ids)} shots over {len(segs)} segments, {total:g} s; every segment "
                "is a job shot")


def check_narrator(ctx, rep):
    S = "reel"
    rc = _mod("reelcut")
    for k in ("narrator", "voice"):
        if ctx.spec.get(k) is not None and not isinstance(ctx.spec[k], dict):
            rep.add(S, "voice engine", FAIL, f"top-level {k!r} must be a mapping of voice settings (post/reelspec.py "
                    f"merges narrator + voice); got {ctx.spec[k]!r}", f"e.g. \"voice\": {{\"narrator\": \"documentary\"}}")
            return
    V = voice_config(ctx.spec)
    eng = V.get("engine")
    if eng not in rc.TTS_CREDITS:
        rep.add(S, "voice engine", FAIL, f"engine {eng!r} unknown", f"one of {', '.join(rc.TTS_CREDITS)}")
    else:
        rep.add(S, "voice engine", PASS, f"{eng}, voice {V.get('voice')}, lang {V.get('lang')}")
    n = V.get("narrator")
    if n is None:
        rep.add(S, "narrator preset", PASS, "none (dry TTS)")
    elif isinstance(n, str) and n not in rc.Cut.NARRATOR:
        rep.add(S, "narrator preset", FAIL, f"unknown preset {n!r}", f"one of {', '.join(rc.Cut.NARRATOR)}")
    elif isinstance(n, dict):
        bad = [k for k in n if k not in ("pitch", "low", "presence", "harsh", "comp")]
        rep.add(S, "narrator preset", WARN if bad else PASS, f"custom {n}" + (f"; unknown keys {bad}" if bad else ""))
    elif isinstance(n, str):
        rep.add(S, "narrator preset", PASS, f"{n}: {rc.Cut.NARRATOR[n]}")
    else:
        rep.add(S, "narrator preset", FAIL, f"narrator {n!r}: a preset name or a mapping", "")


def voice_says(spec):
    """{shot id: planned start of its voice line} for "shot.say" time expressions (post/reelspec.py clock() without
    voice_lines.json uses the timeline's planned starts)."""
    out = {}
    for sid, _, st, _, _ in voice_slots(spec):
        out.setdefault(sid, st)
    return out


def _time_ok(x, starts, durs, total, says=None):
    """Does post/reelspec.py when() resolve this time expression? (says only when this engine's when() takes it)"""
    rs = _mod("reelspec")
    import inspect
    kw = {"says": says or {}} if "says" in inspect.signature(rs.when).parameters else {}
    try:
        rs.when(x, starts, durs, total, **kw)
        return True
    except (ValueError, TypeError):
        return False


def _sound_source_ok(ctx, name, sources):
    """Can post/sfx.py Library get(name)? Library files, else the procedural generator named by the source."""
    lib = os.environ.get("WORLDKIT_SFX") or ctx.spec_rel((ctx.spec.get("sound") or {}).get("library")) or \
        os.path.join(os.environ.get("WORLDKIT_DATA") or os.path.join(REPO, "data"), "sfx")
    if os.path.isdir(os.path.join(lib, name)) and os.listdir(os.path.join(lib, name)):
        return True
    src = sources.get(name) or {}
    return (src.get("procedural", name) if isinstance(src, dict) else name) in sfx_generators()


def check_music(ctx, rep):
    S = "reel"
    m = ctx.spec.get("music")
    if not m:
        rep.add(S, "music", SKIP, "no music section", "")
        return
    if not isinstance(m, dict):
        rep.add(S, "music", FAIL, "music must be an object (post/music.py)", "")
        return
    music, ms, mq = _mod("music"), _mod("musicstyles"), _mod("maqam")
    try:
        M = ms.expand(m)
    except ValueError as e:
        rep.add(S, "music", FAIL, str(e), f"style one of {', '.join(ms.styles())}")
        return
    starts, durs, total = shot_clock(ctx.spec)
    says = voice_says(ctx.spec)
    probs, warns = [], []
    curves = M.get("curves") or {}
    for name, kp in curves.items():
        if not isinstance(kp, list) or not kp:
            probs.append(f"curve {name}: [[time, gain], ...]")
            continue
        for k in kp:
            if not (isinstance(k, list) and len(k) == 2 and _num(k[1])) or not _time_ok(k[0], starts, durs, total, says):
                probs.append(f"curve {name}: bad key {k!r}")
    for a in [M.get("start", 0)] + ([M["ending"].get("at")] if isinstance(M.get("ending"), dict) else []):
        if a is not None and not _time_ok(a, starts, durs, total, says):
            probs.append(f"time {a!r} does not resolve (shots: {short(starts)})")
    for sl in M.get("silences") or []:
        if not (isinstance(sl, list) and len(sl) == 2 and all(_time_ok(x, starts, durs, total, says) for x in sl)):
            probs.append(f"silence {sl!r}: two time expressions")
    for c in (M.get("progression") or []) + ([M["ending"]["chord"]] if isinstance(M.get("ending"), dict) and
                                             "chord" in M["ending"] else []):
        if not (isinstance(c, dict) and all(k in c for k in ("bass", "pad", "arp"))):
            probs.append(f"chord {c.get('name') if isinstance(c, dict) else c!r}: needs bass, pad, arp")
    mqs = M.get("maqam") or {}
    mqs = {"name": mqs} if isinstance(mqs, str) else mqs
    names = [mqs.get("name", "hijaz")] + [n for _, n in mqs.get("changes", [])] if isinstance(mqs, dict) else []
    for n in names:
        if n not in mq.MAQAMAT:
            probs.append(f"maqam {n!r} unknown ({', '.join(mq.MAQAMAT)})")
    sources = {**((ctx.spec.get("sound") or {}).get("sources") or {}), **(M.get("sources") or {})}
    meta = ("type", "id", "about", "off", "note", "doc")
    for i, layer in enumerate(M.get("layers") or []):
        if not isinstance(layer, dict):
            probs.append(f"layers[{i}]: an object")
            continue
        kind = layer.get("type")
        tag = f"layers[{i}] ({layer.get('id') or kind})"
        if kind not in music.LAYER:
            probs.append(f"{tag}: unknown layer type {kind!r} (post/music.py: {', '.join(music.LAYER)})")
            continue
        p = {**music.LAYER[kind], **layer}
        extra = [k for k in layer if k not in music.LAYER[kind] and k not in meta]   # music.py is what runs
        if extra:
            warns.append(f"{tag}: keys post/music.py ignores: {short(extra)}")
        cv = p.get("curve")
        if isinstance(cv, str) and cv not in curves:
            probs.append(f"{tag}: curve {cv!r} not in music.curves ({short(curves)})")
        for k in ("from", "to", "at", "until"):
            if p.get(k) is not None and not _time_ok(p[k], starts, durs, total, says):
                probs.append(f"{tag}: {k} {p[k]!r} does not resolve")
        for k in ("ramp",):
            if isinstance(p.get(k), list) and not all(_time_ok(x, starts, durs, total, says) for x in p[k]):
                probs.append(f"{tag}: {k} {p[k]!r} does not resolve")
        for sec in p.get("sections") or []:
            if isinstance(sec, dict):
                for k in ("from", "to"):
                    if sec.get(k) is not None and not _time_ok(sec[k], starts, durs, total, says):
                        probs.append(f"{tag}: section {k} {sec[k]!r} does not resolve")
        if p.get("maqam") is not None and p["maqam"] not in mq.MAQAMAT:
            probs.append(f"{tag}: maqam {p['maqam']!r} unknown")
        if "rhythm" in music.LAYER[kind]:
            rh = [p.get("rhythm")] + [x[1] for x in p.get("patterns") or [] if isinstance(x, list) and len(x) == 2]
            for r in rh:
                if r is not None and r not in mq.IQAAT:
                    probs.append(f"{tag}: rhythm {r!r} unknown ({', '.join(mq.IQAAT)})")
        snd = p.get("sound") if kind == "sample" else (p.get("samples") or {}).get("sound") \
            if isinstance(p.get("samples"), dict) else None
        if kind == "sample" and not snd:
            probs.append(f"{tag}: sample layer needs sound")
        elif snd and not _sound_source_ok(ctx, snd, sources):
            (probs if kind == "sample" else warns).append(
                f"{tag}: sound {snd!r} has no library files and no procedural generator (sfx.py fetch)")
        if kind == "bed":
            f = p.get("file")
            path = ctx.spec_rel(str(f).replace("{out}", ctx.spec_rel(ctx.spec.get("out_dir", "out_reel")))) if f else None
            if not f:
                probs.append(f"{tag}: bed needs file")
            elif not os.path.exists(path):
                (probs if p.get("required") else warns).append(f"{tag}: bed {f} not found")
    rv = (M.get("master") or {}).get("reverb") if isinstance(M.get("master"), dict) else None
    if isinstance(rv, dict) and rv.get("ir") and not os.path.isfile(ctx.spec_rel(rv["ir"])):
        probs.append(f"master.reverb.ir {rv['ir']} not found ({ctx.spec_rel(rv['ir'])})")
    if M.get("ai_bed") and not os.path.isfile(os.path.join(POST, "musicgen.py")):
        warns.append("ai_bed: post/musicgen.py is not in this engine (no AI bed is generated)")
    if probs:
        rep.add(S, "music", FAIL, short(probs, 5) + (f"; {short(warns, 3)}" if warns else ""),
                "fix the music section (post/music.py doc)")
    elif warns:
        rep.add(S, "music", WARN, short(warns, 5), "")
    else:
        rep.add(S, "music", PASS, f"{len(M.get('layers') or [])} layers" + (f", style {m['style']}" if m.get("style") else "")
                + f", {len(curves)} curves, every time expression resolves")


def check_sound(ctx, rep):
    S = "reel"
    snd = ctx.spec.get("sound")
    if not isinstance(snd, dict) or not snd.get("cues"):
        return
    starts, durs, total = shot_clock(ctx.spec)
    says = voice_says(ctx.spec)
    sources = snd.get("sources") or {}
    probs, warns = [], []
    for i, c in enumerate(snd["cues"]):
        if not isinstance(c, dict):
            probs.append(f"cues[{i}]: an object")
            continue
        for k in ("at", "from", "to"):
            if c.get(k) is not None and not _time_ok(c[k], starts, durs, total, says):
                probs.append(f"cue {i} ({c.get('sound')}): {k} {c[k]!r} does not resolve")
        for t in c.get("times") or []:
            if not _time_ok(t, starts, durs, total, says):
                probs.append(f"cue {i} ({c.get('sound')}): time {t!r} does not resolve")
        if c.get("sound") and not _sound_source_ok(ctx, c["sound"], sources):
            probs.append(f"cue {i}: sound {c['sound']!r} has no library files and no procedural generator")
    for sl in snd.get("silences") or []:
        if not (isinstance(sl, list) and len(sl) == 2 and all(_time_ok(x, starts, durs, total, says) for x in sl)):
            probs.append(f"silence {sl!r}: two time expressions")
    if (snd.get("foley") or {}).get("enabled"):
        ctx.needs_envs.setdefault("MMAudio", ("sound.foley", TASK_ENVS["foley.py"][1]))
    if probs:
        rep.add(S, "sound cues", FAIL, short(probs, 5), "fix the cue times / sources (post/sfx.py doc)")
    else:
        rep.add(S, "sound cues", WARN if warns else PASS, f"{len(snd['cues'])} cues, every time resolves, every sound "
                "has a source")


def check_realism(ctx, rep):
    S = "reel"
    realism = _mod("realism")
    sec = realism.section(ctx.spec)
    if not sec:
        return
    errs = realism.validate(sec)
    job_ids = set(ctx.shot_ids)
    bad = [k for k in (sec.get("shots") or {}) if job_ids and str(k) not in job_ids] if isinstance(sec.get("shots"), dict) else []
    if bad:
        errs.append(f"realism.shots {short(bad)} are not job shots")
    model = sec.get("model") or realism.DEFAULTS.get("model")
    ctx.needs_envs.setdefault("ComfyUI", ("realism section", TASK_ENVS["realism.py"][1]))
    if errs:
        rep.add(S, "realism", FAIL, short(errs, 5), "python3 post/realism.py check --spec reel.json")
        return
    offload = False
    if model == "auto" and ctx.machine()["gpus"]:                   # what the realism pass will pick on that card
        card = max(ctx.machine()["gpus"], key=lambda g: g["vram_mb"])
        d = realism.DEFAULTS
        n = 0                                                       # chunks: each listed shot's frames at 16 fps
        for sh in (ctx.job or {}).get("shots", []):
            if str(sh.get("id")) in (sec.get("shots") or {}):
                fr = parse_frames(sh.get("frames"))
                if fr:
                    n16 = (fr[1] - fr[0] + 1) / float((ctx.spec or {}).get("fps") or 30) * d["fps"]
                    n += max(1, -(-int(n16 - d["overlap"]) // (d["window"] - d["overlap"])))
        model, offload, hours, rows = realism.choose_model(n, card["vram_mb"] / 1024, card["name"],
                                                           (d["width"], d["height"]), d["window"], d["steps"],
                                                           sec.get("budget_h"))
        budget = float(sec.get("budget_h") or os.environ.get("WORLDKIT_REALISM_BUDGET_H", realism.BUDGET_H))
        rep.add(S, "realism model choice", WARN if (hours or 0) > budget or offload else PASS,
                f"auto -> {model}" + (" with partial offload" if offload else "") + f": {n} chunk(s), ~{hours or 0:.1f} h "
                f"on {card['name']} (budget {budget:g} h; " + ", ".join(f"{r[0]} ~{r[3]:.1f} h" for r in rows) + ")",
                "" if (hours or 0) <= budget else "a faster card for the realism pass (A100 / H100), or budget_h")
    info = realism.MODELS.get(model, {})
    rep.add(S, "realism", PASS, f"valid (post/realism.py validate); model {model}, {len(sec.get('shots') or {})} shots")
    hw = ctx.machine()
    if info.get("vram_gb") and hw["gpus"]:
        card = max(hw["gpus"], key=lambda g: g["vram_mb"])
        vram, budget = card["vram_mb"] / 1024, gpuplan.budget_mb(card) / 1024
        st = FAIL if info["vram_gb"] > vram else WARN if info["vram_gb"] > budget and not offload else PASS
        rep.add(S, "realism model memory", st, f"{model} needs ~{info['vram_gb']} GB; {card['name']} has {vram:.1f} GB "
                f"({budget:.1f} GB budget)", "" if st == PASS else "a smaller model (wan21-vace-1.3b) or a bigger card")


def check_continuity(ctx, rep):
    S = "reel"
    c = ctx.spec.get("continuity")
    if c is None:
        return
    if not isinstance(c, dict):
        rep.add(S, "continuity", FAIL, "continuity must be an object {reference, classes, sequences}", "")
        return
    ids = set(ctx.shot_ids) or {str(g.get("seg")) for g in ctx.spec.get("segments") or [] if isinstance(g, dict)}
    probs, warns = [], []
    seqs = c.get("sequences")
    if seqs is not None:
        if not (isinstance(seqs, list) and all(isinstance(q, list) for q in seqs)):
            probs.append("sequences: a list of lists of shot ids")
        else:
            bad = [s for q in seqs for s in q if str(s) not in ids]
            if bad:
                probs.append(f"sequences name shots the job does not render: {short(bad)}")
            flat = [str(s) for q in seqs for s in q]
            dup = sorted({s for s in flat if flat.count(s) > 1})
            if dup:
                warns.append(f"shots in several sequences: {short(dup)}")
    ref = c.get("reference")
    if ref is not None and str(ref) not in ids:
        probs.append(f"reference {ref!r} is not a job shot")
    names = class_names()
    cl = c.get("classes") or {}
    if not isinstance(cl, dict):
        probs.append("classes: {class: weight}")
    else:
        bad = [k for k in cl if names and k not in names]
        if bad:
            probs.append(f"classes {short(bad)} unknown (worldkit/passes.py: {', '.join(names)})")
        if cl and ctx.env_flags().get("WORLDKIT_PASSES") != "1":
            warns.append("class weights without the class pass (job env WORLDKIT_PASSES=1): the shots are matched by "
                         "horizontal bands")
    if probs:
        rep.add(S, "continuity", FAIL, "; ".join(probs + warns), "fix the continuity section")
    else:
        rep.add(S, "continuity", WARN if warns else PASS, "; ".join(warns) if warns else
                f"{len(seqs or [])} sequences, reference {ref}, classes {', '.join(cl) or '-'}")


def check_overlay(ctx, rep):
    S = "reel"
    o = ctx.spec.get("overlay")
    if not isinstance(o, dict):
        return
    starts, durs, total = shot_clock(ctx.spec)
    says = voice_says(ctx.spec)
    probs, warns = [], []
    kit = os.path.join(POST, "overlay")
    on_laptop = ctx.target == "laptop"
    for i, c in enumerate(o.get("components") or []):
        if not isinstance(c, dict):
            continue
        if c.get("src") and not os.path.isfile(ctx.spec_rel(c["src"])):
            probs.append(f"component {i} ({c.get('type')}): src {c['src']} not found")
        show = c.get("show") or {}
        if isinstance(show, dict):
            for k in ("shots", "exclude"):
                bad = [x for x in show.get(k) or [] if str(x) not in starts]
                if bad:
                    probs.append(f"component {i} ({c.get('type')}): show.{k} names unknown shots {short(bad)}")
            for k in ("from", "to"):
                if show.get(k) is not None and not _num(show[k]) and not _time_ok(show[k], starts, durs, total, says):
                    probs.append(f"component {i} ({c.get('type')}): show.{k} {show[k]!r} does not resolve")
    fonts = ((o.get("theme") or {}).get("fonts")) or [{"family": "Inter", "weight": w, "fontsource": "inter"}
                                                      for w in (400, 600, 800)]
    dirs = [d for d in (os.environ.get("REEL_FONTS"), os.path.join(kit, "node_modules", "@fontsource")) if d]
    for f in fonts:
        if not isinstance(f, dict):
            continue
        if f.get("src"):
            if not os.path.isfile(ctx.spec_rel(f["src"])):
                probs.append(f"font {f['src']} not found")
        elif f.get("fontsource"):
            n = f"{f['fontsource']}-latin-{f.get('weight', 400)}-{f.get('style', 'normal')}.woff2"
            if not any(os.path.isfile(os.path.join(d, f["fontsource"], "files", n)) or os.path.isfile(os.path.join(d, n))
                       for d in dirs):
                (probs if on_laptop else warns).append(f"font {n} not installed (cd post/overlay && npm install)")
    if not os.path.isdir(os.path.join(kit, "node_modules", "puppeteer-core")):
        (probs if on_laptop else warns).append("post/overlay has no node_modules/puppeteer-core")
    if probs:
        rep.add(S, "overlay assets", FAIL, short(probs, 5), "fix the paths, or: cd post/overlay && npm install")
    else:
        rep.add(S, "overlay assets", WARN if warns else PASS,
                short(warns, 4) if warns else f"{len(o.get('components') or [])} components, {len(fonts)} fonts found",
                "post runs on the laptop" if warns else "")


# ====================================================================== 4. video.yaml
def find_video_yaml(ctx):
    src = (ctx.job or {}).get("source")
    cands = []
    if isinstance(src, str) and src.endswith((".yaml", ".yml")):
        cands.append(src if os.path.isabs(src) else os.path.join(ctx.base, src))
    for d in (ctx.base, os.path.dirname(ctx.base)) + ((os.path.dirname(ctx.spec_path),) if ctx.spec_path else ()):
        cands += [os.path.join(d, "video.yaml"), os.path.join(d, "video.yml")]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def check_video(ctx, rep):
    p = find_video_yaml(ctx)
    if not p:
        rep.add("video", "video.yaml", SKIP, "no video.yaml for this job (written by hand: job.json + reel.json)", "")
        return
    try:
        import yaml  # noqa: F401
    except ImportError:
        rep.add("video", "video.yaml", WARN, f"{p}: PyYAML missing, not checked", "pip install pyyaml")
        return
    C, L = _mod("worldkit.spec.compile"), _mod("worldkit.spec.load")
    try:
        res = C.check(p)
    except L.LoadError as e:
        rep.add("video", "video.yaml", FAIL, f"{p}: {e}", "python3 scripts/video.py check " + p)
        return
    if not res.ok:
        rep.add("video", "video.yaml", FAIL, short(res.errors(), 5), "python3 scripts/video.py check " + p)
    elif res.warnings:
        rep.add("video", "video.yaml", WARN, short(res.warning_lines(), 5), "python3 scripts/video.py check " + p)
    else:
        rep.add("video", "video.yaml", PASS, f"{p}: scripts/video.py check ok ({len(res.data['shots'])} shots)")


# ====================================================================== 5. bundle
class Scan:
    """What a scene needs, read from its code (never executed): project modules it imports (closure), data files
    and folders its code names (os.path.join / expanduser / literal paths over module constants), sys.path folders."""

    def __init__(self):
        self.modules = {}            # path -> optional?
        self.files = {}              # path -> ("module:line", optional?)
        self.dirs = {}
        self.search = []             # sys.path folders the scene's modules use
        self.versions = {}           # module constants like VERSION = "v7"


def _is_os_path(func, names):
    """func is os.path.<name> (or path.<name> / <name> imported from os.path)."""
    if isinstance(func, ast.Attribute) and func.attr in names:
        v = func.value
        if isinstance(v, ast.Attribute) and v.attr == "path" and isinstance(v.value, ast.Name) and v.value.id == "os":
            return func.attr
        if isinstance(v, ast.Name) and v.id in ("path", "osp"):
            return func.attr
    return None


def _env_get(func):
    if isinstance(func, ast.Attribute) and func.attr in ("get", "setdefault") and isinstance(func.value, ast.Attribute) \
            and func.value.attr == "environ":
        return True
    return isinstance(func, ast.Attribute) and func.attr == "getenv"


def eval_path(node, env, modpath):
    """A string value of an expression over module constants, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return modpath if node.id == "__file__" else env.get(node.id)
    if isinstance(node, ast.JoinedStr):
        out = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                out.append(str(v.value))
            elif isinstance(v, ast.FormattedValue):
                x = eval_path(v.value, env, modpath)
                if x is None:
                    return None
                out.append(str(x))
        return "".join(out)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = eval_path(node.left, env, modpath), eval_path(node.right, env, modpath)
        return a + b if a is not None and b is not None else None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        for v in node.values:
            x = eval_path(v, env, modpath)
            if x:
                return x
        return None
    if isinstance(node, ast.Call):
        name = _is_os_path(node.func, ("join", "dirname", "abspath", "realpath", "expanduser", "normpath"))
        if name:
            args = [eval_path(a, env, modpath) for a in node.args]
            if not args or any(a is None for a in args):
                return None
            try:
                return {"join": lambda *a: os.path.join(*a), "dirname": os.path.dirname, "abspath": os.path.abspath,
                        "realpath": os.path.realpath, "expanduser": os.path.expanduser,
                        "normpath": os.path.normpath}[name](*args)
            except TypeError:
                return None
        if _env_get(node.func) and len(node.args) >= 2:
            return eval_path(node.args[1], env, modpath)
    return None


def _module_env(tree, modpath):
    env = {}
    for node in _top_statements(tree.body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = eval_path(node.value, env, modpath)
            if v is not None:
                env[node.targets[0].id] = v
    return env


def _optional_imports(tree):
    """ids of Import nodes that a build may never run: inside an `if` branch, or inside a try block that catches
    ImportError / Exception. Their files are reported as warnings when the bundle lacks them, not blockers."""
    out = set()
    for n in ast.walk(tree):
        blocks = []
        if isinstance(n, ast.Try):
            catches = any(h.type is None or any(isinstance(x, ast.Name) and x.id in ("ImportError", "ModuleNotFoundError",
                                                                                        "Exception", "BaseException")
                                                for x in ([h.type] + list(getattr(h.type, "elts", []))))
                          for h in n.handlers)
            if catches:
                blocks = n.body
        elif isinstance(n, ast.If):
            blocks = n.body + n.orelse
        for b in blocks:
            for x in ast.walk(b):
                if isinstance(x, (ast.Import, ast.ImportFrom)):
                    out.add(id(x))
    return out


def _skip_path(p, ctx):
    parts = os.path.normpath(p).split(os.sep)
    if any(x in SKIP_PARTS or x.startswith("out") for x in parts[-6:]):
        return True
    rp = os.path.realpath(p)
    return rp == os.path.realpath(REPO) or rp.startswith(os.path.realpath(REPO) + os.sep) or \
        rp.startswith(os.path.realpath(ctx.job_out) + os.sep) or rp == os.path.realpath(ctx.base)


def _scan_pass(scene, ctx, project_root, search0):
    """One pass over the import closure with a fixed sys.path guess (search0 + folders the modules add)."""
    sc = Scan()
    search = list(search0)
    todo = [(os.path.realpath(scene), False)]
    repo = os.path.realpath(REPO) + os.sep

    def ref(table, h, where, opt):
        if h not in table or (table[h][1] and not opt):
            table[h] = (where, opt)

    while todo:
        path, opt = todo.pop()
        if path in sc.modules and (sc.modules[path] is False or opt):
            continue                                     # already seen at this level (required beats optional)
        sc.modules[path] = opt
        tree = _parse(path)
        if tree is None:
            continue
        env = _module_env(tree, path)
        for k, v in env.items():
            if "VERSION" in k.upper() and re.fullmatch(r"v?\d+", v or ""):
                sc.versions[v if v.startswith("v") else "v" + v] = f"{os.path.basename(path)}:{k}"
        here = os.path.dirname(path)
        if here not in search:
            search.append(here)
        optional = _optional_imports(tree)
        cands = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Attribute) and f.attr in ("insert", "append") and isinstance(f.value, ast.Attribute) \
                        and f.value.attr == "path" and isinstance(f.value.value, ast.Name) and f.value.value.id == "sys":
                    d = eval_path(n.args[-1], env, path) if n.args else None
                    if d and os.path.isdir(d) and os.path.normpath(d) not in search:
                        search.append(os.path.normpath(d))
                if _is_os_path(f, ("join", "expanduser")):
                    v = eval_path(n, env, path)
                    if v:
                        cands.append((v, n.lineno))
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.lower().endswith(DATA_EXT) \
                    and "{" not in n.value and len(n.value) < 300:
                cands.append((n.value, n.lineno))
        for v, line in cands:
            v = os.path.expanduser(v)
            hits = [v] if os.path.isabs(v) else [os.path.join(here, v), os.path.join(project_root, v)]
            for h in hits:
                h = os.path.normpath(h)
                if os.path.exists(h) and not _skip_path(h, ctx):
                    ref(sc.files if os.path.isfile(h) else sc.dirs, h, f"{os.path.basename(path)}:{line}", opt)
                    break
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                names = [n.module] + [f"{n.module}.{a.name}" for a in n.names]
            for name in names:
                rel = name.replace(".", os.sep)
                hit = next((p for d in search for p in (os.path.join(d, rel + ".py"), os.path.join(d, rel, "__init__.py"))
                            if os.path.isfile(p)), None)
                if hit and not os.path.realpath(hit).startswith(repo):
                    todo.append((os.path.realpath(hit), opt or id(n) in optional))
    sc.search = search
    return sc


def scan_scene(scene, ctx, project_root):
    """sys.path is global to the build: imports resolve against every folder any module adds, so the closure is
    re-scanned until that folder list stops growing."""
    search = [os.path.dirname(os.path.realpath(scene))]
    for _ in range(8):
        sc = _scan_pass(scene, ctx, project_root, search)
        if set(sc.search) == set(search):
            break
        search = sc.search
    paths = [os.path.realpath(d) for d in sc.search]
    for d in list(sc.dirs):                              # sys.path folders (and their parents) are code, not data
        rd = os.path.realpath(d)
        if any(p == rd or p.startswith(rd + os.sep) for p in paths):
            del sc.dirs[d]
    tree = _parse(scene)
    for f in (_literal(_top_assign(tree, "BUILD_INPUTS")) if tree else None) or []:
        p = os.path.normpath(os.path.join(os.path.dirname(scene), f))
        if os.path.exists(p):
            (sc.files if os.path.isfile(p) else sc.dirs)[p] = (f"{os.path.basename(scene)}:BUILD_INPUTS", False)
    return sc


_VER = re.compile(r"^(.*?)[_-]v(\d+)(\.[A-Za-z0-9]+)$")


def version_families(folder):
    """{(stem, ext): {version: path}} of versioned files (agents_v7.blend) in a folder."""
    fam = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return fam
    for f in names:
        m = _VER.match(f)
        if m and os.path.isfile(os.path.join(folder, f)):
            fam.setdefault((m.group(1), m.group(3)), {})[int(m.group(2))] = os.path.join(folder, f)
    return fam


def bundle_items(ctx):
    """(target, [(source, arcname)], private, messages) from scripts/make_bundle.py collect()."""
    mb = _mod("make_bundle")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        target, items, private = mb.collect(ctx.job_path)
    return target, items, private, [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]


def licence_records(items):
    """[(arcname of the asset, licence)] from bundled info.json files and <file>.json sidecars."""
    out = []
    srcs = {p for p, _ in items}
    for p, a in items:
        if not p.endswith(".json"):
            continue
        base = os.path.basename(p)
        if base != "info.json" and p[:-5] not in srcs:
            continue
        d, _ = load_json(p)
        if isinstance(d, dict):
            lic = d.get("license", d.get("licence"))
            if lic is not None:
                out.append((os.path.dirname(a) if base == "info.json" else a[:-5], str(lic)))
    return out


def check_bundle(ctx, rep):
    S = "bundle"
    if ctx.target == "gpu":
        rep.add(S, "completeness", SKIP, "the bundle is made on the laptop (this is the GPU machine)", "")
        check_licences(ctx, rep, None)
        return
    if not isinstance((ctx.job or {}).get("bundle"), dict):
        rep.add(S, "completeness", SKIP, "no bundle section", "")
        check_licences(ctx, rep, None)
        return
    try:
        target, items, private, msgs = bundle_items(ctx)
    except (SystemExit, Exception) as e:                          # noqa: BLE001
        rep.add(S, "make_bundle --list", FAIL, f"scripts/make_bundle.py failed: {e}", "fix the bundle section")
        return
    size = sum(os.path.getsize(p) for p, _ in items if os.path.exists(p))
    rep.add(S, "make_bundle --list", PASS if items else FAIL, f"{len(items)} files, {size / 1e6:.0f} MB -> {target}"
            + (" (private)" if private else ""), "" if items else "the bundle is empty")
    ctx.bundle_size = size
    ctx.bundle_target = target
    have = {os.path.realpath(p) for p, _ in items}

    def shipped(p):
        rp = os.path.realpath(p)
        return rp in have or (os.path.isdir(p) and any(h.startswith(rp + os.sep) for h in have))

    b = ctx.job["bundle"]
    root = os.path.normpath(os.path.join(ctx.base, str(b.get("root", "."))))
    proj = os.path.join(root, b["prefix"]) if b.get("prefix") and os.path.isdir(os.path.join(root, b["prefix"])) \
        else os.path.dirname(ctx.base)
    missing, missing_opt, missing_dir, stale, rebuilt, outside, checked = [], [], [], [], [], [], 0
    if not shipped(ctx.job_path):
        missing.append(f"{os.path.relpath(ctx.job_path, root)} (the manifest itself)")
    scenes = sorted({ctx.resolve(s["scene"]) for s in ctx.shots if isinstance(s.get("scene"), str)
                     and os.path.isfile(ctx.resolve(s["scene"]))})
    files, dirs, versions = {}, {}, {}
    for scene in scenes:
        if os.path.realpath(scene).startswith(os.path.realpath(REPO) + os.sep):
            continue                                              # an engine example: ships with the engine
        sc = scan_scene(scene, ctx, proj)
        ctx.scene_info[scene] = sc
        for m, opt in sc.modules.items():
            checked += 1
            if not shipped(m):
                (missing_opt if opt else missing).append(f"{os.path.relpath(m, root)} (imported by the scene"
                                                         + (" under an if / try" if opt else "") + ")")
        for tab, src in ((files, sc.files), (dirs, sc.dirs)):
            for k, v in src.items():
                if k not in tab or (tab[k][1] and not v[1]):
                    tab[k] = v
        versions.update(sc.versions)
    for f, (where, opt) in sorted(files.items()):
        checked += 1
        if shipped(f):
            continue
        if not os.path.realpath(f).startswith(os.path.realpath(root) + os.sep):
            outside.append(f"{f} ({where})")
        else:
            (missing_opt if opt else missing).append(f"{os.path.relpath(f, root)} ({where}" +
                                                     (", conditional import" if opt else "") + ")")
    for d, (where, opt) in sorted(dirs.items()):
        checked += 1
        if not shipped(d):
            if not os.path.realpath(d).startswith(os.path.realpath(root) + os.sep):
                outside.append(f"{d}/ ({where})")
            elif os.listdir(d):
                missing_dir.append(f"{os.path.relpath(d, root)}/ ({where})")
        for (stem, ext), vs in version_families(d).items():
            want = max(vs)
            for v, src in versions.items():
                if int(v[1:]) in vs:
                    want = int(v[1:])
            shipped_vs = [v for v, p in vs.items() if shipped(p)]
            name = f"{stem}_v{want}{ext}"
            if want in shipped_vs:
                continue
            if shipped_vs:
                stale.append(f"{name} (the bundle ships v{max(shipped_vs)})")
            else:
                rebuilt.append(f"{os.path.relpath(vs[want], root)}")
    for t in (ctx.job.get("gpu_tasks") or []):
        if not isinstance(t, dict) or not isinstance(t.get("cmd"), str):
            continue
        for x in task_tokens(t["cmd"].replace("{repo}", REPO)):
            if x.startswith("-") or "/" not in x or x.startswith(REPO):
                continue
            p = os.path.normpath(x if os.path.isabs(x) else os.path.join(ctx.base, x))
            if os.path.exists(p) and not shipped(p) and not _skip_path(p, ctx):
                checked += 1
                missing.append(f"{os.path.relpath(p, root)} (input of gpu_task {t.get('id')})")
    V = voice_config(ctx.spec) if ctx.spec else {}
    if V.get("engine") == "chatterbox" and V.get("reference"):
        ref = ctx.spec_rel(V["reference"])
        if os.path.isfile(ref) and not shipped(ref):
            missing.append(f"{os.path.relpath(ref, root)} (chatterbox reference voice: the voice runs on the GPU)")
    if ctx.spec_path and _mod("realism").section(ctx.spec) and not shipped(ctx.spec_path):
        rep.add(S, "reel.json shipped", WARN, "the reel has a realism section but reel.json is not in the bundle "
                "(post/realism.py runs on the GPU machine with --spec)", "add the reel.json to bundle.files")
    if missing or stale:
        rep.add(S, "completeness", FAIL, f"referenced but not shipped: {short(missing + stale, 6)}",
                "add them to bundle.files / dirs (paths relative to the bundle root)")
    elif missing_opt or missing_dir or rebuilt or outside:
        rep.add(S, "completeness", WARN, "; ".join(
            ([f"conditional imports and their data not shipped: {short(missing_opt, 4)}"] if missing_opt else []) +
            ([f"folders named in the code but not shipped: {short(missing_dir, 4)}"] if missing_dir else []) +
            ([f"caches not shipped (rebuilt on the GPU, costs GPU time): {short(rebuilt, 4)}"] if rebuilt else []) +
            ([f"outside the bundle root: {short(outside, 4)}"] if outside else [])),
            "ship them if the GPU machine needs them (bundle.files / dirs / map)")
    else:
        rep.add(S, "completeness", PASS, f"{checked} references of {len(scenes)} scene(s) are all in the bundle")
    skipped = [m for m in msgs if "not allowed" in m]
    if skipped:
        rep.add(S, "licensed folders", WARN, f"left out by licence: {short(skipped, 4)}",
                "allow the licence in bundle.licensed (credit line) or drop the model")
    check_licences(ctx, rep, (items, private, b))


def check_licences(ctx, rep, bundle):
    S = "bundle"
    R = _mod("worldkit.registry")
    use, src = asset_use(ctx)
    probs, warns, notes = [], [], []
    if use not in ("personal", "commercial"):
        rep.add(S, "assets.use", FAIL, f"assets.use {use!r} ({src}): personal or commercial", "")
        return
    rep.add(S, "assets.use", PASS, f"{use} ({src})")
    nc_tasks = [str(t.get("id")) for t in (ctx.job or {}).get("gpu_tasks") or [] if isinstance(t, dict)
                and str((t.get("env") or {}).get("WORLDKIT_ALLOW_NONCOMMERCIAL")) == "1"]
    if ctx.env_flags().get("WORLDKIT_ALLOW_NONCOMMERCIAL") == "1":
        nc_tasks.append("job env")
    if nc_tasks and use == "commercial":
        probs.append(f"WORLDKIT_ALLOW_NONCOMMERCIAL=1 in {short(nc_tasks)}: non-commercial outputs in a commercial video")
    V = voice_config(ctx.spec) if ctx.spec else {}
    ref = V.get("reference") if V.get("engine") == "chatterbox" else None
    if ref:
        lib = _mod("worldkit.library")
        if not os.path.exists(ctx.spec_rel(ref)) and lib.exists(str(ref)):
            for it in lib.resolve(str(ref)):
                cls = it.get("licence_class") or R.licence_class(it.get("licence"))
                (probs if use == "commercial" and cls != "commercial" else notes).append(
                    f"{it.id}: {it.get('licence')} ({cls})")
    if bundle:
        items, private, b = bundle
        recs = licence_records(items)
        by = {"commercial": [], "noncommercial": [], "unknown": []}
        ccby = []
        for a, lic in recs:
            cls = R.licence_class(lic)
            by[cls].append(f"{a} ({lic})")
            if cls == "commercial" and re.search(r"cc[- ]?by", lic, re.I):
                ccby.append(a)
        if by["noncommercial"]:
            (probs if use == "commercial" else warns).append(f"non-commercial: {short(by['noncommercial'], 4)}")
        if by["unknown"]:
            (probs if use == "commercial" else warns).append(f"unknown licence: {short(by['unknown'], 4)}")
        if ccby:
            warns.append(f"CC-BY items need a credit line: {short(ccby, 4)}")
        notes.append(f"{len(recs)} licence records ({len(by['commercial'])} commercial)")
        flagged = [a for p, a in items if PRIVATE_HINTS.search(os.path.relpath(p, os.path.normpath(os.path.join(
            ctx.base, str(b.get('root', '.')))))) or PRIVATE_HINTS.search(a)]
        priv_srcs = [x.partition("->")[0].strip() for x in b.get("private", [])]
        if flagged and not private:
            probs.append(f"licensed-looking files {short(flagged, 3)} but bundle.private is empty: the tarball would "
                         "not be flagged private")
        if private:
            rep.add(S, "private bundle", PASS, f"flagged private ({short(priv_srcs, 3)}): never share the tarball "
                    "publicly", "")
    if probs:
        rep.add(S, "licences", FAIL, "; ".join(probs + warns), "set assets.use: personal, or replace the items")
    else:
        rep.add(S, "licences", WARN if warns else PASS, "; ".join(warns + notes) or "no licence records", "")


# ====================================================================== 6. tools
def blender_candidates(target):
    c = [os.environ.get("BLENDER"), os.environ.get("WORLDKIT_BLENDER"),
         os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "blender", "blender")]
    if target == "laptop":
        c.append(os.path.expanduser("~/Documents/engineering-reels/tools/blender-4.5.17-linux-x64/blender"))
    c.append(which("blender"))
    return [x for x in c if x]


def find_blender(target):
    for c in blender_candidates(target):
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def conda_env_python(name):
    """The python of conda env NAME (or wk-NAME), like scripts/lib/pyenv.sh / studio_files.sh, else None."""
    tools = _mod("worldkit.toolenv").tools_dir()
    for c in (os.environ.get("CONDA_EXE"), os.path.expanduser("~/miniforge3/bin/conda"),
              os.path.expanduser("~/miniconda3/bin/conda"), os.path.join(tools, "miniforge", "bin", "conda"),
              which("conda")):
        if c and os.path.isfile(c):
            base = os.path.dirname(os.path.dirname(c))
            for n in (name, "wk-" + name):
                p = os.path.join(base, "envs", n, "bin", "python")
                if os.path.isfile(p):
                    return p
    return None


def env_status(name):
    """("ok", python) | ("parked", None) | ("missing", None)."""
    te = _mod("worldkit.toolenv")
    with contextlib.redirect_stderr(io.StringIO()):
        py = te.python(name)
    py = py or conda_env_python(name)
    if py:
        return "ok", py
    if te.parked(name):
        return "parked", None
    return "missing", None


def frames_disk_gb(ctx):
    """Final + preview frames of the job, from each shot's preset resolution (PNG RGBA ~ 0.5 bytes/channel), +60 %
    for the control passes when WORLDKIT_PASSES=1."""
    P = presets()
    j = ctx.job or {}
    passes = 1.6 if ctx.env_flags().get("WORLDKIT_PASSES") == "1" else 1.0
    total = 0.0
    for s in ctx.shots:
        n = gpuplan.frames_of(s)
        for mode, every in (("final", s.get("final_every", j.get("final_every", 1))),
                            ("preview", s.get("preview_every", j.get("preview_every", 12)))):
            res = (P.get(ctx.quality(s, mode)) or ((1080, 1920),))[0]
            per = res[0] * res[1] * 4 * 0.5 * passes
            total += per * -(-n // max(1, int(every if isinstance(every, int) else 1)))
    return total / 1e9


def check_tools(ctx, rep):
    S = "tools"
    gpu = ctx.target == "gpu"
    bl = find_blender(ctx.target)
    if not bl:
        rep.add(S, "blender", FAIL, f"no Blender ({', '.join(blender_candidates(ctx.target)) or 'nothing on PATH'})",
                "bash scripts/setup.sh (or BLENDER=/path)" if not gpu else "bash scripts/gpu_cloud_setup.sh")
    else:
        rc, out = run([bl, "--version"], timeout=120)
        m = re.search(r"Blender (\d+)\.(\d+)(?:\.(\d+))?", out)
        if rc != 0 or not m:
            rep.add(S, "blender", FAIL, f"{bl} --version failed: {out.strip()[-200:]}", "reinstall Blender 4.5 LTS")
        else:
            ver = tuple(int(x) for x in m.groups() if x is not None)
            st = PASS if ver[:2] == BLENDER_SERIES else WARN
            rep.add(S, "blender", st, f"{bl}: Blender {'.'.join(map(str, ver))}",
                    "" if st == PASS else "the engine is verified on Blender 4.5.17 LTS (scripts/setup.sh)")
            if gpu:
                code = ("import json, sys; sys.path.insert(0, %r)\nfrom worldkit import finish\nr = finish.enable_gpu()\n"
                        "print('PREFLIGHT_GPU', json.dumps(r))" % REPO)
                rc, out = run([bl, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", code], timeout=300)
                mm = re.search(r"PREFLIGHT_GPU (.*)", out)
                res = json.loads(mm.group(1)) if mm else None
                if res:
                    rep.add(S, "cycles gpu", PASS if res[0] in ("OPTIX", "CUDA") else WARN, f"{res[0]}: {short(res[1], 3)}",
                            "" if res[0] in ("OPTIX", "CUDA") else "an NVIDIA card (OPTIX/CUDA) is what the plan assumes")
                else:
                    rep.add(S, "cycles gpu", FAIL, "Cycles sees no GPU device" + (f" ({out.strip()[-160:]})" if not mm else ""),
                            "check nvidia-smi and the driver; gpu_* presets refuse the CPU")
    if not gpu:
        rep.add(S, "cycles gpu", SKIP, "laptop target: the Cycles device is checked with --target gpu on the GPU machine", "")
    ff = None
    if ctx.spec:
        tools = (ctx.spec.get("tools") or {}) if isinstance(ctx.spec.get("tools"), dict) else {}
        dirs = [r for r in (os.environ.get("WORLDKIT_TOOLS"), ctx.spec_rel(tools.get("dir")), os.path.join(REPO, "tools"),
                            POST) if r and os.path.isdir(r)]
        cands = [os.environ.get("WORLDKIT_FFMPEG"), ctx.spec_rel(tools.get("ffmpeg"))] + \
            [os.path.join(d, "ffmpeg", "ffmpeg") for d in dirs] + [which("ffmpeg")]
        ff = next((c for c in cands if c and os.path.isfile(c)), None)
    else:
        ff = os.environ.get("WORLDKIT_FFMPEG") or which("ffmpeg")
    if ff:
        rep.add(S, "ffmpeg", PASS, ff)
    else:
        rep.add(S, "ffmpeg", FAIL if not gpu else WARN, "ffmpeg not found (WORLDKIT_FFMPEG, spec tools.ffmpeg / tools.dir, "
                "PATH)", "bash scripts/setup.sh (static ffmpeg) or apt install ffmpeg")
    check_voice_tools(ctx, rep)
    check_envs(ctx, rep)
    check_disk(ctx, rep)


def check_voice_tools(ctx, rep):
    S = "tools"
    if not ctx.spec or not voice_slots(ctx.spec):
        rep.add(S, "voice", SKIP, "no voice lines", "")
        return
    gpu = ctx.target == "gpu"
    V = voice_config(ctx.spec)
    eng = V.get("engine")
    tools = ctx.spec.get("tools") or {}
    py = next((c for c in (os.environ.get("REEL_PYTHON"), ctx.spec_rel(tools.get("python"))) if c and os.path.exists(c)),
              sys.executable)
    # where the voice is made: Kokoro on the laptop with the rest of the post; chatterbox best on the GPU machine
    here = (eng == "kokoro" and not gpu) or (eng == "chatterbox" and gpu)
    miss = FAIL if here else WARN
    if eng == "kokoro":
        vd = None
        for c in (os.environ.get("REEL_VOICES"), ctx.spec_rel(tools.get("voices"))):
            if c and os.path.isdir(c):
                vd = c
                break
        if vd is None:
            for r in (os.environ.get("WORLDKIT_TOOLS"), ctx.spec_rel(tools.get("dir")), os.path.join(REPO, "tools"), POST):
                if r and os.path.isdir(os.path.join(r, "voices")):
                    vd = os.path.join(r, "voices")
                    break
        if vd is None:
            rep.add(S, "kokoro models", miss, "no Kokoro model folder ($REEL_VOICES, tools.voices, <tools>/voices)",
                    "download kokoro-v1.0.onnx + voices-v1.0.bin into tools/voices")
        else:
            gone = [f for f in (V["model"], V["voices"]) if not os.path.isfile(os.path.join(vd, f))]
            if gone:
                rep.add(S, "kokoro models", miss, f"{vd}: missing {', '.join(gone)}", "download them into " + vd)
            else:
                try:
                    with zipfile.ZipFile(os.path.join(vd, V["voices"])) as z:
                        names = {os.path.splitext(n)[0] for n in z.namelist()}
                except (OSError, zipfile.BadZipFile):
                    names = None
                if names is not None and V["voice"] not in names:
                    rep.add(S, "kokoro models", FAIL, f"voice {V['voice']!r} not in {V['voices']} "
                            f"({short(sorted(names), 8)})", "pick an existing Kokoro voice")
                else:
                    rep.add(S, "kokoro models", PASS, f"{vd}: {V['model']}, {V['voices']}" +
                            (f", voice {V['voice']} present" if names is not None else ""))
        mods = "kokoro_onnx, soundfile, numpy"
    else:
        mods = "chatterbox, soundfile, numpy, torch"
        ref = V.get("reference")
        if not ref:
            rep.add(S, "reference voice", WARN, "chatterbox without a reference: its default voice",
                    "voice.reference: voice/<name> (scripts/voice_ref.py)")
        else:
            p = ctx.spec_rel(ref)
            lib = _mod("worldkit.library")
            if os.path.isfile(p):
                rep.add(S, "reference voice", PASS, p)
            elif lib.exists(str(ref)):
                it = lib.get(str(ref))
                rep.add(S, "reference voice", PASS, f"library {it.id}@{it['version']}: {short(it.get('files', []), 2)}")
            else:
                rep.add(S, "reference voice", FAIL, f"{ref}: neither a file ({p}) nor a library unit",
                        "python3 scripts/voice_ref.py fetch ... --name NAME")
    rc, out = run([py, "-c", f"import {mods}"], timeout=180)
    if rc == 0:
        rep.add(S, "voice python", PASS, f"{py}: {mods}")
    else:
        err = (re.findall(r"No module named '?([\w.]+)", out) or [out.strip()[-120:]])[0]
        rep.add(S, "voice python", miss, f"{py} lacks {err} ({eng})",
                f"{py} -m pip install " + ("kokoro-onnx soundfile numpy" if eng == "kokoro" else "chatterbox-tts soundfile")
                + "  (or set $REEL_PYTHON / tools.python)")


def check_envs(ctx, rep):
    S = "tools"
    gpu = ctx.target == "gpu"
    if not ctx.needs_envs:
        rep.add(S, "tool envs", PASS, "the job needs no tool environment (gpu_tasks, realism, foley)")
        return
    for name, (why, setup) in sorted(ctx.needs_envs.items()):
        st, py = env_status(name)
        auto = name in AUTO_UNPARK and AUTO_UNPARK[name] in str((ctx.job or {}).get("after") or "")
        if st == "parked" and auto:
            rep.add(S, f"env {name}", WARN, f"{name} (for {why}) is parked: {AUTO_UNPARK[name]} unparks it when it "
                    "runs (a few minutes)", f"bash scripts/studio_files.sh unpark {name}")
        elif st == "parked":
            rep.add(S, f"env {name}", FAIL, f"{name} (for {why}) is parked (scripts/studio_files.sh)",
                    f"bash scripts/studio_files.sh unpark {name}")
        elif st == "ok":
            rep.add(S, f"env {name}", PASS, f"{py} (for {why})")
        elif gpu and auto:
            rep.add(S, f"env {name}", WARN, f"{name} (for {why}) is not installed here: {AUTO_UNPARK[name]} (job.json "
                    "after) installs it when it runs (again on every job copy): install it once on the Studio", setup)
        elif gpu:
            rep.add(S, f"env {name}", FAIL, f"{name} (for {why}) is not installed here", setup)
        else:
            rep.add(S, f"env {name}", SKIP, f"{name} (for {why}): installed on the GPU machine; check there with "
                    "--target gpu", setup)
    if gpu and "ComfyUI" in ctx.needs_envs:
        realism = _mod("realism")
        sec = realism.section(ctx.spec or {})
        comfy = realism._find_tool("ComfyUI") or os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "ComfyUI")
        model = sec.get("model") or realism.DEFAULTS.get("model")
        info = realism.MODELS.get(model, {})
        md = os.path.join(comfy, "models")
        have = lambda sub, n: any(os.path.isfile(os.path.join(md, s, n)) for s in sub)  # noqa: E731
        miss = []
        if not os.path.isfile(os.path.join(comfy, "main.py")):
            miss.append(f"ComfyUI ({comfy})")
        if info and not any(have(("diffusion_models", "unet"), u) for u in info["unet"]):
            miss.append(f"unet {' or '.join(info['unet'])}")
        if not have(("text_encoders", "clip"), realism.CLIP):
            miss.append(realism.CLIP)
        if not have(("vae",), realism.VAE):
            miss.append(realism.VAE)
        auto = AUTO_UNPARK["ComfyUI"] in str((ctx.job or {}).get("after") or "")
        if miss and not auto:
            rep.add(S, "realism models", FAIL, f"missing: {short(miss, 4)}", TASK_ENVS["realism.py"][1])
        elif miss and env_status("ComfyUI")[0] == "parked":
            rep.add(S, "realism models", SKIP, "ComfyUI is parked: its models are checked once it is unparked "
                    "(post/realism.py auto)")
        elif miss:
            rep.add(S, "realism models", WARN, f"missing: {short(miss, 4)}: post/realism.py auto installs them when "
                    "it runs (tens of GB, again on every job copy): install them once on the Studio instead",
                    "bash scripts/prefetch_all.sh --only comfyui,wan")
        else:
            rep.add(S, "realism models", PASS, f"{comfy}: {model} weights, {realism.CLIP}, {realism.VAE}")
        lx = realism.ACCEL["lightx2v"]
        if (model in lx["models"] or model == "auto") and os.path.isfile(os.path.join(comfy, "main.py")) and \
                not have(("loras",), lx["lora"]):
            rep.add(S, "realism speed-up", WARN, f"no {lx['lora']}: the 14B models run 20 steps instead of 6 (~3x "
                    "slower)", "bash scripts/gpu_cloud_setup.sh --with-comfyui --with-wan-14b-fp8")


# tools that unpark (or install) their own environment when they run: when the job runs them (job.json "after"),
# a parked or missing env is a WARN, not a NO-GO
AUTO_UNPARK = {"ComfyUI": "realism.py auto"}


def check_disk(ctx, rep):
    S = "tools"
    need = frames_disk_gb(ctx)
    if ctx.target == "gpu" and not ctx.hw_arg:
        try:
            p = ctx.out_root if os.path.isdir(ctx.out_root) else ctx.base
            free, where = shutil.disk_usage(p).free / 1e9, f"free at {p}"
        except OSError:
            free, where = 0.0, "unknown"
    else:
        hw = ctx.machine()
        free, where = float(hw.get("disk_free_gb") or 0), f"free on the {hw.get('source', 'profile')} machine"
    st = FAIL if free and need > 0.9 * free else WARN if free and need > 0.5 * free else PASS
    rep.add(S, "disk (frames)", st, f"final + preview frames ~{need:.1f} GB, {free:.0f} GB {where}",
            "" if st == PASS else "free disk, or render with final_every 2 / fewer passes")
    if ctx.target == "laptop" and getattr(ctx, "bundle_size", None):
        d = os.path.dirname(ctx.bundle_target)
        while d and not os.path.isdir(d):
            d = os.path.dirname(d)
        free = shutil.disk_usage(d or "/").free / 1e9
        need = ctx.bundle_size / 1e9
        st = FAIL if need > 0.9 * free else PASS
        rep.add(S, "disk (bundle)", st, f"bundle ~{need:.1f} GB, {free:.0f} GB free at {d}", "" if st == PASS else "free disk")


# ====================================================================== 7. build
def blockers():
    e = os.environ.get("WORLDKIT_PREFLIGHT_BLOCKERS")
    return tuple(x.strip() for x in e.split(",") if x.strip()) if e else BLOCKERS


def build_cmd(ctx, shot, out_dir, blender):
    q = ctx.quality(shot, "final")
    env = dict(ctx.env_flags(), WORLDKIT_ALLOW_CPU="1", WORLDKIT_FINGERPRINT="1")
    cmd = [blender, "-b", "--python-exit-code", "1", "--python", os.path.join(REPO, "worldkit", "render.py"), "--",
           "build", ctx.resolve(shot["scene"]), out_dir, q] + [str(a) for a in shot.get("args") or []]
    if ctx.target == "laptop":
        cmd = [os.path.join(SCRIPTS, "blender_slot.sh"), "env"] + [f"{k}={v}" for k, v in env.items()] + cmd
        return cmd, None
    return cmd, dict(os.environ, **env)


def evaluate_build(ctx, rep, sid, out_dir, rc=0, log_tail=""):
    """Read one built shot's outputs: build result, sceneqa / worldqa / peopleqa, lookdev, class coverage,
    fingerprint, VRAM estimate. Separate from the build so tests can feed fake outputs."""
    S = "build"
    name = f"shot {sid}"
    meta, _ = load_json(os.path.join(out_dir, "scene.json"))
    if rc != 0 or not isinstance(meta, dict):
        rep.add(S, f"{name} build", FAIL, f"build failed (exit {rc}): {log_tail.strip()[-300:] or 'no scene.json'}",
                f"see {os.path.join(out_dir, 'build.log')}")
        return
    rep.add(S, f"{name} build", PASS, f"{meta.get('engine')} {meta.get('res')}, frames {meta.get('frame_start')}-"
            f"{meta.get('frame_end')}, built in {meta.get('build_s', '?')} s")
    block = blockers()
    rows = []
    found = []
    for f in ("sceneqa.json", "worldqa.json", "peopleqa.json"):
        d, _ = load_json(os.path.join(out_dir, f))
        if isinstance(d, dict):
            found.append(f)
            rows += [dict(r, _src=f) for r in d.get("issues") or [] if isinstance(r, dict)]
    if not found:
        rep.add(S, f"{name} sceneqa", WARN, "no sceneqa.json (WORLDKIT_SCENEQA=0, or it crashed: see build.log)", "")
    else:
        hard = [r for r in rows if r.get("kind") in block]
        soft = [r for r in rows if r.get("kind") not in block]
        fmt = lambda xs: short((f"{r.get('kind')} {r.get('object')}" + (f" @ {r['frame']}" if r.get("frame") is not None
                                                                         else "") for r in xs), 5)  # noqa: E731
        if hard:
            rep.add(S, f"{name} sceneqa", FAIL, f"{len(hard)} blocker(s): {fmt(hard)}",
                    "; ".join(sorted({str(r.get('hint'))[:90] for r in hard if r.get("hint")}))[:300])
        elif soft:
            rep.add(S, f"{name} sceneqa", WARN, f"{len(soft)} issue(s) ({', '.join(found)}): {fmt(soft)}", "")
        else:
            rep.add(S, f"{name} sceneqa", PASS, f"clean ({', '.join(found)})")
    log = ""
    for p in (os.path.join(out_dir, "build.log"), os.path.join(out_dir, "logs", "build.log")):
        if os.path.isfile(p):
            log = open(p, errors="replace").read()
            break
    ne = re.findall(r"lookdev: (\d+)/(\d+) materials calibrated[^\n]*?(?:; not evaluable: ([^\n]*))?$", log, re.M)
    if ne:
        bad = sorted({x.strip() for _, _, lst in ne for x in lst.split(",") if x.strip()})
        rep.add(S, f"{name} lookdev", WARN if bad else PASS,
                (f"not evaluable: {short(bad, 6)}" if bad else f"{ne[-1][0]}/{ne[-1][1]} materials calibrated"),
                "give them an image or a colour the palette can read" if bad else "")
    else:
        rep.add(S, f"{name} lookdev", SKIP, "no lookdev palette in this build", "")
    ci, _ = load_json(os.path.join(out_dir, "passes", "classes", "class_ids.json"))
    counts = (ci or {}).get("counts") if isinstance(ci, dict) else None
    if counts:
        tot = sum(v for v in counts.values() if _num(v))
        share = counts.get("other", 0) / tot if tot else 0
        st = FAIL if share > 0.5 else WARN if share > 0.2 else PASS
        rep.add(S, f"{name} class coverage", st, f"{100 * share:.0f} % of {tot} objects classed 'other'",
                "" if st == PASS else "name or tag the objects (worldkit/passes.py rules): continuity and realism "
                "masks need classes")
    else:
        rep.add(S, f"{name} class coverage", SKIP, "no class pass (job env WORLDKIT_PASSES=1)", "")
    fp, _ = load_json(os.path.join(out_dir, "fingerprint.json"))
    base = os.path.join(os.environ.get("WORLDKIT_PREFLIGHT_BASELINE") or os.path.join(ctx.base, "baseline"), f"{sid}.json")
    if not isinstance(fp, dict):
        rep.add(S, f"{name} fingerprint", WARN, "no fingerprint.json", "build with WORLDKIT_FINGERPRINT=1")
    elif os.path.isfile(base):
        old, _ = load_json(base)
        try:
            diff = _mod("worldkit.fingerprint").diff(old, fp)
        except Exception as e:                                   # noqa: BLE001
            diff = [f"cannot compare ({type(e).__name__}: {e})"]
        rep.add(S, f"{name} fingerprint", WARN if diff else PASS,
                f"differs from {base}: {short(diff, 4)}" if diff else f"identical to {base}",
                "expected after a scene change; otherwise a refactor changed the shot" if diff else "")
    else:
        rep.add(S, f"{name} fingerprint", PASS, f"{fp.get('objects')} objects, {fp.get('mesh_faces')} faces "
                "(no baseline to compare)")
    hw = ctx.machine()
    shot = next((s for s in ctx.shots if str(s.get("id")) == str(sid)), None)
    need, src = gpuplan.shot_need(meta, None, shot)
    if hw["gpus"] and meta.get("vram_estimate_mb"):
        budget = max(gpuplan.budget_mb(g) for g in hw["gpus"])
        st = FAIL if need > budget else WARN if need > 0.9 * budget else PASS
        lab = gpuplan.label_mb(shot)
        extra = f"; the manifest label says {lab / 1024:.1f} GB" if lab and need > 1.25 * lab else ""
        rep.add(S, f"{name} vram", FAIL if st == FAIL else (WARN if extra else st),
                f"~{need / 1024:.1f} GB per render ({src}) vs {budget / 1024:.1f} GB budget of a {hw['gpus'][0]['name']}"
                + extra, (ctx.job.get("vram_hints") or {}).get("textures", "lower the texture resolution")
                if st != PASS else ("raise the shot's vram_gb" if extra else ""))
    elif not meta.get("vram_estimate_mb"):
        rep.add(S, f"{name} vram", WARN, "the build wrote no VRAM estimate (not Cycles?)", "")


def check_build(ctx, rep, shots_arg):
    S = "build"
    if not shots_arg:
        rep.add(S, "headless build", SKIP, "not run", "add --build [A,B] for a CPU build + scene checks")
        return
    ids = ctx.shot_ids if shots_arg == "all" else [x for x in shots_arg.split(",") if x]
    unknown = [x for x in ids if x not in ctx.shot_ids]
    if unknown:
        rep.add(S, "headless build", FAIL, f"no shot {short(unknown)} (shots: {short(ctx.shot_ids)})", "")
        return
    bl = find_blender(ctx.target)
    if not bl:
        rep.add(S, "headless build", FAIL, "no Blender to build with", "bash scripts/setup.sh")
        return
    for sid in ids:
        shot = next(s for s in ctx.shots if str(s.get("id")) == sid)
        out_dir = os.path.join(ctx.job_out, "preflight", sid)
        os.makedirs(out_dir, exist_ok=True)
        cmd, env = build_cmd(ctx, shot, out_dir, bl)
        t = time.time()
        rc, out = run(cmd, env=env, cwd=ctx.base)
        with open(os.path.join(out_dir, "build.log"), "w") as fh:
            fh.write(out)
        print(f"   build {sid}: {'ok' if rc == 0 else f'FAILED ({rc})'} in {time.time() - t:.0f} s -> {out_dir}", flush=True)
        evaluate_build(ctx, rep, sid, out_dir, rc, out[-2000:])


# ====================================================================== main
def preflight(job, spec=None, target="laptop", build=None, out=None, tests=False, hw=None, use=None):
    """Run every check; returns (Report, ctx, path of PREFLIGHT.md)."""
    ctx = Ctx(job, spec, target, hw, use, out)
    rep = Report()
    steps = [("engine", lambda: check_engine(ctx, rep, tests)), ("code", lambda: check_code(ctx, rep)),
             ("job", lambda: check_job(ctx, rep))]
    if ctx.job:
        steps += [("plan", lambda: check_plan(ctx, rep)), ("reel", lambda: check_reel(ctx, rep)),
                  ("video", lambda: check_video(ctx, rep)), ("bundle", lambda: check_bundle(ctx, rep)),
                  ("tools", lambda: check_tools(ctx, rep)), ("build", lambda: check_build(ctx, rep, build))]
    for sec, fn in steps:
        try:
            fn()
        except Exception as e:                                   # noqa: BLE001  a check that crashes is a FAIL
            import traceback
            rep.add(sec, "preflight itself", FAIL, f"{type(e).__name__}: {e} "
                    f"({traceback.extract_tb(e.__traceback__)[-1].lineno})", "report this preflight bug")
    md_path = os.path.abspath(out) if out else os.path.join(ctx.job_out, "PREFLIGHT.md")
    meta = {"job": ctx.job_path, "spec": ctx.spec_path or "-", "target": target,
            "hardware": gpuplan.hw_line(ctx.hw) if ctx.hw else "-", "assets.use": "%s (%s)" % asset_use(ctx) if ctx.job
            else "-", "date": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w") as fh:
        fh.write(rep.markdown((ctx.job or {}).get("name", os.path.basename(job)), meta) + "\n")
    json_path = os.path.join(os.path.dirname(md_path), "preflight.json") \
        if os.path.basename(md_path) == "PREFLIGHT.md" else os.path.splitext(md_path)[0] + ".json"
    with open(json_path, "w") as fh:
        json.dump({"go": rep.go, "counts": rep.counts(), **meta, "checks": rep.rows}, fh, indent=1)
    return rep, ctx, md_path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="preflight.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", help="the video's job.json")
    ap.add_argument("--spec", help="reel.json (default: next to the job, or in its parent folder)")
    ap.add_argument("--target", choices=("laptop", "gpu"), default="laptop")
    ap.add_argument("--build", nargs="?", const="all", help="headless CPU build of these shots (A,B; default all)")
    ap.add_argument("--out", help="report path (default <job out>/PREFLIGHT.md); preflight.json goes next to it")
    ap.add_argument("--tests", action="store_true", help="also run the engine's pytest suite (~90 s)")
    ap.add_argument("--hw", help="hardware profile for the plan (scripts/gpuplan.py --profiles, or a JSON file)")
    ap.add_argument("--use", choices=("personal", "commercial"), help="override the video's assets.use")
    a = ap.parse_args(argv)
    rep, ctx, path = preflight(a.job, a.spec, a.target, a.build, a.out, a.tests, a.hw, a.use)
    c = rep.counts()
    for r in rep.rows:
        if r["status"] in (FAIL, WARN):
            print(f"{r['status']:4} {r['section']:>6} / {r['check']}: {r['reason'][:220]}"
                  + (f"\n     fix: {r['fix'][:200]}" if r["fix"] and r["status"] == FAIL else ""))
    print(f"\n{'GO' if rep.go else 'NO-GO'}: {c[PASS]} pass, {c[WARN]} warn, {c[FAIL]} fail, {c[SKIP]} skipped -> {path}")
    return 0 if rep.go else 1


if __name__ == "__main__":
    sys.exit(main())
