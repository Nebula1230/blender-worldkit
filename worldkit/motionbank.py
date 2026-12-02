"""Motion banks: several clips per role, handed out so no two neighbours play the same clip at the same phase.

    from worldkit import motionbank as MB
    bank = MB.bank_from({"clips": ["motion/walk_a", "motion/walk_b"], "tags": ["walk", "tired"]})
    who = MB.assign({"p1": (0, 0), "p2": (1, 0), "p3": (9, 4)}, bank, seed=2)   # {id: (clip_ref, phase 0..1)}
    ok, why = MB.accept(motionqa.clip_stats(left, right, fps=30))                # quality gate into a bank
    task = MB.variant_task("walk", "a person walks forward", n=6)                # gpu_tasks entry (motiongen.sh)
    spec = MB.resolve_spec(behaviour.PRESETS["wander"])                          # "tag:walk" -> library refs

Pure Python (no Blender). A clip ref is a library ref ("motion/x" or "motion/x@3") or any string id the caller
understands (a CMU id, a motion folder name). The default tag search is worldkit.library.search(kind="motion").
"""
import math
import os
import random
import shlex

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STYLES = ("tired, dragging the feet", "energetic and brisk", "elderly, slow and careful", "carrying a heavy load",
          "relaxed and casual", "in a hurry", "cautious, glancing around", "proud and upright",
          "limping slightly", "slightly hunched", "swinging the arms widely", "with small light steps")


class Bank:
    """Clips of one role with their relative weights."""

    def __init__(self, role, refs, weights=None):
        refs = list(dict.fromkeys(refs))                 # unique, order kept
        if not refs:
            raise ValueError(f"motionbank: role {role!r} has no clips")
        w = [1.0] * len(refs) if weights is None else [float(x) for x in weights]
        if len(w) != len(refs) or any(x < 0 for x in w) or not sum(w):
            raise ValueError(f"motionbank: role {role!r}: weights {weights!r} do not fit {len(refs)} clips")
        s = sum(w)
        self.role, self.refs, self.weights = role, refs, [x / s for x in w]

    def __len__(self):
        return len(self.refs)

    def __repr__(self):
        return f"Bank({self.role!r}, {self.refs!r})"

    def pick(self, rng):
        return rng.choices(self.refs, weights=self.weights)[0]


def _library_search(tags):
    from . import library
    return [it.id for it in library.search(kind="motion", tags=list(tags))]


def bank_from(role_spec, search=None, role=None):
    """A Bank from a role spec: "clip" (one ref: a bank of one, as before), "clips" (list), "tags" (library
    tags, every motion carrying all of them) and optional "weights" (per ref of clip + clips, the tag hits get
    the mean weight). A plain string is one clip. search(tags) -> [refs] is injectable."""
    if isinstance(role_spec, str):
        return Bank(role or role_spec, [role_spec])
    search = search or _library_search
    role = role or role_spec.get("role") or role_spec.get("name") or "role"
    refs = []
    if role_spec.get("clip"):
        refs.append(role_spec["clip"])
    refs += list(role_spec.get("clips") or ())
    weights = role_spec.get("weights")
    n_explicit = len(refs)
    if role_spec.get("tags"):
        refs += [r for r in search(list(role_spec["tags"])) if r not in refs]
    if weights is not None:
        weights = list(weights)[:n_explicit]
        mean = sum(weights) / len(weights) if weights else 1.0
        weights += [mean] * (len(refs) - len(weights))
    return Bank(role, refs, weights)


def resolve_spec(spec, search=None, fallback=None):
    """A copy of a behaviour spec with every "tag:a,b" clip replaced by the library motions carrying those tags
    (search(tags) -> refs, injectable). A query with no hit uses fallback[tag query] when given, else stays as
    it is (logged "skipped") so the spec stays valid."""
    search = search or _library_search
    out = dict(spec)
    out["states"] = {}
    for name, st in spec.get("states", {}).items():
        st = dict(st)
        clips = []
        for c in st.get("clips", ()):
            if isinstance(c, str) and c.startswith("tag:"):
                hits = search([t.strip() for t in c[4:].split(",") if t.strip()])
                if not hits and fallback and c in fallback:
                    hits = [fallback[c]] if isinstance(fallback[c], str) else list(fallback[c])
                if not hits:
                    print(f"motionbank: {c} has no motion yet, skipped (kept as a query)")
                    hits = [c]
                clips += [h for h in hits if h not in clips]
            elif c not in clips:
                clips.append(c)
        st["clips"] = clips
        out["states"][name] = st
    return out


def assign(positions, bank, seed=0, radius=3.0, phases=8, jitter=0.2):
    """{id: (clip_ref, phase 0..1)} for agents at positions {id: (x, y)}: greedy, deterministic, and no two
    agents within `radius` share (clip, phase bucket) while the bank has enough clip x bucket pairs around
    them (then the least used pair nearby). Phases sit at bucket centres +- jitter/phases, so agents in
    different buckets differ by at least (1 - 2 * jitter) / phases."""
    rng = random.Random(f"motionbank:{seed}:{bank.role}")
    inv = 1.0 / radius
    r2 = radius * radius
    grid, out = {}, {}
    wmap = dict(zip(bank.refs, bank.weights))
    pairs = [(c, b) for c in bank.refs for b in range(phases)]
    for i in sorted(positions, key=lambda k: (str(type(k)), str(k))):
        x, y = positions[i][0], positions[i][1]
        gx, gy = math.floor(x * inv), math.floor(y * inv)
        used = {}
        for ax in (gx - 1, gx, gx + 1):
            for ay in (gy - 1, gy, gy + 1):
                for j in grid.get((ax, ay), ()):
                    px, py = positions[j][0], positions[j][1]
                    if (px - x) ** 2 + (py - y) ** 2 <= r2:
                        key = out[j][2]
                        used[key] = used.get(key, 0) + 1
        least = min(used.get(p, 0) for p in pairs)
        cands = [p for p in pairs if used.get(p, 0) == least]
        clip, bucket = rng.choices(cands, weights=[wmap[c] or 1e-9 for c, _ in cands])[0]
        phase = ((bucket + 0.5 + rng.uniform(-jitter, jitter)) / phases) % 1.0
        out[i] = (clip, phase, (clip, bucket))
        grid.setdefault((gx, gy), []).append(i)
    return {i: (c, p) for i, (c, p, _) in out.items()}


def accept(stats, max_skate_cm_s=3.0, max_penetration_cm=2.0, min_contact_ratio=0.0):
    """Quality gate for a clip entering a bank (stats from motionqa.clip_stats): (ok, reasons)."""
    why = []
    for key, lim in (("skate_cm_s", max_skate_cm_s), ("penetration_cm", max_penetration_cm)):
        v = stats.get(key)
        if v is None:
            why.append(f"{key} missing")
        elif v > lim:
            why.append(f"{key} {v:.2f} > {lim}")
    if min_contact_ratio:
        for side in ("l", "r"):
            v = stats.get(f"contact_ratio_{side}", 0.0)
            if v < min_contact_ratio:
                why.append(f"contact_ratio_{side} {v:.2f} < {min_contact_ratio}")
    return not why, why


def variant_prompts(role, base_prompt, n=6, seed=0):
    """n text-to-motion prompts: base_prompt with a style (tired, energetic, elderly, heavy load, relaxed...);
    past len(STYLES) two styles are combined. Deterministic for (role, seed)."""
    rng = random.Random(f"variants:{role}:{seed}")
    styles = list(STYLES)
    rng.shuffle(styles)
    out = [f"{base_prompt}, {s}" for s in styles[:n]]
    k = 0
    while len(out) < n:
        a, b = rng.sample(STYLES, 2)
        p = f"{base_prompt}, {a}, {b}"
        if p not in out or k > 50 * n:
            out.append(p)
        k += 1
    return out


def variant_names(role, n):
    return [f"{role}_v{i + 1:02d}" for i in range(n)]


def variant_task(role, base_prompt, n=6, out_dir=None, seed=0, backend="kimodo", seconds=5, repo=None,
                 vram_gb=8):
    """A job.py gpu_tasks entry generating n style variants with scripts/motiongen.sh (motion folders
    <out_dir or $WORLDKIT_MOTIONS>/<role>_vNN, see variant_names). repo: the engine path on the GPU machine
    (default "${WORLDKIT_REPO:-<this engine>}")."""
    repo = repo or '"${WORLDKIT_REPO:-%s}"' % ENGINE
    env = f"WORLDKIT_MOTIONS={shlex.quote(str(out_dir))} " if out_dir else ""
    cmds = [f"{env}bash {repo}/scripts/motiongen.sh {shlex.quote(p)} {name} --backend {backend} "
            f"--seconds {seconds} --seed {seed + i + 1}"
            for i, (p, name) in enumerate(zip(variant_prompts(role, base_prompt, n, seed), variant_names(role, n)))]
    return {"id": f"motiongen_{role}", "cmd": " && ".join(cmds), "vram_gb": vram_gb}
