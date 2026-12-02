"""Behaviours: a seeded state machine that turns a small spec into a sequence of crossfaded clip segments.

    from worldkit import behaviour as BH
    spec = {"start": "walk", "blend": 0.4,
            "states": {"walk": {"clips": ["motion/walk_a", "motion/walk_b"], "dur": [4, 8], "loop": True},
                       "stop": {"clips": ["motion/stand"], "dur": [1, 2]}},
            "next": {"walk": {"stop": 0.6, "walk": 0.4}, "stop": {"walk": 1.0}}}
    segs = BH.Behaviour(spec, seed=3).sequence(30.0)      # [Segment(state, clip, start, end, blend_in, ...)]
    BH.Behaviour(BH.PRESETS["wander"])                    # clips are "tag:..." queries: motionbank.resolve_spec

Pure Python (no Blender). A spec comes from YAML: per state its clips, a duration range in seconds ("dur": [a, b]
or one number), an optional "loop" (the clip loops over the segment) and "blend" (crossfade into that state);
"next" gives the transition probabilities. Consecutive segments overlap by the blend time (the crossfade).
transition_offset() picks where to enter the incoming clip so the feet do not swap during a crossfade.
"""
import random
from dataclasses import dataclass


@dataclass
class Segment:
    state: str
    clip: str
    start: float           # seconds
    end: float
    blend_in: float        # crossfade with the previous segment (0 for the first)
    blend_out: float       # crossfade with the next segment (0 for the last)
    loop: bool = False     # the clip loops over the segment

    @property
    def dur(self):
        return self.end - self.start


def _dur(st):
    d = st.get("dur", (2.0, 4.0))
    if isinstance(d, (int, float)):
        return float(d), float(d)
    return float(d[0]), float(d[1])


def validate(spec):
    """Errors in a behaviour spec (empty list = valid)."""
    errs = []
    if not isinstance(spec, dict):
        return ["behaviour spec must be a mapping"]
    states = spec.get("states") or {}
    if not states:
        errs.append("no states")
    if spec.get("start") not in states:
        errs.append(f"start state {spec.get('start')!r} is not a state")
    for name, st in states.items():
        if not isinstance(st, dict):
            errs.append(f"state {name!r}: must be a mapping")
            continue
        if not st.get("clips"):
            errs.append(f"state {name!r}: no clips")
        try:
            a, b = _dur(st)
            if a <= 0 or b < a:
                errs.append(f"state {name!r}: bad dur {st.get('dur')!r} (need 0 < a <= b)")
        except (TypeError, ValueError, IndexError):
            errs.append(f"state {name!r}: bad dur {st.get('dur')!r}")
        if float(st.get("blend", 0) or 0) < 0:
            errs.append(f"state {name!r}: negative blend")
    if float(spec.get("blend", 0) or 0) < 0:
        errs.append("negative blend")
    for src, nxt in (spec.get("next") or {}).items():
        if src not in states:
            errs.append(f"next: unknown state {src!r}")
        if not isinstance(nxt, dict) or not nxt:
            errs.append(f"next[{src!r}]: needs {{state: probability}}")
            continue
        for dst, p in nxt.items():
            if dst not in states:
                errs.append(f"next[{src!r}]: unknown state {dst!r}")
            if not isinstance(p, (int, float)) or p < 0:
                errs.append(f"next[{src!r}][{dst!r}]: bad probability {p!r}")
        tot = sum(p for p in nxt.values() if isinstance(p, (int, float)))
        if abs(tot - 1.0) > 0.01:
            errs.append(f"next[{src!r}]: probabilities sum to {tot:.3f}, not 1")
    return errs


class Behaviour:
    """A seeded state machine over a spec (see the module docstring). Raises ValueError on an invalid spec."""

    def __init__(self, spec, seed=0):
        errs = validate(spec)
        if errs:
            raise ValueError("behaviour: " + "; ".join(errs))
        self.spec, self.seed = spec, seed

    def _blend(self, state):
        st = self.spec["states"][state]
        return float(st.get("blend", self.spec.get("blend", 0.4)) or 0.0)

    def sequence(self, duration_s, min_last=0.5):
        """Segments covering [0, duration_s]: consecutive ones overlap by the blend time (crossfade), the first
        has blend_in 0 and the last blend_out 0. A remainder shorter than the blend + min_last is absorbed
        by the last segment instead of starting a sliver."""
        rng = random.Random(f"behaviour:{self.seed}")
        states, nxt = self.spec["states"], self.spec.get("next") or {}
        state, prev_clip, segs = self.spec["start"], None, []
        while True:
            st = states[state]
            clips = list(st["clips"])
            pool = [c for c in clips if c != prev_clip] if len(clips) > 1 else clips
            clip = rng.choice(pool)
            a, b = _dur(st)
            dur = rng.uniform(a, b)
            if segs:
                ov = min(self._blend(state), segs[-1].dur / 2, dur / 2)
                start = segs[-1].end - ov
                segs[-1].blend_out = ov
            else:
                ov, start = 0.0, 0.0
            seg = Segment(state, clip, start, start + dur, ov, 0.0, bool(st.get("loop", False)))
            segs.append(seg)
            if duration_s - seg.end < max(self._blend(state), 0.0) + min_last:
                seg.end = max(duration_s, seg.start + seg.blend_in)
                if seg.end > duration_s and len(segs) > 1:              # cannot fit: give it to the previous
                    segs.pop()
                    segs[-1].end, segs[-1].blend_out = duration_s, 0.0
                break
            prev_clip = clip
            choices = nxt.get(state) or {self.spec["start"]: 1.0}
            names = list(choices)
            state = rng.choices(names, weights=[float(choices[n]) for n in names])[0]
        return segs


def transition_offset(contacts_a, contacts_b, fps, search_s=0.5, cyclic=False):
    """Frame offset into clip b whose foot-contact pattern best matches the outgoing tail of clip a, so the
    feet do not swap during the crossfade. contacts_*: [(left_down, right_down)] per frame; contacts_a is the
    tail of a that plays during the crossfade (a[i] is compared with b[offset + i]). cyclic: b loops.
    Ties go to the smallest offset; 0 when there is nothing to compare."""
    if not contacts_a or not contacts_b:
        return 0
    nb = len(contacts_b)
    kmax = int(round(search_s * fps))
    if not cyclic:
        kmax = min(kmax, nb - 1)
    best, best_k = None, 0
    for k in range(kmax + 1):
        miss = cnt = 0
        for i, (la, ra) in enumerate(contacts_a):
            j = k + i
            if j >= nb:
                if not cyclic:
                    break
                j %= nb
            lb, rb = contacts_b[j]
            miss += (bool(la) != bool(lb)) + (bool(ra) != bool(rb))
            cnt += 2
        if not cnt:
            continue
        score = miss / cnt
        if best is None or score < best - 1e-12:
            best, best_k = score, k
    return best_k


def _p(states, nxt, start, blend=0.4):
    return {"start": start, "blend": blend, "states": states, "next": nxt}


# generic ready-made behaviours; clips are library tag queries ("tag:walk") resolved by motionbank.resolve_spec
PRESETS = {
    "wander": _p({"walk": {"clips": ["tag:walk"], "dur": [4, 10], "loop": True},
                  "stop": {"clips": ["tag:stop"], "dur": [1, 2.5]},
                  "look_around": {"clips": ["tag:look_around"], "dur": [2, 4]},
                  "idle": {"clips": ["tag:idle"], "dur": [2, 6], "loop": True}},
                 {"walk": {"walk": 0.4, "stop": 0.4, "look_around": 0.2},
                  "stop": {"look_around": 0.5, "idle": 0.3, "walk": 0.2},
                  "look_around": {"walk": 0.7, "idle": 0.3},
                  "idle": {"walk": 0.8, "look_around": 0.2}}, "walk"),
    "worker_cycle": _p({"work": {"clips": ["tag:work"], "dur": [6, 14], "loop": True},
                        "rest": {"clips": ["tag:rest"], "dur": [2, 5], "loop": True},
                        "wipe": {"clips": ["tag:wipe_brow"], "dur": [1.5, 3]}},
                       {"work": {"work": 0.3, "rest": 0.4, "wipe": 0.3},
                        "rest": {"work": 1.0},
                        "wipe": {"work": 0.7, "rest": 0.3}}, "work", blend=0.5),
    "haul": _p({"pull": {"clips": ["tag:haul"], "dur": [8, 16], "loop": True},
                "rest": {"clips": ["tag:rest"], "dur": [2, 4], "loop": True}},
               {"pull": {"pull": 0.6, "rest": 0.4}, "rest": {"pull": 1.0}}, "pull", blend=0.6),
    "stand_chat": _p({"idle": {"clips": ["tag:idle"], "dur": [2, 5], "loop": True},
                      "talk": {"clips": ["tag:talk"], "dur": [3, 8], "loop": True},
                      "gesture": {"clips": ["tag:gesture"], "dur": [1, 3]}},
                     {"idle": {"talk": 0.6, "gesture": 0.2, "idle": 0.2},
                      "talk": {"gesture": 0.4, "idle": 0.3, "talk": 0.3},
                      "gesture": {"talk": 0.6, "idle": 0.4}}, "idle", blend=0.3),
}
