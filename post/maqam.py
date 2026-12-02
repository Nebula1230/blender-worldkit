"""Maqam scales, iqa'at (rhythm cycles) and melodic / rhythmic phrase generators (pure Python: no numpy).

    import maqam as mq
    mq.midi("hijaz", 62, 2)                      # degree 2 of Hijaz on D4 -> 66.0 (F#4); quarter tones are .5
    mq.midi("bayati", 62, 1)                     # 63.5 (E half-flat)
    mq.events("maqsum", ornaments=0.3, rng=random.Random(1))  # one cycle: [(beat, stroke, velocity)], D/T/k
    mq.phrases("bayati", 12.0, 20.0, beat=0.6, rng=random.Random(4), mode="taqsim")  # ney taqsim notes

Used by post/music.py (ney, oud, darbuka, frame_drum, sistrum layers) and any future period/regional score: a
scale is a list of cents above the tonic (any tuning, not only 12-TET), so a new tradition is a table entry.

Scales (MAQAMAT): cents per degree ascending (`up`) and, when it differs, descending (`down`); `ghammaz` is the
degree where the upper jins starts (the second resting note); `alter` overrides absolute degrees (Saba's diminished
octave). Degrees are integers, negative below the tonic, repeating every `period` cents (default 1200).
Rhythms (IQAAT): `beats` per cycle (quarter notes) and strokes [beat, stroke]: D = doum (low, centre of the head),
T = tek (rim), k = ka (soft tek, other hand), S = slap. Phrase generators are seeded (random.Random) and return plain
dicts, so the same seed gives the same notes on every machine.
"""
import math
import random

# ---------------------------------------------------------------------- scales
MAQAMAT = {
    # name: up (cents above the tonic, one octave), down (descending form), ghammaz (degree), mood
    "rast": {"up": [0, 200, 350, 500, 700, 900, 1050], "down": [0, 200, 350, 500, 700, 900, 1000], "ghammaz": 4,
             "mood": "proud, bright, majestic"},
    "bayati": {"up": [0, 150, 300, 500, 700, 800, 1000], "ghammaz": 3, "mood": "warm, earthy, calm"},
    "saba": {"up": [0, 150, 300, 400, 700, 800, 1000], "alter": {7: 1100}, "ghammaz": 2,
             "mood": "melancholy, grief"},
    "hijaz": {"up": [0, 100, 400, 500, 700, 800, 1000], "ghammaz": 3, "mood": "longing, desert, the 'Egyptian' colour"},
    "nahawand": {"up": [0, 200, 300, 500, 700, 800, 1100], "down": [0, 200, 300, 500, 700, 800, 1000], "ghammaz": 4,
                 "mood": "romantic, minor"},
    "kurd": {"up": [0, 100, 300, 500, 700, 800, 1000], "ghammaz": 3, "mood": "plaintive, dark"},
    "ajam": {"up": [0, 200, 400, 500, 700, 900, 1100], "ghammaz": 4, "mood": "festive, major"},
}


def scale(name, direction="up"):
    m = get(name)
    return list(m["down"] if direction == "down" and "down" in m else m["up"])


def get(name):
    try:
        return MAQAMAT[str(name).lower()]
    except KeyError:
        raise ValueError(f"maqam: unknown {name!r} (known: {', '.join(MAQAMAT)})") from None


def cents(name, degree, direction="up"):
    """Cents above the tonic of an integer degree (any octave)."""
    m = get(name)
    if degree in m.get("alter", {}):
        return float(m["alter"][degree])
    sc = scale(name, direction)
    o, d = divmod(int(degree), len(sc))
    return float(sc[d] + o * m.get("period", 1200))


def midi(name, tonic, degree, direction="up"):
    """Fractional MIDI note (quarter tones are x.5) of a degree above a MIDI tonic."""
    return tonic + cents(name, degree, direction) / 100.0


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def in_maqam(name, note, tonic, tol=1.0):
    """True when a MIDI value (fractional) is a degree of the maqam (either direction, any octave)."""
    c = (note - tonic) * 100.0
    m = get(name)
    pool = set(scale(name, "up")) | set(scale(name, "down")) | {v % 1200 for v in m.get("alter", {}).values()}
    return any(abs(((c - p) + 600) % 1200 - 600) <= tol for p in pool)


def stable(name):
    """Resting degrees: tonic, ghammaz, octave."""
    return sorted({0, get(name)["ghammaz"], 7})


# ---------------------------------------------------------------------- rhythms (iqa'at)
IQAAT = {
    # name: beats (quarter notes) per cycle, strokes [beat, stroke]
    "maqsum": {"beats": 4, "strokes": [[0, "D"], [0.5, "T"], [1.5, "T"], [2, "D"], [3, "T"]]},   # D T - T D - T -
    "baladi": {"beats": 4, "strokes": [[0, "D"], [0.5, "D"], [1.5, "T"], [2, "D"], [3, "T"]]},   # D D - T D - T -
    "saidi": {"beats": 4, "strokes": [[0, "D"], [0.5, "T"], [1.5, "D"], [2, "D"], [3, "T"]]},    # D T - D D - T -
    "masmoudi": {"beats": 8, "strokes": [[0, "D"], [1, "D"], [3, "T"], [4, "D"], [6, "T"]]},     # masmoudi kabir
    "wahda": {"beats": 4, "strokes": [[0, "D"], [2, "T"]]},                                      # sparse pulse
    "malfuf": {"beats": 2, "strokes": [[0, "D"], [0.75, "T"], [1.5, "T"]]},                      # fast 2/4
    "pulse": {"beats": 4, "strokes": [[0, "D"]]},                                                # one doum per bar
    # cinematic low-drum patterns (taiko-like ensembles in film scores)
    "epic": {"beats": 4, "strokes": [[0, "D"], [1.5, "k"], [2, "D"], [3, "D"]]},
    "epic_half": {"beats": 8, "strokes": [[0, "D"], [3, "k"], [4, "D"], [6, "D"], [7, "k"]]},
    "heartbeat": {"beats": 4, "strokes": [[0, "D"], [0.5, "k"]]},
}
VEL = {"D": 1.0, "T": 0.8, "k": 0.42, "S": 0.9}


def rhythm(name):
    try:
        return IQAAT[str(name).lower()]
    except KeyError:
        raise ValueError(f"maqam: unknown rhythm {name!r} (known: {', '.join(IQAAT)})") from None


def events(name, ornaments=0.0, grid=0.5, rng=None, accent_first=1.1):
    """One cycle of a rhythm: [(beat, stroke, velocity)], with ka ornaments filling empty `grid` slots with
    probability `ornaments` (0 = the bare skeleton). The skeleton is always kept."""
    r = rhythm(name)
    rng = rng or random.Random(0)
    out = [(float(b), s, VEL[s] * (accent_first if b == 0 else 1.0)) for b, s in r["strokes"]]
    taken = {round(b / grid) for b, _ in r["strokes"]}
    if ornaments > 0:
        for k in range(int(round(r["beats"] / grid))):
            if k not in taken and rng.random() < ornaments:
                out.append((k * grid, "k", VEL["k"] * rng.uniform(0.7, 1.1)))
    return sorted(out)


def fill(beats=1.0, kind="roll", rng=None):
    """A fill leading into a downbeat, over the last `beats` beats: [(beat from the fill start, stroke, vel)].
    roll: tek/ka sixteenths with a crescendo; triplet: eighth-note triplets; doum_run: doums closing the bar."""
    rng = rng or random.Random(0)
    out = []
    if kind == "triplet":
        n = max(1, int(round(beats * 3)))
        for i in range(n):
            out.append((i / 3.0, "T" if i % 3 == 0 else "k", 0.5 + 0.5 * (i + 1) / n))
    elif kind == "doum_run":
        n = max(2, int(round(beats * 4)))
        for i in range(n):
            out.append((i / 4.0, "D" if i >= n - 2 else ("T" if i % 2 == 0 else "k"), 0.55 + 0.45 * (i + 1) / n))
    else:
        n = max(2, int(round(beats * 4)))
        for i in range(n):
            out.append((i / 4.0, "T" if i % 2 == 0 else "k", 0.35 + 0.65 * ((i + 1) / n) ** 1.5))
    return [(b, s, round(v * rng.uniform(0.92, 1.0), 4)) for b, s, v in out]


# ---------------------------------------------------------------------- melodic phrases
def _pick(rng, weights):
    tot = sum(w for _, w in weights)
    x = rng.random() * tot
    for v, w in weights:
        x -= w
        if x <= 0:
            return v
    return weights[-1][0]


SHORT = [(0.5, 3), (0.75, 1), (1.0, 4), (1.5, 2)]
LONG = [(1.5, 2), (2.0, 3), (3.0, 2)]


def phrases(name, start, end, beat=0.6, rng=None, mode="taqsim", lo=-2, hi=9, density=1.0, rest=(0.9, 2.2),
            ornaments=0.5, quiet=None, final=True, first_rest=0.0):
    """Melodic phrases in a maqam between `start` and `end` (seconds) -> notes
    [{"t", "dur", "deg", "orn", "phrase"}] (orn: None | "turn" | "grace" | "mordent"; ornament notes are their own
    short entries). Degrees stay in [lo, hi].

    mode "taqsim": an improvisation's arc: low jins first, rising towards the ghammaz and the octave in the middle,
                   phrases ending on resting degrees, the last one a cadence (qafla) on the tonic.
    mode "sustain": long held notes on the resting degrees (tonic, ghammaz, fifth, octave), few ornaments.
    quiet(t) -> bool: when given, quick notes and ornaments only where it is True (gaps in the narration); under the
                   voice the line holds long notes, so the busiest moments fall in the gaps."""
    rng = rng or random.Random(0)
    gh = get(name)["ghammaz"]
    rests = [0, gh, 4, 7] if mode == "sustain" else [0, gh, 7]
    rests = [d for d in rests if lo <= d <= hi] or [0]
    is_quiet = (lambda t: True) if quiet is None else quiet
    out, t, k, deg = [], start + first_rest, 0, 0
    span = max(1e-6, end - start)
    while t < end - 2 * beat:
        u = (t - start) / span
        last = final and (end - t) < (7 * beat if mode == "taqsim" else 5 * beat)
        if mode == "sustain":
            centre = gh * math.sin(math.pi * min(1.0, u))
        else:
            centre = min(hi, (gh + 2.5) * math.sin(math.pi * min(1.0, u)) ** 0.8)
        goal = 0 if last else min(rests, key=lambda d: abs(d - centre) + rng.random() * 1.5)
        n = 1 if mode == "sustain" else max(2, int(round(rng.randint(3, 7) * density)))
        if mode == "sustain":
            deg = goal
        elif k == 0:
            deg = rng.choice([0, 0, 1, -1]) if lo <= -1 else rng.choice([0, 0, 1])
        notes = []
        for i in range(n):
            if i == n - 1:
                step_to = goal
            else:
                step = _pick(rng, [(1, 5), (-1, 4), (2, 1.2), (-2, 1.0), (0, 0.6)])
                bias = 1 if goal > deg else (-1 if goal < deg else 0)
                if bias and rng.random() < 0.35:
                    step = bias
                step_to = max(lo, min(hi, deg + step))
            q = is_quiet(t)
            if mode == "sustain":
                d = rng.choice([4.0, 5.0, 6.0]) * beat
            elif i == n - 1:
                d = _pick(rng, LONG) * beat * (1.6 if last else 1.0)
            else:
                d = _pick(rng, SHORT if q else LONG) * beat / max(0.5, density)
            # ornament before a long note, only where the narration leaves room
            if d >= 1.5 * beat and q and rng.random() < ornaments * (0.4 if mode == "sustain" else 1.0) \
                    and t + d < end:
                kind = _pick(rng, [("turn", 3), ("grace", 2), ("mordent", 2)])
                og = 0.12 * beat / 0.6
                if kind == "turn":
                    seq = [step_to + 1, step_to, step_to - 1]
                elif kind == "grace":
                    seq = [step_to + 1]
                else:
                    seq = [step_to, step_to + 1]
                for g in seq:
                    notes.append({"t": t, "dur": og, "deg": max(lo - 1, min(hi + 1, g)), "orn": kind, "phrase": k})
                    t += og
                    d -= og
            if t + d > end:
                d = end - t
            if d <= 0.05:
                break
            notes.append({"t": t, "dur": d, "deg": step_to, "orn": None, "phrase": k})
            deg = step_to
            t += d
        out += notes
        k += 1
        if last:
            break
        t += rng.uniform(*rest) * (1.0 if mode != "sustain" else 0.5)
    # the cadence (qafla) is guaranteed: when the window ran out before a closing phrase, the line still comes
    # home to the tonic (an added held tonic if there is room, else the last note resolves)
    main = [n for n in out if not n["orn"]]
    if final and main and main[-1]["deg"] != 0:
        tail = main[-1]["t"] + main[-1]["dur"]
        if end - tail >= beat:
            out.append({"t": tail, "dur": min(3 * beat, end - tail), "deg": 0, "orn": None, "phrase": main[-1]["phrase"]})
        else:
            main[-1]["deg"] = 0
            while out and out[-1]["orn"] and out[-1]["t"] > main[-1]["t"]:
                out.pop()
    return [dict(n, t=round(n["t"], 6), dur=round(n["dur"], 6)) for n in out]


def riff(name, start, end, beat=0.6, rhythm_name="maqsum", rng=None, lo=-7, hi=4, motif_len=4, change=2,
         tremolo_last=True):
    """An oud ostinato locked to a rhythm: doums play the low tonic, teks walk a short motif in the lower jins.
    -> notes [{"t", "dur", "deg", "stroke", "tremolo", "phrase"}]; a new motif every `change` cycles."""
    rng = rng or random.Random(0)
    r = rhythm(rhythm_name)
    cyc = r["beats"] * beat
    out, c, t0 = [], 0, start
    motif = []
    while t0 < end - 1e-6:
        if c % max(1, change) == 0:
            motif = [rng.choice([0, 1, 2, 3, 1, 2]) for _ in range(motif_len)]
        strokes = r["strokes"]
        j = 0
        for i, (b, s) in enumerate(strokes):
            t = t0 + b * beat
            if t >= end:
                break
            nb = strokes[i + 1][0] if i + 1 < len(strokes) else r["beats"]
            dur = (nb - b) * beat
            if s == "D":                                  # doums: low tonic, the tonic on alternate cycles
                deg = max(lo, min(hi, -7 if (c + i) % 2 == 0 else 0))
            else:
                deg = max(lo, min(hi, motif[j % len(motif)]))
                j += 1
            last = tremolo_last and i == len(strokes) - 1 and c % max(1, change) == max(1, change) - 1
            out.append({"t": round(t, 6), "dur": round(min(dur, end - t), 6), "deg": deg, "stroke": s,
                        "tremolo": bool(last), "phrase": c})
        c += 1
        t0 = start + c * cyc
    return out


def scale_walk(name, start, beat=0.4, lo=0, hi=7, end=None):
    """The maqam up (ascending form) and down (descending form), one note per `beat` (shortened to fit before
    `end`), the tonic held at the end: the ear test for a scale's intervals (quarter tones included)."""
    up = list(range(lo, hi + 1))
    seq = up + up[-2::-1]
    if end is not None:
        beat = min(beat, (end - start) / (len(seq) + 2))
    out, t = [], start
    for k, d in enumerate(seq):
        dur = beat * (3 if k == len(seq) - 1 else 1)
        out.append({"t": round(t, 6), "dur": round(dur, 6), "deg": d, "orn": None, "phrase": 0})
        t += dur
    return out
