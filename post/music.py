#!/usr/bin/env python3
"""Synthesised score for a reel, from the spec's "music" section: chords (pad, arp, bass...) or maqam music (ney,
oud, darbuka, frame drum, sistrum, reed drone), CC0 recordings when the sound library has them, an optional AI bed.

    music.py [render] [--spec reel.json] [--out OUT/music_pad.wav] [--keep-dry] [--stems] [--library]
    music.py demos    [--spec reel.json] [--out OUT/music_demos] [--library]   one short file per instrument / rhythm
    music.py check    [--spec reel.json]                                       loudness, peaks, silences, voice room
    --variant NAME    any command on the spec's "music_alternatives": {NAME: {...}} instead of "music"
                      (-> OUT/music_pad_NAME.wav, OUT/music_stems_NAME/; the reel's credits stay untouched)

Reads OUT/timeline.json (run `reelcut.py timeline` first) and OUT/voice_lines.json when present (the narration's
real phrase times: layers with "voice_duck" play softer under the voice, fills and ornaments go in its gaps). Every
time is a time expression ("shot", "shot.end", "shot+0.3", "end-2.5"; see reelspec.py), so the score follows the edit.
Needs numpy: if this Python lacks it, re-runs itself with $REEL_PYTHON / spec tools.python.

"music": {
  "style": "ancient_egypt",                            optional preset (musicstyles.py): tempo, maqam, layers, master
  "seed": 29, "sr": 48000, "bpm": 108, "start": 0, "chord_bars": 2,
  "maqam": {"tonic": 62, "name": "hijaz", "changes": [["today", "saba"]]},   modal layers (maqam.py; quarter tones)
  "progression": [{"name": "Dm9", "bass": 26, "pad": [50, 53, 57, 64], "arp": [62, 65, 69, 72]}, ...],  (MIDI notes)
  "ending": {"at": "today", "chord": {...}},           optional: the last chord from "at" to the end
  "curves": {"pad": [[0, 0.5], ["quarry", 0.8], ...]}, named gain curves, linear between keys
  "silences": [["land-0.35", "land+0.02"]],            hard silences (notes and strokes skipped, output muted)
  "silence_fade": 0.05,
  "harmony": {"chords": [[0, 2, 4], [1, 3, 5]], "bars": 2, "changes": [["white", [[0, 2, 4]]]]},  modal chords (degrees)
  "layers": [{"type": "pad" | "drone" | "arp" | "bass" | "ticks" | "hit" | "shimmer" | "riser" | "sample"
                      | "ney" | "oud" | "darbuka" | "frame_drum" | "sistrum" | "bed"
                      | "strings" | "choir" | "harp" | "duduk" | "taiko", "id": ..., ...}],  in order
  "master": {"peak": 0.8, "lowpass": 4200, "highpass": 40, "reverb": {"ir": "...wav", "wet": 0.45},
             (or "reverb": {"hall": {"rt60": 2.4, "predelay": 0.025}, "wet": 0.3}: a warm hall built procedurally)
             "fade_out": 2.5, "loudness": {"I": -24, "TP": -5, "LRA": 9}},
  "ai_bed": {"prompt": "...", "backend": "stable-audio"}   input of post/musicgen.py (GPU, non-commercial only)
}
Layer parameters (and defaults) are in LAYER below. The chord layers share one seeded random generator (a spec
always renders the same audio); every other layer has its own stream, so adding one leaves the rest bit-identical.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reelspec import REPO, Spec, clock  # noqa: E402
import maqam  # noqa: E402
import musicstyles  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

_MELODIC = {"from": None, "to": None, "sections": None, "maqam": None, "octave": 1, "lo": -2, "hi": 9,
            "density": 1.0, "rest": [0.9, 2.2], "ornaments": 0.5, "in_gaps": True, "final": True, "beat_scale": 1.0,
            "voice_duck": 1.0, "pan": 0.5, "min_gain": 0.01, "samples": None}
_DRUM = {"from": None, "to": None, "rhythm": "maqsum", "patterns": [], "ornaments": 0.2, "grid": 0.5,
         "fills": None, "fill_beats": 1.0, "fill_kind": "roll", "fill_level": 0.9, "fills_in_gaps": True,
         "accents": None, "accent_level": 1.35, "sync": "cuts", "humanize": 0.006, "gain_jitter": 0.12,
         "pan": 0.5, "spread": 0.08, "variants": 6, "voice_duck": 1.0, "min_gain": 0.01, "samples": None,
         "beat_scale": 1.0}
_PAD = {"from": None, "to": None, "octave": -1, "chords": None, "bars": None, "changes": None, "maqam": None,
        "attack": 1.5, "release": 1.8, "xfade": 1.2, "voices": 5, "detune": 9.0, "voice_duck": 1.0, "pan": 0.5,
        "bass": False}

LAYER = {
    "pad": {"curve": "pad", "level": 0.045, "partials": 6, "rolloff": 1.3, "xfade": 1.0,
            "lfo": {"rate": 0.07, "spread": 0.03, "depth": 0.2}, "detune": [[-6, 0.85], [0, 0.5], [6, 0.15]]},
    # timbre "sine" (default) or "arghul" (double-reed drone, musicinst.reed_drone); "rel": [[semitones from the
    # maqam tonic, weight]] instead of absolute "notes"; "reed": reed_drone overrides
    "drone": {"curve": "pad", "curve_scale": 1.3, "level": 0.05, "notes": [[26, 1.0, 0.0], [38, 0.4, 1.0]],
              "timbre": "sine", "rel": None, "reed": {}, "voice_duck": 1.0},
    "arp": {"curve": "arp", "pattern": [0, 2, 1, 2, 3, 2, 1, 2], "step": 0.5, "level": 0.24, "tau": 0.24, "attack": 0.012,
            "partials": 4, "decay": 0.68, "stretch": 0.0007, "length": 1.1, "accents": [1.0, 0.8, 0.62], "pan": [0.3, 0.7],
            "echoes": [[0, 1], [0.75, 0.38], [1.5, 0.16], [2.25, 0.07]], "until": None, "min_gain": 0.01},
    "bass": {"curve": "bass", "hits": [[0, 1.0], [2, 0.35]], "level": 0.13, "attack": 0.12, "decay": 0.9, "length": 1.6,
             "harmonics": [[1, 1.0], [2, 0.35]], "min_gain": 0.01},
    "ticks": {"from": None, "to": None, "ramp": None, "rate": [3, 15], "freq": 3100, "decay": 0.004, "length": 0.03,
              "level": 0.06, "gain": [0.5, 1.0], "pan": [0.25, 0.75]},
    "hit": {"at": None, "notes": [[26, 1.0], [38, 0.5], [45, 0.25]], "decay": 1.2, "length": 3.5, "level": 0.5, "pan": 0.5},
    "shimmer": {"from": None, "to": None, "fade_in": 1.5, "fade_out": 2.0, "notes": [86, 89, 93, 98], "level": 0.028,
                "trem_rate": [0.15, 0.3], "trem_depth": 0.5, "pan": [0.2, 0.8]},
    "riser": {"from": None, "to": None, "level": 0.10, "power": 2.2, "cutoff": [0.004, 0.12], "right": 0.9},
    # recorded CC0 samples from the sound library (sfx.py sources), on the tempo grid and in the key:
    #   mode "hits":  per bar, [beat, level] (percussion)      mode "notes": a pattern on the chord's notes (plucked)
    #   mode "loop":  the sample looped per chord, re-pitched to the chord's bass (+ 12 * octave) (drones)
    "sample": {"sound": None, "mode": "hits", "curve": None, "level": 0.5, "hits": [[0, 1.0]], "pattern": [0, 1, 2, 1],
               "step": 1.0, "notes": "arp", "octave": 0, "from": None, "to": None, "pan": 0.5, "spread": 0.0,
               "pitch_jitter": 0.0, "gain_jitter": 0.0, "min_gain": 0.01, "root": None,
               "root_regex": r"_([A-G]#?)(-?\d)_", "xfade": 0.5},
    # ---- maqam layers (maqam.py phrases/rhythms, musicinst.py voices). "sections": [{from, to, ...overrides}]
    # play several passages with one instrument; "maqam" fixes the maqam (default: the score's maqam at each note);
    # "samples": {"sound": name} uses CC0 recordings of that library sound when they exist (else synthesis).
    # ney: breathy reed flute. mode taqsim (improvised arc in the maqam) | sustain (long resting notes) | scale
    "ney": {**_MELODIC, "curve": "ney", "mode": "taqsim", "level": 0.11, "timbre": {}},
    # oud: Karplus-Strong double course + wooden body. mode riff (ostinato on a rhythm) | phrases (taqsim-like)
    "oud": {**_MELODIC, "curve": "oud", "mode": "riff", "octave": -1, "lo": -7, "hi": 4, "rhythm": "maqsum",
            "motif_len": 4, "change": 2, "level": 0.16, "tremolo": 14.0, "tremolo_min": 0.9, "tremolo_last": True,
            "ring": 0.35, "body": True, "density": 1.6, "ornaments": 0.3},
    # darbuka / frame drum: an iqa' per cycle (patterns [[time, name]] switch it), ka ornaments, fills before
    # `fills` times ("cuts" = every shot change, only a pickup when the narration leaves no room unless fills_in_gaps
    # is false; "gaps" = a fill filling each gap of the narration, answering the voice), big doums
    # at `accents`; sync "cuts" restarts the cycle on each cut so the doum lands on the picture change
    "darbuka": {**_DRUM, "curve": "drums", "level": 0.30},
    "frame_drum": {**_DRUM, "curve": "frame", "rhythm": "wahda", "level": 0.34, "ornaments": 0.0},
    # sistrum: metal jingles: hits per bar [[beat, level]], accents (times or "cuts"), rolls [[from, to]]
    "sistrum": {"curve": "sistrum", "from": None, "to": None, "hits": [], "accents": None, "accent_level": 1.3,
                "rolls": [], "roll_rate": 11.0, "level": 0.07, "pan": 0.6, "spread": 0.2, "variants": 8,
                "pitch_jitter": 0.6, "voice_duck": 1.0, "min_gain": 0.01, "samples": None},
    # ---- cinematic layers (style "ancient_egypt_epic"). The modal harmony is the score's "harmony":
    # {"chords": [[maqam degrees]...], "bars": 2, "changes": [[time, [[degrees]...]]]} (a layer may give its own).
    # strings / choir: sustained ensembles on the chords (crossfaded), choir "vowel" a|o|u|e|i
    "strings": {**_PAD, "curve": "strings", "level": 0.22, "bass": True},
    "choir": {**_PAD, "curve": "choir", "octave": 0, "level": 0.16, "vowel": "a", "voices": 6, "detune": 12.0,
              "attack": 2.0},
    # harp: arpeggios on the chord: pattern = indices into the chord's tones, continuing up by octaves
    "harp": {"curve": "harp", "from": None, "to": None, "sections": None, "pattern": [0, 1, 2, 3, 4, 5, 4, 3],
             "step": 0.5, "octave": 0, "ring": 3.0, "level": 0.22, "accent": 1.25, "thin_under_voice": True,
             "voice_duck": 0.8, "pan": [0.3, 0.75], "chords": None, "bars": None, "changes": None, "maqam": None,
             "min_gain": 0.01},
    # duduk: double-reed lead (same phrase engine as the ney: taqsim / sustain / scale, sections, maqam)
    "duduk": {**_MELODIC, "curve": "lead", "mode": "taqsim", "octave": 0, "lo": -3, "hi": 7, "level": 0.12,
              "density": 0.7, "rest": [1.0, 2.4], "timbre": {}},
    # taiko: cinematic low drum on "epic" / "epic_half" / "heartbeat" (or any iqa')
    "taiko": {**_DRUM, "curve": "taiko", "rhythm": "epic_half", "level": 0.5, "ornaments": 0.0},
    # bed: an audio file mixed under the layers (e.g. post/musicgen.py's AI bed). Its <file>.json sidecar gives the
    # licence; a non-commercial one plays only with WORLDKIT_ALLOW_NONCOMMERCIAL=1. "{out}" = the spec's out dir
    "bed": {"file": None, "at": 0, "curve": None, "level": 0.5, "fade_in": 1.0, "fade_out": 2.0, "voice_duck": 1.0,
            "required": False},
}
SYNTH_LICENCE = "procedural (post/music.py; CC0)"
MASTER = {"peak": 0.8, "lowpass": 4200, "highpass": 40, "reverb": None, "fade_out": 2.5,
          "loudness": {"I": -24, "TP": -5, "LRA": 9}}


def hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


class Score:
    def __init__(self, spec, tl, music=None, voice=True):
        self.S = spec
        self.M = musicstyles.expand(music if music is not None else spec.d["music"])
        M = self.M
        self.tl = tl
        self.at = clock(tl, spec.voice_lines(), spec.d.get("marks"))
        self.SR = M.get("sr", 48000)
        self.LOOP = spec.loop_tail() if hasattr(spec, "loop_tail") else 0.0
        self.TOTAL = tl["total"] + self.LOOP              # a loop renders past the end: the tail folds onto the start
        self.N = int(self.TOTAL * self.SR)
        self.t = np.arange(self.N) / self.SR
        self.L, self.R = np.zeros(self.N), np.zeros(self.N)
        self.seed = M.get("seed", 29)
        self.rng = np.random.default_rng(self.seed)
        self.BEAT = 60 / M.get("bpm", 100)
        self.T0 = float(self.at(M.get("start", 0.0)))
        self.BAR = 4 * self.BEAT
        self.CH = M.get("chord_bars", 2) * self.BAR
        mq = M.get("maqam") or {}
        mq = {"name": mq} if isinstance(mq, str) else mq
        self.TONIC = float(mq.get("tonic", 62))
        self.MQ = sorted([(0.0, mq.get("name", "hijaz"))] + [(float(self.at(a)), n) for a, n in mq.get("changes", [])],
                         key=lambda x: x[0])
        for _, n in self.MQ:
            maqam.get(n)                                  # unknown names fail here, not mid-render
        if "progression" in M:
            self.PROG = [self.chord(c) for c in M["progression"]]
        else:                                             # modal score: one "chord" on the maqam (tonic, fifth)
            name, T = self.MQ[0][1], self.TONIC
            self.PROG = [(T - 36, [T - 24, T - 17, T - 12],
                          [maqam.midi(name, T, d) for d in (0, 2, 4, 7)])]
        end = M.get("ending")
        self.E = self.at(end["at"]) if end else self.TOTAL
        self.END = self.chord(end["chord"]) if end else None
        self.SIL = [(self.at(a), self.at(b)) for a, b in M.get("silences", [])]
        self.curves = {}
        for k, v in M.get("curves", {}).items():          # keys must stay in time order (np.interp would not say)
            xs = [float(self.at(a)) for a, _ in v]
            bad = [(v[i][0], v[i + 1][0]) for i in range(len(xs) - 1) if xs[i + 1] < xs[i] - 1e-9]
            if bad:
                sys.exit(f"music: curve {k!r} goes back in time at {bad[0][0]!r} -> {bad[0][1]!r} "
                         f"({xs[[a for a, _ in v].index(bad[0][0])]:.2f} s > "
                         f"{xs[[a for a, _ in v].index(bad[0][1])]:.2f} s): reorder its keys")
            self.curves[k] = self.curve(v)
        self.lib = None
        self.use_voice = voice
        self._speech, self._spk = None, None
        self.credits = {}                                 # instrument -> credit row (synthesised voices, beds)
        self.events = []                                  # (layer, time, kind) of placed notes/strokes: check()
        self.variant = None                               # "music_alternatives" key rendered (None = "music")

    @staticmethod
    def chord(c):
        return (c["bass"], c["pad"], c["arp"])

    def curve(self, kp):
        x, y = zip(*[(self.at(a), v) for a, v in kp])
        return np.interp(self.t, x, y)

    def gain(self, name):
        if name is None:
            return np.ones(self.N)
        if name not in self.curves:
            sys.exit(f"music: no curve {name!r} (curves: {', '.join(self.curves)})")
        return self.curves[name]

    def silent(self, x):
        return any(a <= x < b for a, b in self.SIL)

    def chord_at(self, x):
        if self.END is not None and x >= self.E:
            return self.END
        return self.PROG[int(max(0, x - self.T0) // self.CH) % len(self.PROG)]

    def add(self, sig, start, pan):
        i = int(start * self.SR)
        j = min(self.N, i + len(sig))
        if j <= i:
            return
        self.L[i:j] += sig[:j - i] * np.sqrt(1 - pan)
        self.R[i:j] += sig[:j - i] * np.sqrt(pan)

    # ------------------------------------------------------------------ layers
    def pad(self, p):
        """Detuned saw-like voices on the chord voicing, crossfaded at each chord change."""
        t, SR, N, rng, g = self.t, self.SR, self.N, self.rng, self.gain(p["curve"])
        E, TOTAL, CH, T0 = self.E, self.TOTAL, self.CH, self.T0
        h = p["xfade"] / 2
        edges = [T0 + k * CH for k in range(int(TOTAL // CH) + 2) if T0 + k * CH < E] + [E]
        segs = list(zip(edges[:-1], edges[1:])) + ([(E, TOTAL)] if self.END is not None else [])
        lf = p["lfo"]
        for a, b in segs:
            _, voicing, _ = self.chord_at((a + b) / 2)
            lo, hi = max(0, int((a - h) * SR)), min(N, int((b + h) * SR))
            tt = t[lo:hi]
            e = np.clip((tt - (a - h)) / p["xfade"], 0, 1) * np.clip(((b + h) - tt) / p["xfade"], 0, 1)
            e = np.sin(e * np.pi / 2) ** 2
            for j, n in enumerate(voicing):
                f0 = hz(n)
                lfo = 1 + lf["depth"] * np.sin(2 * np.pi * (lf["rate"] + lf["spread"] * j) * tt + rng.uniform(0, 6.28))
                for det, pan in p["detune"]:
                    f = f0 * 2 ** (det / 1200)
                    ph = rng.uniform(0, 6.28)
                    s = sum(np.sin(2 * np.pi * f * k * tt + ph * k) / k ** p["rolloff"]
                            for k in range(1, p["partials"] + 1)) * p["level"] * lfo * e
                    self.L[lo:hi] += s * np.sqrt(1 - pan) * g[lo:hi]
                    self.R[lo:hi] += s * np.sqrt(pan) * g[lo:hi]

    def drone(self, p, idx=0):
        """Low sustained notes ([midi, weight, phase]) under the curve (x curve_scale, clipped to 1).
        timbre "arghul": a double-reed drone (musicinst.reed_drone); "rel": notes relative to the maqam tonic."""
        if p.get("timbre", "sine") == "sine" and not p.get("rel"):
            t = self.t
            w = 0
            for n, a, ph in p["notes"]:
                w = w + a * np.sin(2 * np.pi * hz(n) * t + ph)
            dr = w * p["level"] * np.clip(self.gain(p["curve"]) * p["curve_scale"], 0, 1)
            self.L += dr
            self.R += dr
            return
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        notes = [[self.TONIC + r, a] for r, a in p["rel"]] if p.get("rel") else [[n, a] for n, a, *_ in p["notes"]]
        w = np.zeros(self.N)
        for n, a in notes:
            if p["timbre"] == "arghul":
                s = mi.reed_drone(hz(n), self.TOTAL, self.SR, rng, **(p.get("reed") or {}))
            else:
                s = np.sin(2 * np.pi * hz(n) * self.t + rng.uniform(0, 6.28))
            w[:len(s)] += a * s[:self.N]
        dr = w * p["level"] * np.clip(self.gain(p["curve"]) * p["curve_scale"], 0, 1) * self.duck(p)
        self.L += dr * 0.97
        self.R += dr
        self.credit(f"drone ({p['timbre']})")

    def arp(self, p):
        """Soft plucks on the chord's arp notes (pattern indices), ping-pong panned, with echoes in beats."""
        SR, N, BEAT, T0 = self.SR, self.N, self.BEAT, self.T0
        g = self.gain(p["curve"])
        until = self.at(p["until"]) if p.get("until") is not None else self.E
        pl = np.arange(int(p["length"] * SR)) / SR

        def pluck(f):
            env = np.minimum(pl / p["attack"], 1) * np.exp(-pl / p["tau"])
            return sum((p["decay"] ** (k - 1)) * np.sin(2 * np.pi * f * k * pl * (1 + p["stretch"] * k))
                       for k in range(1, p["partials"] + 1)) * env

        pat, (a_bar, a_even, a_odd), (pan_odd, pan_even) = p["pattern"], p["accents"], p["pan"]
        k, x = 0, T0
        while x < until:
            i = min(int(x * SR), N - 1)
            ga = g[i]
            if ga > p["min_gain"]:
                n = self.chord_at(x)[2][pat[k % len(pat)]]
                acc = a_bar if k % len(pat) == 0 else (a_even if k % 2 == 0 else a_odd)
                v = pluck(hz(n)) * p["level"] * ga * acc
                pan = pan_odd if k % 2 else pan_even
                for q, (d, fb) in enumerate(p["echoes"]):
                    if not self.silent(x + d * BEAT):
                        self.add(v * fb, x + d * BEAT, pan if q % 2 == 0 else 1 - pan)
            k += 1
            x = T0 + k * BEAT * p["step"]

    def bass(self, p):
        """Heartbeat on the chord root: hits at [beat offset, level] in every bar."""
        SR, N, BEAT, BAR, T0, TOTAL = self.SR, self.N, self.BEAT, self.BAR, self.T0, self.TOTAL
        gc = self.gain(p["curve"])
        bl = np.arange(int(p["length"] * SR)) / SR
        for b in range(int(TOTAL / BAR) + 1):
            for off, lvl in p["hits"]:
                x = T0 + b * BAR + off * BEAT
                if x >= TOTAL or self.silent(x):
                    continue
                g = gc[min(int(x * SR), N - 1)]
                if g < p["min_gain"]:
                    continue
                f = hz(self.chord_at(x)[0])
                env = np.minimum(bl / p["attack"], 1) * np.exp(-bl / p["decay"])
                w = 0
                for hm, a in p["harmonics"]:
                    w = w + a * np.sin((2 * hm) * np.pi * f * bl)
                self.add(w * env * p["level"] * g * lvl, x, .5)

    def ticks(self, p):
        """Random clicks whose rate ramps from rate[0] to rate[1] across `ramp` (default from..to)."""
        SR, rng = self.SR, self.rng
        a, b = self.at(p["from"]), self.at(p["to"])
        r0, r1 = (self.at(p["ramp"][0]), self.at(p["ramp"][1])) if p.get("ramp") else (a, b)
        cl = np.arange(int(p["length"] * SR)) / SR
        click = np.sin(2 * np.pi * p["freq"] * cl) * np.exp(-cl / p["decay"]) * p["level"]
        x = a
        while x < b:
            rate = p["rate"][0] + (p["rate"][1] - p["rate"][0]) * (x - r0) / (r1 - r0)
            self.add(click * rng.uniform(*p["gain"]), x, rng.uniform(*p["pan"]))
            x += rng.exponential(1 / rate)

    def hit(self, p):
        """Deep decaying chord ([midi, weight]) at one time."""
        hl = np.arange(int(p["length"] * self.SR)) / self.SR
        w = 0
        for n, a in p["notes"]:
            w = w + a * np.sin(2 * np.pi * hz(n) * hl)
        self.add(w * np.exp(-hl / p["decay"]) * p["level"], self.at(p["at"]), p["pan"])

    def shimmer(self, p):
        """High sine notes with slow tremolo, faded in from `from` and out towards `to`."""
        t, rng = self.t, self.rng
        a, b = self.at(p["from"]), self.at(p["to"])
        sh = np.clip((t - a) / p["fade_in"], 0, 1) * np.clip((b - t) / p["fade_out"], 0, 1)
        for n in p["notes"]:
            f = hz(n)
            tw = 1 + p["trem_depth"] * np.sin(2 * np.pi * rng.uniform(*p["trem_rate"]) * t + rng.uniform(0, 6.28))
            s = p["level"] * np.sin(2 * np.pi * f * t) * tw * sh
            q = rng.uniform(*p["pan"])
            self.L += s * np.sqrt(1 - q)
            self.R += s * np.sqrt(q)

    def riser(self, p):
        """Noise through a one-pole low-pass that opens up, rising in level from `from` to `to`."""
        SR = self.SR
        i, j = int(self.at(p["from"]) * SR), int(self.at(p["to"]) * SR)
        nz = self.rng.standard_normal(j - i)
        out = np.zeros_like(nz)
        y = 0.0
        ramp = np.linspace(0, 1, j - i)
        c0, c1 = p["cutoff"]
        for q in range(len(nz)):
            c = c0 + c1 * ramp[q] ** 2
            y += c * (nz[q] - y)
            out[q] = y
        out *= ramp ** p["power"] * p["level"] / (np.abs(out).max() + 1e-9)
        self.L[i:j] += out
        self.R[i:j] += out[::-1] * p["right"]

    def sample(self, p, idx=0):
        """Recorded samples (CC0 library) placed on the beat grid, pitched to the chord, under a gain curve."""
        import sfx
        if self.lib is None:
            self.lib = sfx.Library(self.S, self.S.ffmpeg())
        name, SR = p["sound"], self.SR
        var = self.lib.get(name)
        files = self.lib.files(name)
        rng = np.random.default_rng([self.M.get("seed", 29), 1000 + idx])
        g = self.gain(p["curve"])
        a = self.at(p["from"]) if p.get("from") is not None else 0.0
        b = self.at(p["to"]) if p.get("to") is not None else self.TOTAL
        names = "CDEFGAB"

        def root_of(k):
            if p.get("root") is not None:
                return p["root"]
            m = re.search(p["root_regex"], os.path.basename(files[k])) if k < len(files) else None
            if not m:
                return None
            n = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)[0]] + (1 if "#" in m.group(1) else 0)
            return 12 * (int(m.group(2)) + 1) + n

        roots = [root_of(k) for k in range(len(var))]
        mono = [v.mean(1) if v.ndim == 2 else v for v in var]
        mono = [v / (np.abs(v).max() + 1e-9) for v in mono]

        def put(sig, x, pan):
            if b <= x or x < a or self.silent(x):
                return
            i = int(x * SR)
            j = min(self.N, i + len(sig), int(b * SR) + int(0.3 * SR))
            if j <= i:
                return
            self.L[i:j] += sig[:j - i] * np.sqrt(1 - pan)
            self.R[i:j] += sig[:j - i] * np.sqrt(pan)

        def pitched(k, semis):
            v = mono[k]
            r = 2 ** (semis / 12)
            if abs(r - 1) < 1e-6:
                return v
            n = int(len(v) / r)
            return np.interp(np.arange(n) * r, np.arange(len(v)), v)

        def jit(v):
            return float(rng.uniform(-v, v)) if v else 0.0

        mode = p["mode"]
        if mode == "hits":
            for bar in range(int(self.TOTAL / self.BAR) + 1):
                for off, lvl in p["hits"]:
                    x = self.T0 + bar * self.BAR + off * self.BEAT
                    gx = g[min(int(x * SR), self.N - 1)] if x < self.TOTAL else 0
                    if gx < p["min_gain"]:
                        continue
                    k = int(rng.integers(len(mono)))
                    sig = pitched(k, jit(p["pitch_jitter"])) * p["level"] * gx * lvl * (1 + jit(p["gain_jitter"]))
                    put(sig, x, p["pan"] + jit(p["spread"]))
        elif mode == "notes":
            if not any(r is not None for r in roots):
                print(f"music: sample layer {name!r} has no root notes (filenames or 'root'): skipped")
                return
            field = {"bass": 0, "pad": 1, "arp": 2}[p["notes"]]
            k, x, pat = 0, self.T0, p["pattern"]
            until = min(b, self.E if p.get("to") is None else b)
            while x < until:
                gx = g[min(int(x * SR), self.N - 1)]
                if gx >= p["min_gain"]:
                    ch = self.chord_at(x)
                    notes = [ch[0]] if field == 0 else ch[field]
                    note = notes[pat[k % len(pat)] % len(notes)] + 12 * p["octave"]
                    best = min((abs(note - r), q) for q, r in enumerate(roots) if r is not None)[1]
                    sig = pitched(best, note - roots[best] + jit(p["pitch_jitter"])) * p["level"] * gx * (1 + jit(p["gain_jitter"]))
                    put(sig, x, p["pan"] + (jit(p["spread"]) if p["spread"] else (0.15 if k % 2 else -0.15) * (p["pan"] != 0.5)))
                k += 1
                x = self.T0 + k * self.BEAT * p["step"]
        elif mode == "loop":
            edges = [self.T0 + q * self.CH for q in range(int(self.TOTAL // self.CH) + 2) if self.T0 + q * self.CH < self.E] + [self.E]
            segs = list(zip(edges[:-1], edges[1:])) + ([(self.E, self.TOTAL)] if self.END is not None else [])
            hx = int(p["xfade"] * SR)
            for s0, s1 in segs:
                s0, s1 = max(s0, a), min(s1, b)
                if s1 <= s0:
                    continue
                note = self.chord_at((s0 + s1) / 2)[0] + 12 * p["octave"]
                q = int(rng.integers(len(mono)))
                semis = note - roots[q] if roots[q] is not None else 0
                src = pitched(q, semis)
                n = int((s1 - s0) * SR) + hx
                reps = int(np.ceil(n / max(1, len(src) - hx))) + 1
                loop = np.concatenate([src] * reps)[:n]
                e = np.ones(n)
                e[:hx] = np.linspace(0, 1, hx)
                e[-hx:] = np.linspace(1, 0, hx)
                i = int(s0 * SR)
                j = min(self.N, i + n)
                sig = loop[:j - i] * e[:j - i] * p["level"] * g[i:j]
                self.L[i:j] += sig * np.sqrt(1 - p["pan"])
                self.R[i:j] += sig * np.sqrt(p["pan"])
        else:
            sys.exit(f"music: sample mode {mode!r} (hits | notes | loop)")

    # ------------------------------------------------------------------ maqam / narration / edit helpers
    def maqam_at(self, x):
        name = self.MQ[0][1]
        for a, n in self.MQ:
            if x >= a - 1e-9:
                name = n
        return name

    def window(self, p):
        a = self.at(p["from"]) if p.get("from") is not None else 0.0
        b = self.at(p["to"]) if p.get("to") is not None else self.TOTAL
        return max(0.0, a), min(self.TOTAL, b)

    def times(self, v):
        """None | "cuts" (every shot change after 0) | [time expressions] -> sorted seconds."""
        if not v:
            return []
        if v == "cuts":
            return sorted(t for t in self.tl["starts"].values() if 1e-6 < t < self.TOTAL)
        return sorted(float(self.at(x)) for x in v)

    def speech(self):
        """Intervals where the narrator speaks: OUT/voice_lines.json phrase times (relative to each line's slot in
        the timeline), else the timeline's voice slots; [] for a score made without a voice (demos)."""
        if self._speech is None:
            sp = []
            if self.use_voice:
                slots = [v[0] for v in self.tl.get("voice", [])]
                p = self.S.o("voice_lines.json")
                if os.path.exists(p):
                    for i, ln in enumerate(json.load(open(p))):
                        ph = ln[3] if len(ln) > 3 else None
                        if ph and i < len(slots):
                            sp += [(slots[i] + a, slots[i] + b) for a, b, _ in ph]
                        else:
                            sp.append((ln[0], ln[0] + ln[1]))
                else:
                    sp = [(v[0], v[1]) for v in self.tl.get("voice", [])]
            self._speech = sorted(sp)
        return self._speech

    def gaps(self, min_len=0.35):
        """Silences between narration phrases (and after the last one) at least min_len long: [(from, to)]."""
        sp = self.speech()
        out = [(b, a2) for (_, b), (a2, _) in zip(sp[:-1], sp[1:]) if a2 - b >= min_len]
        if sp and self.TOTAL - sp[-1][1] >= min_len:
            out.append((sp[-1][1], self.TOTAL))
        return out

    def quiet(self, x, margin=0.12):
        return not any(a - margin <= x < b + margin for a, b in self.speech())

    def speaking(self):
        """0..1 per sample: 1 while the narrator speaks (edges smoothed over 0.25 s)."""
        if self._spk is None:
            import musicinst as mi
            s = np.zeros(self.N)
            for a, b in self.speech():
                s[int(max(0, a) * self.SR):int(max(0, min(b, self.TOTAL)) * self.SR)] = 1
            self._spk = np.clip(mi.box(s, 0.25 * self.SR), 0, 1) if self.N else s
        return self._spk

    def duck(self, p):
        d = p.get("voice_duck", 1.0)
        return 1.0 if d >= 1 else 1 - (1 - d) * self.speaking()

    def g_at(self, g, x):
        return float(g[min(max(0, int(x * self.SR)), self.N - 1)]) if not np.isscalar(g) else g

    def put(self, sig, x, pan, buf=None):
        """Add a mono signal at time x (clipped at both ends), equal-power pan; into buf (mono) when given."""
        i = int(round(x * self.SR))
        if i < 0:
            sig, i = sig[-i:], 0
        j = min(self.N, i + len(sig))
        if j <= i:
            return
        if buf is not None:
            buf[i:j] += sig[:j - i]
            return
        pan = min(1.0, max(0.0, pan))
        self.L[i:j] += sig[:j - i] * np.sqrt(1 - pan)
        self.R[i:j] += sig[:j - i] * np.sqrt(pan)

    def credit(self, what, licence=SYNTH_LICENCE, **kw):
        self.credits.setdefault(what, {"sound": what, "title": kw.pop("title", "synthesised voice (post/musicinst.py)"),
                                       "author": kw.pop("author", "worldkit post kit"), "license": licence,
                                       "source": kw.pop("source", "post/music.py"), **kw})

    def recordings(self, name):
        """CC0 recordings of a sound-library name: ([mono float arrays at SR, peak 1], [file names]); ([], []) when
        the library has none (then the caller synthesises; the build never depends on a download)."""
        import sfx
        if self.lib is None:
            self.lib = sfx.Library(self.S, self.S.ffmpeg())
        files = self.lib.files(name)
        if not files:
            return [], []
        out = []
        for v in self.lib.get(name):
            m = v.mean(1).astype(float) if v.ndim == 2 else v.astype(float)
            if self.SR != sfx.SR:
                m = np.interp(np.arange(int(len(m) * self.SR / sfx.SR)) * sfx.SR / self.SR, np.arange(len(m)), m)
            out.append(m / (np.abs(m).max() + 1e-12))
        return out, [os.path.basename(f) for f in files]

    def note_midi(self, q, deg, x, prev):
        name = q.get("maqam") or self.maqam_at(x)
        return maqam.midi(name, self.TONIC + 12 * q["octave"], deg, "down" if prev is not None and deg < prev else "up")

    def sampled_bank(self, q, what):
        """Melodic recordings with their root notes (file name, sidecar "root", else the measured pitch)."""
        import musicinst as mi
        smp = q.get("samples") or {}
        recs, names = self.recordings(smp["sound"]) if smp.get("sound") else ([], [])
        bank = []
        for x, nm in zip(recs, names):
            m = re.search(smp.get("root_regex", r"_([A-G]#?)(-?\d)_"), nm)
            if smp.get("root") is not None:
                root = float(smp["root"])
            elif m:
                root = 12 * (int(m.group(2)) + 1) + "C D EF G A B".index(m.group(1)[0]) + ("#" in m.group(1))
            else:
                f0 = mi.estimate_f0(x, self.SR)
                root = None if f0 is None else 69 + 12 * np.log2(f0 / 440.0)
            if root is not None:
                bank.append((x, float(root), nm))
        if smp.get("sound"):
            if bank:
                print(f"music: {what}: {len(bank)} CC0 recording(s) of {smp['sound']!r}")
            else:
                print(f"music: {what}: no pitched recordings of {smp['sound']!r} in the sound library: synthesised "
                      "(fetch them with `sfx.py fetch`; Freesound needs a key in ~/.config/worldkit/freesound_token)")
        return bank

    # ------------------------------------------------------------------ maqam layers
    def melodic_notes(self, q, prng, a, b, beat):
        name0 = q.get("maqam") or self.maqam_at(a)
        if q["mode"] == "scale":
            return maqam.scale_walk(name0, a, beat, lo=q.get("lo", 0), hi=q.get("hi", 7), end=b)
        if q["mode"] == "riff":
            return maqam.riff(name0, a, b, beat, q["rhythm"], prng, lo=q["lo"], hi=q["hi"], motif_len=q["motif_len"],
                              change=q["change"], tremolo_last=q["tremolo_last"])
        mode = "taqsim" if q["mode"] == "phrases" else q["mode"]
        return maqam.phrases(name0, a, b, beat, prng, mode, q["lo"], q["hi"], q["density"], tuple(q["rest"]),
                             q["ornaments"], self.quiet if (q["in_gaps"] and self.use_voice) else None, q["final"],
                             q.get("first_rest", 0.0))

    def ney(self, p, idx=0):
        """Breathy reed flute in the maqam: taqsim phrases, sustained notes or a scale walk, per section."""
        self.lead(p, idx, "ney")

    def duduk(self, p, idx=0):
        """Double-reed lead (duduk family): long expressive notes, reed buzz growing with the breath."""
        self.lead(p, idx, "duduk")

    def lead(self, p, idx, voice):
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        prng = random.Random(self.seed * 1000 + idx)
        g = self.gain(p["curve"]) * self.duck(p)
        bank = self.sampled_bank(p, voice)
        synth = mi.ney_phrase if voice == "ney" else mi.duduk_phrase
        for sec in (p.get("sections") or [{}]):
            q = {**p, **sec}
            a, b = self.window(q)
            notes = self.melodic_notes(q, prng, a, b, self.BEAT * q["beat_scale"])
            by = {}
            for n in notes:
                if not self.silent(n["t"]):
                    by.setdefault(n["phrase"], []).append(n)
            for ph in by.values():
                t0, prev, seq = ph[0]["t"], None, []
                for n in ph:
                    m = self.note_midi(q, n["deg"], n["t"], prev)
                    prev = n["deg"]
                    seq.append((n["t"] - t0, n["dur"], m, n["orn"]))
                    self.events.append((voice, n["t"], "orn" if n["orn"] else "note"))
                if bank:
                    sig = mi.sampled_phrase(bank, seq, self.SR)
                else:
                    sig = synth(seq, self.SR, rng, **(q.get("timbre") or {}))
                i = int(t0 * self.SR)
                gg = g[i:i + len(sig)] if not np.isscalar(g) else g
                gl = np.concatenate([gg, np.full(len(sig) - len(gg), gg[-1] if len(gg) else 0)]) if len(gg) < len(sig) else gg
                self.put(sig * gl * q["level"], t0, q["pan"])
        if not bank:                                      # recordings are credited from the library's sidecars
            self.credit(f"{voice} (synthesised)")

    def oud(self, p, idx=0):
        """Plucked oud (double course, Karplus-Strong, wooden body): a riff on a rhythm or phrases, tremolo."""
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        prng = random.Random(self.seed * 1000 + idx)
        g = self.gain(p["curve"]) * self.duck(p)
        bank = self.sampled_bank(p, "oud")
        buf = np.zeros(self.N)
        for sec in (p.get("sections") or [{}]):
            q = {**p, **sec}
            a, b = self.window(q)
            prev = None
            for n in self.melodic_notes(q, prng, a, b, self.BEAT * q["beat_scale"]):
                x = n["t"]
                gx = self.g_at(g, x)
                if self.silent(x) or gx < q["min_gain"]:
                    continue
                m = self.note_midi(q, n["deg"], x, prev)
                prev = n["deg"]
                vel = {"D": 1.0, "T": 0.8, "k": 0.6}.get(n.get("stroke"), 0.85) * (0.6 if n.get("orn") else 1.0)
                trem = q["tremolo"] if (n.get("tremolo") or (q["mode"] != "riff" and q["tremolo"]
                                                             and n["dur"] >= q["tremolo_min"])) else None
                if bank:
                    sig = mi.sampled_phrase(bank, [(0.0, n["dur"], m, None)], self.SR, release=q["ring"])
                else:
                    sig = mi.oud_note(hz(m), n["dur"], self.SR, rng, vel=vel, ring=q["ring"], tremolo=trem)
                self.put(sig * gx * q["level"] * vel, x, 0.5, buf=buf)
                self.events.append(("oud", x, "note"))
        if p.get("body") and not bank:
            buf = mi.fft_convolve(buf, mi.body_ir(self.SR)) * 0.6
        self.L += buf * np.sqrt(1 - p["pan"])
        self.R += buf * np.sqrt(p["pan"])
        if not bank:
            self.credit("oud (synthesised)")

    def stroke_bank(self, p, kind, rng):
        """{"D": [...], "T": [...], "k": [...], "S": [...]} mono strokes: CC0 recordings sorted into doum / tek / ka
        (by spectral centroid, or a file-name map), else synthesised membranes."""
        import musicinst as mi
        smp = p.get("samples") or {}
        if smp.get("sound"):
            recs, names = self.recordings(smp["sound"])
            if recs:
                cls = mi.classify_strokes(recs, self.SR, names, smp.get("map", "auto"))
                if cls.get("D") and cls.get("T"):
                    bank = {s: [recs[i] for i in ids] for s, ids in cls.items() if ids}
                    bank.setdefault("k", [x * 0.6 for x in bank["T"]])
                    bank.setdefault("S", bank["T"])
                    print(f"music: {kind}: {len(recs)} CC0 recording(s) of {smp['sound']!r} "
                          + " ".join(f"{s}={len(v)}" for s, v in sorted(bank.items())))
                    return bank, "recorded"
            print(f"music: {kind}: no recordings of {smp['sound']!r} in the sound library: synthesised strokes "
                  "(fetch them with `sfx.py fetch`)")
        return {s: [mi.drum_stroke(kind, s, self.SR, rng) for _ in range(p["variants"])] for s in "DTkS"}, "synth"

    def drum_events(self, p, prng, a, b):
        """[(time, stroke, velocity, kind)] of a drum layer: cycles of its rhythm(s) on the bar grid (restarted at
        each cut with sync "cuts"), ka ornaments growing with the curve, fills before `fills`, `accents`."""
        g = self.gain(p["curve"])
        B = self.BEAT * p.get("beat_scale", 1.0)          # beat_scale 0.5: the rhythm at double tempo
        BAR = 4 * B
        pats = sorted([(a, p["rhythm"])] + [(float(self.at(x)), nm) for x, nm in (p.get("patterns") or [])])
        for _, nm in pats:
            maqam.rhythm(nm)
        pat_at = lambda x: [nm for t, nm in pats if t <= x + 1e-9][-1] if any(t <= x + 1e-9 for t, _ in pats) else pats[0][1]
        anchors = {self.T0 + np.floor((a - self.T0) / BAR) * BAR}
        anchors |= {t for t, _ in pats if a <= t < b}
        if p.get("sync") == "cuts":
            anchors |= {t for t in self.times("cuts") if a <= t < b}
        anchors = sorted(anchors) + [b]
        ev = []
        for s0, s1 in zip(anchors[:-1], anchors[1:]):
            nm = pat_at(max(s0, a))
            cyc = maqam.rhythm(nm)["beats"] * B
            k = 0
            while s0 + k * cyc < s1 - 1e-9:
                c0 = s0 + k * cyc
                orn = p["ornaments"] * min(1.0, self.g_at(g, max(c0, a)) / 0.8)
                for bt, st, v in maqam.events(nm, orn, p["grid"], prng):
                    x = c0 + bt * B
                    if max(a, s0) - 1e-9 <= x < min(b, s1) - 1e-9:
                        ev.append([x, st, v, "cycle"])
                k += 1
        if p.get("fills") == "gaps":                      # fills inside the narration's gaps: answering the voice
            for g0, g1 in self.gaps(p.get("gap_min", 0.35)):
                w0, w1 = max(a, g0 + 0.04), min(b, g1 - 0.04)
                beats = np.floor((w1 - w0) / B * 4) / 4
                if beats < 0.5:
                    continue
                F = w0 + beats * B
                ev = [e for e in ev if not (w0 - 1e-6 <= e[0] < F + 0.02)]
                ev += [[w0 + bb * B, st, v * p["fill_level"], "fill"] for bb, st, v in
                       maqam.fill(float(beats), p["fill_kind"], prng)]
        for F in self.times(p.get("fills")) if p.get("fills") != "gaps" else []:
            if not (a < F <= b):
                continue
            fb = p["fill_beats"] * B
            room = (not self.use_voice or not p["fills_in_gaps"]
                    or all(self.quiet(x, 0.05) for x in np.linspace(F - fb, F - 0.02, 8)))
            beats = p["fill_beats"] if room else 0.5       # under the voice: a two-note pickup only
            w0 = F - beats * B
            ev = [e for e in ev if not (w0 - 1e-6 <= e[0] < F - 1e-6)]
            ev += [[w0 + bb * B, st, v * p["fill_level"], "fill" if room else "pickup"] for bb, st, v in
                   maqam.fill(beats, p["fill_kind"] if room else "roll", prng)]
        for x in self.times(p.get("accents")):
            if a - 1e-6 <= x <= b:
                ev = [e for e in ev if abs(e[0] - x) > 0.03]
                ev.append([x, "D", p["accent_level"], "accent"])
        for e in ev:
            if e[3] != "accent":
                e[0] += prng.gauss(0, p["humanize"])
        return sorted(ev)

    def drums(self, p, idx, kind):
        rng = np.random.default_rng([self.seed, 2000 + idx])
        prng = random.Random(self.seed * 1000 + idx)
        g = self.gain(p["curve"]) * self.duck(p)
        a, b = self.window(p)
        bank, src = self.stroke_bank(p, kind, rng)
        for x, st, v, why in self.drum_events(p, prng, a, b):
            if x < 0 or x >= self.TOTAL or self.silent(x):
                continue
            gx = self.g_at(g, x)
            if why == "accent":
                gx = max(gx, 0.6)
            if gx < p["min_gain"]:
                continue
            var = bank.get(st) or bank["T"]
            sig = var[int(rng.integers(len(var)))]
            amp = p["level"] * gx * v * (1 + rng.uniform(-p["gain_jitter"], p["gain_jitter"]))
            pan = p["pan"] + rng.uniform(-p["spread"], p["spread"]) + (0.05 if st in "Tk" else 0.0)
            self.put(sig * amp, x, pan)
            self.events.append((kind, x, why))
        if src != "recorded":                             # recordings are credited from the library's sidecars
            self.credit(f"{kind} (synthesised)")

    def darbuka(self, p, idx=0):
        """Goblet drum on an iqa' (maqsum, baladi, saidi, masmoudi...): doum / tek / ka, fills on cuts."""
        self.drums(p, idx, "darbuka")

    def frame_drum(self, p, idx=0):
        """Bendir / tar frame drum: deep doums with snare buzz, usually a sparse pulse (wahda)."""
        self.drums(p, idx, "frame")

    def taiko(self, p, idx=0):
        """Cinematic low drum (taiko-like): huge doums, soft dons, rim clicks, on epic patterns."""
        self.drums(p, idx, "taiko")

    # ------------------------------------------------------------------ cinematic layers (modal harmony)
    def chords(self, p=None):
        """[(from, to, [maqam degrees])] of the modal harmony: the score's "harmony" (or the layer's chords / bars /
        changes); each change restarts its chord list, cycled every `bars` bars."""
        p = p or {}
        H = dict(self.M.get("harmony") or {})
        for k in ("chords", "bars", "changes"):
            if p.get(k):
                H[k] = p[k]
        span = H.get("bars", 2) * self.BAR
        ch = sorted([(0.0, H.get("chords") or [[0, 2, 4]])] + [(float(self.at(t)), c) for t, c in H.get("changes", [])],
                    key=lambda x: x[0])
        segs = []
        for i, (c0, cl) in enumerate(ch):
            c1 = ch[i + 1][0] if i + 1 < len(ch) else self.TOTAL
            k, x = 0, c0
            while x < c1 - 1e-6:
                y = min(c1, x + span)
                d = list(cl[k % len(cl)])
                if segs and segs[-1][2] == d and abs(segs[-1][1] - x) < 1e-6:
                    segs[-1][1] = y
                else:
                    segs.append([x, y, d])
                k, x = k + 1, y
        return [tuple(x) for x in segs]

    def pad_layer(self, p, idx, kind):
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        g = self.gain(p["curve"]) * self.duck(p)
        a, b = self.window(p)
        buf = np.zeros(self.N)
        xf = p["xfade"]
        first = True
        for x0, x1, degs in self.chords(p):
            x0, x1 = max(x0, a), min(x1, b)
            if x1 <= x0 + 1e-6:
                continue
            name = p.get("maqam") or self.maqam_at((x0 + x1) / 2)
            base = self.TONIC + 12 * p["octave"]
            notes = [maqam.midi(name, base, d) for d in degs]
            if p.get("bass"):
                notes.append(maqam.midi(name, base - 12, degs[0]))
            att = p["attack"] if first else xf
            start = x0 if first else x0 - xf / 2
            sig = mi.pad_chord(kind, notes, (x1 - start) - (0 if x1 >= b else xf / 2), self.SR, rng, attack=att,
                               release=p["release"] if x1 >= b else xf, vowel=p.get("vowel", "a"),
                               voices=p["voices"], detune=p["detune"])
            self.put(sig, start, 0.5, buf=buf)
            self.events.append((kind, x0, "chord"))
            first = False
        buf *= g * p["level"]
        self.L += buf * np.sqrt(1 - p["pan"])
        self.R += buf * np.sqrt(p["pan"])
        self.credit(f"{kind} (synthesised)")

    def strings(self, p, idx=0):
        """String-section pad on the modal chords (detuned warm saws, section vibrato, slow attacks)."""
        self.pad_layer(p, idx, "strings")

    def choir(self, p, idx=0):
        """Soft choir 'aah' pad on the modal chords (glottal source through vowel formants, breath)."""
        self.pad_layer(p, idx, "choir")

    def harp(self, p, idx=0):
        """Harp arpeggios on the modal chords; under the voice only every other note (thinner)."""
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        g = self.gain(p["curve"]) * self.duck(p)
        segs = self.chords(p)
        for sec in (p.get("sections") or [{}]):
            q = {**p, **sec}
            a, b = self.window(q)
            step = self.BEAT * q["step"]
            k = int(np.ceil((a - self.T0) / step - 1e-9))
            pat = q["pattern"]
            while self.T0 + k * step < b:
                x = self.T0 + k * step
                k += 1
                gx = self.g_at(g, x)
                if self.silent(x) or gx < q["min_gain"]:
                    continue
                if q["thin_under_voice"] and self.use_voice and not self.quiet(x, 0.0) and (k - 1) % 2:
                    continue
                degs = next((d for s0, s1, d in segs if s0 <= x < s1), segs[-1][2])
                i = pat[(k - 1) % len(pat)]
                deg = degs[i % len(degs)] + 7 * (i // len(degs))
                name = q.get("maqam") or self.maqam_at(x)
                m = maqam.midi(name, self.TONIC + 12 * q["octave"], deg)
                vel = q["accent"] if (k - 1) % len(pat) == 0 else 1.0
                sig = mi.harp_note(hz(m), q["ring"], self.SR, rng) * gx * q["level"] * vel
                lo, hi = q["pan"]
                self.put(sig, x, lo + (hi - lo) * min(1.0, (i % (2 * len(degs))) / max(1, 2 * len(degs) - 1)))
                self.events.append(("harp", x, "note"))
        self.credit("harp (synthesised)")

    def sistrum(self, p, idx=0):
        """Metal jingles: hits per bar, accents (e.g. on cuts) and shimmering rolls."""
        import musicinst as mi
        rng = np.random.default_rng([self.seed, 2000 + idx])
        g = self.gain(p["curve"]) * self.duck(p)
        a, b = self.window(p)
        smp = p.get("samples") or {}
        recs, names = self.recordings(smp["sound"]) if smp.get("sound") else ([], [])
        bank = recs or [mi.sistrum_shake(self.SR, rng) for _ in range(p["variants"])]
        ev = []
        if p.get("hits"):
            k0 = int(np.floor((a - self.T0) / self.BAR))
            k = k0
            while self.T0 + k * self.BAR < b:
                for bt, lv in p["hits"]:
                    x = self.T0 + k * self.BAR + bt * self.BEAT
                    if a <= x < b:
                        ev.append((x, lv, "hit"))
                k += 1
        ev += [(x, p["accent_level"], "accent") for x in self.times(p.get("accents")) if a <= x < b]
        for r0, r1 in (p.get("rolls") or []):
            r0, r1 = float(self.at(r0)), float(self.at(r1))
            x = r0
            while x < r1:
                u = (x - r0) / max(1e-6, r1 - r0)
                ev.append((x, 0.35 + 0.65 * np.sin(np.pi * u) ** 0.7, "roll"))
                x += (1 + rng.uniform(-0.15, 0.15)) / p["roll_rate"]
        for x, lv, why in sorted(ev):
            if self.silent(x) or x >= self.TOTAL:
                continue
            gx = self.g_at(g, x)
            if gx < p["min_gain"]:
                continue
            s = bank[int(rng.integers(len(bank)))]
            r = 2 ** (rng.uniform(-p["pitch_jitter"], p["pitch_jitter"]) / 12)
            s = np.interp(np.arange(int(len(s) / r)) * r, np.arange(len(s)), s)
            self.put(s * p["level"] * gx * lv * (0.55 if why == "roll" else 1.0), x,
                     p["pan"] + rng.uniform(-p["spread"], p["spread"]))
            self.events.append(("sistrum", x, why))
        if not recs:
            self.credit("sistrum (synthesised)")

    def bed(self, p, idx=0):
        """An audio file under the score (AI bed from post/musicgen.py, a field recording...), licence-checked."""
        if not p.get("file"):
            return
        path = p["file"].replace("{out}", self.S.out)
        path = self.S.rel(path)
        if not os.path.exists(path):
            msg = f"music: bed {path} missing"
            if p.get("required"):
                sys.exit(msg)
            print(msg + ": skipped (on the GPU machine: python3 post/musicgen.py --spec ...)")
            return
        meta = json.load(open(path + ".json")) if os.path.exists(path + ".json") else {}
        lic = meta.get("license") or p.get("license") or "unknown"
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from worldkit.registry import licence_class
        cls = licence_class(lic)
        if cls != "commercial" and os.environ.get("WORLDKIT_ALLOW_NONCOMMERCIAL", "0") != "1":
            print(f"music: bed {os.path.basename(path)} refused: licence {lic!r} is {cls} "
                  "(set WORLDKIT_ALLOW_NONCOMMERCIAL=1 for a personal, non-commercial video)")
            return
        raw = subprocess.run([self.S.ffmpeg(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(self.SR), "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
        x /= np.abs(x).max() + 1e-12
        a = float(self.at(p.get("at", 0)))
        i = int(a * self.SR)
        j = min(self.N, i + len(x))
        x = x[:j - i]
        n = len(x)
        e = np.ones(n)
        fi, fo = min(n, int(p["fade_in"] * self.SR)), min(n, int(p["fade_out"] * self.SR))
        e[:fi] *= np.linspace(0, 1, fi)
        e[n - fo:] *= np.linspace(1, 0, fo)
        gg = (self.gain(p["curve"]) * self.duck(p))
        gg = gg[i:j] if not np.isscalar(gg) else gg
        self.L[i:j] += x[:, 0] * e * gg * p["level"]
        self.R[i:j] += x[:, 1] * e * gg * p["level"]
        self.credit(f"bed: {os.path.basename(path)}", lic, title=meta.get("prompt", os.path.basename(path)),
                    author=meta.get("model", ""), source=meta.get("label", meta.get("source", "file")))

    # ------------------------------------------------------------------ render
    def run_layers(self, stems=None):
        """Every layer in order. stems: a dict filled with {name: (L, R)} per layer (dry, before the master)."""
        for idx, spec in enumerate(self.M.get("layers", [])):
            kind = spec["type"]
            if kind not in LAYER:
                sys.exit(f"music: unknown layer type {kind!r} (known: {', '.join(LAYER)})")
            p = {**LAYER[kind], **spec}
            if stems is not None:
                keep = self.L, self.R
                self.L, self.R = np.zeros(self.N), np.zeros(self.N)
            if kind == "sample":                          # own random stream: synth layers stay bit-identical
                self.sample(p, idx=idx)
            elif kind in ("pad", "arp", "bass", "ticks", "hit", "shimmer", "riser"):
                getattr(self, kind)(p)                    # the chord layers: shared stream (legacy, bit-identical)
            else:
                getattr(self, kind)(p, idx)
            if stems is not None:                         # named by id; an unnamed repeated type gets its index
                types = [x["type"] for x in self.M.get("layers", [])]
                nm = spec.get("id") or (kind if types.count(kind) == 1 else f"{kind}{idx:02d}")
                stems[f"{idx:02d}_{nm}"] = (self.L, self.R)
                self.L, self.R = keep[0] + self.L, keep[1] + self.R
            if not np.all(np.isfinite(self.L)) or not np.all(np.isfinite(self.R)):
                sys.exit(f"music: layer {idx} ({kind}) produced NaN/inf samples")

    def silence_window(self):
        SR, N = self.SR, self.N
        win = np.ones(N)
        fade = int(self.M.get("silence_fade", 0.05) * SR)
        for a, b in self.SIL:
            a_, b_ = int(a * SR), int(b * SR)
            win[a_:b_] = 0
            win[a_ - fade:a_] = np.linspace(1, 0, fade)
        return win

    def render(self, out, keep_dry=False, stems=False, library=False, credits=True):
        st = {} if (stems or library) else None
        self.run_layers(st)
        SR = self.SR
        win = self.silence_window()
        self.L *= win
        self.R *= win
        ms = {**MASTER, **self.M.get("master", {})}
        x = np.stack([self.L, self.R], 1)
        mx = np.abs(x).max()
        x /= mx / ms["peak"]                              # (same expression as before: bit-identical dry mix)
        scale = ms["peak"] / mx
        self.dry = x
        raw = os.path.splitext(out)[0] + "_dry.wav"
        write_wav(raw, x, SR)
        TOTAL, Ld = self.TOTAL, ms["loudness"]
        filt = f"lowpass=f={ms['lowpass']},highpass=f={ms['highpass']}"
        # silences stay silent after the master too: the reverb tail of what came before is gated (per sample)
        gate = ""
        if self.SIL:
            expr = "*".join(f"(1-between(t,{a:.5f},{b:.5f}))" for a, b in self.SIL if b > a)
            gate = f",aeval='val(ch)*{expr}':c=same"
        # a loop's score never ends: no fade-out (its tail is folded onto the start by the final mix)
        fade = "anull" if self.LOOP else f"afade=t=out:st={TOTAL - ms['fade_out']}:d={ms['fade_out']}"
        inputs = ["-i", raw]
        rv = ms.get("reverb")
        ir = None
        if rv and rv.get("hall") is not None:             # a warm hall built procedurally (no recorded IR)
            import musicinst as mi
            ir = os.path.splitext(out)[0] + "_hall_ir.wav"
            write_wav(ir, mi.hall_ir(SR, **rv["hall"]), SR)
        elif rv and rv.get("ir"):
            ir = self.S.rel(rv["ir"])

        def graph(lnorm):
            if ir:
                return (f"[0:a]{filt},asplit[d][w];[w][1:a]afir=dry=10:wet=10,volume={rv.get('wet', 0.45)}[r];"
                        f"[d][r]amix=inputs=2:normalize=0{gate},{fade},{lnorm},atrim=0:{TOTAL}[m]")
            return f"[0:a]{filt}{gate},{fade},{lnorm},atrim=0:{TOTAL}[m]"
        if ir:
            inputs += ["-i", ir]
        ln = f"loudnorm=I={Ld['I']}:TP={Ld['TP']}:LRA={Ld['LRA']}"
        if ms.get("two_pass", True):
            # two-pass loudnorm: measure, then one linear gain (single-pass dynamic mode misses the target on a
            # short, dynamic score by 1-2 LU and pumps the silences)
            err = subprocess.run([self.S.ffmpeg(), "-hide_banner", "-nostats", *inputs, "-filter_complex",
                                  graph(ln + ":print_format=json"), "-map", "[m]", "-f", "null", "-"],
                                 capture_output=True, text=True, check=True).stderr
            m = json.loads(err[err.rindex("{"):err.rindex("}") + 1])
            ln += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                   f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
        subprocess.run([self.S.ffmpeg(), "-v", "error", "-y", *inputs, "-filter_complex", graph(ln), "-map", "[m]",
                        "-ar", str(SR), out], check=True)
        if not keep_dry:
            os.remove(raw)
        if ir and rv.get("hall") is not None and os.path.exists(ir):
            os.remove(ir)
        if st is not None:
            d = os.path.join(os.path.dirname(out), "music_stems" + (f"_{self.variant}" if self.variant else ""))
            os.makedirs(d, exist_ok=True)
            paths = {}
            for k, (l, r) in st.items():
                if not (np.any(l) or np.any(r)):              # a layer that placed nothing (e.g. a missing bed)
                    continue
                paths[k] = os.path.join(d, f"{k}.wav")
                write_wav(paths[k], np.stack([l * win, r * win], 1) * scale, SR)
            print(f"music: {len(paths)} stems -> {d}")
            if library:
                self.to_library(paths)
        if credits:                                       # the reel's credits (demos keep theirs out of them)
            self.write_credits()
        print(f"music: {out} ({TOTAL}s, {len(self.M.get('layers', []))} layers)")

    def write_credits(self):
        if self.lib is None and not self.credits:
            return                                        # a chord score without samples: no credits (as before)
        import sfx
        rows = [{"sound": k, **f} for k, v in (self.lib.used.items() if self.lib else []) for f in v]
        rows += list(self.credits.values())
        json.dump(rows, open(self.S.o("credits_music.json"), "w"), indent=1)
        sfx.write_credits(self.S)

    def to_library(self, paths):
        """Each layer stem as a library unit music_layer/<reel>_<layer> (params, source, licence)."""
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from worldkit import library as lib
        layers = self.M.get("layers", [])
        for k, path in paths.items():
            idx = int(k[:2])
            spec = layers[idx]
            used = self.lib.used if self.lib else {}
            snd = (spec.get("samples") or {}).get("sound") or spec.get("sound")
            lic = "CC0" if snd in used else "procedural"
            if spec["type"] == "bed":
                lic = next((c["license"] for c in self.credits.values() if c["sound"].startswith("bed:")), "unknown")
            name = re.sub(r"[^\w\-]+", "_", f"{self.S.name}_{self.variant + '_' if self.variant else ''}{k[3:]}")
            it = lib.add("music_layer", name, files=[path], licence=lic,
                         tags=[t for t in ("music", spec["type"], self.M.get("style"), spec.get("maqam")) if t],
                         source={"code": "post/music.py", "spec": self.S.path, "seed": self.seed, "layer_index": idx},
                         params={"layer": spec, "bpm": self.M.get("bpm"), "maqam": self.M.get("maqam"),
                                 "total": self.TOTAL}, note=f"stem of the {self.S.name} score (dry, before the master)")
            print(f"music: library {it.id}@{it['version']}")

    # ------------------------------------------------------------------ check (printed guard)
    def check(self, out, fps=30):
        """Loudness, peaks, duration, silences really silent, music level under the voice vs in its gaps."""
        import sfx
        ff = self.S.ffmpeg()
        rep = {"file": out, **sfx.ebur128(ff, out)}
        raw = subprocess.run([ff, "-v", "error", "-i", out, "-f", "f32le", "-ac", "2", "-ar", str(self.SR), "-"],
                             capture_output=True, check=True).stdout
        y = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)
        rep["duration_s"] = round(len(y) / self.SR, 4)
        rep["expected_s"] = self.TOTAL
        rep["sample_peak_dBFS"] = round(float(20 * np.log10(np.abs(y).max() + 1e-12)), 2)
        db = lambda v: round(float(20 * np.log10(np.sqrt((v ** 2).mean()) + 1e-12)), 1) if v.size else None
        rep["silences"] = [{"from": round(a, 3), "to": round(b, 3), "rms_dB": db(y[int(a * self.SR) + 1:int(b * self.SR) - 1])}
                           for a, b in self.SIL]
        sp = self.speaking() > 0.5 if self.use_voice and self.speech() else None
        if sp is not None:
            dry = self.dry.mean(1) if hasattr(self, "dry") else y[:self.N].mean(1)
            rep["dry_under_voice_dB"], rep["dry_in_gaps_dB"] = db(dry[sp]), db(dry[~sp[:len(dry)]])
            busy = [e for e in self.events if e[2] in ("fill", "orn")]
            rep["busy_events"] = len(busy)
            rep["busy_events_in_gaps"] = sum(1 for e in busy if self.quiet(e[1], 0.0))
        Ld = {**MASTER, **self.M.get("master", {})}["loudness"]
        rep["pass"] = {
            "duration": abs(rep["duration_s"] - self.TOTAL) <= 1.0 / fps,
            "loudness": rep["I_LUFS"] is not None and abs(rep["I_LUFS"] - Ld["I"]) <= 1.5,
            "true_peak": rep["true_peak_dBTP"] is not None and rep["true_peak_dBTP"] <= Ld["TP"] + 0.5,
            "silences": all(s["rms_dB"] is None or s["rms_dB"] < -50 for s in rep["silences"])}
        if sp is not None and rep["busy_events"]:
            rep["pass"]["busy_in_gaps"] = rep["busy_events_in_gaps"] >= 0.6 * rep["busy_events"]
        rp = self.S.o("music_check.json") if os.path.abspath(out) == self.S.o("music_pad.wav") else \
            os.path.splitext(out)[0] + ".check.json"
        json.dump(rep, open(rp, "w"), indent=1)
        print("music check: " + ", ".join(f"{k} {rep[k]}" for k in ("I_LUFS", "LRA_LU", "true_peak_dBTP",
                                                                      "sample_peak_dBFS", "duration_s") if k in rep))
        for s in rep["silences"]:
            print(f"  silence {s['from']}-{s['to']} s: {s['rms_dB']} dBFS")
        if sp is not None:
            print(f"  dry music under the voice {rep['dry_under_voice_dB']} dB, in its gaps {rep['dry_in_gaps_dB']} dB; "
                  f"busy events (fills, ornaments) in gaps: {rep.get('busy_events_in_gaps')}/{rep.get('busy_events')}")
        bad = [k for k, v in rep["pass"].items() if not v]
        print("  check: " + ("PASS" if not bad else "FAIL " + ", ".join(bad)))
        return not bad


def write_wav(path, x, sr):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------------- demos (one per instrument / rhythm)
_EPIC_DEMO_MASTER = {"lowpass": 12000, "fade_out": 1.5, "reverb": {"hall": {"rt60": 2.4, "predelay": 0.025}, "wet": 0.32},
                     "loudness": {"I": -18, "TP": -2, "LRA": 11}}
_EPIC_DEMO_HARMONY = {"chords": [[0, 2, 4], [1, 3, 5], [0, 2, 4], [6, 8, 10]], "bars": 1}
DEMOS = [
    # name, seconds, layers (curves "demo" = flat 1), music overrides
    ("maqamat_scales", 44, [{"type": "ney", "mode": "scale", "level": 0.2, "curve": "demo", "sections": [
        {"from": 6.2 * i, "to": 6.2 * i + 6.0, "maqam": m} for i, m in enumerate(maqam.MAQAMAT)]}], {}),
    ("ney_taqsim_bayati", 22, [{"type": "drone", "timbre": "arghul", "rel": [[-24, 1.0], [-17, 0.4]], "level": 0.05,
                                "curve": "demo", "curve_scale": 1.0},
                               {"type": "ney", "mode": "taqsim", "maqam": "bayati", "level": 0.2, "curve": "demo"}], {}),
    ("ney_sustain_rast", 16, [{"type": "ney", "mode": "sustain", "maqam": "rast", "level": 0.2, "curve": "demo"}], {}),
    ("oud_riff_maqsum_hijaz", 12, [{"type": "oud", "mode": "riff", "maqam": "hijaz", "level": 0.3, "curve": "demo"}], {}),
    ("oud_phrases_tremolo_nahawand", 14, [{"type": "oud", "mode": "phrases", "maqam": "nahawand", "level": 0.3,
                                           "curve": "demo", "tremolo_min": 0.7}], {}),
    ("darbuka_rhythms_synth", 34, [{"type": "darbuka", "rhythm": "maqsum", "curve": "demo", "fills": "cuts",
                                    "ornaments": 0.3, "patterns": [[8, "baladi"], [16, "saidi"], [24, "masmoudi"]]}], {}),
    ("darbuka_rhythms_recorded", 34, [{"type": "darbuka", "rhythm": "maqsum", "curve": "demo", "fills": "cuts",
                                       "ornaments": 0.3, "patterns": [[8, "baladi"], [16, "saidi"], [24, "masmoudi"]],
                                       "samples": {"sound": "darbuka_strokes"}}], {}),
    ("frame_drum_wahda", 12, [{"type": "frame_drum", "rhythm": "wahda", "curve": "demo", "accents": [11.0]}], {}),
    ("sistrum_hits_accents_roll", 12, [{"type": "sistrum", "curve": "demo", "hits": [[0, 1.0], [2, 0.6]],
                                        "accents": "cuts", "rolls": [[8, 11.5]], "level": 0.2}], {}),
    ("arghul_drone_hijaz", 10, [{"type": "drone", "timbre": "arghul", "rel": [[-24, 1.0], [-17, 0.4]], "level": 0.2,
                                 "curve": "demo", "curve_scale": 1.0}], {}),
    ("ensemble_ancient_egypt", 24, None, {"style": "ancient_egypt"}),
    # cinematic voices (style ancient_egypt_epic), with the procedural warm hall
    ("duduk_taqsim_hijaz", 18, [{"type": "duduk", "mode": "taqsim", "maqam": "hijaz", "level": 0.2, "curve": "demo"}],
     {"bpm": 76, "master": _EPIC_DEMO_MASTER}),
    ("harp_arpeggios_hijaz", 14, [{"type": "harp", "curve": "demo", "level": 0.3, "voice_duck": 1.0}],
     {"bpm": 76, "harmony": _EPIC_DEMO_HARMONY, "master": _EPIC_DEMO_MASTER}),
    ("strings_pad_hijaz", 16, [{"type": "strings", "curve": "demo", "level": 0.3}],
     {"bpm": 76, "harmony": _EPIC_DEMO_HARMONY, "master": _EPIC_DEMO_MASTER}),
    ("choir_aah_hijaz", 16, [{"type": "choir", "curve": "demo", "level": 0.3}],
     {"bpm": 76, "harmony": _EPIC_DEMO_HARMONY, "master": _EPIC_DEMO_MASTER}),
    ("taiko_epic", 12, [{"type": "taiko", "rhythm": "epic", "curve": "demo", "accents": [10.5]}],
     {"bpm": 76, "master": _EPIC_DEMO_MASTER}),
    ("ensemble_ancient_egypt_epic", 30, None, {"style": "ancient_egypt_epic", "master": _EPIC_DEMO_MASTER}),
]


def demos(S, out_dir, library=False, only=None):
    """Render DEMOS with the spec's tonic / tempo / seed (if it has a music section) into out_dir."""
    base = musicstyles.expand(S.d.get("music") or {})
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for name, secs, layers, extra in DEMOS:
        if only and name not in only:
            continue
        cut = 4.0
        shots = [{"id": f"c{k}", "dur": cut} for k in range(int(np.ceil(secs / cut)))]
        starts = {s["id"]: k * cut for k, s in enumerate(shots)}
        shots[-1]["dur"] = secs - starts[shots[-1]["id"]]
        tl = {"total": float(secs), "starts": starts, "shots": [dict(s, start=starts[s["id"]]) for s in shots], "voice": []}
        mqm = base.get("maqam") or {"tonic": 62, "name": "hijaz"}
        mqm = {k: v for k, v in ({"name": mqm} if isinstance(mqm, str) else mqm).items() if k != "changes"}  # reel times
        M = {"bpm": base.get("bpm", 120), "seed": base.get("seed", 7), "maqam": mqm,
             "curves": {"demo": [[0, 1.0], ["end", 1.0]]}, "layers": layers or [],
             "master": {"lowpass": 12000, "fade_out": 1.0, "loudness": {"I": -18, "TP": -2, "LRA": 11}}, **extra}
        sc = Score(S, tl, music=M, voice=False)
        path = os.path.join(out_dir, f"{name}.wav")
        sc.render(path, credits=False)
        sc.check(path)
        json.dump(list(sc.credits.values()) + [{"sound": k, **f} for k, v in (sc.lib.used.items() if sc.lib else [])
                                               for f in v], open(os.path.splitext(path)[0] + ".credits.json", "w"), indent=1)
        made.append((name, path, sc))
    if library:
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from worldkit import library as lib
        for name, path, sc in made:
            recorded = bool(sc.lib and sc.lib.used)
            lib_add(lib, "music_layer", f"demo_{name}", path, licence="CC0" if recorded else "procedural",
                    tags=["music", "demo", "maqam"] + [l["type"] for l in sc.M.get("layers", [])],
                    source={"code": "post/music.py demos", "seed": sc.seed}, params={"music": sc.M})
        one_shots(out_dir, lib)
    return made


def lib_add(lib, kind, name, path, **meta):
    """library.add unless the latest version of kind/name already holds the same bytes (re-runs add no copies)."""
    import hashlib
    sha = lambda f: hashlib.sha1(open(f, "rb").read()).hexdigest()
    if lib.exists(f"{kind}/{name}"):
        it = lib.get(f"{kind}/{name}")
        old = it.path(os.path.basename(path))
        if os.path.exists(old) and sha(old) == sha(path):
            print(f"music: library {it.id}@{it['version']} unchanged")
            return it
    it = lib.add(kind, name, files=[path], **meta)
    print(f"music: library {it.id}@{it['version']}")
    return it


def one_shots(out_dir, lib):
    """The synthesised strokes and plucks as library sound units (reusable by sfx cues or any score)."""
    import musicinst as mi
    sr = 48000
    units = [(f"darbuka_{nm}_synth", lambda r, s=s: mi.drum_stroke("darbuka", s, sr, r))
             for s, nm in (("D", "doum"), ("T", "tek"), ("k", "ka"), ("S", "slap"))]
    units += [(f"frame_drum_{nm}_synth", lambda r, s=s: mi.drum_stroke("frame", s, sr, r))
              for s, nm in (("D", "doum"), ("T", "tek"))]
    units += [("sistrum_shake_synth", lambda r: mi.sistrum_shake(sr, r)),
              ("oud_pluck_D3_synth", lambda r: mi.oud_note(hz(50), 1.2, sr, r)),
              ("ney_note_D5_synth", lambda r: mi.ney_phrase([(0.0, 2.0, 74.0, None)], sr, r)),
              ("duduk_note_D4_synth", lambda r: mi.duduk_phrase([(0.0, 2.5, 62.0, None)], sr, r)),
              ("harp_pluck_A4_synth", lambda r: mi.harp_note(hz(69), 3.0, sr, r)),
              ("taiko_doum_synth", lambda r: mi.drum_stroke("taiko", "D", sr, r)),
              ("taiko_rim_synth", lambda r: mi.drum_stroke("taiko", "T", sr, r)),
              ("strings_chord_Dmaj_synth", lambda r: mi.pad_chord("strings", [50, 54, 57], 3.0, sr, r)),
              ("choir_aah_Dmaj_synth", lambda r: mi.pad_chord("choir", [62, 66, 69], 3.0, sr, r)),
              ("hall_ir_warm_2s4", lambda r: mi.hall_ir(sr, rt60=2.4, predelay=0.025))]
    d = os.path.join(out_dir, "one_shots")
    os.makedirs(d, exist_ok=True)
    for name, fn in units:
        p = os.path.join(d, f"{name}.wav")
        write_wav(p, fn(np.random.default_rng(1)) * 0.8, sr)
        lib_add(lib, "sound", name, p, licence="procedural", tags=["music", "synth", name.split("_")[0]],
                source={"code": "post/musicinst.py", "seed": 1})


def variant_music(S, variant=None):
    """(music section, default output) for the spec's "music" or one of its "music_alternatives"."""
    if variant:
        alts = S.d.get("music_alternatives") or {}
        if variant not in alts:
            sys.exit(f"music: no music_alternatives[{variant!r}] in the spec (have: {', '.join(alts) or 'none'})")
        return alts[variant], S.o(f"music_pad_{variant}.wav")
    if "music" not in S.d:
        sys.exit("spec has no \"music\" section")
    return S.d["music"], S.o("music_pad.wav")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="render", choices=["render", "demos", "check"])
    ap.add_argument("--spec", help="reel.json (default: $REEL_SPEC)")
    ap.add_argument("--out", help="render: default OUT/music_pad.wav; demos: default OUT/music_demos")
    ap.add_argument("--keep-dry", action="store_true", help="keep the dry mix (<out>_dry.wav) before reverb/loudness")
    ap.add_argument("--stems", action="store_true", help="also write each layer alone to OUT/music_stems/")
    ap.add_argument("--library", action="store_true", help="save the stems (demos: demos + one-shots) as library units")
    ap.add_argument("--only", help="demos: comma-separated demo names")
    ap.add_argument("--variant", help="render music_alternatives[VARIANT] instead of music (-> music_pad_VARIANT.wav)")
    a = ap.parse_args()
    S = Spec(a.spec)
    if np is None:
        py = S.voice_python()
        if os.path.abspath(py) == os.path.abspath(sys.executable) or os.environ.get("_REELMUSIC_REEXEC"):
            sys.exit("music.py needs numpy: set $REEL_PYTHON or tools.python to a Python that has it")
        env = dict(os.environ, _REELMUSIC_REEXEC="1")
        sys.exit(subprocess.run([py, os.path.abspath(__file__), *sys.argv[1:], "--spec", S.path], env=env).returncode)
    if a.cmd == "demos":
        demos(S, os.path.abspath(a.out or S.o("music_demos")), a.library, a.only.split(",") if a.only else None)
        return 0
    music, out = variant_music(S, a.variant)
    sc = Score(S, S.timeline(), music=music)
    sc.variant = a.variant
    out = os.path.abspath(a.out or out)
    if a.cmd == "render":
        sc.render(out, a.keep_dry, a.stems, a.library, credits=not a.variant)
        if a.variant:                                     # an alternative keeps its credits beside it
            json.dump(list(sc.credits.values()) + [{"sound": k, **f} for k, v in (sc.lib.used.items() if sc.lib else [])
                                                   for f in v], open(os.path.splitext(out)[0] + ".credits.json", "w"),
                      indent=1)
    else:
        sc.run_layers()
    return 0 if sc.check(out, S.fps) else 1


if __name__ == "__main__":
    sys.exit(main())
