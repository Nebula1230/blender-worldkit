#!/usr/bin/env python3
"""Synthesised score for a reel, from the spec's "music" section (sine partials only: no samples, no AI).

    music.py [--spec reel.json] [--out OUT/music_pad.wav] [--keep-dry]

Reads OUT/timeline.json (run `reelcut.py timeline` first); every time in the section is a time expression
(seconds, "shot", "shot.end", "shot+0.3", "end-2.5"; see reelspec.py), so the score follows the edit.
Needs numpy: if this Python lacks it, re-runs itself with $REEL_PYTHON / spec tools.python.

"music": {
  "seed": 29, "sr": 48000, "bpm": 108, "start": 0, "chord_bars": 2,
  "progression": [{"name": "Dm9", "bass": 26, "pad": [50, 53, 57, 64], "arp": [62, 65, 69, 72]}, ...],  (MIDI notes)
  "ending": {"at": "today", "chord": {...}},           optional: the last chord from "at" to the end
  "curves": {"pad": [[0, 0.5], ["quarry", 0.8], ...]}, named gain curves, linear between keys
  "silences": [["land-0.35", "land+0.02"]],            hard silences (arp/bass notes skipped, output muted)
  "silence_fade": 0.05,
  "layers": [{"type": "pad" | "drone" | "arp" | "bass" | "ticks" | "hit" | "shimmer" | "riser", ...}],  in order
  "master": {"peak": 0.8, "lowpass": 4200, "highpass": 40, "reverb": {"ir": "...wav", "wet": 0.45},
             "fade_out": 2.5, "loudness": {"I": -24, "TP": -5, "LRA": 9}}
}
Layer parameters (and defaults) are in LAYER below. The layers run in the listed order and share one seeded random
generator, so a given spec always renders the same audio.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reelspec import Spec, clock  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

LAYER = {
    "pad": {"curve": "pad", "level": 0.045, "partials": 6, "rolloff": 1.3, "xfade": 1.0,
            "lfo": {"rate": 0.07, "spread": 0.03, "depth": 0.2}, "detune": [[-6, 0.85], [0, 0.5], [6, 0.15]]},
    "drone": {"curve": "pad", "curve_scale": 1.3, "level": 0.05, "notes": [[26, 1.0, 0.0], [38, 0.4, 1.0]]},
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
}
MASTER = {"peak": 0.8, "lowpass": 4200, "highpass": 40, "reverb": None, "fade_out": 2.5,
          "loudness": {"I": -24, "TP": -5, "LRA": 9}}


def hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


class Score:
    def __init__(self, spec, tl):
        self.S, self.M = spec, spec.d["music"]
        M = self.M
        self.at = clock(tl)
        self.SR = M.get("sr", 48000)
        self.TOTAL = tl["total"]
        self.N = int(self.TOTAL * self.SR)
        self.t = np.arange(self.N) / self.SR
        self.L, self.R = np.zeros(self.N), np.zeros(self.N)
        self.rng = np.random.default_rng(M.get("seed", 29))
        self.BEAT = 60 / M["bpm"]
        self.T0 = float(self.at(M.get("start", 0.0)))
        self.BAR = 4 * self.BEAT
        self.CH = M.get("chord_bars", 2) * self.BAR
        self.PROG = [self.chord(c) for c in M["progression"]]
        end = M.get("ending")
        self.E = self.at(end["at"]) if end else self.TOTAL
        self.END = self.chord(end["chord"]) if end else None
        self.SIL = [(self.at(a), self.at(b)) for a, b in M.get("silences", [])]
        self.curves = {k: self.curve(v) for k, v in M.get("curves", {}).items()}
        self.lib = None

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

    def drone(self, p):
        """Low sustained notes ([midi, weight, phase]) under the curve (x curve_scale, clipped to 1)."""
        t = self.t
        w = 0
        for n, a, ph in p["notes"]:
            w = w + a * np.sin(2 * np.pi * hz(n) * t + ph)
        dr = w * p["level"] * np.clip(self.gain(p["curve"]) * p["curve_scale"], 0, 1)
        self.L += dr
        self.R += dr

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

    # ------------------------------------------------------------------ render
    def render(self, out, keep_dry=False):
        for spec in self.M.get("layers", []):
            kind = spec["type"]
            if kind not in LAYER:
                sys.exit(f"music: unknown layer type {kind!r} (known: {', '.join(LAYER)})")
            if kind == "sample":                          # own random stream: synth layers stay bit-identical
                self.sample({**LAYER[kind], **spec}, idx=self.M["layers"].index(spec))
            else:
                getattr(self, kind)({**LAYER[kind], **spec})
        SR, N = self.SR, self.N
        win = np.ones(N)
        fade = int(self.M.get("silence_fade", 0.05) * SR)
        for a, b in self.SIL:
            a_, b_ = int(a * SR), int(b * SR)
            win[a_:b_] = 0
            win[a_ - fade:a_] = np.linspace(1, 0, fade)
        self.L *= win
        self.R *= win
        ms = {**MASTER, **self.M.get("master", {})}
        x = np.stack([self.L, self.R], 1)
        x /= np.abs(x).max() / ms["peak"]
        raw = os.path.splitext(out)[0] + "_dry.wav"
        with wave.open(raw, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        TOTAL, Ld = self.TOTAL, ms["loudness"]
        filt = f"lowpass=f={ms['lowpass']},highpass=f={ms['highpass']}"
        tail = f"afade=t=out:st={TOTAL - ms['fade_out']}:d={ms['fade_out']},loudnorm=I={Ld['I']}:TP={Ld['TP']}:LRA={Ld['LRA']},atrim=0:{TOTAL}[m]"
        inputs = ["-i", raw]
        rv = ms.get("reverb")
        if rv and rv.get("ir"):
            inputs += ["-i", self.S.rel(rv["ir"])]
            graph = (f"[0:a]{filt},asplit[d][w];[w][1:a]afir=dry=10:wet=10,volume={rv.get('wet', 0.45)}[r];"
                     f"[d][r]amix=inputs=2:normalize=0,{tail}")
        else:
            graph = f"[0:a]{filt},{tail}"
        subprocess.run([self.S.ffmpeg(), "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[m]",
                        "-ar", str(SR), out], check=True)
        if not keep_dry:
            os.remove(raw)
        if self.lib is not None:                          # recorded samples used -> sound credits
            import sfx
            json.dump([{"sound": k, **f} for k, v in self.lib.used.items() for f in v],
                      open(self.S.o("credits_music.json"), "w"), indent=1)
            sfx.write_credits(self.S)
        print(f"music: {out} ({TOTAL}s, {len(self.M.get('layers', []))} layers)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="reel.json (default: $REEL_SPEC)")
    ap.add_argument("--out", help="default OUT/music_pad.wav")
    ap.add_argument("--keep-dry", action="store_true", help="keep the dry mix (<out>_dry.wav) before reverb/loudness")
    a = ap.parse_args()
    S = Spec(a.spec)
    if np is None:
        py = S.voice_python()
        if os.path.abspath(py) == os.path.abspath(sys.executable) or os.environ.get("_REELMUSIC_REEXEC"):
            sys.exit("music.py needs numpy: set $REEL_PYTHON or tools.python to a Python that has it")
        env = dict(os.environ, _REELMUSIC_REEXEC="1")
        sys.exit(subprocess.run([py, os.path.abspath(__file__), *sys.argv[1:], "--spec", S.path], env=env).returncode)
    if "music" not in S.d:
        sys.exit("spec has no \"music\" section")
    Score(S, S.timeline()).render(os.path.abspath(a.out or S.o("music_pad.wav")), a.keep_dry)


if __name__ == "__main__":
    main()
