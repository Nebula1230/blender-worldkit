"""Synthesised instruments for post/music.py (numpy only, deterministic for a given numpy Generator).

    import numpy as np, musicinst as mi
    rng = np.random.default_rng(3)
    x = mi.ney_phrase([(0.0, 0.8, 74.0, None), (0.8, 1.6, 75.5, None)], 48000, rng)    # breathy reed flute line
    y = mi.ks_pluck(146.8, 1.5, 48000, rng)                                          # one oud course (Karplus-Strong)
    d = mi.drum_stroke("darbuka", "D", 48000, rng)                                    # doum / tek / ka / slap
    s = mi.sistrum_shake(48000, rng)                                                  # metal jingles
    r = mi.reed_drone(146.8, 10.0, 48000, rng)                                        # arghul-like double reed drone

Every function returns a mono float64 array (peak about 1 before levels). They are sketches built from physical
ideas (noise-excited partials, plucked-string delay line, membrane modes, inharmonic jingles, buzzy reed with
formants), meant to sit under a narration, not to replace a recording: music.py uses CC0 recordings from the sound
library when a layer asks for them and the files exist, and these voices otherwise.
"""
import numpy as np


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def smooth_noise(rng, n, sr, rate):
    """Band-limited random curve in [-1, 1]: random points at `rate` per second, interpolated (cosine)."""
    k = max(2, int(n / sr * rate) + 2)
    pts = rng.uniform(-1, 1, k)
    x = np.arange(n) * (k - 1) / max(1, n - 1)
    i = np.minimum(x.astype(int), k - 2)
    f = x - i
    f = (1 - np.cos(np.pi * f)) / 2
    return pts[i] * (1 - f) + pts[i + 1] * f


def box(x, w):
    """Moving average of width w samples (cumsum): a cheap low-pass / glide smoother."""
    w = max(1, int(w))
    if w == 1:
        return x
    c = np.cumsum(np.concatenate([np.full(w // 2, x[0]), x, np.full(w - w // 2, x[-1])]))
    return (c[w:] - c[:-w])[:len(x)] / w


def band_noise(rng, n, sr, lo, hi):
    """White noise band-passed to [lo, hi] Hz (FFT mask, soft edges)."""
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    m = np.clip((f - lo * 0.7) / (lo * 0.3 + 1e-9), 0, 1) * np.clip((hi * 1.3 - f) / (hi * 0.3), 0, 1)
    y = np.fft.irfft(X * m, n)
    return y / (np.abs(y).max() + 1e-12)


def fft_convolve(x, ir):
    n = len(x) + len(ir) - 1
    nf = 1 << int(np.ceil(np.log2(n)))
    return np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:len(x)]


# ---------------------------------------------------------------------- ney (end-blown reed flute)
NEY = {"partials": [1.0, 0.42, 0.20, 0.11, 0.06, 0.035], "breath": 0.35, "chiff": 0.5, "glide": 0.07,
       "vibrato": {"rate": 5.0, "depth": 16, "delay": 0.32, "ramp": 0.45}, "drift": 4.0, "attack": 0.12,
       "release": 0.28, "swell": 0.18, "noise_bw": 70.0}


def _line(notes, sr, rng, P, vib):
    """A legato line's pitch (Hz per sample: glides, delayed vibrato, drift) and amplitude shape (per-note swells,
    ornaments softer). -> (n, t, f, amp, end)"""
    end = max(t + d for t, d, _, _ in notes)
    n = int((end + P["release"]) * sr) + 1
    tt = np.arange(n) / sr
    m = np.full(n, float(notes[0][2]))
    amp = np.zeros(n)
    vdepth = np.zeros(n)
    for (t, d, note, orn) in notes:
        i, j = int(t * sr), min(n, int((t + d) * sr) + 1)
        m[i:] = note
        lt = tt[i:j] - t
        if orn:
            amp[i:j] = 0.8
        else:
            u = np.clip(lt / max(d, 1e-3), 0, 1)
            amp[i:j] = 1 + P["swell"] * np.sin(np.pi * u) * min(1.0, d / 1.2)
            if d > 0.5:
                vdepth[i:j] = np.clip((lt - vib["delay"]) / vib["ramp"], 0, 1)
    m = box(m, P["glide"] * sr)
    rate = vib["rate"] * (1 + 0.08 * smooth_noise(rng, n, sr, 0.7))
    ph_v = 2 * np.pi * np.cumsum(rate) / sr
    m = m + (vib["depth"] / 100) * box(vdepth, 0.1 * sr) * np.sin(ph_v + rng.uniform(0, 6.28))
    m = m + (P["drift"] / 100) * smooth_noise(rng, n, sr, 0.6)
    return n, tt, hz(m), amp, end


def ney_phrase(notes, sr, rng, **kw):
    """One legato phrase: notes [(t, dur, midi, orn)] with t relative to the phrase start -> mono signal.
    The tone is breath noise exciting the reed's partials (narrow noise bands around each harmonic) plus a little
    pure tone, a breath 'chiff' at the attack, glides between notes, slow delayed vibrato on long notes."""
    P = {**NEY, **kw}
    vib = {**NEY["vibrato"], **(kw.get("vibrato") or {})}
    n, tt, f, amp, end = _line(notes, sr, rng, P, vib)
    phase = 2 * np.pi * np.cumsum(f) / sr
    sig = np.zeros(n)
    bw = P["noise_bw"]
    for k, a in enumerate(P["partials"], 1):
        if (f * k).max() > sr * 0.45:
            break
        car = np.sin(k * phase + rng.uniform(0, 6.28))
        nb = smooth_noise(rng, n, sr, bw * (1 + 0.3 * k))           # slow random amplitude = a noise band at k*f
        tone = (1 - P["breath"]) * car
        breathy = P["breath"] * car * (0.6 + 0.8 * nb)
        sig += a * (tone + breathy)
    hiss = band_noise(rng, n, sr, 1800, 7000) * 0.06 * P["breath"]
    env = box(amp, 0.04 * sr)
    a_n = int(P["attack"] * sr)
    env[:a_n] *= np.linspace(0, 1, a_n) ** 1.5
    r_n = int(P["release"] * sr)
    stop = int(end * sr)
    env[stop:] = 0
    env[max(0, stop - r_n):stop] *= np.linspace(1, 0, min(r_n, stop))
    out = sig * env + hiss * (0.4 + env)
    ch = int(0.09 * sr)                                              # breath chiff at the phrase attack
    out[:ch] += band_noise(rng, ch, sr, 900, 5000) * np.exp(-np.arange(ch) / (0.025 * sr)) * P["chiff"] * 0.5
    out[stop + r_n:] = 0
    return out / (np.abs(out).max() + 1e-12)


# ---------------------------------------------------------------------- oud (plucked double course)
def ks_pluck(f, dur, sr, rng, t60=None, bright=0.55, pick=0.14, damp_after=None):
    """Karplus-Strong string at f Hz for dur seconds (vectorised one period at a time), fractional pitch by
    resampling. bright: excitation brightness (0 dull .. 1 bright); pick: plucking position (comb on the
    excitation); damp_after: seconds after which the string is muted (palm / next stroke)."""
    t60 = t60 or 2.6 * (110.0 / f) ** 0.35
    N = max(2, int(sr / f - 0.5))
    f_ks = sr / (N + 0.5)
    ratio = f / f_ks
    n = int(dur * sr * ratio) + N + 2
    exc = rng.uniform(-1, 1, N)
    exc = bright * exc + (1 - bright) * box(exc, 6)
    exc = exc - np.roll(exc, max(1, int(pick * N)))
    g = 10 ** (-3 / (t60 * f_ks))
    y = np.zeros(n + N)
    y[:N] = exc
    k = 1
    while k * N < n:
        a, b = k * N, min(n, (k + 1) * N)
        prev = y[a - N:b - N]
        prev2 = np.concatenate([[y[a - N - 1] if a - N - 1 >= 0 else 0.0], y[a - N:b - N - 1]])
        y[a:b] = g * (0.5 * prev + 0.5 * prev2)
        k += 1
    y = y[:n]
    m = int(dur * sr)
    out = np.interp(np.arange(m) * ratio, np.arange(n), y)
    if damp_after is not None and damp_after < dur:
        i = int(damp_after * sr)
        out[i:] *= np.exp(-np.arange(m - i) / (0.04 * sr))
    return out


def oud_note(f, dur, sr, rng, vel=1.0, course_detune=2.5, ring=0.35, tremolo=None, bright=0.55):
    """A plucked oud note on a double course (two strings, slightly detuned and offset). tremolo: re-plucks per
    second (risha tremolo) across dur. ring: seconds the string rings past dur before being damped."""
    total = dur + ring
    strokes = [0.0]
    if tremolo:
        strokes = list(np.arange(0, dur, 1.0 / tremolo))
    out = np.zeros(int(total * sr) + 1)
    for q, s0 in enumerate(strokes):
        rem = total - s0
        nxt = strokes[q + 1] - s0 if q + 1 < len(strokes) else dur - s0 + ring * 0.5
        v = vel * (1.0 if q == 0 else (0.75 if q % 2 else 0.62))
        length = min(rem, nxt + 0.2)                     # the next stroke (or the damping) ends this one
        for c, det in enumerate((-course_detune / 2, course_detune / 2)):
            x = ks_pluck(f * 2 ** (det / 1200), length, sr, rng, bright=bright * (0.9 + 0.2 * vel),
                         damp_after=nxt + 0.01)
            i = int((s0 + 0.0025 * c) * sr)
            j = min(len(out), i + len(x))
            out[i:j] += x[:j - i] * v * 0.5
    fade = int(0.03 * sr)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out


OUD_BODY = [(105, 0.09, 1.0), (215, 0.06, 0.8), (380, 0.04, 0.6), (560, 0.03, 0.45), (900, 0.02, 0.3),
            (1500, 0.012, 0.2), (2600, 0.008, 0.12)]


def body_ir(sr, modes=OUD_BODY, dry=1.0, length=0.25):
    """Impulse response of a wooden body: a direct impulse plus damped resonances (freq, decay s, amp)."""
    t = np.arange(int(length * sr)) / sr
    ir = np.zeros_like(t)
    for f, d, a in modes:
        ir += a * np.sin(2 * np.pi * f * t) * np.exp(-t / d)
    ir = ir / (np.abs(np.fft.rfft(ir)).max() + 1e-12)
    ir[0] += dry
    return ir


# ---------------------------------------------------------------------- membrane drums
DRUMS = {
    # kind: per stroke (f0 Hz range, pitch drop, mode decays scale, noise band, noise level, length s)
    "darbuka": {"D": dict(f0=(92, 108), drop=0.28, decay=0.32, band=(80, 900), noise=0.18, length=0.7, ring=1.0),
                "T": dict(f0=(480, 560), drop=0.05, decay=0.07, band=(1800, 7500), noise=0.55, length=0.3, ring=0.6),
                "k": dict(f0=(430, 500), drop=0.04, decay=0.05, band=(1500, 6000), noise=0.45, length=0.22, ring=0.4),
                "S": dict(f0=(180, 220), drop=0.1, decay=0.12, band=(700, 6000), noise=0.7, length=0.4, ring=0.6)},
    "frame": {"D": dict(f0=(56, 66), drop=0.2, decay=0.55, band=(60, 700), noise=0.25, length=1.2, ring=1.0, snare=0.25),
              "T": dict(f0=(240, 300), drop=0.05, decay=0.12, band=(900, 5000), noise=0.5, length=0.5, ring=0.6, snare=0.35),
              "k": dict(f0=(220, 270), drop=0.04, decay=0.08, band=(800, 4000), noise=0.4, length=0.35, ring=0.4, snare=0.2),
              "S": dict(f0=(110, 140), drop=0.1, decay=0.2, band=(500, 5000), noise=0.7, length=0.6, ring=0.6, snare=0.4)},
    # cinematic low drum (taiko-like): huge low doum (D), soft don (k), wooden rim click (T)
    "taiko": {"D": dict(f0=(42, 52), drop=0.45, decay=0.95, band=(30, 500), noise=0.35, length=2.4, ring=0.9),
              "k": dict(f0=(52, 62), drop=0.3, decay=0.6, band=(40, 500), noise=0.25, length=1.6, ring=0.85),
              "T": dict(f0=(850, 1050), drop=0.02, decay=0.025, band=(1500, 6500), noise=0.9, length=0.15, ring=0.3),
              "S": dict(f0=(60, 72), drop=0.35, decay=0.5, band=(200, 4000), noise=0.7, length=1.4, ring=0.8)},
}
MODES = [(1.0, 1.0, 1.0), (1.594, 0.55, 0.55), (2.136, 0.38, 0.4), (2.296, 0.28, 0.35), (2.653, 0.22, 0.3),
         (2.918, 0.14, 0.25), (3.156, 0.1, 0.2)]     # circular membrane ratios, amplitude, decay scale


def drum_stroke(kind, stroke, sr, rng, vel=1.0):
    """A membrane stroke: doum (D), tek (T), ka (k), slap (S) of a darbuka, a frame drum (bendir, with its
    snare buzz) or a cinematic low drum ("taiko"). Modes of a circular membrane with a pitch drop, skin noise."""
    P = DRUMS[kind][stroke]
    n = int(P["length"] * sr)
    t = np.arange(n) / sr
    f0 = rng.uniform(*P["f0"])
    out = np.zeros(n)
    bend = 1 + P["drop"] * np.exp(-t / 0.025)
    for r, a, ds in MODES:
        f = f0 * r * bend
        if f[0] > sr * 0.45:
            continue
        ph = 2 * np.pi * np.cumsum(f) / sr
        out += a * P["ring"] ** (r - 1) * np.sin(ph + rng.uniform(0, 6.28)) * np.exp(-t / (P["decay"] * ds))
    nz = band_noise(rng, n, sr, *P["band"]) * np.exp(-t / (0.012 + 0.02 * (stroke == "D")))
    out = out / (np.abs(out).max() + 1e-12) + P["noise"] * nz * (0.6 + 0.4 * vel)
    if P.get("snare"):                                   # bendir snares buzzing against the skin
        buzz = band_noise(rng, n, sr, 2000, 8000) * np.abs(out) ** 0.7 * np.exp(-t / (P["decay"] * 0.7))
        out += P["snare"] * buzz
    out[:int(0.0015 * sr)] *= np.linspace(0, 1, int(0.0015 * sr))
    return out / (np.abs(out).max() + 1e-12)


def centroid(x, sr, dur=0.12):
    s = np.abs(np.fft.rfft(x[:int(dur * sr)] * np.hanning(min(len(x), int(dur * sr)))))
    f = np.fft.rfftfreq(min(len(x), int(dur * sr)), 1 / sr)
    return float((s * f).sum() / (s.sum() + 1e-12))


def classify_strokes(samples, sr, names=None, mapping="auto"):
    """Recorded drum hits -> {"D": [...], "T": [...], "k": [...]} (lists of indices into samples).
    mapping "auto": by spectral centroid (lowest third = doum, highest = tek, the middle = ka; with fewer than
    three files, ka reuses the teks). mapping {"D": regex, ...}: by file name."""
    import re
    if mapping != "auto":
        return {s: [i for i, nm in enumerate(names or []) if re.search(rx, nm)] for s, rx in mapping.items()}
    order = sorted(range(len(samples)), key=lambda i: centroid(samples[i], sr))
    k = len(order)
    if k == 0:
        return {}
    if k < 3:
        return {"D": order[:1], "T": order[-1:], "k": order[-1:]}
    third = max(1, k // 3)
    return {"D": order[:third], "k": order[third:k - third] or order[-third:], "T": order[k - third:]}


# ---------------------------------------------------------------------- sistrum (metal jingles)
def sistrum_shake(sr, rng, length=0.45, jingles=7, hits=(3, 6), lo=2600, hi=8200, spread=0.09):
    """One shake: several jingle impacts spread over `spread` s, each jingle a few inharmonic partials."""
    n = int(length * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    freqs = [(rng.uniform(lo, hi), rng.uniform(1.3, 1.9), rng.uniform(2.4, 3.2)) for _ in range(jingles)]
    nh = int(rng.integers(hits[0], hits[1] + 1))
    starts = np.sort(rng.uniform(0, spread, nh))
    starts[0] = 0.0
    for q, s in enumerate(starts):
        i = int(s * sr)
        tt = t[:n - i]
        a = 0.85 ** q
        for f, r2, r3 in freqs:
            d = rng.uniform(0.04, 0.14)
            ph = rng.uniform(0, 6.28, 3)
            x = (np.sin(2 * np.pi * f * tt + ph[0]) + 0.5 * np.sin(2 * np.pi * f * r2 * tt + ph[1])
                 + 0.25 * np.sin(2 * np.pi * f * r3 * tt + ph[2]))
            out[i:] += a * rng.uniform(0.4, 1.0) * x * np.exp(-tt / d)
    out += band_noise(rng, n, sr, 3000, 9000) * np.exp(-t / 0.02) * 0.4
    return out / (np.abs(out).max() + 1e-12)


# ---------------------------------------------------------------------- arghul (double-reed drone)
REED = {"detune": 4.0, "breath": 0.15, "swell": 0.18, "swell_rate": 0.12, "wander": 3.0, "even": 0.45,
        "formants": [[650, 1.2, 300], [1500, 0.7, 400], [2700, 0.35, 600]], "max_hz": 7000}


def reed_table(f, size=4096, even=0.45, formants=REED["formants"], max_hz=7000):
    """One cycle of a buzzy reed tone at f: harmonics 1/k (even ones weaker) shaped by formant bumps."""
    ph = np.arange(size) / size * 2 * np.pi
    w = np.zeros(size)
    k = 1
    while k * f < max_hz:
        a = (1.0 if k % 2 else even) / k
        a *= 1 + sum(g * np.exp(-((k * f - F) / bw) ** 2) for F, g, bw in formants)
        w += a * np.sin(k * ph)
        k += 1
    return w / (np.abs(w).max() + 1e-12)


def reed_drone(f, dur, sr, rng, **kw):
    """An arghul-like drone: two reed pipes (beating `detune` cents apart), circular breathing (no gaps), slow
    swells, pitch wander, breath noise around the formants."""
    P = {**REED, **kw}
    n = int(dur * sr)
    tab = reed_table(f, even=P["even"], formants=P["formants"], max_hz=P["max_hz"])
    size = len(tab)
    out = np.zeros(n)
    for c, det in enumerate((-P["detune"] / 2, P["detune"] / 2)):
        cents = det + P["wander"] * smooth_noise(rng, n, sr, 0.25)
        fr = f * 2 ** (cents / 1200)
        ph = (np.cumsum(fr) / sr + rng.uniform(0, 1)) % 1.0
        out += np.interp(ph * size, np.arange(size + 1), np.concatenate([tab, tab[:1]]))
    sw = 1 + P["swell"] * smooth_noise(rng, n, sr, P["swell_rate"])
    br = band_noise(rng, n, sr, 900, 3500) * P["breath"] * 0.25 * (1 + smooth_noise(rng, n, sr, 3.0) * 0.5)
    return (out * 0.5 * sw + br) / (1 + P["swell"])


# ---------------------------------------------------------------------- recorded notes (CC0 samples)
def estimate_f0(x, sr, lo=60.0, hi=1500.0, min_corr=0.5):
    """Pitch of a recorded note (autocorrelation of its loudest 0.25 s), or None when it is not clearly pitched."""
    w = int(0.25 * sr)
    if len(x) < w:
        return None
    hop = w // 2
    rms = [np.sqrt((x[i:i + w] ** 2).mean()) for i in range(0, len(x) - w, hop)] or [0]
    i = int(np.argmax(rms)) * hop
    seg = x[i:i + w] - x[i:i + w].mean()
    nf = 1 << int(np.ceil(np.log2(2 * w)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(seg, nf)) ** 2, nf)[:w]
    ac /= ac[0] + 1e-12
    a, b = int(sr / hi), min(w - 2, int(sr / lo))
    k = a + int(np.argmax(ac[a:b]))
    if ac[k] < min_corr:
        return None
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    k = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    return sr / k


def sustain(x, n, sr, xf=0.05):
    """x stretched to n samples: the attack kept, the middle (30-80 %) looped with crossfades."""
    if len(x) >= n:
        return x[:n].copy()
    a, b = int(0.3 * len(x)), int(0.8 * len(x))
    loop = x[a:b]
    f = min(int(xf * sr), len(loop) // 3)
    out = list(x[:b])
    out = np.array(out)
    ramp = np.linspace(0, 1, f) if f > 0 else np.zeros(0)
    while len(out) < n:
        if f > 0:
            out[-f:] = out[-f:] * ramp[::-1] + loop[:f] * ramp
            out = np.concatenate([out, loop[f:]])
        else:
            out = np.concatenate([out, loop])
    return out[:n]


def sampled_phrase(bank, notes, sr, release=0.15):
    """A phrase from recordings: each note [(t, dur, midi, orn)] re-pitched from the nearest recording (bank:
    [(mono, root midi, name)]), sustained by looping, 30 ms attack, `release` s fade."""
    end = max(t + d for t, d, _, _ in notes)
    out = np.zeros(int((end + release) * sr) + 1)
    for t, d, m, _ in notes:
        x, root, _ = min(bank, key=lambda b: abs(b[1] - m))
        r = 2 ** ((m - root) / 12)
        y = np.interp(np.arange(int(len(x) / r)) * r, np.arange(len(x)), x)
        n = int((d + release) * sr)
        y = sustain(y, n, sr)
        e = np.ones(n)
        a_n, r_n = min(n, int(0.03 * sr)), min(n, int(release * sr))
        e[:a_n] = np.linspace(0, 1, a_n)
        e[n - r_n:] *= np.linspace(1, 0, r_n)
        i = int(t * sr)
        j = min(len(out), i + n)
        out[i:j] += (y * e)[:j - i]
    return out / (np.abs(out).max() + 1e-12)


# ---------------------------------------------------------------------- epic / cinematic voices
DUDUK = {"glide": 0.12, "vibrato": {"rate": 5.2, "depth": 22, "delay": 0.45, "ramp": 0.6}, "drift": 5.0,
         "attack": 0.22, "release": 0.45, "swell": 0.35, "breath": 0.12,
         "formants": [[550, 1.4, 260], [1250, 0.8, 380], [2600, 0.3, 600]], "even": 0.35, "max_hz": 6500}


def duduk_phrase(notes, sr, rng, **kw):
    """A double-reed lead (duduk / mizmar family): buzzy reed wavetable with formants, the buzz growing with the
    breath (a darker table blended into a brighter one), slow swelling attacks, wide delayed vibrato, long glides."""
    P = {**DUDUK, **kw}
    vib = {**DUDUK["vibrato"], **(kw.get("vibrato") or {})}
    n, tt, f, amp, end = _line(notes, sr, rng, P, vib)
    fm = float(np.median(f[: int(end * sr)])) if end > 0 else float(f[0])
    bright = reed_table(fm, even=P["even"], formants=P["formants"], max_hz=P["max_hz"])
    dark = reed_table(fm, even=P["even"] * 0.6, formants=P["formants"], max_hz=P["max_hz"] * 0.35)
    size = len(bright)
    ph = (np.cumsum(f) / sr + rng.uniform(0, 1)) % 1.0
    idx = ph * size
    xb = np.interp(idx, np.arange(size + 1), np.concatenate([bright, bright[:1]]))
    xd = np.interp(idx, np.arange(size + 1), np.concatenate([dark, dark[:1]]))
    env = box(amp, 0.06 * sr)
    a_n = int(P["attack"] * sr)
    env[:a_n] *= np.linspace(0, 1, a_n) ** 2
    stop = int(end * sr)
    r_n = min(int(P["release"] * sr), stop)
    env[stop:] = 0
    env[stop - r_n:stop] *= np.linspace(1, 0, r_n)
    b = np.clip(env / (1 + P["swell"]), 0, 1) ** 1.5                    # louder = buzzier
    out = (xd * (1 - b) + xb * b) * env
    out += band_noise(rng, n, sr, 900, 4000) * P["breath"] * 0.3 * env
    return out / (np.abs(out).max() + 1e-12)


def harp_note(f, dur, sr, rng, bright=0.75):
    """A plucked gut/nylon harp string: Karplus-Strong plucked near the middle (mellow), long ring."""
    x = ks_pluck(f, dur, sr, rng, t60=3.4 * (220.0 / f) ** 0.35, bright=bright, pick=0.42)
    a = int(0.003 * sr)
    x[:a] *= np.linspace(0, 1, a)
    return x / (np.abs(x).max() + 1e-12)


def saw_table(f, size=4096, cut=3000.0, max_hz=12000.0):
    """One cycle of a warm band-limited sawtooth at f (bowed-string source), rolled off above `cut`."""
    ph = np.arange(size) / size * 2 * np.pi
    w = np.zeros(size)
    k = 1
    while k * f < max_hz and k < 400:
        w += np.sin(k * ph) / k / (1 + (k * f / cut) ** 2)
        k += 1
    return w / (np.abs(w).max() + 1e-12)


VOWELS = {   # female choir formants: (Hz, gain, width Hz)
    "a": [(850, 1.0, 160), (1220, 0.6, 200), (2810, 0.25, 300), (3800, 0.12, 400)],
    "o": [(500, 1.0, 140), (900, 0.55, 180), (2830, 0.15, 300)],
    "u": [(330, 1.0, 120), (760, 0.4, 160), (2700, 0.1, 300)],
    "e": [(500, 1.0, 140), (2000, 0.4, 220), (2900, 0.25, 300)],
    "i": [(310, 1.0, 120), (2800, 0.35, 260), (3300, 0.25, 320)],
}


def vowel_table(f, vowel="a", size=4096, max_hz=9000.0):
    """One cycle of a sung vowel at f: a glottal source (harmonics falling ~ -9 dB/oct) shaped by formants."""
    ph = np.arange(size) / size * 2 * np.pi
    w = np.zeros(size)
    fm = VOWELS[vowel]
    k = 1
    while k * f < max_hz and k < 400:
        a = k ** -1.5 * (0.04 + sum(g * np.exp(-((k * f - F) / bw) ** 2) for F, g, bw in fm))
        w += a * np.sin(k * ph)
        k += 1
    return w / (np.abs(w).max() + 1e-12)


def ensemble(table, f, n, sr, rng, voices=6, detune=9.0, vib_rate=5.0, vib_depth=7.0, wander=4.0, motion=0.15):
    """A section of `voices` players/singers on one note: detuned spread, own vibrato and pitch wander each, slow
    random level motion (the chorus of a real section). table: one cycle (saw_table / vowel_table)."""
    size = len(table)
    ext = np.concatenate([table, table[:1]])
    t = np.arange(n) / sr
    out = np.zeros(n)
    for v in range(voices):
        det = ((v - (voices - 1) / 2) / max(1.0, (voices - 1) / 2)) * detune
        cents = (det + wander * smooth_noise(rng, n, sr, 0.3)
                 + vib_depth * np.sin(2 * np.pi * vib_rate * (1 + 0.12 * rng.uniform(-1, 1)) * t + rng.uniform(0, 6.28)))
        ph = (np.cumsum(f * 2 ** (cents / 1200)) / sr + rng.uniform(0, 1)) % 1.0
        out += np.interp(ph * size, np.arange(size + 1), ext) * (1 + motion * smooth_noise(rng, n, sr, 0.4))
    return out / voices


def pad_chord(kind, notes, dur, sr, rng, attack=1.2, release=1.5, vowel="a", voices=6, detune=9.0, breath=0.04):
    """A sustained chord (fractional MIDI notes) of a string section ("strings") or a choir ("choir"),
    dur seconds + release, with slow attack. -> mono."""
    n = int((dur + release) * sr)
    out = np.zeros(n)
    for m in notes:
        f = float(hz(m))
        tab = saw_table(f) if kind == "strings" else vowel_table(f, vowel)
        out += ensemble(tab, f, n, sr, rng, voices=voices, detune=detune,
                        vib_rate=5.0 if kind == "strings" else 5.5, vib_depth=6.0 if kind == "strings" else 12.0)
    if kind == "choir" and breath:
        out += band_noise(rng, n, sr, 700, 4000) * breath * len(notes) * 0.3
    e = np.ones(n)
    a_n, r_n = min(n, int(attack * sr)), min(n, int(release * sr))
    e[:a_n] = np.sin(np.linspace(0, np.pi / 2, a_n)) ** 2
    e[n - r_n:] *= np.cos(np.linspace(0, np.pi / 2, r_n)) ** 2
    return out * e / max(1, len(notes))


def hall_ir(sr, rt60=2.2, predelay=0.02, low=1.15, damp=0.45, early=10, width=1.0, seed=0, length=None):
    """A warm concert-hall impulse response, built procedurally (stereo, (n, 2)): early reflections in the first
    ~80 ms, then a diffuse tail whose lows ring `low` x rt60 and highs `damp` x rt60 (warm, never metallic)."""
    rng = np.random.default_rng(seed)
    L = int((length or rt60 * 1.3) * sr)
    t = np.arange(L) / sr
    f = np.fft.rfftfreq(L, 1 / sr)
    out = np.zeros((L, 2))
    p0 = int(predelay * sr)
    for c in range(2):
        X = np.fft.rfft(rng.standard_normal(L))
        tail = np.zeros(L)
        for lo, hi, r in ((0, 300, rt60 * low), (300, 3000, rt60), (3000, sr, rt60 * damp)):
            tail += np.fft.irfft(X * ((f >= lo) & (f < hi)), L) * np.exp(-6.91 * t / r)
        tail[:p0] = 0
        b = int(0.04 * sr)
        tail[p0:p0 + b] *= np.linspace(0, 1, b)
        er = np.zeros(L)
        for k in range(early):
            i = p0 + int(rng.uniform(0.002, 0.08) * sr)
            er[i] += rng.choice([-1, 1]) * 0.6 * 0.82 ** k
        out[:, c] = tail / (np.sqrt((tail ** 2).sum()) + 1e-12) * 3 + er * 0.25
    if width < 1:
        m = out.mean(1, keepdims=True)
        out = m + (out - m) * width
    out[0] += 0.0
    return out / (np.abs(out).max() + 1e-12)
