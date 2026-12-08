"""Procedural sound effects (numpy only): the fallback that keeps a reel's sound build from ever failing.

    from sfxgen import generate, GENERATORS
    x = generate("thud", sr=48000, seed=3)            # float32, mono (N,) or stereo (N, 2), peak <= 1
    x = generate("wind", sr=48000, seed=1, dur=8.0)   # beds take a duration

Every generator is deterministic for a given seed. They are sketches of the real sound (good enough under a voice
and music), not replacements for recordings: sfx.py prefers library/CC0 files and uses these only when none exist.
Kinds: thud, creak, rope_creak, splash, wind, water, river, chisel, crowd, cheer, birds, drum, sail_flap, oars,
riser, swell, hit, resolve, breath, bustle, pigeons.
"""
import numpy as np


# ---------------------------------------------------------------------- DSP helpers
def env_adsr(n, sr, a=0.005, d=0.1, s=0.0, r=0.1):
    t = np.arange(n) / sr
    e = np.where(t < a, t / max(a, 1e-6), np.maximum(s, 1 - (t - a) / max(d, 1e-6) * (1 - s)))
    if r > 0:
        tail = int(r * sr)
        if tail and tail < n:
            e[-tail:] *= np.linspace(1, 0, tail)
    return e


def spectral(x, sr, gain, hop=512):
    """Time-varying filter: gain(freqs [Hz], t [s]) -> magnitude per bin (broadcast). STFT with Hann, 4x overlap."""
    n = 2048
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n), x, np.zeros(n)])
    frames = 1 + (len(pad) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    spec = np.fft.rfft(pad[idx] * win, axis=1)
    f = np.fft.rfftfreq(n, 1 / sr)[None, :]
    t = ((np.arange(frames) * hop + n / 2 - n) / sr)[:, None]
    spec *= gain(f, t)
    out = np.zeros(len(pad))
    norm = np.zeros(len(pad))
    y = np.fft.irfft(spec, n, axis=1) * win
    np.add.at(out, idx, y)
    np.add.at(norm, idx, np.broadcast_to(win ** 2, y.shape))
    out /= np.maximum(norm, 1e-6)
    return out[n:n + len(x)]


def band(f0, f1, slope=2.0):
    """Band-pass magnitude (smooth): 1 inside [f0, f1], rolling off by `slope` (power) outside."""
    def g(f, t):
        lo = np.where(f < f0, (np.maximum(f, 1) / f0) ** slope, 1.0)
        hi = np.where(f > f1, (f1 / np.maximum(f, 1)) ** slope, 1.0)
        return lo * hi
    return g


def lowpass(fc, slope=2.0):
    return lambda f, t: np.where(f > fc, (fc / np.maximum(f, 1)) ** slope, 1.0)


def norm(x, peak=0.9):
    m = np.abs(x).max()
    return (x * (peak / m) if m > 0 else x).astype(np.float32)


def stereo(x, width, rng, sr=48000):
    """Decorrelated stereo from mono: a short delay on one side, mixed by width (0 = mono)."""
    d = int(rng.uniform(0.007, 0.017) * sr)
    r = np.concatenate([np.zeros(d), x[:-d]]) if d < len(x) else x
    return np.stack([x, (1 - width) * x + width * r], 1)


def smooth_noise(rng, n, sr, rate):
    """Slowly varying positive control signal (0..1) at about `rate` Hz."""
    k = max(2, int(n / sr * rate) + 2)
    pts = rng.uniform(0, 1, k)
    return np.interp(np.arange(n), np.linspace(0, n, k), pts)


# ---------------------------------------------------------------------- generators
def thud(sr, rng, dur=1.4, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 38 + 55 * np.exp(-t / 0.05)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.28)
    knock = spectral(rng.standard_normal(n), sr, band(60, 900)) * np.exp(-t / 0.03)
    grit = spectral(rng.standard_normal(n), sr, band(800, 5000)) * np.exp(-t / 0.08) * 0.15
    dust = spectral(rng.standard_normal(n), sr, band(1500, 9000)) * env_adsr(n, sr, 0.04, 0.6, 0, 0.3) * 0.04
    return norm(body * 1.0 + knock * 0.6 + grit + dust)


def creak(sr, rng, dur=1.6, f0=None, **_):
    """Wood/rope stick-slip: a train of tiny clicks whose rate glides, through resonances."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0 = f0 or rng.uniform(70, 140)
    rate = f0 * (1 + 0.6 * np.sin(np.pi * t / dur) + 0.15 * smooth_noise(rng, n, sr, 6))
    ph = np.cumsum(rate) / sr
    clicks = (np.diff(np.floor(ph), prepend=0) > 0).astype(float) * (0.6 + 0.4 * rng.uniform(size=n))
    res = 0
    for fc in (rng.uniform(350, 600), rng.uniform(900, 1400), rng.uniform(2000, 3000)):
        res = res + spectral(clicks, sr, band(fc * 0.85, fc * 1.15, 3))
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.7
    return norm(res * e)


def rope_creak(sr, rng, dur=1.2, **kw):
    return creak(sr, rng, dur=dur, f0=rng.uniform(45, 80))


def splash(sr, rng, dur=1.5, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n)
    body = spectral(noise, sr, lambda f, tt: band(300, 6000)(f, tt) * np.exp(-np.maximum(tt, 0) / 0.25)
                    * (1 + 2 * np.exp(-((f - 900) / 600) ** 2)))
    e = env_adsr(n, sr, 0.004, 0.5, 0, 0.4)
    drops = np.zeros(n)
    for _ in range(int(rng.uniform(25, 45))):
        i = int(rng.uniform(0.05, dur * 0.8) * sr)
        m = int(0.03 * sr)
        tt = np.arange(m) / sr
        fq = rng.uniform(600, 2200) * (1 + 3 * tt / 0.03)
        if i + m < n:
            drops[i:i + m] += np.sin(2 * np.pi * np.cumsum(fq) / sr) * np.exp(-tt / 0.008) * rng.uniform(0.1, 0.4)
    return norm(body * e + drops)


def wind(sr, rng, dur=8.0, **_):
    n = int(dur * sr)
    gust = 0.35 + 0.65 * smooth_noise(rng, n, sr, 0.4)
    x = spectral(rng.standard_normal(n), sr, lambda f, t: band(80, 900, 1.5)(f, t) * (1 + 1.5 * np.exp(-((f - 400) / 300) ** 2)))
    whistle = spectral(rng.standard_normal(n), sr, band(1100, 1500, 4)) * 0.15 * smooth_noise(rng, n, sr, 0.3)
    return norm(stereo((x + whistle) * gust, 0.6, rng))


def water(sr, rng, dur=8.0, **_):
    """Lapping water: low swells plus bubbles."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    lap = spectral(rng.standard_normal(n), sr, band(150, 2500, 1.5)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6)) ** 2)
    bub = np.zeros(n)
    for _ in range(int(dur * 18)):
        i = int(rng.uniform(0, dur) * sr)
        m = int(rng.uniform(0.01, 0.04) * sr)
        tt = np.arange(m) / sr
        fq = rng.uniform(400, 1500) * (1 + 2.5 * tt / max(tt[-1], 1e-3))
        if i + m < n:
            bub[i:i + m] += np.sin(2 * np.pi * np.cumsum(fq) / sr) * np.exp(-tt / 0.01) * rng.uniform(0.05, 0.25)
    return norm(stereo(lap + bub, 0.7, rng))


def river(sr, rng, dur=8.0, **_):
    n = int(dur * sr)
    flow = spectral(rng.standard_normal(n), sr, lambda f, t: band(100, 4000, 1.2)(f, t) * (200 / np.maximum(f, 200)) ** 0.5)
    return norm(stereo(flow * (0.8 + 0.2 * smooth_noise(rng, n, sr, 1.5)), 0.8, rng) * 0.7 + water(sr, rng, dur) * 0.3)


def chisel(sr, rng, dur=0.5, **_):
    """Copper chisel struck by a wooden mallet: a dull knock plus an inharmonic metallic ring."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    knock = spectral(rng.standard_normal(n), sr, band(200, 2500)) * np.exp(-t / 0.012)
    ring = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / d)
               for f, a, d in ((rng.uniform(2300, 2800), 0.5, 0.05), (rng.uniform(3900, 4600), 0.35, 0.03),
                               (rng.uniform(6100, 7000), 0.2, 0.02)))
    chip = spectral(rng.standard_normal(n), sr, band(3000, 10000)) * np.exp(-t / 0.006) * 0.4
    return norm(knock * 0.9 + ring * 0.6 + chip)


def _babble(sr, rng, n, voices, lo, hi, rate):
    out = np.zeros(n)
    for _ in range(voices):
        syl = smooth_noise(rng, n, sr, rate * rng.uniform(0.7, 1.3)) ** 3
        f1 = rng.uniform(lo, hi)
        v = spectral(rng.standard_normal(n), sr, lambda f, t: band(f1 * 0.6, f1 * 1.6, 2)(f, t) + 0.5 * band(f1 * 2.2, f1 * 3.2, 3)(f, t))
        out += v * syl * rng.uniform(0.5, 1.0)
    return out


def crowd(sr, rng, dur=8.0, **_):
    """Murmur of many distant voices (no words): band-limited noise with syllable-rate envelopes."""
    n = int(dur * sr)
    x = _babble(sr, rng, n, 14, 300, 900, 5)
    return norm(stereo(spectral(x, sr, lowpass(3500)), 0.9, rng))


def bustle(sr, rng, dur=8.0, **_):
    """Busy work site / harbour: murmur + random knocks and thumps."""
    n = int(dur * sr)
    x = crowd(sr, rng, dur)[:, 0] * 0.6
    for _ in range(int(dur * 2.5)):
        i = int(rng.uniform(0, dur - 0.5) * sr)
        k = (chisel if rng.uniform() < 0.4 else thud)(sr, rng, dur=0.4)
        k = k if k.ndim == 1 else k[:, 0]
        x[i:i + len(k)] += k[:n - i] * rng.uniform(0.05, 0.2)
    return norm(stereo(x, 0.9, rng))


def cheer(sr, rng, dur=3.5, **_):
    """A crowd shout rising and falling: open vowels ('ah', 'ey') with pitch, plus claps."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for _ in range(18):
        f0 = rng.uniform(140, 320)
        st = rng.uniform(0, 0.4)
        ln = rng.uniform(1.0, dur - st)
        e = np.clip((t - st) / 0.15, 0, 1) * np.clip((st + ln - t) / 0.6, 0, 1)
        pitch = f0 * (1 + 0.25 * np.clip((t - st) / 0.4, 0, 1) - 0.15 * np.clip((t - st - 0.4) / ln, 0, 1))
        src = sum(np.sin(2 * np.pi * np.cumsum(pitch * k) / sr) / k for k in range(1, 14))
        vowel = spectral(src, sr, lambda f, tt: np.exp(-((f - 750) / 220) ** 2) + 0.7 * np.exp(-((f - 1250) / 300) ** 2)
                         + 0.3 * np.exp(-((f - 2600) / 500) ** 2))
        x += vowel * e * rng.uniform(0.4, 1)
    claps = np.zeros(n)
    for _ in range(int(dur * 25)):
        i = int(rng.uniform(0.3, dur - 0.1) * sr)
        m = int(0.02 * sr)
        if i + m < n:
            claps[i:i + m] += rng.standard_normal(m) * np.exp(-np.arange(m) / (0.004 * sr)) * rng.uniform(0.1, 0.3)
    claps = spectral(claps, sr, band(800, 6000))
    air = spectral(rng.standard_normal(n), sr, band(300, 3000)) * np.clip(t / 0.3, 0, 1) * np.clip((dur - t) / 1.0, 0, 1) * 0.2
    return norm(stereo(x + claps + air, 0.9, rng))


def birds(sr, rng, dur=8.0, **_):
    n = int(dur * sr)
    x = np.zeros(n)
    for _ in range(int(dur * rng.uniform(2.5, 4))):
        i = int(rng.uniform(0, dur - 0.4) * sr)
        notes = int(rng.uniform(1, 5))
        for k in range(notes):
            m = int(rng.uniform(0.04, 0.12) * sr)
            tt = np.arange(m) / sr
            f = rng.uniform(2500, 5500) * (1 + rng.uniform(-0.4, 0.4) * tt / tt[-1])
            f = f * (1 + 0.04 * np.sin(2 * np.pi * rng.uniform(30, 60) * tt))
            s = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.sin(np.pi * tt / tt[-1]) ** 2
            j = i + k * int(0.13 * sr)
            if j + m < n:
                x[j:j + m] += s * rng.uniform(0.2, 0.6)
    return norm(stereo(x, 1.0, rng))


def pigeons(sr, rng, dur=8.0, **_):
    """Rock doves: soft low coos ('coo-COO-coo') from a few birds, plus the odd wing flutter."""
    n = int(dur * sr)
    x = np.zeros(n)
    for _ in range(int(dur * rng.uniform(0.5, 0.9))):
        i = int(rng.uniform(0, max(0.1, dur - 1.6)) * sr)
        f0 = rng.uniform(380, 520)
        for k, (ln, rel, amp) in enumerate(((0.18, 1.0, 0.6), (0.42, 1.12, 1.0), (0.22, 0.95, 0.5))):
            m = int(ln * sr)
            tt = np.arange(m) / sr
            f = f0 * rel * (1 + 0.06 * np.sin(np.pi * tt / ln)) * (1 + 0.01 * np.sin(2 * np.pi * 28 * tt))
            ph = np.cumsum(f) / sr
            s = (np.sin(2 * np.pi * ph) + 0.35 * np.sin(4 * np.pi * ph)) * np.sin(np.pi * tt / ln) ** 1.5
            j = i + int(sum((0.18, 0.42, 0.22)[:k]) * sr) + k * int(0.04 * sr)
            if j + m < n:
                x[j:j + m] += s * amp * rng.uniform(0.3, 0.6)
    for _ in range(int(dur * 0.15) + 1):
        i = int(rng.uniform(0, max(0.1, dur - 1.0)) * sr)
        m = int(0.7 * sr)
        tt = np.arange(m) / sr
        flap = (0.5 + 0.5 * np.sin(2 * np.pi * 11 * tt)) ** 4 * np.exp(-tt / 0.3)
        if i + m < n:
            x[i:i + m] += spectral(rng.standard_normal(m), sr, band(300, 3000)) * flap * 0.25
    x = spectral(x, sr, lowpass(2500))
    return norm(stereo(x, 0.8, rng, sr))


def drum(sr, rng, dur=0.9, f0=None, **_):
    """Frame drum: a pitched membrane thump plus a skin slap."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0 = f0 or rng.uniform(80, 100)
    f = f0 * (1 + 0.5 * np.exp(-t / 0.02))
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.22) + 0.3 * np.sin(2 * np.pi * np.cumsum(f * 1.59) / sr) * np.exp(-t / 0.1)
    slap = spectral(rng.standard_normal(n), sr, band(400, 4000)) * np.exp(-t / 0.015) * 0.5
    return norm(body + slap)


def sail_flap(sr, rng, dur=2.0, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    flutter = (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * rng.uniform(14, 22) * t + 3 * smooth_noise(rng, n, sr, 3)))) ** 2
    e = np.clip(t / 0.2, 0, 1) * np.clip((dur - t) / 0.5, 0, 1) * (0.4 + 0.6 * smooth_noise(rng, n, sr, 2))
    x = spectral(rng.standard_normal(n), sr, band(150, 3000, 1.5)) * flutter * e
    return norm(x)


def oars(sr, rng, dur=2.4, **_):
    """One stroke: blade entering (slap), pull (swish), drips."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    slap = splash(sr, rng, dur=0.6)
    swish = spectral(rng.standard_normal(n), sr, band(200, 1800)) * np.exp(-((t - 0.5) / 0.25) ** 2) * 0.5
    x = swish
    x[:len(slap)] += slap * 0.6
    return norm(x)


def riser(sr, rng, dur=4.0, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    x = spectral(rng.standard_normal(n), sr, lambda f, tt: np.exp(-(np.log(np.maximum(f, 20) / (200 * 2 ** (5 * np.clip(tt / dur, 0, 1)))) ** 2) / 0.5))
    return norm(stereo(x * (t / dur) ** 2, 0.8, rng))


def swell(sr, rng, dur=5.0, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (55, 82.4, 110, 164.8)) * 0.3
    air = spectral(rng.standard_normal(n), sr, band(200, 2500)) * 0.3
    return norm(stereo((x + air) * e, 0.7, rng))


def hit(sr, rng, dur=3.0, **_):
    n = int(dur * sr)
    t = np.arange(n) / sr
    boom = np.sin(2 * np.pi * np.cumsum(45 + 40 * np.exp(-t / 0.04)) / sr) * np.exp(-t / 0.9)
    crack = spectral(rng.standard_normal(n), sr, band(100, 5000)) * np.exp(-t / 0.05) * 0.5
    return norm(stereo(boom + crack, 0.4, rng))


def resolve(sr, rng, dur=4.0, **_):
    """A soft major-chord bloom (for endings)."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    e = np.clip(t / 0.8, 0, 1) * np.exp(-np.maximum(t - 0.8, 0) / 1.6)
    x = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((146.8, 1), (185.0, 0.7), (220.0, 0.8), (293.7, 0.5), (329.6, 0.3)))
    return norm(stereo(x * e, 0.6, rng))


def breath(sr, rng, dur=0.45, **_):
    """A soft in-breath for a narrator (between lines)."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    x = spectral(rng.standard_normal(n), sr, lambda f, tt: band(500, 5000, 1.5)(f, tt) * (1 + np.exp(-((f - 1700) / 500) ** 2)))
    return norm(x * e, 0.5)


def _drop(sr, rng, f0=None, d=None):
    """The ring of one drop hitting water: a bubble resonance whose pitch rises as it closes (Minnaert), sharp
    attack, fast decay."""
    f0 = f0 or rng.uniform(900, 2600)
    d = d or rng.uniform(0.03, 0.08)
    m = max(8, int(d * sr))
    t = np.arange(m) / sr
    fq = f0 * (1 + rng.uniform(0.6, 1.6) * t / d)
    env = np.exp(-t / (d * 0.3)) * (1 - np.exp(-t / 0.0006))
    return np.sin(2 * np.pi * np.cumsum(fq) / sr) * env


def drip(sr, rng, dur=0.5, **_):
    """One drop falling into a puddle ("plink"): a tiny click, then the rising bubble tone, sometimes a smaller
    second drop. 2026-12-08: the loop room's drips were a pitched splash of filtered noise ("pure noise")."""
    n = int(dur * sr)
    x = np.zeros(n)
    k = int(0.004 * sr)
    x[:k] += spectral(rng.standard_normal(k), sr, band(2500, 9000, 2)) * np.exp(-np.arange(k) / sr / 0.0008) * 0.4
    for at, amp in [(0.002, 1.0)] + ([(rng.uniform(0.06, 0.14), rng.uniform(0.25, 0.5))] if rng.random() < 0.6 else []):
        d = _drop(sr, rng, d=rng.uniform(0.05, 0.11))
        i = int(at * sr)
        j = min(n, i + len(d))
        x[i:j] += amp * d[:j - i]
    return norm(stereo(x, 0.2, rng, sr))


def rain(sr, rng, dur=8.0, density=1400.0, rings=30.0, **_):
    """Rain: many small impacts (dull ticks, a few ringing drops) over a soft hiss of distant rain, its intensity
    drifting. The impacts make it read as rain; band-limited noise alone (water(), 2026-12-08) reads as hiss.
    density: impacts per second; rings: ringing drops per second."""
    n = int(dur * sr)
    inten = 0.65 + 0.35 * smooth_noise(rng, n, sr, 0.25)
    hiss = spectral(rng.standard_normal(n), sr,
                    lambda f, t: band(500, 9000, 1.2)(f, t) * (1500 / np.maximum(f, 1500)) ** 0.5)
    out = []
    for _side in range(2):                     # impacts placed per channel: a wide field, not a delayed copy
        imp = np.zeros(n)
        k = int(dur * density)
        imp[rng.integers(0, n, k)] += np.minimum(rng.pareto(3.0, k) + 0.2, 4.0) * rng.choice([-1, 1], k)
        ticks = spectral(imp, sr, lambda f, t: band(1200, 7000, 1.5)(f, t))
        drops = np.zeros(n)
        for _ in range(int(dur * rings)):
            d = _drop(sr, rng)
            i = int(rng.integers(0, max(1, n - len(d))))
            drops[i:i + len(d)] += d * rng.uniform(0.05, 0.3)
        out.append(ticks / (np.abs(ticks).max() + 1e-9) * 0.8 + drops * 0.6)
    st = np.stack(out, 1) + 0.12 * np.stack([hiss, np.roll(hiss, int(0.011 * sr))], 1) / (np.abs(hiss).max() + 1e-9)
    return norm(st * inten[:, None])


GENERATORS = {k: v for k, v in globals().items() if callable(v) and k in (
    "thud", "creak", "rope_creak", "splash", "wind", "water", "river", "chisel", "crowd", "cheer", "birds", "drum",
    "sail_flap", "oars", "riser", "swell", "hit", "resolve", "breath", "bustle", "pigeons", "rain", "drip")}


# Human voices made from oscillators sound fake in the foreground (2026-12-04: the pyramid's procedural capstone
# cheer was "a weird sound"): no procedural stand-in for these unless the sound source says "allow_procedural": true;
# without a recording the cue is skipped (post/sfx.py says so in the build).
NEEDS_RECORDING = {"cheer"}


def generate(kind, sr=48000, seed=0, **kw):
    if kind not in GENERATORS:
        raise KeyError(f"no procedural sound {kind!r} (have: {', '.join(sorted(GENERATORS))})")
    return GENERATORS[kind](sr, np.random.default_rng(seed), **kw)
