"""Procedural sound effects (numpy only): the fallback that keeps a reel's sound build from ever failing.

    from sfxgen import generate, GENERATORS
    x = generate("thud", sr=48000, seed=3)            # float32, mono (N,) or stereo (N, 2), peak <= 1
    x = generate("wind", sr=48000, seed=1, dur=8.0)   # beds take a duration

Every generator is deterministic for a given seed. They are sketches of the real sound (good enough under a voice
and music), not replacements for recordings: sfx.py prefers library/CC0 files and uses these only when none exist.
Kinds: thud, creak, rope_creak, splash, wind, water, river, chisel, crowd, cheer, birds, drum, sail_flap, oars,
riser, swell, hit, resolve, breath, bustle, pigeons, rain, drip; physical models (struck modes, Minnaert drops):
drops (rain on stone / puddle / metal / wood), fracture, shatter, whoosh, hum_pass, arc.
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
    if n % hop == 0:                                   # overlap-add in blocks: frames r, r+k, ... never overlap
        k = n // hop
        for r in range(min(k, frames)):
            blk = y[r::k]
            out[hop * r:hop * r + blk.size] += blk.reshape(-1)
            norm[hop * r:hop * r + blk.size] += np.tile(win ** 2, len(blk))
    else:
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


# ---------------------------------------------------------------------- physical models (2026-12-08)
# The Surreal Loop Room's rain was "only pure noise" and its statue burst had "no sound": Commons has no CC0
# recording of close rain on stone / metal / wood, nor of anything shattering. These render the events themselves
# (modal synthesis: every struck object rings with its own inharmonic modes; drops follow the Minnaert bubble), so
# a layer has detail: separate hits, each with a pitch, a place and a distance.
def _modal(sr, freqs, decays, amps, dur=None):
    """A struck object: a sum of damped sinusoids (one per mode), with a 0.3 ms attack."""
    dur = dur or min(2.5, 6.0 * max(decays))
    n = max(8, int(dur * sr))
    t = np.arange(n) / sr
    x = np.zeros(n)
    for f, d, a in zip(freqs, decays, amps):
        if f < sr / 2 - 500:
            m = min(n, int(9.2 * d * sr) + 1)           # each mode only until it is 80 dB down
            x[:m] += a * np.sin(2 * np.pi * f * t[:m] + 0.3) * np.exp(-t[:m] / d)
    k = min(n, int(0.003 * sr))
    x[:k] *= 1 - np.exp(-t[:k] / 0.0003)
    return x


def _burst(sr, rng, tau, dur=None):
    """A noise burst decaying with time constant tau (s)."""
    n = max(8, int((dur or 6 * tau) * sr))
    return rng.standard_normal(n) * np.exp(-np.arange(n) / sr / tau)


def _add(buf, x, i, wrap=False):
    """buf[i:] += x, cut at the end or (wrap) carried round to the start: a bed that loops has no gap."""
    n = len(buf)
    if i >= n:
        return
    j = min(n, i + len(x))
    buf[i:j] += x[:j - i]
    if wrap and i + len(x) > n:
        rest = x[n - i:][:n]
        buf[:len(rest)] += rest


def _pan(pan):
    """Equal-power gains (left, right) for pan 0 (left) .. 1 (right)."""
    a = float(np.clip(pan, 0.0, 1.0)) * np.pi / 2
    return np.cos(a), np.sin(a)


# Small struck things: (f1 range Hz, mode ratios, decay range s of the lowest mode, noise share of a hit)
MATERIALS = {
    "glass": ((2000, 7000), (1.0, 2.32, 4.25, 6.63), (0.08, 0.35), 0.2),
    "ceramic": ((1200, 4500), (1.0, 2.76, 5.40, 8.93), (0.03, 0.12), 0.35),
    "bronze": ((500, 2600), (1.0, 1.59, 2.14, 2.65, 3.16, 3.65), (0.15, 0.7), 0.15),
    "stone": ((300, 1800), (1.0, 2.2, 3.7), (0.008, 0.03), 0.7),
    "metal": ((700, 1500), (1.0, 1.72, 2.63, 3.81, 5.07, 6.53), (0.15, 0.35), 0.1),     # a lamp hood, a barrel
    "wood": ((220, 520), (1.0, 1.58, 2.31, 3.1), (0.03, 0.06), 0.4),                    # a crate, a bucket
}


def _object(rng, material, size=1.0):
    """One object's modes, fixed (the same lamp always rings the same): (freqs, decays); smaller is higher and
    shorter."""
    (f0, f1), ratios, (d0, d1), _ = MATERIALS[material]
    size = max(size, 0.05)
    f = rng.uniform(f0, f1) / np.sqrt(size)
    d = rng.uniform(d0, d1) * min(2.0, np.sqrt(size))
    return [f * r * rng.uniform(0.985, 1.015) for r in ratios], [d / (1 + 0.6 * k) for k in range(len(ratios))]


def _strike(sr, rng, obj, material, amp=1.0):
    """A hit on an object: its modes weighted by where it is struck, plus the contact click."""
    freqs, decays = obj
    noise = MATERIALS[material][3]
    w = rng.uniform(0.2, 1.0, len(freqs)) / (1 + np.arange(len(freqs))) ** 0.7
    x = _modal(sr, freqs, decays, w * (1 - noise))
    c = _burst(sr, rng, 0.0006 + 0.002 * noise)
    x[:len(c)] += c[:len(x)] * noise * 0.8
    return x * amp


def _drop_on(sr, rng, surface, obj):
    """One drop landing on `surface` (mono)."""
    if surface == "stone":                                     # a tick, a spray of droplets, a little body
        x = _burst(sr, rng, rng.uniform(0.0003, 0.0008), 0.03)
        x += np.resize(_burst(sr, rng, rng.uniform(0.002, 0.007), 0.03), len(x)) * rng.uniform(0.2, 0.5)
        x += _modal(sr, [rng.uniform(400, 900)], [rng.uniform(0.002, 0.004)], [0.4], 0.03)
        return x
    if surface == "puddle":                                    # a plink (the bubble rings) or a plop, then the crown
        if rng.random() < 0.4:
            x = _drop(sr, rng, f0=3260.0 / rng.uniform(1.2, 3.5), d=rng.uniform(0.03, 0.07))
        else:
            x = _modal(sr, [rng.uniform(150, 400)], [rng.uniform(0.008, 0.02)], [0.6], 0.1)
            x[:int(0.05 * sr)] += _burst(sr, rng, rng.uniform(0.003, 0.01), 0.05) * 0.3
        for _ in range(int(rng.integers(0, 3))):
            c = _drop(sr, rng, f0=rng.uniform(2500, 5000), d=rng.uniform(0.01, 0.025)) * rng.uniform(0.1, 0.3)
            j = int(rng.uniform(0.012, 0.05) * sr)
            x = np.concatenate([x, np.zeros(max(0, j + len(c) - len(x)))])
            x[j:j + len(c)] += c
        return x
    if surface in ("metal", "wood"):
        return _strike(sr, rng, obj, surface)
    raise ValueError(f"drops: surface {surface!r} (stone, puddle, metal, wood)")


def drops(sr, rng, dur=8.0, surface="stone", rate=40.0, spread=1.0, distance=(1.0, 6.0), **_):
    """Rain on one surface, drop by drop: "stone" (a tick and a spray of droplets), "puddle" (a Minnaert plink or a
    plop, then the crown's droplets), "metal" / "wood" (one object's own modes: a lamp hood rings, a crate knocks).
    rate: drops per second (drifting in gusts); spread: stereo width of the drops (0 = one point); distance: (near,
    far) m: level falls as 1/d and air takes the highs. The bed wraps round, so it loops without a seam."""
    n = int(dur * sr)
    inten = 0.7 + 0.6 * smooth_noise(rng, n, sr, 0.3)
    at = rng.integers(0, n, int(rate * dur * 1.3))
    at = np.sort(at[rng.uniform(0, 1.3, len(at)) < inten[at]])   # thinned by the gusts
    obj = _object(rng, surface) if surface in ("metal", "wood") else None
    lo, hi = distance
    rings = np.geomspace(lo, hi, 4)                            # distance rings, each filtered once
    bufs = np.zeros((len(rings), n, 2))
    for i in at:
        d = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        x = _drop_on(sr, rng, surface, obj) * min(2.5, rng.pareto(3.0) + 0.5) / d ** 0.8   # sizes vary, few huge
        gl, gr = _pan(0.5 + spread * (rng.random() - 0.5))
        b = int(np.argmin(np.abs(np.log(rings / d))))
        _add(bufs[b, :, 0], gl * x, int(i), wrap=True)
        _add(bufs[b, :, 1], gr * x, int(i), wrap=True)
    low = 180.0 if surface in ("stone", "puddle") else 60.0   # wet ground: no rumble
    out = sum(np.stack([spectral(bufs[b, :, c], sr, lambda f, t, fc=16000.0 / max(1.0, d) ** 0.8:
                                 lowpass(fc)(f, t) * band(low, 20000, 1.5)(f, t)) for c in range(2)], 1)
              for b, d in enumerate(rings))
    return norm(soft_limit(out, crest_db=18.0))


def soft_limit(x, crest_db=18.0):
    """Round off peaks more than crest_db over the RMS (tanh): a layer of clicks (rain on stone) is mostly
    single-sample peaks; level-matched by RMS in a mix its few biggest hits clipped the whole stem (2026-12-08:
    the loop room's sfx stem peaked at 1.8, every room scaled down 5 dB). The hits stay; their spikes go."""
    for _ in range(3):                                         # rounding the peaks lowers the RMS: settle
        r = float(np.sqrt(np.mean(np.square(x)))) + 1e-12
        k = r * 10 ** (crest_db / 20)
        x = np.tanh(x / k) * k
    return x


def fracture(sr, rng, dur=1.5, material="bronze", **_):
    """Something cracking under strain, building to the break at the end: small fractures ticking faster and
    louder (each ringing in `material`), a low groan whose pitch rises with the strain, a fine sizzle (hot seams)."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    t, r0, r1 = 0.0, 3.0, 70.0
    while True:
        t += rng.exponential(1.0 / (r0 * (r1 / r0) ** (t / dur)))
        if t >= dur:
            break
        x = _strike(sr, rng, _object(rng, material, rng.uniform(0.05, 0.3)), material, 0.2 + 0.8 * (t / dur) ** 2)
        gl, gr = _pan(0.5 + 0.5 * (rng.random() - 0.5))
        _add(out[:, 0], gl * x, int(t * sr))
        _add(out[:, 1], gr * x, int(t * sr))
    tt = np.arange(n) / sr
    ph = np.cumsum((30 + 70 * (tt / dur) ** 1.5) / sr)         # stick-slip at a rising rate
    imp = np.zeros(n)
    k = np.nonzero(np.diff(np.floor(ph), prepend=0) > 0)[0]
    imp[k] = rng.uniform(0.5, 1.0, len(k))
    groan = spectral(imp, sr, lambda f, _t: sum(np.exp(-((f - c) / (c * 0.25)) ** 2) for c in (160, 420, 950)))
    sizzle = spectral(rng.standard_normal(n) * (rng.random(n) < 0.02), sr, band(3000, 12000, 2))
    mono = (groan / (np.abs(groan).max() + 1e-9) * 0.5 * (tt / dur) ** 1.2
            + sizzle / (np.abs(sizzle).max() + 1e-9) * 0.25 * (tt / dur) ** 2)
    return norm(out + stereo(mono, 0.6, rng, sr))


def shatter(sr, rng, dur=3.0, material="ceramic", pieces=60, spread=0.5, body=1.0, bounce=True, **_):
    """Something breaking apart: the break (a broadband crack and a low thump scaled by `body`), then `pieces`
    fragments flying off over about `spread` s, each ringing with its own modes in `material` (glass, ceramic,
    bronze, stone), and with `bounce` each landing again one to three times later, quieter (the same fragment: the
    same ring)."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    tt = np.arange(int(0.6 * sr)) / sr
    hit = np.sin(2 * np.pi * np.cumsum(60 + 50 * np.exp(-tt / 0.03)) / sr) * np.exp(-tt / 0.15) * body
    crack = spectral(_burst(sr, rng, 0.012, 0.08), sr, band(300, 12000, 1.5))
    hit[:len(crack)] += crack / (np.abs(crack).max() + 1e-9)
    for c in range(2):
        _add(out[:, c], hit * 0.9, 0)
    for _p in range(int(pieces)):
        size = min(1.0, rng.pareto(2.0) * 0.15 + 0.05)
        obj = _object(rng, material, size)
        t0 = min(spread, rng.exponential(spread / 3.0))
        a = (0.3 + size) * (1.0 - 0.6 * t0 / max(spread, 1e-3))
        pan = rng.random()
        hits = [(t0, a)]
        if bounce:
            t, b = t0 + rng.uniform(0.3, 1.4), a * 0.45
            for j in range(int(rng.integers(1, 4))):
                hits.append((t, b))
                t, b = t + rng.uniform(0.08, 0.4) * 0.6 ** j, b * 0.45
        for ti, ai in hits:
            if ti >= dur:
                break
            x = _strike(sr, rng, obj, material, ai)
            gl, gr = _pan(pan + rng.uniform(-0.05, 0.05))
            _add(out[:, 0], gl * x, int(ti * sr))
            _add(out[:, 1], gr * x, int(ti * sr))
    fade = int(min(0.1, dur / 4) * sr)
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return norm(out)


def whoosh(sr, rng, dur=1.0, lo=250.0, hi=4000.0, peak=0.55, flutter=0.0, **_):
    """Something flying past: air through a band that rises as it comes and falls as it goes (a Doppler sweep),
    loudest at `peak` (a fraction of dur) and quick to fade once past; flutter (0..1): a tumbling piece, the air
    chopped at 8-20 Hz. Mono: a cue's pan {"from", "to"} carries it across."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    tc = peak * dur

    def near(tq):                                              # 0..1, 1 as it passes
        w = np.where(tq < tc, tc * 0.45, (dur - tc) * 0.3)
        return np.exp(-((tq - tc) / w) ** 2)
    x = spectral(rng.standard_normal(n), sr,
                 lambda f, tq: np.exp(-(np.log(np.maximum(f, 20) / (lo * (hi / lo) ** near(tq)))) ** 2 / 0.6))
    x *= near(t)
    if flutter > 0:
        x *= 1 - flutter * 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(8, 20) * t))
    return norm(x)


def hum_pass(sr, rng, dur=1.4, f0=100.0, doppler=0.03, buzz=0.5, **_):
    """A humming light passing the listener (a neon ring, a fluorescent tube): mains harmonics (f0 = twice the
    mains), the ballast's buzz (odd harmonics, `buzz`) and the gas hiss, the pitch dropping by `doppler` as it
    passes at mid-duration, loudest there. Mono: pan it with the cue."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    tc = dur / 2
    ph = 2 * np.pi * np.cumsum(f0 * (1 + doppler * np.tanh((tc - t) / 0.12))) / sr
    x = sum((1.0 / k) * (1 + buzz * (k % 2)) * np.sin(k * ph) for k in range(1, int(4000 / f0)))
    hiss = spectral(rng.standard_normal(n), sr, band(2500, 7000, 2)) * 0.15
    return norm((x / np.abs(x).max() + hiss) / (1 + ((t - tc) / (dur * 0.18)) ** 2))


def arc(sr, rng, dur=0.8, **_):
    """An electric flash: a relay's clack, an arc crackling in bursts on the mains half-cycles, a downward zap,
    and the hum it leaves dying away."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    clack = _strike(sr, rng, _object(rng, "metal", 0.2), "metal", 0.6)[:int(0.08 * sr)]
    gate = (smooth_noise(rng, n, sr, 30) > 0.45) * np.exp(-t / (dur * 0.35)) * np.abs(np.sin(2 * np.pi * 50 * t)) ** 4
    crackle = spectral(rng.standard_normal(n) * (rng.random(n) < 0.3), sr, band(900, 9000, 1.5)) * gate
    zt = t[:int(0.09 * sr)]
    zap = np.sin(2 * np.pi * np.cumsum(300 + 2700 * np.exp(-zt / 0.025)) / sr) * np.exp(-zt / 0.04) * 0.5
    x = crackle / (np.abs(crackle).max() + 1e-9) * 0.8
    x += sum(np.sin(2 * np.pi * 100 * k * t) / k for k in range(1, 20)) * np.exp(-t / (dur * 0.4)) * 0.15
    x[:len(zap)] += zap
    x[:len(clack)] += clack
    return norm(stereo(x, 0.4, rng, sr))


GENERATORS = {k: v for k, v in globals().items() if callable(v) and k in (
    "thud", "creak", "rope_creak", "splash", "wind", "water", "river", "chisel", "crowd", "cheer", "birds", "drum",
    "sail_flap", "oars", "riser", "swell", "hit", "resolve", "breath", "bustle", "pigeons", "rain", "drip",
    "drops", "fracture", "shatter", "whoosh", "hum_pass", "arc")}


# Human voices made from oscillators sound fake in the foreground (2026-12-04: the pyramid's procedural capstone
# cheer was "a weird sound"): no procedural stand-in for these unless the sound source says "allow_procedural": true;
# without a recording the cue is skipped (post/sfx.py says so in the build).
NEEDS_RECORDING = {"cheer"}


def generate(kind, sr=48000, seed=0, **kw):
    if kind not in GENERATORS:
        raise KeyError(f"no procedural sound {kind!r} (have: {', '.join(sorted(GENERATORS))})")
    return GENERATORS[kind](sr, np.random.default_rng(seed), **kw)
