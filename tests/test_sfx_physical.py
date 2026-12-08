"""Sounds rendered event by event, and sound that follows the picture (2026-12-08, the Surreal Loop Room: "the rain
sound is not good, the shattered statue has no sound"): the rain bed was a mono hiss and the statue's burst played
2.4 s after it on screen. sfxgen's physical models (drops, fracture, shatter, whoosh, hum_pass, arc) give each layer
separate hits with a pitch, a place and a distance; the spec's "marks" name the picture's moments."""
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import reelspec  # noqa: E402
import sfx  # noqa: E402
import sfxgen  # noqa: E402

SR = 48000


def onsets(x, sr=SR, win=0.004, rise_db=12.0):
    """Hit times: 4 ms frames whose level jumps rise_db over the frame before."""
    m = np.abs(x if x.ndim == 1 else x.mean(1))
    w = int(win * sr)
    e = np.sqrt((m[:len(m) // w * w].reshape(-1, w) ** 2).mean(1)) + 1e-9
    d = 20 * np.log10(e[1:] / e[:-1])
    floor = 20 * np.log10(e.max()) - 50
    return (np.nonzero((d > rise_db) & (20 * np.log10(e[1:]) > floor))[0] + 1) * win


def detail_db(x, sr=SR):
    """Spread (dB) of the 10 ms levels: hiss ~0.3-2, rain you can hear drop by drop well above 5."""
    m = x.mean(1) if x.ndim > 1 else x
    w = int(0.01 * sr)
    return float(np.std(20 * np.log10(np.sqrt((m[:len(m) // w * w].reshape(-1, w) ** 2).mean(1)) + 1e-9)))


def peak_freq(x, lo=100, hi=20000):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    X[(f < lo) | (f > hi)] = 0
    return f[int(np.argmax(X))]


@pytest.mark.parametrize("surface", ["stone", "puddle", "metal", "wood"])
def test_rain_falls_drop_by_drop_on_each_surface(surface):
    x = sfxgen.generate("drops", SR, seed=4, dur=6.0, surface=surface, rate=6, spread=0.5)
    assert x.shape == (6 * SR, 2) and np.abs(x).max() <= 0.91
    hiss = np.random.default_rng(0).standard_normal((6 * SR, 2)) * 0.1
    assert detail_db(x) > 5.0 and detail_db(hiss) < 1.0   # the rejected bed (Rain (1).ogg) measured 1.6
    if surface != "metal":                          # (a ringing hood hides the next hit's jump)
        assert 15 <= len(onsets(x)) <= 60           # ~30 drops, each its own hit
    assert len(onsets(hiss)) < 3
    assert np.array_equal(x, sfxgen.generate("drops", SR, seed=4, dur=6.0, surface=surface, rate=6, spread=0.5))
    with pytest.raises(ValueError):
        sfxgen.generate("drops", SR, seed=4, dur=1.0, surface="lava")


def test_one_lamp_rings_the_same_on_every_drop():
    x = sfxgen.generate("drops", SR, seed=2, dur=8.0, surface="metal", rate=3, spread=0.0, distance=(1.0, 1.0)).mean(1)
    hits = onsets(x)
    pitches = [peak_freq(x[int(t * SR):int(t * SR) + int(0.12 * SR)], 300, 3000) for t in hits if t < 7.8]
    assert len(pitches) >= 6
    rings = []                                       # each hit's strongest mode: one of the hood's few modes
    for p in sorted(pitches):
        if not rings or p > rings[-1] * 1.02:
            rings.append(p)
    assert len(rings) <= 3, pitches


def test_a_drop_in_a_puddle_rings_upward():
    x = sfxgen._drop(SR, np.random.default_rng(1), f0=1500.0, d=0.06)
    a, b = x[:int(0.012 * SR)], x[int(0.012 * SR):int(0.024 * SR)]
    assert peak_freq(b, 500, 6000) > peak_freq(a, 500, 6000) * 1.1   # the Minnaert bubble closing


def test_a_layer_of_clicks_keeps_its_peaks_in_hand():
    """The stone layer, level-matched by RMS in a mix, clipped the whole stem (peak 1.8)."""
    x = sfxgen.generate("drops", SR, seed=1, dur=6.0, surface="stone", rate=80)
    crest = 20 * np.log10(np.abs(x).max() / np.sqrt(np.mean(x ** 2)))
    assert crest < 18.6, crest
    assert len(onsets(x)) > 100                      # the hits are still there


def test_a_crack_comes_faster_towards_the_break():
    x = sfxgen.generate("fracture", SR, seed=3, dur=1.5)
    y = x.mean(1)
    w = int(0.005 * SR)
    env = np.sqrt((y[:len(y) // w * w].reshape(-1, w) ** 2).mean(1))
    flux = np.maximum(0, np.diff(env))               # how much new cracking each 5 ms
    third = len(flux) // 3
    assert flux[-third:].sum() > 4 * flux[:third].sum()
    e = lambda a, b: np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2))
    assert e(1.2, 1.5) > 4 * e(0.0, 0.3)


def test_a_shatter_breaks_then_its_pieces_ring_and_land():
    x = sfxgen.generate("shatter", SR, seed=5, dur=3.0, material="ceramic", pieces=40, spread=0.4)
    assert np.argmax(np.abs(x).mean(1)) < int(0.05 * SR)            # the break first
    e = lambda y, a, b: np.sqrt(np.mean(y[int(a * SR):int(b * SR)] ** 2))
    assert e(x, 0.0, 0.5) > e(x, 2.0, 2.9)
    flat = sfxgen.generate("shatter", SR, seed=5, dur=3.0, material="ceramic", pieces=40, spread=0.4, bounce=False)
    assert e(x, 1.0, 2.5) > 3 * e(flat, 1.0, 2.5)                 # the pieces land again


def test_bronze_rings_on_where_stone_thuds():
    ring = {}
    for m in ("bronze", "stone"):
        x = sfxgen._strike(SR, np.random.default_rng(0), sfxgen._object(np.random.default_rng(0), m), m)
        e = np.abs(x)
        ring[m] = np.argmax(e < e.max() * 10 ** (-40 / 20) * (np.arange(len(e)) > np.argmax(e))) / SR
    assert ring["bronze"] > 5 * ring["stone"], ring


def test_something_flying_past_is_loudest_and_brightest_as_it_passes():
    x = sfxgen.generate("whoosh", SR, seed=1, dur=1.0, peak=0.5)
    w = int(0.1 * SR)
    e = [np.sqrt(np.mean(x[i:i + w] ** 2)) for i in range(0, SR - w, w)]
    assert 3 <= int(np.argmax(e)) <= 5
    cen = lambda y: (np.fft.rfftfreq(len(y), 1 / SR) * np.abs(np.fft.rfft(y))).sum() / np.abs(np.fft.rfft(y)).sum()
    assert cen(x[int(0.45 * SR):int(0.55 * SR)]) > 1.5 * cen(x[int(0.05 * SR):int(0.15 * SR)])


def test_a_passing_hum_drops_in_pitch():
    x = sfxgen.generate("hum_pass", SR, seed=1, dur=1.2, f0=100.0, doppler=0.04, buzz=0.0)
    before = peak_freq(x[int(0.1 * SR):int(0.4 * SR)], 60, 160)
    after = peak_freq(x[int(0.8 * SR):int(1.1 * SR)], 60, 160)
    assert before > after * 1.05, (before, after)


def test_a_flash_starts_with_a_snap_and_dies_away():
    x = sfxgen.generate("arc", SR, seed=2, dur=0.8).mean(1)
    e = lambda a, b: np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2))
    assert e(0.0, 0.1) > 3 * e(0.6, 0.8)


def test_block_overlap_add_is_the_same_filter():
    rng = np.random.default_rng(0)
    n, hop = 2048, 512
    win = np.hanning(n)
    for L in (10, 2047, 4096, 48000 + 17):
        x = rng.standard_normal(L)
        g = sfxgen.band(300, 3000)
        pad = np.concatenate([np.zeros(n), x, np.zeros(n)])
        frames = 1 + (len(pad) - n) // hop
        idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
        spec = np.fft.rfft(pad[idx] * win, axis=1) * g(np.fft.rfftfreq(n, 1 / SR)[None, :], None)
        y = np.fft.irfft(spec, n, axis=1) * win
        out, nrm = np.zeros(len(pad)), np.zeros(len(pad))
        np.add.at(out, idx, y)
        np.add.at(nrm, idx, np.broadcast_to(win ** 2, y.shape))
        ref = (out / np.maximum(nrm, 1e-6))[n:n + L]
        assert np.abs(sfxgen.spectral(x, SR, g) - ref).max() < 1e-9


def test_a_mode_stops_once_it_is_80_db_down():
    f, d, a = [800.0, 2100.0], [0.3, 0.05], [1.0, 0.5]
    x = sfxgen._modal(SR, f, d, a, dur=2.0)
    t = np.arange(len(x)) / SR
    full = sum(ai * np.sin(2 * np.pi * fi * t + 0.3) * np.exp(-t / di) for fi, di, ai in zip(f, d, a))
    full[:int(0.003 * SR)] *= 1 - np.exp(-t[:int(0.003 * SR)] / 0.0003)
    assert np.abs(x - full).max() < 2e-4


# ---------------------------------------------------------------- the renderer
def _spec(tmp_path, sound, marks=None, total=6.0):
    d = {"name": "t", "fps": 24, "out_dir": str(tmp_path / "out"),
         "segments": [{"seg": "A", "span": [0.0, total]}],
         "shots": [{"id": "a", "seg": "A", "dur": 3.0}, {"id": "b", "seg": "A", "dur": total - 3.0}], "sound": sound}
    if marks is not None:
        d["marks"] = marks
    p = tmp_path / "reel.json"
    p.write_text(json.dumps(d))
    (tmp_path / "out").mkdir(exist_ok=True)
    tl = {"total": total, "starts": {"a": 0.0, "b": 3.0}, "voice": [],
          "shots": [{"id": "a", "seg": "A", "dur": 3.0, "start": 0.0}, {"id": "b", "seg": "A", "dur": total - 3.0, "start": 3.0}]}
    (tmp_path / "out" / "timeline.json").write_text(json.dumps(tl))
    return reelspec.Spec(str(p)), tl


class Lib:
    def __init__(self, **sounds):
        self.s = sounds

    def get(self, name):
        return self.s[name]


def test_marks_name_the_moments_in_the_picture(tmp_path):
    tl = {"total": 6.0, "starts": {"a": 0.0, "b": 3.0}, "voice": [],
          "shots": [{"id": "a", "dur": 3.0}, {"id": "b", "dur": 3.0}]}
    at = reelspec.clock(tl, None, {"burst": 2.4, "debris": "burst+1.1", "door": "b-0.5"})
    assert at("burst") == 2.4 and at("burst+0.1") == pytest.approx(2.5) and at("debris") == pytest.approx(3.5)
    assert at("door") == 2.5 and at("b.end") == 6.0 and at("end-1") == 5.0
    for bad in ({"a": 1.0}, {"end": 1.0}, {"start": 0.5}, {"two words": 1.0}):
        with pytest.raises(ValueError):
            reelspec.clock(tl, None, bad)
    with pytest.raises(ValueError):
        reelspec.clock(tl, None, {"x": "nowhere+1"})


def test_a_cue_lands_on_its_mark(tmp_path):
    click = np.zeros((int(0.05 * SR), 2), np.float32)
    click[0] = 1.0
    S, tl = _spec(tmp_path, {"seed": 1, "cues": [{"sound": "c", "at": "burst+0.1", "gain_db": 0, "fade_out": 0}]},
                  marks={"burst": "b-0.6"})
    out, log = sfx.Cues(S, tl, Lib(c=[click])).render()
    assert log[0]["t"] == pytest.approx(2.5) and int(np.argmax(np.abs(out[:, 0]))) == int(2.5 * SR)


def test_a_bed_can_swell(tmp_path):
    tone = (np.sin(2 * np.pi * 440 * np.arange(SR) / SR) * 0.5).astype(np.float32)
    S, tl = _spec(tmp_path, {"seed": 1, "cues": [{"sound": "t", "bed": True, "from": 0, "to": 6, "gain_db": -20,
                                                  "gain_end_db": -8, "fade_in": 0, "fade_out": 0}]})
    out, _ = sfx.Cues(S, tl, Lib(t=[np.stack([tone, tone], 1)])).render()
    rms = lambda a, b: np.sqrt(np.mean(out[int(a * SR):int(b * SR)] ** 2))
    assert 20 * np.log10(rms(5.0, 5.9) / rms(0.1, 1.0)) == pytest.approx(12 * (5.45 - 0.55) / 6, abs=0.6)


def test_a_whole_recording_is_not_one_hit(tmp_path):
    long = np.zeros((25 * SR, 2), np.float32)
    long[::SR] = 0.5
    S, tl = _spec(tmp_path, {"seed": 1, "cues": [{"sound": "rec", "at": 1.0, "gain_db": 0}]})
    with pytest.raises(ValueError, match="dur"):
        sfx.Cues(S, tl, Lib(rec=[long])).render()
    S.d["sound"]["cues"][0]["dur"] = 2.0
    sfx.Cues(S, tl, Lib(rec=[long])).render()


def test_procedural_sources_vary_and_a_bed_takes_one(tmp_path):
    srcs = {"lamp": {"procedural": "drops", "variant": 1, "variants": 1,
                     "params": {"dur": 2.0, "surface": "metal", "rate": 4}},
            "barrel": {"procedural": "drops", "variant": 2, "variants": 1,
                       "params": {"dur": 2.0, "surface": "metal", "rate": 4}},
            "thud": {"procedural": "thud"}}
    S, _ = _spec(tmp_path, {"seed": 3, "sources": srcs})
    lib = sfx.Library(S, "ffmpeg")
    lib.dir = str(tmp_path / "empty")
    lamp, barrel = lib.get("lamp"), lib.get("barrel")
    assert len(lamp) == 1 and len(barrel) == 1 and len(lib.get("thud")) == 4
    assert not np.allclose(lamp[0], barrel[0])                   # two objects, two rings
