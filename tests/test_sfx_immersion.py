"""Sound that puts the viewer inside each room (2026-12-08, the Surreal Loop Room: "the fx sound is poor, no details"
"we need to be immersed in each room"): every room has its own acoustics (sound.spaces), beds surround the listener
(wide), sounds move (pan from/to), sit at a distance (lowpass/highpass), run backwards (reverse), and one long take
gives many different events (slice)."""
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import reelspec  # noqa: E402
import sfx  # noqa: E402

SR = sfx.SR


def _spec(tmp_path, sound, total=6.0):
    d = {"name": "t", "fps": 24, "out_dir": str(tmp_path / "out"),
         "segments": [{"seg": "A", "span": [0.0, total]}],
         "shots": [{"id": "a", "seg": "A", "dur": 3.0}, {"id": "b", "seg": "A", "dur": total - 3.0}], "sound": sound}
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


def click():
    x = np.zeros((int(0.05 * SR), 2), np.float32)
    x[0] = 1.0
    return x


def test_a_cue_rings_in_the_space_it_starts_in_and_only_there(tmp_path):
    sound = {"seed": 1, "spaces": {"crypt": {"times": [["b", "b.end"]], "rt60": 2.0, "wet": 0.5}},
             "cues": [{"sound": "c", "at": 0.5, "gain_db": 0, "fade_out": 0},
                      {"sound": "c", "at": 3.5, "gain_db": 0, "fade_out": 0}]}
    S, tl = _spec(tmp_path, sound)
    out, log = sfx.Cues(S, tl, Lib(c=[click()])).render()
    tail = lambda t: float(np.sqrt(np.mean(out[int(t * SR):int((t + 0.5) * SR)] ** 2)))
    assert [e["space"] for e in log] == [None, "crypt"]
    assert tail(0.7) < 1e-6                        # the dry room: nothing after the click
    assert tail(3.7) > 1e-3                        # the crypt: a tail rings on after it
    assert tail(5.0) < tail(3.7) / 3               # and decays


def test_a_cue_can_choose_its_space_or_stay_dry(tmp_path):
    sound = {"seed": 1, "spaces": {"crypt": {"times": [["b", "b.end"]], "rt60": 2.0, "wet": 0.5}},
             "cues": [{"sound": "c", "at": 0.5, "space": "crypt", "gain_db": 0, "fade_out": 0},
                      {"sound": "c", "at": 3.5, "space": "none", "gain_db": 0, "fade_out": 0}]}
    S, tl = _spec(tmp_path, sound)
    out, log = sfx.Cues(S, tl, Lib(c=[click()])).render()
    assert [e["space"] for e in log] == ["crypt", None]
    S.d["sound"]["cues"][0]["space"] = "nave"
    with pytest.raises(KeyError):
        sfx.Cues(S, tl, Lib(c=[click()])).render()


def test_a_wide_bed_surrounds_the_listener(tmp_path):
    rng = np.random.default_rng(3)
    mono = rng.standard_normal(int(2.5 * SR)).astype(np.float32) * 0.1
    src = np.stack([mono, mono], 1)                # a mono recording: a point in the middle
    corr = lambda x: float(np.corrcoef(x[SR:4 * SR, 0], x[SR:4 * SR, 1])[0, 1])
    for wide, ok in ((False, lambda r: r > 0.99), (True, lambda r: abs(r) < 0.2)):
        S, tl = _spec(tmp_path, {"seed": 1, "cues": [{"sound": "rain", "bed": True, "from": 0, "to": "end",
                                                       "wide": wide, "mute": False}]})
        out, _ = sfx.Cues(S, tl, Lib(rain=[src])).render()
        assert ok(corr(out)), (wide, corr(out))


def test_a_sound_can_move_across(tmp_path):
    tone = np.ones((SR * 2, 2), np.float32) * 0.5
    S, tl = _spec(tmp_path, {"seed": 1, "cues": [{"sound": "t", "at": 1.0, "gain_db": 0, "fade_out": 0,
                                                   "pan": {"from": 0.0, "to": 1.0}}]})
    out, _ = sfx.Cues(S, tl, Lib(t=[tone])).render()
    early, late = out[int(1.05 * SR)], out[int(2.95 * SR)]
    assert early[0] > 0.3 and early[1] < 0.05      # starts on the left
    assert late[1] > 0.3 and late[0] < 0.05        # ends on the right


def test_distance_filters_and_reverse_shape_the_sound(tmp_path):
    t = np.arange(SR) / SR
    hi = np.sin(2 * np.pi * 6000 * t).astype(np.float32)
    lo = np.sin(2 * np.pi * 100 * t).astype(np.float32)
    x = np.stack([hi + lo, hi + lo], 1)
    band = lambda y, f: float(np.abs(np.fft.rfft(y[:, 0]))[int(f)])
    lp = sfx.shape(x, {"lowpass": 800})
    assert band(lp, 6000) < band(x, 6000) / 50 and band(lp, 100) > band(x, 100) * 0.9
    hp = sfx.shape(x, {"highpass": 1500})
    assert band(hp, 100) < band(x, 100) / 50 and band(hp, 6000) > band(x, 6000) * 0.9
    ramp = np.stack([t, t], 1).astype(np.float32)
    assert sfx.shape(ramp, {"reverse": True})[0, 0] == pytest.approx(ramp[-1, 0])


def test_slices_of_one_long_take_are_different_events(tmp_path):
    rng = np.random.default_rng(5)
    take = np.stack([rng.standard_normal(20 * SR)] * 2, 1).astype(np.float32)
    cuts = [sfx.take_slice(take, np.random.default_rng(k), [0.3, 0.6]) for k in range(4)]
    assert all(0.3 * SR - 1 <= len(c) <= 0.6 * SR + 1 for c in cuts)
    assert len({round(float(c[len(c) // 2, 0]), 5) for c in cuts}) == 4
    assert all(abs(c[0, 0]) < 1e-6 and abs(c[-1, 0]) < 0.01 for c in cuts)   # soft edges: no clicks


def test_a_source_can_read_another_sounds_files(tmp_path):
    S, _ = _spec(tmp_path, {"sources": {"thunder": {"use": "rain", "trim": [10, 14]}}})
    lib = sfx.Library.__new__(sfx.Library)
    lib.dir, lib.srcs = str(tmp_path / "lib"), S.d["sound"]["sources"]
    (tmp_path / "lib" / "rain").mkdir(parents=True)
    (tmp_path / "lib" / "rain" / "take.ogg").write_bytes(b"")
    assert [os.path.basename(f) for f in lib.files("thunder")] == ["take.ogg"]


def test_a_dropped_download_is_retried(monkeypatch):
    from http.client import IncompleteRead
    calls = []

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            calls.append(1)
            if len(calls) == 1:
                raise IncompleteRead(b"x" * 10, 5)
            return b"whole file"
    monkeypatch.setattr(sfx.urllib.request, "urlopen", lambda *a, **k: R())
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert sfx.http("https://example.org/a.ogg") == b"whole file" and len(calls) == 2


def test_reverb_on_the_active_span_equals_reverb_on_the_whole_bus():
    rng = np.random.default_rng(2)
    x = np.zeros((10 * SR, 2), np.float32)
    x[3 * SR:4 * SR] = rng.standard_normal((SR, 2)) * 0.1
    sp = {"rt60": 1.5, "wet": 0.4}
    ir = sfx.space_ir(sp, 0)
    m = 1 << int(np.ceil(np.log2(len(x) + len(ir))))
    whole = x + 0.4 * np.fft.irfft(np.fft.rfft(x.astype(np.float64), m, axis=0) * np.fft.rfft(ir, m, axis=0), m, axis=0)[:len(x)]
    assert np.abs(sfx.reverberate(x, sp, 0) - whole).max() < 1e-5
    assert not np.any(sfx.reverberate(np.zeros((SR, 2), np.float32), sp, 0))


def test_a_space_heard_at_both_ends_of_a_loop_reverbs_each_end():
    rng = np.random.default_rng(4)
    x = np.zeros((40 * SR, 2), np.float32)
    x[1 * SR:2 * SR] = rng.standard_normal((SR, 2)) * 0.1
    x[35 * SR:36 * SR] = rng.standard_normal((SR, 2)) * 0.1
    sp = {"rt60": 1.0, "wet": 0.5}
    ir = sfx.space_ir(sp, 0)
    m = 1 << int(np.ceil(np.log2(len(x) + len(ir))))
    whole = x + 0.5 * np.fft.irfft(np.fft.rfft(x.astype(np.float64), m, axis=0) * np.fft.rfft(ir, m, axis=0), m, axis=0)[:len(x)]
    assert np.abs(sfx.reverberate(x, sp, 0) - whole).max() < 1e-5


def test_click_passes_keep_neighbours_apart():
    t = [0, 50, 90, 400, 410, 2000, 2050]
    passes = sfx.click_passes(t, 200)
    assert sorted(i for p in passes for i in p) == list(range(len(t)))
    for p in passes:
        ts = sorted(t[i] for i in p)
        assert all(b - a > 200 for a, b in zip(ts, ts[1:]))
    assert len(passes) == 3                       # 0/50/90 need three passes; nothing needs more
