"""Maqam music in the post kit: scales, rhythms, phrase generators, style presets (pure Python), and the numpy
instruments / score layers (skipped when numpy is absent)."""
import json
import os
import random
import shutil
import sys
import wave

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POST = os.path.join(REPO, "post")
if POST not in sys.path:
    sys.path.insert(0, POST)

import maqam as mq  # noqa: E402
import musicstyles  # noqa: E402


# ---------------------------------------------------------------------- scales
def test_maqam_pitches():
    assert [mq.midi("hijaz", 62, d) for d in range(8)] == [62, 63, 66, 67, 69, 70, 72, 74]
    assert mq.midi("bayati", 62, 1) == 63.5                      # E half-flat
    assert mq.midi("rast", 60, 2) == 63.5 and mq.midi("rast", 60, 6) == 70.5
    assert mq.midi("rast", 60, 6, "down") == 70                  # descending Rast: B flat
    assert mq.midi("nahawand", 60, 6) == 71 and mq.midi("nahawand", 60, 6, "down") == 70
    assert mq.midi("saba", 62, 3) == 66 and mq.midi("saba", 62, 7) == 73   # G flat, diminished octave (D flat)
    assert mq.midi("hijaz", 62, -1) == 60 and mq.midi("hijaz", 62, 8) == 75
    assert mq.midi("kurd", 62, 1) == 63


@pytest.mark.parametrize("name", sorted(mq.MAQAMAT))
def test_every_maqam_is_well_formed(name):
    for direction in ("up", "down"):
        sc = mq.scale(name, direction)
        assert len(sc) == 7 and sc[0] == 0
        assert all(b > a for a, b in zip(sc, sc[1:])) and sc[-1] < 1200
        assert all(c % 50 == 0 for c in sc)                     # 24-TET: quarter tones at most
    assert 1 <= mq.get(name)["ghammaz"] <= 4
    for d in range(-7, 15):
        assert mq.in_maqam(name, mq.midi(name, 62, d), 62)
    assert {0, 7} <= set(mq.stable(name))


def test_quarter_tones_only_where_expected():
    quarter = {n for n in mq.MAQAMAT if any(c % 100 for c in mq.scale(n) + mq.scale(n, "down"))}
    assert quarter == {"rast", "bayati", "saba"}
    assert not mq.in_maqam("hijaz", 63.5, 62) and mq.in_maqam("bayati", 63.5, 62)


def test_unknown_maqam_and_rhythm_fail_clearly():
    with pytest.raises(ValueError, match="unknown"):
        mq.midi("lydian", 60, 1)
    with pytest.raises(ValueError, match="unknown rhythm"):
        mq.events("bossa")


# ---------------------------------------------------------------------- rhythms
def test_rhythm_skeletons():
    sk = lambda n: [(b, s) for b, s, _ in mq.events(n)]
    assert sk("maqsum") == [(0, "D"), (0.5, "T"), (1.5, "T"), (2, "D"), (3, "T")]
    assert sk("baladi") == [(0, "D"), (0.5, "D"), (1.5, "T"), (2, "D"), (3, "T")]
    assert sk("saidi") == [(0, "D"), (0.5, "T"), (1.5, "D"), (2, "D"), (3, "T")]
    assert mq.rhythm("masmoudi")["beats"] == 8 and sk("masmoudi")[0] == (0, "D")
    for name, r in mq.IQAAT.items():
        assert all(0 <= b < r["beats"] and s in "DTkS" for b, s in r["strokes"]), name


def test_ornaments_keep_the_skeleton_and_are_deterministic():
    a = mq.events("maqsum", ornaments=0.8, rng=random.Random(3))
    b = mq.events("maqsum", ornaments=0.8, rng=random.Random(3))
    assert a == b
    skel = {(b_, s) for b_, s, _ in mq.events("maqsum")}
    assert skel <= {(b_, s) for b_, s, _ in a}
    extra = [e for e in a if (e[0], e[1]) not in skel]
    assert extra and all(s == "k" for _, s, _ in extra)
    assert len({b_ for b_, _, _ in a}) == len(a)                # never two strokes on one slot


@pytest.mark.parametrize("kind", ["roll", "triplet", "doum_run"])
def test_fills_stay_inside_their_window_and_crescendo(kind):
    f = mq.fill(1.0, kind, random.Random(1))
    assert f and all(0 <= b < 1.0 for b, _, _ in f)
    assert f[-1][2] > f[0][2]


# ---------------------------------------------------------------------- melodic phrases
def test_taqsim_is_deterministic_and_inside_its_window():
    a = mq.phrases("bayati", 4.0, 20.0, beat=0.5, rng=random.Random(5))
    b = mq.phrases("bayati", 4.0, 20.0, beat=0.5, rng=random.Random(5))
    c = mq.phrases("bayati", 4.0, 20.0, beat=0.5, rng=random.Random(6))
    assert a == b and a != c
    assert all(4.0 <= n["t"] and n["t"] + n["dur"] <= 20.0 + 1e-6 for n in a)
    assert all(-3 <= n["deg"] <= 10 for n in a)
    assert all(x["t"] + x["dur"] <= y["t"] + 1e-6 for x, y in zip(a, a[1:]))   # monophonic, in order
    assert a[-1]["deg"] == 0 and a[-1]["orn"] is None                          # qafla on the tonic
    assert len({n["phrase"] for n in a}) >= 2                                  # phrases separated by rests


@pytest.mark.parametrize("mode", ["taqsim", "sustain"])
def test_every_line_comes_home_to_the_tonic(mode):
    for seed in range(60):
        for a, b in ((0, 3.2), (0, 6), (4, 20), (10, 40)):
            n = mq.phrases("saba", a, b, 0.5, random.Random(seed), mode)
            main = [x for x in n if not x["orn"]]
            assert main and main[-1]["deg"] == 0, (seed, a, b)
            assert all(a <= x["t"] and x["t"] + x["dur"] <= b + 1e-6 for x in n)


def test_ornaments_only_where_the_narration_is_quiet():
    busy = mq.phrases("hijaz", 0, 30, beat=0.5, rng=random.Random(2), quiet=lambda t: False)
    assert not any(n["orn"] for n in busy)
    free = mq.phrases("hijaz", 0, 30, beat=0.5, rng=random.Random(2), ornaments=1.0)
    assert any(n["orn"] for n in free)
    gaps = mq.phrases("hijaz", 0, 30, beat=0.5, rng=random.Random(2), ornaments=1.0, quiet=lambda t: 10 <= t < 20)
    assert any(n["orn"] for n in gaps) and all(10 <= n["t"] < 20.5 for n in gaps if n["orn"])


def test_sustain_rests_on_resting_degrees():
    s = mq.phrases("rast", 0, 30, beat=0.5, rng=random.Random(1), mode="sustain")
    main = [n for n in s if not n["orn"]]
    assert main and all(n["deg"] in (0, 4, 7) for n in main)
    assert min(n["dur"] for n in main[:-1]) >= 1.5


def test_scale_walk_fits_its_window():
    w = mq.scale_walk("saba", 0, beat=1.0, end=6.0)
    assert [n["deg"] for n in w] == list(range(8)) + list(range(6, -1, -1))
    assert w[-1]["t"] + w[-1]["dur"] <= 6.0 + 1e-6


def test_oud_riff_follows_the_rhythm():
    r = mq.riff("hijaz", 0, 8, beat=0.5, rhythm_name="maqsum", rng=random.Random(1))
    onsets = sorted({round(n["t"] % 2.0, 6) for n in r})
    assert onsets == [0.0, 0.25, 0.75, 1.0, 1.5]
    assert all(n["deg"] in (-7, 0) for n in r if n["stroke"] == "D")


# ---------------------------------------------------------------------- styles
def test_no_style_is_unchanged():
    m = {"bpm": 90, "layers": [{"type": "pad"}]}
    assert musicstyles.expand(m) is m


def test_style_expansion_and_overrides():
    m = musicstyles.expand({"style": "ancient_egypt", "bpm": 120, "maqam": {"changes": [["B", "saba"]]},
                            "curves": {"ney": [[0, 0.2]]},
                            "layers": [{"id": "ney", "type": "ney", "level": 0.3, "sections": [{"from": "B"}]},
                                       {"id": "oud", "off": True}, {"type": "hit", "at": "G"}]})
    ids = [x.get("id") or x["type"] for x in m["layers"]]
    assert ids == ["drone", "ney", "darbuka", "frame_drum", "sistrum", "hit"]
    ney = m["layers"][1]
    assert ney["level"] == 0.3 and ney["mode"] == "taqsim" and ney["sections"] == [{"from": "B"}]
    assert m["bpm"] == 120 and m["maqam"] == {"tonic": 62, "name": "hijaz", "changes": [["B", "saba"]]}
    assert m["curves"]["ney"] == [[0, 0.2]] and "drums" in m["curves"]
    assert "darbuka_strokes" in m["sources"] and m["ai_bed"]["prompt"]
    assert musicstyles.STYLES["ancient_egypt"]["layers"][1]["level"] != 0.3       # the preset is never mutated


def test_unknown_style_fails():
    with pytest.raises(ValueError, match="unknown style"):
        musicstyles.expand({"style": "baroque"})


def test_every_music_layer_is_a_registered_plugin(registry):
    import music
    names = set(registry.names(namespace="music"))
    assert {f"music.{t}" for t in music.LAYER} <= names
    for st in musicstyles.STYLES.values():
        for layer in st["layers"]:
            _, probs, _ = registry.validate(f"music.{layer['type']}", {k: v for k, v in layer.items() if k != "type"})
            assert not probs, (layer, probs)


def test_style_sources_are_fetched_with_the_sound_sources(tmp_path):
    import sfx
    from reelspec import Spec
    p = tmp_path / "reel.json"
    p.write_text(json.dumps({"shots": [{"id": "a", "dur": 1}], "segments": [{"seg": "A", "span": [0, 1]}],
                             "music": {"style": "ancient_egypt"},
                             "sound": {"sources": {"frame_drum": {"procedural": "drum"}}}}))
    srcs = sfx.fetch_sources(Spec(str(p)))
    assert "darbuka_strokes" in srcs and srcs["frame_drum"] == {"procedural": "drum"}   # sound.sources wins
    assert all("CC0" in json.dumps(v) or "freesound" in v for v in srcs.values() if "procedural" not in v)


# ---------------------------------------------------------------------- AI bed (prepared, no model here)
def test_musicgen_chunks_cover_the_reel():
    import musicgen
    for total in (10, 30, 47, 72, 150):
        for b in musicgen.BACKENDS.values():
            ch = musicgen.chunks(total, b["chunk"], b["overlap"], 3)
            n, L = len(ch), ch[0][0]
            assert L <= b["chunk"] + 1e-6 and abs(n * L - (n - 1) * b["overlap"] * (n > 1) - total) < 0.01
            assert [s for _, s in ch] == list(range(3, 3 + n))


def test_ai_backends_sit_behind_the_noncommercial_switch(registry, tmp_path):
    import musicgen
    for b in musicgen.BACKENDS.values():
        assert registry.licence_class(b["license"]) == "noncommercial"
    t = musicgen.gpu_task("../reel.json", "musicgen", repo="/r")
    assert t["env"]["WORLDKIT_ALLOW_NONCOMMERCIAL"] == "1" and "--spec ../reel.json" in t["cmd"] and t["vram_gb"] > 0


# ---------------------------------------------------------------------- numpy parts
try:
    import numpy as np
except ImportError:
    np = None
needs_np = pytest.mark.skipif(np is None, reason="numpy not installed")


def _ffmpeg():
    for c in (os.environ.get("WORLDKIT_FFMPEG"), os.path.join(REPO, "tools", "ffmpeg", "ffmpeg"), shutil.which("ffmpeg"),
              os.path.expanduser("~/Documents/engineering-reels/tools/post/ffmpeg/ffmpeg")):
        if c and os.path.exists(c):
            return c
    return None


def _spec(tmp_path, tl, music, **extra):
    from reelspec import Spec
    shots = [{"id": s["id"], "dur": s["dur"]} for s in tl["shots"]]
    d = {"name": "t", "shots": shots, "segments": [{"seg": "A", "span": [0, tl["total"]]}], "out_dir": "out",
         "music": music, **extra}
    if _ffmpeg():
        d["tools"] = {"ffmpeg": _ffmpeg()}
    (tmp_path / "reel.json").write_text(json.dumps(d))
    os.makedirs(tmp_path / "out", exist_ok=True)
    return Spec(str(tmp_path / "reel.json"))


def _tl(total=12.0, cut=4.0):
    shots = [{"id": f"s{k}", "dur": cut, "start": k * cut} for k in range(int(total // cut))]
    return {"total": total, "starts": {s["id"]: s["start"] for s in shots}, "shots": shots, "voice": []}


@needs_np
def test_legacy_chord_score_is_bit_identical(tmp_path):
    import music
    fx = json.load(open(os.path.join(REPO, "tests", "fixtures", "music_legacy.json")))
    S = _spec(tmp_path, fx["timeline"], fx["music"])
    sc = music.Score(S, fx["timeline"])
    for spec in fx["music"]["layers"]:
        getattr(sc, spec["type"])({**music.LAYER[spec["type"]], **spec})
    x = np.stack([sc.L, sc.R], 1)
    assert float((x ** 2).sum()) == pytest.approx(fx["expect"]["sumsq"], rel=1e-7)
    probes = [float(x[i, c]) for i, c in ((48000, 0), (1000000, 1), (2000000, 0), (3000000, 1))]
    assert probes == pytest.approx(fx["expect"]["probe"], abs=1e-7)


@needs_np
@pytest.mark.parametrize("note", [62.0, 63.5, 69.5, 75.5])
def test_ney_and_oud_play_in_tune(note):
    import musicinst as mi
    sr = 48000
    ney = mi.ney_phrase([(0.0, 2.0, note + 12, None)], sr, np.random.default_rng(1))
    oud = mi.oud_note(mi.hz(note - 12), 1.0, sr, np.random.default_rng(1))
    for x, m in ((ney, note + 12), (oud, note - 12)):
        f = mi.estimate_f0(x, sr)
        assert f and abs(1200 * np.log2(f / mi.hz(m))) < 6


@needs_np
def test_instruments_are_deterministic_and_bounded():
    import musicinst as mi
    sr = 48000
    for fn in (lambda r: mi.drum_stroke("darbuka", "D", sr, r), lambda r: mi.drum_stroke("frame", "T", sr, r),
               lambda r: mi.sistrum_shake(sr, r), lambda r: mi.reed_drone(110.0, 1.0, sr, r),
               lambda r: mi.oud_note(147.0, 0.8, sr, r, tremolo=12)):
        a, b = fn(np.random.default_rng(4)), fn(np.random.default_rng(4))
        assert np.array_equal(a, b) and np.all(np.isfinite(a)) and np.abs(a).max() <= 1.5


@needs_np
def test_doum_is_darker_than_tek():
    import musicinst as mi
    sr = 48000
    hits = [mi.drum_stroke("darbuka", s, sr, np.random.default_rng(k)) for k, s in enumerate("TDTD")]
    cls = mi.classify_strokes(hits, sr)
    assert set(cls["D"]) <= {1, 3} and set(cls["T"]) <= {0, 2}


@needs_np
def test_maqam_layers_render_deterministically_and_honour_silences(tmp_path):
    import music
    tl = _tl(12.0)
    M = {"style": "ancient_egypt", "bpm": 120, "silences": [["s1-0.3", "s1+0.05"]],
         "curves": {k: [[0, 1.0], ["end", 1.0]] for k in ("drone", "ney", "oud", "drums", "frame", "sistrum")},
         "layers": [{"id": "darbuka", "type": "darbuka", "samples": None, "fills": "cuts"},
                    {"id": "frame_drum", "type": "frame_drum", "samples": None}]}
    S = _spec(tmp_path, tl, M)
    runs = []
    for _ in range(2):
        sc = music.Score(S, tl, voice=False)
        sc.run_layers()
        w = sc.silence_window()
        runs.append((sc.L * w, sc.R * w, sc))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.any(runs[0][0])
    sr = runs[0][2].SR
    assert not np.any(runs[0][0][int(3.7 * sr):int(4.05 * sr)])
    kinds = {e[0] for e in runs[0][2].events}
    assert {"ney", "oud", "darbuka", "frame", "sistrum"} <= kinds
    assert any(e[2] == "fill" for e in runs[0][2].events)


@needs_np
def test_fills_go_into_the_narration_gaps(tmp_path):
    import music
    tl = _tl(12.0)
    tl["voice"] = [[0.2, 5.0, "a", "s0"], [6.5, 12.0, "b", "s1"]]
    S = _spec(tmp_path, tl, {"bpm": 120, "curves": {"d": [[0, 1], ["end", 1]]},
                             "layers": [{"type": "darbuka", "curve": "d", "fills": "gaps"}]})
    json.dump([[0.2, 4.5, "l1.wav"], [6.5, 4.0, "l2.wav"]], open(S.o("voice_lines.json"), "w"))
    sc = music.Score(S, tl)
    assert sc.gaps() == [(4.7, 6.5), (10.5, 12.0)]
    sc.run_layers()
    fills = [t for k, t, why in sc.events if why == "fill"]
    assert fills and all(4.7 <= t <= 6.5 or 10.5 <= t <= 12.0 for t in fills)


@needs_np
def test_recordings_replace_synthesis_when_present(tmp_path, monkeypatch):
    import music
    sr = 48000
    lib = tmp_path / "sfxlib" / "ney_rec"
    lib.mkdir(parents=True)
    t = np.arange(int(1.5 * sr)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 587.33 * t) * np.minimum(1, t / 0.05)
    with wave.open(str(lib / "flute_D5_.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((tone * 32767).astype("<i2").tobytes())
    json.dump({"title": "test tone", "license": "CC0", "source": "test"}, open(str(lib / "flute_D5_.wav.json"), "w"))
    monkeypatch.setenv("WORLDKIT_SFX", str(tmp_path / "sfxlib"))
    if not _ffmpeg():
        pytest.skip("ffmpeg not found")
    tl = _tl(8.0)
    S = _spec(tmp_path, tl, {"bpm": 120, "maqam": "hijaz", "curves": {"c": [[0, 1], ["end", 1]]},
                             "layers": [{"type": "ney", "curve": "c", "samples": {"sound": "ney_rec"}},
                                        {"type": "darbuka", "curve": "c", "samples": {"sound": "missing_drum"}}]})
    sc = music.Score(S, tl, voice=False)
    sc.run_layers()
    assert np.any(sc.L)
    assert "ney_rec" in sc.lib.used and "ney (synthesised)" not in sc.credits      # credited from the sidecar
    assert "darbuka (synthesised)" in sc.credits


@needs_np
def test_noncommercial_bed_needs_the_switch(tmp_path, monkeypatch):
    import music
    if not _ffmpeg():
        pytest.skip("ffmpeg not found")
    tl = _tl(4.0)
    S = _spec(tmp_path, tl, {"layers": [{"type": "bed", "file": "{out}/bed.wav", "level": 0.5}]})
    sr = 48000
    with wave.open(S.o("bed.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.full((sr * 2, 2), 0.3) * 32767).astype("<i2").tobytes())
    json.dump({"license": "non-commercial: CC-BY-NC-4.0 (MusicGen weights)", "label": "AI-generated music"},
              open(S.o("bed.wav.json"), "w"))
    monkeypatch.delenv("WORLDKIT_ALLOW_NONCOMMERCIAL", raising=False)
    sc = music.Score(S, tl, voice=False)
    sc.run_layers()
    assert not np.any(sc.L)
    monkeypatch.setenv("WORLDKIT_ALLOW_NONCOMMERCIAL", "1")
    sc = music.Score(S, tl, voice=False)
    sc.run_layers()
    assert np.any(sc.L) and any("non-commercial" in c["license"] for c in sc.credits.values())


@needs_np
def test_demos_render_standalone_from_a_reel_spec(tmp_path):
    import music
    if not _ffmpeg():
        pytest.skip("ffmpeg not found")
    tl = _tl(8.0)
    S = _spec(tmp_path, tl, {"style": "ancient_egypt", "maqam": {"tonic": 60, "name": "hijaz",
                                                                 "changes": [["s1", "saba"]]}})
    made = music.demos(S, str(tmp_path / "demos"), only=["sistrum_hits_accents_roll"])
    assert [m[0] for m in made] == ["sistrum_hits_accents_roll"]
    assert os.path.getsize(made[0][1]) > 100000 and made[0][2].TONIC == 60
    assert not os.path.exists(S.o("credits_music.json")) and not os.path.exists(S.o("music_check.json"))
    assert os.path.exists(str(tmp_path / "demos" / "sistrum_hits_accents_roll.credits.json"))


# ---------------------------------------------------------------------- cinematic (ancient_egypt_epic)
def test_epic_rhythms():
    sk = lambda n: [(b, s) for b, s, _ in mq.events(n)]
    assert sk("epic") == [(0, "D"), (1.5, "k"), (2, "D"), (3, "D")]
    assert mq.rhythm("epic_half")["beats"] == 8 and sk("heartbeat") == [(0, "D"), (0.5, "k")]


def test_variant_selects_a_music_alternative(tmp_path):
    import music
    from reelspec import Spec
    p = tmp_path / "reel.json"
    p.write_text(json.dumps({"shots": [{"id": "a", "dur": 4}], "segments": [{"seg": "A", "span": [0, 4]}],
                             "music": {"style": "ancient_egypt"},
                             "music_alternatives": {"epic": {"style": "ancient_egypt_epic"}}}))
    S = Spec(str(p))
    m, out = music.variant_music(S, "epic")
    assert m["style"] == "ancient_egypt_epic" and out.endswith("music_pad_epic.wav")
    assert music.variant_music(S)[1].endswith("music_pad.wav")
    with pytest.raises(SystemExit, match="no music_alternatives"):
        music.variant_music(S, "nope")


def test_epic_style_is_slow_hijaz_with_a_hall_and_an_epic_ai_prompt():
    m = musicstyles.expand({"style": "ancient_egypt_epic"})
    assert 70 <= m["bpm"] <= 80 and m["maqam"]["name"] == "hijaz"
    assert {"strings", "choir", "harp", "duduk", "taiko"} <= {x["type"] for x in m["layers"]}
    assert "hall" in m["master"]["reverb"] and "ir" not in m["master"]["reverb"]
    assert "choir" in m["ai_bed"]["prompt"] and "Ramses" not in m["ai_bed"]["prompt"]


@needs_np
def test_duduk_and_harp_play_in_tune():
    import musicinst as mi
    sr = 48000
    for note in (62.0, 63.0, 66.0, 69.0):
        d = mi.duduk_phrase([(0.0, 2.0, note, None)], sr, np.random.default_rng(1))
        h = mi.harp_note(mi.hz(note), 2.0, sr, np.random.default_rng(1))
        for x in (d, h):
            f = mi.estimate_f0(x, sr)
            assert f and abs(1200 * np.log2(f / mi.hz(note))) < 8, (note, f)


@needs_np
@pytest.mark.parametrize("vowel,lo,hi", [("a", 700, 1000), ("o", 400, 700), ("u", 200, 450), ("e", 400, 700)])
def test_choir_vowels_peak_at_their_first_formant(vowel, lo, hi):
    import musicinst as mi
    f0 = 220.0                                          # a soft female choir
    tab = mi.vowel_table(f0, vowel)
    spec = np.abs(np.fft.rfft(tab))                   # bin k = harmonic k
    k = int(np.argmax(spec[1:40])) + 1
    assert lo <= k * f0 <= hi


@needs_np
def test_pads_are_deterministic_and_taiko_is_the_darkest_drum():
    import musicinst as mi
    sr = 48000
    for kind in ("strings", "choir"):
        a = mi.pad_chord(kind, [50, 54, 57], 1.0, sr, np.random.default_rng(2))
        b = mi.pad_chord(kind, [50, 54, 57], 1.0, sr, np.random.default_rng(2))
        assert np.array_equal(a, b) and np.all(np.isfinite(a)) and np.abs(a).max() > 0.05
    c = lambda k: mi.centroid(mi.drum_stroke(k, "D", sr, np.random.default_rng(0)), sr)
    assert c("taiko") < c("darbuka") and c("taiko") < c("frame")


@needs_np
def test_hall_ir_is_warm_and_decays_at_its_rt60():
    import musicinst as mi
    sr = 48000
    ir = mi.hall_ir(sr, rt60=2.0, seed=1)
    x = ir[:, 0]
    e = lambda a, b: 10 * np.log10((x[int(a * sr):int(b * sr)] ** 2).mean())
    slope = (e(1.2, 1.4) - e(0.2, 0.4)) / 1.0          # dB per second of the tail
    assert -45 < slope < -20                            # -60 dB / 2 s = -30 dB/s (lows ring longer)
    X = np.abs(np.fft.rfft(x[int(0.8 * sr):]))
    f = np.fft.rfftfreq(len(x) - int(0.8 * sr), 1 / sr)
    assert X[(f > 100) & (f < 300)].mean() > 2 * X[(f > 5000) & (f < 9000)].mean()   # late tail is warm
    assert not np.allclose(ir[:, 0], ir[:, 1])          # stereo, decorrelated


@needs_np
def test_modal_harmony_segments_and_pads_follow_it(tmp_path):
    import music
    tl = _tl(12.0)
    M = {"bpm": 120, "maqam": "hijaz", "harmony": {"chords": [[0, 2, 4], [1, 3, 5]], "bars": 1,
                                                   "changes": [["s2", [[3, 5, 7]]]]},
         "silences": [["s1-0.3", "s1"]], "curves": {"c": [[0, 1], ["end", 1]]},
         "layers": [{"type": "strings", "curve": "c", "voices": 2}, {"type": "harp", "curve": "c"}]}
    S = _spec(tmp_path, tl, M)
    sc = music.Score(S, tl, voice=False)
    segs = sc.chords()
    assert segs[0] == (0.0, 2.0, [0, 2, 4]) and segs[1] == (2.0, 4.0, [1, 3, 5])
    assert segs[-1] == (8.0, 12.0, [3, 5, 7])           # a change restarts and holds its list
    sc.run_layers()
    w = sc.silence_window()
    sr = sc.SR
    y = (sc.L * w)
    assert not np.any(y[int(3.7 * sr):int(4.0 * sr)])
    rms = [np.sqrt((y[int(t * sr):int((t + 0.25) * sr)] ** 2).mean()) for t in np.arange(0.5, 3.5, 0.25)]
    assert min(rms) > 0.1 * max(rms)                    # crossfaded chords: no hole at the chord change (2.0 s)
    assert {"strings", "harp"} <= {e[0] for e in sc.events}


@needs_np
def test_curves_must_move_forward_in_time(tmp_path):
    import music
    tl = _tl(8.0)
    S = _spec(tmp_path, tl, {"curves": {"c": [[0, 1], ["s1", 0.5], ["s0+1", 0.2]]}, "layers": []})
    with pytest.raises(SystemExit, match="goes back in time"):
        music.Score(S, tl, voice=False)


@needs_np
def test_drum_beat_scale_doubles_the_tempo(tmp_path):
    import music
    tl = _tl(8.0)
    base = {"bpm": 60, "curves": {"c": [[0, 1], ["end", 1]]}}
    counts = []
    for bs in (1.0, 0.5):
        S = _spec(tmp_path, tl, {**base, "layers": [{"type": "darbuka", "curve": "c", "ornaments": 0, "sync": None,
                                                     "humanize": 0, "beat_scale": bs}]})
        sc = music.Score(S, tl, voice=False)
        counts.append(len(sc.drum_events({**music.LAYER["darbuka"], **sc.M["layers"][0]}, random.Random(1), 0, 8)))
    assert counts[1] == 2 * counts[0]


def test_library_add_skips_identical_reruns(tmp_path, monkeypatch):
    import music
    from worldkit import library as lib
    monkeypatch.setattr(lib, "ROOT", str(tmp_path / "lib"))
    f = tmp_path / "x.wav"
    f.write_bytes(b"RIFF-one")
    assert music.lib_add(lib, "sound", "t", str(f), licence="procedural")["version"] == 1
    assert music.lib_add(lib, "sound", "t", str(f), licence="procedural")["version"] == 1   # same bytes: no copy
    f.write_bytes(b"RIFF-two")
    assert music.lib_add(lib, "sound", "t", str(f), licence="procedural")["version"] == 2


def test_cinematic_calm_is_a_slow_score_without_drums():
    # 2026-12-04: the pyramid's 120 BPM darbuka score made the reel feel rushed; the calm style has no drum layer
    import musicstyles as MS
    e = MS.expand({"style": "cinematic_calm"})
    types = {x["type"] for x in e["layers"]}
    assert e["bpm"] <= 72 and not types & {"darbuka", "frame_drum", "taiko", "oud"}
    assert {"strings", "choir", "ney"} <= types and e["harmony"]["chords"]
    e = MS.expand({"style": "cinematic_calm", "layers": [{"id": "hit", "type": "hit", "at": "capstone"}]})
    assert [x["id"] for x in e["layers"]][-1] == "hit"                  # a video's own events added on top


@needs_np
def test_a_loop_score_renders_past_the_end_without_a_fade(tmp_path):
    # 2026-12-08: a looping reel's score must not fade out and start again at every replay; it runs through the
    # tail that the final mix folds onto the start (reelcut mix_graph)
    import music
    if not _ffmpeg():
        pytest.skip("ffmpeg not found")
    tl = _tl(8.0)
    S = _spec(tmp_path, tl, {"style": "cinematic_calm", "seed": 3}, loop={"crossfade": 2.0})
    sc = music.Score(S, tl, voice=False)
    assert sc.TOTAL == pytest.approx(10.0) and sc.LOOP == 2.0
    out = S.o("music.wav")
    sc.render(out, credits=False)
    with wave.open(out) as w:
        n, sr = w.getnframes(), w.getframerate()
        w.setpos(int(9.5 * sr))
        tail = np.frombuffer(w.readframes(int(0.4 * sr)), dtype="<f4" if w.getsampwidth() == 4 else "<i2")
    assert n / sr == pytest.approx(10.0, abs=0.05)
    assert np.abs(tail.astype(float)).mean() > 0                       # still playing at the very end: no fade-out
