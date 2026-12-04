"""2026-12-04 feedback on the pyramid reel: "the interrogation phrases don't get the intention" (Kokoro ends a
question with a falling pitch when more text follows it in the same call) and "weird sound at 0:53" (a procedural
crowd cheer made of oscillators, used because no recording had been fetched)."""
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "post"))
import reelcut  # noqa: E402
import sfx  # noqa: E402
import sfxgen  # noqa: E402


def test_split_questions_cuts_after_each_question_followed_by_text():
    assert reelcut.split_questions("World's oldest diary? Blocks like this one.") == \
        ["World's oldest diary?", "Blocks like this one."]
    assert reelcut.split_questions("Where? Here? Yes.") == ["Where?", "Here?", "Yes."]
    assert reelcut.split_questions("No question here.") == ["No question here."]
    assert reelcut.split_questions("Only a question?") == ["Only a question?"]
    assert reelcut.split_questions("A 3?5 ratio stays whole.") == ["A 3?5 ratio stays whole."]


def _kokoro_calls(monkeypatch, tmp_path, text, o=None):
    calls = []

    class FakeKokoro:
        def __init__(self, *a):
            pass

        def create(self, piece, voice, speed, lang, **kw):
            calls.append(piece)
            return np.ones(2400, np.float32), 24000
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=FakeKokoro))
    cut = reelcut.Cut.__new__(reelcut.Cut)
    cut.S = types.SimpleNamespace(voices_dir=lambda: str(tmp_path))
    V = {"engine": "kokoro", "model": "m.onnx", "voices": "v.bin", "voice": "bm_fable", "lang": "en-gb",
         "ellipsis_pause": 0.3}
    a, sr = cut.tts(V)(text, 1.0, o or {})
    return calls, a, sr


def test_a_question_ends_its_own_tts_call(monkeypatch, tmp_path):
    calls, a, sr = _kokoro_calls(monkeypatch, tmp_path, "World's oldest diary? Blocks like this one.")
    assert calls == ["World's oldest diary?", "Blocks like this one."]
    assert len(a) == 2 * 2400 + int(0.22 * sr)                         # the two reads and the pause between
    calls, *_ = _kokoro_calls(monkeypatch, tmp_path, "Dragged on sand. The trick? Wet the sand... and it drops.")
    assert calls == ["Dragged on sand. The trick?", "Wet the sand", "and it drops."]
    calls, *_ = _kokoro_calls(monkeypatch, tmp_path, "A statement only. Another one.")
    assert calls == ["A statement only. Another one."]                 # no question: one call, as before


def _library(tmp_path, sources):
    S = types.SimpleNamespace(d={"sound": {"sources": sources, "seed": 0}}, rel=lambda p: None)
    os.environ["WORLDKIT_SFX"] = str(tmp_path)
    try:
        return sfx.Library(S, "ffmpeg")
    finally:
        del os.environ["WORLDKIT_SFX"]


def test_a_voice_like_sound_is_never_synthesised_without_consent(tmp_path):
    assert "cheer" in sfxgen.NEEDS_RECORDING
    lib = _library(tmp_path, {"crowd": {"procedural": "cheer"}, "hit": {"procedural": "hit"}})
    assert lib.get("crowd") == [] and lib.used["crowd"] == []          # no file, no fake cheer, no credit
    assert len(lib.get("hit")) > 0                                     # other procedural sounds still work
    lib = _library(tmp_path, {"crowd": {"procedural": "cheer", "allow_procedural": True}})
    assert len(lib.get("crowd")) > 0


def test_a_cue_without_a_usable_sound_is_skipped_not_crashed(tmp_path):
    lib = _library(tmp_path, {"crowd": {"procedural": "cheer"}})
    cues = sfx.Cues.__new__(sfx.Cues)
    cues.S, cues.lib, cues.N, cues.sil = None, lib, sfx.SR, []
    cues.sec = {"seed": 0, "cues": [{"sound": "crowd", "at": "x"}]}
    cues.at = lambda ref: 0.1
    out, log = cues.render()
    assert not out.any() and log == [{"cue": 0, "sound": "crowd", "kind": "skipped", "why": "no recording"}]


def _f0_end_vs_median(a, sr):
    import parselmouth
    hz = parselmouth.Sound(a.astype(np.float64), sr).to_pitch(0.01, 60, 400).selected_array["frequency"]
    v = hz[hz > 0]
    return 12 * np.log2(np.median(v[-6:]) / np.median(v))


def test_question_rise_bends_a_falling_end_upward():
    import pytest
    pytest.importorskip("parselmouth")
    sr = 24000
    t = np.arange(int(0.8 * sr)) / sr
    f = 140 * 2 ** (-6 * np.clip(t - 0.5, 0, None) / 0.3 / 12)         # a voice-like tone falling 6 semitones
    a = (0.3 * np.sign(np.sin(2 * np.pi * np.cumsum(f) / sr))).astype(np.float32)
    assert _f0_end_vs_median(a, sr) < -3
    b, info = reelcut.question_rise(a, sr, semitones=5, dur=0.3)
    assert len(b) == len(a) and info["to"] > info["from"]
    assert _f0_end_vs_median(b, sr) > 2


def test_question_rise_is_applied_to_questions_only_and_can_be_off(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(reelcut, "question_rise", lambda a, sr, **k: (seen.append(k) or a, {"from": 1, "to": 2}))
    _kokoro_calls(monkeypatch, tmp_path, "World's oldest diary? Blocks like this one.")
    assert seen == [reelcut.QUESTION_RISE]                              # once: the question, not the statement
    seen.clear()
    _kokoro_calls(monkeypatch, tmp_path, "The trick? Wet it.", {"question_rise": False})
    assert seen == []
    _kokoro_calls(monkeypatch, tmp_path, "The trick? Wet it.", {"question_rise": {"semitones": 3}})
    assert seen == [{"semitones": 3, "dur": 0.32}]


def test_a_chatterbox_reference_can_be_a_library_voice(tmp_path, monkeypatch):
    import pytest
    from worldkit import library
    monkeypatch.setattr(library, "ROOT", str(tmp_path / "lib"))
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF")
    library.add("voice", "narr_x", files=[str(wav)], licence="public domain (LibriVox)",
                source={"reader": "A. Reader", "url": "https://example.org/x.mp3"})
    S = types.SimpleNamespace(rel=lambda p: str(tmp_path / p))
    path, item = reelcut.voice_reference(S, "voice/narr_x")
    assert path.endswith("clip.wav") and os.path.exists(path) and item["source"]["reader"] == "A. Reader"
    assert reelcut.voice_reference(S, "clip.wav") == (str(wav), None)        # a plain file next to the spec
    with pytest.raises(SystemExit):
        reelcut.voice_reference(S, "voice/missing")
    with pytest.raises(SystemExit):
        reelcut.voice_reference(S, "nope.wav")
