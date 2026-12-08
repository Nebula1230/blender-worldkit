"""A reel that loops keeps its audio continuous across the seam (2026-12-08, the Surreal Loop Room): music and sound
beds render past the end and the final mix folds that tail onto the start (equal power), so a replay never hears the
score fade out and start again."""
import json
import os
import shutil
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import reelcut  # noqa: E402
import reelspec  # noqa: E402

SR = 48000


def _spec(tmp_path, loop):
    d = {"name": "t", "fps": 24, "out_dir": str(tmp_path / "out"),
         "segments": [{"seg": "A", "span": [0.0, 4.0]}],
         "shots": [{"id": "a", "seg": "A", "dur": 4.0}]}
    if loop is not None:
        d["loop"] = loop
    p = tmp_path / "reel.json"
    p.write_text(json.dumps(d))
    (tmp_path / "out").mkdir(exist_ok=True)                    # the timeline step's output (reelcut.py timeline)
    (tmp_path / "out" / "timeline.json").write_text(json.dumps(
        {"total": 4.0, "starts": {"a": 0.0}, "shots": [{"id": "a", "seg": "A", "dur": 4.0, "start": 0.0}], "voice": []}))
    return reelspec.Spec(str(p))


def test_loop_tail_from_the_spec(tmp_path):
    assert _spec(tmp_path, None).loop_tail() == 0.0
    assert _spec(tmp_path, True).loop_tail() == 2.0
    assert _spec(tmp_path, {"crossfade": 3}).loop_tail() == 3.0
    with pytest.raises(ValueError):
        _spec(tmp_path, {"crossfade": 0}).loop_tail()


def test_only_a_loop_folds_the_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(reelspec.Spec, "ffmpeg", lambda self: "ffmpeg")
    M = reelcut.merged(reelcut.MIX, {})
    assert "asplit[lh][lt]" not in reelcut.Cut(_spec(tmp_path, None)).mix_graph(M, 0, 1, None)
    g = reelcut.Cut(_spec(tmp_path, {"crossfade": 1.0})).mix_graph(M, 0, 1, 2)
    assert "atrim=0:4.000000" in g and "atrim=4.000000:5.000000" in g and g.endswith("duration=first[a]")


def _ff():
    return shutil.which("ffmpeg") or next((p for p in (os.path.expanduser(
        "~/Documents/engineering-reels/tools/post/ffmpeg/ffmpeg"),) if os.path.exists(p)), None)


def _wav(ff, path, x):
    subprocess.run([ff, "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-c:a",
                    "pcm_f32le", str(path)], input=np.ascontiguousarray(x, np.float32).tobytes(), check=True)


def _read(ff, path):
    raw = subprocess.run([ff, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def test_the_folded_mix_has_no_dip_at_the_seam(tmp_path, monkeypatch):
    ff = _ff()
    if not ff:
        pytest.skip("no ffmpeg")
    monkeypatch.setattr(reelspec.Spec, "ffmpeg", lambda self: ff)
    S = _spec(tmp_path, {"crossfade": 1.0})
    T, W = 4.0, 1.0
    rng = np.random.default_rng(0)
    bed = (rng.standard_normal((int((T + W) * SR), 2)) * 0.05).astype(np.float32)   # a bed running past the end
    silence = np.zeros((int(T * SR), 2), np.float32)                                # no voice
    _wav(ff, tmp_path / "music.wav", bed)
    _wav(ff, tmp_path / "voice.wav", silence)
    M = reelcut.merged(reelcut.MIX, {"limit_level": False})
    g = reelcut.Cut(S).mix_graph(M, 0, 1, None)
    out = tmp_path / "mix.wav"
    subprocess.run([ff, "-v", "error", "-y", "-i", str(tmp_path / "music.wav"), "-i", str(tmp_path / "voice.wav"),
                    "-filter_complex", g, "-map", "[a]", "-c:a", "pcm_f32le", "-ar", str(SR), str(out)], check=True)
    y = _read(ff, out).mean(1)
    assert abs(len(y) / SR - T) < 0.01                                               # exactly the film's length
    rms = lambda a, b: float(np.sqrt(np.mean(y[int(a * SR):int(b * SR)] ** 2)))
    mid = rms(1.5, 2.5)
    for a, b in ((0.0, 0.1), (0.45, 0.55), (T - 0.1, T)):                           # the seam, both sides
        assert 0.7 * mid < rms(a, b) < 1.4 * mid, (a, b, rms(a, b), mid)


def test_a_bed_to_the_end_runs_through_the_seam(tmp_path):
    import sfx
    S = _spec(tmp_path, {"crossfade": 1.0})
    S.d["sound"] = {"seed": 1, "cues": [{"sound": "hum", "bed": True, "from": 0, "to": "end", "gain_db": 0,
                                         "fade_in": 0.0, "fade_out": 0.8, "mute": False, "norm": "peak"}]}
    tone = np.ones((SR, 2), np.float32) * 0.5

    class Lib:
        def get(self, name):
            return [tone]
    tl = json.load(open(S.o("timeline.json")))
    out, log = sfx.Cues(S, tl, Lib()).render()
    assert len(out) == int(5.0 * SR)                                     # 4 s + the 1 s tail
    lvl = lambda t: float(np.abs(out[int(t * SR)]).mean())
    assert lvl(3.9) > 0.1 and lvl(4.5) > 0.1 and lvl(4.99) > 0.1         # no fade-out at the seam or in the tail
    S2 = _spec(tmp_path, None)
    S2.d["sound"] = S.d["sound"]
    out2, _ = sfx.Cues(S2, tl, Lib()).render()
    assert len(out2) == int(4.0 * SR) and float(np.abs(out2[-1]).mean()) < 0.05   # a reel that ends still fades


def test_a_reel_without_narration_gets_a_silent_voice_track(tmp_path, monkeypatch):
    """2026-12-08: the loop room dropped its narration; the voice step built an amix of 0 inputs and failed."""
    ff = _ff()
    if not ff:
        pytest.skip("no ffmpeg")
    monkeypatch.setattr(reelspec.Spec, "ffmpeg", lambda self: ff)
    S = _spec(tmp_path, None)
    monkeypatch.setitem(sys.modules, "chatterbox", None)                 # never loaded for a reel with no lines
    assert reelcut.Cut(S).voice() == 0
    y = _read(ff, S.o("voice_track.wav"))
    assert abs(len(y) / SR - 4.0) < 0.01 and float(np.abs(y).max()) == 0.0
    assert json.load(open(S.o("voice_lines.json"))) == [] and json.load(open(S.o("credits_voice.json"))) == []
