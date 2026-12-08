#!/usr/bin/env python3
"""Reel post-production driven by one spec (reel.json): timeline, voice, tracks, edit, final mix.

    reelcut.py timeline [--spec reel.json]       -> OUT/timeline.json (shot starts, voice slots, per-frame shot/text/label)
    reelcut.py voice    [--spec reel.json]       -> OUT/voice/line_##.wav, OUT/voice_lines.json, OUT/voice_track.wav
    reelcut.py tracks   GPU_OUT [--spec ...]     -> OUT/tracks/<seg>.json (copied from GPU_OUT/<seg>/tracks.json)
    reelcut.py edit     [--clips DIR | --frames DIR] [--out OUT/film.mp4]
                                                 -> segments joined with the spec's transitions at exact times
    reelcut.py final    [--film OUT/film.mp4] [--out OUT/<name>.mp4] [--video-from PREV.mp4]
                                                 -> film + text layer (OUT/overlay) + voice + ducked effects/music
    reelcut.py mix      [--out OUT/mix.wav]      -> the same audio mix alone (level checks)

The spec is the path given with --spec, else $REEL_SPEC. OUT is the spec's out_dir (relative to the spec).
`edit --clips DIR` takes DIR/<seg>.mp4 (reelpost.py render output); `--frames DIR` takes DIR/<spec "frames"> PNGs.
`voice` needs kokoro_onnx + soundfile; if this Python lacks them it re-runs itself with $REEL_PYTHON / tools.python.
ffmpeg: $WORLDKIT_FFMPEG, spec tools.ffmpeg, $WORLDKIT_TOOLS / spec tools.dir / <engine>/tools (ffmpeg/ffmpeg), PATH.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reelspec import Spec  # noqa: E402

# transition name -> ffmpeg xfade transition ("cut" = plain concatenation). spec "edit.transitions" adds/overrides.
XFADE = {"whip": "hblur", "flash": "fadewhite", "wipe": "wipeleft", "dissolve": "fade", "fade": "fadeblack",
         "slide": "slideleft", "zoom": "zoomin"}
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
VOICE = {"voice": "bm_george", "lang": "en-gb", "speed": [1.0, 1.1, 0.04], "gap": 0.12,
         "model": "kokoro-v1.0.onnx", "voices": "voices-v1.0.bin",
         "clean": "highpass=f=80,lowpass=f=12000,acompressor=threshold=-20dB:ratio=3:attack=8:release=120:makeup=2",
         "eq": "bass=g=3:f=110,treble=g=1.5:f=7000", "reverb": None,
         "loudness": {"I": -14, "TP": -1.5, "LRA": 9},
         # prosody (all optional; unset = Kokoro's own defaults, so older specs render bit-identically):
         #   sentence_pause / clause_pause: Kokoro pauses at . ! ? and , ; : (s)
         #   ellipsis_pause: a real pause at "..." / "…" (s)
         #   emphasis: {"pause": 0.05, "speed": 0.92}: a line's emphasised words get a beat before them and a slower read
         #   breaths: {"gain_db": -30, "min_gap": 0.6, "lead": 0.1} soft in-breath before a line when there is room
         # per line: a shot's "voice" may carry a 3rd item {"speed": 0.95, "emphasis": ["million"]}
         "engine": "kokoro", "sentence_pause": None, "clause_pause": None, "ellipsis_pause": None, "emphasis": None,
         "breaths": None}
TTS_CREDITS = {"kokoro": {"title": "Kokoro-82M (ONNX)", "author": "hexgrad", "license": "Apache-2.0",
                          "source": "huggingface.co/hexgrad/Kokoro-82M", "url": "https://huggingface.co/hexgrad/Kokoro-82M"},
               "chatterbox": {"title": "Chatterbox TTS", "author": "Resemble AI", "license": "MIT",
                              "source": "github.com/resemble-ai/chatterbox", "url": "https://github.com/resemble-ai/chatterbox"}}
EDIT = {"clip_crf": 14, "clip_preset": "medium", "crf": 15, "preset": "slow", "exact": True}
MIX = {"music_gain": 1.0, "voice_gain": 1.0, "music_db": 0.0, "voice_db": 0.0, "sfx_db": 0.0,
       # music ducks under the voice (and under the sound effects when there are any)
       "duck": {"threshold": 0.05, "ratio": 3, "attack": 120, "release": 800, "makeup": 1},
       # sound effects and beds duck under the voice
       "sfx_duck": {"threshold": 0.06, "ratio": 2.5, "attack": 25, "release": 450, "makeup": 1},
       "limit": 0.89, "limit_level": True, "crf": 17, "preset": "slow", "profile": "high", "audio_bitrate": "192k",
       "overlay": "overlay/o_%04d.png", "music": "music_pad.wav", "voice": "voice_track.wav", "sfx": "sfx_stem.wav"}


def merged(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merged(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out



def voice_reference(S, ref):
    """A Chatterbox reference voice -> (wav path, library item or None): a library unit ("voice/narr_bonaparte",
    "@2" for a version, as scripts/voice_ref.py stores them) or a file path relative to the spec."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worldkit import library
    if re.match(r"^voice/[\w.-]+(@\d+)?$", ref):
        try:
            it = library.get(ref)
        except KeyError:
            sys.exit(f"voice.reference: {ref} is not in the asset library (scripts/voice_ref.py fetch ... --name "
                     f"{ref.split('/')[1].split('@')[0]})")
        wavs = [f for f in it.get("files", []) if f.lower().endswith((".wav", ".flac", ".mp3"))]
        if not wavs:
            sys.exit(f"voice.reference: {ref} has no audio file")
        return it.path(wavs[0]), it
    p = S.rel(ref)
    if not os.path.exists(p):
        sys.exit(f"voice.reference: {p} not found")
    return p, None


QUESTION_RISE = {"semitones": 5.0, "dur": 0.32}
_RISE_WARNED = []


def question_rise(a, sr, semitones=5.0, dur=0.32):
    """A question's rising end, made with Praat's PSOLA resynthesis (parselmouth): over the last `dur` s of voiced
    speech the pitch glides from what the TTS said to `semitones` above the line's median pitch. Kokoro ends most
    questions falling (bm_fable "World's oldest diary?": -7.7 semitones into the pause, 2026-12-04), whatever the
    text around them, so the contour is set here, not hoped for. -> (audio, {"from": Hz, "to": Hz}) or (a, None)."""
    import numpy as np
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        if not _RISE_WARNED:
            _RISE_WARNED.append(1)
            print("   question_rise: parselmouth missing in this Python (pip install praat-parselmouth): questions "
                  "keep Kokoro's falling end")
        return a, None
    snd = parselmouth.Sound(np.asarray(a, np.float64), sampling_frequency=sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=400)
    ts, hz = f0.xs(), f0.selected_array["frequency"]
    voiced = np.where(hz > 0)[0]
    if len(voiced) < 10:
        return a, None
    t_end = float(ts[voiced[-1]])
    t0 = max(float(ts[voiced[0]]), t_end - dur)
    base = float(np.median(hz[voiced]))
    near = voiced[np.abs(ts[voiced] - t0).argmin()]
    f_start = float(hz[near])
    target = base * 2 ** (semitones / 12)
    man = call(snd, "To Manipulation", 0.01, 60, 400)
    tier = call(man, "Extract pitch tier")
    call(tier, "Remove points between", t0, t_end + 0.05)
    for k in range(9):
        u = k / 8
        call(tier, "Add point", t0 + u * (t_end - t0), f_start + (target - f_start) * u ** 1.6)
    call([tier, man], "Replace pitch tier")
    out = call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    n = len(a)
    out = out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))
    return out, {"from": round(f_start, 1), "to": round(target, 1)}


def split_questions(text):
    """A text cut after each question that has more text after it: ["World's oldest diary?", "Blocks like this
    one."]. Kokoro gives a question its rising end only at the end of its input (see kk)."""
    parts = [p for p in re.split(r"(?<=\?)\s+", text.strip()) if p]
    return parts or [text]

class Cut:
    def __init__(self, spec):
        self.S = spec
        self.FF = spec.ffmpeg()

    def run(self, args):
        subprocess.run([self.FF, "-v", "error", "-y", *args], check=True)

    # ------------------------------------------------------------------ timeline
    def timeline(self):
        S = self.S
        shots, fps = S.shots, S.fps
        t, starts = 0.0, {}
        for s in shots:
            starts[s["id"]] = round(t, 3)
            t += s["dur"]
        total = round(t, 3)
        gap = merged(VOICE, S.voice)["gap"]
        voice = sorted([[round(starts[s["id"]] + s["voice"][0], 3), s["voice"][1], s["id"]] for s in shots if s.get("voice")])
        for i, v in enumerate(voice):          # each line's slot ends `gap` s before the next line (or at the end)
            v.insert(1, round(voice[i + 1][0] - gap if i + 1 < len(voice) else total, 3))
        frames, order = [], [s["id"] for s in shots]
        by_id = {s["id"]: s for s in shots}
        for f in range(int(round(total * fps))):
            g = f / fps
            cur = max((sid for sid in order if starts[sid] <= g + 1e-9), key=lambda k: starts[k])
            s = by_id[cur]
            frames.append(dict(t=round(g, 4), shot=cur, lt=round(g - starts[cur], 4), dur=s["dur"],
                               text=s.get("text", ""), label=s.get("label", "")))
        tl = dict(fps=fps, total=total, starts=starts, voice=voice, frames=frames,
                  segs=[[s["seg"], s["span"][0], s["span"][1]] for s in S.segs],
                  name=S.name, size=list(S.size),
                  shots=[dict(id=s["id"], seg=s.get("seg"), start=starts[s["id"]], dur=s["dur"]) for s in shots])
        os.makedirs(S.out, exist_ok=True)
        json.dump(tl, open(S.o("timeline.json"), "w"))
        seg_end = max(s["span"][1] for s in S.segs)
        warn = f"  (WARNING: segments end at {seg_end}s)" if abs(seg_end - total) > 1e-6 else ""
        print(f"timeline: {total}s, {len(frames)} frames, {len(voice)} voice lines -> {S.o('timeline.json')}{warn}")

    # ------------------------------------------------------------------ voice
    def silent_voice(self):
        """A reel without narration (no shot has a voice line): a silent voice track of the film's length, no lines,
        no credits, and no TTS model loaded. 2026-12-08: the loop room dropped its narration and the voice step built
        an amix of 0 inputs (ffmpeg: "Numerical result out of range")."""
        S = self.S
        total = S.timeline()["total"]
        json.dump([], open(S.o("voice_lines.json"), "w"))
        json.dump([], open(S.o("credits_voice.json"), "w"))
        self.run(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{total:.6f}", S.o("voice_track.wav")])
        print(f"voice: no voice lines in the spec: silent {S.o('voice_track.wav')} ({total:g} s)")
        return 0

    def voice(self):
        if not self.S.timeline()["voice"]:
            return self.silent_voice()
        eng = merged(VOICE, self.S.voice)["engine"]
        try:
            import soundfile as sf
            if eng == "kokoro":
                from kokoro_onnx import Kokoro  # noqa: F401
            else:
                import chatterbox  # noqa: F401
        except ImportError:
            py = self.S.voice_python()
            if os.path.abspath(py) == os.path.abspath(sys.executable) or os.environ.get("_REELCUT_REEXEC"):
                sys.exit(f"voice ({eng}) needs {'kokoro_onnx' if eng == 'kokoro' else 'chatterbox-tts'} + soundfile: "
                         "set $REEL_PYTHON or tools.python to a Python that has them")
            env = dict(os.environ, _REELCUT_REEXEC="1", REEL_SPEC=self.S.path)
            sys.exit(subprocess.run([py, os.path.abspath(__file__), "voice", "--spec", self.S.path], env=env).returncode)
        S, V = self.S, merged(VOICE, self.S.voice)
        tl = S.timeline()
        synth = self.narrated(self.tts(V), V.get("narrator"))
        vd = S.o("voice")
        os.makedirs(vd, exist_ok=True)
        s0, s1, ds = V["speed"]
        lines, bad, phrases = [], 0, []
        opts = {sh["id"]: (sh["voice"][2] if len(sh.get("voice") or []) > 2 else {}) for sh in S.shots}
        for i, (start, end, text, shot) in enumerate(tl["voice"], 1):
            o = opts.get(shot, {})
            speed = o.get("speed", s0)
            while True:                         # speed up (by ds, at most to s1) only when the line overflows its slot
                audio, sr = synth(text, speed, o)
                dur = len(audio) / sr
                if start + dur <= end or speed >= s1:
                    break
                speed = round(speed + ds, 2)
            fill = o.get("fill", V.get("fill"))
            if fill and dur < fill * (end - start) and speed > V.get("min_speed", 0.88):
                # a short line leaves dead air until the next shot: read it a little more slowly to fill `fill` of
                # its slot (never below min_speed: slower than that sounds dragged)
                slow = max(V.get("min_speed", 0.88), round(speed * dur / (fill * (end - start)), 3))
                if slow < speed - 0.01:
                    a2, sr2 = synth(text, slow, o)
                    if start + len(a2) / sr2 <= end:
                        audio, sr, speed, dur = a2, sr2, slow, len(a2) / sr2
            p = os.path.join(vd, f"line_{i:02d}.wav")
            sf.write(p, audio, sr)
            lines.append((start, dur, p))
            ph = getattr(self, "phrases", None) or []
            phrases.append(ph if len(ph) > 1 else None)
            ok = start + dur <= end
            bad += not ok
            print(f"{i:2d} {shot:12s} {dur:5.2f}s slot {end - start:5.2f}s speed {speed} {'OK' if ok else 'TOO LONG'}")
        # flow: a narrator does not wait for the cut. Where the silence before a line exceeds max_gap, the line starts
        # earlier, over the end of the previous shot (a J-cut), by at most `prelap` s: the voice runs on smoothly
        mg, pre = V.get("max_gap"), V.get("prelap", 0.8)
        if mg is not None:
            for k in range(1, len(lines)):
                st, du, pp = lines[k]
                prev_end = lines[k - 1][0] + lines[k - 1][1]
                if st - prev_end > mg:
                    lines[k] = (round(max(prev_end + mg, st - pre), 3), du, pp)
                    if phrases[k]:
                        d0 = st - lines[k][0]
                        phrases[k] = [[round(a - d0, 4), round(b - d0, 4), t] for a, b, t in phrases[k]]
        gaps = [(k + 1, round(lines[k][0] - (lines[k - 1][0] + lines[k - 1][1]), 2)) for k in range(1, len(lines))]
        long_gaps = [g for g in gaps if g[1] > V.get("warn_gap", 1.0)]
        if long_gaps:                           # guard: dead air the viewer hears as the narrator stopping
            print(f"voice: {len(long_gaps)} silence(s) over {V.get('warn_gap', 1.0)} s before lines "
                  + ", ".join(f"{k} ({g} s)" for k, g in long_gaps) + ": lengthen the previous line or shorten the shot")
        # [start, duration, file] (+ [[t0, t1, text], ...] when a line was spoken in parts: real phrase times for captions)
        json.dump([[s, d, os.path.basename(p)] + ([ph] if ph else []) for (s, d, p), ph in zip(lines, phrases)],
                  open(S.o("voice_lines.json"), "w"))
        total = tl["total"]
        inputs, chains, labels = [], [], []
        for i, (start, _, p) in enumerate(lines):
            inputs += ["-i", p]
            chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(round(start * 1000))}[v{i}]")
            labels.append(f"[v{i}]")
        B = V.get("breaths")
        if B:                                   # a soft in-breath before a line, where the gap allows it
            import sfxgen
            prev_end = 0.0
            for k, (start, dur, _) in enumerate(lines):
                bd = B.get("dur", 0.4)
                bstart = start - B.get("lead", 0.1) - bd
                if bstart - prev_end >= B.get("min_gap", 0.6) - bd and bstart >= 0:
                    bp = os.path.join(vd, f"breath_{k + 1:02d}.wav")
                    sf.write(bp, sfxgen.generate("breath", 24000, seed=k, dur=bd), 24000)
                    j = len(labels)
                    inputs += ["-i", bp]
                    chains.append(f"[{j}:a]aresample=48000,aformat=channel_layouts=mono,volume={B.get('gain_db', -30)}dB,"
                                  f"adelay={int(round(bstart * 1000))}[v{j}]")
                    labels.append(f"[v{j}]")
                prev_end = start + dur
        n = len(labels)
        body = f"{''.join(labels)}amix=inputs={n}:normalize=0,apad,atrim=0:{total}"
        for f in (V.get("clean"), V.get("eq")):
            if f:
                body += "," + f
        body += ",pan=stereo|c0=c0|c1=c0"
        rv = V.get("reverb")
        if rv and rv.get("ir"):
            inputs += ["-i", S.rel(rv["ir"])]
            body += (f",asplit[dry][wet];[wet][{n}:a]afir=dry=10:wet=10,volume={rv.get('wet', 0.2)}[rev];"
                     f"[dry][rev]amix=inputs=2:normalize=0,atrim=0:{total}[pre]")
        else:
            body += f",atrim=0:{total}[pre]"
        L = V["loudness"]
        graph = ";".join(chains + [body]) + f";[pre]loudnorm=I={L['I']}:TP={L['TP']}:LRA={L['LRA']},apad,atrim=0:{total}[out]"
        self.run([*inputs, "-filter_complex", graph, "-map", "[out]", "-ar", "48000", S.o("voice_track.wav")])
        cred = [{"sound": "narration", **TTS_CREDITS.get(V["engine"], {"title": V["engine"]}), "voice": V["voice"]}]
        if V["engine"] == "chatterbox" and V.get("reference"):
            _, item = voice_reference(S, V["reference"])
            src = (item or {}).get("source") or {}
            cred[0]["voice"] = f"cloned from {V['reference']}"
            cred.append({"sound": "narration voice reference", "title": src.get("title") or V["reference"],
                         "reader": src.get("reader"), "license": (item or {}).get("licence", "unknown (local file)"),
                         "source": src.get("url") or V["reference"]})
        if B:
            cred.append({"sound": "breaths", "title": "procedural 'breath'", "license": "generated (CC0)", "source": "post/sfxgen.py"})
        json.dump(cred, open(S.o("credits_voice.json"), "w"), indent=1)
        print(f"voice: {S.o('voice_track.wav')} | lines too long: {bad}")
        return bad

    def tts(self, V):
        """(text, speed, line options) -> (mono float audio, sample rate), for the spec's voice engine."""
        import numpy as np
        if V["engine"] == "chatterbox":
            try:
                import torch
                from chatterbox.tts import ChatterboxTTS
            except ImportError:
                sys.exit("voice engine 'chatterbox' needs `pip install chatterbox-tts` in $REEL_PYTHON "
                         "(CPU works but is slow and needs ~6 GB RAM; best on the GPU machine)")
            # GPU when there is one (the Studio); on a laptop CPU it is slow (~1-2 min of compute per second of speech)
            model = ChatterboxTTS.from_pretrained(device=V.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
            ref = voice_reference(self.S, V.get("reference"))[0] if V.get("reference") else None
            torch.manual_seed(V.get("seed", 0))

            def cb(text, speed, o):
                wav = model.generate(text, audio_prompt_path=ref, exaggeration=o.get("exaggeration", V.get("exaggeration", 0.5)),
                                     cfg_weight=o.get("cfg_weight", V.get("cfg_weight", 0.5)))
                a = wav.squeeze(0).numpy()
                if abs(speed - 1) > 1e-3:      # tempo without pitch change
                    a = self.atempo(a, model.sr, speed)
                return a, model.sr
            return cb
        from kokoro_onnx import Kokoro
        vdir = self.S.voices_dir()
        kok = Kokoro(os.path.join(vdir, V["model"]), os.path.join(vdir, V["voices"]))
        kw = {k: V[k] for k in ("sentence_pause", "clause_pause") if V.get(k) is not None}

        E = {"pause": 0.05, "speed": 0.92, **(V.get("emphasis") or {})}

        def chunks(text, words):
            """Split before each emphasised word: [(text, emphasised?)]. The word gets a beat before it and a slower read."""
            out, rest = [], text
            for w in words:
                m = re.search(r"\b" + re.escape(w) + r"\b", rest, re.I)
                if not m:
                    print(f"   emphasis: {w!r} not in {text!r}, skipped")
                    continue
                if rest[:m.start()].strip():
                    out.append((rest[:m.start()].strip(), False))
                rest = rest[m.start():]
                end = re.search(r"[,.;:!?]|$", rest).end()
                out.append((rest[:end].strip(), True))
                rest = rest[end:]
            if rest.strip():
                out.append((rest.strip(), False))
            return out or [(text, False)]

        def kk(text, speed, o):
            # Kokoro raises the pitch of a question only at the end of its input: "World's oldest diary? Blocks like
            # this one." in one call ends the question falling (-6 semitones measured), alone it rises; a question
            # with more text after it is synthesised on its own (split_questions), joined by a short pause, and its
            # end is then bent upward (question_rise), since even alone Kokoro mostly ends a question falling
            ep = o.get("ellipsis_pause", V.get("ellipsis_pause"))     # per line, else the voice default
            parts = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", text) if p.strip()] if ep else [text]
            if len(parts) > 1 and min(len(p.split()) for p in parts) < 2:
                parts = [text]                 # a one-word fragment alone sounds clipped: keep the line whole
            # emphasis never splits a phrase: separate TTS calls per piece lose the sentence's intonation and the
            # line sounds read word by word. A phrase ("..."-separated part) is always synthesised in one call;
            # "emphasis" words only drive captions/overlay highlights. The old split read is opt-in, short lines only.
            words = (o.get("emphasis") or []) if V.get("emphasis_mode") == "split" else []
            out, sr = [], 24000
            rise = o.get("question_rise", V.get("question_rise", QUESTION_RISE))     # false: Kokoro's own end
            rise = {**QUESTION_RISE, **rise} if isinstance(rise, dict) else (QUESTION_RISE if rise is True else None)
            self.phrases = []                  # [(start s, end s, text)] of the "..."-separated parts, for captions
            for q, part in enumerate(parts):
                t0 = sum(len(x) for x in out) / sr
                for qi, sent in enumerate(split_questions(part)):
                    if qi:
                        out.append(np.zeros(int(V.get("question_pause", 0.22) * sr), np.float32))
                    pieces = chunks(sent, words) if words else [(sent, False)]
                    for c, (piece, em) in enumerate(pieces):
                        if em and c > 0:
                            out.append(np.zeros(int(E["pause"] * sr), np.float32))
                        a, sr = kok.create(piece, voice=V["voice"], speed=speed * (E["speed"] if em else 1.0),
                                           lang=V["lang"], **kw)
                        last = c == len(pieces) - 1
                        if last and rise and sent.rstrip().endswith("?"):
                            a, info = question_rise(a, sr, **rise)
                            if info:
                                print(f"   question {sent!r}: end {info['from']} -> {info['to']} Hz")
                        out.append(a)
                self.phrases.append((round(t0, 4), round(sum(len(x) for x in out) / sr, 4),
                                     part + ("..." if q < len(parts) - 1 else "")))
                if q < len(parts) - 1:
                    out.append(np.zeros(int(ep * sr), np.float32))
            return (out[0] if len(out) == 1 else np.concatenate(out)), sr
        return kk

    # documentary narrator treatment, per line after the TTS: slightly lower pitch (formant-free shift kept small),
    # body, presence, no harshness, gentle compression; dry (no reverb). A preset name or a dict of the same keys.
    NARRATOR = {
        "documentary": {"pitch": -1.0, "low": 2.5, "presence": 1.5, "harsh": -3.0, "comp": 2.5},
        "documentary_deep": {"pitch": -2.0, "low": 3.0, "presence": 1.0, "harsh": -3.0, "comp": 3.0},
        "clean": {"pitch": 0.0, "low": 1.0, "presence": 1.0, "harsh": -2.0, "comp": 2.0},
    }

    def narrated(self, synth, cfg):
        if not cfg:
            return synth
        c = dict(self.NARRATOR.get(cfg, {})) if isinstance(cfg, str) else dict(cfg)
        if not c:
            sys.exit(f"voice.narrator: unknown preset {cfg!r} (presets: {', '.join(self.NARRATOR)})")
        import numpy as np

        def run(text, speed, o):
            a, sr = synth(text, speed, o)
            k = 2 ** (c.get("pitch", 0.0) / 12.0)
            af = []
            if abs(k - 1) > 1e-3:                                     # pitch without changing the duration
                af += [f"asetrate={int(sr * k)}", f"aresample={sr}", f"atempo={1 / k:.6f}"]
            af += ["highpass=f=60", f"equalizer=f=150:t=q:w=1.0:g={c.get('low', 0)}",
                   f"equalizer=f=3200:t=q:w=1.2:g={c.get('presence', 0)}",
                   f"equalizer=f=7500:t=q:w=1.5:g={c.get('harsh', 0)}"]
            if c.get("comp"):
                af.append(f"acompressor=threshold=-20dB:ratio={c['comp']}:attack=8:release=160:makeup=1.5")
            raw = subprocess.run([self.FF, "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-af",
                                  ",".join(af), "-f", "f32le", "-"], input=a.astype(np.float32).tobytes(),
                                 capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.float32).copy(), sr
        return run

    def atempo(self, a, sr, speed):
        import numpy as np
        raw = subprocess.run([self.FF, "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-af",
                              f"atempo={speed}", "-f", "f32le", "-"], input=a.astype(np.float32).tobytes(),
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32)

    # ------------------------------------------------------------------ tracks
    def tracks(self, gpu_out):
        d = self.S.o("tracks")
        os.makedirs(d, exist_ok=True)
        n = 0
        for s in self.S.segs:
            p = os.path.join(gpu_out, s["seg"], "tracks.json")
            if os.path.exists(p):
                shutil.copy(p, os.path.join(d, s["seg"] + ".json"))
                n += 1
        print(f"tracks: {n} segment(s) -> {d}")

    # ------------------------------------------------------------------ edit
    def edit(self, out, clips=None, frames=None):
        """Segments -> one film; xfade offsets come from the spans, so the film's length is the timeline's."""
        S, E, fps = self.S, merged(EDIT, self.S.d.get("edit")), self.S.fps
        xf = {**XFADE, **E.get("transitions", {})}
        segs = S.segs
        srcs = []
        for s in segs:
            if clips:
                p = os.path.join(clips, s["seg"] + ".mp4")
                if not os.path.exists(p):
                    sys.exit(f"missing clip {p}")
            else:
                p = os.path.join(os.path.dirname(out), "clips", s["seg"] + ".mp4")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                self.run(["-framerate", str(fps), "-pattern_type", "glob", "-i", os.path.join(frames, S.frames.format(seg=s["seg"])),
                          "-vf", "scale=out_color_matrix=bt709,format=yuv420p", *BT709,
                          "-c:v", "libx264", "-crf", str(E["clip_crf"]), "-preset", E["clip_preset"], p])
            srcs.append(p)
        inputs, g = [], []
        for i, (c, s) in enumerate(zip(srcs, segs)):
            inputs += ["-i", c]
            n = s["span"][1] - s["span"][0]
            # exact: every segment lasts its span (long clips trimmed, short ones hold their last frame)
            fit = f",tpad=stop_mode=clone:stop_duration={n:.4f},trim=duration={n:.4f}" if E["exact"] else ""
            g.append(f"[{i}:v]fps={fps},format=yuv420p,setpts=PTS-STARTPTS{fit},setpts=PTS-STARTPTS,fps={fps},settb=1/{fps}[s{i}]")
        cur, length = "[s0]", segs[0]["span"][1] - segs[0]["span"][0]
        for i in range(1, len(segs)):
            prev = segs[i - 1].get("out") or {"type": "cut"}
            n = segs[i]["span"][1] - segs[i]["span"][0]
            o = f"[x{i}]"
            if prev["type"] != "cut":
                if prev["type"] not in xf:
                    sys.exit(f"segment {segs[i - 1]['seg']}: unknown transition {prev['type']!r} (known: cut, {', '.join(xf)})")
                off = length - prev["dur"]
                g.append(f"{cur}[s{i}]xfade=transition={xf[prev['type']]}:duration={prev['dur']}:offset={off:.4f},fps={fps},settb=1/{fps}{o}")
                length = off + n
            else:
                g.append(f"{cur}[s{i}]concat=n=2:v=1:a=0,fps={fps},settb=1/{fps}{o}")
                length += n
            cur = o
        g.append(f"{cur}format=yuv420p[v]")
        self.run([*inputs, "-filter_complex", ";".join(g), "-map", "[v]", "-c:v", "libx264", "-crf", str(E["crf"]),
                  "-preset", E["preset"], "-pix_fmt", "yuv420p", *BT709, "-movflags", "+faststart", out])
        print(f"edit: {out} ({length:.2f}s)")

    # ------------------------------------------------------------------ final
    def mix_graph(self, M, i_music, i_voice, i_sfx):
        """Voice on top; sound effects ducked under the voice; music ducked under both; limiter. -> [a]"""
        D, X = M["duck"], M["sfx_duck"]
        sc = lambda d: (f"sidechaincompress=threshold={d['threshold']}:ratio={d['ratio']}:attack={d['attack']}:"
                        f"release={d['release']}:makeup={d['makeup']}")
        W = self.S.loop_tail() if hasattr(self.S, "loop_tail") else 0.0
        T = self.S.timeline()["total"] if W else None
        # a loop: the voice (exactly the film's length) is padded through the tail, or the ducking (which ends with
        # its shortest input) would cut the music's and the beds' tail before the fold
        vpad = f",apad=whole_dur={T + W:.6f}" if W else ""
        lim = f"alimiter=limit={M['limit']}" + ("" if M["limit_level"] else ":level=disabled")
        if W:                                     # a loop: the tail past the end folds onto the start (equal power)
            lim += (f"[pre];[pre]asplit[lh][lt];[lh]atrim=0:{T:.6f},asetpts=PTS-STARTPTS,"
                    f"afade=t=in:d={W:.6f}:curve=qsin[lhf];[lt]atrim={T:.6f}:{T + W:.6f},asetpts=PTS-STARTPTS,"
                    f"afade=t=out:d={W:.6f}:curve=qsin,apad=whole_dur={T:.6f}[ltf];"
                    f"[lhf][ltf]amix=inputs=2:normalize=0:duration=first")
        g = (f"[{i_music}:a]volume={M['music_gain']},volume={M['music_db']}dB[mu];"
             f"[{i_voice}:a]volume={M['voice_gain']},volume={M['voice_db']}dB{vpad},asplit={3 if i_sfx is not None else 2}"
             + ("[v][k1][k2];" if i_sfx is not None else "[v][key];"))
        if i_sfx is None:
            return g + f"[mu][key]{sc(D)}[md];[v][md]amix=inputs=2:normalize=0,{lim}[a]"
        return g + (f"[{i_sfx}:a]volume={M['sfx_db']}dB[sx];[sx][k1]{sc(X)}[sd];[sd]asplit[s][k3];"
                    f"[k2][k3]amix=inputs=2:normalize=0[key];[mu][key]{sc(D)}[md];"
                    f"[v][s][md]amix=inputs=3:normalize=0,{lim}[a]")

    def audio_inputs(self, M, first):
        """(-i args, music idx, voice idx, sfx idx | None); the sound-effects stem is used when it exists."""
        S = self.S
        args = ["-i", S.o(M["music"]), "-i", S.o(M["voice"])]
        sfx = S.o(M["sfx"]) if M.get("sfx") and os.path.exists(S.o(M["sfx"])) else None
        if sfx:
            args += ["-i", sfx]
        return args, first, first + 1, (first + 2 if sfx else None)

    def mix(self, out):
        """The final audio alone (OUT/mix.wav): quick to iterate on levels; `final` builds the same graph."""
        M = merged(MIX, self.S.d.get("mix"))
        args, im, iv, isx = self.audio_inputs(M, 0)
        self.run([*args, "-filter_complex", self.mix_graph(M, im, iv, isx), "-map", "[a]", "-c:a", "pcm_f32le", "-ar", "48000", out])
        print("mix:", out, "(with sound effects)" if isx is not None else "(voice + music)")

    def final(self, film, out, video_from=None):
        """Film + text layer + mix. --video-from PREV.mp4 reuses a finished video stream (audio-only changes)."""
        S, M = self.S, merged(MIX, self.S.d.get("mix"))
        if video_from:
            args, im, iv, isx = self.audio_inputs(M, 1)
            self.run(["-i", video_from, *args, "-filter_complex", self.mix_graph(M, im, iv, isx),
                      "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", M["audio_bitrate"],
                      "-shortest", "-movflags", "+faststart", out])
            print("final (video copied):", out)
            return
        probe = subprocess.run([self.FF, "-i", film], capture_output=True, text=True).stderr
        w, h = map(int, re.search(r", (\d{2,5})x(\d{2,5})", probe).groups())
        args, im, iv, isx = self.audio_inputs(M, 2)
        self.run(["-i", film, "-framerate", str(S.fps), "-i", S.o(M["overlay"]), *args,
                  "-filter_complex", f"[1:v]scale={w}:{h}[ov];[0:v][ov]overlay=format=auto,format=yuv420p[vid];"
                  + self.mix_graph(M, im, iv, isx),
                  "-map", "[vid]", "-map", "[a]", "-c:v", "libx264", "-profile:v", M["profile"], "-preset", M["preset"],
                  "-crf", str(M["crf"]), *BT709, "-c:a", "aac", "-b:a", M["audio_bitrate"], "-shortest", "-movflags", "+faststart", out])
        print("final:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="reel.json (default: $REEL_SPEC)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("timeline", "voice"):
        sp.add_parser(c).add_argument("--spec", dest="spec2")
    p = sp.add_parser("tracks")
    p.add_argument("gpu_out")
    p.add_argument("--spec", dest="spec2")
    p = sp.add_parser("edit")
    p.add_argument("--clips", help="DIR/<seg>.mp4 (reelpost.py render output)")
    p.add_argument("--frames", help="DIR/<spec frames pattern> PNG sequences")
    p.add_argument("--out", help="default OUT/film.mp4")
    p.add_argument("--spec", dest="spec2")
    p = sp.add_parser("final")
    p.add_argument("--film", help="default OUT/film.mp4")
    p.add_argument("--out", help="default OUT/<name>.mp4")
    p.add_argument("--video-from", help="copy the video stream of this finished MP4 (only the audio changed)")
    p.add_argument("--spec", dest="spec2")
    p = sp.add_parser("mix")
    p.add_argument("--out", help="default OUT/mix.wav")
    p.add_argument("--spec", dest="spec2")
    a = ap.parse_args()
    S = Spec(getattr(a, "spec2", None) or a.spec)
    cut = Cut(S)
    if a.cmd == "timeline":
        cut.timeline()
    elif a.cmd == "voice":
        cut.voice()
    elif a.cmd == "tracks":
        cut.tracks(os.path.abspath(a.gpu_out))
    elif a.cmd == "edit":
        if not (a.clips or a.frames):
            sys.exit("edit: pass --clips DIR or --frames DIR")
        out = os.path.abspath(a.out or S.o("film.mp4"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cut.edit(out, clips=a.clips and os.path.abspath(a.clips), frames=a.frames and os.path.abspath(a.frames))
    elif a.cmd == "final":
        cut.final(os.path.abspath(a.film or S.o("film.mp4")), os.path.abspath(a.out or S.o(S.name + ".mp4")),
                  a.video_from and os.path.abspath(a.video_from))
    elif a.cmd == "mix":
        cut.mix(os.path.abspath(a.out or S.o("mix.wav")))


if __name__ == "__main__":
    main()
