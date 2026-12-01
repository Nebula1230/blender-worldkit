#!/usr/bin/env python3
"""Reel post-production driven by one spec (reel.json): timeline, voice, tracks, edit, final mix.

    reelcut.py timeline [--spec reel.json]       -> OUT/timeline.json (shot starts, voice slots, per-frame shot/text/label)
    reelcut.py voice    [--spec reel.json]       -> OUT/voice/line_##.wav, OUT/voice_lines.json, OUT/voice_track.wav
    reelcut.py tracks   GPU_OUT [--spec ...]     -> OUT/tracks/<seg>.json (copied from GPU_OUT/<seg>/tracks.json)
    reelcut.py edit     [--clips DIR | --frames DIR] [--out OUT/film.mp4]
                                                 -> segments joined with the spec's transitions at exact times
    reelcut.py final    [--film OUT/film.mp4] [--out OUT/<name>.mp4]
                                                 -> film + text layer (OUT/overlay) + voice + ducked music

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
         "loudness": {"I": -14, "TP": -1.5, "LRA": 9}}
EDIT = {"clip_crf": 14, "clip_preset": "medium", "crf": 15, "preset": "slow", "exact": True}
MIX = {"music_gain": 1.0, "voice_gain": 1.0,
       "duck": {"threshold": 0.05, "ratio": 3, "attack": 120, "release": 800, "makeup": 1},
       "limit": 0.89, "crf": 17, "preset": "slow", "profile": "high", "audio_bitrate": "192k",
       "overlay": "overlay/o_%04d.png", "music": "music_pad.wav", "voice": "voice_track.wav"}


def merged(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merged(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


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
    def voice(self):
        try:
            import soundfile as sf
            from kokoro_onnx import Kokoro
        except ImportError:
            py = self.S.voice_python()
            if os.path.abspath(py) == os.path.abspath(sys.executable) or os.environ.get("_REELCUT_REEXEC"):
                sys.exit("voice needs kokoro_onnx + soundfile: set $REEL_PYTHON or tools.python to a Python that has them")
            env = dict(os.environ, _REELCUT_REEXEC="1", REEL_SPEC=self.S.path)
            sys.exit(subprocess.run([py, os.path.abspath(__file__), "voice", "--spec", self.S.path], env=env).returncode)
        S, V = self.S, merged(VOICE, self.S.voice)
        tl = S.timeline()
        vdir = S.voices_dir()
        kok = Kokoro(os.path.join(vdir, V["model"]), os.path.join(vdir, V["voices"]))
        vd = S.o("voice")
        os.makedirs(vd, exist_ok=True)
        s0, s1, ds = V["speed"]
        lines, bad = [], 0
        for i, (start, end, text, shot) in enumerate(tl["voice"], 1):
            speed = s0
            while True:                         # speed up (by ds, at most to s1) only when the line overflows its slot
                audio, sr = kok.create(text, voice=V["voice"], speed=speed, lang=V["lang"])
                dur = len(audio) / sr
                if start + dur <= end or speed >= s1:
                    break
                speed = round(speed + ds, 2)
            p = os.path.join(vd, f"line_{i:02d}.wav")
            sf.write(p, audio, sr)
            lines.append((start, dur, p))
            ok = start + dur <= end
            bad += not ok
            print(f"{i:2d} {shot:12s} {dur:5.2f}s slot {end - start:5.2f}s speed {speed} {'OK' if ok else 'TOO LONG'}")
        json.dump([[s, d, os.path.basename(p)] for s, d, p in lines], open(S.o("voice_lines.json"), "w"))
        total, n = tl["total"], len(lines)
        inputs, chains, labels = [], [], []
        for i, (start, _, p) in enumerate(lines):
            inputs += ["-i", p]
            chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(round(start * 1000))}[v{i}]")
            labels.append(f"[v{i}]")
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
        print(f"voice: {S.o('voice_track.wav')} | lines too long: {bad}")
        return bad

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
    def final(self, film, out):
        S, M = self.S, merged(MIX, self.S.d.get("mix"))
        probe = subprocess.run([self.FF, "-i", film], capture_output=True, text=True).stderr
        w, h = map(int, re.search(r", (\d{2,5})x(\d{2,5})", probe).groups())
        D = M["duck"]
        mix = (f"[2:a]volume={M['music_gain']}[mu];[3:a]volume={M['voice_gain']},asplit[v][key];"
               f"[mu][key]sidechaincompress=threshold={D['threshold']}:ratio={D['ratio']}:attack={D['attack']}:"
               f"release={D['release']}:makeup={D['makeup']}[md];"
               f"[v][md]amix=inputs=2:normalize=0,alimiter=limit={M['limit']}[a]")
        self.run(["-i", film, "-framerate", str(S.fps), "-i", S.o(M["overlay"]), "-i", S.o(M["music"]), "-i", S.o(M["voice"]),
                  "-filter_complex", f"[1:v]scale={w}:{h}[ov];[0:v][ov]overlay=format=auto,format=yuv420p[vid];{mix}",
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
        cut.final(os.path.abspath(a.film or S.o("film.mp4")), os.path.abspath(a.out or S.o(S.name + ".mp4")))


if __name__ == "__main__":
    main()
