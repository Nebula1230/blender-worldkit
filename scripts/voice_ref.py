#!/usr/bin/env python3
"""Reference voices for voice cloning (Chatterbox): a clean 10-20 s clip of a narrator, stored as a library unit
voice/<name> with its licence and source, so any video can say `voice: {engine: chatterbox, reference: voice/<name>}`.

    python3 scripts/voice_ref.py search egypt                       # LibriVox (public domain) recordings on a topic
    python3 scripts/voice_ref.py fetch IDENTIFIER --name deep_uk_1 [--file 1] [--start 40] [--dur 16]
    python3 scripts/voice_ref.py pitch clip.wav                     # median F0 (Hz): <115 deep, 115-165 male, >165 high

fetch: downloads one chapter of an archive.org LibriVox item (public domain recordings), skips the spoken LibriVox
preamble (--start), cuts --dur seconds, trims silences, mono 24 kHz, loudness-normalised (-20 LUFS), measures the
median F0, and adds it to the asset library (licence "public domain (LibriVox)", source URL, reader, F0).
Never use recordings of a famous person to imitate them: references are for timbre and delivery only.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
UA = {"User-Agent": "worldkit/1.0 (voice references)"}


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def ffmpeg():
    sys.path.insert(0, os.path.join(REPO, "post"))
    import shutil
    for c in (os.environ.get("WORLDKIT_FFMPEG"), shutil.which("ffmpeg")):
        if c:
            return c
    try:
        from reelspec import Spec                       # a reel spec in the current folder knows its tools
        return Spec("reel.json").ffmpeg()
    except Exception:                                   # noqa: BLE001
        sys.exit("ffmpeg not found: set WORLDKIT_FFMPEG")


def search(topic, rows=20):
    q = urllib.parse.quote(f"collection:librivoxaudio AND title:({topic}) AND language:(English OR eng)")    # archive.org mostly stores "eng"
    d = json.loads(_get(f"https://archive.org/advancedsearch.php?q={q}&fl[]=identifier&fl[]=title&rows={rows}&output=json"))
    return [(x["identifier"], x.get("title", "")) for x in d["response"]["docs"]]


def chapters(identifier):
    meta = json.loads(_get(f"https://archive.org/metadata/{identifier}"))
    files = [f["name"] for f in meta.get("files", []) if f["name"].endswith("_64kb.mp3")]
    reader = (meta.get("metadata", {}) or {}).get("creator")
    return sorted(files), meta.get("metadata", {}), reader


def f0_median(wav16k_mono_s16, sr=16000):
    """Median fundamental frequency (Hz) of voiced frames, by autocorrelation; pure Python, sampled frames."""
    n = len(wav16k_mono_s16) // 2
    x = struct.unpack(f"<{n}h", wav16k_mono_s16[:2 * n])
    frame, lo, hi = 800, sr // 400, sr // 60
    f0s = []
    for start in range(0, n - frame - hi, max(1, (n - frame - hi) // 60)):
        seg = x[start:start + frame + hi]
        e = sum(v * v for v in seg[:frame])
        if e < frame * 300 ** 2:                        # silence / unvoiced
            continue
        best, lag = 0.0, None
        for k in range(lo, hi, 2):
            c = sum(seg[i] * seg[i + k] for i in range(0, frame, 4))
            if c > best:
                best, lag = c, k
        if lag and best > 0.3 * e / 4:
            f0s.append(sr / lag)
    f0s.sort()
    return f0s[len(f0s) // 2] if f0s else None


def fetch(identifier, name, file_index=1, start=40.0, dur=16.0, tags=()):
    files, meta, reader = chapters(identifier)
    if not files:
        sys.exit(f"{identifier}: no 64kb mp3 files")
    fn = files[min(len(files), max(1, file_index)) - 1]
    url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(fn)}"
    tmp = tempfile.mkdtemp(prefix="wkvoice_")
    mp3 = os.path.join(tmp, "src.mp3")
    with open(mp3, "wb") as fh:
        fh.write(_get(url))
    ff = ffmpeg()
    out = os.path.join(tmp, f"{name}.wav")
    af = ("silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_threshold=-40dB:stop_duration=0.35,"
          "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=7")
    subprocess.run([ff, "-v", "error", "-y", "-ss", str(start), "-t", str(dur + 6), "-i", mp3, "-af", af, "-t", str(dur),
                    "-ac", "1", "-ar", "24000", out], check=True)
    raw = subprocess.run([ff, "-v", "error", "-i", out, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    f0 = f0_median(raw)
    kind = "unknown" if f0 is None else ("deep" if f0 < 115 else "male" if f0 < 165 else "high")
    from worldkit import library as lib
    it = lib.add("voice", name, files=[out], tags=list(tags) + ["narrator", "reference", kind],
                 licence="public domain (LibriVox)", move=True,
                 source={"archive": identifier, "file": fn, "url": url, "reader": reader, "title": meta.get("title"),
                         "start_s": start, "dur_s": dur, "f0_hz": round(f0, 1) if f0 else None},
                 note=f"{reader or 'reader ?'}, F0 {f0:.0f} Hz ({kind})" if f0 else f"{reader or 'reader ?'}")
    print(f"stored {it.id}@{it['version']}: {it['note']}  -> {it.path(name + '.wav')}")
    return it


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("topic")
    f = sub.add_parser("fetch")
    f.add_argument("identifier")
    f.add_argument("--name", required=True)
    f.add_argument("--file", type=int, default=1)
    f.add_argument("--start", type=float, default=40.0)
    f.add_argument("--dur", type=float, default=16.0)
    f.add_argument("--tags", default="")
    p = sub.add_parser("pitch")
    p.add_argument("wav")
    a = ap.parse_args()
    if a.cmd == "search":
        for i, t in search(a.topic):
            print(f"{i}  |  {t}")
    elif a.cmd == "fetch":
        fetch(a.identifier, a.name, a.file, a.start, a.dur, [t for t in a.tags.split(",") if t])
    else:
        raw = subprocess.run([ffmpeg(), "-v", "error", "-i", a.wav, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        print(f"F0 median: {f0_median(raw)}")


if __name__ == "__main__":
    main()
