#!/usr/bin/env python3
"""AI foley for a finished clip with MMAudio (GPU, ~6 GB VRAM): sound generated from the picture.

    python3 post/foley.py IN.mp4 OUT.mp4 --prompt "busy street, footsteps, distant traffic"
        [--voice narration.wav] [--foley-db -14] [--seed 42]

MMAudio is trained on 8 s clips, so the video is cut into 8 s chunks, each chunk gets its
own audio, the chunks are joined, and the result is muxed back (optionally under a voice
track, foley lowered by --foley-db). Needs scripts/gpu_cloud_setup.sh --with-mmaudio.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.environ.get("WORLDKIT_TOOLS", os.path.join(REPO, "tools"))
FFMPEG = os.environ.get("WORLDKIT_FFMPEG", os.path.join(TOOLS, "ffmpeg", "ffmpeg"))
FFPROBE = os.path.join(os.path.dirname(FFMPEG), "ffprobe")
MMAUDIO = os.path.join(TOOLS, "MMAudio")
CHUNK = 8.0


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd[:5]), "...")
    subprocess.run(cmd, check=True, **kw)


def duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout
    return float(json.loads(out)["format"]["duration"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--negative", default="music, speech")
    ap.add_argument("--voice")
    ap.add_argument("--foley-db", type=float, default=-14.0, help="foley gain under a voice track")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    sys.path.insert(0, REPO)
    from worldkit import toolenv
    py = toolenv.python(MMAUDIO)          # tools/MMAudio/PYTHON (venv or conda env), see scripts/lib/pyenv.sh
    if not py:
        sys.exit("MMAudio not installed: scripts/gpu_cloud_setup.sh --with-mmaudio")
    total = duration(a.video)
    work = tempfile.mkdtemp(prefix="foley_", dir=os.path.dirname(os.path.abspath(a.out)))
    try:
        flacs, t, i = [], 0.0, 0
        while t < total - 0.05:
            d = min(CHUNK, total - t)
            clip = os.path.join(work, f"c{i:03d}.mp4")
            run([FFMPEG, "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-t", f"{d:.3f}", "-i", a.video,
                 "-an", "-c:v", "libx264", "-crf", "18", clip])
            run([py, "demo.py", "--video", clip, "--prompt", a.prompt, "--negative_prompt", a.negative,
                 "--duration", f"{d:.3f}", "--seed", str(a.seed + i), "--output", work,
                 "--skip_video_composite"], cwd=MMAUDIO)
            flacs.append(os.path.join(work, f"c{i:03d}.flac"))
            t += d
            i += 1
        lst = os.path.join(work, "list.txt")
        with open(lst, "w") as fh:
            fh.writelines(f"file '{f}'\n" for f in flacs)
        foley = os.path.join(work, "foley.wav")
        run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, foley])
        if a.voice:
            mix = os.path.join(work, "mix.wav")
            run([FFMPEG, "-y", "-loglevel", "error", "-i", a.voice, "-i", foley, "-filter_complex",
                 f"[1:a]volume={a.foley_db}dB[f];[0:a][f]amix=inputs=2:duration=first:normalize=0[m]",
                 "-map", "[m]", mix])
            foley = mix
        run([FFMPEG, "-y", "-loglevel", "error", "-i", a.video, "-i", foley, "-map", "0:v", "-map", "1:a",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out])
        print("DONE", a.out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
