#!/usr/bin/env python3
"""Turn a cheap CPU render into a finished reel clip.

    python3 post/reelpost.py FRAMES_DIR OUT.mp4 [--step 2] [--fps 24] [--audio a.wav]
        [--size 1080x1920] [--grain 6] [--vignette 0.35] [--ca 1] [--no-rife]

1. RIFE v4.6 (ncnn-vulkan, runs on the Intel iGPU) restores the frames skipped by
   finish.render_preset(frame_step=2): N rendered frames -> 2N-1 frames.
2. ffmpeg: Lanczos upscale + light unsharp (Real-ESRGAN was tested: 3.7 min/frame for x4plus,
   and the fast anime model smears textures — not worth it on this machine).
3. Film finish: subtle S-curve grade, vignette, 1 px chromatic aberration, temporal grain.
4. H.264 CRF 17, yuv420p, +faststart (Instagram/TikTok/Shorts friendly).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.environ.get("WORLDKIT_TOOLS", os.path.join(REPO, "tools"))
FFMPEG = os.environ.get("WORLDKIT_FFMPEG", os.path.join(TOOLS, "ffmpeg", "ffmpeg"))
RIFE = os.path.join(TOOLS, "rife", "rife-ncnn-vulkan")
RIFE_MODEL = os.path.join(TOOLS, "rife", "rife-v4.6")


def run(cmd):
    print("+", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    subprocess.run(cmd, check=True)


def frames_in(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".exr")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--step", type=int, default=2, help="frame step used when rendering")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--audio")
    ap.add_argument("--grain", type=float, default=6, help="0 = off; 4-8 subtle")
    ap.add_argument("--vignette", type=float, default=0.35, help="0 = off; radians of falloff angle factor")
    ap.add_argument("--ca", type=int, default=1, help="chromatic aberration shift in px (0 = off)")
    ap.add_argument("--contrast", type=float, default=1.04)
    ap.add_argument("--saturation", type=float, default=1.06)
    ap.add_argument("--no-rife", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the interpolated frames")
    a = ap.parse_args()

    src = frames_in(a.frames)
    if not src:
        sys.exit(f"no frames in {a.frames}")
    t0 = time.time()
    work = tempfile.mkdtemp(prefix="reelpost_", dir=os.path.dirname(os.path.abspath(a.out)))
    try:
        seq = os.path.join(work, "in")
        os.makedirs(seq)
        for i, f in enumerate(src):  # RIFE wants a clean, contiguous sequence
            # rife-ncnn-vulkan 20221029 segfaults on symlinked inputs: hard link, else copy
            s, d = os.path.join(a.frames, f), os.path.join(seq, f"{i:08d}.png")
            try:
                os.link(s, d)
            except OSError:
                shutil.copyfile(s, d)
        frames_dir, fps = seq, a.fps
        if a.step > 1 and not a.no_rife:
            if a.step != 2:
                sys.exit("RIFE path supports --step 2 (render every second frame)")
            interp = os.path.join(work, "rife")
            os.makedirs(interp)
            n_out = 2 * len(src) - 1
            run([RIFE, "-i", seq, "-o", interp, "-m", RIFE_MODEL, "-n", str(n_out), "-f", "%08d.png"])
            frames_dir = interp
            print(f"RIFE {len(src)} -> {n_out} frames in {time.time() - t0:.0f}s")
        elif a.step > 1:
            fps = a.fps / a.step

        w, h = a.size.split("x")
        vf = [f"scale={w}:{h}:flags=lanczos", "unsharp=5:5:0.5:5:5:0.0",
              f"eq=contrast={a.contrast}:saturation={a.saturation}",
              "curves=all='0/0.02 0.25/0.23 0.75/0.78 1/0.98'"]
        if a.ca:
            vf.append(f"rgbashift=rh=-{a.ca}:bh={a.ca}")
        if a.vignette:
            vf.append(f"vignette=angle={a.vignette}")
        if a.grain:
            vf.append(f"noise=c0s={a.grain}:c0f=t+u")
        vf.append("format=yuv420p")
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", os.path.join(frames_dir, "%08d.png")]
        if a.audio:
            cmd += ["-i", a.audio, "-shortest", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-vf", ",".join(vf), "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                "-r", str(a.fps), "-movflags", "+faststart", a.out]
        run(cmd)
        print(f"DONE {a.out} in {time.time() - t0:.0f}s")
    finally:
        if a.keep:
            print("kept", work)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
