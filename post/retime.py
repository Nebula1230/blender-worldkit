"""Exact frame-rate changes and a synthetic shutter (motion blur) for frame sequences.

    import retime
    retime.plan(n_in=60, mult=2, shutter=180)                  # RIFE count, sub-steps, weights: no work done
    retime.retime(paths, "out/", mult=2, shutter=180)          # 15 fps -> 30 fps, 180-degree shutter
    retime.retime(paths, "out/", mult=1, shutter=[180, 90, ...])  # same rate, motion blur only, angle per frame

Why this module exists (measured on the pyramid reel, 2026-12-05):
- rife-ncnn-vulkan maps `-n n` as output i -> input time i * N / n (checked on a moving square). Only n = M * N puts
  every output on an exact 1/M step; `-n 2N-1` (the old reelpost call) drifted the in-betweens off their half steps,
  and an arbitrary count (16 -> 30 fps in the realism pass) gave an uneven cadence. The last M - 1 outputs hold the
  last frame: they are dropped unless the caller asks for them (n_out).
- Cycles motion blur re-evaluates the whole scene at the shutter's open and close times (about 37 % of a crowd
  frame on the GPU machine). A render made without it gets its blur here, after any AI pass, from RIFE sub-frames:
  the open shutter is sampled every 1/q of an output frame and averaged with trapezoid weights (a box filter).

shutter: degrees of one OUTPUT frame interval (180 = film look, 0 = sharp). A list gives one angle per output frame
(camera.limit_motion_blur's curve): each frame takes the nearest level of LEVELS, so a fast move near the ground
blurs less without the shutter pumping frame to frame.

Pure standard library + ffmpeg + rife-ncnn-vulkan (WORLDKIT_TOOLS/rife, <repo>/tools/rife).
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SUBSTEPS = 8                       # sub-frames per output frame when a shutter is wanted (1/8 frame apart)
LEVELS = (0, 90, 180, 270)         # shutter angles a frame can take (an even number of sub-steps: centred windows)


def _find_tool(*rel):
    for r in (os.environ.get("WORLDKIT_TOOLS"), os.path.join(REPO, "tools"), HERE):
        if r and os.path.exists(os.path.join(r, *rel)):
            return os.path.join(r, *rel)
    return None


FFMPEG = os.environ.get("WORLDKIT_FFMPEG") or _find_tool("ffmpeg", "ffmpeg") or shutil.which("ffmpeg") or "ffmpeg"
RIFE = _find_tool("rife", "rife-ncnn-vulkan")
RIFE_MODEL = _find_tool("rife", "rife-v4.6")


def level_of(angle, q=SUBSTEPS):
    """The nearest usable level (degrees) and its half window in sub-steps."""
    usable = [lv for lv in LEVELS if (lv / 360.0 * q) % 2 == 0 or lv == 0]
    lv = min(usable, key=lambda x: (abs(x - float(angle or 0)), x))
    return lv, int(round(lv / 360.0 * q)) // 2


def weights(half):
    """Trapezoid weights over 2 * half + 1 sub-frames (ends at half weight: a box filter over the open shutter)."""
    return [1] if half == 0 else [1] + [2] * (2 * half - 1) + [1]


def plan(n_in, mult=1, shutter=0, n_out=None, q=SUBSTEPS):
    """What retime() will do: {mult, q, M, rife_n, n_out, levels: {angle: half}, per_frame: [angle]}.

    n_in input frames on a uniform grid; output frame j is input time j / mult. n_out defaults to the frames inside
    the input span, (n_in - 1) * mult + 1; at most n_in * mult (the extra ones hold the last frame)."""
    mult = max(1, int(mult))
    full = (n_in - 1) * mult + 1 if n_in else 0
    n_out = full if n_out is None else max(0, min(int(n_out), n_in * mult))
    angles = list(shutter) if isinstance(shutter, (list, tuple)) else [shutter or 0] * n_out
    if len(angles) < n_out:
        angles += [angles[-1] if angles else 0] * (n_out - len(angles))
    per_frame = [level_of(a, q)[0] for a in angles[:n_out]]
    levels = {lv: level_of(lv, q)[1] for lv in sorted(set(per_frame))}
    sub = q if any(levels.values()) else 1
    M = mult * sub
    return {"mult": mult, "q": sub, "M": M, "rife_n": M * n_in if M > 1 else 0, "n_out": n_out,
            "levels": levels, "per_frame": per_frame, "pad": max(levels.values(), default=0)}


def _link(src, dst):
    """Hard link (rife-ncnn-vulkan 20221029 segfaults on symlinked inputs), else copy."""
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed ({r.returncode}): {r.stderr[-800:]}")


def select_expr(half, pad, q):
    """ffmpeg select: after tpad(start=pad) and tmix over 2*half+1 frames, the frame centred on sub-frame j*q."""
    off = half + pad
    return f"gte(n\\,{off})*not(mod(n-{off}\\,{q}))"


def retime_loop(paths, out_dir, mult=1, shutter=0, work=None, q=SUBSTEPS, log=None, rife=None, pad=2):
    """retime() for a seamless loop: the sequence is padded with its own tail before it and its head after it, so the
    in-betweens after the last frame come from the first one and the shutter around the seam sees the real
    neighbours (not repeated edge frames). Returns len(paths) * mult outputs: one full lap, no frame twice."""
    n = len(paths)
    k = min(pad, n)
    ext = paths[-k:] + list(paths) + paths[:k]
    full = n * mult
    if isinstance(shutter, (list, tuple)):
        sh = list(shutter) + [shutter[-1]] * max(0, full - len(shutter))
        shutter = sh[-k * mult:] + sh[:full] + sh[:k * mult]
    work = work or os.path.join(os.path.dirname(os.path.abspath(out_dir)), "_retime_loop")
    tmp = os.path.join(work, "ext")
    got = retime(ext, tmp, mult, shutter, n_out=(len(ext) - 1) * mult + 1, work=os.path.join(work, "w"), q=q,
                 log=log, rife=rife)
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    outs = []
    for j in range(full):
        src = got[min(len(got) - 1, k * mult + j)]
        dst = os.path.join(out_dir, f"{j + 1:08d}.png")
        os.replace(src, dst)
        outs.append(dst)
    shutil.rmtree(work, ignore_errors=True)
    return outs


def retime(paths, out_dir, mult=1, shutter=0, n_out=None, work=None, q=SUBSTEPS, log=None, rife=None):
    """paths (uniform grid) -> out_dir/00000001.png ... at mult x the rate, with the shutter. Returns the paths.

    rife=(binary, model) overrides the found tools ((None, None) = none). Without RIFE: in-betweens repeat the
    nearest earlier frame and the shutter is skipped (logged)."""
    say = log or (lambda m: print(m, file=sys.stderr))
    rife_bin, rife_model = rife if rife is not None else (RIFE, RIFE_MODEL)
    p = plan(len(paths), mult, shutter, n_out, q)
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    outs = [os.path.join(out_dir, f"{j + 1:08d}.png") for j in range(p["n_out"])]
    if not paths or not p["n_out"]:
        return []
    if p["M"] == 1:                                               # same rate, no shutter: links only
        for j, o in enumerate(outs):
            _link(paths[min(j, len(paths) - 1)], o)
        return outs
    if not (rife_bin and rife_model) or len(paths) < 2:
        say("retime: rife-ncnn-vulkan not found (tools/rife): in-betweens repeat frames, no shutter")
        for j, o in enumerate(outs):
            _link(paths[min(len(paths) - 1, j // p["mult"])], o)
        return outs
    work = work or os.path.join(os.path.dirname(os.path.abspath(out_dir)), "_retime")
    shutil.rmtree(work, ignore_errors=True)
    src, sub = os.path.join(work, "in"), os.path.join(work, "sub")
    os.makedirs(src)
    os.makedirs(sub)
    for i, pth in enumerate(paths):
        _link(pth, os.path.join(src, f"{i + 1:08d}.png"))
    t0 = time.time()
    _run([rife_bin, "-i", src, "-o", sub, "-m", rife_model, "-n", str(p["rife_n"]), "-f", "%08d.png"])
    say(f"retime: RIFE {len(paths)} -> {p['rife_n']} sub-frames (x{p['M']}) in {time.time() - t0:.0f}s")
    q_, pad = p["q"], p["pad"]
    if not any(p["levels"].values()):                             # rate change only: every q_-th sub-frame
        for j, o in enumerate(outs):
            _link(os.path.join(sub, f"{j * q_ + 1:08d}.png"), o)
    else:

        for lv, half in p["levels"].items():
            ldir = os.path.join(work, f"lv{lv}")
            os.makedirs(ldir)
            vf = f"tpad=start={pad}:start_mode=clone:stop={pad}:stop_mode=clone,format=gbrp16le"
            if half:
                vf += f",tmix=frames={2 * half + 1}:weights='{' '.join(map(str, weights(half)))}'"
            vf += f",select='{select_expr(half, pad, q_)}',format=rgb24"
            _run([FFMPEG, "-v", "error", "-y", "-start_number", "1", "-i", os.path.join(sub, "%08d.png"),
                  "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(p["n_out"]),
                  os.path.join(ldir, "%08d.png")])
        for j, o in enumerate(outs):
            lv = p["per_frame"][j]
            os.replace(os.path.join(work, f"lv{lv}", f"{j + 1:08d}.png"), o)
        used = {lv: p["per_frame"].count(lv) for lv in p["levels"]}
        say(f"retime: shutter levels {used} (degrees: frames)")
    shutil.rmtree(work, ignore_errors=True)
    return outs


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frames", help="folder of PNG frames on a uniform grid (sorted by name)")
    ap.add_argument("out")
    ap.add_argument("--mult", type=int, default=1, help="output frames per input frame (2 = 15 -> 30 fps)")
    ap.add_argument("--shutter", type=float, default=180, help="degrees of an output frame (0 = sharp)")
    ap.add_argument("--plan", action="store_true", help="print the plan only")
    a = ap.parse_args()
    names = sorted(f for f in os.listdir(a.frames) if f.lower().endswith(".png"))
    if a.plan:
        print(plan(len(names), a.mult, a.shutter))
        return
    out = retime([os.path.join(a.frames, n) for n in names], a.out, a.mult, a.shutter)
    print(f"{len(out)} frames -> {a.out}")


if __name__ == "__main__":
    main()
