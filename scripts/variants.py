#!/usr/bin/env python3
"""Where a frame's GPU time goes: the same frames rendered once per render-time variant, alone on the card, timed
(2026-12-07: a 70 s loop measured 32 s per final frame, 18 h of GPU, and nothing said why).

    python3 scripts/variants.py OUT --frames 839,840 --variants no_volumes,fast [--blender BL]

OUT is a built shot (OUT/scene.blend, render_scene.sh step 1). Each variant (worldkit/render.py variant: names
joined by "+", "base" is always measured first) renders the frames into OUT/variants/<variant>/ so the looks can be
compared too; OUT/VARIANTS.md and OUT/variants.json give the seconds per frame and the share of the base each one
saves. The first base frame is rendered twice and the first time dropped (kernels and caches warm up).
On a GPU machine: job.py --probe with WORLDKIT_PROBE_VARIANTS=no_volumes,fast,... (cloud.py launch --probe --env).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ("base", "no_volumes", "fast", "few_bounces", "no_denoise")
TIME_RE = re.compile(r"^\s*Time: (?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", re.M)


def parse_variants(text):
    """["base", ...the asked ones in order, without repeats]; ValueError on an unknown name."""
    out = ["base"]
    for spec in [x.strip() for x in (text or "").split(",") if x.strip()]:
        for part in spec.split("+"):
            if part not in VARIANTS:
                raise ValueError(f"unknown variant {part!r} in {spec!r}: {', '.join(VARIANTS)}")
        if spec not in out:
            out.append(spec)
    return out


def render_seconds(log):
    """Blender's own render time of the last frame in its log ("Time: MM:SS.ss"), or None."""
    m = list(TIME_RE.finditer(log or ""))
    if not m:
        return None
    h, mi, se = m[-1].groups()
    return int(h or 0) * 3600 + int(mi) * 60 + float(se)


def command(blender, out, var, frame):
    return [blender, "-b", "-y", os.path.join(out, "scene.blend"),
            "-o", os.path.join(out, "variants", var, "f_####"),
            "--python", os.path.join(REPO, "worldkit", "render.py"), "-s", str(frame), "-e", str(frame), "-a",
            "--", "device"]


def run_one(blender, out, var, frame, env=None):
    """(seconds or None, log tail) of one frame under one variant."""
    e = dict(os.environ if env is None else env, WORLDKIT_RENDER_VARIANT=var)
    t = time.time()
    r = subprocess.run(command(blender, out, var, frame), env=e, capture_output=True, text=True)
    log = (r.stdout or "") + (r.stderr or "")
    sec = render_seconds(log) if r.returncode == 0 else None
    if sec is None and r.returncode == 0:
        sec = time.time() - t                              # no Time line: the wall clock (scene load included)
    return sec, log[-1500:]


def measure(blender, out, variants, frames, run=run_one):
    """{variant: {frame: seconds or None}}; the first base frame warms up and is measured again."""
    res = {}
    run(blender, out, "base", frames[0])                     # warm-up, dropped
    for v in variants:
        res[v] = {}
        for f in frames:
            sec, tail = run(blender, out, v, f)
            res[v][f] = sec
            print(f"[variants] {v:<24} frame {f}: " + (f"{sec:.1f} s" if sec is not None else "FAILED\n" + tail),
                  flush=True)
    return res


LOOK_TOLERANCE = 0.15     # a variant whose mean brightness moves more than this from the base changed the picture


def brightness(out, var, frames):
    """Mean luma (0-255) of a variant's frames, or None (no numpy here, or no image): a cheap check that a variant
    measured the same picture (2026-12-07: a broken no_volumes timed black rooms and looked 72 % faster)."""
    try:
        sys.path.insert(0, os.path.join(REPO, "post"))
        import stillcheck
        vals = []
        for f in frames:
            p = os.path.join(out, "variants", var, f"f_{f:04d}.png")
            if os.path.isfile(p):
                vals.append(float(stillcheck.luma(stillcheck.load(p).astype("float32")).mean()))
        return statistics.mean(vals) if vals else None
    except Exception:                                      # noqa: BLE001 (numpy missing, unreadable image)
        return None


def summary(res, frames, looks=None):
    base = [s for s in res.get("base", {}).values() if s is not None]
    b = statistics.mean(base) if base else None
    lines = ["# Where a frame's GPU time goes", "",
             f"Frames {', '.join(map(str, frames))}, one render at a time on the card; seconds are Blender's own "
             "render time (scene sync, BVH, path tracing, denoise). Images: variants/<variant>/.", "",
             "| Variant | s / frame | vs base | saves | brightness vs base |", "|---|---|---|---|---|"]
    looks = looks or {}
    lb = looks.get("base")
    rows = {}
    for v, per in res.items():
        got = [s for s in per.values() if s is not None]
        m = statistics.mean(got) if got else None
        rows[v] = m
        lv = looks.get(v)
        look = "-" if lv is None or not lb else f"{(lv / lb - 1) * 100:+.0f} %" + (
            " **changed the picture: compare variants/" + v + "/**" if abs(lv / lb - 1) > LOOK_TOLERANCE else "")
        if m is None:
            lines.append(f"| {v} | failed | - | - | {look} |")
        else:
            ratio = f"{m / b:.2f}x" if b else "-"
            saves = f"{(1 - m / b) * 100:.0f} %" if b else "-"
            lines.append(f"| {v} | {m:.1f} | {ratio} | {saves} | {look} |")
    return "\n".join(lines) + "\n", rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--frames", required=True, help="comma-separated frame numbers")
    ap.add_argument("--variants", default="no_volumes,fast,few_bounces")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    a = ap.parse_args(argv)
    variants = parse_variants(a.variants)
    frames = [int(x) for x in a.frames.split(",") if x.strip()]
    if not os.path.isfile(os.path.join(a.out, "scene.blend")):
        sys.exit(f"no {a.out}/scene.blend: build the shot first (render_scene.sh --build-only)")
    res = measure(a.blender, a.out, variants, frames)
    text, rows = summary(res, frames, {v: brightness(a.out, v, frames) for v in variants})
    with open(os.path.join(a.out, "VARIANTS.md"), "w") as fh:
        fh.write(text)
    with open(os.path.join(a.out, "variants.json"), "w") as fh:
        json.dump({"frames": frames, "seconds": {v: {str(f): s for f, s in per.items()} for v, per in res.items()},
                   "mean": rows}, fh, indent=1)
    print(text)
    return 0 if all(m is not None for m in rows.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
