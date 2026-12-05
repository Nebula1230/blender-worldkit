#!/usr/bin/env python3
"""Rendered frames -> finished reel clips with one consistent, cinematic look.

Shots live in ROOT/<shot_id>/f_####.png (or ROOT/<shot_id>/frames/f_####.png, the job.py layout).
Pure stdlib + ffmpeg (numpy is not needed), so it runs on the laptop and on the GPU box alike.

    reelpost.py measure ROOT [--json grade.json] [--ref A | --target median] [--match ev=0.8,temp=0.5,...]
                             [--shots A,B,..] [--keyed F] [--samples 16] [--continuity reel.json|section.json|'{..}']
        Measure every shot (exposure, white balance, contrast, saturation) and solve per-shot corrections that
        pull them toward the reference shot / the median of all shots. Writes grade.json; re-running keeps the
        hand-edited parts ("user" offsets, "lock", "keyed", the "look" and "finish" blocks).
        --continuity (the reel spec's "continuity" section): class-aware matching with worldkit/continuity.py.
        Within each sequence, every shot gets channel gains + a small saturation (baked into its LUT, before
        the match) that bring its ground / monument classes (weights) to the sequence's reference shot, and shares
        the reference's match, so the whole sequence keeps one look; sequences (time jumps) keep their own.
        {"reference": "A", "classes": {"ground": 1.0, "monument": 0.7}, "max_gain_stops": 0.5, "max_sat": 0.15,
         "sequences": [["A", "B"], ["F"]], "fallback": null | {"bottom": 1.0}, "samples": 4, "step": 2}
        Without the section, matching is exactly as before.
    reelpost.py contact ROOT OUTDIR [--json grade.json] [--per-shot 4]
        Before/after check: OUTDIR/<shot>.png (frames across the shot, before on top, after below, with numbers),
        OUTDIR/all.png (one before/after pair per shot), OUTDIR/contact.md + contact.json (numbers).
    reelpost.py render ROOT OUTDIR [--json grade.json] [--as mp4|png] [--step 1|2] [--fps 30] [--size WxH]
        Every shot -> OUTDIR/<shot>.mp4 (or OUTDIR/<shot>/f_####.png, same frame numbers) with match + grade + finish.
    reelpost.py lut OUT.cube [--json grade.json] [--shot A] [--size 33]
        Write the documentary look LUT alone, or one shot's baked match+look LUT (for Resolve, Blender, etc.).
    reelpost.py FRAMES_DIR OUT.mp4 [--step 2] [--fps 24] [--audio a.wav] [--grade grade.json --shot A] ...
        One folder -> one finished clip (the original interface: RIFE, upscale, look, finish, H.264).

Pipeline per frame, all in 16-bit RGB until the final conversion:
  RIFE in-betweens (--step 2) -> Lanczos resize -> per-shot 3D LUT (= shot match: white balance, exposure, contrast,
  saturation; then the procedural documentary look: filmic toe/shoulder, warm highlights, cool shadows, restrained
  saturation, mixed at look.strength) [-> per-frame residual gains for keyed shots] -> halation + bloom on highlights
  -> radial chromatic aberration (red plane magnified) -> BT.709 YUV -> vignette -> temporal luma grain -> H.264/PNG.
Every correction is constant per shot (or follows smooth keys), so nothing flickers.
"""
import argparse
import bisect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_tool(*rel):
    """Look in $WORLDKIT_TOOLS, <repo>/tools and next to this script (the engine and the reel copies stay identical)."""
    for r in (os.environ.get("WORLDKIT_TOOLS"), os.path.join(os.path.dirname(HERE), "tools"), HERE):
        if r and os.path.exists(os.path.join(r, *rel)):
            return os.path.join(r, *rel)
    return None


FFMPEG = os.environ.get("WORLDKIT_FFMPEG") or _find_tool("ffmpeg", "ffmpeg") or shutil.which("ffmpeg") or "ffmpeg"
RIFE = _find_tool("rife", "rife-ncnn-vulkan")
RIFE_MODEL = _find_tool("rife", "rife-v4.6")
FONT = "DejaVu Sans Mono"

DEFAULTS = {
    # how far each measured attribute is pulled toward the target (0 = keep the shot, 1 = match exactly).
    # White balance only half way: golden hour should stay warmer than noon; tint (green/magenta) is never intended.
    "match": {"ev": 0.8, "temp": 0.5, "tint": 0.8, "contrast": 0.5, "sat": 0.5},
    # limits of the automatic correction (EV, log2 R/B, log2 G/RB, ratio, ratio)
    "limits": {"ev": 1.5, "temp": 0.6, "tint": 0.4, "contrast": [0.8, 1.25], "sat": [0.75, 1.3]},
    # documentary look (procedural LUT); "file": an external .cube to use instead
    "look": {"strength": 0.85, "contrast": 1.25, "black": 0.012, "white": 0.985, "shoulder": 1.2,
             "warm": 1.0, "cool": 1.0, "sat": 0.92, "highlight_desat": 0.35, "film": 0.5, "file": None},
    # lens finish; sizes are fractions of the frame height, ca in px at the frame corner (at the output size)
    "finish": {"halation": 0.12, "bloom": 0.06, "threshold": 0.72, "halation_size": 0.006, "bloom_size": 0.03,
               "ca": 0.8, "vignette": 0.3, "grain": 4, "sharpen": None},
}
KEYS = ("ev", "temp", "tint", "contrast", "sat")
NEUTRAL = {"ev": 0.0, "temp": 0.0, "tint": 0.0, "contrast": 1.0, "sat": 1.0}
LOGKEYS = ("contrast", "sat")                # ratios: matched / combined in log space


# ================================================================== colour math (display = sRGB-encoded, lin = linear)
def dec(v):
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def enc(x):
    if x <= 0.0031308:
        return 12.92 * x
    return 1.055 * x ** (1 / 2.4) - 0.055


LR, LG, LB = 0.2126, 0.7152, 0.0722
DEC8 = [dec(i / 255) for i in range(256)]


def lum(r, g, b):
    return LR * r + LG * g + LB * b


def sstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def wb_gains(temp, tint):
    """Linear channel gains that move log2(R/B) by temp and log2(G/sqrt(RB)) by tint, at constant luminance."""
    r, g, b = 2 ** (temp / 2 - tint / 3), 2 ** (2 * tint / 3), 2 ** (-temp / 2 - tint / 3)
    y = lum(r, g, b)
    return r / y, g / y, b / y


class Match:
    """Per-shot correction in linear light: [continuity: channel gains -> saturation] -> white balance -> exposure
    -> contrast (log, around the key) -> saturation. pre: {"gains": [r, g, b], "sat": s} (worldkit.continuity)."""

    def __init__(self, c, key, pre=None):
        gr, gg, gb = wb_gains(c["temp"], c["tint"])
        e = 2 ** c["ev"]
        self.gr, self.gg, self.gb = gr * e, gg * e, gb * e
        self.pivot = max(1e-4, key * e)
        self.c, self.s = c["contrast"], c["sat"]
        pg, ps = (pre or {}).get("gains") or (1.0, 1.0, 1.0), (pre or {}).get("sat", 1.0)
        self.pre = None if all(abs(v - 1.0) < 1e-9 for v in (*pg, ps)) else (tuple(pg), ps)
        self.identity = all(abs(c[k] - NEUTRAL[k]) < 1e-9 for k in KEYS) and self.pre is None

    def __call__(self, r, g, b):
        if self.identity:
            return r, g, b
        if self.pre:
            (pr, pg, pb), ps = self.pre
            r, g, b = r * pr, g * pg, b * pb
            if ps != 1.0:
                y = lum(r, g, b)
                r, g, b = max(y + ps * (r - y), 0.0), max(y + ps * (g - y), 0.0), max(y + ps * (b - y), 0.0)
        r, g, b = r * self.gr, g * self.gg, b * self.gb
        y = lum(r, g, b)
        if y > 1e-7:
            if self.c != 1.0:
                k = (y / self.pivot) ** (self.c - 1)
                r, g, b, y = r * k, g * k, b * k, y * k
            if self.s != 1.0:
                r, g, b = y + self.s * (r - y), y + self.s * (g - y), y + self.s * (b - y)
        return max(r, 0.0), max(g, 0.0), max(b, 0.0)


class Look:
    """Documentary look: linear in -> display out. Filmic curve in log2 exposure around 18 % grey (soft toe with a
    slightly lifted black, tanh shoulder so nothing clips hard), warm highlights / cool shadows, restrained saturation."""

    def __init__(self, p):
        self.p = p
        self.ctr = p["contrast"]
        self.s0 = p["shoulder"]
        self.emax = math.log2(dec(p["white"]) / 0.18)
        self.t0 = -2.5
        self.emin = math.log2(max(dec(p["black"]), 1e-6) / 0.18)
        w, c = p["warm"], p["cool"]
        self.hi = (1 + 0.05 * w, 1 + 0.012 * w, 1 - 0.06 * w)
        self.lo = (1 - 0.03 * c, 1 - 0.004 * c, 1 + 0.05 * c)

    def tone(self, x):
        e = math.log2(max(x, 1e-7) / 0.18) * self.ctr
        if e > self.s0:
            e = self.s0 + (self.emax - self.s0) * math.tanh((e - self.s0) / (self.emax - self.s0))
        elif e < self.t0:
            e = self.t0 - (self.t0 - self.emin) * math.tanh((self.t0 - e) / (self.t0 - self.emin))
        return 0.18 * 2 ** e

    def __call__(self, r, g, b):
        p = self.p
        y = lum(r, g, b)
        ty = self.tone(y)
        k = ty / y if y > 1e-7 else 0.0
        f = p["film"]                                   # per-channel (film-like hue shifts) vs luminance-only
        r, g, b = [(1 - f) * v * k + f * self.tone(v) for v in (r, g, b)]
        y = lum(r, g, b)
        v = enc(min(max(y, 0.0), 1.0))
        wh, ws = sstep(0.5, 1.0, v), 1 - sstep(0.05, 0.45, v)
        gains = [1 + wh * (h - 1) + ws * (s - 1) for h, s in zip(self.hi, self.lo)]
        n = lum(*gains)
        r, g, b = r * gains[0] / n, g * gains[1] / n, b * gains[2] / n
        s = p["sat"] * (1 - p["highlight_desat"] * sstep(0.8, 1.0, v)) * (1 - 0.25 * (1 - sstep(0.0, 0.15, v)))
        y = lum(r, g, b)
        r, g, b = y + s * (r - y), y + s * (g - y), y + s * (b - y)
        return tuple(enc(min(max(c, 0.0), 1.0)) for c in (r, g, b))


class Cube:
    """A .cube 3D LUT (display in -> display out), trilinear lookup."""

    def __init__(self, path):
        n, vals = 0, []
        for line in open(path):
            t = line.split()
            if not t or t[0].startswith("#"):
                continue
            if t[0] == "LUT_3D_SIZE":
                n = int(t[1])
            elif t[0][0] in "-.0123456789":
                vals.append(tuple(float(x) for x in t[:3]))
        if not n or len(vals) != n ** 3:
            sys.exit(f"{path}: not a 3D .cube")
        self.n, self.v = n, vals

    def __call__(self, r, g, b):
        n = self.n - 1
        idx, frac = [], []
        for c in (r, g, b):
            x = min(max(c, 0.0), 1.0) * n
            i = min(int(x), n - 1)
            idx.append(i)
            frac.append(x - i)
        out = [0.0, 0.0, 0.0]
        for dr in (0, 1):
            for dg in (0, 1):
                for db in (0, 1):
                    w = ((frac[0] if dr else 1 - frac[0]) * (frac[1] if dg else 1 - frac[1]) *
                         (frac[2] if db else 1 - frac[2]))
                    if w:
                        v = self.v[(idx[0] + dr) + (idx[1] + dg) * self.n + (idx[2] + db) * self.n * self.n]
                        out = [o + w * c for o, c in zip(out, v)]
        return tuple(out)


def make_lut(path, match=None, look=None, strength=1.0, size=33, title="reelpost"):
    """Bake display -> [match] -> [look at strength] -> display into a .cube (R fastest, the .cube convention)."""
    grid = [dec(i / (size - 1)) for i in range(size)]
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    for b in grid:
        for g in grid:
            for r in grid:
                m = match(r, g, b) if match else (r, g, b)
                md = [enc(min(c, 1.0)) for c in m]
                if look is not None and strength > 0:
                    lk = look(*md) if isinstance(look, Cube) else look(*m)
                    md = [a + strength * (x - a) for a, x in zip(md, lk)]
                lines.append("%.6f %.6f %.6f" % tuple(min(max(c, 0.0), 1.0) for c in md))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ================================================================== frames, shots, ffmpeg helpers
def frames_in(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".exr", ".tif", ".tiff")))


def frame_no(name, default):
    m = re.search(r"(\d+)\D*$", os.path.splitext(name)[0])
    return int(m.group(1)) if m else default


def pick_frames(shot_dir, source=None):
    """The frames folder of a shot: ROOT/<id>/realism/frames (the AI realism pass, post/realism.py) when it is
    complete (as many frames as the render), else ROOT/<id>/frames, else ROOT/<id>. source (or
    WORLDKIT_FRAMES_SOURCE): auto (default) | render (never the AI frames) | realism (the AI frames even partial)."""
    source = source or os.environ.get("WORLDKIT_FRAMES_SOURCE", "auto")
    fr = os.path.join(shot_dir, "frames") if os.path.isdir(os.path.join(shot_dir, "frames")) else shot_dir
    real = os.path.join(shot_dir, "realism", "frames")
    if source != "render" and os.path.isdir(real):
        n_real, n_fr = len(frames_in(real)), len(frames_in(fr))
        if n_real and (source == "realism" or n_real >= n_fr):
            return real
        if n_real:
            print(f"  {os.path.basename(shot_dir)}: realism frames incomplete ({n_real}/{n_fr}): using the render")
    return fr


def find_shots(root, only=None):
    """[(shot_id, frames_dir)] for ROOT/<id>/f_*.png or ROOT/<id>/frames/f_*.png (ROOT/<id>/realism/frames when the
    AI realism pass is complete: pick_frames); --shots gives order and subset."""
    found = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        fr = pick_frames(p)
        if frames_in(fr):
            found[d] = fr
    real = sorted(d for d, f in found.items() if os.path.basename(os.path.dirname(f)) == "realism")
    if real:
        print(f"  AI realism frames for {', '.join(real)} (WORLDKIT_FRAMES_SOURCE=render to use the renders)")
    ids = [s for s in only.split(",") if s] if only else list(found)
    missing = [s for s in ids if s not in found]
    if missing:
        sys.exit(f"no frames for shot(s) {missing} under {root} (found {sorted(found)})")
    return [(s, found[s]) for s in ids]


def run(cmd, quiet=False):
    if not quiet:
        print("+", " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd[:8])),
              "..." if len(cmd) > 8 else "")
    subprocess.run(cmd, check=True)


def probe_size(path):
    out = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Video: .*?, (\d{2,5})x(\d{2,5})", out)
    if not m:
        sys.exit(f"cannot read size of {path}")
    return int(m.group(1)), int(m.group(2))


def read_small(path, w=64, h=114):
    """Frame -> three linear float arrays at w x h (area-averaged), for measuring."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area,format=rgb24",
                          "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return (array("f", [DEC8[v] for v in raw[0::3]]), array("f", [DEC8[v] for v in raw[1::3]]),
            array("f", [DEC8[v] for v in raw[2::3]]))


def sample(names, n):
    if len(names) <= n:
        return list(names)
    if n <= 1:
        return [names[len(names) // 2]]
    return [names[round(i * (len(names) - 1) / (n - 1))] for i in range(n)]


# ================================================================== measuring
def stats(pix, masks=None):
    """pix: list of (R, G, B) linear arrays -> exposure / WB / contrast / saturation of the whole set.
    ev: log2 of the geometric-mean luminance vs 18 % grey; contrast: std of log2 luminance (stops);
    temp = log2(R/B), tint = log2(G/sqrt(RB)) of the near-neutral pixels (grey-world if < 2 % are neutral);
    sat: mean (max-min)/max of the lit pixels.
    masks: the white-balance pixel selection of an earlier call (bit 1 neutral, bit 2 grey-world), so a corrected
    set is judged on the same pixels (otherwise warming a frame swaps sand out of and sky into the neutral set)."""
    n = sl = sl2 = 0.0
    nr = ng = nb = nn = 0.0
    ar = ag = ab = 0.0
    ssum = scnt = 0
    ys = []
    new_masks = []
    for fi, (R, G, B) in enumerate(pix):
        mk = masks[fi] if masks else bytearray(len(R))
        for i, (r, g, b) in enumerate(zip(R, G, B)):
            y = LR * r + LG * g + LB * b
            l2 = math.log2(y if y > 0.001 else 0.001)
            sl += l2
            sl2 += l2 * l2
            n += 1
            ys.append(y)
            mx = r if r > g else g
            if b > mx:
                mx = b
            mn = r if r < g else g
            if b < mn:
                mn = b
            if mx > 0.01:
                ssum += (mx - mn) / mx
                scnt += 1
            if not masks:
                if 0.01 < mx < 0.95:
                    mk[i] = 2 | (1 if (mx - mn) / mx < 0.3 and y > 0.03 else 0)
            m = mk[i]
            if m & 2:
                ar += r
                ag += g
                ab += b
                if m & 1:
                    nr += r
                    ng += g
                    nb += b
                    nn += 1
        new_masks.append(mk)
    mean = sl / n
    ys.sort()
    frac = nn / n
    if frac >= 0.02:
        wr, wg, wb, src = nr, ng, nb, "neutral"
    else:
        wr, wg, wb, src = ar, ag, ab, "greyworld"
    wr, wg, wb = max(wr, 1e-9), max(wg, 1e-9), max(wb, 1e-9)

    def q(p):
        return enc(min(1.0, ys[min(len(ys) - 1, int(p * len(ys)))]))
    out = {"ev": mean - math.log2(0.18), "key": 2 ** mean,
           "contrast": math.sqrt(max(sl2 / n - mean * mean, 1e-9)),
           "temp": math.log2(wr / wb), "tint": math.log2(wg / math.sqrt(wr * wb)),
           "sat": ssum / max(scnt, 1), "p05": q(0.05), "p50": q(0.5), "p95": q(0.95),
           "neutral": round(frac, 3), "wb_from": src}
    return out if masks else (out, new_masks)


def apply_match(pix, m):
    out = []
    for R, G, B in pix:
        r2, g2, b2 = array("f"), array("f"), array("f")
        for r, g, b in zip(R, G, B):
            x = m(r, g, b)
            r2.append(x[0])
            g2.append(x[1])
            b2.append(x[2])
        out.append((r2, g2, b2))
    return out


def desired(meas, target, strength):
    d = {}
    for k in KEYS:
        m, t, s = meas[k], target[k], strength[k]
        d[k] = 2 ** (math.log2(m) + s * (math.log2(t) - math.log2(m))) if k in LOGKEYS else m + s * (t - m)
    return d


def clampc(c, lim):
    o = dict(c)
    for k in ("ev", "temp", "tint"):
        o[k] = max(-lim[k], min(lim[k], o[k]))
    for k in LOGKEYS:
        o[k] = max(lim[k][0], min(lim[k][1], o[k]))
    return o


def solve(pix, meas, masks, want, lim, iters=3):
    """Correction that brings the measured set to `want` (iterated: the attributes interact)."""
    c = {"ev": want["ev"] - meas["ev"], "temp": want["temp"] - meas["temp"], "tint": want["tint"] - meas["tint"],
         "contrast": want["contrast"] / meas["contrast"], "sat": want["sat"] / meas["sat"]}
    c = clampc(c, lim)
    for _ in range(iters):
        after = stats(apply_match(pix, Match(c, meas["key"])), masks)
        for k in ("ev", "temp", "tint"):
            c[k] += want[k] - after[k]
        for k in LOGKEYS:
            c[k] *= want[k] / after[k]
        c = clampc(c, lim)
    after = stats(apply_match(pix, Match(c, meas["key"])), masks)
    return {k: round(v, 4) for k, v in c.items()}, after


def combine(auto, user):
    """auto correction + the user's offsets (additive for ev/temp/tint, multiplicative for contrast/sat)."""
    user = user or {}
    return {k: (auto.get(k, NEUTRAL[k]) * user.get(k, 1.0)) if k in LOGKEYS else
            (auto.get(k, 0.0) + user.get(k, 0.0)) for k in KEYS}


def short(m):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def parse_kv(s, base):
    out = dict(base)
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def load_grade(path):
    g = json.load(open(path)) if path and os.path.exists(path) else {}
    for blk in ("match", "limits", "look", "finish"):
        g[blk] = {**DEFAULTS[blk], **g.get(blk, {})}
    g.setdefault("shots", {})
    return g


def cmd_measure(a):
    g = load_grade(a.json)
    if a.match:
        g["match"] = parse_kv(a.match, g["match"])
    shots = find_shots(a.root, a.shots)
    keyed = set((a.keyed or "").split(",")) - {""}
    data = {}
    for sid, d in shots:
        names = frames_in(d)
        pick = sample(names, a.samples)
        frames = [(n, read_small(os.path.join(d, n))) for n in pick]
        meas, masks = stats([p for _, p in frames])
        per = [(frame_no(n, i), *stats([p])) for i, (n, p) in enumerate(frames)]
        meas["ev_range"] = round(max(s["ev"] for _, s, _ in per) - min(s["ev"] for _, s, _ in per), 3)
        meas["temp_range"] = round(max(s["temp"] for _, s, _ in per) - min(s["temp"] for _, s, _ in per), 3)
        data[sid] = (frames, meas, masks, per, len(names))
        print(f"measured {sid}: {len(pick)}/{len(names)} frames  ev {meas['ev']:+.2f}  temp {meas['temp']:+.3f}  "
              f"tint {meas['tint']:+.3f}  contrast {meas['contrast']:.2f}  sat {meas['sat']:.3f}")
    # target: a reference shot, or the median of the (unlocked) shots, optionally with some values overridden
    tmode = a.target or (f"ref:{a.ref}" if a.ref else g.get("target", {}).get("mode", "median"))
    if tmode.startswith("ref:"):
        ref = tmode[4:]
        if ref not in data:
            sys.exit(f"reference shot {ref} not measured")
        target = {k: data[ref][1][k] for k in KEYS}
    else:
        pool = [v[1] for sid, v in data.items() if not g["shots"].get(sid, {}).get("lock")] or \
               [v[1] for v in data.values()]
        target = {}
        for k in KEYS:
            vals = sorted(m[k] for m in pool)
            mid = len(vals) // 2
            target[k] = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
        target = parse_kv(tmode.partition(":")[2] if tmode.startswith("median:") else "", target)
    g["target"] = {"mode": tmode, **{k: round(v, 4) for k, v in target.items()}}
    lim = g["limits"]
    for sid, (frames, meas, masks, per, count) in data.items():
        old = g["shots"].get(sid, {})
        pix = [p for _, p in frames]
        if old.get("lock"):
            auto, after = dict(NEUTRAL), meas
        else:
            auto, after = solve(pix, meas, masks, desired(meas, target, g["match"]), lim)
        ent = {"frames": count, "measured": short(meas), "auto": auto,
               "user": old.get("user", dict(NEUTRAL)), "lock": old.get("lock", False),
               "keyed": bool(old.get("keyed")) or sid in keyed, "after_match": short(after)}
        if ent["keyed"] and len(per) > 1 and not ent["lock"]:
            ent["keys"] = solve_keys(frames, per, meas, auto, target, g["match"])
        g["shots"][sid] = ent
    g.pop("continuity", None)
    if getattr(a, "continuity", None):
        cont = load_continuity(a.continuity)
        if cont is None:
            print("continuity: no section (or enabled: false): shot matching as before")
        else:
            apply_continuity(g, data, shots, cont)
    g["version"] = 1
    g["source"] = os.path.abspath(a.root)
    g["help"] = ("Per shot: correction = auto (+ user offsets: ev/temp/tint add, contrast/sat multiply). "
                 "lock=true: no auto correction. keyed=true: re-run measure to get smooth per-frame keys "
                 "(residual exposure/WB on top of auto). ev in stops, temp=log2(R/B) (+ warmer), "
                 "tint=log2(G/sqrt(RB)) (+ greener).")
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump(g, open(a.json, "w"), indent=1)
    print_table(g)
    print("wrote", a.json)


# ================================================================== class-aware continuity (worldkit/continuity.py)
CONT_KEYS = ("reference", "classes", "fallback", "max_gain_stops", "max_sat", "saturation", "strength", "min_frac",
             "sequences", "samples", "step", "enabled")


def continuity_module():
    """worldkit/continuity.py from $WORLDKIT_ENGINE, this repo, or next to this script (reel copies); None if absent."""
    import importlib.util
    eng = os.environ.get("WORLDKIT_ENGINE")
    for p in ((os.path.join(eng, "worldkit", "continuity.py") if eng else None),
              os.path.join(os.path.dirname(HERE), "worldkit", "continuity.py"), os.path.join(HERE, "continuity.py")):
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("worldkit_continuity", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def load_continuity(arg):
    """--continuity: inline JSON, a JSON file holding the section, or a reel spec (its "continuity" key).
    None when a spec has no such section or the section says enabled: false."""
    d = json.loads(arg) if arg.lstrip().startswith("{") else json.load(open(arg))
    if isinstance(d.get("continuity"), dict):
        d = d["continuity"]
    elif any(k not in CONT_KEYS for k in d):
        return None                                   # a reel spec without the section
    return None if d.get("enabled") is False else d


def apply_continuity(g, data, shots, cont):
    """Class stats of every shot -> continuity gains per sequence (worldkit.continuity.solve); every matched shot
    shares its reference's auto correction and pivot, plus its own gains. Locked shots are left alone."""
    C = continuity_module()
    if C is None:
        print("continuity: worldkit/continuity.py not found (set WORLDKIT_ENGINE): shot matching as before")
        return
    cfg = C.match_config({k: v for k, v in cont.items() if k not in ("samples", "step", "enabled")})
    cst = {}
    for sid, d in shots:
        st = C.shot_stats(d, cont.get("samples", 4), cont.get("step", 2), shot_id=sid)
        cst[sid] = st
        print(f"continuity {sid}: {st['mode']}, {len(st['frames'])} frames, regions "
              f"{', '.join(sorted(st['classes'])) or '-'}" + "".join(f"  [{n}]" for n in st["notes"][:1]))
    sol = C.solve(cst, cfg, [sid for sid, _ in shots])
    g["continuity"] = {**cfg, "samples": cont.get("samples", 4), "step": cont.get("step", 2)}
    for sid, v in sol.items():
        ent, ref = g["shots"][sid], v["ref"]
        info = {"ref": ref, "mode": cst[sid]["mode"], "note": v["note"]}
        if sid == ref or ent.get("lock"):
            ent["continuity"] = {**info, "note": "reference" if sid == ref else "locked: not matched"}
            continue
        r = g["shots"][ref]
        ent["auto_own"] = ent["auto"]
        ent["auto"] = dict(r["auto"])                 # one look per sequence: the reference's match
        ent["match_key"] = r.get("match_key", r["measured"]["key"])
        ent["continuity"] = {**info, **{k: v[k] for k in ("gains", "sat", "ev", "temp", "tint", "regions",
                                                         "dE_before", "dE_after", "clamped")}}
        if ent.pop("keys", None) is not None:
            ent["continuity"]["note"] += "; per-frame keys dropped (the shot follows its reference)"
        frames, meas, masks = data[sid][0], data[sid][1], data[sid][2]
        m = Match(ent["auto"], ent["match_key"], ent["continuity"])
        ent["after_match"] = short(stats(apply_match([p for _, p in frames], m), masks))


def solve_keys(frames, per, meas, auto, target, strength):
    """Keyed shots: per sampled frame, the exposure/WB residual on top of the shot's constant correction that
    brings that frame to the same goal; smoothed twice with a 3-tap filter so the keys glide."""
    want = desired(meas, target, strength)
    m = Match(auto, meas["key"])
    res = []
    for (_, p), (fno, _, mk) in zip(frames, per):
        after = stats(apply_match([p], m), mk)
        res.append([fno] + [max(-1.0, min(1.0, want[k] - after[k])) for k in ("ev", "temp", "tint")])
    for _ in range(2):
        res = [[r[0]] + [(res[max(i - 1, 0)][j] + 2 * r[j] + res[min(i + 1, len(res) - 1)][j]) / 4 for j in (1, 2, 3)]
               for i, r in enumerate(res)]
    return [{"frame": r[0], "ev": round(r[1], 4), "temp": round(r[2], 4), "tint": round(r[3], 4)} for r in res]


def print_table(g):
    t = g["target"]
    print(f"\ntarget ({t['mode']}): ev {t['ev']:+.2f}  temp {t['temp']:+.3f}  tint {t['tint']:+.3f}  "
          f"contrast {t['contrast']:.2f}  sat {t['sat']:.3f}")
    print(f"{'shot':6s} {'ev':>6s} {'temp':>7s} {'tint':>7s} {'ctr':>5s} {'sat':>6s} | {'dEV':>6s} {'dT':>7s} "
          f"{'dt':>7s} {'xC':>5s} {'xS':>5s} | {'ev':>6s} {'temp':>7s} {'tint':>7s} {'ctr':>5s} {'sat':>6s}")
    for sid, s in g["shots"].items():
        m, c, af = s["measured"], combine(s["auto"], s["user"]), s.get("after_match", s["measured"])
        print(f"{sid:6s} {m['ev']:+6.2f} {m['temp']:+7.3f} {m['tint']:+7.3f} {m['contrast']:5.2f} {m['sat']:6.3f} | "
              f"{c['ev']:+6.2f} {c['temp']:+7.3f} {c['tint']:+7.3f} {c['contrast']:5.2f} {c['sat']:5.2f} | "
              f"{af['ev']:+6.2f} {af['temp']:+7.3f} {af['tint']:+7.3f} {af['contrast']:5.2f} {af['sat']:6.3f}"
              + ("  [locked]" if s.get("lock") else "") + ("  [keyed]" if s.get("keys") else ""))
    cont = [(sid, s["continuity"]) for sid, s in g["shots"].items() if s.get("continuity")]
    if cont:
        print("\ncontinuity (class-aware, gains before the match; the shot shares its reference's match):")
        for sid, c in cont:
            if "gains" not in c:
                print(f"{sid:6s} ref {c['ref']}: {c['note']}")
                continue
            de = ", ".join(f"{r} dE {c['dE_before'][r]:.3f}->{c['dE_after'][r]:.3f}" for r in c["regions"])
            print(f"{sid:6s} ref {c['ref']}: gains {c['gains'][0]:.3f}/{c['gains'][1]:.3f}/{c['gains'][2]:.3f} "
                  f"(ev {c['ev']:+.2f} temp {c['temp']:+.3f} tint {c['tint']:+.3f}) sat {c['sat']:.3f}  {de}"
                  + ("  [clamped]" if c.get("clamped") else "") + (f"  {c['note']}" if "dropped" in c["note"] else ""))


# ================================================================== grading graph
def shot_match(s):
    """The shot's Match: auto (+ user), its pivot key (a continuity shot uses its reference's) and continuity gains."""
    return Match(combine(s["auto"], s["user"]), s.get("match_key", s["measured"]["key"]), s.get("continuity"))


def shot_lut(g, sid, path, size=33):
    s = g["shots"].get(sid)
    m = shot_match(s) if s else None
    lk = g["look"]
    look = Cube(lk["file"]) if lk.get("file") else Look(lk)
    return make_lut(path, m, look, lk["strength"], size, title=f"reelpost {sid or 'look'}")


def key_gains(s, idx_of, n_out, fps, path):
    """sendcmd file: per output frame, linearly interpolated residual exposure/WB keys as display-space gains."""
    keys = sorted(s["keys"], key=lambda k: k["frame"])
    kx = [idx_of(k["frame"]) for k in keys]
    lines = []
    for i in range(n_out):
        j = bisect.bisect_right(kx, i)
        if j == 0:
            v = keys[0]
        elif j == len(keys):
            v = keys[-1]
        else:
            a, b = keys[j - 1], keys[j]
            t = (i - kx[j - 1]) / max(1, kx[j] - kx[j - 1])
            v = {k: a[k] + t * (b[k] - a[k]) for k in ("ev", "temp", "tint")}
        gr, gg, gb = wb_gains(v["temp"], v["tint"])
        e = 2 ** v["ev"]
        d = [(x * e) ** (1 / 2.2) for x in (gr, gg, gb)]      # linear gain -> display-space gain (power part of sRGB)
        lines.append(f"{i / fps:.5f} colorchannelmixer@kg rr {d[0]:.5f}, colorchannelmixer@kg gg {d[1]:.5f}, "
                     f"colorchannelmixer@kg bb {d[2]:.5f};")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def esc(p):
    return p.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def finish_graph(src_wh, out_wh, lut, fin, kind="mp4", gains=None):
    """[0:v] -> [v]: resize, LUT, keyed gains, halation/bloom, CA, YUV, vignette, grain.
    The glows are added light (blend addition): ffmpeg 7.0 blend=screen is broken in 16 bit (banding)."""
    (sw, sh), (w, h) = src_wh, out_wh
    f = []
    chain = "[0:v]format=gbrp16le"
    if (sw, sh) != (w, h):
        chain += f",scale={w}:{h}:flags=lanczos"
    sharpen = fin.get("sharpen")
    if sharpen is None:
        sharpen = 0.35 if w > sw * 1.2 else 0.0
    if sharpen:
        chain += f",cas=strength={sharpen}"
    if gains:
        chain += f",sendcmd=f='{esc(gains)}',colorchannelmixer@kg"
    if lut:
        chain += f",lut3d=file='{esc(lut)}':interp=tetrahedral"
    cur = "g0"
    f.append(chain + f"[{cur}]")
    hal, blm = fin.get("halation", 0), fin.get("bloom", 0)
    if hal or blm:
        t = fin.get("threshold", 0.72)
        k = 1.0 / max(1e-3, 1 - t)
        ex = f"clip((val-{t}*maxval)*{k:.4f}\\,0\\,maxval)"
        f.append(f"[{cur}]split[gb][gh]")
        # glows are built at half (halation) and 1/8 (bloom) resolution: same look, ~4x cheaper than full-res blurs
        hw, hh = max(2, w // 2), max(2, h // 2)
        f.append(f"[gh]scale={hw}:{hh}:flags=area,lutrgb=r={ex}:g={ex}:b={ex}"
                 + (",split[h1][h2]" if hal and blm else "[h1]" if hal else "[h2]"))
        base = "gb"
        if hal:
            s = max(0.5, fin.get("halation_size", 0.006) * h / 2)
            f.append(f"[h1]gblur=sigma={s:.2f},scale={w}:{h}:flags=bicubic,colorchannelmixer=rr=1:gg=0.45:bb=0.22[hal]")
            f.append(f"[{base}][hal]blend=all_mode=addition:all_opacity={hal}[gb1]")
            base = "gb1"
        if blm:
            s = max(0.5, fin.get("bloom_size", 0.03) * h / 8)
            f.append(f"[h2]scale={max(2, w // 8)}:{max(2, h // 8)}:flags=area,gblur=sigma={s:.2f},"
                     f"scale={w}:{h}:flags=bicubic,colorchannelmixer=rr=1:gg=0.86:bb=0.7[blm]")
            f.append(f"[{base}][blm]blend=all_mode=addition:all_opacity={blm}[gb2]")
            base = "gb2"
        cur = base
    ca = fin.get("ca", 0)
    if ca:
        k1 = -ca / (0.5 * math.hypot(w, h))            # lenscorrection: displacement at the corner = k1 * half-diagonal
        f.append(f"[{cur}]format=gbrp16le,split[co][cl]")
        f.append(f"[cl]lenscorrection=k1={k1:.7f}:i=bilinear[cr]")
        f.append("[co][cr]mergeplanes=map0s=0:map0p=0:map1s=0:map1p=1:map2s=1:map2p=2:format=gbrp16le[cm]")
        cur = "cm"
    rng = "tv" if kind == "mp4" else "pc"
    tail = f"scale=out_color_matrix=bt709:out_range={rng}:flags=accurate_rnd+full_chroma_int,format=yuv444p"
    if fin.get("vignette"):
        tail += f",vignette=angle={fin['vignette']}"
    if fin.get("grain"):
        tail += f",noise=c0s={fin['grain']}:c0f=t+u"
    if kind == "mp4":
        tail += ",format=yuv420p"
    else:
        tail += ",scale=in_color_matrix=bt709:in_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb24"
    f.append(f"[{cur}]{tail}[v]")
    return ";".join(f)


H264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv"]


def render_loop(frames_dir):
    """The shot's scene.json "loop" ({frames, start}) when it is a seamless loop, else None."""
    parent = os.path.dirname(os.path.abspath(frames_dir))
    try:
        return json.load(open(os.path.join(parent, "scene.json"))).get("loop")
    except (OSError, ValueError):
        return None


def render_shutter(frames_dir, nums):
    """Synthetic shutter for a shot's frames: 0 for AI-pass outputs (realism/upscale frames carry theirs) and for
    renders made with Cycles motion blur; else scene.json "shutter_curve" (per frame) / "shutter" (degrees, 180)."""
    parent = os.path.dirname(os.path.abspath(frames_dir))
    if os.path.basename(parent) in ("realism", "upscale"):
        return 0
    try:
        meta = json.load(open(os.path.join(parent, "scene.json")))
    except (OSError, ValueError):
        return 0
    if meta.get("motion_blur", True) is not False:
        return 0
    gaps = {b - a for a, b in zip(nums, nums[1:])}
    if len(gaps) > 1 or max(gaps, default=1) > 2:                 # look stills / holes: no blur between them
        return 0
    base, curve = float(meta.get("shutter", 180.0)), meta.get("shutter_curve") or {}
    if not curve:
        return base
    lo, hi = nums[0], nums[-1]
    return [float(curve.get(str(f), base)) for f in range(lo, hi + 1)]


def prepare_sequence(frames_dir, names, work, step, no_rife, shutter=None):
    """Contiguous hard-linked copy, + exact RIFE in-betweens for step 2 and the synthetic shutter of a render made
    without motion blur (post/retime.py) -> (dir, pattern, count, output frame numbers, frames per input)."""
    seq = os.path.join(work, "in")
    os.makedirs(seq, exist_ok=True)
    ext = os.path.splitext(names[0])[1].lower()
    for i, n in enumerate(names):  # rife-ncnn-vulkan 20221029 segfaults on symlinked inputs: hard link, else copy
        s, d = os.path.join(frames_dir, n), os.path.join(seq, f"{i:08d}{ext}")
        try:
            os.link(s, d)
        except OSError:
            shutil.copyfile(s, d)
    nums = [frame_no(n, i) for i, n in enumerate(names)]
    mult = step if (step > 1 and not no_rife) else 1
    if step > 1 and not no_rife:
        if step != 2:
            sys.exit("RIFE path supports --step 2 (render every second frame)")
        if not RIFE:
            sys.exit("rife-ncnn-vulkan not found (set WORLDKIT_TOOLS, or pass --no-rife)")
    loop = render_loop(frames_dir)
    if shutter is None:
        shutter = render_shutter(frames_dir, nums) if not no_rife else 0
    if isinstance(shutter, list):
        shutter = [shutter[min(len(shutter) - 1, i * step // mult)] for i in range((len(names) - 1) * mult + 1)]
    if mult == 1 and not (max(shutter) if isinstance(shutter, list) else shutter):
        return seq, "%08d" + ext, len(names), nums, 1
    if not RIFE:
        print("no rife-ncnn-vulkan: the render's synthetic shutter is skipped (frames stay sharp)")
        return seq, "%08d" + ext, len(names), nums, 1
    import retime
    t0 = time.time()
    paths = [os.path.join(seq, f"{i:08d}{ext}") for i in range(len(names))]
    if loop:                                      # a seamless loop: in-betweens and shutter wrap across the seam
        out = retime.retime_loop(paths, os.path.join(work, "rife"), mult=mult, shutter=shutter,
                                 work=os.path.join(work, "rt"), rife=(RIFE, RIFE_MODEL))
    else:
        out = retime.retime(paths, os.path.join(work, "rife"), mult=mult, shutter=shutter,
                            work=os.path.join(work, "rt"), rife=(RIFE, RIFE_MODEL))
    print(f"retime {len(names)} -> {len(out)} frames (x{mult}, shutter "
          f"{'per frame' if isinstance(shutter, list) else shutter}) in {time.time() - t0:.0f}s")
    return os.path.join(work, "rife"), "%08d.png", len(out), [nums[0] + i * step // mult for i in range(len(out))], mult


def grade_one(g, sid, frames_dir, names, out, kind, size, fps, step, no_rife, work, audio=None, crf=14):
    os.makedirs(work, exist_ok=True)
    seq, pat, n_out, nums, mult = prepare_sequence(frames_dir, names, work, step, no_rife)
    out_fps = fps if (step == 1 or not no_rife) else fps / step
    sw, sh = probe_size(os.path.join(frames_dir, names[0]))
    wh = tuple(map(int, size.split("x"))) if size else (sw, sh)
    lut = shot_lut(g, sid, os.path.join(work, f"{sid or 'clip'}.cube"))
    s = g["shots"].get(sid) or {}
    gains = None
    if s.get("keys"):
        src_nums = [frame_no(n, i) for i, n in enumerate(names)]
        gains = key_gains(s, lambda fr: min(n_out - 1, bisect.bisect_left(src_nums, fr) * mult), n_out, out_fps,
                          os.path.join(work, "keys.cmd"))
    graph = finish_graph((sw, sh), wh, lut, g["finish"], "png" if kind == "png" else "mp4", gains)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-framerate", str(out_fps), "-i", os.path.join(seq, pat)]
    if kind == "png":
        os.makedirs(out, exist_ok=True)
        tmp = os.path.join(work, "png")
        os.makedirs(tmp, exist_ok=True)
        run(cmd + ["-filter_complex", graph, "-map", "[v]", os.path.join(tmp, "%08d.png")])
        for i, n in enumerate(nums):
            os.replace(os.path.join(tmp, f"{i + 1:08d}.png"), os.path.join(out, f"f_{n:04d}.png"))
    else:
        if audio:
            cmd += ["-i", audio]
        cmd += ["-filter_complex", graph, "-map", "[v]"]
        if audio:
            cmd += ["-map", "1:a", "-shortest", "-c:a", "aac", "-b:a", "192k"]
        cmd += H264 + ["-preset", "slow", "-crf", str(crf), "-r", str(out_fps), "-movflags", "+faststart", out]
        run(cmd)


def apply_overrides(g, a):
    for k in ("halation", "bloom", "ca", "vignette", "grain", "sharpen"):
        v = getattr(a, k, None)
        if v is not None:
            g["finish"][k] = v
    if getattr(a, "strength", None) is not None:
        g["look"]["strength"] = a.strength
    if getattr(a, "look_file", None):
        g["look"]["file"] = a.look_file


def cmd_render(a):
    g = load_grade(a.json)
    apply_overrides(g, a)
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    for sid, d in find_shots(a.root, a.shots):
        if sid not in g["shots"]:
            print(f"warning: {sid} not in {a.json}: look + finish only, no shot match")
        work = tempfile.mkdtemp(prefix=f"reelpost_{sid}_", dir=a.outdir)
        try:
            out = os.path.join(a.outdir, sid if a.kind == "png" else f"{sid}.mp4")
            grade_one(g, sid, d, frames_in(d), out, a.kind, a.size, a.fps, a.step, a.no_rife, work, crf=a.crf)
            print(f"{sid}: {out}  ({time.time() - t0:.0f}s)")
        finally:
            if not a.keep:
                shutil.rmtree(work, ignore_errors=True)


def cmd_lut(a):
    g = load_grade(a.json)
    if a.strength is not None:
        g["look"]["strength"] = a.strength
    if a.shot:
        if a.shot not in g["shots"]:
            sys.exit(f"{a.shot} not in {a.json}")
        shot_lut(g, a.shot, a.out, a.size)
    else:
        lk = g["look"]
        make_lut(a.out, None, Cube(lk["file"]) if lk.get("file") else Look(lk), lk["strength"], a.size,
                 "reelpost documentary look")
    print("wrote", a.out)


# ================================================================== contact sheet
def still(g, sid, src, out, work, size=None):
    sw, sh = probe_size(src)
    wh = tuple(map(int, size.split("x"))) if size else (sw, sh)
    lut = os.path.join(work, f"{sid}.cube")
    if not os.path.exists(lut):
        shot_lut(g, sid, lut)
    graph = finish_graph((sw, sh), wh, lut, g["finish"], "png")
    run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-filter_complex", graph, "-map", "[v]", "-frames:v", "1",
         "-update", "1", out], quiet=True)


def ass_file(path, W, H, texts, fs=15):
    with open(path, "w") as f:
        f.write(f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\n\n[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, "
                "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
                f"Style: L,{FONT},{fs},&H00FFFFFF,&H00000000,&H00000000,0,0,1,1,0,7,0,0,0\n\n[Events]\n"
                "Format: Layer, Start, End, Style, Text\n")
        for x, y, t in texts:
            f.write(f"Dialogue: 0,0:00:00.00,0:00:10.00,L,{{\\pos({x},{y})}}{t}\n")


def sheet(cells, cols, cw, ch, band, texts, out, work, name):
    """cells: [path] row-major -> one image with a text band above every cell row (ffmpeg xstack + ASS labels).
    texts: [(row, col, text)]."""
    rows = (len(cells) + cols - 1) // cols
    W, H = cols * cw, rows * (ch + band)
    inputs, g, lay = [], [], []
    for i, p in enumerate(cells):
        inputs += ["-i", p]
        g.append(f"[{i}:v]scale={cw}:{ch}:force_original_aspect_ratio=decrease:flags=area,format=rgb24,"
                 f"pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:0x181818,pad={cw}:{ch + band}:0:{band}:0x181818[c{i}]")
        lay.append(f"{(i % cols) * cw}_{(i // cols) * (ch + band)}")
    ass = os.path.join(work, f"{name}.ass")
    ass_file(ass, W, H, [(c * cw + 6, r * (ch + band) + 3, t) for (r, c, t) in texts], fs=max(11, band // 3))
    stack = (f"{''.join(f'[c{i}]' for i in range(len(cells)))}xstack=inputs={len(cells)}:"
             f"layout={'|'.join(lay)}:fill=0x181818" if len(cells) > 1 else "[c0]null")
    g.append(f"{stack},ass='{esc(ass)}'[v]")
    run([FFMPEG, "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(g), "-map", "[v]",
         "-frames:v", "1", "-update", "1", out], quiet=True)


def fmt(m):
    return f"EV {m['ev']:+.2f}  T {m['temp']:+.2f}  t {m['tint']:+.2f}  C {m['contrast']:.2f}  S {m['sat']:.2f}"


def cmd_contact(a):
    g = load_grade(a.json)
    apply_overrides(g, a)
    os.makedirs(a.outdir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="contact_", dir=a.outdir)
    shots = find_shots(a.root, a.shots)
    report, pairs, pair_txt = {}, [], []
    cw, ch = map(int, a.cell.split("x"))
    band = 34
    try:
        for sid, d in shots:
            if sid not in g["shots"]:
                print(f"warning: {sid} not in {a.json} (run measure first): look + finish only")
            pick = sample(frames_in(d), a.per_shot)
            sd = os.path.join(a.outdir, "after", sid)
            os.makedirs(sd, exist_ok=True)
            before, after = [], []
            for n in pick:
                src, dst = os.path.join(d, n), os.path.join(sd, os.path.splitext(n)[0] + ".png")
                still(g, sid, src, dst, work, a.size)
                before.append(src)
                after.append(dst)
            mb, masks = stats([read_small(p) for p in before])
            mf = stats([read_small(p) for p in after], masks)    # same pixels for white balance
            s = g["shots"].get(sid, {})
            c = combine(s.get("auto", {}), s.get("user", {}))
            report[sid] = {"before": short(mb), "after_match": s.get("after_match"), "after_final": short(mf),
                           "correction": c}
            texts = [(0, 0, f"{sid} BEFORE   {fmt(mb)}"),
                     (1, 0, f"{sid} AFTER    {fmt(mf)}     correction: EV {c['ev']:+.2f}  T {c['temp']:+.2f}  "
                            f"t {c['tint']:+.2f}  C x{c['contrast']:.2f}  S x{c['sat']:.2f}")]
            sheet(before + after, len(pick), cw, ch, band, texts, os.path.join(a.outdir, f"{sid}.png"), work, sid)
            mid = len(pick) // 2
            r, cc = divmod(len(pairs), a.cols * 2)
            pairs += [before[mid], after[mid]]
            pair_txt += [(r, cc, f"{sid} before  EV {mb['ev']:+.2f} T {mb['temp']:+.2f}"),
                         (r, cc + 1, f"{sid} after  EV {mf['ev']:+.2f} T {mf['temp']:+.2f}")]
            print(f"{sid}: before {fmt(mb)}  |  after {fmt(mf)}")
        sheet(pairs, a.cols * 2, cw, ch, band, pair_txt, os.path.join(a.outdir, "all.png"), work, "all")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    spread = {}
    for when in ("before", "after_match", "after_final"):
        vals = [r[when] for r in report.values() if r.get(when)]
        if vals:
            spread[when] = {k: round(max(v[k] for v in vals) - min(v[k] for v in vals), 3) for k in KEYS}
    json.dump({"shots": report, "spread": spread, "target": g.get("target")},
              open(os.path.join(a.outdir, "contact.json"), "w"), indent=1)
    md = ["| shot | before EV | T | t | C | S | match EV | T | t | C | S | final EV | T | t | C | S |",
          "|---|" + "---|" * 15]
    for sid, r in report.items():
        row = [sid]
        for when in ("before", "after_match", "after_final"):
            m = r.get(when)
            row += ([f"{m[k]:+.2f}" if k in ("ev", "temp", "tint") else f"{m[k]:.2f}" for k in KEYS] if m
                    else ["-"] * 5)
        md.append("| " + " | ".join(row) + " |")
    md += ["", "Spread across shots (max - min):"]
    md += [f"- {w}: " + ", ".join(f"{k} {v}" for k, v in s.items()) for w, s in spread.items()]
    with open(os.path.join(a.outdir, "contact.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", os.path.join(a.outdir, "all.png"), "+ one <shot>.png per shot, contact.md, contact.json")


# ================================================================== the original one-folder interface
def cmd_clip(a):
    g = load_grade(a.grade)
    apply_overrides(g, a)
    sid = a.shot if a.shot in g["shots"] else None
    if a.contrast != 1.0 or a.saturation != 1.0:
        sid = sid or "_clip"
        s = g["shots"].setdefault(sid, {"auto": dict(NEUTRAL), "user": dict(NEUTRAL), "measured": {"key": 0.18}})
        u = s.setdefault("user", dict(NEUTRAL))
        u["contrast"], u["sat"] = u.get("contrast", 1.0) * a.contrast, u.get("sat", 1.0) * a.saturation
    src = frames_in(a.frames)
    if not src:
        sys.exit(f"no frames in {a.frames}")
    t0 = time.time()
    work = tempfile.mkdtemp(prefix="reelpost_", dir=os.path.dirname(os.path.abspath(a.out)))
    try:
        grade_one(g, sid, a.frames, src, a.out, "mp4", a.size, a.fps, a.step, a.no_rife, work, a.audio, crf=a.crf)
        print(f"DONE {a.out} in {time.time() - t0:.0f}s")
    finally:
        if a.keep:
            print("kept", work)
        else:
            shutil.rmtree(work, ignore_errors=True)


def finish_args(p):
    p.add_argument("--strength", type=float, help="look strength 0..1 (default from grade.json, else 0.85)")
    p.add_argument("--look-file", help="use this .cube as the look instead of the procedural one")
    p.add_argument("--halation", type=float, help="red highlight glow opacity (0 = off; default 0.12)")
    p.add_argument("--bloom", type=float, help="wide highlight bloom opacity (0 = off; default 0.06)")
    p.add_argument("--ca", type=float, help="chromatic aberration, px at the frame corner (0 = off; default 0.8)")
    p.add_argument("--vignette", type=float, help="vignette angle in radians (0 = off; default 0.3)")
    p.add_argument("--grain", type=float, help="temporal luma grain strength (0 = off; default 4)")
    p.add_argument("--sharpen", type=float, help="CAS strength (default: 0.35 when upscaling, else off)")


def main():
    argv = sys.argv[1:]
    if argv and argv[0] not in ("measure", "render", "contact", "lut", "clip", "-h", "--help"):
        argv = ["clip"] + argv                     # the original interface: reelpost.py FRAMES_DIR OUT.mp4 ...
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("measure", help="measure shots, solve per-shot corrections -> grade.json")
    p.add_argument("root")
    p.add_argument("--json", default="grade.json")
    p.add_argument("--shots", help="comma list (order + subset); default: every folder with frames")
    p.add_argument("--ref", help="match every shot to this shot")
    p.add_argument("--target", help="median (default) | ref:<shot> | median:ev=-0.3,temp=0.2 (override some)")
    p.add_argument("--match", help="strengths, e.g. ev=0.8,temp=0.5,tint=0.8,contrast=0.5,sat=0.5")
    p.add_argument("--keyed", help="comma list of shots that get smooth per-frame exposure/WB keys")
    p.add_argument("--samples", type=int, default=16, help="frames measured per shot (evenly spaced)")
    p.add_argument("--continuity", help="class-aware matching: the reel spec (its 'continuity' section), a JSON "
                                        "file with the section, or inline JSON")
    p.set_defaults(fn=cmd_measure)

    p = sp.add_parser("render", help="grade + finish every shot -> OUTDIR/<shot>.mp4 or OUTDIR/<shot>/f_####.png")
    p.add_argument("root")
    p.add_argument("outdir")
    p.add_argument("--json", default="grade.json")
    p.add_argument("--shots")
    p.add_argument("--as", dest="kind", choices=("mp4", "png"), default="mp4")
    p.add_argument("--step", type=int, default=1, help="frame step used when rendering (2 = RIFE in-betweens)")
    p.add_argument("--no-rife", action="store_true")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--size", help="WxH (default: the frames' size)")
    p.add_argument("--crf", type=int, default=14, help="H.264 quality of the per-shot clips (they get re-encoded)")
    p.add_argument("--keep", action="store_true")
    finish_args(p)
    p.set_defaults(fn=cmd_render)

    p = sp.add_parser("contact", help="before/after contact sheets + numbers")
    p.add_argument("root")
    p.add_argument("outdir")
    p.add_argument("--json", default="grade.json")
    p.add_argument("--shots")
    p.add_argument("--per-shot", type=int, default=4)
    p.add_argument("--cols", type=int, default=3, help="before/after pairs per row in all.png")
    p.add_argument("--cell", default="270x480")
    p.add_argument("--size", help="grade the stills at WxH (default: their own size)")
    finish_args(p)
    p.set_defaults(fn=cmd_contact)

    p = sp.add_parser("lut", help="write the look .cube (or one shot's baked match+look)")
    p.add_argument("out")
    p.add_argument("--json", default="grade.json")
    p.add_argument("--shot")
    p.add_argument("--size", type=int, default=33)
    p.add_argument("--strength", type=float)
    p.set_defaults(fn=cmd_lut)

    p = sp.add_parser("clip", help="one frames folder -> one finished mp4 (the original interface)")
    p.add_argument("frames")
    p.add_argument("out")
    p.add_argument("--step", type=int, default=2, help="frame step used when rendering")
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--size", default="1080x1920")
    p.add_argument("--audio")
    p.add_argument("--grade", help="grade.json from `measure` (its look/finish blocks, and --shot's match)")
    p.add_argument("--shot", help="which shot of grade.json these frames are")
    p.add_argument("--contrast", type=float, default=1.0, help="extra contrast on top of the look")
    p.add_argument("--saturation", type=float, default=1.0, help="extra saturation on top of the look")
    p.add_argument("--crf", type=int, default=17)
    p.add_argument("--no-rife", action="store_true")
    p.add_argument("--keep", action="store_true", help="keep the interpolated frames")
    finish_args(p)
    p.set_defaults(fn=cmd_clip)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
