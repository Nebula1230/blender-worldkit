#!/usr/bin/env python3
"""Automatic checks on preview / look frames, per shot: the numbers an art director reads off a contact sheet,
so a GPU pass is judged in seconds and nothing obvious slips through (CPU, numpy only).

    python3 post/stillcheck.py out/pyramid/look/E               # one shot: frames/ (+ tracks.json) inside
    python3 post/stillcheck.py out/pyramid/look                 # every shot folder under it
    python3 post/stillcheck.py SHOT --tracks OTHER/tracks.json --max 12 --out reports/   [--json]

Per frame:
  exposure    luma mean / median / p1 / p99 (sRGB 0-255), clipped white % (all channels >= 250), crushed black %
              (all <= 6); WARN under-exposed (median < 45 or p99 < 140), over-exposed (median > 205 or > 3 % clipped)
  sky         sky fraction (smooth region connected to the top edge), clipped sky %
  horizon     tilt in degrees of the longest straight run of the skyline (RANSAC), only when it covers > 60 % of
              the columns spread over > 85 % of the width (a roof line or a pyramid's edges are not a horizon);
              WARN > 1 deg
  detail      edge density of the frame and of the non-sky part; WARN empty frame (flat or mostly sky / black)
  speckle     % isolated bright / dark pixels (vs their 8-neighbour median); WARN > 0.5 % (clean ~0.05 %)
  featureless share of the non-sky frame in 16 px tiles with no texture once a shading plane is removed; WARN > 0.45
  ui bands    edge density under the Reels UI bands (top 220 px, bottom 420 px at 1080x1920): busy detail there
              fights the captions
  hero        from tracks.json (worldkit.track: OUT/tracks.json, every track): centre in px at 1080x1920, inside the
              safe zone (top 220, bottom 420, left 60, right 120), distance to the nearest thirds point, size (% of
              frame height), local contrast against its surroundings; WARN outside the safe zone, tiny, low contrast
Writes <shot>/STILLCHECK.md and <shot>/stillcheck.json (or into --out/<shot>/). Exit 0; warnings are advice.

Images are read with PIL when present, else ffmpeg ($FFMPEG or PATH), else a small built-in PNG decoder.
The skill check (space-art-direction/scripts/check_still.py) inspired the exposure / empty-frame numbers.
"""
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib

import numpy as np

SAFE = (220, 420, 60, 120)               # top, bottom, left, right, px at REF
REF = (1080, 1920)
WORK_H = 640                             # analysis height (look frames are 634 px tall)


# ---------------------------------------------------------------- image loading
def _png(path):
    """Minimal PNG decoder (8/16-bit gray, gray+alpha, RGB, RGBA; not interlaced) -> uint8 HxWx3."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if inter:
                raise ValueError("interlaced PNG")
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * depth // 8
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8)
    stride = w * bpp
    rows = raw.reshape(h, stride + 1)
    out = np.zeros((h, stride), np.int32)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft, cur = rows[y, 0], rows[y, 1:].astype(np.int32)
        if ft == 0:
            line = cur
        elif ft == 2:
            line = (cur + prev) & 255
        elif ft == 1:
            line = cur.copy()
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        else:
            line = cur.copy()
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                if ft == 3:
                    line[i] = (line[i] + ((a + b) >> 1)) & 255
                else:
                    c = prev[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out[y] = line
        prev = line
    px = out.reshape(h, w, bpp)
    if depth == 16:
        px = px.reshape(h, w, ch, 2)[..., 0]
    px = px.reshape(h, w, ch)
    if ch in (1, 2):
        px = np.repeat(px[..., :1], 3, axis=2)
    return px[..., :3].astype(np.uint8)


def _ffmpeg():
    for c in (os.environ.get("FFMPEG"), shutil.which("ffmpeg"),
              os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"),
                           "ffmpeg", "ffmpeg")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def load(path):
    """uint8 HxWx3."""
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
    except ImportError:
        pass
    ff = _ffmpeg()
    if ff:
        probe = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", probe)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            raw = subprocess.run([ff, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    return _png(path)


def shrink(img, height=WORK_H):
    """Box-average down to about `height` rows (analysis size); returns float32 and the factor."""
    h = img.shape[0]
    k = max(1, int(round(h / height)))
    if k == 1:
        return img.astype(np.float32), 1
    H, W = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    a = img[:H, :W].astype(np.float32).reshape(H // k, k, W // k, k, 3).mean(axis=(1, 3))
    return a, k


# ---------------------------------------------------------------- measures
def luma(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def edges(a, thr=18.0):
    """Boolean map of strong local gradients (luma, central differences)."""
    y = luma(a)
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = y[:, 2:] - y[:, :-2]
    gy[1:-1, :] = y[2:, :] - y[:-2, :]
    return np.hypot(gx, gy) > thr


def speckle(a, thr=20.0):
    """% of pixels that stand alone (worldkit.imagestats.speckle, the measure the render workers use too): clean
    (denoised) ~0.05 %; salt-and-pepper the denoiser kept: 4-20 % (2026-12-03 preview, shots Q B J)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from worldkit import imagestats
    return imagestats.speckle(a, thr)


def featureless(a, mask, tile=16, std=2.0):
    """Share of the non-sky frame made of tiles with no texture: luma residual std < `std` levels once a plane (a
    shading gradient) is removed. A plain plane, a white-out or a fog sheet reads ~0.5-0.95; a textured scene < 0.3
    (2026-12-03: H's casing 0.56-0.94, F's flat ramp ~0.5, sand and crowds 0.0-0.15)."""
    L = luma(a)
    h, w = L.shape
    hh, ww = h // tile * tile, w // tile * tile
    if hh == 0 or ww == 0:
        return 0.0
    t = L[:hh, :ww].reshape(hh // tile, tile, ww // tile, tile).transpose(0, 2, 1, 3)
    m = mask[:hh, :ww].reshape(hh // tile, tile, ww // tile, tile).transpose(0, 2, 1, 3).mean(axis=(2, 3))
    c = (np.arange(tile) - (tile - 1) / 2.0)
    xs, ys = np.meshgrid(c, c)
    r = t - t.mean(axis=(2, 3), keepdims=True)
    r = r - (r * xs).sum(axis=(2, 3), keepdims=True) / (xs * xs).sum() * xs \
          - (r * ys).sum(axis=(2, 3), keepdims=True) / (ys * ys).sum() * ys
    flat = r.std(axis=(2, 3)) < std
    ground = m <= 0.5
    return round(float(flat[ground].mean()), 3) if ground.any() else 0.0


def sky_map(a):
    """Per column, the first row where the smooth region connected to the top edge ends (0 = no sky), and the
    boolean sky mask. Sky = rows whose colour changes slowly from the row above (a gradient sky changes ~2 levels
    a row at 640 rows; an edge, > 12); a top edge that is textured or dark is not sky."""
    h, w, _ = a.shape
    y = luma(a)
    d = np.abs(np.diff(a, axis=0)).sum(axis=2)                   # (h-1) x w colour change per row
    d = np.maximum(d, np.vstack([d[1:], d[-1:]]))                 # a 2-row window: one noisy row is not an edge
    stop = d[: h - 1] > 12.0
    sky = np.zeros(w, int)
    has = (y[:3].mean(axis=0) > 60) & (d[:3].max(axis=0) < 12.0)  # a bright, smooth top edge
    first = np.where(stop.any(axis=0), stop.argmax(axis=0) + 1, h)
    sky[has] = first[has]
    mask = np.arange(h)[:, None] < sky[None, :]
    return sky, mask


def horizon(sky, h, w):
    """The longest straight line along the skyline (seeded RANSAC over the columns whose sky ends inside the
    frame): tilt (deg), y at the centre (0..1), inlier share of the width, span of the inliers (fraction of the
    width), rms (fraction of h). None when there is no usable skyline."""
    xs = np.arange(len(sky), dtype=float)
    ok = (sky > 0.02 * h) & (sky < 0.98 * h)
    if ok.sum() < 0.3 * len(sky):
        return None
    x, y = xs[ok], sky[ok].astype(float)
    rng = np.random.default_rng(0)
    tol = max(1.0, 0.003 * h)
    best = None
    for _ in range(300):
        i, j = rng.choice(len(x), 2, replace=False)
        if abs(x[i] - x[j]) < 0.1 * w:
            continue
        m = (y[j] - y[i]) / (x[j] - x[i])
        inl = np.abs(y - (y[i] + m * (x - x[i]))) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return None
    m, c = np.linalg.lstsq(np.vstack([x[best], np.ones(best.sum())]).T, y[best], rcond=None)[0]
    r = y[best] - (m * x[best] + c)
    return {"tilt_deg": round(math.degrees(math.atan(m)), 2), "y": round(float((m * w / 2 + c) / h), 3),
            "inliers": round(float(best.sum()) / len(sky), 2), "span": round(float(x[best].max() - x[best].min()) / w, 2),
            "rms": round(float(np.sqrt(np.mean(r ** 2))) / h, 4)}


def _clean(hz):
    """A skyline straight enough across the frame to be the horizon (not a roof line or a pyramid's edges)."""
    return bool(hz) and hz["inliers"] > 0.6 and hz["span"] > 0.85 and hz["rms"] < 0.004


def hero_stats(a, k, img_h, v, tracks_res):
    """Hero numbers for one track sample v = [x, y, depth, r_px, in_view] (x, y 0..1; r_px at tracks_res)."""
    W, H = REF
    top, bottom, left, right = SAFE
    if v is None or v[0] is None or not v[4]:
        return {"in_view": False}
    x, y = v[0] * W, v[1] * H
    r_ref = v[3] * H / tracks_res[1]
    m = min(x - left, W - right - x, y - top, H - bottom - y)
    thirds = min(math.hypot(x - a_, y - b_) for a_ in (W / 3, 2 * W / 3) for b_ in (H / 3, 2 * H / 3))
    out = {"in_view": True, "x": round(x), "y": round(y), "inside_safe": m >= 0, "margin_px": round(m),
           "thirds_px": round(thirds), "size_pct": round(200 * r_ref / H, 2)}
    h, w = a.shape[:2]                                            # local contrast on the analysis image
    cx, cy = v[0] * w, v[1] * h
    r = max(2.0, r_ref * h / H)
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inner, ring = d2 <= r * r, (d2 > (1.6 * r) ** 2) & (d2 <= (3.2 * r) ** 2)
    if inner.sum() >= 3 and ring.sum() >= 6:
        L = luma(a)
        li, lo = float(L[inner].mean()), float(L[ring].mean())
        ci = a[inner].mean(axis=0)
        co = a[ring].mean(axis=0)
        out["contrast"] = round(abs(li - lo) / max(1.0, li + lo), 3)
        out["colour_diff"] = round(float(np.abs(ci - co).sum()) / 3, 1)
    return out


def check_frame(path, tracks=None, tracks_res=None):
    img = load(path)
    a, k = shrink(img)
    h, w = a.shape[:2]
    full = img.reshape(-1, 3)
    L = luma(a)
    res = {"file": os.path.basename(path), "size": f"{img.shape[1]}x{img.shape[0]}"}
    p1, p50, p99 = (float(np.percentile(L, q)) for q in (1, 50, 99))
    res.update(luma_mean=round(float(L.mean()), 1), luma_median=round(p50, 1), luma_p1=round(p1, 1),
               luma_p99=round(p99, 1), clipped_white=round(float((full >= 250).all(1).mean() * 100), 2),
               crushed_black=round(float((full <= 6).all(1).mean() * 100), 2))
    sky, mask = sky_map(a)
    res["sky_fraction"] = round(float(mask.mean()), 3)
    res["sky_clipped"] = round(float(((a >= 250).all(2) & mask).sum() / max(1, mask.sum()) * 100), 2)
    hz = horizon(sky, h, w)
    res["horizon"] = hz
    e = edges(a)
    res["detail"] = round(float(e.mean() * 100), 2)
    ground = ~mask
    res["detail_ground"] = round(float(e[ground].mean() * 100), 2) if ground.any() else 0.0
    t = int(round(SAFE[0] / REF[1] * h))
    b = int(round(SAFE[1] / REF[1] * h))
    res["ui_band_detail"] = round(float((e[:t].mean() + e[h - b:].mean()) / 2 * 100), 2)
    res["speckle_bright"], res["speckle_dark"] = speckle(img.astype(np.float32))   # full size: shrinking blends them
    res["featureless"] = featureless(a, mask)
    warns = []
    if res["speckle_bright"] + res["speckle_dark"] > 0.5:
        warns.append(f"speckled: {res['speckle_bright'] + res['speckle_dark']:.1f}% isolated pixels (clean frames "
                     "~0.05%): the denoiser left salt-and-pepper (samples, clamps, guide passes)")
    if res["featureless"] > 0.45:
        warns.append(f"featureless: {100 * res['featureless']:.0f}% of the non-sky frame has no texture (a plain "
                     "plane, a white-out or a fog sheet: material detail, light direction, exposure)")
    if p50 < 45 or p99 < 140:
        warns.append(f"under-exposed (median luma {p50:.0f}, p99 {p99:.0f})")
    if p50 > 205 or res["clipped_white"] > 3:
        warns.append(f"over-exposed (median luma {p50:.0f}, {res['clipped_white']}% clipped)")
    if res["sky_clipped"] > 5:
        warns.append(f"sky clipped ({res['sky_clipped']}% of the sky is pure white)")
    if _clean(hz) and abs(hz["tilt_deg"]) > 1.0:
        warns.append(f"horizon tilted {hz['tilt_deg']:+.1f} deg")
    if res["crushed_black"] > 70 or res["sky_fraction"] > 0.9 or res["detail"] < 0.4 or \
            (res["detail_ground"] < 0.6 and res["sky_fraction"] < 0.9):
        warns.append(f"frame looks empty (detail {res['detail']}%, ground detail {res['detail_ground']}%, "
                     f"sky {100 * res['sky_fraction']:.0f}%)")
    m = re.search(r"(\d+)\D*$", os.path.splitext(os.path.basename(path))[0])
    frame = int(m.group(1)) if m else None
    res["frame"] = frame
    if tracks and frame is not None:
        hs = {}
        for name, tr in tracks.items():
            v = tr.get("frames", {}).get(str(frame))
            if v is None:
                continue
            st = hero_stats(a, k, img.shape[0], v, tracks_res)
            hs[name] = st
            if not st["in_view"]:
                warns.append(f"{name}: out of view")
                continue
            if not st["inside_safe"]:
                warns.append(f"{name}: outside the safe zone (margin {st['margin_px']} px)")
            if st["size_pct"] < 1.0:
                warns.append(f"{name}: tiny ({st['size_pct']}% of the frame height): only the overlay carries it")
            if st.get("contrast") is not None and st["contrast"] < 0.03 and st.get("colour_diff", 99) < 8:
                warns.append(f"{name}: blends into its surroundings (contrast {st['contrast']})")
        res["hero"] = hs
    res["warnings"] = warns
    return res


# ---------------------------------------------------------------- shots and reports
def frames_of(shot):
    d = os.path.join(shot, "frames") if os.path.isdir(os.path.join(shot, "frames")) else shot
    return sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")))


def pick(files, most):
    if most and len(files) > most:
        step = (len(files) - 1) / (most - 1)
        files = [files[round(i * step)] for i in range(most)]
    return files


def check_shot(shot, tracks_path=None, most=24):
    files = pick(frames_of(shot), most)
    tp = tracks_path or os.path.join(shot, "tracks.json")
    tracks, tres = None, None
    if os.path.isfile(tp):
        tj = json.load(open(tp))
        tracks, tres = tj.get("tracks", {}), tj.get("res", list(REF))
    rows = [check_frame(f, tracks, tres) for f in files]
    summ = {"shot": os.path.basename(os.path.normpath(shot)), "frames": len(rows), "tracks": tp if tracks else None}
    if rows:
        for k in ("luma_median", "clipped_white", "sky_fraction", "detail", "ui_band_detail", "speckle_bright",
                  "speckle_dark", "featureless"):
            vals = [r[k] for r in rows]
            summ[k] = [min(vals), round(sum(vals) / len(vals), 2), max(vals)]
        tilts = [r["horizon"]["tilt_deg"] for r in rows if _clean(r["horizon"])]
        summ["horizon_tilt_deg"] = [min(tilts), max(tilts)] if tilts else None
        if tracks:
            for name in tracks:
                hs = [r["hero"][name] for r in rows if name in r.get("hero", {})]
                if hs:
                    summ[f"hero_{name}"] = {"sampled": len(hs), "in_view": sum(h["in_view"] for h in hs),
                                            "inside_safe": sum(bool(h.get("inside_safe")) for h in hs),
                                            "size_pct_median": sorted(h.get("size_pct", 0) for h in hs)[len(hs) // 2]}
        summ["warnings"] = sum(len(r["warnings"]) for r in rows)
    return summ, rows


def write_report(shot, summ, rows, out=None):
    d = os.path.join(out, summ["shot"]) if out else shot
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "stillcheck.json"), "w") as fh:
        json.dump({"summary": summ, "frames": rows}, fh, indent=1)
    L = [f"# Still check: {summ['shot']}", "",
         f"{summ['frames']} frame(s)" + (f", tracks from `{summ['tracks']}`" if summ.get("tracks") else ", no tracks.json"), ""]
    if rows:
        L += ["| Measure | min | mean | max |", "|---|---|---|---|"]
        for k, lab in (("luma_median", "luma median (0-255)"), ("clipped_white", "clipped white %"),
                       ("sky_fraction", "sky fraction"), ("detail", "detail (edge %)"), ("ui_band_detail", "detail under the UI bands %"),
                       ("speckle_bright", "isolated bright pixels %"), ("speckle_dark", "isolated dark pixels %"),
                       ("featureless", "featureless share of the non-sky frame")):
            L.append(f"| {lab} | {summ[k][0]} | {summ[k][1]} | {summ[k][2]} |")
        if summ.get("horizon_tilt_deg"):
            L.append(f"| horizon tilt (deg) | {summ['horizon_tilt_deg'][0]} | | {summ['horizon_tilt_deg'][1]} |")
        for k, v in summ.items():
            if k.startswith("hero_"):
                L.append(f"| {k[5:]}: in view / inside safe (of {v['sampled']}) | {v['in_view']} | {v['inside_safe']} | size {v['size_pct_median']} % |")
        L += ["", "| Frame | luma med | clip % | sky | tilt | detail | hero | warnings |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            hz = r["horizon"]
            tilt = f"{hz['tilt_deg']:+.1f}" if _clean(hz) else "-"
            hero = "; ".join(f"{n} ({h['x']}, {h['y']}) {h['size_pct']}%{'' if h['inside_safe'] else ' OUT'}"
                             if h.get("in_view") else f"{n} not in view" for n, h in r.get("hero", {}).items()) or "-"
            L.append(f"| {r['frame'] if r['frame'] is not None else r['file']} | {r['luma_median']} | {r['clipped_white']} | "
                     f"{r['sky_fraction']:.2f} | {tilt} | {r['detail']} | {hero} | {'; '.join(r['warnings']) or 'ok'} |")
    with open(os.path.join(d, "STILLCHECK.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    return os.path.join(d, "STILLCHECK.md")


def shots_under(path):
    if frames_of(path):
        return [path]
    return sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d) and frames_of(d))


def main(argv):
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
    valued = ("--tracks", "--max", "--out")
    paths = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in valued)]
    if not paths:
        print(__doc__)
        return 2
    most = int(opt("--max", "24"))
    allj = []
    for p in paths:
        for shot in shots_under(p):
            summ, rows = check_shot(shot, opt("--tracks"), most)
            rep = write_report(shot, summ, rows, opt("--out"))
            allj.append(summ)
            if "--json" not in argv:
                hero = " ".join(f"{k[5:]} {v['inside_safe']}/{v['sampled']} safe" for k, v in summ.items() if k.startswith("hero_"))
                print(f"{summ['shot']}: {summ['frames']} frames, luma {summ.get('luma_median')}, sky {summ.get('sky_fraction')}, "
                      f"tilt {summ.get('horizon_tilt_deg')}, {summ.get('warnings', 0)} warning(s) {hero} -> {rep}")
    if "--json" in argv:
        print(json.dumps(allj, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
