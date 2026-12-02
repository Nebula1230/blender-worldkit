"""Shot-to-shot colour continuity: per shot and per object class (ground, monument, sky, people...), robust colour
stats of the rendered frames, the deltas between consecutive shots, a report, and the per-shot gains that bring a
sequence of shots back to one look (post/reelpost.py measure --continuity). Pure Python (its own PNG reader), no
numpy, no Blender: it runs in CI, on the laptop and on the GPU box.

    from worldkit import continuity as C
    a, b = C.shot_stats("OUT/preview/A"), C.shot_stats("OUT/preview/B")   # frames/ (+ passes/classes/ when rendered)
    C.compare(a, b)["ground"]               # {"dE": 0.05, "lum_ratio": 0.91, "hue_deg": 4.2, "dL": ..., "dC": ...}
    md, data = C.report([a, b], sequences=[["A", "B"]])                    # markdown + json, pairs over threshold
    C.solve({"A": a, "B": b}, {"reference": "A", "classes": {"ground": 1.0, "monument": 0.7}})["B"]["gains"]

Classes come from the label pass of worldkit.passes (enable(classes=True): OUT/passes/classes/f_####.png, value =
class id * scale, class_ids.json). Frames from older runs have no labels: the shot is then measured in three
horizontal bands ("top" ~ sky, "middle", "bottom" ~ ground), same stats, same report.
Colour: frames are display-encoded (sRGB transfer); stats are per-channel medians (exact, from 256-bin histograms,
and the median commutes with the transfer curve), then decoded to linear light; luminance is Rec.709 Y; chroma and
hue come from OKLab, and dE is the OKLab distance (0.02 is about a just-noticeable difference).
"""
import json
import math
import os
import struct
import zlib

# ------------------------------------------------------------------ PNG reader (non-interlaced, 8/16 bit)
SIG = b"\x89PNG\r\n\x1a\n"
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}          # gray, RGB, palette, gray+alpha, RGBA


class PNGError(ValueError):
    pass


_MASKS = {}


def _masks(n):
    if n not in _MASKS:
        _MASKS[n] = (int.from_bytes(b"\x7f" * n, "big"), int.from_bytes(b"\x80" * n, "big"))
    return _MASKS[n]


def _unfilter(ft, cur, prev, bpp):
    """Undo one PNG scanline filter in place (cur, prev: bytearrays of the same length)."""
    n = len(cur)
    if ft == 0:
        return cur
    if ft == 1:                                          # Sub
        for i in range(bpp, n):
            cur[i] = (cur[i] + cur[i - bpp]) & 255
    elif ft == 2:                                        # Up: byte-wise add without carries, on one big int
        lo, hi = _masks(n)
        a, b = int.from_bytes(cur, "big"), int.from_bytes(prev, "big")
        cur[:] = (((a & lo) + (b & lo)) ^ ((a ^ b) & hi)).to_bytes(n, "big")
    elif ft == 3:                                        # Average
        for i in range(bpp):
            cur[i] = (cur[i] + (prev[i] >> 1)) & 255
        for i in range(bpp, n):
            cur[i] = (cur[i] + ((cur[i - bpp] + prev[i]) >> 1)) & 255
    elif ft == 4:                                        # Paeth
        for i in range(bpp):
            cur[i] = (cur[i] + prev[i]) & 255
        for i in range(bpp, n):
            a, b, c = cur[i - bpp], prev[i], prev[i - bpp]
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - c - c)
            cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
    else:
        raise PNGError(f"unknown PNG filter {ft}")
    return cur


class PNG:
    """A PNG file: .width, .height, .depth (8/16), .channels (palette images are expanded to RGB), .maxval.
    rows() yields each scanline as a sequence of ints (samples interleaved), top to bottom."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            data = fh.read()
        if data[:8] != SIG:
            raise PNGError(f"{path}: not a PNG")
        pos, idat, self.palette = 8, [], None
        while pos + 8 <= len(data):
            n, kind = struct.unpack(">I4s", data[pos:pos + 8])
            body = data[pos + 8:pos + 8 + n]
            if kind == b"IHDR":
                self.width, self.height, self.depth, self.ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
                if inter:
                    raise PNGError(f"{path}: interlaced PNG not supported")
            elif kind == b"PLTE":
                self.palette = [tuple(body[i:i + 3]) for i in range(0, len(body) - 2, 3)]
            elif kind == b"IDAT":
                idat.append(body)
            elif kind == b"IEND":
                break
            pos += 12 + n
        if self.ctype not in CHANNELS or self.depth not in (8, 16) or (self.ctype == 3 and self.depth != 8):
            raise PNGError(f"{path}: colour type {self.ctype} at {self.depth} bit not supported (8/16 bit only)")
        self._raw_ch = CHANNELS[self.ctype]
        self.channels = 3 if self.ctype == 3 else self._raw_ch
        self.maxval = 255 if self.depth == 8 else 65535
        self._idat = idat

    def rows(self):
        bpp = self._raw_ch * self.depth // 8
        stride = self.width * bpp
        dec = zlib.decompressobj()
        buf = bytearray()
        prev = bytearray(stride)
        chunks = iter(self._idat)
        for _ in range(self.height):
            while len(buf) < stride + 1:
                c = next(chunks, None)
                if c is None:
                    buf += dec.flush()
                    if len(buf) < stride + 1:
                        raise PNGError(f"{self.path}: truncated image data")
                    break
                buf += dec.decompress(c)
            ft, cur = buf[0], bytearray(buf[1:stride + 1])
            del buf[:stride + 1]
            _unfilter(ft, cur, prev, bpp)
            prev = cur
            if self.depth == 16:
                yield struct.unpack(f">{stride // 2}H", bytes(cur))
            elif self.palette is not None:
                pal = self.palette
                yield [v for i in cur for v in pal[i]]
            else:
                yield cur


def read_png(path):
    """(width, height, channels, depth, rows): rows is a list of sample sequences (see PNG)."""
    p = PNG(path)
    return p.width, p.height, p.channels, p.depth, list(p.rows())


# ------------------------------------------------------------------ colour
LR, LG, LB = 0.2126, 0.7152, 0.0722


def dec(v):
    """sRGB-encoded 0..1 -> linear."""
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def enc(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def lum(r, g, b):
    return LR * r + LG * g + LB * b


def _cbrt(x):
    return math.copysign(abs(x) ** (1 / 3), x)


def oklab(r, g, b):
    """Linear sRGB -> OKLab (L 0..1, a, b)."""
    l_ = _cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = _cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = _cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def describe(rgb):
    """Linear RGB -> {"rgb", "lum", "oklab", "chroma", "hue_deg"}."""
    L, a, b = oklab(*rgb)
    return {"rgb": [round(v, 5) for v in rgb], "lum": round(lum(*rgb), 5),
            "oklab": [round(L, 4), round(a, 4), round(b, 4)], "chroma": round(math.hypot(a, b), 4),
            "hue_deg": round(math.degrees(math.atan2(b, a)) % 360, 1)}


# ------------------------------------------------------------------ per shot stats
BANDS = (("top", 0.0, 1 / 3), ("middle", 1 / 3, 2 / 3), ("bottom", 2 / 3, 1.0))
DEC8 = [dec(i / 255) for i in range(256)]


def _median(h, n):
    """Median bin of a 256-bin histogram (interpolated between the two middle samples)."""
    if n <= 0:
        return 0.0
    lo_k, hi_k = (n - 1) // 2, n // 2
    acc, lo_v, hi_v = 0, None, None
    for v, c in enumerate(h):
        acc += c
        if lo_v is None and acc > lo_k:
            lo_v = v
        if acc > hi_k:
            hi_v = v
            break
    return (lo_v + hi_v) / 2.0


def _lin(v):
    i = int(v)
    return DEC8[i] if i == v else (DEC8[i] + DEC8[min(255, i + 1)]) / 2


def load_class_ids(folder):
    """class_ids.json of a classes pass folder -> ({id: name}, scale, encoding), or None."""
    for p in (os.path.join(folder, "class_ids.json"), os.path.join(os.path.dirname(folder), "class_ids.json")):
        if os.path.exists(p):
            d = json.load(open(p))
            ids = {int(k): v for k, v in (d.get("classes") or {}).items()}
            return ids, int(d.get("scale", 16)), d.get("encoding", "raw")
    return None


def class_lut(ids, scale=16, encoding="raw"):
    """Byte value of the label PNG -> class name (None for values that are no class)."""
    lut = []
    for v in range(256):
        x = v if encoding == "raw" else DEC8[v] * 255        # "scene": labels went through the sRGB curve
        k = int(round(x / scale))
        lut.append(ids.get(k) if abs(x - k * scale) <= scale * 0.45 else None)
    return lut


def frame_hist(frame, labels=None, lut=None, step=2, bands=BANDS):
    """One frame -> {region: [hist_r, hist_g, hist_b, count]} over every `step`-th pixel and row. Regions are the
    classes of the label PNG `labels` (path, read through `lut`) or the horizontal `bands`."""
    p = PNG(frame)
    if p.channels < 3:
        raise PNGError(f"{frame}: not a colour frame")
    sh = 8 if p.depth == 16 else 0
    ch = p.channels
    out = {}
    mrows, mw, mh, mch, msh = None, 0, 0, 1, 0
    if labels:
        m = PNG(labels)
        mw, mh, mch, msh = m.width, m.height, m.channels, (8 if m.depth == 16 else 0)
        want = {min(mh - 1, y * mh // p.height) for y in range(0, p.height, step)}
        mrows = {y: r for y, r in enumerate(m.rows()) if y in want}
    xs = range(0, p.width, step)
    for y, row in enumerate(p.rows()):
        if y % step:
            continue
        if mrows is None:
            f = y / p.height
            name = next(n for n, a, b in bands if a <= f < b or (b >= 1.0 and f >= a))
            reg = out.get(name)
            if reg is None:
                reg = out[name] = [[0] * 256, [0] * 256, [0] * 256, 0]
            hr, hg, hb = reg[0], reg[1], reg[2]
            for x in xs:
                i = x * ch
                hr[row[i] >> sh] += 1
                hg[row[i + 1] >> sh] += 1
                hb[row[i + 2] >> sh] += 1
            reg[3] += len(xs)
        else:
            mrow = mrows[min(mh - 1, y * mh // p.height)]
            for x in xs:
                cls = lut[mrow[(x * mw // p.width) * mch] >> msh]
                if cls is None:
                    continue
                reg = out.get(cls)
                if reg is None:
                    reg = out[cls] = [[0] * 256, [0] * 256, [0] * 256, 0]
                i = x * ch
                reg[0][row[i] >> sh] += 1
                reg[1][row[i + 1] >> sh] += 1
                reg[2][row[i + 2] >> sh] += 1
                reg[3] += 1
    return out, len(xs) * len(range(0, p.height, step))


def _frames(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(".png")) if os.path.isdir(d) else []


def pick(names, n):
    """n evenly spaced names (all when there are fewer)."""
    if len(names) <= n:
        return list(names)
    if n <= 1:
        return [names[len(names) // 2]]
    return [names[round(i * (len(names) - 1) / (n - 1))] for i in range(n)]


def shot_dirs(path):
    """(shot dir, frames dir) for OUT/<shot> (frames in frames/ or directly inside) or OUT/<shot>/frames."""
    path = os.path.abspath(path)
    if os.path.basename(path) == "frames":
        return os.path.dirname(path), path
    fr = os.path.join(path, "frames")
    return path, (fr if _frames(fr) else path)


def shot_stats(shot, samples=4, step=2, classes_dir=None, shot_id=None, use_classes=True, log=None):
    """Colour stats of one shot. shot: OUT/<shot> (frames/ inside, labels in passes/classes/). Returns
    {"shot", "mode": "classes"|"bands", "frames": [...], "classes": {region: {rgb, lum, oklab, chroma, hue_deg,
    frac, lum_spread}}, "notes": [...]}; lum_spread = max/min of the per-frame luminance (flicker inside the shot)."""
    sdir, fdir = shot_dirs(shot)
    names = _frames(fdir)
    notes = []
    sid = shot_id or os.path.basename(sdir)
    if not names:
        return {"shot": sid, "mode": None, "frames": [], "classes": {}, "notes": [f"no PNG frames in {fdir}"]}
    cdir = classes_dir or os.path.join(sdir, "passes", "classes")
    ids = load_class_ids(cdir) if use_classes and os.path.isdir(cdir) else None
    lut, mode = None, "bands"
    chosen = pick(names, samples)
    if ids:
        have = [n for n in names if os.path.exists(os.path.join(cdir, n))]
        if have:
            chosen, mode, lut = pick(have, samples), "classes", class_lut(*ids)
        else:
            notes.append("classes pass has no frame matching the beauty frames: bands")
    elif use_classes:
        notes.append("no classes pass (worldkit.passes classes=True): horizontal bands")
    tot = {}
    per_frame = {}
    total_px = 0
    for n in chosen:
        try:
            h, px = frame_hist(os.path.join(fdir, n), os.path.join(cdir, n) if mode == "classes" else None, lut, step)
        except (PNGError, OSError, zlib.error) as e:
            notes.append(f"{n}: skipped ({e})")
            continue
        total_px += px
        for reg, (hr, hg, hb, c) in h.items():
            t = tot.setdefault(reg, [[0] * 256, [0] * 256, [0] * 256, 0])
            for k, hh in enumerate((hr, hg, hb)):
                tk = t[k]
                for v, cnt in enumerate(hh):
                    if cnt:
                        tk[v] += cnt
            t[3] += c
            rgb = [_lin(_median(hh, c)) for hh in (hr, hg, hb)]
            per_frame.setdefault(reg, []).append(lum(*rgb))
        if log:
            log(f"[continuity] {sid} {n}: {', '.join(sorted(h))}")
    classes = {}
    for reg, (hr, hg, hb, c) in tot.items():
        d = describe([_lin(_median(hh, c)) for hh in (hr, hg, hb)])
        d["frac"] = round(c / max(1, total_px), 4)
        lums = [v for v in per_frame.get(reg, []) if v > 1e-6]
        d["lum_spread"] = round(max(lums) / min(lums), 3) if len(lums) > 1 else 1.0
        classes[reg] = d
    return {"shot": sid, "mode": mode, "frames": chosen, "step": step, "classes": classes, "notes": notes}


# ------------------------------------------------------------------ compare and report
def compare(a, b, min_frac=0.01):
    """Per region present in both shots (frac >= min_frac): {"dE" (OKLab), "lum_ratio" (b / a), "hue_deg"
    (signed shift, None when either is near grey), "dL", "dC", "frac": [a, b]}."""
    ca, cb = a.get("classes", a), b.get("classes", b)
    out = {}
    for reg in ca:
        if reg not in cb or ca[reg]["frac"] < min_frac or cb[reg]["frac"] < min_frac:
            continue
        x, y = ca[reg], cb[reg]
        dE = math.dist(x["oklab"], y["oklab"])
        hue = None
        if x["chroma"] >= 0.01 and y["chroma"] >= 0.01:
            hue = round((y["hue_deg"] - x["hue_deg"] + 180) % 360 - 180, 1)
        out[reg] = {"dE": round(dE, 4), "lum_ratio": round(y["lum"] / max(x["lum"], 1e-6), 3), "hue_deg": hue,
                    "dL": round(y["oklab"][0] - x["oklab"][0], 4), "dC": round(y["chroma"] - x["chroma"], 4),
                    "frac": [x["frac"], y["frac"]]}
    return out


DEFAULT_THRESHOLDS = {"dE": 0.06, "lum": [0.85, 1.18], "hue_deg": None, "min_frac": 0.02,
                      "classes": {"ground": {"dE": 0.04}, "monument": {"dE": 0.04}, "bottom": {"dE": 0.04},
                                  "middle": {"dE": 0.05}}}


def thresholds_for(th, reg):
    t = {k: v for k, v in th.items() if k != "classes"}
    t.update((th.get("classes") or {}).get(reg, {}))
    return t


def _merge_th(thresholds):
    th = json.loads(json.dumps(DEFAULT_THRESHOLDS))
    for k, v in (thresholds or {}).items():
        if k == "classes":
            for c, cv in v.items():
                th["classes"].setdefault(c, {}).update(cv)
        else:
            th[k] = v
    return th


def _seq_of(sequences):
    return {s: i for i, seq in enumerate(sequences or []) for s in seq}


def judge(delta, th, reg):
    """Flags of one region's delta and its severity (1.0 = at the threshold)."""
    t = thresholds_for(th, reg)
    flags, sev = [], 0.0
    if t.get("dE") and delta["dE"] > t["dE"]:
        flags.append("dE")
    if t.get("dE"):
        sev = max(sev, delta["dE"] / t["dE"])
    lo, hi = t.get("lum") or (0, float("inf"))
    r = delta["lum_ratio"]
    if r < lo or r > hi:
        flags.append("lum")
    if t.get("lum"):
        sev = max(sev, math.log(r) / math.log(hi) if r >= 1 else math.log(r) / math.log(lo))
    if t.get("hue_deg") and delta["hue_deg"] is not None and abs(delta["hue_deg"]) > t["hue_deg"]:
        flags.append("hue")
    return flags, round(sev, 2)


def report(shots, thresholds=None, sequences=None, title="Colour continuity"):
    """shots: shot_stats() dicts in story order. Consecutive pairs are compared region by region; a pair across two
    `sequences` (deliberate time jumps) is listed but not flagged. Returns (markdown, data)."""
    th = _merge_th(thresholds)
    seq = _seq_of(sequences)
    pairs = []
    for a, b in zip(shots, shots[1:]):
        jump = bool(seq) and seq.get(a["shot"], -1) != seq.get(b["shot"], -2)
        d = compare(a, b, th["min_frac"])
        regs = {}
        worst = 0.0
        for reg, dl in d.items():
            flags, sev = judge(dl, th, reg)
            regs[reg] = {**dl, "flags": flags, "severity": sev}
            if flags and not jump:
                worst = max(worst, sev)
        pairs.append({"a": a["shot"], "b": b["shot"], "mode": a["mode"] if a["mode"] == b["mode"] else "mixed",
                      "jump": jump, "regions": regs, "severity": worst,
                      "flagged": sorted(r for r, v in regs.items() if v["flags"]) if not jump else []})
    worst = sorted((p for p in pairs if p["flagged"]), key=lambda p: -p["severity"])
    data = {"title": title, "thresholds": th, "sequences": sequences,
            "shots": {s["shot"]: {"mode": s["mode"], "frames": s["frames"], "classes": s["classes"],
                                  "notes": s["notes"]} for s in shots},
            "pairs": pairs, "worst": [f"{p['a']}->{p['b']}" for p in worst]}
    md = [f"# {title}", ""]
    modes = sorted({str(s["mode"]) for s in shots})
    md.append(f"{len(shots)} shots, {len(pairs)} cuts, regions from: {', '.join(modes)}. Thresholds: OKLab dE > "
              f"{th['dE']} (" + ", ".join(f"{c} {v['dE']}" for c, v in th["classes"].items() if "dE" in v) +
              f"), luminance ratio outside {th['lum'][0]}..{th['lum'][1]}; regions under {th['min_frac']:.0%} "
              "of the frame are ignored.")
    md.append("")
    if worst:
        md.append("## Worst cuts")
        md.append("")
        for p in worst[:8]:
            bits = []
            for reg in p["flagged"]:
                v = p["regions"][reg]
                bits.append(f"{reg} dE {v['dE']:.3f} lum x{v['lum_ratio']:.2f}"
                            + (f" hue {v['hue_deg']:+.0f}deg" if v["hue_deg"] is not None else ""))
            md.append(f"- **{p['a']} -> {p['b']}** (severity {p['severity']:.1f}): " + "; ".join(bits))
        md.append("")
    else:
        md += ["No cut over threshold.", ""]
    md += ["## Cuts", "", "| cut | region | dE | lum ratio | hue | dL | dC | frac a/b | flags |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in pairs:
        cut = f"{p['a']}->{p['b']}" + (" (jump)" if p["jump"] else "")
        for reg, v in sorted(p["regions"].items(), key=lambda kv: -kv[1]["severity"]):
            md.append(f"| {cut} | {reg} | {v['dE']:.3f} | {v['lum_ratio']:.2f} | "
                      f"{'-' if v['hue_deg'] is None else format(v['hue_deg'], '+.0f')} | {v['dL']:+.3f} | "
                      f"{v['dC']:+.3f} | {v['frac'][0]:.2f}/{v['frac'][1]:.2f} | "
                      f"{', '.join(v['flags']) if v['flags'] and not p['jump'] else ''} |")
            cut = ""
    md += ["", "## Shots", "", "| shot | mode | region | L | chroma | hue | lum | frac | flicker |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in shots:
        first = True
        for reg, v in sorted(s["classes"].items(), key=lambda kv: -kv[1]["frac"]):
            md.append(f"| {s['shot'] if first else ''} | {s['mode'] if first else ''} | {reg} | {v['oklab'][0]:.3f} | "
                      f"{v['chroma']:.3f} | {v['hue_deg']:.0f} | {v['lum']:.3f} | {v['frac']:.2f} | "
                      f"x{v['lum_spread']:.2f} |")
            first = False
        for n in s["notes"]:
            md.append(f"| {s['shot']} | note | {n} | | | | | | |")
    return "\n".join(md) + "\n", data


# ------------------------------------------------------------------ matching: per-shot gains toward a reference
DEFAULT_MATCH = {"reference": None, "classes": {"ground": 1.0, "monument": 0.7},
                 "fallback": None, "max_gain_stops": 0.5, "max_sat": 0.15,
                 "saturation": True, "strength": 1.0, "min_frac": 0.02, "sequences": None}


def apply(rgb, corr):
    """Linear RGB through a correction {"gains": [r, g, b], "sat": s}: channel gains, then saturation around Y."""
    g = corr.get("gains") or (1.0, 1.0, 1.0)
    r, gg, b = rgb[0] * g[0], rgb[1] * g[1], rgb[2] * g[2]
    s = corr.get("sat", 1.0)
    if s != 1.0:
        y = lum(r, gg, b)
        r, gg, b = y + s * (r - y), y + s * (gg - y), y + s * (b - y)
    return max(r, 0.0), max(gg, 0.0), max(b, 0.0)


def gains_to_grade(gains):
    """Channel gains -> (ev, temp, tint) as post/reelpost.py writes them: ev = log2 Y of the gains,
    temp = log2(R/B), tint = log2(G / sqrt(R B))."""
    r, g, b = gains
    return math.log2(lum(r, g, b)), math.log2(r / b), math.log2(g / math.sqrt(r * b))


def match_config(cfg=None):
    c = dict(DEFAULT_MATCH)
    c.update(cfg or {})
    return c


def sequences_of(order, cfg):
    """The sequences to match: cfg["sequences"] (shots missing from `order` dropped), else one sequence = order."""
    if cfg.get("sequences"):
        have = set(order)
        return [[s for s in seq if s in have] for seq in cfg["sequences"] if any(s in have for s in seq)]
    return [list(order)]


def solve_one(cur, ref, weights, cfg):
    """Correction {"gains", "sat"} that moves the regions of `cur` (shot_stats classes) toward `ref`'s, weighted;
    None when they share no weighted region."""
    mf = cfg["min_frac"]
    use = []
    for reg, w in weights.items():
        a, b = cur.get(reg), ref.get(reg)
        if not w or a is None or b is None or a["frac"] < mf or b["frac"] < mf:
            continue
        area = min(1.0, min(a["frac"], b["frac"]) / 0.05)            # small regions count less
        use.append((reg, w * area, [max(v, 1e-5) for v in a["rgb"]], [max(v, 1e-5) for v in b["rgb"]]))
    if not use:
        return None
    wsum = sum(u[1] for u in use)
    lim, smax = cfg["max_gain_stops"], cfg["max_sat"]
    lg, sat = [0.0, 0.0, 0.0], 1.0
    for _ in range(6):
        corr = {"gains": [2 ** v for v in lg], "sat": sat}
        for k in range(3):
            res = 0.0
            for _reg, w, a, b in use:
                res += w * math.log2(b[k] / max(apply(a, corr)[k], 1e-6))
            lg[k] = max(-lim, min(lim, lg[k] + res / wsum))
        if cfg["saturation"]:
            corr = {"gains": [2 ** v for v in lg], "sat": sat}
            lr = 0.0
            for _reg, w, a, b in use:
                ca = math.hypot(*oklab(*apply(a, corr))[1:])
                cb = math.hypot(*oklab(*b)[1:])
                lr += w * math.log(max(cb, 1e-4) / max(ca, 1e-4))
            sat = max(1 - smax, min(1 + smax, sat * math.exp(lr / wsum)))
    st = cfg["strength"]
    gains = [2 ** (v * st) for v in lg]
    return {"gains": gains, "sat": sat ** st, "regions": [u[0] for u in use],
            "clamped": any(abs(v) >= lim - 1e-9 for v in lg) or (cfg["saturation"] and abs(sat - 1) >= smax - 1e-9)}


# fallback: band weights used when neither shot has the classes pass, e.g. {"bottom": 1.0, "middle": 0.5}. Off by
# default: a band holds whatever the camera frames (sand in one shot, river in the next), so matching bands can
# grade content differences away; the report still measures them.


def solve(stats, cfg=None, order=None):
    """stats: {shot: shot_stats()} -> {shot: {"ref", "gains", "sat", "ev", "temp", "tint", "regions",
    "dE_before", "dE_after", "clamped", "note"}} for every shot of every sequence; the reference of a sequence is
    cfg["reference"] when it belongs to it, else its first shot (gains 1). Shots outside the sequences are absent.
    cfg: DEFAULT_MATCH keys (classes weights, fallback band weights, max_gain_stops, max_sat, strength...)."""
    cfg = match_config(cfg)
    order = list(order or stats)
    out = {}
    for seq in sequences_of(order, cfg):
        seq = [s for s in seq if s in stats and stats[s].get("classes")]
        if not seq:
            continue
        ref = cfg["reference"] if cfg["reference"] in seq else seq[0]
        R = stats[ref]
        for s in seq:
            ident = {"ref": ref, "gains": [1.0, 1.0, 1.0], "sat": 1.0, "ev": 0.0, "temp": 0.0, "tint": 0.0,
                     "regions": [], "dE_before": {}, "dE_after": {}, "clamped": False, "note": ""}
            if s == ref:
                out[s] = {**ident, "note": "reference"}
                continue
            S = stats[s]
            both_classes = S["mode"] == R["mode"] == "classes"
            weights = cfg["classes"] if both_classes else (cfg["fallback"] or {})
            if S["mode"] != R["mode"] and not both_classes:      # bands vs classes: compare bands only if both have
                weights = {}
            corr = solve_one(S["classes"], R["classes"], weights, cfg) if weights else None
            if corr is None:
                out[s] = {**ident, "note": "no shared region to match" if weights else
                          "no weighted regions (fallback off or mixed modes)"}
                continue
            ev, temp, tint = gains_to_grade(corr["gains"])
            before, after = {}, {}
            for reg in corr["regions"]:
                a, b = S["classes"][reg], R["classes"][reg]
                before[reg] = round(math.dist(a["oklab"], b["oklab"]), 4)
                after[reg] = round(math.dist(oklab(*apply(a["rgb"], corr)), b["oklab"]), 4)
            out[s] = {"ref": ref, "gains": [round(v, 5) for v in corr["gains"]], "sat": round(corr["sat"], 4),
                      "ev": round(ev, 4), "temp": round(temp, 4), "tint": round(tint, 4), "regions": corr["regions"],
                      "dE_before": before, "dE_after": after, "clamped": corr["clamped"],
                      "note": f"matched on {S['mode']}"}
    return out


def solve_markdown(sol):
    md = ["## Matching gains", "", "| shot | ref | gains R/G/B | sat | ev | temp | tint | dE before -> after | note |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, v in sol.items():
        de = ", ".join(f"{r} {v['dE_before'][r]:.3f}->{v['dE_after'][r]:.3f}" for r in v["regions"])
        md.append(f"| {s} | {v['ref']} | {' / '.join(f'{g:.3f}' for g in v['gains'])} | {v['sat']:.3f} | "
                  f"{v['ev']:+.3f} | {v['temp']:+.3f} | {v['tint']:+.3f} | {de} | "
                  f"{v['note']}{' (clamped)' if v['clamped'] else ''} |")
    return "\n".join(md) + "\n"


def find_shots(root, order=None):
    """{shot: shot dir} under OUT_MODE_DIR (every folder with PNG frames in frames/ or inside); `order` = ids."""
    found = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p) and (_frames(os.path.join(p, "frames")) or _frames(p)):
            found[d] = p
    ids = list(order) if order else list(found)
    missing = [s for s in ids if s not in found]
    if missing:
        raise FileNotFoundError(f"no frames for shot(s) {missing} under {root} (found {sorted(found)})")
    return {s: found[s] for s in ids}
