#!/usr/bin/env python3
"""What a video's final render still costs, from what its frames really took (not from an estimate).

    python3 scripts/costplan.py job.json OUT/final [OUT2/final ...] [--every 2] [--price 0.43] [--md PROBE.md]

For each shot of the manifest: the frames the final wants (its range on the --every grid), the frames already done
(the frame records in OUT/<shot>/queue/frames.jsonl and the frame files on disk, across every folder given: a
probe run and an earlier stopped run add up; give the newest last, its timing is the one used), the seconds per
frame measured (median of the steady frames; the
first frame of a worker carries the scene load and the noise ladder's extra passes, so it is used only when nothing
else is known), the noise rung the shot settled on, the GPU memory per render, and the hours the frames left take on
one card rendering one frame at a time (heavy shots keep the GPU at 100 % with one render: a second one adds
little). --price ($/h) turns hours into dollars. job.py --probe writes this as OUT/final/PROBE.md.
"""
import json
import os
import re
import statistics
import sys


def _load(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def records(shot_dir):
    """The frame records of a shot folder: {frame: record}."""
    out = {}
    try:
        for line in open(os.path.join(shot_dir, "queue", "frames.jsonl")):
            try:
                r = json.loads(line)
                out[int(r["frame"])] = r
            except (ValueError, KeyError, TypeError):
                pass
    except OSError:
        pass
    return out


def frames_on_disk(shot_dir):
    meta = _load(os.path.join(shot_dir, "scene.json"), {})
    pat = meta.get("pattern") or os.path.join(shot_dir, "frames", "f_####")
    d, name = os.path.split(pat)
    m = list(re.finditer(r"#+", name))
    if not m or not os.path.isdir(d):
        return set()
    a = m[-1]
    rx = re.compile(re.escape(name[:a.start()]) + r"(\d+)" + re.escape(name[a.end():]) + r"\.png$")
    got = set()
    for f in os.listdir(d):
        hit = rx.match(f)
        if hit and os.path.getsize(os.path.join(d, f)) > 0:
            got.add(int(hit.group(1)))
    return got


def shot_range(shot, dirs):
    if shot.get("frames"):
        a, b = str(shot["frames"]).split("-")
        return int(a), int(b)
    for d in dirs:
        meta = _load(os.path.join(d, shot["id"], "scene.json"), {})
        if "frame_start" in meta:
            return int(meta["frame_start"]), int(meta["frame_end"])
    return None


STEP_DEFAULT = {"look": 15, "preview": 12, "final": 1, "probe": 1}


def mode_step(mode, shot, manifest, every=None):
    """The frame step a mode renders a shot at: --every, else the shot's then the job's "<mode>_every", else the
    mode's default (a probe measures the final: final_every). job.py renders with it and budget.py counts with it
    (2026-12-07: a 3-frame preview was projected at all 1680 frames of the final and emailed a budget warning)."""
    key = "final" if mode == "probe" else mode
    return int(every or shot.get(f"{key}_every") or manifest.get(f"{key}_every") or STEP_DEFAULT.get(key, 1))


def probe_frames(fs, fe, step):
    """The frames a probe renders (render_scene.sh probe_frames): the middle of the range on the step grid and the
    one after it (before it at the end)."""
    step = max(1, step)
    mid = fs + step * (((fe - fs) // step) // 2)
    nxt = mid + step if mid + step <= fe else mid - step
    return {mid} if nxt < fs or nxt == mid else {mid, nxt}


def wanted_frames(mode, shot, manifest, rng, every=None):
    """The frames `mode` renders of a shot whose range is `rng` (None: unknown, nothing counted)."""
    if not rng:
        return set()
    step = mode_step(mode, shot, manifest, every)
    if mode == "probe":
        return probe_frames(rng[0], rng[1], step)
    return set(range(rng[0], rng[1] + 1, step))


def per_frame(recs):
    """(seconds per frame, basis) from frame records, or (None, why)."""
    if not recs:
        return None, "not measured"
    rs = list(recs.values())
    top = max((r.get("noise_rung") or 0) for r in rs)
    steady = [r["total_s"] for r in rs if not r.get("first") and (r.get("noise_rung") or 0) == top and "total_s" in r]
    if steady:
        return statistics.median(steady), f"{len(steady)} steady frame(s)"
    firsts = [r["total_s"] for r in rs if "total_s" in r]
    if firsts:
        return statistics.median(firsts), "first frame only (scene load and noise passes included: an upper bound)"
    return None, "no timing"


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def measured_work(manifest, dirs, mode="final", every=None, only=None):
    """What a NEW run of `mode` will render, from what earlier runs measured (cloud.py launch ranks offers with it;
    2026-12-07: a final was rented on a card that fits one render and took 18 h, and nothing said so before):
    {"frames", "gpu_s", "cpu_s", "need_mb", "card", "quality", "measured", "unknown"} or None when no shot has
    frame records. gpu_s / cpu_s are the frames' total seconds of path tracing + denoise (trace_s, the GPU) and of
    everything else (scene sync, BVH, compositing, saving: the CPU), medians of the steady frames per shot; shots
    not measured take the mean of the measured ones. need_mb is the largest MiB per render (gpuplan.shot_need:
    measured > build estimate > label); card is the GPU that measured it. Every wanted frame counts: a new run
    starts from nothing."""
    import gpuplan
    m = manifest if isinstance(manifest, dict) else _load(manifest, {})
    rows, need, card, quality = [], None, None, None
    for s in m.get("shots", []):
        sid = s["id"]
        if only and sid not in only:
            continue
        recs, meta, hist = {}, {}, {}
        for d in dirs:
            sd = os.path.join(d, sid)
            got = records(sd)
            if got:
                recs = got
            mt = _load(os.path.join(sd, "scene.json"), {})
            if mt:
                meta, hist = mt, gpuplan.load_history(sd).get(gpuplan.history_key(sd, mt), {})
        want = wanted_frames(mode, s, m, shot_range(s, dirs), every)
        steady = [r for r in recs.values() if not r.get("first")] or list(recs.values())
        total = _median([r.get("total_s") for r in steady])
        gpu = _median([r.get("trace_s") for r in steady])
        if total is not None and gpu is None:
            gpu = total                                    # no phase split recorded: all of it counts as GPU
        rows.append((sid, len(want), gpu, None if total is None else max(0.0, total - gpu)))
        mb, _ = gpuplan.shot_need(meta, hist, s)
        if mb and (need is None or mb > need):
            need = mb
        card = card or (meta.get("vram_measured") or {}).get("gpu") or hist.get("gpu") or meta.get("gpu")
        quality = quality or meta.get("quality")
    known = [(g, c) for _, _, g, c in rows if g is not None]
    if not known:
        return None
    mg, mc = statistics.mean(g for g, _ in known), statistics.mean(c for _, c in known)
    return {"frames": sum(n for _, n, _, _ in rows),
            "gpu_s": sum(n * (mg if g is None else g) for _, n, g, _ in rows),
            "cpu_s": sum(n * (mc if c is None else c) for _, n, _, c in rows),
            "need_mb": need, "card": card, "quality": quality,
            "measured": [sid for sid, _, g, _ in rows if g is not None],
            "unknown": [sid for sid, _, g, _ in rows if g is None]}


def vram_mb(shot_dir):
    for f in ("workers.json", os.path.join("queue", "status.json")):     # finished shot / one still rendering
        wk = _load(os.path.join(shot_dir, f), {})
        if wk.get("peak_mb"):
            return int(wk["peak_mb"])
    meta = _load(os.path.join(shot_dir, "scene.json"), {})
    return meta.get("vram_measured_mb")


def plan(manifest, dirs, every=None, price=None):
    m = manifest if isinstance(manifest, dict) else _load(manifest, {})
    rows, total_s, unknown = [], 0.0, []
    for s in m.get("shots", []):
        sid = s["id"]
        rng = shot_range(s, dirs)
        step = mode_step("final", s, m, every)
        recs, done = {}, set()
        for d in dirs:                  # frames done add up; the timing is the LAST folder's with records (the
            sd = os.path.join(d, sid)   # quality the frames left will use: a guide probe after a stopped final)
            got = records(sd)
            done |= set(got) | frames_on_disk(sd)
            if got:
                recs = got
        want = set(range(rng[0], rng[1] + 1, step)) if rng else set()
        left = len(want - done)
        sec, basis = per_frame(recs)
        vram = next((v for v in (vram_mb(os.path.join(d, sid)) for d in reversed(dirs)) if v), None)
        hours = left * sec / 3600 if sec is not None else None
        if hours is not None:
            total_s += left * sec
        elif left:
            unknown.append(sid)
        rows.append({"shot": sid, "want": len(want), "done": len(want & done), "left": left,
                     "sec": round(sec, 1) if sec is not None else None, "basis": basis,
                     "rung": max(((r.get("noise_rung") or 0) for r in recs.values()), default=None),
                     "vram_mb": vram, "hours": round(hours, 2) if hours is not None else None})
    hours = total_s / 3600
    return {"rows": rows, "hours": round(hours, 2), "unknown": unknown, "price": price,
            "cost": round(hours * price, 2) if price else None, "every": every}


def markdown(p):
    L = ["# Cost of the final render (measured)", "",
         "Seconds per frame are measured on this GPU at final quality with the noise rung each shot settled on; "
         "hours are for the frames still to render, one card, one render at a time.", "",
         "| Shot | Frames wanted | Done | Left | s / frame | Noise rung | GPU memory / render | Hours left | Basis |",
         "|---|---|---|---|---|---|---|---|---|"]
    def q(v):
        return "?" if v is None else v
    for r in p["rows"]:
        vram = f"{r['vram_mb'] / 1024:.1f} GB" if r["vram_mb"] else "?"
        L.append(f"| {r['shot']} | {r['want']} | {r['done']} | {r['left']} | {q(r['sec'])} | {q(r['rung'])} | "
                 f"{vram} | {q(r['hours'])} | {r['basis']} |")
    L += ["", f"**Frames left: {sum(r['left'] for r in p['rows'])}, about {p['hours']:.1f} h of GPU**"
          + (f" (~${p['cost']:.2f} at ${p['price']:g}/h, plus the machine's boot)" if p.get("cost") is not None else "")]
    if p["unknown"]:
        L.append(f"- not measured yet (not counted): {', '.join(p['unknown'])}")
    return "\n".join(L) + "\n"


def main(argv):
    args = list(argv[1:])

    def opt(name):
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return None
    every, price, md = opt("--every"), opt("--price"), opt("--md")
    if len(args) < 2:
        raise SystemExit(__doc__)
    p = plan(args[0], args[1:], int(every) if every else None, float(price) if price else None)
    text = markdown(p)
    if md:
        with open(md, "w") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
