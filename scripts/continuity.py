#!/usr/bin/env python3
"""Colour continuity report of a render: per shot and per class (or per horizontal band on frames without the
classes pass), the colour jumps at every cut, and optionally the gains that would match each sequence.

    python3 scripts/continuity.py OUT_MODE_DIR [--order A,Q,B,...] [--out CONTINUITY.md]
            [--sequences "A,Q,B;F;G,H"] [--reference A] [--match] [--samples 4] [--step 2] [--no-classes]
            [--dE 0.06] [--dE-class ground=0.04,monument=0.04] [--lum 0.85,1.18]

OUT_MODE_DIR holds one folder per shot with frames/f_####.png (and passes/classes/ when rendered with
worldkit.passes classes=True). Writes CONTINUITY.md (default OUT_MODE_DIR/CONTINUITY.md) and CONTINUITY.json next
to it. Pure Python: runs anywhere (no numpy, no Blender, no GPU).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worldkit import continuity as C  # noqa: E402


def _kv(s):
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--order", help="shot ids in story order (default: folder names, sorted)")
    ap.add_argument("--out", help="markdown report (default ROOT/CONTINUITY.md); the .json goes next to it")
    ap.add_argument("--sequences", help="';'-separated groups of ','-separated shots: cuts between groups are time "
                                        "jumps (listed, not flagged) and each group is matched on its own")
    ap.add_argument("--reference", help="reference shot for --match (default: first shot of each sequence)")
    ap.add_argument("--match", action="store_true", help="also solve the per-shot matching gains")
    ap.add_argument("--samples", type=int, default=4, help="frames measured per shot (evenly spaced)")
    ap.add_argument("--step", type=int, default=2, help="pixel step (every Nth pixel and row)")
    ap.add_argument("--no-classes", action="store_true", help="ignore the classes pass: horizontal bands")
    ap.add_argument("--dE", type=float, help="default OKLab dE threshold (0.06)")
    ap.add_argument("--dE-class", help="per class thresholds, e.g. ground=0.04,monument=0.04")
    ap.add_argument("--lum", help="luminance ratio range, e.g. 0.85,1.18")
    ap.add_argument("--min-frac", type=float, help="ignore regions under this fraction of the frame (0.02)")
    a = ap.parse_args(argv)

    order = [s for s in a.order.split(",") if s] if a.order else None
    shots = C.find_shots(a.root, order)
    sequences = [[s for s in g.split(",") if s] for g in a.sequences.split(";")] if a.sequences else None
    th = {}
    if a.dE is not None:
        th["dE"] = a.dE
    if a.dE_class:
        th["classes"] = {c: {"dE": v} for c, v in _kv(a.dE_class).items()}
    if a.lum:
        th["lum"] = [float(x) for x in a.lum.split(",")]
    if a.min_frac is not None:
        th["min_frac"] = a.min_frac
    t0 = time.time()
    stats = {}
    for sid, d in shots.items():
        stats[sid] = C.shot_stats(d, a.samples, a.step, shot_id=sid, use_classes=not a.no_classes)
        s = stats[sid]
        print(f"{sid}: {s['mode']}, {len(s['frames'])} frames, regions {', '.join(sorted(s['classes']))}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    md, data = C.report(list(stats.values()), th, sequences)
    if a.match:
        cfg = {"reference": a.reference, "sequences": sequences}
        sol = C.solve(stats, cfg, list(shots))
        md += "\n" + C.solve_markdown(sol)
        data["match"] = {"config": C.match_config(cfg), "shots": sol}
    out = a.out or os.path.join(a.root, "CONTINUITY.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(md)
    jp = os.path.splitext(out)[0] + ".json"
    with open(jp, "w") as fh:
        json.dump(data, fh, indent=1)
    worst = data["worst"]
    print(f"\n{len(worst)} cut(s) over threshold" + (": " + ", ".join(worst[:8]) if worst else ""))
    print("wrote", out, "+", jp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
