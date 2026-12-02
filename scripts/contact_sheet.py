"""Contact sheets of rendered frames, one row per shot (a few frames spread over each), N shots per image, for
reviewing a whole video at a glance (dailies). Runs in Blender's Python (no PIL or ffmpeg needed):

    blender -b --python scripts/contact_sheet.py -- RESULTS_DIR OUT_DIR [--order A,Q,B,...] [--per-row 6]
        [--rows 2] [--size 216x384] [--pass frames|passes/people|passes/depth|...]

RESULTS_DIR/<shot>/<pass>/*.png are read (default pass "frames"); the shot order defaults to the folders sorted.
Writes OUT_DIR/sheet_<shots>.png and prints which frame numbers each row shows.
"""
import glob
import os
import sys

import bpy
import numpy as np


def opt(argv, name, default):
    return argv[argv.index(name) + 1] if name in argv else default


def load(path, w, h):
    im = bpy.data.images.load(path)
    im.scale(w, h)
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)


def main(argv):
    root, out = argv[0], argv[1]
    os.makedirs(out, exist_ok=True)
    order = opt(argv, "--order", "")
    shots = order.split(",") if order else sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    n = int(opt(argv, "--per-row", 6))
    per_img = int(opt(argv, "--rows", 2))
    w, h = (int(v) for v in opt(argv, "--size", "216x384").split("x"))
    kind = opt(argv, "--pass", "frames")
    rows = []
    for s in shots:
        fs = sorted(glob.glob(os.path.join(root, s, kind, "*.png")))
        if not fs:
            continue
        if len(fs) > n:
            fs = [fs[round(i * (len(fs) - 1) / (n - 1))] for i in range(n)]
        row = np.full((h, w * n, 4), 0.15, np.float32)
        for i, f in enumerate(fs):
            row[:, i * w:(i + 1) * w] = load(f, w, h)
        row[:, :, 3] = 1.0
        rows.append((s, row, [os.path.splitext(os.path.basename(f))[0] for f in fs]))
    for k in range(0, len(rows), per_img):
        group = rows[k:k + per_img]
        img = np.concatenate([r for _, r, _ in reversed(group)], axis=0)     # Blender pixels run bottom-up
        name = "_".join(s for s, _, _ in group)
        im = bpy.data.images.new(name, w * n, img.shape[0])
        im.pixels.foreach_set(img.ravel())
        im.filepath_raw = os.path.join(out, f"sheet_{name}.png")
        im.file_format = "PNG"
        im.save()
        print("SHEET", im.filepath_raw, [(s, fr) for s, _, fr in group], flush=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(a) < 2:
        raise SystemExit(__doc__)
    main(a)
