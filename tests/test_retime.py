"""post/retime.py (exact in-betweens + synthetic shutter) and the realism pass's uniform time grid."""
import importlib.util
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import retime  # noqa: E402

spec = importlib.util.spec_from_file_location("realism_rt", os.path.join(REPO, "post", "realism.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_plan_exact_counts():
    p = retime.plan(60, mult=2, shutter=0)
    assert (p["M"], p["rife_n"], p["n_out"], p["q"]) == (2, 120, 119, 1)      # -n 2N: outputs on exact half steps
    p = retime.plan(60, mult=2, shutter=180)
    assert (p["M"], p["rife_n"], p["q"], p["levels"], p["pad"]) == (16, 960, 8, {180: 2}, 2)
    p = retime.plan(10, mult=1, shutter=0)
    assert p["M"] == 1 and p["rife_n"] == 0 and p["n_out"] == 10                # nothing to do: links
    assert retime.plan(10, mult=2, n_out=25)["n_out"] == 20                     # at most n_in * mult


def test_levels_and_weights():
    assert retime.level_of(170) == (180, 2) and retime.level_of(100) == (90, 1) and retime.level_of(30) == (0, 0)
    assert retime.level_of(400) == (270, 3)
    assert retime.weights(0) == [1] and retime.weights(2) == [1, 2, 2, 2, 1]
    p = retime.plan(5, mult=1, shutter=[180, 180, 100, 0, 0])
    assert p["per_frame"] == [180, 180, 90, 0, 0] and p["levels"] == {0: 0, 90: 1, 180: 2} and p["pad"] == 2
    # after tpad(start=pad) + tmix over 2*half+1 frames, output n is centred on sub-frame n - half - pad
    assert retime.select_expr(2, 2, 8) == "gte(n\\,4)*not(mod(n-4\\,8))"


def test_realism_timeline_is_uniform():
    # every 2nd frame rendered at 30 fps -> every rendered frame used once, 15 fps, no repeats (the old rule
    # repeated one frame in 8: a stall every 0.5 s)
    first, src = R.timeline(list(range(1110, 1230, 2)), 30, 16)
    assert first == 1110 and src == list(range(1110, 1230, 2)) and R.grid_step(src) == 2
    _, src = R.timeline(list(range(120)), 30, 16)                  # every frame -> every 2nd
    assert src == list(range(0, 120, 2)) and R.grid_step(src) == 2
    _, src = R.timeline(list(range(240)), 60, 16)                  # 60 fps -> every 4th = 15 fps
    assert R.grid_step(src) == 4
    _, src = R.timeline(list(range(96)), 24, 16)                   # 24 fps -> 12 fps
    assert R.grid_step(src) == 2
    _, src = R.timeline([0, 2, 4, 8, 10], 30, 16)                  # a failed frame (6): nearest, not uniform
    assert src == [0, 2, 4, 4, 8, 10] and R.grid_step(src) is None
    _, src = R.timeline([0, 15, 30, 45], 30, 16)                   # look stills: holds at 16 fps
    assert len(src) == 25 and src[:4] == [0, 0, 0, 0] and R.grid_step(src) is None


def test_shutter_for():
    s = {"shutter": "auto"}
    assert R.shutter_for(s, {}, 0, 3) == 0.0                                    # old renders had motion blur
    assert R.shutter_for(s, {"motion_blur": False}, 0, 3) == 180.0
    meta = {"motion_blur": False, "shutter": 180, "shutter_curve": {"11": 60}}
    assert R.shutter_for(s, meta, 10, 3) == [180.0, 60.0, 180.0]
    assert R.shutter_for({"shutter": 90}, {"motion_blur": True}, 0, 3) == 90.0
    errs = []
    R._check_settings({"shutter": "fast"}, "d", errs)
    R._check_settings({"shutter": 400}, "d", errs)
    assert len(errs) == 2 and R._check_settings({"shutter": 180}, "d", []) is None


def _tools():
    if not (retime.RIFE and retime.RIFE_MODEL) or not os.path.exists(retime.FFMPEG if os.sep in retime.FFMPEG
                                                                          else "/usr/bin/" + retime.FFMPEG):
        pytest.skip("rife-ncnn-vulkan + ffmpeg needed (WORLDKIT_TOOLS)")


def _square(path, x, w=256, h=96):
    rows = []
    for y in range(h):
        rows.append(bytes(255 if (x <= i < x + 40 and 28 <= y < 68) else 0 for i in range(w) for _ in range(3)))
    R.write_png(path, w, h, b"".join(rows))


def _centre_extent(path):
    img = R.load(path)
    row = [img.rgb[(48 * img.w + i) * 3] for i in range(img.w)]
    tot = sum(row)
    lit = [i for i, v in enumerate(row) if v > 8]
    return sum(i * v for i, v in enumerate(row)) / tot, lit[-1] - lit[0] + 1


def test_retime_exact_and_shutter(tmp_path):
    _tools()
    os.environ.pop("WORLDKIT_NO_FFMPEG", None)
    ins = []
    for i in range(3):                                              # 80 px per input frame
        ins.append(str(tmp_path / f"in{i}.png"))
        _square(ins[-1], 20 + 80 * i)
    sharp = retime.retime(ins, str(tmp_path / "sharp"), mult=2, shutter=0)
    cs = [_centre_extent(p) for p in sharp]
    assert len(sharp) == 5
    for j, (c, ext) in enumerate(cs):                               # exact half steps, still 40 px wide
        assert abs((c - 39.5) / 80 - j / 2) < 0.02 and ext <= 42
    blur = retime.retime(ins, str(tmp_path / "blur"), mult=2, shutter=180)
    c, ext = _centre_extent(blur[2])                                # 40 px per output frame, half of it open
    assert abs((c - 39.5) / 80 - 1.0) < 0.02 and 56 <= ext <= 70          # 40 + 20 px of blur, RIFE soft edges


def test_retime_loop_wraps_across_the_seam(tmp_path):
    _tools()
    os.environ.pop("WORLDKIT_NO_FFMPEG", None)
    xs = [20, 100, 180, 100]                                       # a loop: after the last frame comes the first
    ins = []
    for i, x in enumerate(xs):
        ins.append(str(tmp_path / f"in{i}.png"))
        _square(ins[-1], x)
    out = retime.retime_loop(ins, str(tmp_path / "loop"), mult=2, shutter=0)
    assert len(out) == 8                                            # one full lap, no frame twice
    cs = [(_centre_extent(p)[0] - 20 - 19.5) for p in out]          # left edge position of the square
    want = [20, 60, 100, 140, 180, 140, 100, 60]
    for c, w in zip(cs, want):
        assert abs(c + 20 - w) < 3, (cs, want)
