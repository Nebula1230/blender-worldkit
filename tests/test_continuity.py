"""worldkit.continuity (PNG reader, class / band stats, compare, report, gain solver) and the class-aware matching
of post/reelpost.py. No Blender, no numpy, no ffmpeg."""
import importlib.util
import json
import math
import os
import random
import struct
import zlib

import pytest

from worldkit import continuity as C

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ a tiny PNG encoder (every filter type)
def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else b if pb <= pc else c


def _filter(ft, raw, prev, bpp):
    out = bytearray(len(raw))
    for i, x in enumerate(raw):
        a = raw[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        pred = (0, a, b, (a + b) >> 1, _paeth(a, b, c))[ft]
        out[i] = (x - pred) & 255
    return out


def write_png(path, w, h, ctype, rows, depth=8, filters=(0, 1, 2, 3, 4), palette=None, interlace=0):
    """rows: lists of samples (ints). Each scanline uses the next filter of `filters` (cycled)."""
    ch = C.CHANNELS[ctype]
    bpp = ch * depth // 8
    prev = bytearray(w * bpp)
    body = bytearray()
    for y, row in enumerate(rows):
        raw = bytearray(struct.pack(f">{len(row)}H", *row)) if depth == 16 else bytearray(row)
        ft = filters[y % len(filters)]
        body.append(ft)
        body += _filter(ft, raw, prev, bpp)
        prev = raw

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    png = C.SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, interlace))
    if palette:
        png += chunk(b"PLTE", bytes(v for rgb in palette for v in rgb))
    comp = zlib.compress(bytes(body))
    png += chunk(b"IDAT", comp[:len(comp) // 2]) + chunk(b"IDAT", comp[len(comp) // 2:])   # split IDAT
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)
    return path


@pytest.mark.parametrize("ctype,depth", [(0, 8), (2, 8), (4, 8), (6, 8), (0, 16), (2, 16), (6, 16)])
def test_png_round_trip_all_filters(tmp_path, ctype, depth):
    rnd = random.Random(ctype * 100 + depth)
    w, h = 13, 11                                    # odd sizes, every filter appears twice
    ch = C.CHANNELS[ctype]
    top = 65535 if depth == 16 else 255
    rows = [[rnd.randint(0, top) for _ in range(w * ch)] for _ in range(h)]
    p = write_png(str(tmp_path / "a.png"), w, h, ctype, rows, depth)
    W, H, CH, D, got = C.read_png(p)
    assert (W, H, CH, D) == (w, h, ch, depth)
    assert [list(r) for r in got] == rows


def test_png_palette_and_errors(tmp_path):
    pal = [(10, 20, 30), (200, 100, 0), (1, 2, 3)]
    rows = [[0, 1, 2, 1], [2, 2, 0, 0]]
    p = write_png(str(tmp_path / "p.png"), 4, 2, 3, rows, palette=pal, filters=(4, 1))
    W, H, CH, D, got = C.read_png(p)
    assert CH == 3 and list(got[0]) == [10, 20, 30, 200, 100, 0, 1, 2, 3, 200, 100, 0]
    with pytest.raises(C.PNGError):
        C.PNG(write_png(str(tmp_path / "i.png"), 2, 2, 0, [[0, 0], [0, 0]], interlace=1))
    (tmp_path / "x.png").write_bytes(b"not a png")
    with pytest.raises(C.PNGError):
        C.PNG(str(tmp_path / "x.png"))


# ------------------------------------------------------------------ synthetic shots
SKY, GROUND, MONUMENT = (0.20, 0.35, 0.70), (0.55, 0.42, 0.28), (0.60, 0.55, 0.45)
IDS = {0: "sky", 1: "ground", 2: "monument", 3: "people"}


def _px(lin, gain=(1, 1, 1)):
    return [min(255, round(C.enc(min(1.0, v * g)) * 255)) for v, g in zip(lin, gain)]


def make_shot(root, sid, gain=(1, 1, 1), classes=True, frames=3, w=24, h=30, layout="std"):
    """Top 40 % sky, a monument block in the middle third, ground below; class labels = id * 16."""
    fdir = os.path.join(root, sid, "frames")
    os.makedirs(fdir, exist_ok=True)
    cdir = os.path.join(root, sid, "passes", "classes")
    for k in range(frames):
        rows, labels = [], []
        for y in range(h):
            row, lab = [], []
            for x in range(w):
                if y < 0.4 * h:
                    c, lid = SKY, 0
                elif layout == "std" and y < 0.7 * h and w // 3 <= x < 2 * w // 3:
                    c, lid = MONUMENT, 2
                else:
                    c, lid = GROUND, 1
                row += _px(c, gain) + [255]
                lab.append(lid * 16)
            rows.append(row)
            labels.append(lab)
        name = f"f_{k * 10:04d}.png"
        write_png(os.path.join(fdir, name), w, h, 6, rows)
        if classes:
            os.makedirs(cdir, exist_ok=True)
            write_png(os.path.join(cdir, name), w, h, 0, labels, filters=(2, 4))
    if classes:
        json.dump({"classes": {str(i): n for i, n in IDS.items()}, "scale": 16, "encoding": "raw"},
                  open(os.path.join(cdir, "class_ids.json"), "w"))
    return os.path.join(root, sid)


def test_class_stats(tmp_path):
    s = C.shot_stats(make_shot(str(tmp_path), "A"), samples=2, step=1)
    assert s["mode"] == "classes" and len(s["frames"]) == 2
    cl = s["classes"]
    assert set(cl) == {"sky", "ground", "monument"}
    for name, lin in (("sky", SKY), ("ground", GROUND), ("monument", MONUMENT)):
        assert all(abs(a - b) < 0.01 for a, b in zip(cl[name]["rgb"], lin)), name
    assert abs(cl["sky"]["frac"] - 12 / 30) < 0.01
    assert abs(sum(v["frac"] for v in cl.values()) - 1.0) < 1e-6
    assert cl["sky"]["hue_deg"] > 200 and cl["ground"]["chroma"] > 0.03       # blue sky, warm sand
    assert cl["ground"]["lum_spread"] == 1.0                                    # static frames: no flicker


def test_band_fallback(tmp_path):
    s = C.shot_stats(make_shot(str(tmp_path), "OLD", classes=False, layout="flat"), step=1)
    assert s["mode"] == "bands" and set(s["classes"]) == {"top", "middle", "bottom"}
    assert any("bands" in n for n in s["notes"])
    assert all(abs(a - b) < 0.01 for a, b in zip(s["classes"]["bottom"]["rgb"], GROUND))
    assert all(abs(a - b) < 0.01 for a, b in zip(s["classes"]["top"]["rgb"], SKY))


def test_compare_and_report(tmp_path):
    r = str(tmp_path)
    a = C.shot_stats(make_shot(r, "A"), step=1)
    b = C.shot_stats(make_shot(r, "B"), step=1)                                 # identical
    c = C.shot_stats(make_shot(r, "C", gain=(1.3, 1.1, 0.8)), step=1)          # warmer, brighter
    d = C.compare(a, b)
    assert all(v["dE"] < 0.005 and abs(v["lum_ratio"] - 1) < 0.01 for v in d.values())
    d = C.compare(b, c)
    assert d["ground"]["dE"] > 0.04 and d["ground"]["lum_ratio"] > 1.0
    assert d["ground"]["hue_deg"] is not None
    md, data = C.report([a, b, c])
    assert data["worst"] == ["B->C"]
    pair = data["pairs"][1]
    assert "ground" in pair["flagged"] and "dE" in pair["regions"]["ground"]["flags"]
    assert not data["pairs"][0]["flagged"]
    assert "B -> C" in md and "| A | classes |" in md
    # a looser threshold clears it; a sequence boundary lists the cut without flagging it
    _, data = C.report([a, b, c], {"dE": 1.0, "lum": [0.1, 10], "classes": {"ground": {"dE": 1.0},
                                                                            "monument": {"dE": 1.0}}})
    assert data["worst"] == []
    _, data = C.report([a, b, c], sequences=[["A", "B"], ["C"]])
    assert data["pairs"][1]["jump"] and data["worst"] == []


def test_lum_threshold(tmp_path):
    r = str(tmp_path)
    a = C.shot_stats(make_shot(r, "A"), step=1)
    b = C.shot_stats(make_shot(r, "B", gain=(0.8, 0.8, 0.8)), step=1)          # 20 % darker, same hue
    _, data = C.report([a, b], {"dE": 1.0, "classes": {"ground": {"dE": 1.0}, "monument": {"dE": 1.0}}})
    reg = data["pairs"][0]["regions"]["ground"]
    assert reg["flags"] == ["lum"] and reg["lum_ratio"] < 0.85


# ------------------------------------------------------------------ gain solver
def test_solver_moves_shot_back(tmp_path):
    r = str(tmp_path)
    st = {"A": C.shot_stats(make_shot(r, "A"), step=1),
          "B": C.shot_stats(make_shot(r, "B", gain=(1.2, 1.0, 0.85)), step=1)}
    sol = C.solve(st, {"reference": "A"})
    assert sol["A"]["note"] == "reference" and sol["A"]["gains"] == [1.0, 1.0, 1.0]
    b = sol["B"]
    assert set(b["regions"]) == {"ground", "monument"}
    assert abs(b["gains"][0] - 1 / 1.2) < 0.03 and abs(b["gains"][2] - 1 / 0.85) < 0.04
    assert all(b["dE_after"][k] < 0.01 < b["dE_before"][k] for k in b["regions"])
    assert not b["clamped"]
    ev, temp, tint = C.gains_to_grade(b["gains"])
    assert (ev, temp, tint) == pytest.approx((b["ev"], b["temp"], b["tint"]), abs=1e-3) and temp < 0


def test_solver_clamps(tmp_path):
    r = str(tmp_path)
    st = {"A": C.shot_stats(make_shot(r, "A"), step=1),
          "B": C.shot_stats(make_shot(r, "B", gain=(0.25, 0.25, 0.25)), step=1)}      # 2 stops darker
    b = C.solve(st, {"max_gain_stops": 0.5})["B"]
    assert b["clamped"]
    assert all(abs(math.log2(g)) <= 0.5 + 1e-4 for g in b["gains"])
    assert all(abs(math.log2(g) - 0.5) < 1e-4 for g in b["gains"])              # pushed as far as allowed
    assert 1 - 0.15 - 1e-9 <= b["sat"] <= 1 + 0.15 + 1e-9


def test_solver_sequences(tmp_path):
    r = str(tmp_path)
    st = {"A": C.shot_stats(make_shot(r, "A"), step=1),
          "B": C.shot_stats(make_shot(r, "B", gain=(1.1, 1.0, 0.9)), step=1),
          "F": C.shot_stats(make_shot(r, "F", gain=(0.6, 0.6, 0.9)), step=1),     # night: its own look
          "G": C.shot_stats(make_shot(r, "G", gain=(0.66, 0.6, 0.8)), step=1),
          "Z": C.shot_stats(make_shot(r, "Z", gain=(2, 2, 2)), step=1)}
    sol = C.solve(st, {"reference": "B", "sequences": [["A", "B"], ["F", "G"], ["X"]]})
    assert set(sol) == {"A", "B", "F", "G"}                                       # Z in no sequence, X absent
    assert sol["B"]["note"] == "reference" and sol["A"]["ref"] == "B"
    assert sol["F"]["note"] == "reference" and sol["G"]["ref"] == "F"           # first shot of its sequence
    assert sol["A"]["gains"][0] > 1.05                                           # A moves toward B, not F
    assert sol["G"]["gains"][0] < 0.95 and all(v < 0.01 for v in sol["G"]["dE_after"].values())


def test_solver_band_fallback_is_opt_in(tmp_path):
    r = str(tmp_path)
    st = {"A": C.shot_stats(make_shot(r, "A", classes=False, layout="flat"), step=1),
          "B": C.shot_stats(make_shot(r, "B", classes=False, layout="flat", gain=(1.2, 1, 1)), step=1)}
    assert C.solve(st)["B"]["gains"] == [1.0, 1.0, 1.0]
    b = C.solve(st, {"fallback": {"bottom": 1.0}})["B"]
    assert b["regions"] == ["bottom"] and b["gains"][0] < 0.9


def test_cli(tmp_path):
    spec = importlib.util.spec_from_file_location("cont_cli", os.path.join(REPO, "scripts", "continuity.py"))
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    r = str(tmp_path / "run")
    make_shot(r, "A")
    make_shot(r, "Q", gain=(1.3, 1.0, 0.8))
    make_shot(r, "B", classes=False)
    out = str(tmp_path / "CONT.md")
    assert cli.main([r, "--order", "A,Q,B", "--out", out, "--match", "--sequences", "A,Q;B"]) == 0
    data = json.load(open(str(tmp_path / "CONT.json")))
    assert data["worst"] == ["A->Q"] and data["pairs"][1]["jump"]
    assert data["match"]["shots"]["Q"]["ref"] == "A"
    assert "Matching gains" in open(out).read()


# ------------------------------------------------------------------ post/reelpost.py class-aware matching
def _reelpost():
    spec = importlib.util.spec_from_file_location("reelpost_t", os.path.join(REPO, "post", "reelpost.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reelpost_match_pre_gains():
    rp = _reelpost()
    m = rp.Match(dict(rp.NEUTRAL), 0.18, {"gains": [2.0, 1.0, 0.5], "sat": 1.0})
    assert not m.identity and m(0.1, 0.1, 0.1) == pytest.approx((0.2, 0.1, 0.05))
    assert rp.Match(dict(rp.NEUTRAL), 0.18, {"gains": [1, 1, 1], "sat": 1.0}).identity
    assert rp.Match(dict(rp.NEUTRAL), 0.18).identity


def test_reelpost_load_continuity(tmp_path):
    rp = _reelpost()
    sec = {"reference": "A", "classes": {"ground": 1.0}}
    p = tmp_path / "reel.json"
    p.write_text(json.dumps({"shots": [], "segments": [], "continuity": sec}))
    assert rp.load_continuity(str(p)) == sec
    p.write_text(json.dumps({"shots": [], "segments": []}))
    assert rp.load_continuity(str(p)) is None                                   # absent: old behaviour
    assert rp.load_continuity(json.dumps(sec)) == sec
    assert rp.load_continuity(json.dumps({**sec, "enabled": False})) is None


def test_reelpost_apply_continuity(tmp_path):
    rp = _reelpost()
    r = str(tmp_path)
    shots = [("A", make_shot(r, "A") + "/frames"), ("B", make_shot(r, "B", gain=(1.25, 1.0, 0.8)) + "/frames"),
             ("F", make_shot(r, "F", gain=(0.7, 0.7, 0.9)) + "/frames")]
    g = rp.load_grade(None)
    data = {}
    for sid, d in shots:                         # what cmd_measure keeps per shot (small linear frames)
        pix = [rp.array("f", [0.3] * 8), rp.array("f", [0.25] * 8), rp.array("f", [0.2] * 8)]
        frames = [("f_0000.png", tuple(pix))]
        meas, masks = rp.stats([p for _, p in frames])
        data[sid] = (frames, meas, masks, [], 1)
        g["shots"][sid] = {"frames": 1, "measured": rp.short(meas), "user": dict(rp.NEUTRAL), "lock": False,
                           "auto": {**rp.NEUTRAL, "ev": {"A": 0.1, "B": -0.4, "F": 0.3}[sid]}}
    rp.apply_continuity(g, data, shots, {"reference": "A", "sequences": [["A", "B"], ["F"]], "step": 1})
    A, B, F = (g["shots"][s] for s in "ABF")
    assert A["continuity"]["note"] == "reference" and "gains" not in A["continuity"]
    assert B["auto"] == A["auto"] and B["auto_own"]["ev"] == -0.4                # one look per sequence
    assert B["match_key"] == A["measured"]["key"]
    assert B["continuity"]["gains"][0] < 0.85 and B["continuity"]["gains"][2] > 1.15
    assert F["auto"]["ev"] == 0.3 and F["continuity"]["note"] == "reference"     # its own sequence
    # the gains reach the LUT: B's baked LUT maps B's sand to A's sand
    lut = rp.Cube(rp.shot_lut({**g, "look": {**g["look"], "strength": 0.0}}, "B", str(tmp_path / "b.cube"), 17))
    sand_b = [C.enc(min(1.0, v * k)) for v, k in zip(GROUND, (1.25, 1.0, 0.8))]
    out = lut(*sand_b)
    ref = rp.Cube(rp.shot_lut({**g, "look": {**g["look"], "strength": 0.0}}, "A", str(tmp_path / "a.cube"), 17))
    want = ref(*[C.enc(v) for v in GROUND])
    assert max(abs(x - y) for x, y in zip(out, want)) < 0.02
