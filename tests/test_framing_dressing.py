"""Framing and dressing guards from the 2026-12-02 preview audit (minor rows), pure Python (no Blender): the horizon
on a third, people sliced by the frame edge, copy-paste grids, water-station jar rows and bird wings."""
import math
import random

from worldkit import camera as CAM
from worldkit import camps
from worldkit import fauna
from worldkit import sceneqa as QA
from worldkit import worldqa as WQ


# ---------------------------------------------------------------- the horizon on a third
def test_horizon_pitch_round_trip():
    for h in (1 / 3, 0.5, 2 / 3):
        for lens in (18.0, 26.0, 40.0):
            p = CAM.horizon_pitch(h, lens)
            eye, tgt = (0.0, 0.0, 10.0), (math.cos(p) * 50, 0.0, 10.0 + math.sin(p) * 50)
            assert abs(CAM.horizon_height(eye, tgt, lens) - h) < 1e-6
            assert abs(QA.horizon_y((tgt[0], tgt[1], tgt[2] - 10.0), lens) - h) < 1e-6


def test_on_horizon_eye_and_aim():
    keys = [CAM.key(0.0, (-8.0, -6.0, 1.4), (0.0, 0.0, 1.0), 26), CAM.key(2.0, (-9.0, -7.0, 1.6), (-1.0, 0.0, 1.0), 26)]
    up = CAM.on_horizon(keys, 2 / 3, move="eye")
    for k0, k in zip(keys, up):
        assert k[4:7] == k0[4:7]                                  # the aim stays (the subject stays on screen)
        assert k[3] > k0[3]                                       # the eye rises to look down
        assert abs(CAM.horizon_height(k[1:4], k[4:7], k[7]) - 2 / 3) < 1e-6
    aimed = CAM.on_horizon(keys, 1 / 3, move="aim", times=[2.0])
    assert aimed[0] == keys[0]                                    # only the asked key changes
    assert aimed[1][1:4] == keys[1][1:4]
    assert abs(CAM.horizon_height(aimed[1][1:4], aimed[1][4:7], aimed[1][7]) - 1 / 3) < 1e-6
    path = CAM.Path(keys, stops={2.0: None}, breathing=0.02)
    out = CAM.on_horizon(path, 2 / 3, move="eye")
    assert isinstance(out, CAM.Path) and out.stops == path.stops and out.opts == path.opts


def test_fit_with_horizon_keeps_points_in_frame():
    eye = (455.0, 256.0, 22.0)
    pts = [(sx * 115.0, sy * 115.0, 0.0) for sx in (-1, 1) for sy in (-1, 1)] + [(0, 0, 70.0), (326.0, 212.0, -28.0)]
    tgt, lens, ok = CAM.fit(eye, pts, margin=0.06, lens_range=(18.0, 32.0), horizon=2 / 3)
    assert ok
    assert abs(CAM.horizon_height(eye, tgt, lens) - 2 / 3) < 1e-3
    for p in pts:
        x, y, _ = CAM.project(eye, tgt, lens, p)
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def test_horizon_checks():
    level = [[0, 0, 2, 1, 0, 0.0, 26.0]] * 10                    # looking level: horizon mid-frame
    assert QA.horizon_centred(level)[0]
    assert QA.horizon_off(level, 2 / 3)[0]
    p = CAM.horizon_pitch(2 / 3, 26.0)
    down = [[0, 0, 2, math.cos(p), 0, math.sin(p), 26.0]] * 10
    assert not QA.horizon_centred(down)[0]
    assert not QA.horizon_off(down, 2 / 3)[0]


# ---------------------------------------------------------------- people sliced by the frame edge
def test_edge_state():
    assert CAM.edge_state((0.2, 0.4, 0.3, 0.8)) == ("in", 1.0)
    assert CAM.edge_state((1.2, 1.4, 0.3, 0.8))[0] == "out"
    st, share = CAM.edge_state((-0.1, 0.1, 0.3, 0.8))
    assert st == "cut" and abs(share - 0.5) < 1e-6


def _row(st, h, prob=None):
    return (st, 0.5 if st == "cut" else 1.0, "left" if st == "cut" else None, 4.0, prob, h)


def test_edge_verdict_rules():
    dt = 0.1
    passing = [_row("out", 0.0)] * 20 + [_row("cut", 0.5, "cut")] * 3 + [_row("in", 0.2)] * 20
    assert CAM.edge_verdict(passing, dt) is None                  # a walker crossing the edge quickly
    slice_ = [_row("out", 0.0)] * 10 + [_row("cut", 0.6, "cut")] * 12 + [_row("in", 0.2)] * 20
    assert CAM.edge_verdict(slice_, dt) == "cut"                  # a close body sliced 1.2 s (preview Q 0180)
    small = [_row("cut", 0.1, "cut")] * 10 + [_row("in", 0.1)] * 30
    assert CAM.edge_verdict(small, dt) is None                    # small and brief
    most = [_row("cut", 0.1, "cut")] * 30 + [_row("in", 0.1)] * 10
    assert CAM.edge_verdict(most, dt) == "cut"                    # cut for most of the shot (G's cheering men)
    lens = [_row("in", 0.9)] * 5 + [("in", 1.0, None, 0.8, "lens", 1.2)]
    assert CAM.edge_verdict(lens, dt) == "lens"


# ---------------------------------------------------------------- copy-paste grids
def test_lattice_regular_flags_arrays_not_hand_cut_rows():
    grid = [(i * 1.66, j * 1.36) for i in range(16) for j in range(10)]
    assert WQ.lattice_regular(grid)[0]
    r = random.Random(1405)
    hand = [(x + r.uniform(-0.09, 0.09), y + r.uniform(-0.07, 0.07)) for x, y in grid]
    assert not WQ.lattice_regular(hand)[0]
    assert not WQ.lattice_regular(grid[:5])[0]                    # too few to call it a grid


# ---------------------------------------------------------------- water-station jars
def test_jar_station_rows_vary():
    K = {"jar": [3, 4, 5, 9], "shelter": [0], "basket": [1], "mould": [2], "heap": [6], "gypsum": [7]}
    for seed in range(6):
        pts = camps.features((0, 50, 0, 50), random.Random(seed), K, jars_station=3)
        assert pts
        scales = [p[6] for p in pts]
        assert max(scales) <= camps.STATION_SCALE[1] + 1e-9         # never man-high
        assert min(scales) >= camps.STATION_SCALE[0] - 1e-9
        assert len({round(s, 3) for s in scales}) > 1
        assert {p[9] for p in pts} <= set(K["jar"][:camps.STATION_VARIANTS])


# ---------------------------------------------------------------- birds
def test_wings_are_shaped_and_never_rigid():
    for side in (-1, 1):
        w = fauna.wing_points(1.3, side)
        assert len(w) >= 6 and all(i < len(w) for f in fauna.WING_FACES for i in f)
        tip = max(w, key=lambda p: abs(p[0]))
        assert abs(abs(tip[0]) - 0.65) < 1e-6 and tip[2] > 0        # span and dihedral
        chord_root = w[0][1] - w[-1][1]
        assert chord_root > 0.2                                      # a broad arm, tapering to the tip
    for glide in (True, False):
        ks = fauna.flap_keys(glide, 6)
        amp = max(a for _, a in ks) - min(a for _, a in ks)
        assert amp >= 0.15 and ks[0][1] == ks[-1][1]                 # flexes, loops seamlessly
