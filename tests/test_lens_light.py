"""Light, lens and continuity guards (pure Python: no Blender): the sky's mood rules, a smooth timelapse sun and
the strobe detector, physically plausible depth of field, and the in-camera overlap comparison."""
import math

from worldkit import camera as CAM
from worldkit import sceneqa as QA
from worldkit import sky as SKY

# measured Poly Haven analyses (worldkit.sky.analyse, 1k): the "summit" shot asked golden_hour at 18 deg
TABLE_MOUNTAIN_1 = dict(el=12.8, sun_irr=2.41, sky_irr=0.82, sun_rgb=[1.0, 0.87, 0.58], has_sun=True, cover=0.49)
SYFERFONTEIN_18D = dict(el=18.5, sun_irr=9.07, sky_irr=1.92, sun_rgb=[1.0, 0.87, 0.54], has_sun=True, cover=0.0)
KLOOFENDAL_38D = dict(el=37.8, sun_irr=2.11, sky_irr=1.77, sun_rgb=[1.0, 0.95, 0.85], has_sun=True, cover=0.39)


def test_cloudy_sky_breaks_golden_hour():
    assert SKY.mood_problems(TABLE_MOUNTAIN_1, "golden_hour")            # cloud cover 0.49 > 0.30
    assert SKY.mood_problems(SYFERFONTEIN_18D, "golden_hour") == []
    assert SKY.score(SYFERFONTEIN_18D, "golden_hour", 18) < SKY.score(TABLE_MOUNTAIN_1, "golden_hour", 18)
    assert SKY.mood_problems(KLOOFENDAL_38D, "noon") == []               # partly cloudy is fine at noon
    assert SKY.mood_problems(SYFERFONTEIN_18D, "overcast")               # a clear sky is not overcast


def test_every_mood_has_rules_and_clear_golden_skies():
    assert set(SKY.MOOD_RULES) == set(SKY.MOODS)
    assert "syferfontein_18d_clear_puresky" in SKY.MOODS["golden_hour"]


def test_timelapse_arc_is_monotonic_and_smooth():
    fps, n = 30, 300
    els = [SKY.arc(i / (n - 1), (120, 50), (250, 5))[1] for i in range(n)]
    assert all(b <= a + 1e-9 for a, b in zip(els, els[1:]))            # day to dusk: never back up
    assert SKY.strobe(els, fps)["problems"] == []
    az = [SKY.arc(i / (n - 1), (350, 30), (20, 10))[0] for i in range(n)]
    assert max(abs(((b - a + 180) % 360) - 180) for a, b in zip(az, az[1:])) < 1.0   # the short way round


def test_strobe_catches_a_day_night_loop():
    # the old F timelapse: elevation 31 + 27 sin(phase), one cycle every 2 s, over 10 s
    els = [31 + 27 * math.sin((f / 30.0) / 2.0 * 2 * math.pi - 1.25 * math.pi) for f in range(300)]
    st = SKY.strobe(els, 30)
    assert st["reversals"] >= 8 and st["problems"]


def test_deep_focus_for_far_subjects():
    # 24 mm, f/2 focused 200 m away: the horizon must stay sharp (well under 2 px at 1920)
    assert CAM.dof_blur_px(24, 2.0, 200.0, float("inf")) < 2.0
    # 24 mm focused 20 m away at f/0.5 (an unphysical aperture): min_fstop closes it
    n = CAM.min_fstop(24, 20.0)
    assert n >= CAM.DOF_RULE["min_fstop"]
    assert CAM.dof_blur_px(24, n, 20.0, float("inf")) <= CAM.DOF_RULE["max_px"] + 1e-6
    assert CAM.dof_blur_px(24, 0.5, 20.0, float("inf")) > CAM.DOF_RULE["max_px"]
    # close-ups keep their shallow focus: 40 mm at f/4 on a mark 1.5 m away blurs the background
    assert CAM.min_fstop(40, 1.5) == CAM.DOF_RULE["min_fstop"]
    assert CAM.dof_blur_px(40, 4.0, 1.5, float("inf")) > 10


def _cams(offset=0.0, start=0, n=30):
    return {str(f): [f * 1.0 + offset, -60.0, 120.0, 0.0, 1.0, 0.0, 40.0] for f in range(start, start + n)}


def test_in_camera_overlap_must_match():
    a, b = {"camera": _cams()}, {"camera": _cams(start=20)}
    r = QA.compare_cameras(a, b)
    assert r["ok"] and r["frames"] == [20, 29]
    r = QA.compare_cameras(a, {"camera": _cams(offset=3.0, start=20)})
    assert not r["ok"] and r["pos_max"] == 3.0


def test_fit_frames_every_point():
    eye = (455.0, 256.0, 22.0)
    pts = [(-115.0, -115.0, 0.0), (115.0, -115.0, 0.0), (-115.0, 115.0, 0.0), (115.0, 115.0, 0.0), (0.0, 0.0, 70.0),
           (326.0, 212.0, 1.0)]                                     # a pyramid's base and apex, and a quay
    tgt, lens, ok = CAM.fit(eye, pts, margin=0.08)
    assert ok and 14.0 <= lens <= 60.0
    for p in pts:
        x, y = CAM.project(eye, tgt, lens, p)[:2]                   # 0..1 from the top-left
        assert 0.08 - 1e-3 <= x <= 0.92 + 1e-3 and 0.08 - 1e-3 <= y <= 0.92 + 1e-3
    tgt, lens2, ok2 = CAM.fit(eye, pts, lens=80.0)                  # a long lens cannot hold them all
    assert lens2 == 80.0 and not ok2


def test_horizon_position():
    assert abs(QA.horizon_y((0, 1, 0), 28) - 0.5) < 1e-9                      # level camera: mid-frame
    assert QA.horizon_y((0, 1, -0.4), 28) > 0.75                               # looking down: horizon high
    rows = [[0, 0, 2, 0, 1, -0.02, 28]] * 10
    assert QA.horizon_centred(rows)[0]
    assert not QA.horizon_centred([[0, 0, 8, 0, 1, -0.4, 28]] * 10)[0]


def test_hazy_sun_does_not_wash_out_the_frame():
    st, fill, capped = SKY.strength_for(KLOOFENDAL_38D, 8.0)            # hazy sun: clouds would get x3.8
    assert capped and abs(fill - SKY.MAX_FILL) < 1e-9 and st < 8.0 / KLOOFENDAL_38D["sun_irr"]
    st, fill, capped = SKY.strength_for(SYFERFONTEIN_18D, 7.0)          # a clear sky keeps its calibration
    assert not capped and abs(st - 7.0 / SYFERFONTEIN_18D["sun_irr"]) < 1e-9


def test_motion_blur_mode_by_quality():
    assert CAM.motion_blur_mode("gpu_guide") == "post" and CAM.motion_blur_mode("gpu_final") == "render"
    assert CAM.motion_blur_mode("gpu_final", "post") == "post" and CAM.motion_blur_mode("gpu_guide", True) == "render"
    assert CAM.motion_blur_mode("gpu_guide", False) == "off"


def test_shutter_eases_instead_of_pumping():
    # the pyramid's shot E keyed 0.13 next to 0.5 on adjacent frames; the eased curve stays under every limit and
    # never moves more than (base - lowest) / ramp per frame
    frames = range(100)
    need = {40: 0.13, 41: 0.2, 70: 0.3}
    c = CAM.smooth_shutter(need, frames, 0.5, ramp=8)
    assert all(c[f] <= v + 1e-9 for f, v in need.items())
    assert max(abs(c[f] - c[f - 1]) for f in range(1, 100)) <= (0.5 - 0.13) / 8 + 1e-9
    assert c[0] == 0.5 and c[99] == 0.5 and c[40] == 0.13
    assert CAM.smooth_shutter({}, frames, 0.5) == {f: 0.5 for f in frames}


def test_sensor_span_follows_blender():
    class D:
        sensor_width, sensor_height = 36.0, 24.0
    d = D()
    d.sensor_fit = "AUTO"
    assert CAM.sensor_span(d, 1080, 1920) == (36.0, 1920) and CAM.sensor_span(d, 1920, 1080) == (36.0, 1920)
    d.sensor_fit = "VERTICAL"
    assert CAM.sensor_span(d, 1080, 1920) == (24.0, 1920)
    d.sensor_fit = "HORIZONTAL"
    assert CAM.sensor_span(d, 1080, 1920) == (36.0, 1080)
