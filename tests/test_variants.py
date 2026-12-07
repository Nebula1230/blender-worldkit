"""Where a frame's GPU time goes (scripts/variants.py + worldkit/render.py variant). 2026-12-07: a 70 s loop measured
32 s per final frame, 18 h, and nothing said why."""
import os
import re
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import variants as V  # noqa: E402


def test_variants_parse_with_base_first_and_refuse_unknown_names():
    assert V.parse_variants("no_volumes,fast,no_volumes+fast,fast") == ["base", "no_volumes", "fast",
                                                                       "no_volumes+fast"]
    assert V.parse_variants("") == ["base"]
    with pytest.raises(ValueError, match="no_fog"):
        V.parse_variants("fast,no_fog")


def test_render_seconds_reads_blenders_time_line():
    log = "Fra:839 Mem:3000M | Sample 128/128\nSaved: '/o/f_0839.png'\n Time: 00:31.07 (Saving: 00:00.12)\n"
    assert V.render_seconds(log) == pytest.approx(31.07)
    assert V.render_seconds(" Time: 01:02:03.50 (Saving: 00:00.10)") == pytest.approx(3723.5)
    assert V.render_seconds(" Time: 00:10.00\n Time: 00:20.00\n") == pytest.approx(20.0)     # the last frame's
    assert V.render_seconds("no render here") is None


def test_the_command_renders_the_frame_into_the_variants_folder():
    c = V.command("blender", "/o", "no_volumes+fast", 840)
    assert c[:4] == ["blender", "-b", "-y", "/o/scene.blend"]
    assert c[c.index("-o") + 1] == "/o/variants/no_volumes+fast/f_####"
    assert c.index("-o") < c.index("--python") < c.index("-a") < c.index("--")     # Blender's order
    assert c[c.index("-s") + 1] == c[c.index("-e") + 1] == "840" and c[-2:] == ["--", "device"]


def test_measure_drops_the_warm_up_and_summary_gives_the_savings():
    calls = []
    speed = {"base": 30.0, "no_volumes": 12.0, "fast": 18.0, "no_volumes+fast": None}

    def run(bl, out, v, f):
        calls.append((v, f))
        return (45.0 if len(calls) == 1 else speed[v]), "log"
    res = V.measure("bl", "/o", ["base", "no_volumes", "fast", "no_volumes+fast"], [839, 840], run=run)
    assert calls[0] == ("base", 839) and calls[1] == ("base", 839)                 # warm-up, then measured
    assert res["base"] == {839: 30.0, 840: 30.0}                                    # the 45 s warm-up dropped
    text, rows = V.summary(res, [839, 840])
    assert "| no_volumes | 12.0 | 0.40x | 60 % | - |" in text
    assert "| fast | 18.0 | 0.60x | 40 % | - |" in text
    assert "| no_volumes+fast | failed |" in text and rows["no_volumes+fast"] is None
    text, _ = V.summary(res, [839, 840], {"base": 80.0, "no_volumes": 20.0, "fast": 82.0})
    assert "| no_volumes | 12.0 | 0.40x | 60 % | -75 % **changed the picture" in text        # black rooms
    assert "| fast | 18.0 | 0.60x | 40 % | +2 % |" in text


def test_main_refuses_an_unbuilt_shot(tmp_path):
    with pytest.raises(SystemExit, match="scene.blend"):
        V.main([str(tmp_path), "--frames", "1"])


def test_render_py_knows_every_variant_and_the_probe_runs_them():
    src = open(os.path.join(REPO, "worldkit", "render.py")).read()
    body = src[src.index("def variant(sc, spec):"):src.index("def look_pass(sc):")]
    handled = set(re.findall(r'v == "(\w+)"', body)) | {"base"}
    assert handled == set(V.VARIANTS)
    assert 'variant(sc, os.environ["WORLDKIT_RENDER_VARIANT"])' in src
    sh = open(os.path.join(REPO, "scripts", "render_scene.sh")).read()
    assert "WORLDKIT_PROBE_VARIANTS" in sh and "scripts/variants.py" in sh


def test_brightness_reads_the_variant_frames(tmp_path):
    np = pytest.importorskip("numpy")
    d = tmp_path / "variants" / "base"
    d.mkdir(parents=True)
    img = np.full((8, 8, 3), 100, np.uint8)
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("no PIL to write the test image")
    Image.fromarray(img).save(d / "f_0001.png")
    assert V.brightness(str(tmp_path), "base", [1]) == pytest.approx(100, abs=1)
    assert V.brightness(str(tmp_path), "fast", [1]) is None
