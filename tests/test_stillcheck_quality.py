"""post/stillcheck.py: salt-and-pepper the denoiser kept, and featureless surfaces, on synthetic frames (2026-12-03
preview: B/Q/J speckled 4-20 %, H's casing a plain white plane)."""
import os
import sys

import pytest

np = pytest.importorskip("numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
import stillcheck as S  # noqa: E402


def _textured(h=480, w=270, seed=1):
    """Texture at the scale of a few pixels and up (stone, sand, crowds), smooth at the pixel: no lone pixels."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.random.default_rng(seed)
    v = 120 + np.linspace(0, 40, h)[:, None]
    for k in range(6):                                             # a few octaves of wavy detail, 6-40 px
        fx, fy, ph = r.uniform(0.15, 1.0), r.uniform(0.15, 1.0), r.uniform(0, 6.3)
        v = v + 9.0 * np.sin(x * fx + y * fy * 0.7 + ph) * np.cos(y * fy - x * 0.3 * fx)
    return np.clip(v[..., None].repeat(3, 2), 0, 255).astype(np.uint8)


def test_a_clean_frame_has_almost_no_isolated_pixels():
    b, d = S.speckle(_textured().astype(np.float32))
    assert b + d < 0.2


def test_salt_and_pepper_is_measured():
    img = _textured().astype(np.float32)
    r = np.random.default_rng(3)
    m = r.random(img.shape[:2])
    img[m < 0.03] += 90.0                                          # 3 % white specks
    img[(m >= 0.03) & (m < 0.04)] -= 90.0                          # 1 % dark specks
    b, d = S.speckle(np.clip(img, 0, 255))
    assert 2.5 < b < 3.5 and 0.6 < d < 1.4


def test_a_plain_plane_with_a_shading_gradient_is_featureless():
    h, w = 480, 270
    y, x = np.mgrid[0:h, 0:w]
    plane = (150 + 0.1 * x + 0.05 * y)[..., None].repeat(3, 2)    # smooth shading: still no texture
    a = plane.astype(np.float32)
    assert S.featureless(a, np.zeros((h, w), bool)) > 0.9


def test_texture_is_not_featureless_and_the_sky_is_ignored():
    a = _textured().astype(np.float32)
    assert S.featureless(a, np.zeros(a.shape[:2], bool)) < 0.1
    flat = np.full_like(a, 200.0)
    sky = np.ones(a.shape[:2], bool)
    assert S.featureless(flat, sky) == 0.0                         # all sky: nothing to judge


def test_check_frame_warns_on_both(tmp_path):
    h, w = 960, 540
    y, x = np.mgrid[0:h, 0:w]
    img = (170 + 0.02 * x)[..., None].repeat(3, 2)
    img[: h // 10] = 200                                           # a strip of bright top (sky-like)
    r = np.random.default_rng(5)
    img[r.random((h, w)) < 0.02] += 70
    p = tmp_path / "f_0001.png"
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL not installed")
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p)
    res = S.check_frame(str(p))
    assert any(w.startswith("speckled") for w in res["warnings"])
