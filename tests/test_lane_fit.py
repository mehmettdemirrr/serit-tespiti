import numpy as np
import pytest

from lane import config, lane_fit, synthetic
from lane.lane_fit import LaneFit
from lane.pipeline import LanePipeline

SIZE = (1280, 720)
W, H = SIZE
CHECK_YS = (0, H // 2, H - 1)


def lane_binary(curve=0.0, offset=0.0, dashed=False, size=SIZE):
    """Kuş bakışında bilinen şeritlerden ikili görüntü ve gerçek katsayılar."""
    left, right = synthetic.default_lanes(size, curve=curve, offset=offset)
    bird = synthetic.make_birdseye(size, left, right, dashed=dashed)
    return (bird.max(axis=2) > 180).astype(np.uint8), left, right


def assert_close(fit_coeffs, true_coeffs, tol, ys=CHECK_YS):
    for y in ys:
        assert np.polyval(fit_coeffs, y) == pytest.approx(np.polyval(true_coeffs, y), abs=tol), y


# --- Histogram + kayan pencere (5–6 Ara) ---------------------------------------


def test_histogram_tepeleri_iki_seridin_tabanini_verir():
    binary, left, right = lane_binary()
    left_base, right_base = lane_fit.histogram_bases(binary)
    assert left_base == pytest.approx(np.polyval(left, H), abs=12)
    assert right_base == pytest.approx(np.polyval(right, H), abs=12)


def test_histogram_bos_yarida_none_doner():
    binary, _, _ = lane_binary()
    binary[:, W // 2 :] = 0
    left_base, right_base = lane_fit.histogram_bases(binary)
    assert left_base is not None and right_base is None


def test_kayan_pencere_pikselleri_dogru_seride_atar():
    binary, left, right = lane_binary(curve=0.08)
    pixels = lane_fit.sliding_window_pixels(binary)
    for (xs, ys), coeffs in ((pixels.left, left), (pixels.right, right)):
        assert len(xs) > 1000
        assert np.abs(xs - np.polyval(coeffs, ys)).max() < 20
    assert len(pixels.windows) == 2 * config.N_WINDOWS


def test_kayan_pencere_gurultulu_goruntude_de_seridi_izler():
    binary, left, right = lane_binary(curve=-0.1, dashed=True)
    rng = np.random.default_rng(1)
    binary = binary | (rng.random(binary.shape) < 0.01).astype(np.uint8)
    fit = lane_fit.fit_lanes(binary)
    assert fit.valid
    assert_close(fit.left, left, tol=10)
    assert_close(fit.right, right, tol=10)


# --- Polinom uydurma (7–8 Ara) -------------------------------------------------


def test_polinom_bilinen_parabolu_bulur():
    ys = np.arange(0, H, dtype=float)
    true = np.array([2e-4, -0.3, 400.0])
    np.testing.assert_allclose(lane_fit.fit_polynomial(np.polyval(true, ys), ys), true,
                               rtol=1e-6)


def test_polinom_az_pikselde_none_doner():
    ys = np.arange(config.MIN_PIXELS_FIT - 1, dtype=float)
    assert lane_fit.fit_polynomial(ys, ys) is None


@pytest.mark.parametrize("curve", [0.0, 0.1, -0.1])
def test_fit_lanes_duz_ve_virajli_yolda_seritleri_bulur(curve):
    binary, left, right = lane_binary(curve=curve)
    fit = lane_fit.fit_lanes(binary)
    assert isinstance(fit, LaneFit)
    assert fit.valid and fit.method == "pencere"
    assert_close(fit.left, left, tol=5)
    assert_close(fit.right, right, tol=5)


def test_fit_lanes_kesikli_cizgide_de_gecerli():
    binary, left, right = lane_binary(curve=0.05, dashed=True)
    fit = lane_fit.fit_lanes(binary)
    assert fit.valid
    assert_close(fit.right, right, tol=8)


def test_tek_serit_varsa_gecersiz_ve_eksik_taraf_none():
    binary, _, _ = lane_binary()
    binary[:, W // 2 :] = 0
    fit = lane_fit.fit_lanes(binary)
    assert not fit.valid
    assert fit.left is not None and fit.right is None
    assert "sağ" in fit.reason


# --- Kuş bakışında çizim -------------------------------------------------------


def test_draw_fit_piksel_pencere_ve_egrileri_cizer():
    binary, _, _ = lane_binary(curve=0.05)
    fit = lane_fit.fit_lanes(binary)
    vis = lane_fit.draw_fit(binary, fit)
    assert vis.shape == (H, W, 3) and vis.dtype == np.uint8
    plain = np.dstack([binary * 255] * 3)
    assert (vis != plain).any(axis=2).sum() > 5000  # renklendirilmiş pikseller
    y = H // 2
    x = int(np.polyval(fit.left, y))
    assert tuple(vis[y, x]) == config.FIT_CURVE_COLOR


def test_draw_fit_gecersizde_yalnizca_ikiliyi_gosterir():
    binary, _, _ = lane_binary()
    vis = lane_fit.draw_fit(binary, LaneFit())
    np.testing.assert_array_equal(vis, np.dstack([binary * 255] * 3))


# --- Hatta entegrasyon ---------------------------------------------------------


@pytest.mark.parametrize("shadow", [False, True])
def test_hat_yapay_kamera_karesinde_seritleri_bulur(shadow):
    sample = synthetic.make_frame(SIZE, curve=0.05, shadow=shadow, seed=4)
    result = LanePipeline(SIZE).process(sample.frame)
    assert result.fit.valid
    ys = (H // 2, 3 * H // 4, H - 1)
    assert_close(result.fit.left, sample.left, tol=15, ys=ys)
    assert_close(result.fit.right, sample.right, tol=15, ys=ys)
    assert (result.lane_vis != np.dstack([result.warped_binary * 255] * 3)).any()
