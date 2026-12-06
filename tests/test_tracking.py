import numpy as np
import pytest

from lane import config, lane_fit, synthetic
from lane.lane_fit import LaneFit, LaneTracker
from lane.pipeline import LanePipeline

SIZE = (1280, 720)
W, H = SIZE


def lane_binary(curve=0.0, offset=0.0, dashed=False, left=None, right=None):
    if left is None:
        left, right = synthetic.default_lanes(SIZE, curve=curve, offset=offset)
    bird = synthetic.make_birdseye(SIZE, left, right, dashed=dashed)
    return (bird.max(axis=2) > 180).astype(np.uint8), left, right


def bottom_x(coeffs):
    return np.polyval(coeffs, H - 1)


# --- Önceki kareye göre arama (10–12 Ara) --------------------------------------


def test_onceki_egri_verilirse_onun_cevresinde_arar():
    binary, left, right = lane_binary(curve=0.08, dashed=True)
    prev = LaneFit(left=left, right=right, valid=True, method="pencere")
    fit = lane_fit.fit_lanes(binary, prev=prev)
    assert fit.valid and fit.method == "onceki"
    assert fit.windows == []
    for y in (0, H // 2, H - 1):
        assert np.polyval(fit.left, y) == pytest.approx(np.polyval(left, y), abs=5)


def test_onceki_egri_tutmazsa_kayan_pencereye_doner():
    binary, left, right = lane_binary()
    shift = np.array([0, 0, 300.0])
    prev = LaneFit(left=left + shift, right=right + shift, valid=True, method="pencere")
    fit = lane_fit.fit_lanes(binary, prev=prev)
    assert fit.valid and fit.method == "pencere"
    assert bottom_x(fit.left) == pytest.approx(bottom_x(left), abs=5)


# --- Hatalı kare kontrolü ------------------------------------------------------


def test_serit_genisligi_beklenenden_farkliysa_gecersiz():
    left, _ = synthetic.default_lanes(SIZE)
    narrow = left + np.array([0, 0, 0.25 * W])  # beklenen genişliğin yarısı
    binary, _, _ = lane_binary(left=left, right=narrow)
    binary[:, : W // 4 - 60] = 0  # histogram sol tepeyi sol çizgide bulsun
    fit = lane_fit.fit_lanes(binary)
    assert not fit.valid
    assert "genişliği" in fit.reason


def test_paralel_olmayan_seritler_gecersiz():
    left, right = synthetic.default_lanes(SIZE)
    converging = synthetic.lane_coeffs(bottom_x(right), -0.25 * W, H)  # üstte sola kapanır
    binary, _, _ = lane_binary(left=left, right=converging)
    fit = lane_fit.fit_lanes(binary)
    assert not fit.valid
    assert "genişliği" in fit.reason


# --- Kareler arası yumuşatma ve takip ------------------------------------------


def test_takipci_ilk_karede_pencere_sonra_onceki_kareyi_kullanir():
    tracker = LaneTracker()
    binary, _, _ = lane_binary(curve=0.05)
    assert tracker.update(binary).method == "pencere"
    assert tracker.update(binary).method == "onceki"


def test_yumusatma_kareden_kareye_titremeyi_azaltir():
    tracker = LaneTracker()
    d = 0.006
    base = bottom_x(synthetic.default_lanes(SIZE)[0])
    for offset in (0, d, -d, d, -d):
        binary, left, _ = lane_binary(offset=offset)
        fit = tracker.update(binary)
    raw_error = abs(bottom_x(left) - base)
    smooth_error = abs(bottom_x(fit.left) - base)
    assert smooth_error < raw_error / 3


def test_hatali_karede_onceki_sonuc_takip_olarak_kullanilir():
    tracker = LaneTracker()
    binary, left, _ = lane_binary()
    for _ in range(3):
        good = tracker.update(binary)
    fit = tracker.update(np.zeros_like(binary))
    assert fit.valid and fit.method == "takip"
    np.testing.assert_allclose(fit.left, good.left)
    assert fit.reason  # neden kaydedilir


def test_cok_sayida_hatali_kareden_sonra_serit_kaybolur_ve_bastan_aranir():
    tracker = LaneTracker()
    binary, _, _ = lane_binary()
    tracker.update(binary)
    empty = np.zeros_like(binary)
    fits = [tracker.update(empty) for _ in range(config.MAX_LOST_FRAMES)]
    assert all(f.method == "takip" for f in fits[:-1])
    assert not fits[-1].valid and fits[-1].method == "yok"
    assert tracker.update(binary).method == "pencere"


def test_ani_sicrama_reddedilir():
    tracker = LaneTracker()
    binary, left, _ = lane_binary()
    for _ in range(3):
        tracker.update(binary)
    jumped, _, _ = lane_binary(offset=0.15)  # iyi biçimli ama 190 px kaymış
    fit = tracker.update(jumped)
    assert fit.method == "takip"
    assert bottom_x(fit.left) == pytest.approx(bottom_x(left), abs=5)
    assert "sıçrama" in fit.reason


# --- Hatta entegrasyon ---------------------------------------------------------


def test_hat_karanlik_karede_seridi_takip_ile_boyamaya_devam_eder():
    pipe = LanePipeline(SIZE)
    sample = synthetic.make_frame(SIZE, curve=0.03, seed=5)
    for _ in range(3):
        pipe.process(sample.frame)
    dark = np.zeros_like(sample.frame)
    result = pipe.process(dark)
    assert result.fit.valid and result.fit.method == "takip"
    assert result.output[H - 40].any()  # karanlık karede de şerit alanı boyandı


def test_hat_yapay_videoda_her_karede_seridi_bulur():
    pipe = LanePipeline(SIZE)
    errors = []
    for i in range(24):
        sample = synthetic.make_frame(SIZE, curve=0.08 * np.sin(i / 4), dash_phase=0.15 * i,
                                      shadow=8 <= i < 14, seed=i)
        fit = pipe.process(sample.frame).fit
        assert fit.valid, i
        errors.append(abs(bottom_x(fit.left) - bottom_x(sample.left)))
    assert np.mean(errors) < 10
