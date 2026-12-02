"""Arayüz sözleşmesi testleri.

Bu testler modüllerin *içini* değil, birbirleriyle konuştukları arayüzü denetler:
girdi/çıktı biçimi, dtype ve değer aralığı. Bir modülün gövdesi değiştiğinde
(ör. Semih geçici eşiklemeyi gerçeğiyle değiştirdiğinde) bu testler geçmeye devam etmeli.
"""

import numpy as np
import pytest

from lane import config, lane_fit, overlay, perspective, roi, threshold


def assert_binary(img, shape):
    assert img.shape == shape
    assert img.dtype == np.uint8
    assert set(np.unique(img)) <= {0, 1}


# --- config.py -----------------------------------------------------------------


@pytest.mark.parametrize(
    "points", [config.ROI_VERTICES, config.PERSPECTIVE_SRC, config.PERSPECTIVE_DST]
)
def test_config_noktalari_dort_oran_cifti(points):
    arr = np.asarray(points, dtype=float)
    assert arr.shape == (4, 2)
    assert (arr >= 0).all() and (arr <= 1).all()


def test_to_pixels_oranlari_kare_boyutuna_olcekler():
    pts = config.to_pixels(((0.5, 1.0), (0.0, 0.25)), (1280, 720))
    assert pts.dtype == np.float32
    np.testing.assert_allclose(pts, [[640, 720], [0, 180]])


# --- threshold.py (Semih) ------------------------------------------------------


def test_threshold_ikili_goruntu_dondurur(frame):
    assert_binary(threshold.threshold(frame), frame.shape[:2])


def test_threshold_parts_renk_kenar_ve_birlesim_dondurur(frame):
    parts = threshold.threshold_parts(frame)
    for img in (parts.color, parts.edges, parts.binary):
        assert_binary(img, frame.shape[:2])
    np.testing.assert_array_equal(parts.binary, threshold.threshold(frame))


# --- roi.py (Semih) ------------------------------------------------------------


def test_roi_mask_alt_orta_ici_sol_ust_disi(size):
    w, h = size
    mask = roi.roi_mask((h, w))
    assert_binary(mask, (h, w))
    assert mask[h - 1, w // 2] == 1
    assert mask[0, 0] == 0


def test_apply_roi_maske_disini_sifirlar(size):
    w, h = size
    ones = np.ones((h, w), dtype=np.uint8)
    out = roi.apply_roi(ones)
    assert_binary(out, (h, w))
    np.testing.assert_array_equal(out, roi.roi_mask((h, w)))


# --- perspective.py (Semih) ----------------------------------------------------


def test_perspektif_matrisleri_birbirinin_tersi(size):
    pt = perspective.PerspectiveTransform(size)
    assert pt.M.shape == (3, 3) and pt.Minv.shape == (3, 3)
    product = pt.M @ pt.Minv  # homografi ölçeğe kadar tanımlı: birim matrisin bir katı
    np.testing.assert_allclose(product / product[2, 2], np.eye(3), atol=1e-6)


def test_warp_kaynak_noktalari_hedef_noktalara_tasir(size):
    pt = perspective.PerspectiveTransform(size)
    src = config.to_pixels(config.PERSPECTIVE_SRC, size)
    dst = config.to_pixels(config.PERSPECTIVE_DST, size)
    homog = np.c_[src, np.ones(4)] @ pt.M.T
    np.testing.assert_allclose(homog[:, :2] / homog[:, 2:], dst, atol=1e-3)


def test_warp_unwarp_boyutu_ve_ikili_degerleri_korur(frame, size):
    pt = perspective.PerspectiveTransform(size)
    assert pt.warp(frame).shape == frame.shape
    assert pt.unwarp(frame).shape == frame.shape
    binary = (frame[:, :, 0] > 127).astype(np.uint8)
    assert_binary(pt.warp(binary), binary.shape)


# --- lane_fit.py (Mehmet) ------------------------------------------------------


def test_bos_goruntude_serit_gecersiz(size):
    w, h = size
    fit = lane_fit.fit_lanes(np.zeros((h, w), dtype=np.uint8))
    assert isinstance(fit, lane_fit.LaneFit)
    assert fit.valid is False


# --- overlay.py (Mehmet) -------------------------------------------------------


def test_gecersiz_seritte_kare_degismez(frame, size):
    pt = perspective.PerspectiveTransform(size)
    out = overlay.draw_lane(frame, lane_fit.LaneFit(), pt.Minv)
    assert out.shape == frame.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out, frame)
    assert out is not frame
