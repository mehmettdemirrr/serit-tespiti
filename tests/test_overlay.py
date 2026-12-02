import numpy as np
import pytest

from lane import config, overlay, synthetic
from lane.lane_fit import LaneFit
from lane.perspective import PerspectiveTransform

SIZE = (1280, 720)
W, H = SIZE


@pytest.fixture
def sample():
    return synthetic.make_frame(SIZE, curve=0.05, seed=2)


@pytest.fixture
def minv():
    return PerspectiveTransform(SIZE).Minv


def camera_point(x, y):
    """Kuş bakışındaki (x, y) noktasının kamera görüntüsündeki pikseli."""
    pt = PerspectiveTransform(SIZE)
    p = pt.Minv @ np.array([x, y, 1.0])
    return int(round(p[0] / p[2])), int(round(p[1] / p[2]))


def true_fit(sample):
    return LaneFit(left=sample.left, right=sample.right, valid=True, method="pencere")


def test_seritler_arasi_yesile_boyanir(sample, minv):
    out = overlay.draw_lane(sample.frame, true_fit(sample), minv)
    y = H - 40
    mid = (np.polyval(sample.left, y) + np.polyval(sample.right, y)) / 2
    cx, cy = camera_point(mid, y)
    before, after = sample.frame[cy, cx].astype(int), out[cy, cx].astype(int)
    assert after[1] - before[1] > 20  # yeşil arttı
    assert after[2] < before[2]  # kırmızı azaldı


def test_serit_disi_ve_gokyuzu_degismez(sample, minv):
    out = overlay.draw_lane(sample.frame, true_fit(sample), minv)
    np.testing.assert_array_equal(out[: H // 2], sample.frame[: H // 2])  # gökyüzü
    np.testing.assert_array_equal(out[H - 5, :20], sample.frame[H - 5, :20])  # yol kenarı


def test_serit_cizgileri_renklendirilir(sample, minv):
    out = overlay.draw_lane(sample.frame, true_fit(sample), minv)
    y = H - 40
    lx, ly = camera_point(np.polyval(sample.left, y), y)
    rx, ry = camera_point(np.polyval(sample.right, y), y)
    b, g, r = out[ly, lx].astype(int)
    assert r > g and r > b  # sol çizgi kırmızı
    b, g, r = out[ry, rx].astype(int)
    assert b > g and b > r  # sağ çizgi mavi


def test_girdi_karesi_degismez(sample, minv):
    before = sample.frame.copy()
    overlay.draw_lane(sample.frame, true_fit(sample), minv)
    np.testing.assert_array_equal(sample.frame, before)


def test_draw_status_sol_ust_koseye_yazar(sample):
    out = overlay.draw_status(sample.frame, ["serit: pencere"])
    assert out.shape == sample.frame.shape
    assert (out[:60, :300] != sample.frame[:60, :300]).any()
    np.testing.assert_array_equal(out[H // 2 :], sample.frame[H // 2 :])
    assert out is not sample.frame
