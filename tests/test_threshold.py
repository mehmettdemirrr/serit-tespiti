"""threshold.py — Semih. Biçim testleri test_sozlesme.py'de; burada yöntemin davranışı."""

import numpy as np
import pytest

from lane import config, roi, synthetic, threshold
from lane.perspective import PerspectiveTransform

SIZE = (1280, 720)
W, H = SIZE


def flat(gray=100):
    return np.full((H, W, 3), gray, dtype=np.uint8)


def camera_x(pt, coeffs, ys):
    """Kuş bakışındaki şerit eğrisinin kamera görünümündeki noktaları."""
    bird = np.column_stack([np.polyval(coeffs, ys), ys])
    return pt.unwarp_points(bird)


def hits(binary, points, half=12):
    """Noktaların kaçının ±half piksel yatay komşuluğunda ikili piksel var?"""
    found = [binary[int(y), max(0, int(x) - half): int(x) + half].any() for x, y in points]
    return np.mean(found)


def test_tekduze_karede_hicbir_sey_bulunmaz():
    parts = threshold.threshold_parts(flat())
    assert parts.binary.sum() == 0


def test_dar_parlak_serit_cizgi_genis_parlak_zemin_degil():
    img = flat(100)
    img[:, 300:320] = 220  # 20 px çizgi
    img[:, 700:1100] = 200  # 400 px açık renkli zemin (ör. beton yama)
    parts = threshold.threshold_parts(img)
    assert parts.color[:, 300:320].mean() > 0.9
    assert parts.color[:, 760:1040].sum() == 0  # zeminin içi çizgi sayılmaz
    assert parts.edges[:, 650:1150].sum() == 0  # zeminin tek kenarları da atılır
    assert parts.edges[:, 290:330].any()  # çizginin çift kenarı kalır


def test_gölge_siniri_kenar_sayilmaz():
    img = flat(100)
    img[:, 640:] = 45  # dikey gölge sınırı
    img[400:, :] = np.where(np.arange(W)[None, :, None] < 640, 100, 45)
    parts = threshold.threshold_parts(img)
    assert parts.binary.sum() == 0


def test_yatay_kenar_yon_elemesiyle_atilir(monkeypatch):
    monkeypatch.setattr(config, "EDGE_REQUIRE_PAIR", False)
    img = flat(100)
    img[360:, :] = 160  # yatay sınır (ör. yol eki)
    assert threshold.threshold_parts(img).edges.sum() == 0


def test_sari_cizgi_renkten_bulunur():
    img = flat(110)
    img[:, 500:525] = (0, 190, 230)  # BGR sarı
    parts = threshold.threshold_parts(img)
    assert parts.color[:, 500:525].mean() > 0.9
    assert parts.color[:, :480].sum() == 0


@pytest.mark.parametrize("shadow", [False, True])
def test_yapay_karede_iki_serit_de_bulunur(shadow):
    sample = synthetic.make_frame(SIZE, curve=0.05, dashed=False, shadow=shadow)
    binary = threshold.threshold(sample.frame)
    pt = PerspectiveTransform(SIZE)
    ys = np.linspace(0.05 * H, H - 1, 30)
    for coeffs in (sample.left, sample.right):
        assert hits(binary, camera_x(pt, coeffs, ys)) > 0.9


def test_golgeli_karede_yol_uzerinde_sahte_piksel_az():
    sample = synthetic.make_frame(SIZE, curve=0.05, dashed=False, shadow=True)
    pt = PerspectiveTransform(SIZE)
    warped = pt.warp(roi.apply_roi(threshold.threshold(sample.frame)))
    ys = np.arange(H)[:, None]
    xs = np.arange(W)[None, :]
    near = np.zeros((H, W), bool)
    for coeffs in (sample.left, sample.right):
        near |= np.abs(xs - np.polyval(coeffs, ys)) < 0.03 * W
    road = np.zeros((H, W), bool)
    road[:, int(0.2 * W): int(0.8 * W)] = True
    false_px = warped[road & ~near].mean()
    assert false_px < 0.005


def test_canny_secenegi_de_ikili_doner(monkeypatch):
    monkeypatch.setattr(config, "EDGE_METHOD", "canny")
    sample = synthetic.make_frame(SIZE, dashed=False)
    parts = threshold.threshold_parts(sample.frame)
    assert set(np.unique(parts.edges)) <= {0, 1} and parts.edges.any()


def test_bilinmeyen_kenar_yontemi_hata_verir(monkeypatch):
    monkeypatch.setattr(config, "EDGE_METHOD", "laplace")
    with pytest.raises(ValueError):
        threshold.threshold(flat())


def test_girdi_karesi_degismez():
    frame = synthetic.make_frame(SIZE, shadow=True).frame
    before = frame.copy()
    threshold.threshold_parts(frame)
    np.testing.assert_array_equal(frame, before)


def test_onizleme_ve_config_satirlari():
    frame = synthetic.make_frame((640, 360)).frame
    assert threshold.preview(frame).shape == (360, 640, 3)
    ns = {}
    exec(threshold.config_lines(), ns)
    for name in threshold.TUNABLE:
        assert ns[name] == getattr(config, name)
