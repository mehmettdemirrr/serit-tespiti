"""perspective.py — Semih. Sözleşme testleri test_sozlesme.py'de; burada yardımcılar."""

import numpy as np
import pytest

from lane import config, perspective, synthetic
from lane.perspective import PerspectiveTransform

SIZE = (1280, 720)
W, H = SIZE


def test_noktalar_dizi_olarak_da_verilebilir():
    src = np.array(config.PERSPECTIVE_SRC)
    dst = np.array(config.PERSPECTIVE_DST)
    pt = PerspectiveTransform(SIZE, src=src, dst=dst)
    np.testing.assert_allclose(pt.M, PerspectiveTransform(SIZE).M)


def test_nokta_donusumu_gidip_geri_gelir():
    pt = PerspectiveTransform(SIZE)
    np.testing.assert_allclose(pt.warp_points(pt.src), pt.dst, atol=1e-3)
    pts = np.array([[400.0, 700.0], [640.0, 500.0], [900.0, 650.0]])
    np.testing.assert_allclose(pt.unwarp_points(pt.warp_points(pts)), pts, atol=1e-2)


def test_draw_quad_girdiyi_degistirmez():
    img = np.zeros((H, W, 3), np.uint8)
    out = perspective.draw_quad(img, PerspectiveTransform(SIZE).src, (255, 0, 255))
    assert img.sum() == 0 and out.sum() > 0


def test_cizgilerden_yamuk_cizgiler_uzerine_oturur():
    # Sol çizgi (200, 720)–(580, 460), sağ çizgi (1100, 720)–(700, 460)
    left = ((200, 720), (580, 460))
    right = ((1100, 720), (700, 460))
    src = perspective.src_from_lines(left, right, SIZE, y_top=460 / 720)
    lt, rt, rb, lb = config.to_pixels(src, SIZE)
    assert lt == pytest.approx((580, 460), abs=1)
    assert rt == pytest.approx((700, 460), abs=1)
    assert rb == pytest.approx((1100, 720), abs=1)
    assert lb == pytest.approx((200, 720), abs=1)


def test_cizgi_noktalari_ayni_satirdaysa_ya_da_sira_tersse_hata():
    with pytest.raises(ValueError):
        perspective.src_from_lines(((0, 700), (100, 700)), ((900, 700), (800, 500)), SIZE)
    with pytest.raises(ValueError):  # önce sağ çizgiye tıklanmış
        perspective.src_from_lines(((1100, 720), (700, 460)), ((200, 720), (580, 460)), SIZE)


def test_config_satiri_geri_okunabilir():
    line = perspective.format_config(config.PERSPECTIVE_SRC)
    ns = {}
    exec(line, ns)
    np.testing.assert_allclose(ns["PERSPECTIVE_SRC"], config.PERSPECTIVE_SRC, atol=1e-3)


def line_pixels(frame):
    """Yapay karede beyaz ve sarı çizgi pikselleri (gök hariç), 0/1."""
    b, g, r = (frame[:, :, i].astype(int) for i in range(3))
    white = frame.min(axis=2) > 180
    yellow = (r > 180) & (b < 80)
    return (white | yellow).astype(np.uint8)


def test_duz_yolda_kus_bakisinda_cizgiler_dikey_ve_genislik_dogru():
    pt = PerspectiveTransform(SIZE)
    frame = synthetic.make_frame(SIZE, dashed=False).frame
    report = perspective.measure_straightness(pt.warp(line_pixels(frame)))
    assert report.max_tilt < 0.02 * W
    assert report.width_error < 0.05
    assert "UYGUN" in report.summary()


def test_kayik_noktalar_kontrolde_yakalanir():
    frame = synthetic.make_frame(SIZE, dashed=False).frame
    lt, rt, rb, lb = config.PERSPECTIVE_SRC
    wrong = ((lt[0] - 0.03, lt[1]), (rt[0] + 0.03, rt[1]), rb, lb)  # üst kenar fazla geniş
    pt = PerspectiveTransform(SIZE, src=wrong)
    report = perspective.measure_straightness(pt.warp(line_pixels(frame)))
    assert "AYAR GEREK" in report.summary()


def test_resim_dosyasi_turkce_yoldan_okunur(tmp_path):
    from lane.video_io import save_image

    img = synthetic.make_frame((320, 180)).frame
    path = save_image(tmp_path / "düz_yol_şerit.png", img)
    np.testing.assert_array_equal(perspective.load_frame(path), img)


def test_ust_secenegi_yalnizca_sec_komutunda(capsys):
    with pytest.raises(SystemExit):
        perspective._main(["kontrol", "x.png", "--ust", "0.6"])
    assert "--ust" in capsys.readouterr().err
