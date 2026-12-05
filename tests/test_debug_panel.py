"""debug_panel.py — Semih: 8 panelli görünüm, karşılaştırma videosu, ara çıktılar."""

import csv

import numpy as np
import pytest

from lane import config, debug_panel, synthetic, video_io
from lane.pipeline import LanePipeline

SIZE = (1280, 720)
W, H = SIZE


@pytest.fixture(scope="module")
def result():
    return LanePipeline(SIZE).process(synthetic.make_frame(SIZE, curve=0.05).frame, index=7)


def test_panel_dort_sutun_iki_satir(result):
    tw, th = debug_panel.tile_size(result.frame.shape)
    panel = debug_panel.make_panel(result)
    assert panel.shape == (2 * th, 4 * tw, 3) and panel.dtype == np.uint8
    assert tw == config.PANEL_TILE_WIDTH and th == 270


def test_panel_sekiz_kutu_ve_basliklar(result):
    images = debug_panel.panel_images(result)
    assert len(images) == 8
    assert images[0][0] == "1 Kare 7"
    assert images[-1][0].startswith("8 Sonuc: ")
    for _title, img in images:
        assert img.shape == (H, W, 3) and img.dtype == np.uint8


def test_panel_girdiyi_degistirmez(result):
    before = result.frame.copy(), result.output.copy()
    debug_panel.make_panel(result)
    np.testing.assert_array_equal(result.frame, before[0])
    np.testing.assert_array_equal(result.output, before[1])


def test_seritsiz_karede_de_panel_cizilir():
    empty = np.full((H, W, 3), 90, np.uint8)
    res = LanePipeline(SIZE).process(empty)
    assert not res.fit.valid and "bulunamad" in res.fit.reason
    assert debug_panel.make_panel(res).shape[1] == 4 * config.PANEL_TILE_WIDTH


def test_yan_yana_toplam_genislik_ve_oran():
    a = np.zeros((H, W, 3), np.uint8)
    pair = debug_panel.side_by_side(a, a)
    assert pair.shape == (540, config.COMPARE_WIDTH, 3)


def test_birlesim_renkleri():
    color = np.array([[1, 0, 1, 0]], np.uint8)
    edges = np.array([[0, 1, 1, 0]], np.uint8)
    out = debug_panel.combined_to_bgr(color, edges)
    assert tuple(out[0, 0]) == config.PANEL_COLOR_ONLY
    assert tuple(out[0, 1]) == config.PANEL_EDGE_ONLY
    assert tuple(out[0, 2]) == (255, 255, 255)
    assert tuple(out[0, 3]) == (0, 0, 0)


def test_kucultmede_ince_cizgi_kaybolmaz():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, 640] = 255  # 1 px dikey çizgi
    small = debug_panel.shrink(img, (480, 270))
    assert small.max() > 120 and small[:, :200].max() == 0


def test_turkce_karakterler_asciiye_cevrilir():
    assert debug_panel.to_ascii("sağ şerit bulunamadı, Işık") == "sag serit bulunamadi, Isik"


@pytest.fixture
def small_video(tmp_path):
    return synthetic.make_video(tmp_path / "yol.mp4", n_frames=12, size=(640, 360), fps=10)


def test_run_uc_videoyu_ve_etiket_karelerini_yazar(small_video, tmp_path):
    out = tmp_path / "cikti"
    stats, outputs = debug_panel.run(small_video, out, ara_adim=5, etiket_adim=4,
                                     progress=False)
    assert stats.frames == 12
    for name, width in (("sonuc.mp4", 640), ("panel.mp4", 4 * config.PANEL_TILE_WIDTH),
                        ("karsilastirma.mp4", config.COMPARE_WIDTH)):
        info = video_io.get_video_info(out / name)
        assert info.frame_count == 12 and info.width == width, name
    pngs = sorted(p.name for p in (out / "etiket").glob("*.png"))
    assert pngs == ["kare_000000.png", "kare_000004.png", "kare_000008.png"]
    with open(out / "etiket" / "etiketler.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert [r["kare"] for r in rows] == ["0", "4", "8"]
    assert rows[1]["saniye"] == "0.40" and rows[0]["etiket"] == ""
    assert sorted(p.name for p in (out / "ara").iterdir()) == [
        "kare_000000", "kare_000005", "kare_000010"]
    assert len(list((out / "ara" / "kare_000005").glob("*.png"))) == 9  # 8 ara çıktı + panel


def test_run_kesit_ve_kapali_ciktilar(small_video, tmp_path):
    out = tmp_path / "c"
    stats, _ = debug_panel.run(small_video, out, start_s=0.5, end_s=0.9, panel=False,
                               compare=False, etiket_adim=0, progress=False)
    assert stats.frames == 4
    assert (out / "sonuc.mp4").exists()
    assert not (out / "panel.mp4").exists() and not (out / "etiket").exists()


def test_komut_satiri_tek_kare_ve_hata(tmp_path, capsys):
    assert debug_panel._main(["--cikti", str(tmp_path)]) == 0
    assert (tmp_path / "panel.png").exists()
    assert debug_panel._main(["--input", str(tmp_path / "yok.mp4")]) == 1
    assert "bulunamadı" in capsys.readouterr().err
