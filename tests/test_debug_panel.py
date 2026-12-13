"""debug_panel.py — Semih: 8 panelli görünüm, karşılaştırma videosu, ara çıktılar."""

import csv
import os

import cv2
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
    tiles = debug_panel.panel_tiles(result)
    tw, th = debug_panel.tile_size(result.frame.shape)
    assert len(tiles) == 8
    assert tiles[0][0] == "1 Kare 7"
    assert tiles[-1][0].startswith("8 Sonuc: ")
    for _title, img in tiles:
        assert img.shape == (th, tw, 3) and img.dtype == np.uint8


def test_sekizinci_kutunun_basligi_altta_durum_yazisi_kapanmaz(result):
    tw, th = debug_panel.tile_size(result.frame.shape)
    panel = debug_panel.make_panel(result)
    tile8 = panel[th:, 3 * tw:]
    plain = debug_panel.panel_tiles(result)[7][1]
    np.testing.assert_array_equal(tile8[:40], plain[:40])  # üst: hattın "serit: ..." yazısı
    assert not np.array_equal(tile8[-20:], plain[-20:])  # alt: başlık bandı
    tile1 = panel[:th, :tw]
    assert not np.array_equal(tile1[:20], debug_panel.panel_tiles(result)[0][1][:20])


def test_kucultme_eski_float_yontemiyle_ayni_sonucu_verir():
    rng = np.random.default_rng(0)
    img = (rng.random((H, W)) > 0.97).astype(np.uint8) * 255
    fast = debug_panel.shrink(img, (480, 270)).astype(int)
    small = cv2.resize(img.astype(np.float32) / 255, (480, 270), interpolation=cv2.INTER_AREA)
    slow = np.rint(255 * np.sqrt(small)).astype(int)
    assert np.abs(fast - slow).max() <= 8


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
    assert debug_panel.to_ascii("şerit genişliği 246–553 px → yok") == (
        "serit genisligi 246-553 px -> yok")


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


@pytest.mark.parametrize("args", [
    ["--input", "yok.png"],  # olmayan resim
    ["--input", "yok.mp4", "--kare", "3"],  # olmayan video, tek kare modu
])
def test_tek_kare_modunda_hata_mesaji_traceback_degil(tmp_path, capsys, args):
    args = [str(tmp_path / a) if a.startswith("yok") else a for a in args]
    assert debug_panel._main(args + ["--cikti", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Hata: ") and "Traceback" not in err


def test_tek_kare_modunda_videoda_olmayan_kare(small_video, tmp_path, capsys):
    assert debug_panel._main(["--input", str(small_video), "--kare", "999",
                              "--cikti", str(tmp_path)]) == 1
    assert "kare yok" in capsys.readouterr().err


# --- etiketler.csv tekrar çalıştırmada korunur ---------------------------------------


def read_rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def write_rows(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def run_labels(video, out, **kw):
    kw.setdefault("etiket_adim", 4)
    return debug_panel.run(video, out, panel=False, compare=False, progress=False, **kw)


def test_tekrar_calistirinca_etiket_ve_not_korunur(small_video, tmp_path):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    rows = read_rows(path)
    rows[1]["etiket"], rows[1]["not"] = "dogru", "gölgede de iyi"
    rows[2]["etiket"] = "kismen"
    write_rows(path, rows, list(rows[0]))

    _, outputs = run_labels(small_video, out)
    again = read_rows(path)
    assert [r["kare"] for r in again] == ["0", "4", "8"]
    assert (again[1]["etiket"], again[1]["not"]) == ("dogru", "gölgede de iyi")
    assert again[2]["etiket"] == "kismen" and again[0]["etiket"] == ""
    assert outputs.labels.preserved == 2
    assert any("2 karenin" in m for m in outputs.messages)
    assert not list(path.parent.glob("*.tmp"))


def test_baska_aralik_calistirilinca_disaridaki_satirlar_ve_ek_sutun_kalir(small_video,
                                                                           tmp_path):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    rows = read_rows(path)
    for r in rows:
        r["etiket"], r["kontrol_eden"] = "dogru", "Mehmet"  # Excel'de eklenen sütun
    write_rows(path, rows, list(rows[0]))

    run_labels(small_video, out, start_s=0.4, end_s=0.9)  # yalnız kare 4–8
    again = read_rows(path)
    assert [r["kare"] for r in again] == ["0", "4", "8"]  # 0 bu çalıştırmada yoktu, kaldı
    assert all(r["etiket"] == "dogru" and r["kontrol_eden"] == "Mehmet" for r in again)


def test_okunamayan_tabloya_dokunulmaz(small_video, tmp_path):
    out = tmp_path / "c"
    path = out / "etiket" / "etiketler.csv"
    path.parent.mkdir(parents=True)
    path.write_text("bu bir etiket tablosu degil\n1,2,3\n", encoding="utf-8")
    before = path.read_bytes()

    _, outputs = run_labels(small_video, out)
    assert path.read_bytes() == before
    assert outputs.labels.target.name == "etiketler_yeni.csv"
    assert len(read_rows(outputs.labels.target)) == 3
    assert any("dokunulmadı" in m for m in outputs.messages)


def test_tablo_excelde_acikken_yeni_dosyaya_yazilir(small_video, tmp_path, monkeypatch):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    rows = read_rows(path)
    rows[0]["etiket"] = "hatali"
    write_rows(path, rows, list(rows[0]))
    before = path.read_bytes()

    real_replace = debug_panel.os.replace

    def locked(src, dst):  # Windows'ta Excel'in açık tuttuğu dosya
        if str(dst).endswith("etiketler.csv"):
            raise PermissionError(13, "Permission denied")
        return real_replace(src, dst)

    monkeypatch.setattr(debug_panel.os, "replace", locked)
    _, outputs = run_labels(small_video, out)
    assert path.read_bytes() == before
    fallback = read_rows(path.with_name("etiketler_yeni.csv"))
    assert fallback[0]["etiket"] == "hatali"
    assert any("açık" in m for m in outputs.messages)


# --- Excel'de kaydedilen tablo (Türkçe Windows: cp1254, ';') -------------------------


def excel_save(path, rows, fields):
    """Türkçe Excel'in "CSV (noktalı virgülle ayrılmış)" kaydı: cp1254, ';', CRLF, BOM yok,
    sonda boş satırlar."""
    with open(path, "w", newline="", encoding="cp1254") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";", lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)
        f.write(";" * (len(fields) - 1) + "\r\n")


def test_excelde_cp1254_kaydedilen_tablo_okunur_ve_etiketler_korunur(small_video, tmp_path):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    rows = read_rows(path)
    rows[1]["etiket"], rows[1]["not"] = "kısmen", "gölgede şerit kayıyor, ağaç altı"
    excel_save(path, rows, list(rows[0]))
    with pytest.raises(UnicodeDecodeError):
        path.read_text(encoding="utf-8")  # gerçekten UTF-8 değil

    _, outputs = run_labels(small_video, out)
    again = read_rows(path)  # hat yeniden UTF-8 yazdı
    assert (again[1]["etiket"], again[1]["not"]) == ("kısmen", "gölgede şerit kayıyor, ağaç altı")
    assert [r["kare"] for r in again] == ["0", "4", "8"]  # Excel'in boş satırı atıldı
    assert outputs.labels.target == path
    assert not path.with_name("etiketler_yeni.csv").exists()


def test_yedek_tabloya_girilen_etiketler_sonraki_calistirmada_kalir(small_video, tmp_path):
    out = tmp_path / "c"
    path = out / "etiket" / "etiketler.csv"
    path.parent.mkdir(parents=True)
    path.write_text("bozuk;tablo\n1;2\n", encoding="utf-8")  # okunamayan ana tablo
    run_labels(small_video, out)
    fallback = path.with_name("etiketler_yeni.csv")
    rows = read_rows(fallback)
    rows[2]["etiket"] = "hatali"
    excel_save(fallback, rows, list(rows[0]))  # yedeğe Excel'de etiket girildi

    _, outputs = run_labels(small_video, out)
    assert read_rows(fallback)[2]["etiket"] == "hatali"
    assert outputs.labels.preserved == 1
    assert path.read_text(encoding="utf-8").startswith("bozuk")  # ana tabloya dokunulmadı


def test_yedekteki_etiketler_ana_tablo_acilinca_ona_tasinir(small_video, tmp_path,
                                                             monkeypatch):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    rows = read_rows(path)
    rows[0]["etiket"] = "dogru"
    excel_save(path, rows, list(rows[0]))

    real_replace = debug_panel.os.replace

    def locked(src, dst):  # ana tablo Excel'de açık
        if str(dst).endswith(os.sep + "etiketler.csv"):
            raise PermissionError(13, "Permission denied")
        return real_replace(src, dst)

    monkeypatch.setattr(debug_panel.os, "replace", locked)
    run_labels(small_video, out)
    fallback = path.with_name("etiketler_yeni.csv")
    rows = read_rows(fallback)
    assert rows[0]["etiket"] == "dogru"  # ana tablodaki etiket yedeğe geçti
    rows[1]["etiket"] = "kismen"  # Excel açıkken yedeğe yeni etiket girildi
    excel_save(fallback, rows, list(rows[0]))

    monkeypatch.setattr(debug_panel.os, "replace", real_replace)  # Excel kapandı
    _, outputs = run_labels(small_video, out)
    again = read_rows(path)
    assert [r["etiket"] for r in again] == ["dogru", "kismen", ""]
    assert not fallback.exists()
    assert path.with_name("etiketler_yeni_tasindi.csv").exists()
    assert any("taşındı" in m for m in outputs.messages)
    assert not list(path.parent.glob("*.tmp"))


def test_iki_tablo_ayni_kareye_farkli_etiket_verirse_son_degistirilen_gecer(small_video,
                                                                           tmp_path):
    out = tmp_path / "c"
    run_labels(small_video, out)
    path = out / "etiket" / "etiketler.csv"
    fallback = path.with_name("etiketler_yeni.csv")
    rows = read_rows(path)
    fields = list(rows[0])
    rows[0]["etiket"] = "dogru"
    excel_save(path, rows, fields)
    rows[0]["etiket"] = "hatali"
    excel_save(fallback, rows, fields)
    os.utime(path, (1_700_000_000, 1_700_000_000))  # ana tablo daha eski
    os.utime(fallback, (1_800_000_000, 1_800_000_000))

    run_labels(small_video, out)
    assert read_rows(path)[0]["etiket"] == "hatali"


def test_yedek_de_okunamazsa_calisma_baslamadan_durur(small_video, tmp_path, capsys):
    out = tmp_path / "c"
    path = out / "etiket" / "etiketler.csv"
    path.parent.mkdir(parents=True)
    path.write_text("bozuk\n", encoding="utf-8")
    path.with_name("etiketler_yeni.csv").write_text("bu da bozuk\n", encoding="utf-8")
    assert debug_panel._main(["--input", str(small_video), "--cikti", str(out),
                              "--quiet"]) == 1
    assert "etiketler kaybolmasın" in capsys.readouterr().err
    assert not (out / "sonuc.mp4").exists()  # hiç kare işlenmedi


def test_yedek_excelde_acikken_tasinamazsa_uyari_verir_hata_vermez(small_video, tmp_path,
                                                                  monkeypatch):
    out = tmp_path / "c"
    path = out / "etiket" / "etiketler.csv"
    fallback = path.with_name("etiketler_yeni.csv")
    run_labels(small_video, out)
    rows = read_rows(path)
    rows[0]["etiket"] = "dogru"
    excel_save(fallback, rows, list(rows[0]))  # yedekte etiket var, ana tablo serbest

    real_replace = debug_panel.os.replace

    def locked(src, dst):  # yedek Excel'de açık: taşınamaz (WinError 32)
        if str(src).endswith("etiketler_yeni.csv"):
            raise PermissionError(32, "The process cannot access the file")
        return real_replace(src, dst)

    monkeypatch.setattr(debug_panel.os, "replace", locked)
    _, outputs = run_labels(small_video, out)  # hata fırlatmamalı
    assert read_rows(path)[0]["etiket"] == "dogru"  # etiket ana tabloya geçti
    assert fallback.exists()
    assert any("kenara alınamadı" in m for m in outputs.messages)
