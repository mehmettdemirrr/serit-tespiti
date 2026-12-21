"""degerlendirme.py ve videoya göre perspektif (config.use_video) — Semih."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from lane import config, degerlendirme, roi, synthetic, video_io
from lane.degerlendirme import normalize_label


@pytest.fixture(autouse=True)
def _perspektif_geri_yukle(monkeypatch):
    # use_video() modül düzeyindeki PERSPECTIVE_SRC'yi değiştirir; her testten sonra geri al
    monkeypatch.setattr(config, "PERSPECTIVE_SRC", config.DEFAULT_PERSPECTIVE_SRC)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return synthetic.make_video(tmp_path_factory.mktemp("v") / "yapay.mp4", n_frames=20,
                                size=(640, 360), fps=10)


@pytest.mark.parametrize("text, expected", [
    ("doğru", "dogru"), ("Dogru", "dogru"), (" D ", "dogru"), ("KISMEN", "kismen"),
    ("kısmen", "kismen"), ("hatalı", "hatali"), ("H", "hatali"), ("", ""), (None, ""),
    ("belki", None),
])
def test_etiketler_esnek_okunur(text, expected):
    assert normalize_label(text) == expected


def test_yapay_videoda_olcumler(video):
    m = degerlendirme.measure_clip(video)
    assert m.frames == 20 and m.shown == 1.0
    assert m.methods["yok"] == 0 and m.jumps == 0
    assert m.width_error < 0.05
    assert m.width_std < 0.02 * 640


def _pixels(x, h=360):
    ys = np.arange(h)
    return (np.full(h, float(x)), ys)


def test_sicrama_ve_kayip_sayilir(video, monkeypatch):
    # (yöntem, gösterilen merkez, karenin kendi tespitinin merkezi)
    # 4. karede şerit 40 px (640'ın %6'sı) kayıyor, 7. karede şerit yok, 9. karede tek
    # karelik hatalı tespit (300) reddediliyor ve önceki şeritle devam ediliyor
    frames = ([("onceki", 320, 320)] * 4 + [("onceki", 360, 360)] * 3 + [("yok", None, None)]
              + [("pencere", 200, 200), ("takip", 200, 300)] + [("onceki", 200, 200)] * 10)

    class Sahte:
        def __init__(self, size):
            self.i = 0

        def process(self, frame, index=None):
            method, shown, raw = frames[self.i]
            self.i += 1
            px = {} if raw is None else {"left_px": _pixels(raw - 160),
                                         "right_px": _pixels(raw + 160)}
            if shown is None:
                fit = SimpleNamespace(method=method, left=None, right=None, **px)
            else:
                fit = SimpleNamespace(method=method, left=np.array([0, 0, shown - 160.0]),
                                      right=np.array([0, 0, shown + 160.0]), **px)
            return SimpleNamespace(fit=fit)

    monkeypatch.setattr("lane.pipeline.LanePipeline", Sahte)
    m = degerlendirme.measure_clip(video)
    assert m.jumps == 1  # gösterilen: 320→360; kayıptan sonraki 200 sayılmaz
    assert m.raw_jumps == 3  # ham: 320→360, 200→300 ve geri 300→200
    assert m.methods["yok"] == 1 and m.shown == pytest.approx(19 / 20)
    assert len(m.widths) == 18  # "yok" ve "takip" kareleri genişliğe katılmaz
    assert len(m.width_steps) == 15  # kayıp ve takip karelerinin iki yanı eşlenmez
    assert m.width_std == 0 and m.width_step == 0


def test_ham_sicrama_yumusatmanin_gizledigi_kaymayi_yakalar(tmp_path):
    # Gerçek hatla: şerit 15. karede 26 px kayıyor (640'ın %4'ü). Takipçi bunu kabul edip
    # ortalamaya yavaşça katıyor (gösterilen şerit karede ~5 px kayar, sıçrama yok);
    # karenin kendi tespiti ise bir karede 26 px kaymış (EVAL_JUMP 12.8 px)
    size = (640, 360)
    path = tmp_path / "kayma.mp4"
    with video_io.VideoWriter(path, 10, size) as writer:
        for i in range(30):
            writer.write(synthetic.make_frame(size, offset=0.0 if i < 15 else 0.04,
                                              dashed=False).frame)
    m = degerlendirme.measure_clip(path)
    assert m.methods["yok"] == 0 and m.methods["takip"] == 0
    assert m.jumps == 0
    assert m.raw_jumps == 1


def excel_save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="cp1254") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";", lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)


def test_etiket_sayimi_excel_kaydindan(tmp_path):
    rows = [{"kare": i * 10, "etiket": e, "not": ""} for i, e in
            enumerate(["doğru", "Doğru", "kısmen", "hatalı", "", "belki"])]
    path = tmp_path / "etiketler.csv"
    excel_save(path, rows)
    c = degerlendirme.read_label_counts(path)
    assert (c["dogru"], c["kismen"], c["hatali"], c["bos"], c["bilinmeyen"]) == (2, 1, 1, 1, 1)


def test_rapor_tablosu_ve_toplam():
    a = degerlendirme.ClipMetrics(name="kesit_a", frames=10, widths=[640.0, 650.0],
                                  width_steps=[10.0], raw_jumps=2, expected_width=640.0)
    a.labels.update(dogru=3, kismen=1)
    b = degerlendirme.ClipMetrics(name="kesit_b", frames=10)
    text = degerlendirme.report([a, b])
    assert ("| kesit_a | 10 | %100 | 0 | 0 | 2 | 0 | 5.0 | 10.0 | %1 | 4 | %75 | %25 | %0 |"
            in text)
    assert "| kesit_b | 10 |" in text and "| – | – | – |" in text
    assert "Toplam 4 etiketli kare: doğru %75, kısmen %25, hatalı %0." in text


def test_komut_satiri(video, tmp_path, capsys):
    excel_save(tmp_path / "kok" / "yapay" / "etiket" / "etiketler.csv",
               [{"kare": 0, "etiket": "doğru"}, {"kare": 10, "etiket": "hatali"}])
    out = tmp_path / "d.md"
    assert degerlendirme._main([str(video), "--etiket-kok", str(tmp_path / "kok"),
                                "--cikti", str(out), "--quiet"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| yapay | 20 | %100 |" in text and "| 2 | %50 | %0 | %50 |" in text
    assert degerlendirme._main([str(tmp_path / "yok.mp4"), "--quiet"]) == 1
    assert "Hata:" in capsys.readouterr().err


def test_joker_karakterli_ad_betikte_acilir(tmp_path):
    # PowerShell "data/kesit_*.mp4"yu açmadan geçirir; betik kendisi açmalı
    for name in ("kesit_b", "kesit_a"):
        synthetic.make_video(tmp_path / f"{name}.mp4", n_frames=3, size=(640, 360), fps=10)
    out = tmp_path / "d.md"
    assert degerlendirme._main([str(tmp_path / "kesit_*.mp4"), "--etiket-kok",
                                str(tmp_path / "kok"), "--cikti", str(out), "--quiet"]) == 0
    rows = [line for line in out.read_text(encoding="utf-8").splitlines()
            if line.startswith("| kesit_")]
    assert [r.split(" | ")[0] for r in rows] == ["| kesit_a", "| kesit_b"]
    assert degerlendirme.expand_paths([tmp_path / "yok_*.mp4"]) == [tmp_path / "yok_*.mp4"]


# --- videoya göre perspektif ----------------------------------------------------------


def test_videoya_gore_perspektif_secilir(tmp_path):
    # tmp_path: gerçek data/ klasöründe arayüzde kaydedilmiş bir yamuk sonucu değiştirmesin
    assert config.perspective_for(tmp_path / "yol.mp4") == config.DEFAULT_PERSPECTIVE_SRC
    golge = config.PERSPECTIVE_BY_VIDEO["zor_golge"]
    assert config.perspective_for(tmp_path / "zor_golge.mp4") == golge
    assert config.perspective_for(tmp_path / "kesit_asinmis.mp4") == golge
    assert config.use_video(tmp_path / "zor_golge.mp4") == golge and config.PERSPECTIVE_SRC == golge
    config.use_video(tmp_path / "kesit_duz.mp4")
    assert config.PERSPECTIVE_SRC == config.DEFAULT_PERSPECTIVE_SRC


@pytest.mark.parametrize("name", list(config.PERSPECTIVE_BY_VIDEO))
def test_roi_her_videonun_yamugunu_kapsar(name):
    assert roi.coverage(config.PERSPECTIVE_BY_VIDEO[name], (720, 1280)) > 0.99


def test_hat_videonun_yamugunu_kullanir(video, tmp_path, monkeypatch):
    from lane import pipeline

    ozel = ((0.40, 0.65), (0.60, 0.65), (0.90, 1.00), (0.10, 1.00))
    monkeypatch.setitem(config.PERSPECTIVE_BY_VIDEO, "yapay", ozel)
    seen = []
    pipeline.process_video(video, tmp_path / "s.mp4", end=2, progress=False,
                            on_result=lambda r: seen.append(config.PERSPECTIVE_SRC))
    assert seen == [ozel, ozel]
