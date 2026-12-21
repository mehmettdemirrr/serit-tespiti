"""Arayüzde kaydedilen perspektif yamukları (config.PERSPECTIVE_FILE) — Mehmet."""

import json

import pytest

from lane import config

OZEL = ((0.40, 0.65), (0.60, 0.65), (0.90, 1.00), (0.10, 1.00))


@pytest.fixture(autouse=True)
def _perspektif_geri_yukle(monkeypatch):
    monkeypatch.setattr(config, "PERSPECTIVE_SRC", config.DEFAULT_PERSPECTIVE_SRC)


def test_kayit_ayardan_once_gelir_ve_silinebilir(tmp_path):
    golge = tmp_path / "zor_golge.mp4"
    assert config.perspective_source(golge) == (config.PERSPECTIVE_BY_VIDEO["zor_golge"], "ayar")

    assert config.save_perspective(golge, OZEL) == OZEL
    assert config.perspective_source(golge) == (OZEL, "kayitli")
    assert config.use_video(golge) == OZEL and config.PERSPECTIVE_SRC == OZEL
    # Yalnız aynı dosya adı: önekle başlayan başka video etkilenmez
    assert config.perspective_source(tmp_path / "zor_golge_kesit.mp4")[1] == "ayar"
    assert config.perspective_source(tmp_path / "baska" / "zor_golge.mp4")[1] == "ayar"

    config.save_perspective(tmp_path / "benim.mov", [[0.3, 0.6], [0.7, 0.6], [1.2, 1], [-0.2, 1]])
    data = json.loads((tmp_path / config.PERSPECTIVE_FILE).read_text(encoding="utf-8"))
    assert set(data) == {"zor_golge.mp4", "benim.mov"}

    assert config.save_perspective(golge, None) is None
    assert config.perspective_source(golge)[1] == "ayar"
    config.save_perspective(tmp_path / "benim.mov", None)
    assert not (tmp_path / config.PERSPECTIVE_FILE).exists()  # boş kalan dosya silinir
    assert config.save_perspective(tmp_path / "yok.mp4", None) is None


def test_kayit_yuvarlanir_ve_turkce_ad_korunur(tmp_path):
    video = tmp_path / "Gölge_Yolu.mp4"
    quad = config.save_perspective(video, [[0.40049, 0.65], [0.6, 0.65], [0.9, 1], [0.1, 1]])
    assert quad[0] == (0.4, 0.65)
    text = (tmp_path / config.PERSPECTIVE_FILE).read_text(encoding="utf-8")
    assert "Gölge_Yolu.mp4" in text
    assert config.perspective_for(video) == quad


@pytest.mark.parametrize("points", [
    [[0.4, 0.6], [0.6, 0.6], [0.9, 1.0]],  # üç nokta
    [[0.6, 0.6], [0.4, 0.6], [0.9, 1.0], [0.1, 1.0]],  # sol ve sağ yer değiştirmiş
    [[0.4, 1.0], [0.6, 1.0], [0.9, 0.6], [0.1, 0.6]],  # üst ve alt yer değiştirmiş
    [[0.4, 0.6], [0.6, 0.6], [0.9, 1.2], [0.1, 1.0]],  # karenin dışında
    [[0.4, "a"], [0.6, 0.6], [0.9, 1.0], [0.1, 1.0]],
    [[0.4, float("nan")], [0.6, 0.6], [0.9, 1.0], [0.1, 1.0]],
    "abcd",
    None,
])
def test_gecersiz_yamuk_reddedilir(points, tmp_path):
    with pytest.raises(ValueError):
        config.check_quad(points)
    if points is not None:
        with pytest.raises(ValueError):
            config.save_perspective(tmp_path / "a.mp4", points)
    assert not (tmp_path / config.PERSPECTIVE_FILE).exists()


def test_bozuk_dosya_uyari_verir_ve_yok_sayilir(tmp_path):
    (tmp_path / config.PERSPECTIVE_FILE).write_text("{bozuk", encoding="utf-8")
    with pytest.warns(UserWarning, match="okunamadı"):
        assert config.perspective_source(tmp_path / "yol.mp4")[1] == "varsayilan"

    (tmp_path / config.PERSPECTIVE_FILE).write_text(
        json.dumps({"iyi.mp4": [list(p) for p in OZEL], "kotu.mp4": [[0, 0]]}), encoding="utf-8")
    with pytest.warns(UserWarning, match="kotu.mp4"):
        assert config.saved_perspectives(tmp_path) == {"iyi.mp4": OZEL}
