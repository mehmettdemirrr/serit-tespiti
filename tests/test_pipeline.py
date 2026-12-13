import numpy as np
import pytest

from lane import config, pipeline, synthetic, video_io
from lane.lane_fit import LaneFit
from lane.pipeline import FrameResult, LanePipeline, process_video

SIZE = (1280, 720)
W, H = SIZE
BINARY_FIELDS = ("color_mask", "edge_mask", "binary", "roi_binary", "warped_binary")
COLOR_FIELDS = ("frame", "warped", "lane_vis", "output")


@pytest.fixture
def sample():
    return synthetic.make_frame(SIZE, dashed=False)


def test_process_tum_ara_ciktilari_doldurur(sample):
    result = LanePipeline(SIZE).process(sample.frame)
    assert isinstance(result, FrameResult)
    for name in BINARY_FIELDS:
        img = getattr(result, name)
        assert img.shape == (H, W) and img.dtype == np.uint8, name
        assert set(np.unique(img)) <= {0, 1}, name
    for name in COLOR_FIELDS:
        img = getattr(result, name)
        assert img.shape == (H, W, 3) and img.dtype == np.uint8, name
    assert isinstance(result.fit, LaneFit)


def test_roi_disinda_ikili_piksel_kalmaz(sample):
    result = LanePipeline(SIZE).process(sample.frame)
    assert (result.roi_binary <= result.binary).all()
    assert result.roi_binary[: H // 2].sum() == 0


def test_kus_bakisi_ikili_gercek_serit_cizgilerini_icerir(sample):
    result = LanePipeline(SIZE).process(sample.frame)
    y = H - 60
    for coeffs in (sample.left, sample.right):
        x = int(np.polyval(coeffs, y))
        assert result.warped_binary[y, x - 15 : x + 15].any()


def test_process_girdi_karesini_degistirmez(sample):
    before = sample.frame.copy()
    LanePipeline(SIZE).process(sample.frame)
    np.testing.assert_array_equal(sample.frame, before)


def test_kare_numarasi_artar_ya_da_verilen_kullanilir(sample):
    pipe = LanePipeline(SIZE)
    assert pipe.process(sample.frame).index == 0
    assert pipe.process(sample.frame).index == 1
    assert pipe.process(sample.frame, index=42).index == 42


def test_yanlis_boyutlu_kare_hata_verir():
    with pytest.raises(ValueError):
        LanePipeline(SIZE).process(np.zeros((100, 100, 3), dtype=np.uint8))


@pytest.fixture
def small_video(tmp_path):
    return synthetic.make_video(tmp_path / "yol.mp4", n_frames=5, size=(640, 360), fps=10)


def test_process_video_her_kareyi_yazar(small_video, tmp_path):
    out = tmp_path / "sonuc.mp4"
    stats = process_video(small_video, out, progress=False)
    assert stats.frames == 5
    info = video_io.get_video_info(out)
    assert info.frame_count == 5 and info.size == (640, 360)


def test_process_video_sonuclari_video_kare_numarasiyla_verir(small_video, tmp_path):
    seen = []
    process_video(small_video, tmp_path / "sonuc.mp4", start=2, progress=False,
                  on_result=lambda r: seen.append(r.index))
    assert seen == [2, 3, 4]


def test_ozet_kare_sayisini_ve_basariyi_soyler(small_video, tmp_path):
    stats = process_video(small_video, tmp_path / "sonuc.mp4", progress=False)
    text = stats.summary()
    assert "5 kare" in text and "şerit bulunan" in text


def test_tek_kare_komutu_videonun_kendi_yamugunu_kullanir(tmp_path, monkeypatch):
    # zor_golge'nin kamerasıyla çekilmiş gibi yapay kare: ana videonun yamuğuyla şerit
    # bulunmaz, videonun kendi yamuğuyla bulunur (process_video ile aynı davranış)
    golge = config.PERSPECTIVE_BY_VIDEO["zor_golge"]
    monkeypatch.setattr(config, "PERSPECTIVE_SRC", golge)
    frame = synthetic.make_frame(SIZE, dashed=False).frame
    video = tmp_path / "zor_golge_kesit.mp4"
    with video_io.VideoWriter(video, 10, SIZE) as writer:
        writer.write(frame)
    monkeypatch.setattr(config, "PERSPECTIVE_SRC", config.DEFAULT_PERSPECTIVE_SRC)
    assert not LanePipeline(SIZE).process(frame).fit.valid

    result = pipeline._main([str(video), "--kare", "0", "--cikti", str(tmp_path / "d")])
    assert result.fit.valid
    assert config.PERSPECTIVE_SRC == golge
    assert (tmp_path / "d" / "8_sonuc.png").exists()
