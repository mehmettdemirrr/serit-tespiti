import cv2
import numpy as np
import pytest

from lane import video_io

SIZE = (320, 240)  # (genişlik, yükseklik)
FPS = 10.0
N = 8


def solid(level):
    """Her karesi farklı gri seviyede düz kare: sıkıştırmadan sonra da ayırt edilir."""
    return np.full((SIZE[1], SIZE[0], 3), level, dtype=np.uint8)


def level_of(frame):
    return float(frame.mean())


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "deneme.mp4"
    with video_io.VideoWriter(path, FPS, SIZE) as writer:
        for i in range(N):
            writer.write(solid(20 + 25 * i))
    return path


def test_writer_yazdigi_kare_sayisini_sayar(tmp_path):
    with video_io.VideoWriter(tmp_path / "a.mp4", FPS, SIZE) as writer:
        writer.write(solid(50))
        writer.write(solid(60))
    assert writer.count == 2


def test_writer_ust_klasorleri_olusturur(tmp_path):
    path = tmp_path / "yeni" / "klasor" / "a.mp4"
    with video_io.VideoWriter(path, FPS, SIZE) as writer:
        writer.write(solid(50))
    assert path.is_file()


def test_writer_yanlis_boyutlu_kareyi_reddeder(tmp_path):
    with video_io.VideoWriter(tmp_path / "a.mp4", FPS, SIZE) as writer:
        with pytest.raises(ValueError):
            writer.write(np.zeros((10, 10, 3), dtype=np.uint8))


def test_video_bilgisi(video):
    info = video_io.get_video_info(video)
    assert (info.width, info.height) == SIZE
    assert info.size == SIZE
    assert info.fps == pytest.approx(FPS)
    assert info.frame_count == N
    assert info.duration == pytest.approx(N / FPS)


def test_olmayan_video_hata_verir(tmp_path):
    with pytest.raises(FileNotFoundError):
        video_io.get_video_info(tmp_path / "yok.mp4")
    with pytest.raises(FileNotFoundError):
        list(video_io.read_frames(tmp_path / "yok.mp4"))


def test_read_frames_tum_kareleri_sirayla_verir(video):
    frames = list(video_io.read_frames(video))
    assert [i for i, _ in frames] == list(range(N))
    for i, frame in frames:
        assert frame.shape == (SIZE[1], SIZE[0], 3) and frame.dtype == np.uint8
        assert level_of(frame) == pytest.approx(20 + 25 * i, abs=6)


def test_read_frames_aralik_ve_adim(video):
    assert [i for i, _ in video_io.read_frames(video, start=2, end=5)] == [2, 3, 4]
    assert [i for i, _ in video_io.read_frames(video, step=3)] == [0, 3, 6]
    frames = dict(video_io.read_frames(video, start=1, step=2))
    assert list(frames) == [1, 3, 5, 7]
    assert level_of(frames[5]) == pytest.approx(20 + 25 * 5, abs=6)


def test_read_frame_tek_kare(video):
    assert level_of(video_io.read_frame(video, 4)) == pytest.approx(20 + 25 * 4, abs=6)
    with pytest.raises(IndexError):
        video_io.read_frame(video, N + 5)


def test_export_frames_png_yazar(video, tmp_path):
    out_dir = tmp_path / "kareler"
    paths = video_io.export_frames(video, out_dir, step=2)
    assert [p.name for p in paths] == [f"kare_{i:06d}.png" for i in (0, 2, 4, 6)]
    img = cv2.imread(str(paths[1]))
    assert img.shape == (SIZE[1], SIZE[0], 3)
    assert level_of(img) == pytest.approx(20 + 25 * 2, abs=6)


def test_export_frames_turkce_karakterli_klasore_yazar(video, tmp_path):
    out_dir = tmp_path / "görüntü_şerit"
    paths = video_io.export_frames(video, out_dir, start=0, end=1)
    assert len(paths) == 1 and paths[0].is_file()


def test_cut_clip_saniye_araligini_kesit_olarak_yazar(video, tmp_path):
    dst = tmp_path / "kesit.mp4"
    written = video_io.cut_clip(video, dst, start_s=0.2, end_s=0.6)
    assert written == 4
    info = video_io.get_video_info(dst)
    assert info.frame_count == 4 and info.size == SIZE
    first = video_io.read_frame(dst, 0)
    assert level_of(first) == pytest.approx(20 + 25 * 2, abs=6)
