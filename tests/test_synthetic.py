import numpy as np
import pytest

from lane import config, synthetic, video_io

SIZE = (1280, 720)


def test_varsayilan_seritler_beklenen_genislikte():
    left, right = synthetic.default_lanes(SIZE)
    w, h = SIZE
    for y in (0, h // 2, h - 1):
        width = np.polyval(right, y) - np.polyval(left, y)
        assert width == pytest.approx(config.LANE_WIDTH * w)
    assert np.polyval(left, h - 1) == pytest.approx(config.PERSPECTIVE_DST[0][0] * w, abs=2)


def test_viraj_ust_kenarda_seridi_kaydirir():
    w, h = SIZE
    left, _ = synthetic.default_lanes(SIZE, curve=0.1)
    assert np.polyval(left, 0) - np.polyval(left, h) == pytest.approx(0.1 * w)
    assert left[0] != 0  # ikinci derece terim var


def test_kus_bakisinda_cizgiler_seritte_yol_ortada():
    left, right = synthetic.default_lanes(SIZE)
    bird = synthetic.make_birdseye(SIZE, left, right, dashed=False)
    y = SIZE[1] // 2
    b, g, r = bird[y, int(np.polyval(left, y))].astype(int)
    assert r > 180 and b < 80  # sarı sol çizgi
    assert bird[y, int(np.polyval(right, y))].min() > 200  # beyaz sağ çizgi
    center = int((np.polyval(left, y) + np.polyval(right, y)) / 2)
    assert bird[y, center].max() < 160  # gri yol


def test_make_frame_ayni_tohumla_ayni_kare():
    a = synthetic.make_frame(SIZE, seed=3)
    b = synthetic.make_frame(SIZE, seed=3)
    assert a.frame.shape == (SIZE[1], SIZE[0], 3) and a.frame.dtype == np.uint8
    np.testing.assert_array_equal(a.frame, b.frame)
    np.testing.assert_allclose(a.left, b.left)


def test_golge_kareyi_koyulastirir():
    plain = synthetic.make_frame(SIZE, seed=1)
    shaded = synthetic.make_frame(SIZE, seed=1, shadow=True)
    assert shaded.frame.mean() < plain.frame.mean()


def test_make_video_istenen_kare_sayisini_yazar(tmp_path):
    path = synthetic.make_video(tmp_path / "yapay.mp4", n_frames=6, size=(640, 360), fps=12)
    info = video_io.get_video_info(path)
    assert info.frame_count == 6 and info.size == (640, 360)
