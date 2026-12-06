import main
from lane import synthetic, video_io


def test_main_videoyu_isler(tmp_path, capsys):
    src = synthetic.make_video(tmp_path / "yol.mp4", n_frames=4, size=(640, 360), fps=10)
    out = tmp_path / "cikti" / "sonuc.mp4"
    assert main.main(["--input", str(src), "--output", str(out)]) == 0
    assert video_io.get_video_info(out).frame_count == 4
    assert "4 kare" in capsys.readouterr().out


def test_main_saniye_araligini_isler(tmp_path):
    src = synthetic.make_video(tmp_path / "yol.mp4", n_frames=6, size=(640, 360), fps=10)
    out = tmp_path / "sonuc.mp4"
    assert main.main(["--input", str(src), "--output", str(out),
                      "--start", "0.1", "--end", "0.3"]) == 0
    assert video_io.get_video_info(out).frame_count == 2


def test_main_olmayan_girdide_hata_kodu_dondurur(tmp_path, capsys):
    code = main.main(["--input", str(tmp_path / "yok.mp4"), "--output", str(tmp_path / "o.mp4")])
    assert code == 1
    assert "bulunamadı" in capsys.readouterr().err
