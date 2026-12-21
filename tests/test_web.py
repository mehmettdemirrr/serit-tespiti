"""Web arayüzü: video listesi, yükleme, işleme, sonuç dosyaları ve hatalı istekler."""

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import pytest

from lane import synthetic, video_io, web

SIZE = (640, 360)
FRAMES = 12
OZEL = ((0.40, 0.65), (0.60, 0.65), (0.90, 1.00), (0.10, 1.00))


@pytest.fixture(autouse=True)
def _perspektif_geri_yukle(monkeypatch):
    # İşler config.use_video() ile genel PERSPECTIVE_SRC'yi değiştirir; sonraki testlere (ör.
    # yapay video çizen modül fikstürlerine) sızmasın diye her testten sonra geri yüklenir
    monkeypatch.setattr(web.config, "PERSPECTIVE_SRC", web.config.DEFAULT_PERSPECTIVE_SRC)


@pytest.fixture
def server(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    synthetic.make_video(data / "yapay.mp4", n_frames=FRAMES, size=SIZE)
    app = web.App(data, out)
    srv = web.make_server(app, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    srv.base = f"http://127.0.0.1:{srv.server_port}"
    yield srv
    app.stop(wait=10)
    srv.shutdown()
    srv.server_close()


def request(srv, path, data=None, headers=None, method=None):
    """(durum, başlıklar, gövde) döner; 4xx/5xx'te hata fırlatmaz."""
    if isinstance(data, dict):
        data = json.dumps(data).encode()
        headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(srv.base + path, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def get_json(srv, path, data=None, **kw):
    status, _, body = request(srv, path, data, **kw)
    return status, json.loads(body)


def wait_done(srv, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _, state = get_json(srv, "/api/durum")
        if state["durum"] != "calisiyor":
            return state
        time.sleep(0.05)
    raise AssertionError("iş zamanında bitmedi")


@pytest.fixture(params=web.WEB_FORMATS, ids=lambda f: f[0].lstrip("."))
def fmt(request, monkeypatch, tmp_path):
    """Sonuç videolarını tek bir biçimle yazdırır; bu bilgisayarda yazılamıyorsa atlar."""
    ext, api, codec, params = request.param
    try:
        video_io.VideoWriter(tmp_path / f"deneme{ext}", 25, SIZE, codec, api, params).close()
    except IOError:
        pytest.skip(f"{codec} bu bilgisayarda yazılamıyor")
    monkeypatch.setattr(web, "WEB_FORMATS", (request.param,))
    return ext


def output(folder, kind):
    """Sonuç klasöründeki kind videosu (biçimi ne olursa olsun); yoksa None."""
    found = [folder / f"{kind}{f[0]}" for f in web.WEB_FORMATS
             if (folder / f"{kind}{f[0]}").exists()]
    assert len(found) <= 1
    return found[0] if found else None


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_sayfa_ve_video_listesi(server):
    status, headers, body = request(server, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert "Şerit Tespiti" in body.decode("utf-8")

    synthetic.make_video(server.app.data_dir / "zor_golge_deneme.mp4", n_frames=3, size=SIZE)
    synthetic.make_video(server.app.data_dir / "panel.mp4", n_frames=3, size=SIZE)  # eski çıktı
    (server.app.data_dir / "notlar.txt").write_text("video değil")
    status, data = get_json(server, "/api/videolar")
    assert status == 200 and data["is"] == {"durum": "bos"}
    videos = {v["ad"]: v for v in data["videolar"]}
    assert set(videos) == {"yapay.mp4", "zor_golge_deneme.mp4"}
    assert videos["yapay.mp4"]["kare"] == FRAMES
    assert (videos["yapay.mp4"]["genislik"], videos["yapay.mp4"]["yukseklik"]) == SIZE
    assert videos["yapay.mp4"]["perspektif"] == "varsayilan"
    assert videos["zor_golge_deneme.mp4"]["perspektif"] == "ayar"
    assert videos["yapay.mp4"]["sonuc"] is None

    status, headers, body = request(server, "/api/kare.jpg?video=yapay.mp4&n=3")
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    assert cv2.imdecode(__import__("numpy").frombuffer(body, "uint8"), cv2.IMREAD_COLOR) is not None


def test_calistir_uc_videoyu_ve_ozeti_yazar(server, fmt):
    status, state = get_json(server, "/api/calistir", {"video": "yapay.mp4"})
    assert status == 200 and state["durum"] == "calisiyor" and state["toplam"] == FRAMES
    state = wait_done(server)
    assert state["durum"] == "bitti" and state["islenen"] == FRAMES
    assert state["kendi"] + state["takip"] + state["yok"] == FRAMES
    assert state["gosterilen"] == FRAMES  # yapay yolda şerit her karede bulunur

    folder = server.app.out_dir / "yapay"
    for kind in web.KINDS:
        assert count_frames(folder / f"{kind}{fmt}") == FRAMES, kind
    cap = cv2.VideoCapture(str(folder / f"sonuc{fmt}"))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == SIZE
    cap.release()

    summary = json.loads((folder / "ozet.json").read_text(encoding="utf-8"))
    assert summary["tamamlandi"] and summary["kare"] == FRAMES
    assert len(summary["perspektif"]) == 4

    _, data = get_json(server, "/api/videolar")
    result = data["videolar"][0]["sonuc"]
    assert set(result["dosyalar"]) == {"sonuc", "panel", "karsilastirma"}

    url = result["dosyalar"]["sonuc"]
    status, headers, body = request(server, url)
    assert url.startswith(f"/sonuclar/yapay/sonuc{fmt}?v=")
    assert status == 200 and headers["Content-Type"] == {".mp4": "video/mp4", ".webm": "video/webm"}[fmt]
    assert headers["Accept-Ranges"] == "bytes"
    assert body == (folder / f"sonuc{fmt}").read_bytes()

    status, headers, part = request(server, url, headers={"Range": "bytes=10-109"})
    assert status == 206 and part == body[10:110]
    assert headers["Content-Range"] == f"bytes 10-109/{len(body)}"
    status, _, part = request(server, url, headers={"Range": "bytes=-50"})
    assert status == 206 and part == body[-50:]
    status, _, _ = request(server, url, headers={"Range": f"bytes={len(body) + 5}-"})
    assert status == 416

    for kind in ("sonuc", "panel"):
        status, headers, _ = request(server, f"/api/onizleme/{kind}.jpg")
        assert status == 200 and headers["Content-Type"] == "image/jpeg"


def test_aralik_ve_secenekler_eski_sonucu_temizler(server, fmt):
    get_json(server, "/api/calistir", {"video": "yapay.mp4"})
    wait_done(server)
    fps = video_io.get_video_info(server.app.data_dir / "yapay.mp4").fps

    status, state = get_json(server, "/api/calistir", {
        "video": "yapay.mp4", "bas": 2 / fps, "son": 7 / fps, "panel": False,
        "karsilastirma": False})
    assert status == 200 and state["toplam"] == 5
    state = wait_done(server)
    assert state["islenen"] == 5

    folder = server.app.out_dir / "yapay"
    assert count_frames(output(folder, "sonuc")) == 5
    assert output(folder, "panel") is None  # önceki çalıştırmanın paneli kalmadı
    assert output(folder, "karsilastirma") is None
    summary = json.loads((folder / "ozet.json").read_text(encoding="utf-8"))
    assert summary["baslangic_kare"] == 2 and summary["turler"] == ["sonuc"]


def test_mesgulken_ikinci_is_reddedilir_ve_durdurulabilir(server, monkeypatch):
    class SlowPipeline(web.LanePipeline):
        def process(self, frame, index=None):
            time.sleep(0.1)
            return super().process(frame, index)

    monkeypatch.setattr(web, "LanePipeline", SlowPipeline)
    status, _ = get_json(server, "/api/calistir", {"video": "yapay.mp4"})
    assert status == 200
    status, data = get_json(server, "/api/calistir", {"video": "yapay.mp4"})
    assert status == 409 and "işleniyor" in data["hata"]

    time.sleep(0.35)
    status, _ = get_json(server, "/api/durdur", b"")
    assert status == 200
    state = wait_done(server)
    assert state["durum"] == "durduruldu" and 0 < state["islenen"] < FRAMES

    folder = server.app.out_dir / "yapay"
    summary = json.loads((folder / "ozet.json").read_text(encoding="utf-8"))
    assert not summary["tamamlandi"] and summary["kare"] == state["islenen"]
    assert count_frames(output(folder, "sonuc")) == state["islenen"]  # yarım video da açılır


def test_hatali_istekler(server):
    cases = [
        ({"video": "../yapay.mp4"}, 400),
        ({"video": "yok.mp4"}, 404),
        ({"video": "yapay.mp4", "son": 0}, 400),
        ({"video": "yapay.mp4", "bas": 1000}, 400),
        ({"video": "yapay.mp4", "bas": "abc"}, 400),
    ]
    for body, expected in cases:
        status, data = get_json(server, "/api/calistir", body)
        assert status == expected, body
        assert data["hata"]
    status, data = get_json(server, "/api/calistir", b"[1, 2]",
                            headers={"Content-Type": "application/json"})
    assert status == 400

    for path in ["/sonuclar/yapay/sonuc.webm", "/sonuclar/..%2F..%2Fdata/yapay.mp4",
                 "/sonuclar/yapay/../../data/yapay.mp4", "/api/onizleme/sonuc.jpg",
                 "/api/kare.jpg?video=..%2Fdata%2Fyapay.mp4", "/olmayan"]:
        status, _, _ = request(server, path)
        assert status in (400, 404), path
    with pytest.raises(FileNotFoundError):
        server.app.result_path("..", "ozet.json")
    with pytest.raises(FileNotFoundError):
        server.app.result_path("yapay", "../yapay.mp4")


def test_yukleme_videoyu_data_klasorune_ekler(server, tmp_path):
    source = tmp_path / "kaynak.mp4"
    synthetic.make_video(source, n_frames=4, size=SIZE)
    raw = source.read_bytes()
    name = urllib.request.quote("Gölge Yolu (1).MP4")

    status, data = get_json(server, "/api/yukle", raw, headers={"X-Dosya-Adi": name})
    assert status == 200 and data["video"]["ad"] == "Gölge_Yolu_1.mp4"
    assert data["video"]["kare"] == 4
    status, data = get_json(server, "/api/yukle", raw, headers={"X-Dosya-Adi": name})
    assert data["video"]["ad"] == "Gölge_Yolu_1_2.mp4"  # var olanın üzerine yazmaz

    status, data = get_json(server, "/api/yukle", b"video degil" * 100,
                            headers={"X-Dosya-Adi": "sahte.mp4"})
    assert status == 400 and "açılamadı" in data["hata"]
    status, data = get_json(server, "/api/yukle", b"abc", headers={"X-Dosya-Adi": "notlar.txt"})
    assert status == 400 and "Desteklenmeyen" in data["hata"]

    status, data = get_json(server, "/api/yukle", raw, headers={"X-Dosya-Adi": "sonuc.mp4"})
    assert data["video"]["ad"] == "sonuc_video.mp4"  # çıktı adındaki dosyalar listede gizli

    files = sorted(p.name for p in server.app.data_dir.iterdir())
    assert files == ["Gölge_Yolu_1.mp4", "Gölge_Yolu_1_2.mp4", "sonuc_video.mp4", "yapay.mp4"]
    _, data = get_json(server, "/api/videolar")
    assert len(data["videolar"]) == 4

    # Türkçe adlı video işlenir; sonuç klasörü ASCII (Media Foundation Türkçe yola yazamıyor)
    status, _ = get_json(server, "/api/calistir", {"video": "Gölge_Yolu_1.mp4", "panel": False,
                                                    "karsilastirma": False})
    assert status == 200
    state = wait_done(server)
    assert state["durum"] == "bitti" and state["islenen"] == 4
    assert count_frames(output(server.app.out_dir / "Golge_Yolu_1", "sonuc")) == 4
    _, data = get_json(server, "/api/videolar")
    result = {v["ad"]: v for v in data["videolar"]}["Gölge_Yolu_1.mp4"]["sonuc"]
    assert result["dosyalar"]["sonuc"].startswith("/sonuclar/Golge_Yolu_1/sonuc.")


@pytest.mark.parametrize("raw, expected", [
    ("yol.mp4", "yol.mp4"),
    ("C:\\Users\\a\\Gölge Yolu.MOV", "Gölge_Yolu.mov"),
    ("../../zor_golge.mp4", "zor_golge.mp4"),
    ("!!!.mkv", "video.mkv"),
])
def test_guvenli_ad(raw, expected):
    assert web.safe_name(raw) == expected


@pytest.mark.parametrize("raw", ["video", "rapor.pdf", "", "..", "a.mp4.exe"])
def test_guvenli_ad_video_olmayani_reddeder(raw):
    with pytest.raises(ValueError):
        web.safe_name(raw)


def test_dolu_portta_sonrakini_dener():
    app = web.App("data", "outputs/web")
    first = web.make_server(app, port=0)
    try:
        second = web.make_server(app, port=first.server_port, tries=3)
        try:
            assert second.server_port != first.server_port
        finally:
            second.server_close()
    finally:
        first.server_close()


def test_sayfa_dosyasi_pakette():
    assert web.PAGE.is_file()
    assert Path(web.PAGE).parent.name == "arayuz"


def test_arka_plan_yazicisi_kareleri_sirayla_yazar_ve_hatayi_bildirir(tmp_path):
    frames = [synthetic.make_frame(SIZE, curve=0.01 * i).frame for i in range(6)]
    with web.BackgroundWriter(tmp_path / "a.webm", 25, SIZE) as writer:
        for frame in frames:
            writer.write(frame)
    cap = cv2.VideoCapture(str(tmp_path / "a.webm"))
    read = []
    while (ok := cap.read())[0]:
        read.append(ok[1])
    cap.release()
    assert len(read) == len(frames)
    diffs = [[float(abs(r.astype(int) - f.astype(int)).mean()) for f in frames] for r in read]
    assert [d.index(min(d)) for d in diffs] == list(range(len(frames)))  # sıra korunur

    writer = web.BackgroundWriter(tmp_path / "b.webm", 25, SIZE)
    writer.write(frames[0][:100])  # yanlış boyut: yazıcı iş parçacığında hata
    with pytest.raises(ValueError):
        writer.close()


def test_yazilamayan_bicimde_sonrakine_gecer(tmp_path):
    bad = (".olmayan", cv2.CAP_FFMPEG, "ZZZZ", ())
    writer, path = web.open_web_writer(tmp_path / "sonuc", 25, SIZE,
                                       formats=(bad, web.WEB_FORMATS[-1]))
    with writer:
        writer.write(synthetic.make_frame(SIZE).frame)
    assert path == tmp_path / "sonuc.webm" and count_frames(path) == 1
    assert not (tmp_path / "sonuc.olmayan").exists()
    with pytest.raises(IOError, match="yazılamadı"):
        web.open_web_writer(tmp_path / "x", 25, SIZE, formats=(bad,))


def test_sonuc_klasoru_ascii():
    app = web.App("data", "out")
    assert app.result_dir("Gölge Yolu.mp4") == Path("out") / "Golge_Yolu"
    assert app.result_dir("ıışşçç.mp4") == Path("out") / "iisscc"
    assert app.result_dir("???.mp4") == Path("out") / "video"


# --- perspektif ayarı -------------------------------------------------------------------


def decode_data_url(url):
    import base64

    import numpy as np

    assert url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def test_perspektif_onizleme_duz_yolda_uygun_der(server):
    synthetic.make_video(server.app.data_dir / "duz.mp4", n_frames=3, size=SIZE, curve_amplitude=0)
    status, info = get_json(server, "/api/perspektif?video=duz.mp4")
    assert status == 200 and info["kaynak"] == "varsayilan"
    assert info["noktalar"] == [list(p) for p in web.config.DEFAULT_PERSPECTIVE_SRC]
    assert len(info["roi"]) == 4 and len(info["hedef"]) == 4

    status, data = get_json(server, "/api/perspektif/onizleme",
                            {"video": "duz.mp4", "n": 1, "noktalar": info["noktalar"]})
    assert status == 200
    assert data["rapor"]["karar"] == "UYGUN", data["rapor"]
    assert data["roi_kapsama"] > 99
    img = decode_data_url(data["resim"])
    assert img is not None and img.shape[0] > img.shape[1]  # renkli ve eşiklenmiş üst üste

    egik = [[0.40, 0.64], [0.50, 0.64], [1.0, 1.0], [0.0, 1.0]]  # sağ üst içeri, alt köşeler dışarı
    _, data = get_json(server, "/api/perspektif/onizleme",
                       {"video": "duz.mp4", "n": 1, "noktalar": egik})
    assert data["rapor"]["karar"] == "AYAR GEREK"
    assert data["rapor"]["egiklik_px"] > data["rapor"]["egiklik_sinir_px"]
    assert data["roi_kapsama"] < 99  # alt köşeler ROI'nin dışına taştı


def test_kaydedilen_perspektif_calistirmada_kullanilir(server):
    status, info = get_json(server, "/api/perspektif",
                            {"video": "yapay.mp4", "noktalar": [list(p) for p in OZEL]})
    assert status == 200 and info["kaynak"] == "kayitli"
    assert info["noktalar"] == [list(p) for p in OZEL]
    saved = json.loads((server.app.data_dir / "perspektifler.json").read_text(encoding="utf-8"))
    assert saved == {"yapay.mp4": [list(p) for p in OZEL]}

    _, data = get_json(server, "/api/videolar")
    entry = data["videolar"][0]
    assert entry["perspektif"] == "kayitli" and entry["yamuk"] == [list(p) for p in OZEL]

    get_json(server, "/api/calistir", {"video": "yapay.mp4", "panel": False,
                                       "karsilastirma": False})
    wait_done(server)
    summary = json.loads((server.app.out_dir / "yapay" / "ozet.json").read_text(encoding="utf-8"))
    assert summary["perspektif"] == [list(p) for p in OZEL]

    status, info = get_json(server, "/api/perspektif", {"video": "yapay.mp4", "noktalar": None})
    assert status == 200 and info["kaynak"] == "varsayilan"
    assert not (server.app.data_dir / "perspektifler.json").exists()


def test_perspektif_hatali_istekler(server):
    ters = [[0.6, 0.6], [0.4, 0.6], [0.9, 1.0], [0.1, 1.0]]
    for path, body in [
        ("/api/perspektif", {"video": "yapay.mp4", "noktalar": ters}),
        ("/api/perspektif", {"video": "yapay.mp4"}),
        ("/api/perspektif", {"video": "../yapay.mp4", "noktalar": None}),
        ("/api/perspektif/onizleme", {"video": "yapay.mp4", "noktalar": ters}),
        ("/api/perspektif/onizleme", {"video": "yapay.mp4", "noktalar": [list(p) for p in OZEL],
                                      "n": "abc"}),
        ("/api/calistir", {}),
    ]:
        status, data = get_json(server, path, body)
        assert status == 400 and data["hata"], (path, body)
    status, _ = get_json(server, "/api/perspektif?video=yok.mp4")
    assert status == 404
    assert not (server.app.data_dir / "perspektifler.json").exists()


def test_eksik_cizgi_parcasinda_olcum_bulunanlardan_yapilir():
    from lane.perspective import StraightnessReport

    nan = float("nan")
    full = StraightnessReport(320, 330, 960, 962, expected_width=640, image_width=1280)
    assert web.straightness_summary(full) == {
        "karar": "UYGUN", "eksik": [], "egiklik_px": 10, "egiklik_sinir_px": 26,
        "genislik_hatasi": 1, "genislik_siniri": 12}  # üstte 632 px, beklenen 640
    left_top_missing = full._replace(left_top=nan, right_top=1000)
    summary = web.straightness_summary(left_top_missing)
    assert summary["eksik"] == ["sol çizginin üstü"]
    assert summary["egiklik_px"] == 40 and summary["karar"] == "AYAR GEREK"  # sağ: 1000 − 960
    assert summary["genislik_hatasi"] == 0  # yalnız alt genişlik ölçülebildi
    empty = StraightnessReport(nan, nan, nan, nan, expected_width=640, image_width=1280)
    assert web.straightness_summary(empty)["karar"] == "ÖLÇÜLEMEDİ"
