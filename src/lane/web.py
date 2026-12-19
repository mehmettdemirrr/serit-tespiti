"""Web arayüzü: videoyu tarayıcıdan seçip işlemek ve sonuçları izlemek (sorumlu: Mehmet).

Başlatma
    python -m lane.web                 # http://127.0.0.1:8000 tarayıcıda açılır
    python -m lane.web --port 8080 --tarayicisiz
    Windows'ta proje klasöründeki arayuz.bat'a çift tıklamak da aynısını yapar.

Sayfa data/ klasöründeki videoları listeler. Bilgisayardan seçilen video da data/'ya kopyalanır.
"Perspektifi ayarla" bir karede dört noktayı sürükletir, kuş bakışını ve düzlük ölçümünü
(perspective.measure_straightness) anında gösterir; kaydedilen yamuk data/perspektifler.json'a
yazılır (config.PERSPECTIVE_FILE) ve komut satırı araçları da onu kullanır. "Çalıştır" videoyu
işler ve işlenen son kareyi canlı gösterir.
Sonuç, 8 panel ve karşılaştırma videoları outputs/web/<video adı>/ altına yazılır; sayılar
ozet.json'dadır. Videolar tarayıcının oynatabildiği bir biçimde yazılır (WEB_FORMATS): Windows'ta
Media Foundation ile H.264 (.mp4), olmazsa FFmpeg ile VP8 (.webm). OpenCV'nin FFmpeg'i H.264'ü
ancak ayrı bir DLL ile yazabiliyor, bu yüzden o yol kullanılmaz.

Aynı anda tek video işlenir, çünkü perspektif yamuğu config'te tek bir genel değerdir
(config.use_video). Sunucu yalnız bu bilgisayardan (127.0.0.1) açılabilir.

Uçlar
    GET  /                          sayfa (lane/arayuz/index.html)
    GET  /api/videolar              data/ içindeki videolar, varsa son sonuçları ve işin durumu
    GET  /api/durum                 çalışan ya da son işin durumu
    GET  /api/kare.jpg?video=&n=&w= videonun n. karesi, en çok w px genişlikte
    GET  /api/onizleme/<tür>.jpg    işlenen son kare (tür: sonuc | panel)
    GET  /api/perspektif?video=     videonun yamuğu, kaynağı, ROI ve hedef dikdörtgen
    POST /api/perspektif/onizleme   {"video", "n", "noktalar"}: kuş bakışı resmi + düzlük raporu
    POST /api/perspektif            {"video", "noktalar"} kaydeder; noktalar null ise kaydı siler
    GET  /sonuclar/<video>/<dosya>  sonuç dosyaları (Range destekli, video ileri sarılabilsin)
    POST /api/yukle                 gövde: video dosyası; X-Dosya-Adi başlığında URL kodlu ad
    POST /api/calistir              {"video", "bas", "son", "panel", "karsilastirma"}
    POST /api/durdur                çalışan işi durdurur (o ana kadarki videolar kalır)
"""

import argparse
import base64
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import webbrowser
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import cv2
import numpy as np

from lane import config, roi, threshold, video_io
from lane.debug_panel import make_panel, side_by_side, to_ascii
from lane.perspective import MAX_TILT, PerspectiveTransform, measure_straightness
from lane.pipeline import LanePipeline

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
# Tarayıcının oynatabildiği biçimler, deneme sırasıyla: (uzantı, OpenCV arka ucu, FourCC, ayarlar).
# 1280×720 karede ölçüm: H.264 kare başına ~5 ms ama bit hızı ayarlanamıyor (~25 Mbit/sn);
# VP8 her işletim sisteminde var, kare başına ~100 ms (BackgroundWriter ile paralel).
WEB_FORMATS = (
    (".mp4", cv2.CAP_MSMF, "H264", ()),
    (".webm", cv2.CAP_FFMPEG, "VP80", (cv2.VIDEOWRITER_PROP_BITRATE, 4_000_000)),
)
KINDS = ("sonuc", "panel", "karsilastirma")
SUMMARY_FILE = "ozet.json"
PREVIEW_INTERVAL = 0.25  # canlı önizleme en fazla saniyede 4 kez kodlanır
PAGE = Path(__file__).with_name("arayuz") / "index.html"
_UPLOAD_PREFIX = "~"  # yüklenmekte olan dosya; listede gösterilmez
# debug_panel'in çıktı adları: data/'ya kopyalanmış eski sonuç videoları giriş videosu değildir
OUTPUT_STEMS = set(KINDS)


def output_names():
    """Bir sonuç klasöründe bulunabilecek bütün dosya adları."""
    return {f"{kind}{fmt[0]}" for kind in KINDS for fmt in WEB_FORMATS} | {SUMMARY_FILE}


def open_web_writer(base_path, fps, size, formats=None):
    """WEB_FORMATS'ta bu bilgisayarda açılabilen ilk biçimle BackgroundWriter açar.
    base_path uzantısızdır; döner: (yazıcı, dosya yolu)."""
    errors = []
    for ext, api, codec, params in formats or WEB_FORMATS:
        path = Path(f"{base_path}{ext}")
        try:
            return BackgroundWriter(path, fps, size, codec=codec, api=api, params=params), path
        except (IOError, cv2.error) as exc:
            path.unlink(missing_ok=True)
            errors.append(f"{codec}: {exc}")
    raise IOError("Tarayıcının oynatabileceği video yazılamadı (" + "; ".join(errors) + ")")


def straightness_summary(report):
    """measure_straightness raporunu sayfa için özetler. Kesikli ya da silik bir çizgi kuş
    bakışının üst/alt üçte birinde hiç görünmeyebilir; o zaman ölçüm bulunan kısımlardan yapılır
    ve eksikler listelenir (perspective.StraightnessReport.summary'deki eşiklerle)."""
    r = report
    parts = {"sol çizginin üstü": r.left_top, "sol çizginin altı": r.left_bottom,
             "sağ çizginin üstü": r.right_top, "sağ çizginin altı": r.right_bottom}
    missing = [name for name, x in parts.items() if not np.isfinite(x)]
    tilts = [abs(top - bottom) for top, bottom in ((r.left_top, r.left_bottom),
                                                   (r.right_top, r.right_bottom))
             if np.isfinite(top) and np.isfinite(bottom)]
    widths = [abs(right - left - r.expected_width) for left, right in
              ((r.left_bottom, r.right_bottom), (r.left_top, r.right_top))
              if np.isfinite(left) and np.isfinite(right)]
    tilt = max(tilts) if tilts else None
    error = max(widths) / r.expected_width if widths else None
    tilt_limit = MAX_TILT * r.image_width
    error_limit = config.LANE_WIDTH_TOLERANCE / 2
    if tilt is None and error is None:
        verdict = "ÖLÇÜLEMEDİ"
    elif (tilt is None or tilt <= tilt_limit) and (error is None or error <= error_limit):
        verdict = "UYGUN"
    else:
        verdict = "AYAR GEREK"
    return {"karar": verdict, "eksik": missing,
            "egiklik_px": None if tilt is None else round(float(tilt)),
            "egiklik_sinir_px": round(tilt_limit),
            "genislik_hatasi": None if error is None else round(100 * float(error)),
            "genislik_siniri": round(100 * error_limit)}


class Busy(Exception):
    """Başka bir video işlenirken yeni iş istendi."""


def jpeg(img, max_width=960, quality=80):
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG kodlanamadı")
    return buf.tobytes()


def safe_name(raw):
    """Yüklenen dosyanın adını data/ içinde güvenle kullanılabilir hale getirir.
    Harf (Türkçe dahil), rakam, _ ve - dışındaki karakterler _ olur; uzantı küçük harfe çevrilir."""
    name = Path(str(raw).replace("\\", "/")).name.strip()
    stem, ext = os.path.splitext(name)
    if ext.lower() not in VIDEO_EXTS:
        kinds = ", ".join(sorted(e[1:] for e in VIDEO_EXTS))
        raise ValueError(f"Desteklenmeyen dosya türü ({ext or 'uzantısız'}); "
                         f"desteklenenler: {kinds}")
    stem = re.sub(r"[^\w\-]+", "_", stem).strip("_") or "video"
    return stem + ext.lower()


class BackgroundWriter:
    """video_io.VideoWriter'ı ayrı bir iş parçacığında çalıştırır. VP8 kodlaması kare başına
    80–120 ms sürüyor; OpenCV kodlarken Python kilidini (GIL) bıraktığı için üç video ve şerit
    hattı farklı çekirdeklerde aynı anda ilerler."""

    def __init__(self, path, fps, size, codec="VP80", api=cv2.CAP_ANY, params=(), backlog=8):
        self._writer = video_io.VideoWriter(path, fps, size, codec=codec, api=api, params=params)
        self._queue = queue.Queue(maxsize=backlog)  # bellek sınırlı kalsın
        self._error = None
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name=f"yazici-{Path(path).stem}")
        self._thread.start()

    def _loop(self):
        while (frame := self._queue.get()) is not None:
            if self._error is None:
                try:
                    self._writer.write(frame)
                except Exception as exc:  # write()/close() çağıranın iş parçacığında fırlatılır
                    self._error = exc

    def write(self, frame):
        if self._error is not None:
            raise self._error
        self._queue.put(frame)

    def close(self):
        self._queue.put(None)
        self._thread.join()
        self._writer.close()
        if self._error is not None:
            raise self._error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Job:
    """Çalışan ya da biten tek işin durumu. İşleyen iş parçacığı yazar, istekler snapshot() okur."""

    def __init__(self, video, start, total, fps, kinds):
        self.video = video
        self.start_frame = start
        self.total = max(total, 0)
        self.fps = fps
        self.kinds = kinds
        self.state = "calisiyor"  # calisiyor | bitti | durduruldu | hata
        self.error = ""
        self.done = 0
        self.last_index = None
        self.methods = Counter()
        self.cancel = threading.Event()
        self.thread = None
        self._started = time.monotonic()
        self._elapsed = None
        self._previews = {}
        self._preview_version = 0
        self._lock = threading.Lock()

    def frame_done(self, index, method, previews=None):
        with self._lock:
            self.done += 1
            self.last_index = index
            self.methods[method] += 1
            if previews:
                self._previews = previews
                self._preview_version += 1

    def finish(self, state, error=""):
        with self._lock:
            self.state, self.error = state, error
            self._elapsed = time.monotonic() - self._started

    def preview(self, kind):
        with self._lock:
            return self._previews.get(kind)

    def elapsed(self):
        return self._elapsed if self._elapsed is not None else time.monotonic() - self._started

    def counts(self):
        m = self.methods
        own = m["pencere"] + m["onceki"]
        return {"kare": self.done, "kendi": own, "takip": m["takip"], "yok": m["yok"],
                "gosterilen": own + m["takip"], "yontem": dict(m)}

    def snapshot(self):
        with self._lock:
            elapsed = self.elapsed()
            speed = self.done / elapsed if elapsed > 0 else 0.0
            left = None
            if self.state == "calisiyor" and speed > 0:
                left = round(max(self.total - self.done, 0) / speed)
            return {"durum": self.state, "video": self.video, "islenen": self.done,
                    "toplam": self.total, "kare_no": self.last_index, "fps": self.fps,
                    "gecen_sn": round(elapsed, 1), "hiz": round(speed, 1), "kalan_sn": left,
                    "hata": self.error, "onizleme": self._preview_version,
                    "turler": self.kinds, **self.counts()}


class App:
    """Sunucunun durumu: video klasörü, çıktı klasörü ve tek iş."""

    def __init__(self, data_dir="data", out_dir=Path("outputs") / "web"):
        self.data_dir = Path(data_dir)
        self.out_dir = Path(out_dir)
        self.job = None
        self._lock = threading.Lock()
        self._info_cache = {}
        self._frames = {}  # perspektif ayarında aynı kare her sürüklemede yeniden okunmasın
        self._frames_lock = threading.Lock()

    # --- Videolar ---------------------------------------------------------------------
    def _info(self, path):
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self._info_cache.get(path.name)
        if cached is None or cached[0] != key:
            try:
                info = video_io.get_video_info(path)
            except (IOError, FileNotFoundError):
                info = None
            cached = self._info_cache[path.name] = (key, info)
        return cached[1]

    def video_path(self, name):
        if (not isinstance(name, str) or not name or Path(name).name != name
                or name.startswith((".", _UPLOAD_PREFIX))):
            raise ValueError("Geçersiz video adı")
        path = self.data_dir / name
        if path.suffix.lower() not in VIDEO_EXTS or not path.is_file():
            raise FileNotFoundError(f"Video bulunamadı: {name}")
        return path

    def result_dir(self, video_name):
        # Yalnız ASCII: Media Foundation Türkçe karakterli yola yazamıyor
        stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", to_ascii(Path(video_name).stem)).strip("_")
        return self.out_dir / (stem or "video")

    def _result(self, path):
        folder = self.result_dir(path.name)
        summary_path = folder / SUMMARY_FILE
        if not summary_path.is_file():
            return None
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        version = summary_path.stat().st_mtime_ns // 1_000_000
        base = f"/sonuclar/{quote(folder.name)}/"
        files = {}
        for kind in KINDS:
            for ext, *_ in WEB_FORMATS:
                if (folder / f"{kind}{ext}").is_file():
                    files[kind] = f"{base}{kind}{ext}?v={version}"
                    break
        summary["dosyalar"] = files
        return summary

    def videos(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for path in sorted(self.data_dir.iterdir(), key=lambda p: p.name.casefold()):
            if (not path.is_file() or path.suffix.lower() not in VIDEO_EXTS
                    or path.name.startswith((".", _UPLOAD_PREFIX))
                    or path.stem.casefold() in OUTPUT_STEMS):
                continue
            items.append(self._entry(path))
        return items

    def _entry(self, path):
        info = self._info(path)
        entry = {"ad": path.name, "boyut_mb": round(path.stat().st_size / 2**20, 1),
                 "surum": path.stat().st_mtime_ns // 1_000_000,
                 "perspektif": config.perspective_source(path)[1],
                 "yamuk": [list(p) for p in config.perspective_for(path)],
                 "sonuc": self._result(path)}
        if info is None:
            entry["hata"] = "Video açılamadı"
        else:
            entry.update(genislik=info.width, yukseklik=info.height, fps=round(info.fps, 3),
                         kare=info.frame_count, sure=round(info.duration, 1))
        return entry

    def _frame(self, path, index):
        info = self._info(path)
        if info is None:
            raise FileNotFoundError("Video açılamadı")
        index = min(max(int(index), 0), max(info.frame_count - 1, 0))
        key = (path.name, path.stat().st_mtime_ns, index)
        with self._frames_lock:
            frame = self._frames.get(key)
        if frame is None:
            frame = video_io.read_frame(path, index)
            with self._frames_lock:
                if len(self._frames) >= 4:
                    self._frames.pop(next(iter(self._frames)))
                self._frames[key] = frame
        return frame

    # --- Perspektif ---------------------------------------------------------------------
    def perspective(self, name):
        path = self.video_path(name)
        quad, source = config.perspective_source(path)
        return {"video": name, "noktalar": [list(p) for p in quad], "kaynak": source,
                "roi": [list(p) for p in config.ROI_VERTICES],
                "hedef": [list(p) for p in config.PERSPECTIVE_DST]}

    def perspective_preview(self, video, noktalar, n=0):
        """Verilen yamukla kuş bakışı (üstte renkli, altta eşiklenmiş) ve düzlük ölçümü."""
        path = self.video_path(video)
        quad = config.check_quad(noktalar)
        frame = self._frame(path, n)
        h, w = frame.shape[:2]
        pt = PerspectiveTransform((w, h), src=quad)
        binary = pt.warp(roi.apply_roi(threshold.threshold(frame)))  # hattaki sırayla
        report = measure_straightness(binary)
        images = [pt.warp(frame), np.dstack([binary * 255] * 3).astype(np.uint8)]
        for img in images:  # beklenen çizgi yerleri: hedef dikdörtgenin dikey kenarları
            for x in pt.dst[:2, 0]:
                cv2.line(img, (round(x), 0), (round(x), h - 1), config.SRC_DRAW_COLOR, 3,
                         cv2.LINE_AA)
        divider = np.full((max(h // 60, 4), w, 3), 255, np.uint8)
        picture = jpeg(np.vstack([images[0], divider, images[1]]), max_width=900)
        return {
            "resim": "data:image/jpeg;base64," + base64.b64encode(picture).decode("ascii"),
            "rapor": straightness_summary(report),
            "roi_kapsama": round(100 * roi.coverage(quad, (h, w)), 1),
        }

    def save_perspective(self, video, noktalar):
        path = self.video_path(video)
        config.save_perspective(path, noktalar)
        return self.perspective(video)

    def frame_jpeg(self, name, index=0, max_width=480):
        max_width = min(max(int(max_width), 64), 1920)
        return jpeg(self._frame(self.video_path(name), index), max_width=max_width)

    def upload(self, raw_name, stream, length):
        """stream'den length bayt okur, data/'ya kaydeder; video açılamazsa siler."""
        name = safe_name(raw_name)
        stem, ext = os.path.splitext(name)
        if stem.casefold() in OUTPUT_STEMS:  # listede gizlenen adlarla karışmasın
            stem = f"{stem}_video"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        dest = self.data_dir / f"{stem}{ext}"
        n = 2
        while dest.exists():
            dest = self.data_dir / f"{stem}_{n}{ext}"
            n += 1
        tmp = self.data_dir / f"{_UPLOAD_PREFIX}{dest.name}"
        try:
            remaining = length
            with open(tmp, "wb") as f:
                while remaining:
                    chunk = stream.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ConnectionError("Yükleme yarıda kesildi")
                    f.write(chunk)
                    remaining -= len(chunk)
            try:
                info = video_io.get_video_info(tmp)
                video_io.read_frame(tmp, 0)
            except (IOError, IndexError):
                info = None
            if info is None or info.width == 0:
                raise ValueError("Dosya video olarak açılamadı")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        return self._entry(dest)

    # --- İş ---------------------------------------------------------------------------
    def status(self):
        return self.job.snapshot() if self.job else {"durum": "bos"}

    def preview(self, kind):
        return self.job.preview(kind) if self.job else None

    def start(self, video, bas=0.0, son=None, panel=True, karsilastirma=True):
        path = self.video_path(video)
        with self._lock:
            if self.job and self.job.state == "calisiyor":
                raise Busy(f"Şu an {self.job.video} işleniyor; bitmesini bekleyin ya da durdurun")
            info = video_io.get_video_info(path)
            try:
                bas = max(float(bas or 0), 0.0)
                son = None if son in (None, "") else float(son)
            except (TypeError, ValueError):
                raise ValueError("Başlangıç ve bitiş saniye olarak sayı olmalı") from None
            start = round(bas * info.fps)
            end = None if son is None else round(son * info.fps)
            if start >= info.frame_count:
                raise ValueError(f"Başlangıç videonun sonundan sonra (video {info.duration:.1f} sn)")
            if end is not None and end <= start:
                raise ValueError("Bitiş başlangıçtan sonra olmalı")
            total = (min(end, info.frame_count) if end is not None else info.frame_count) - start
            kinds = ["sonuc"] + ["panel"] * bool(panel) + ["karsilastirma"] * bool(karsilastirma)
            job = Job(path.name, start, total, info.fps, kinds)
            job.thread = threading.Thread(target=self._run, args=(job, path, info, start, end),
                                          name="serit-isi", daemon=True)
            self.job = job
            job.thread.start()
        return job.snapshot()

    def stop(self, wait=None):
        job = self.job
        if job and job.state == "calisiyor":
            job.cancel.set()
            if wait and job.thread:
                job.thread.join(wait)
        return self.status()

    def _run(self, job, path, info, start, end):
        folder = self.result_dir(path.name)
        folder.mkdir(parents=True, exist_ok=True)
        for name in output_names():  # önceki çalıştırma karışmasın
            (folder / name).unlink(missing_ok=True)
        state, error, src = "bitti", "", None
        try:
            src = config.use_video(path)
            pipe = LanePipeline(info.size)
            writers = {}
            last_preview = 0.0
            with ExitStack() as stack:
                for index, frame in video_io.read_frames(path, start, end):
                    if job.cancel.is_set():
                        state = "durduruldu"
                        break
                    result = pipe.process(frame, index=index)
                    images = {"sonuc": result.output}
                    if "panel" in job.kinds:
                        images["panel"] = make_panel(result)
                    if "karsilastirma" in job.kinds:
                        images["karsilastirma"] = side_by_side(result.frame, result.output)
                    for kind, img in images.items():
                        if kind not in writers:
                            writer, _ = open_web_writer(folder / kind, info.fps, img.shape[1::-1])
                            writers[kind] = stack.enter_context(writer)
                        writers[kind].write(img)
                    previews = None
                    now = time.monotonic()
                    if now - last_preview >= PREVIEW_INTERVAL:
                        last_preview = now
                        panel = images.get("panel")
                        previews = {"sonuc": jpeg(result.output),
                                    "panel": jpeg(panel if panel is not None
                                                  else make_panel(result), max_width=1440)}
                    job.frame_done(index, result.fit.method, previews)
        except Exception as exc:  # sayfada gösterilsin, sunucu çalışmaya devam etsin
            traceback.print_exc()
            state, error = "hata", f"{type(exc).__name__}: {exc}"
        try:  # özet durum değişmeden yazılır: sayfa "bitti"yi görünce özet hazır olsun
            if job.done:
                self._write_summary(job, folder, src, state, error)
        finally:
            job.finish(state, error)

    def _write_summary(self, job, folder, src, state, error):
        elapsed = job.elapsed()
        summary = {
            "video": job.video, "tarih": datetime.now().isoformat(timespec="seconds"),
            "durum": state, "tamamlandi": state == "bitti", "hata": error,
            "fps": job.fps, "baslangic_kare": job.start_frame, "toplam": job.total,
            "sure_sn": round(elapsed, 1), "hiz": round(job.done / elapsed, 1) if elapsed else 0,
            "turler": job.kinds,
            "perspektif": [list(map(float, p)) for p in src] if src is not None else None,
            **job.counts(),
        }
        (folder / SUMMARY_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")

    def result_path(self, folder_name, file_name):
        if Path(folder_name).name != folder_name or folder_name.startswith("."):
            raise FileNotFoundError(folder_name)
        if file_name not in output_names():
            raise FileNotFoundError(file_name)
        path = self.out_dir / folder_name / file_name
        if not path.is_file():
            raise FileNotFoundError(file_name)
        return path


# --- HTTP ---------------------------------------------------------------------------------
_CONTENT_TYPES = {".mp4": "video/mp4", ".webm": "video/webm",
                  ".json": "application/json; charset=utf-8"}
_DISCONNECTS = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)


class _Handler(BaseHTTPRequestHandler):
    server_version = "SeritTespiti/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # her isteği yazıp konsolu doldurmasın
        pass

    @property
    def app(self):
        return self.server.app

    # --- Yanıtlar ---
    def _send(self, status, body, content_type, cache=False, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status, message):
        self._json({"hata": message}, status)

    def _file(self, path):
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if match and (match[1] or match[2]):
            if match[1]:
                start = int(match[1])
                end = min(int(match[2]), size - 1) if match[2] else size - 1
            else:  # "bytes=-N": son N bayt
                start = max(size - int(match[2]), 0)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type",
                         _CONTENT_TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = f.read(min(1 << 18, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _dispatch(self, routes):
        """routes: (yol, işleyici); "/" ile biten yol (kök hariç) önek olarak eşleşir."""
        url = urlsplit(self.path)
        route = unquote(url.path)
        try:
            for prefix, handler in routes:
                is_prefix = prefix.endswith("/") and prefix != "/"
                if route == prefix or (is_prefix and route.startswith(prefix)):
                    return handler(route[len(prefix):], parse_qs(url.query))
            self._error(404, "Bulunamadı")
        except _DISCONNECTS:
            self.close_connection = True
        except Busy as exc:
            self._error(409, str(exc))
        except ValueError as exc:
            self._error(400, str(exc))
        except FileNotFoundError as exc:
            self._error(404, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._error(500, f"{type(exc).__name__}: {exc}")

    # --- GET ---
    def do_GET(self):
        self._dispatch([
            ("/", self._page), ("/index.html", self._page),
            ("/api/videolar", lambda _, __: self._json(
                {"videolar": self.app.videos(), "is": self.app.status()})),
            ("/api/durum", lambda _, __: self._json(self.app.status())),
            ("/api/kare.jpg", self._frame_jpeg),
            ("/api/perspektif", lambda _, q: self._json(
                self.app.perspective(q.get("video", [""])[0]))),
            ("/api/onizleme/", self._preview),
            ("/sonuclar/", self._result),
        ])

    do_HEAD = do_GET

    def _page(self, _rest, _query):
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def _frame_jpeg(self, _rest, query):
        video = query.get("video", [""])[0]
        try:
            index = int(query.get("n", ["0"])[0])
        except ValueError:
            raise ValueError("n bir kare numarası olmalı") from None
        try:
            width = int(query.get("w", ["480"])[0])
        except ValueError:
            raise ValueError("w bir genişlik olmalı") from None
        self._send(200, self.app.frame_jpeg(video, index, width), "image/jpeg", cache=True)

    def _preview(self, rest, _query):
        kind = rest.removesuffix(".jpg")
        data = self.app.preview(kind)
        if data is None:
            raise FileNotFoundError("Önizleme yok")
        self._send(200, data, "image/jpeg")

    def _result(self, rest, _query):
        parts = rest.split("/")
        if len(parts) != 2:
            raise FileNotFoundError(rest)
        self._file(self.app.result_path(*parts))

    # --- POST ---
    def do_POST(self):
        self._dispatch([
            ("/api/yukle", self._upload),
            ("/api/calistir", lambda _, __: self._json(self.app.start(**self._body(
                {"video", "bas", "son", "panel", "karsilastirma"}, required={"video"})))),
            ("/api/perspektif/onizleme", lambda _, __: self._json(self.app.perspective_preview(
                **self._body({"video", "n", "noktalar"}, required={"video", "noktalar"})))),
            ("/api/perspektif", lambda _, __: self._json(self.app.save_perspective(
                **self._body({"video", "noktalar"}, required={"video", "noktalar"})))),
            ("/api/durdur", lambda _, __: self._json(self.app.stop())),
        ])

    def _body(self, known, required=()):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise ValueError("İstek gövdesi JSON değil") from None
        if not isinstance(data, dict):
            raise ValueError("İstek gövdesi bir JSON nesnesi olmalı")
        missing = set(required) - set(data)
        if missing:
            raise ValueError("Eksik alan: " + ", ".join(sorted(missing)))
        return {k: v for k, v in data.items() if k in known}

    def _upload(self, _rest, _query):
        length = self.headers.get("Content-Length")
        if not length:
            self.close_connection = True
            return self._error(411, "Dosya boyutu (Content-Length) gerekli")
        try:
            entry = self.app.upload(unquote(self.headers.get("X-Dosya-Adi", "")),
                                    self.rfile, int(length))
        except ValueError:
            self.close_connection = True  # gövdenin okunmamış kısmı bağlantıda kalmasın
            raise
        self._json({"video": entry})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Windows'ta SO_REUSEADDR, kullanılan bir porta ikinci sunucunun da bağlanmasına izin verir
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, app):
        super().__init__(address, _Handler)
        self.app = app

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (*_DISCONNECTS, TimeoutError)):
            return  # tarayıcı videoyu sararken bağlantıyı kapatır; hata değil
        super().handle_error(request, client_address)


def make_server(app, host="127.0.0.1", port=8000, tries=10):
    """port doluysa sonraki tries-1 portu dener; port=0 boş bir port seçer."""
    for p in [port] if port == 0 else range(port, port + tries):
        try:
            return _Server((host, p), app)
        except OSError:
            if p == port + tries - 1:
                raise
    raise OSError("Boş port bulunamadı")


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lane.web",
                                     description="Şerit tespiti web arayüzü")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--veri", type=Path, default=Path("data"), help="video klasörü")
    parser.add_argument("--cikti", type=Path, default=Path("outputs") / "web",
                        help="sonuçların yazılacağı klasör")
    parser.add_argument("--tarayicisiz", action="store_true",
                        help="tarayıcıyı kendiliğinden açma")
    args = parser.parse_args(argv)

    app = App(args.veri, args.cikti)
    server = make_server(app, port=args.port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Şerit tespiti arayüzü: {url}")
    print(f"Videolar: {args.veri.resolve()}  ·  Sonuçlar: {args.cikti.resolve()}")
    print("Kapatmak için bu pencerede Ctrl+C'ye basın.")
    if not args.tarayicisiz:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatılıyor...")
    finally:
        app.stop(wait=10)  # yarım videolar düzgün kapansın
        server.server_close()


if __name__ == "__main__":
    _main()
