"""Aşama 7 — Ara çıktı paneli ve karşılaştırma videosu (sorumlu: Semih).

Sözleşme
    make_panel(result)             -> BGR görüntü: FrameResult'tan 8 panelli düzen
                                      (orijinal, renk maskesi, kenar maskesi, birleşim,
                                      ROI, kuş bakışı, pencereler + eğriler, sonuç)
    side_by_side(original, output) -> BGR görüntü: giriş ve sonuç yan yana

0/1 ikili görüntüler gösterilirken 255 ile çarpılır.

Düzen (4 sütun × 2 satır, her kutu PANEL_TILE_WIDTH genişliğinde):
    1 Kare (ROI sarı, perspektif yamuğu mor) | 2 Renk eşiği | 3 Kenar  | 4 Birleşim
    5 ROI sonrası                             | 6 Kuş bakışı | 7 Pencereler + eğriler | 8 Sonuç
Birleşim kutusunda yalnız renkten gelen pikseller yeşil, yalnız kenardan gelenler mavi,
ikisinden de gelenler beyazdır.

Çıktı videoları (tek komut):
    python -m lane.debug_panel --input data/yol.mp4
        outputs/yol/sonuc.mp4         şerit alanı boyanmış video
        outputs/yol/panel.mp4         8 panelli ara çıktı videosu
        outputs/yol/karsilastirma.mp4 giriş ve sonuç yan yana
        outputs/yol/etiket/           her 10. karenin paneli + etiketler.csv (değerlendirme);
                                      yeniden çalıştırınca elle yazılan etiket/not korunur
    Seçenekler: --start/--end (saniye), --ara-adim N (her N. karede tüm ara çıktılar PNG),
    --etiket-adim 0 (etiket karelerini kapatır), --cikti <klasör>.

Tek kare:
    python -m lane.debug_panel                              # yapay kare
    python -m lane.debug_panel --input data/yol.mp4 --kare 600
        → outputs/deneme/panel.png
"""

import argparse
import csv
import os
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from lane import config, roi, video_io
from lane.perspective import PerspectiveTransform, draw_quad

# cv2.putText Türkçe karakter çizemez: etiketler ASCII'ye çevrilir
_ASCII = str.maketrans({**dict(zip("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")),
                        "–": "-", "—": "-", "→": "->", "×": "x", "±": "+-"})


def to_ascii(text):
    return text.translate(_ASCII).encode("ascii", "replace").decode()


@lru_cache(maxsize=4)
def _cached_perspective(size, src):
    return PerspectiveTransform(size, src=src)


def _perspective(size):
    # Anahtarda yamuk da var: use_video() videoya göre PERSPECTIVE_SRC'yi değiştirebilir
    return _cached_perspective(size, config.PERSPECTIVE_SRC)


def _even(n):
    return max(2, int(round(n)) // 2 * 2)


# Kapsama oranını karekökle parlatan tablo: ince çizgiler küçültmede kaybolmasın
_SQRT_LUT = np.rint(255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)


def binary_to_bgr(binary):
    """0/1 ikili görüntüyü siyah-beyaz BGR'ye çevirir."""
    return cv2.cvtColor(binary * 255, cv2.COLOR_GRAY2BGR)


def combined_to_bgr(color, edges):
    """Renk (yeşil) ve kenar (mavi) maskelerinin birleşimi; ikisi birden beyaz."""
    out = np.zeros((*color.shape, 3), dtype=np.uint8)
    out[color == 1] = config.PANEL_COLOR_ONLY
    out[edges == 1] = config.PANEL_EDGE_ONLY
    out[(color == 1) & (edges == 1)] = (255, 255, 255)
    return out


def label(img, text, scale=None, bottom=False):
    """Sol üst (bottom=True ise sol alt) köşeye yarı saydam koyu bant üstünde yazı
    yazılmış YENİ görüntü."""
    out = img.copy()
    h, w = out.shape[:2]
    scale = scale or w / 800
    thick = max(1, round(1.6 * scale))
    text = to_ascii(text)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = max(3, int(6 * scale))
    x1, band = min(w, tw + 2 * pad), min(h, th + base + 2 * pad)
    y0 = h - band if bottom else 0
    out[y0:y0 + band, :x1] = (out[y0:y0 + band, :x1] * 0.35).astype(np.uint8)
    cv2.putText(out, text, (pad, y0 + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thick, cv2.LINE_AA)
    return out


def shrink(img, size):
    """uint8 görüntüyü küçültür; ince çizgiler (1–2 px kenarlar) kaybolmasın diye kapsama
    oranı karekökle parlatılır. Bir pikseli tamamen kaplayan çizgi aynen kalır, siyah zemin
    siyah kalır. Tam çözünürlükte float'a çevrilmez: önce küçültülür, sonra tablo uygulanır."""
    return cv2.LUT(cv2.resize(img, size, interpolation=cv2.INTER_AREA), _SQRT_LUT)


def shrink_binary(binary, size):
    """0/1 ikili görüntünün küçültülmüş, parlatılmış tek kanallı hali (0–255)."""
    return shrink(binary * 255, size)


def _resize(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _scaled(points, factor):
    return np.asarray(points, dtype=np.float32) * factor


def tile_size(frame_shape):
    """Bir panel kutusunun (genişlik, yükseklik) boyutu; en-boy oranı kareyle aynı."""
    h, w = frame_shape[:2]
    tw = _even(config.PANEL_TILE_WIDTH)
    return tw, _even(tw * h / w)


def panel_tiles(result):
    """8 kutunun (başlık, görüntü) listesi, kutu boyutunda (tile_size).

    Her şey önce küçültülür, sonra boyanır ve çizilir; tam çözünürlükte yalnızca
    küçültme yapılır. Yamuk ve dikdörtgen küçük görüntüye ölçeklenmiş noktalarla çizilir.
    """
    h, w = result.frame.shape[:2]
    size = tile_size(result.frame.shape)
    k = size[0] / w
    pt = _perspective((w, h))
    roi_pts = _scaled(roi.roi_vertices(result.frame.shape), k)
    fit = result.fit
    edge_name = "Canny" if config.EDGE_METHOD == "canny" else "Sobel x"
    status = fit.method + (f" ({fit.reason})" if fit.reason else "")

    def outlined(img, points, color):
        return draw_quad(img, points, color, thickness=2)

    # Kapsama oranları (0–255): küçültme doğrusal olduğu için "yalnız renk" = renk − ikisi
    color_cov = _resize(result.color_mask * 255, size)
    edge_cov = _resize(result.edge_mask * 255, size)
    both_cov = _resize((result.color_mask & result.edge_mask) * 255, size)
    color = cv2.LUT(color_cov, _SQRT_LUT)
    edges = cv2.LUT(edge_cov, _SQRT_LUT)
    combined = np.zeros((size[1], size[0], 3), np.float32)
    for cov, bgr in ((cv2.subtract(color_cov, both_cov), config.PANEL_COLOR_ONLY),
                     (cv2.subtract(edge_cov, both_cov), config.PANEL_EDGE_ONLY),
                     (both_cov, (255, 255, 255))):
        weight = cv2.LUT(cov, _SQRT_LUT).astype(np.float32)[..., None]
        combined += weight * (np.array(bgr, np.float32) / 255)
    combined = np.clip(combined, 0, 255).astype(np.uint8)

    first = outlined(_resize(result.frame, size), roi_pts, config.ROI_DRAW_COLOR)
    first = outlined(first, _scaled(pt.src, k), config.SRC_DRAW_COLOR)
    roi_tile = outlined(cv2.cvtColor(shrink_binary(result.roi_binary, size),
                                     cv2.COLOR_GRAY2BGR), roi_pts, config.ROI_DRAW_COLOR)
    bird = outlined(_resize(result.warped, size), _scaled(pt.dst, k), config.SRC_DRAW_COLOR)
    return [
        (f"1 Kare {result.index}", first),
        ("2 Renk esigi (HLS L, LAB b)", cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)),
        (f"3 Kenar ({edge_name})", cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)),
        ("4 Birlesim: yesil renk, mavi kenar", combined),
        ("5 ROI sonrasi", roi_tile),
        ("6 Kus bakisi", bird),
        ("7 Pencereler + egriler", _resize(result.lane_vis, size)),
        (f"8 Sonuc: {status}", _resize(result.output, size)),
    ]


# Başlığı alta yazılan kutular: sonuç karesinin sol üstünde hattın durum yazısı var
BOTTOM_LABEL_TILES = {7}


def make_panel(result):
    tiles = [label(img, title, bottom=i in BOTTOM_LABEL_TILES)
             for i, (title, img) in enumerate(panel_tiles(result))]
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])


def side_by_side(original, output):
    h, w = original.shape[:2]
    half = config.COMPARE_WIDTH / 2
    size = (_even(half), _even(half * h / w))
    # Etiket altta: sonuç karesinin sol üstünde hattın durum yazısı var
    left = label(_resize(original, size), "Giris", bottom=True)
    right = label(_resize(output, size), "Sonuc", bottom=True)
    return np.hstack([left, right])


# --- Videolar ve ara çıktılar ----------------------------------------------------


class LabelTable:
    """etiket/etiketler.csv: değerlendirme için her N. karenin satırı.

    Hat her çalıştığında tablo yeniden yazılır, ama elle doldurulan sütunlar (etiket, not
    ve Excel'de sonradan eklenen sütunlar) kare numarasına göre korunur. Bu çalıştırmada
    işlenmeyen karelerin eski satırları da kalır. Dosya önce geçici bir dosyaya yazılıp
    sonra yerine konur; yarıda kesilen bir çalıştırma tabloyu bozmaz.

    Excel: Türkçe Windows'ta "CSV (noktalı virgülle ayrılmış)" kaydı cp1254 kodlamasıyla
    yazılır; tablo UTF-8 ya da cp1254 olarak okunur (read_labels).

    Yedek tablo (etiketler_yeni.csv): ana tablo okunamazsa ona dokunulmaz, ana tablo
    Excel'de açık olduğu için yerine konamazsa da yeni tablo buraya yazılır. Yedek varsa
    her çalıştırmada onun etiketleri de okunur; iki dosya aynı kareye farklı etiket
    veriyorsa son değiştirilen dosyanınki geçer. Ana tabloya başarıyla yazılınca yedeğin
    etiketleri ana tabloya taşınmış olur ve yedek etiketler_yeni_tasindi.csv adıyla
    kenara alınır (silinmez, bir daha okunmaz).
    """

    FIELDS = ["kare", "saniye", "yontem", "gecerli", "neden", "etiket", "not"]
    MANUAL = ["etiket", "not"]
    FALLBACK_NAME = "etiketler_yeni.csv"
    MOVED_NAME = "etiketler_yeni_tasindi.csv"

    def __init__(self, path):
        self.path = Path(path)
        self.fallback = self.path.with_name(self.FALLBACK_NAME)
        self.target = self.path
        self.rows = {}  # bu çalıştırmanın satırları, kare → satır
        self.old = {}  # dosyalardaki eski satırlar, kare → satır
        self.extra = []  # Excel'de eklenmiş sütunlar
        self.preserved = 0  # etiketi ya da notu korunan kare sayısı
        self.messages = []
        self._fallback_read = False

        sources = []  # (değiştirilme zamanı, satırlar, ek sütunlar)
        if self.path.exists():
            try:
                sources.append((self.path.stat().st_mtime, *read_labels(self.path)))
            except ValueError as err:
                self.target = self.fallback
                self.messages.append(
                    f"Uyarı: {self.path} okunamadı ({err}). Eski dosyaya dokunulmadı, "
                    f"yeni tablo {self.target.name} dosyasına yazılıyor.")
        if self.fallback.exists():
            try:
                sources.append((self.fallback.stat().st_mtime, *read_labels(self.fallback)))
                self._fallback_read = True
            except ValueError as err:
                raise ValueError(f"{self.fallback} okunamadı ({err}); etiketler kaybolmasın "
                                 "diye tablo yazılmadı. Dosyayı düzeltin ya da başka bir "
                                 "yere taşıyın.") from None
        for _mtime, rows, extra in sorted(sources, key=lambda s: s[0]):  # eskiden yeniye
            self.extra += [c for c in extra if c not in self.extra]
            for kare, row in rows.items():
                merged = self.old.setdefault(kare, dict(row))
                for name in self.MANUAL + extra:
                    if row.get(name):  # yeni dosyadaki dolu değer eskisinin yerine geçer
                        merged[name] = row[name]

    @property
    def fields(self):
        return self.FIELDS + self.extra

    def add(self, row):
        kare = int(row["kare"])
        old = self.old.get(kare, {})
        for name in self.MANUAL + self.extra:
            row[name] = old.get(name, "")
        if any(old.get(name) for name in self.MANUAL + self.extra):
            self.preserved += 1
        self.rows[kare] = row

    def _write(self, path, merged):
        tmp = path.with_name(path.name + ".tmp")
        # utf-8-sig: Excel Türkçe karakterleri doğru açsın; ';' Türkçe Excel'in ayırıcısı
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=self.fields, delimiter=";",
                                    extrasaction="ignore")
            writer.writeheader()
            for kare in sorted(merged):
                writer.writerow(merged[kare])
        try:
            os.replace(tmp, path)
        except PermissionError:
            os.remove(tmp)
            raise

    def save(self):
        merged = {**self.old, **self.rows}
        self.target.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._write(self.target, merged)
        except PermissionError:  # Windows: dosya Excel'de açık
            if self.target == self.fallback:
                raise
            self.messages.append(
                f"Uyarı: {self.target} başka bir programda açık olduğu için güncellenemedi; "
                f"tablo {self.FALLBACK_NAME} dosyasına yazıldı.")
            self.target = self.fallback
            self._write(self.target, merged)
        if self.target == self.path and self._fallback_read:
            moved = self.path.with_name(self.MOVED_NAME)
            try:
                os.replace(self.fallback, moved)
                self.messages.append(
                    f"{self.FALLBACK_NAME} içindeki etiketler {self.path.name} dosyasına taşındı; "
                    f"yedek {moved.name} adıyla kenara alındı. Bundan sonra {self.path.name} "
                    "dosyasını kullanın.")
            except PermissionError:  # Windows: yedek Excel'de açık (WinError 32)
                self.messages.append(
                    f"Uyarı: {self.FALLBACK_NAME} içindeki etiketler {self.path.name} dosyasına "
                    f"taşındı, ama yedek başka bir programda açık olduğu için kenara alınamadı. "
                    f"Excel'i kapatıp {self.FALLBACK_NAME} dosyasını silin; bundan sonra "
                    f"{self.path.name} dosyasını kullanın.")
        if self.preserved:
            self.messages.append(f"{self.preserved} karenin elle yazılmış etiketi/notu korundu.")
        return self.target


# Excel'in Türkçe Windows'ta CSV kaydettiği kodlama UTF-8 değil cp1254'tür
LABEL_ENCODINGS = ("utf-8-sig", "cp1254")


def read_labels(path):
    """etiketler.csv'yi okur: (kare → satır sözlüğü, ek sütunlar). Okunamazsa ValueError.

    Önce UTF-8 (hattın yazdığı), olmazsa cp1254 (Türkçe Excel'in kaydettiği) denenir;
    ayırıcı ';', ',' ya da sekme olabilir.
    """
    data = Path(path).read_bytes()
    for encoding in LABEL_ENCODINGS:
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("kodlama UTF-8 ya da cp1254 değil")
    lines = text.splitlines()
    try:
        delimiter = csv.Sniffer().sniff(lines[0], delimiters=";,\t").delimiter
    except (csv.Error, IndexError):
        delimiter = ";"
    reader = csv.DictReader(lines, delimiter=delimiter)
    if not reader.fieldnames or "kare" not in reader.fieldnames:
        raise ValueError("'kare' sütunu yok")
    rows = {}
    for row in reader:
        if not any((v or "").strip() for k, v in row.items() if k is not None):
            continue  # Excel'in sona eklediği boş satırlar
        try:
            kare = int(row["kare"])
        except (TypeError, ValueError):
            raise ValueError(f"geçersiz kare numarası: {row['kare']!r}") from None
        rows[kare] = {k: (v or "") for k, v in row.items() if k is not None}
    extra = [c for c in reader.fieldnames if c and c not in LabelTable.FIELDS]
    return rows, extra


class OutputSet:
    """process_video'nun on_result'ına verilir: panel ve karşılaştırma videolarını yazar,
    istenen karelerde ara çıktıları ve etiket panellerini kaydeder."""

    def __init__(self, out_dir, fps, panel=True, compare=True, ara_adim=0, etiket_adim=10):
        self.out_dir = Path(out_dir)
        self.fps = fps
        self.want_panel, self.want_compare = panel, compare
        self.ara_adim, self.etiket_adim = ara_adim, etiket_adim
        self._stack = ExitStack()
        self._panel = self._compare = None
        self.labelled = 0
        self.messages = []
        # Tablo işleme başlamadan okunur: okunamayan bir yedek varsa hata hemen çıksın
        self.labels = (LabelTable(self.out_dir / "etiket" / "etiketler.csv")
                       if etiket_adim else None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if self.labels is not None and self.labelled:
                self.labels.save()  # yarıda kesilse de işlenen kareler ve eski etiketler kalsın
                self.messages += self.labels.messages
        finally:
            self._stack.close()

    def _writer(self, name, img):
        return self._stack.enter_context(
            video_io.VideoWriter(self.out_dir / name, self.fps, img.shape[1::-1]))

    def __call__(self, result):
        from lane.pipeline import save_intermediates

        i = result.index
        panel = None
        if self.want_panel or (self.etiket_adim and i % self.etiket_adim == 0):
            panel = make_panel(result)
        if self.want_panel:
            if self._panel is None:
                self._panel = self._writer("panel.mp4", panel)
            self._panel.write(panel)
        if self.want_compare:
            pair = side_by_side(result.frame, result.output)
            if self._compare is None:
                self._compare = self._writer("karsilastirma.mp4", pair)
            self._compare.write(pair)
        if self.ara_adim and i % self.ara_adim == 0:
            folder = self.out_dir / "ara" / f"kare_{i:06d}"
            save_intermediates(result, folder)
            video_io.save_image(folder / "panel.png", panel if panel is not None
                                else make_panel(result))
        if self.etiket_adim and i % self.etiket_adim == 0:
            video_io.save_image(self.out_dir / "etiket" / f"kare_{i:06d}.png", panel)
            self.labels.add({
                "kare": i, "saniye": f"{i / self.fps:.2f}", "yontem": result.fit.method,
                "gecerli": int(result.fit.valid), "neden": result.fit.reason,
            })
            self.labelled += 1


def run(input_path, out_dir=None, start_s=0.0, end_s=None, panel=True, compare=True,
        ara_adim=0, etiket_adim=10, progress=True):
    """Videoyu işler; sonuç, panel ve karşılaştırma videolarını out_dir'e yazar."""
    from lane.pipeline import process_video

    input_path = Path(input_path)
    out_dir = Path(out_dir) if out_dir else Path("outputs") / input_path.stem
    fps = video_io.get_video_info(input_path).fps
    start = round(start_s * fps)
    end = None if end_s is None else round(end_s * fps)
    with OutputSet(out_dir, fps, panel, compare, ara_adim, etiket_adim) as outputs:
        stats = process_video(input_path, out_dir / "sonuc.mp4", start, end,
                              on_result=outputs, progress=progress)
    return stats, outputs


def _single_frame(frame, index, out_path):
    from lane.pipeline import LanePipeline

    h, w = frame.shape[:2]
    result = LanePipeline((w, h)).process(frame, index=index)
    return video_io.save_image(out_path, make_panel(result)), result


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lane.debug_panel")
    parser.add_argument("--input", type=Path, help="video ya da resim; yoksa yapay kare")
    parser.add_argument("--kare", type=int, default=None,
                        help="yalnızca bu karenin panelini PNG olarak yaz")
    parser.add_argument("--cikti", type=Path, default=None,
                        help="çıktı klasörü (varsayılan outputs/<video adı>)")
    parser.add_argument("--start", type=float, default=0.0, help="başlangıç (saniye)")
    parser.add_argument("--end", type=float, default=None, help="bitiş (saniye)")
    parser.add_argument("--panelsiz", action="store_true", help="panel videosunu yazma")
    parser.add_argument("--karsilastirmasiz", action="store_true",
                        help="karşılaştırma videosunu yazma")
    parser.add_argument("--ara-adim", type=int, default=0,
                        help="her N. karede tüm ara çıktıları PNG olarak kaydet (0: kapalı)")
    parser.add_argument("--etiket-adim", type=int, default=10,
                        help="her N. karenin panelini etiketleme için kaydet (0: kapalı)")
    parser.add_argument("--quiet", action="store_true", help="ilerleme çubuğunu gizle")
    args = parser.parse_args(argv)

    if args.input is None or args.kare is not None or (
            args.input.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}):
        if args.input is None:
            from lane import synthetic

            frame, index = synthetic.make_frame(curve=0.06, shadow=True).frame, 0
        else:
            from lane.perspective import load_frame

            index = args.kare or 0
            config.use_video(args.input)
            try:
                frame = load_frame(args.input, index)
            except (OSError, IndexError) as err:  # dosya yok, açılamıyor ya da kare yok
                print(f"Hata: {err}", file=sys.stderr)
                return 1
        out = (args.cikti or Path("outputs/deneme")) / "panel.png"
        path, result = _single_frame(frame, index, out)
        print(f"Şerit: {result.fit.method} {result.fit.reason}".rstrip() + f" → {path}")
        return 0

    try:
        stats, outputs = run(args.input, args.cikti, args.start, args.end,
                             panel=not args.panelsiz, compare=not args.karsilastirmasiz,
                             ara_adim=args.ara_adim, etiket_adim=args.etiket_adim,
                             progress=not args.quiet)
    except (OSError, ValueError) as err:  # dosya yok/açılamıyor, etiket tablosu okunamıyor
        print(f"Hata: {err}", file=sys.stderr)
        return 1
    print(stats.summary())
    print(f"Çıktılar: {outputs.out_dir}")
    if outputs.labels is not None and outputs.labelled:
        print(f"Etiket tablosu: {outputs.labels.target} ({outputs.labelled} kare)")
    for message in outputs.messages:
        print(message)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
