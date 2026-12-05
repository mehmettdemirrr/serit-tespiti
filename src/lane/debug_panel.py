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
        outputs/yol/etiket/           her 10. karenin paneli + etiketler.csv (değerlendirme)
    Seçenekler: --start/--end (saniye), --ara-adim N (her N. karede tüm ara çıktılar PNG),
    --etiket-adim 0 (etiket karelerini kapatır), --cikti <klasör>.

Tek kare:
    python -m lane.debug_panel                              # yapay kare
    python -m lane.debug_panel --input data/yol.mp4 --kare 600
        → outputs/deneme/panel.png
"""

import argparse
import csv
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from lane import config, roi, video_io
from lane.perspective import PerspectiveTransform, draw_quad

# cv2.putText Türkçe karakter çizemez: etiketler ASCII'ye çevrilir
_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")


def to_ascii(text):
    return text.translate(_ASCII).encode("ascii", "replace").decode()


@lru_cache(maxsize=4)
def _perspective(size):
    return PerspectiveTransform(size)


def _even(n):
    return max(2, int(round(n)) // 2 * 2)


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
    """Küçültür; ince çizgiler (1–2 px kenarlar) kaybolmasın diye kapsama oranı karekökle
    parlatılır. Bir pikseli tamamen kaplayan çizgi aynen kalır, siyah zemin siyah kalır."""
    small = cv2.resize(img.astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA)
    return np.rint(255 * np.sqrt(small)).astype(np.uint8)


def _tile(img, size, title, thin=False, bottom=False):
    if thin:
        resized = shrink(img, size)
    else:
        resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return label(resized, title, bottom=bottom)


def tile_size(frame_shape):
    """Bir panel kutusunun (genişlik, yükseklik) boyutu; en-boy oranı kareyle aynı."""
    h, w = frame_shape[:2]
    tw = _even(config.PANEL_TILE_WIDTH)
    return tw, _even(tw * h / w)


# İkili görüntü taşıyan kutular: küçültülürken ince çizgiler parlatılır
THIN_TILES = {1, 2, 3, 4, 6}


def panel_images(result):
    """8 kutunun (başlık, görüntü) listesi, tam çözünürlükte."""
    h, w = result.frame.shape[:2]
    pt = _perspective((w, h))
    fit = result.fit
    edge_name = "Canny" if config.EDGE_METHOD == "canny" else "Sobel x"
    status = fit.method + (f" ({fit.reason})" if fit.reason else "")

    first = draw_quad(roi.draw_roi(result.frame), pt.src, config.SRC_DRAW_COLOR)
    return [
        (f"1 Kare {result.index}", first),
        ("2 Renk esigi (HLS L, LAB b)", binary_to_bgr(result.color_mask)),
        (f"3 Kenar ({edge_name})", binary_to_bgr(result.edge_mask)),
        ("4 Birlesim: yesil renk, mavi kenar",
         combined_to_bgr(result.color_mask, result.edge_mask)),
        ("5 ROI sonrasi", roi.draw_roi(result.roi_binary)),
        ("6 Kus bakisi", draw_quad(result.warped, pt.dst, config.SRC_DRAW_COLOR)),
        ("7 Pencereler + egriler", result.lane_vis),
        (f"8 Sonuc: {status}", result.output),
    ]


def make_panel(result):
    size = tile_size(result.frame.shape)
    tiles = [_tile(img, size, title, thin=i in THIN_TILES)
             for i, (title, img) in enumerate(panel_images(result))]
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])


def side_by_side(original, output):
    h, w = original.shape[:2]
    half = config.COMPARE_WIDTH / 2
    size = (_even(half), _even(half * h / w))
    # Etiket altta: sonuç karesinin sol üstünde hattın durum yazısı var
    left = _tile(original, size, "Giris", bottom=True)
    right = _tile(output, size, "Sonuc", bottom=True)
    return np.hstack([left, right])


# --- Videolar ve ara çıktılar ----------------------------------------------------


class OutputSet:
    """process_video'nun on_result'ına verilir: panel ve karşılaştırma videolarını yazar,
    istenen karelerde ara çıktıları ve etiket panellerini kaydeder."""

    CSV_FIELDS = ["kare", "saniye", "yontem", "gecerli", "neden", "etiket", "not"]

    def __init__(self, out_dir, fps, panel=True, compare=True, ara_adim=0, etiket_adim=10):
        self.out_dir = Path(out_dir)
        self.fps = fps
        self.want_panel, self.want_compare = panel, compare
        self.ara_adim, self.etiket_adim = ara_adim, etiket_adim
        self._stack = ExitStack()
        self._panel = self._compare = self._csv = None
        self.labelled = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def _writer(self, name, img):
        return self._stack.enter_context(
            video_io.VideoWriter(self.out_dir / name, self.fps, img.shape[1::-1]))

    def _csv_writer(self):
        if self._csv is None:
            path = self.out_dir / "etiket" / "etiketler.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            # utf-8-sig: Excel Türkçe karakterleri doğru açsın
            f = self._stack.enter_context(open(path, "w", newline="", encoding="utf-8-sig"))
            self._csv = csv.DictWriter(f, fieldnames=self.CSV_FIELDS, delimiter=";")
            self._csv.writeheader()
        return self._csv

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
            self._csv_writer().writerow({
                "kare": i, "saniye": f"{i / self.fps:.2f}", "yontem": result.fit.method,
                "gecerli": int(result.fit.valid), "neden": result.fit.reason,
                "etiket": "", "not": "",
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
            frame = load_frame(args.input, index)
        out = (args.cikti or Path("outputs/deneme")) / "panel.png"
        path, result = _single_frame(frame, index, out)
        print(f"Şerit: {result.fit.method} {result.fit.reason}".rstrip() + f" → {path}")
        return 0

    try:
        stats, outputs = run(args.input, args.cikti, args.start, args.end,
                             panel=not args.panelsiz, compare=not args.karsilastirmasiz,
                             ara_adim=args.ara_adim, etiket_adim=args.etiket_adim,
                             progress=not args.quiet)
    except (FileNotFoundError, IOError) as err:
        print(f"Hata: {err}", file=sys.stderr)
        return 1
    print(stats.summary())
    print(f"Çıktılar: {outputs.out_dir}"
          + (f" ({outputs.labelled} kare etiketlenmeyi bekliyor: etiket/etiketler.csv)"
             if outputs.labelled else ""))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
