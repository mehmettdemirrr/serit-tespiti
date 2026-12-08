"""Aşama 2 — Eşikleme (sorumlu: Semih).

Sözleşme
    threshold_parts(frame) -> ThresholdParts(color, edges, binary)
    threshold(frame)       -> binary
    Girdi : BGR kare (H×W×3, uint8)
    Çıktı : H×W, uint8, 0/1 değerli ikili görüntüler. `binary` renk ve kenar
            maskelerinin birleşimidir. 8 panelli görünüm için renk ve kenar
            maskeleri ayrı ayrı da döner.

Yöntem
    1. Gauss bulanıklığı (BLUR_KERNEL) gürültüyü ve asfalt dokusunu bastırır.
    2. Renk: beyaz çizgi HLS'nin L (parlaklık) kanalında, sarı çizgi LAB'ın b (mavi–sarı)
       kanalında aranır. Sabit bir eşik gölgede çizgiyi kaçırır, açık renkli betonda da
       bütün yolu çizgi sayar. Bu yüzden her kanalda iki koşul birlikte aranır:
         - mutlak alt sınır (WHITE_L_MIN, YELLOW_B_MIN): karanlık gürültüyü eler;
         - çevresine göre fark (WHITE_CONTRAST_MIN, YELLOW_CONTRAST_MIN): yatay bir
           "top-hat" (görüntü − morfolojik açma) ile ölçülür. Açma, LINE_KERNEL_WIDTH'ten
           dar parlak şeritleri siler; farkı yalnızca çizgi gibi dar ve çevresinden parlak
           bölgeler verir. Gölge de geniş parlak zemin de çizgi sayılmaz.
    3. Kenar: L kanalında yatay Sobel. Değerler gri düzey basamağı ölçeğindedir (karenin
       en büyük değerine bölünmez; böylece eşik kareden kareye oynamaz). İki eleme var:
         - yön (SOBEL_DIR_THRESH): yatay kenarlar (gölge sınırı, yol eki) atılır;
         - çift kenar (EDGE_REQUIRE_PAIR): bir çizgi, soldan karanlık→aydınlık, sağdan
           aydınlık→karanlık iki kenar verir. Karşı kenarı LINE_KERNEL_WIDTH içinde
           olmayan kenarlar (gölge sınırı, asfalt yaması) atılır.
       EDGE_METHOD = "canny" seçilirse kenarlar cv2.Canny ile bulunur (yön/çift elemesi yok).
    4. Birleşim: binary = renk VEYA kenar.

Tek kare denemesi ve canlı ayar:
    python -m lane.threshold                       # yapay gölgeli kare → outputs/deneme/
    python -m lane.threshold data/yol.mp4 --kare 600
    python -m lane.threshold ayar data/yol.mp4 --kare 600
        Kaydırıcılarla eşikleri değiştirip sonucu canlı görürsünüz. k: config satırlarını
        yazdır, n/p: 10 kare ileri/geri, Esc: çık.
"""

import argparse
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from lane import config

# Ayar aracında değiştirilebilen config adları ve kaydırıcı aralıkları
TUNABLE = {
    "WHITE_L_MIN": (0, 255),
    "WHITE_CONTRAST_MIN": (0, 255),
    "YELLOW_B_MIN": (128, 255),
    "YELLOW_CONTRAST_MIN": (0, 127),
    "SOBEL_X_MIN": (0, 255),
}


class ThresholdParts(NamedTuple):
    color: np.ndarray  # beyaz/sarı renk maskesi, 0/1
    edges: np.ndarray  # kenar maskesi, 0/1
    binary: np.ndarray  # birleşim, 0/1


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def line_kernel_width(image_width):
    """Top-hat ve çift kenar araması için yatay pencere boyu (piksel, tek sayı)."""
    return max(3, _odd(config.LINE_KERNEL_WIDTH * image_width))


@lru_cache(maxsize=8)
def _sobel_scale(ksize):
    """Yatay Sobel'in bir gri düzey basamağına verdiği yanıt: |gx| / ölçek ≈ basamak."""
    kx, ky = cv2.getDerivKernels(1, 0, ksize)
    return float(kx[kx > 0].sum() * ky.sum())


def tophat(channel, width):
    """Yatay top-hat: `width`'ten dar ve çevresinden parlak yapıların parlaklık farkı."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, 1))
    return cv2.morphologyEx(channel, cv2.MORPH_TOPHAT, kernel)


def color_mask(lightness, lab_b, width):
    """Beyaz (L) veya sarı (b) çizgi pikselleri, 0/1."""
    white = (lightness >= config.WHITE_L_MIN) & (
        tophat(lightness, width) >= config.WHITE_CONTRAST_MIN)
    yellow = (lab_b >= config.YELLOW_B_MIN) & (
        tophat(lab_b, width) >= config.YELLOW_CONTRAST_MIN)
    return (white | yellow).astype(np.uint8)


def _look(mask, width, direction):
    """Her piksel için sağındaki (direction=+1) ya da solundaki (−1) `width` piksel içinde
    maskede 1 var mı?"""
    kernel = np.ones((1, width), np.uint8)
    anchor = (0, 0) if direction > 0 else (width - 1, 0)
    return cv2.dilate(mask, kernel, anchor=anchor, borderType=cv2.BORDER_CONSTANT,
                      borderValue=0)


def sobel_edges(lightness, width):
    """Yatay Sobel kenarları (yön ve isteğe bağlı çift kenar elemesiyle), 0/1."""
    k = config.SOBEL_KERNEL
    gx = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=k) / _sobel_scale(k)
    gy = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=k) / _sobel_scale(k)
    strong = (np.abs(gx) >= config.SOBEL_X_MIN) & (np.abs(gx) <= config.SOBEL_X_MAX)
    direction = np.arctan2(np.abs(gy), np.abs(gx))
    lo, hi = config.SOBEL_DIR_THRESH
    strong &= (direction >= lo) & (direction <= hi)

    rising = (strong & (gx > 0)).astype(np.uint8)  # karanlık → aydınlık (çizginin sol kenarı)
    falling = (strong & (gx < 0)).astype(np.uint8)  # aydınlık → karanlık (sağ kenarı)
    if not config.EDGE_REQUIRE_PAIR:
        return rising | falling
    # Sol kenarın sağında bir sağ kenar, sağ kenarın solunda bir sol kenar olmalı
    return (rising & _look(falling, width, +1)) | (falling & _look(rising, width, -1))


def canny_edges(lightness):
    lo, hi = config.CANNY_THRESH
    return (cv2.Canny(lightness, lo, hi) > 0).astype(np.uint8)


def threshold_parts(frame):
    k = _odd(config.BLUR_KERNEL)
    blur = cv2.GaussianBlur(frame, (k, k), 0)
    lightness = cv2.cvtColor(blur, cv2.COLOR_BGR2HLS)[:, :, 1]
    lab_b = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)[:, :, 2]
    width = line_kernel_width(frame.shape[1])

    color = color_mask(lightness, lab_b, width)
    if config.EDGE_METHOD == "canny":
        edges = canny_edges(lightness)
    elif config.EDGE_METHOD == "sobel":
        edges = sobel_edges(lightness, width)
    else:
        raise ValueError(f"EDGE_METHOD 'sobel' ya da 'canny' olmalı: {config.EDGE_METHOD!r}")
    return ThresholdParts(color=color, edges=edges, binary=color | edges)


def threshold(frame):
    return threshold_parts(frame).binary


# --- Deneme ve canlı ayar -------------------------------------------------------------


def preview(frame):
    """Kare, renk, kenar ve birleşimi 2×2 düzende tek görüntüde döner (ayar aracı için)."""
    from lane import roi
    from lane.perspective import PerspectiveTransform

    h, w = frame.shape[:2]
    parts = threshold_parts(frame)
    warped = PerspectiveTransform((w, h)).warp(roi.apply_roi(parts.binary))
    outlined = frame.copy()
    cv2.polylines(outlined, [roi.roi_vertices(frame.shape)], True, (0, 255, 255), 3)
    tiles = [
        outlined,
        _gray(parts.color, "renk"),
        _gray(parts.edges, "kenar"),
        _gray(warped, "kus bakisi (ROI sonrasi)"),
    ]
    tiles = [cv2.resize(t, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def _gray(binary, label):
    img = cv2.cvtColor(binary * 255, cv2.COLOR_GRAY2BGR)
    cv2.putText(img, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 3,
                cv2.LINE_AA)
    return img


def config_lines():
    """Ayar aracındaki güncel değerleri config.py'ye yapıştırılacak satırlar olarak döner."""
    return "\n".join(f"{name} = {getattr(config, name)}" for name in TUNABLE)


def tune(source, index=0, step=10):
    """Kaydırıcılarla eşikleri canlı ayarlar. Değerler yalnızca bu oturumda değişir;
    beğenilen değerler k ile yazdırılıp config.py'ye elle aktarılır."""
    from lane.perspective import load_frame

    window = "Esik ayari"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    for name, (lo, hi) in TUNABLE.items():
        value = int(np.clip(getattr(config, name), lo, hi))
        cv2.createTrackbar(name, window, value, hi, lambda _v: None)
        cv2.setTrackbarMin(name, window, lo)
    config.use_video(source)
    frame = load_frame(source, index)
    is_video = Path(source).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}
    try:
        while True:
            for name in TUNABLE:
                setattr(config, name, cv2.getTrackbarPos(name, window))
            cv2.imshow(window, preview(frame))
            key = cv2.waitKey(50) & 0xFF
            if key == 27:
                break
            if key == ord("k"):
                print(f"\n# kare {index}\n{config_lines()}")
            if is_video and key in (ord("n"), ord("p")):
                index = max(0, index + (step if key == ord("n") else -step))
                try:
                    frame = load_frame(source, index)
                except IndexError:
                    index -= step
                print(f"kare {index}")
    finally:
        cv2.destroyWindow(window)
    print(f"\nSon değerler:\n{config_lines()}")


def _main(argv=None):
    from lane.video_io import save_image

    parser = argparse.ArgumentParser(prog="python -m lane.threshold")
    parser.add_argument("kaynak", nargs="*", help="[ayar] video ya da resim")
    parser.add_argument("--kare", type=int, default=0)
    parser.add_argument("--cikti", type=Path, default=Path("outputs/deneme"))
    args = parser.parse_args(argv)

    if args.kaynak and args.kaynak[0] == "ayar":
        if len(args.kaynak) != 2:
            parser.error("kullanım: python -m lane.threshold ayar <video|resim> [--kare N]")
        tune(Path(args.kaynak[1]), args.kare)
        return

    if args.kaynak:
        from lane.perspective import load_frame

        config.use_video(args.kaynak[0])
        frame = load_frame(Path(args.kaynak[0]), args.kare)
    else:
        from lane import synthetic

        frame = synthetic.make_frame(curve=0.06, shadow=True).frame
    parts = threshold_parts(frame)
    for name, img in (("esik_renk", parts.color), ("esik_kenar", parts.edges),
                      ("esik_birlesim", parts.binary)):
        save_image(args.cikti / f"{name}.png", img * 255)
    save_image(args.cikti / "esik_onizleme.png", preview(frame))
    print(f"renk {parts.color.mean():.1%}, kenar {parts.edges.mean():.1%}, "
          f"birleşim {parts.binary.mean():.1%} piksel → {args.cikti}")


if __name__ == "__main__":
    _main()
