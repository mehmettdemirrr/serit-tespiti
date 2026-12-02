"""Aşama 5 — Şerit modeli (sorumlu: Mehmet).

Sözleşme
    fit_lanes(binary_warped, prev=None) -> LaneFit
    Girdi : kuş bakışı ikili görüntü (H×W, uint8, 0/1); varsa önceki karenin LaneFit'i
    Çıktı : LaneFit — sol ve sağ şerit katsayıları (x = a·y² + b·y + c, y piksel satırı),
            geçerlilik bayrağı ve hangi yöntemle bulunduğu.

Yöntem
    1. Görüntünün alt yarısının sütun histogramındaki iki tepe şeritlerin tabanını verir.
    2. Tabandan yukarı N_WINDOWS pencere kaydırılır; pencere yeterince piksel bulursa
       ortası piksellerin ortalamasına taşınır, bulamazsa son yönünde ilerler
       (kesikli çizgide boşluğu atlar, virajda şeridi kaçırmaz).
    3. Her şeridin piksellerine np.polyfit ile 2. derece polinom uydurulur.

Tek kare denemesi:
    python -m lane.lane_fit   # yapay kuş bakışı görüntü → outputs/deneme/seritler.png
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from lane import config

_NO_PIXELS = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))


@dataclass
class LaneFit:
    left: np.ndarray | None = None  # [a, b, c]
    right: np.ndarray | None = None  # [a, b, c]
    valid: bool = False
    method: str = "yok"  # "pencere" | "onceki" | "takip" | "yok"
    reason: str = ""  # geçersizse neden
    # Çizim için: şeride atanan pikseller (xs, ys) ve kayan pencereler (x0, y0, x1, y1)
    left_px: tuple = _NO_PIXELS
    right_px: tuple = _NO_PIXELS
    windows: list = field(default_factory=list)


@dataclass
class LanePixels:
    left: tuple  # (xs, ys)
    right: tuple  # (xs, ys)
    windows: list  # (x0, y0, x1, y1)


def histogram_bases(binary_warped):
    """Alt yarının sütun histogramında sol ve sağ yarıdaki tepelerin x'i (yoksa None)."""
    h, w = binary_warped.shape
    hist = binary_warped[h // 2 :].sum(axis=0).astype(np.float64)
    k = max(1, int(0.02 * w))  # çizgi kalınlığı kadar düzleştir: tepe çizginin ortasına düşer
    hist = np.convolve(hist, np.ones(k) / k, mode="same")
    mid = w // 2
    left = int(np.argmax(hist[:mid])) if hist[:mid].any() else None
    right = int(np.argmax(hist[mid:])) + mid if hist[mid:].any() else None
    return left, right


def sliding_window_pixels(binary_warped):
    h, w = binary_warped.shape
    margin = int(config.WINDOW_MARGIN * w)
    edges = np.linspace(h, 0, config.N_WINDOWS + 1).astype(int)  # pencere sınırları, alttan
    nonzeroy, nonzerox = binary_warped.nonzero()
    windows, sides = [], []

    for base in histogram_bases(binary_warped):
        if base is None:
            sides.append(_NO_PIXELS)
            continue
        x, dx, found = base, 0, []
        for y_high, y_low in zip(edges[:-1], edges[1:]):
            x0, x1 = x - margin, x + margin
            windows.append((x0, y_low, x1, y_high))
            inside = ((nonzeroy >= y_low) & (nonzeroy < y_high)
                      & (nonzerox >= x0) & (nonzerox < x1)).nonzero()[0]
            found.append(inside)
            if len(inside) > config.MIN_PIXELS_RECENTER:
                new_x = int(nonzerox[inside].mean())
                dx, x = new_x - x, new_x
            else:
                x += dx  # piksel yok: son yönde devam
        idx = np.concatenate(found)
        sides.append((nonzerox[idx], nonzeroy[idx]))

    return LanePixels(left=sides[0], right=sides[1], windows=windows)


def fit_polynomial(xs, ys):
    """x = a·y² + b·y + c katsayıları; piksel azsa None."""
    if len(xs) < config.MIN_PIXELS_FIT:
        return None
    return np.polyfit(ys, xs, 2)


def fit_lanes(binary_warped, prev=None):
    pixels = sliding_window_pixels(binary_warped)
    left = fit_polynomial(*pixels.left)
    right = fit_polynomial(*pixels.right)
    missing = [name for name, c in (("sol", left), ("sağ", right)) if c is None]
    return LaneFit(
        left=left,
        right=right,
        valid=not missing,
        method="yok" if missing else "pencere",
        reason=" ve ".join(missing) + " şerit bulunamadı" if missing else "",
        left_px=pixels.left,
        right_px=pixels.right,
        windows=pixels.windows,
    )


def curve_points(coeffs, height, step=4):
    """Eğrinin [0, height) aralığındaki noktaları, cv2.polylines için N×2 int32."""
    ys = np.arange(0, height + step, step, dtype=np.float64)
    ys[-1] = height - 1
    return np.column_stack([np.polyval(coeffs, ys), ys]).round().astype(np.int32)


def draw_fit(binary_warped, fit):
    """Kuş bakışı ikili görüntü üzerine şerit piksellerini, pencereleri ve eğrileri çizer."""
    h, w = binary_warped.shape
    vis = np.dstack([binary_warped * 255] * 3).astype(np.uint8)
    for (xs, ys), color in ((fit.left_px, config.LEFT_LINE_COLOR),
                            (fit.right_px, config.RIGHT_LINE_COLOR)):
        vis[ys, xs] = color
    for x0, y0, x1, y1 in fit.windows:
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), config.WINDOW_COLOR, 2)
    for coeffs in (fit.left, fit.right):
        if coeffs is not None:
            cv2.polylines(vis, [curve_points(coeffs, h)], isClosed=False,
                          color=config.FIT_CURVE_COLOR, thickness=3)
    return vis


if __name__ == "__main__":
    from lane import synthetic
    from lane.video_io import save_image

    size = (1280, 720)
    left, right = synthetic.default_lanes(size, curve=0.08)
    bird = synthetic.make_birdseye(size, left, right)
    binary = (bird.max(axis=2) > 180).astype(np.uint8)
    fit = fit_lanes(binary)
    path = save_image("outputs/deneme/seritler.png", draw_fit(binary, fit))
    print(f"geçerli={fit.valid} sol={np.round(fit.left, 5)} sağ={np.round(fit.right, 5)} → {path}")
