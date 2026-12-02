"""Aşama 5 — Şerit modeli (sorumlu: Mehmet).

Sözleşme
    fit_lanes(binary_warped, prev=None) -> LaneFit
    Girdi : kuş bakışı ikili görüntü (H×W, uint8, 0/1); varsa önceki karenin LaneFit'i
    Çıktı : LaneFit — sol ve sağ şerit katsayıları (x = a·y² + b·y + c, y piksel satırı),
            geçerlilik bayrağı ve hangi yöntemle bulunduğu.

    LaneTracker().update(binary_warped) -> LaneFit
    Videoda kareden kareye kullanılır: önceki sonuca göre arar, son SMOOTH_FRAMES
    geçerli karenin ortalamasını verir, hatalı kareyi ayıklar.

Yöntem
    1. Önceki karede şerit varsa yalnızca önceki eğrilerin ±PRIOR_MARGIN çevresine bakılır
       ("onceki"); tutmazsa ya da önceki yoksa kayan pencereyle baştan aranır ("pencere").
    2. Kayan pencere: alt yarının sütun histogramındaki iki tepe şeritlerin tabanını verir.
       Tabandan yukarı N_WINDOWS pencere kaydırılır; pencere yeterince piksel bulursa
       ortası piksellerin ortalamasına taşınır, bulamazsa son yönünde ilerler
       (kesikli çizgide boşluğu atlar, virajda şeridi kaçırmaz).
    3. Her şeridin piksellerine np.polyfit ile 2. derece polinom uydurulur.
    4. Hatalı kare kontrolü: iki şerit arasındaki genişlik her yükseklikte beklenen
       LANE_WIDTH'ten en çok LANE_WIDTH_TOLERANCE kadar sapabilir (paralellik de böylece
       denetlenir). Takipçi ayrıca önceki karelere göre ani sıçramayı (MAX_JUMP) reddeder.
    5. Hatalı karede son iyi sonuç kullanılır ("takip"); MAX_LOST_FRAMES ardışık hatalı
       kareden sonra şerit kayıp sayılır ("yok") ve baştan aranır.

Tek kare denemesi:
    python -m lane.lane_fit   # yapay kuş bakışı görüntü → outputs/deneme/seritler.png
"""

from collections import deque
from dataclasses import dataclass, field, replace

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


def prior_pixels(binary_warped, prev):
    """Önceki karenin eğrilerinin ±PRIOR_MARGIN çevresindeki pikseller."""
    margin = config.PRIOR_MARGIN * binary_warped.shape[1]
    nonzeroy, nonzerox = binary_warped.nonzero()
    sides = []
    for coeffs in (prev.left, prev.right):
        near = np.abs(nonzerox - np.polyval(coeffs, nonzeroy)) < margin
        sides.append((nonzerox[near], nonzeroy[near]))
    return LanePixels(left=sides[0], right=sides[1], windows=[])


def check_lanes(left, right, shape):
    """İki şerit makul mü? Sorun yoksa boş metin, varsa nedeni."""
    h, w = shape
    ys = np.linspace(0, h - 1, 5)
    widths = np.polyval(right, ys) - np.polyval(left, ys)
    expected = config.LANE_WIDTH * w
    if (np.abs(widths - expected) > config.LANE_WIDTH_TOLERANCE * expected).any():
        return (f"şerit genişliği {widths.min():.0f}–{widths.max():.0f} px, "
                f"beklenen {expected:.0f} px")
    return ""


def _fit_pixels(pixels, method, shape):
    left = fit_polynomial(*pixels.left)
    right = fit_polynomial(*pixels.right)
    missing = [name for name, c in (("sol", left), ("sağ", right)) if c is None]
    reason = " ve ".join(missing) + " şerit bulunamadı" if missing else check_lanes(left, right, shape)
    return LaneFit(
        left=left,
        right=right,
        valid=not reason,
        method="yok" if reason else method,
        reason=reason,
        left_px=pixels.left,
        right_px=pixels.right,
        windows=pixels.windows,
    )


def fit_lanes(binary_warped, prev=None):
    shape = binary_warped.shape
    if prev is not None and prev.left is not None and prev.right is not None:
        fit = _fit_pixels(prior_pixels(binary_warped, prev), "onceki", shape)
        if fit.valid:
            return fit
    return _fit_pixels(sliding_window_pixels(binary_warped), "pencere", shape)


class LaneTracker:
    """Kareden kareye şerit takibi: önceki sonuca göre arama, yumuşatma, hatalı kare."""

    def __init__(self):
        self._history = deque(maxlen=config.SMOOTH_FRAMES)  # (sol, sağ) katsayı çiftleri
        self._lost = 0

    def reset(self):
        self._history.clear()
        self._lost = 0

    @property
    def best(self):
        """Son geçerli karelerin ortalaması; geçmiş boşsa None."""
        if not self._history:
            return None
        left, right = np.mean(self._history, axis=0)
        return LaneFit(left=left, right=right, valid=True, method="takip")

    def _jump_reason(self, fit, best, w):
        limit = config.MAX_JUMP * w
        y = fit.left_px[1].max(initial=0)  # en alttaki piksel satırı
        for name, new, old in (("sol", fit.left, best.left), ("sağ", fit.right, best.right)):
            jump = abs(np.polyval(new, y) - np.polyval(old, y))
            if jump > limit:
                return f"{name} şeritte ani sıçrama ({jump:.0f} px)"
        return ""

    def update(self, binary_warped):
        w = binary_warped.shape[1]
        best = self.best
        fit = fit_lanes(binary_warped, prev=best)
        if fit.valid and best is not None:
            reason = self._jump_reason(fit, best, w)
            if reason:
                fit = replace(fit, valid=False, method="yok", reason=reason)

        if fit.valid:
            self._history.append((fit.left, fit.right))
            self._lost = 0
            smooth = self.best
            return replace(fit, left=smooth.left, right=smooth.right)

        self._lost += 1
        if best is None or self._lost >= config.MAX_LOST_FRAMES:
            self.reset()
            return fit
        return replace(fit, left=best.left, right=best.right, valid=True, method="takip")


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
