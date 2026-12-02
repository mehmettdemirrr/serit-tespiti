"""Yapay yol kareleri: gerçek video gelmeden modülleri sınamak için.

Şeritler kuş bakışında bilinen polinomlarla çizilir, sonra kamera görünümüne çevrilir
(perspective.PerspectiveTransform.Minv). Hat bu kareden şeritleri bulduğunda sonuç gerçek
katsayılarla karşılaştırılabilir. Teslim edilecek hattın parçası değildir; testler ve
modüllerin `__main__` denemeleri kullanır.

    python -m lane.synthetic   # outputs/yapay_kare.png ve outputs/yapay.mp4 yazar
"""

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from lane import config
from lane.perspective import PerspectiveTransform
from lane.video_io import VideoWriter, save_image

ROAD_GRAY = 100
SKY_BGR = (225, 185, 140)
YELLOW_BGR = (0, 200, 250)
WHITE_BGR = (235, 235, 235)
LINE_WIDTH = 0.015  # çizgi kalınlığı, kuş bakışı genişliğinin oranı
DASH_PERIOD = 0.25  # kesikli çizgi periyodu, yüksekliğin oranı
DASH_ON = 0.6  # periyodun dolu kısmı


class SyntheticFrame(NamedTuple):
    frame: np.ndarray  # kamera görünümü, BGR
    left: np.ndarray  # kuş bakışında gerçek sol şerit katsayıları
    right: np.ndarray  # kuş bakışında gerçek sağ şerit katsayıları


def lane_coeffs(x_bottom, shift_top, height):
    """x(y) = x_bottom + shift_top·((h − y)/h)²: altta x_bottom, üstte x_bottom + shift_top."""
    k = shift_top / height**2
    return np.array([k, -2 * k * height, x_bottom + k * height**2])


def default_lanes(size, curve=0.0, offset=0.0):
    """Kuş bakışında config'teki hedef dikdörtgene oturan iki şerit.

    curve : üst kenardaki yatay kayma (genişlik oranı); 0 düz yol.
    offset: aracın şerit içindeki yanal kayması (genişlik oranı).
    """
    w, h = size
    x_left = (config.PERSPECTIVE_DST[3][0] + offset) * w
    left = lane_coeffs(x_left, curve * w, h)
    right = left + np.array([0.0, 0.0, config.LANE_WIDTH * w])
    return left, right


def _draw_curve(img, coeffs, y0, y1, color, thickness):
    ys = np.arange(y0, y1 + 1, 4, dtype=np.float64)
    pts = np.column_stack([np.polyval(coeffs, ys), ys]).round().astype(np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=color, thickness=thickness)


def make_birdseye(size, left, right, *, dashed=True, dash_phase=0.0, rng=None):
    """Kuş bakışında gri yol, sarı düz sol çizgi, beyaz (kesikli) sağ çizgi."""
    w, h = size
    rng = rng or np.random.default_rng(0)
    img = np.full((h, w, 3), ROAD_GRAY, dtype=np.uint8)
    thickness = max(2, round(LINE_WIDTH * w))

    _draw_curve(img, left, 0, h, YELLOW_BGR, thickness)
    if dashed:
        period = DASH_PERIOD * h
        shift = (dash_phase % 1.0) * period
        for start in np.arange(-period, h, period):
            y0, y1 = start + shift, start + shift + DASH_ON * period
            if y1 > 0 and y0 < h:
                _draw_curve(img, right, max(y0, 0), min(y1, h), WHITE_BGR, thickness)
    else:
        _draw_curve(img, right, 0, h, WHITE_BGR, thickness)

    noise = rng.normal(0, 6, size=(h, w, 1))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_frame(size=(1280, 720), curve=0.0, offset=0.0, *, dashed=True, dash_phase=0.0,
               shadow=False, seed=0):
    """Kamera görünümünde yapay yol karesi ve şeritlerin gerçek katsayıları."""
    w, h = size
    rng = np.random.default_rng(seed)
    left, right = default_lanes(size, curve, offset)
    bird = make_birdseye(size, left, right, dashed=dashed, dash_phase=dash_phase, rng=rng)
    pt = PerspectiveTransform(size)
    frame = cv2.warpPerspective(bird, pt.Minv, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=SKY_BGR)
    if shadow:
        # Yolun sağ yarısına düşen ağaç gölgesi
        poly = np.int32([[0.35 * w, 0.72 * h], [0.95 * w, 0.70 * h],
                         [0.98 * w, 0.86 * h], [0.30 * w, 0.88 * h]])
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        road = cv2.warpPerspective(np.ones((h, w), np.uint8), pt.Minv, (w, h))
        shade = (mask & road) == 1
        frame[shade] = (frame[shade] * 0.45).astype(np.uint8)
    return SyntheticFrame(frame, left, right)


def make_video(path, n_frames=60, size=(1280, 720), fps=25.0, curve_amplitude=0.08,
               shadow_frames=None, seed=0):
    """Virajı yavaşça değişen, kesikli çizgisi akan yapay yol videosu yazar.

    shadow_frames: gölgeli karelerin [ilk, son) aralığı, ör. (20, 35).
    """
    with VideoWriter(path, fps, size) as writer:
        for i in range(n_frames):
            shadow = shadow_frames is not None and shadow_frames[0] <= i < shadow_frames[1]
            curve = curve_amplitude * np.sin(2 * np.pi * i / max(n_frames, 1))
            sample = make_frame(size, curve=curve, dash_phase=0.15 * i, shadow=shadow,
                                seed=seed + i)
            writer.write(sample.frame)
    return Path(path)


if __name__ == "__main__":
    out = Path("outputs")
    save_image(out / "yapay_kare.png", make_frame(curve=0.06, shadow=True).frame)
    make_video(out / "yapay.mp4", n_frames=100, shadow_frames=(40, 60))
    print("outputs/yapay_kare.png ve outputs/yapay.mp4 yazıldı")
