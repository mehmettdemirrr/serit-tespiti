"""Aşama 6 — Sonucu kareye geri çizme (sorumlu: Mehmet).

Sözleşme
    draw_lane(frame, fit, Minv) -> BGR kare (H×W×3, uint8)
    Girdi : orijinal BGR kare, lane_fit.LaneFit, perspective.PerspectiveTransform.Minv
    Çıktı : iki şerit arasındaki alanı boyanmış YENİ kare (girdi değiştirilmez).
            fit geçersizse karenin değişmemiş kopyası döner.
    draw_status(img, lines) -> sol üst köşesine bilgi satırları yazılmış yeni kare

Yöntem
    Şerit alanı ve çizgiler kuş bakışında boş bir katmana çizilir (cv2.fillPoly,
    cv2.polylines), katman Minv ile kamera görünümüne çevrilir (unwarp) ve orijinal
    kareyle saydam olarak birleştirilir. Katmanın kapsamadığı pikseller hiç değişmez.

Tek kare denemesi:
    python -m lane.overlay   # yapay kare → outputs/deneme/boyama.png
"""

import cv2
import numpy as np

from lane import config
from lane.lane_fit import curve_points


def lane_polygon(fit, height):
    """Sol eğri yukarıdan aşağı + sağ eğri aşağıdan yukarı: kuş bakışında şerit alanı."""
    left = curve_points(fit.left, height)
    right = curve_points(fit.right, height)[::-1]
    return np.vstack([left, right])


def draw_lane(frame, fit, Minv):
    if not fit.valid or fit.left is None or fit.right is None:
        return frame.copy()
    h, w = frame.shape[:2]

    # Kuş bakışında: alan maskesi, çizgi maskesi ve renkli çizgi katmanı
    fill_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(fill_mask, [lane_polygon(fit, h)], 255)
    line_mask = np.zeros((h, w), dtype=np.uint8)
    line_layer = np.zeros_like(frame)
    for coeffs, color in ((fit.left, config.LEFT_LINE_COLOR),
                          (fit.right, config.RIGHT_LINE_COLOR)):
        pts = [curve_points(coeffs, h)]
        cv2.polylines(line_mask, pts, isClosed=False, color=255, thickness=config.LINE_THICKNESS)
        cv2.polylines(line_layer, pts, isClosed=False, color=color,
                      thickness=config.LINE_THICKNESS)

    # Kameraya çevir (unwarp). Doğrusal ara değerleme kenarları yumuşatır; maske 0–255
    # kapsama oranını, çizgi katmanı kapsamayla çarpılmış rengi taşır.
    fill_cov = cv2.warpPerspective(fill_mask, Minv, (w, h), flags=cv2.INTER_LINEAR)
    line_cov = cv2.warpPerspective(line_mask, Minv, (w, h), flags=cv2.INTER_LINEAR)
    line_col = cv2.warpPerspective(line_layer, Minv, (w, h), flags=cv2.INTER_LINEAR)

    # Yalnızca boyanan satırlarda karıştır (yol genelde karenin alt üçte biri)
    rows = np.flatnonzero((fill_cov | line_cov).any(axis=1))
    out = frame.copy()
    if rows.size == 0:
        return out
    part = slice(rows[0], rows[-1] + 1)
    base = frame[part].astype(np.float32)
    a_fill = fill_cov[part, :, None] * np.float32(config.LANE_ALPHA / 255)
    base = base * (1 - a_fill) + np.float32(config.LANE_FILL_COLOR) * a_fill
    a_line = line_cov[part, :, None] * np.float32(config.LINE_ALPHA / 255)
    base = base * (1 - a_line) + line_col[part] * np.float32(config.LINE_ALPHA)
    out[part] = np.rint(base).clip(0, 255).astype(np.uint8)
    return out


def draw_status(img, lines):
    """Sol üst köşeye koyu zeminli bilgi satırları yazar.

    cv2.putText Türkçe karakterleri (ş, ı, ğ...) çizemez; satırlar ASCII olmalı.
    """
    out = img.copy()
    scale = img.shape[1] / 1280
    font, size, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, max(1, round(2 * scale))
    line_h = int(34 * scale)
    width = max(cv2.getTextSize(t, font, size, thick)[0][0] for t in lines)
    cv2.rectangle(out, (0, 0), (width + int(24 * scale), line_h * len(lines) + int(12 * scale)),
                  (0, 0, 0), thickness=-1)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (int(12 * scale), line_h * (i + 1)), font, size,
                    (255, 255, 255), thick, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    from lane import synthetic
    from lane.lane_fit import LaneFit
    from lane.perspective import PerspectiveTransform
    from lane.video_io import save_image

    sample = synthetic.make_frame(curve=0.06)
    fit = LaneFit(left=sample.left, right=sample.right, valid=True, method="gercek")
    out = draw_lane(sample.frame, fit, PerspectiveTransform((1280, 720)).Minv)
    print(save_image("outputs/deneme/boyama.png", draw_status(out, ["serit: gercek"])))
