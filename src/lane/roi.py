"""Aşama 3 — ROI maskesi (sorumlu: Semih).

Sözleşme
    roi_vertices(shape) -> 4×2 int32 köşe dizisi (piksel), config.ROI_VERTICES'ten
    roi_mask(shape)     -> H×W, uint8, 0/1; yamuk içi 1
    apply_roi(binary)   -> H×W, uint8, 0/1; yalnızca yol bölgesi kalmış ikili görüntü
    `shape` NumPy sırasıdır: (yükseklik, genişlik).

Yöntem
    Yol, kameranın önünde alt kenara oturan bir yamuktur (ROI_VERTICES, kare boyutuna göre
    oran). Yamuk cv2.fillPoly ile doldurulup ikili görüntüyle cv2.bitwise_and yapılır;
    gökyüzü, yol kenarındaki ağaçlar, bariyerler ve karşı şerit atılır. Maske her kare
    boyutu için bir kez hesaplanır.

    ROI, perspektif kaynak yamuğunu (PERSPECTIVE_SRC) kapsamalıdır; yoksa kuş bakışında
    şeritlerin bir kısmı kesilir. Virajda çizgiler kaynak yamuğun dışına taştığı için
    ROI yanlara doğru daha geniş tutulur. tests/test_roi.py kapsamayı denetler.

Tek kare denemesi:
    python -m lane.roi [video|resim] [--kare N]   → outputs/deneme/roi.png
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from lane import config


def roi_vertices(shape):
    h, w = shape[:2]
    return np.round(config.to_pixels(config.ROI_VERTICES, (w, h))).astype(np.int32)


@lru_cache(maxsize=8)
def _cached_mask(h, w, vertices):
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(vertices, dtype=np.int32)], 1)
    mask.setflags(write=False)  # önbellekteki maske yanlışlıkla değiştirilmesin
    return mask


def _mask(shape):
    h, w = shape[:2]
    vertices = tuple(map(tuple, roi_vertices(shape).tolist()))
    return _cached_mask(h, w, vertices)


def roi_mask(shape):
    return _mask(shape).copy()


def apply_roi(binary):
    return cv2.bitwise_and(binary, _mask(binary.shape))


def draw_roi(img, color=None, thickness=3):
    """ROI yamuğu çizilmiş YENİ görüntü (renkli ya da 0/1 ikili girdi)."""
    out = img if img.ndim == 3 else cv2.cvtColor(img * 255, cv2.COLOR_GRAY2BGR)
    out = out.copy()
    cv2.polylines(out, [roi_vertices(img.shape)], isClosed=True,
                  color=config.ROI_DRAW_COLOR if color is None else color,
                  thickness=thickness, lineType=cv2.LINE_AA)
    return out


def coverage(points, shape):
    """Oran olarak verilen çokgenin (ör. PERSPECTIVE_SRC) ne kadarı ROI'nin içinde (0–1)."""
    h, w = shape[:2]
    poly = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(config.to_pixels(points, (w, h))).astype(np.int32)
    cv2.fillPoly(poly, [pts], 1)
    area = int(poly.sum())
    return float((poly & _mask(shape)).sum() / area) if area else 1.0


if __name__ == "__main__":
    from lane.perspective import PerspectiveTransform, draw_quad, load_frame
    from lane.video_io import save_image

    parser = argparse.ArgumentParser(prog="python -m lane.roi")
    parser.add_argument("kaynak", type=Path, nargs="?", help="yoksa yapay kare")
    parser.add_argument("--kare", type=int, default=0)
    parser.add_argument("--cikti", type=Path, default=Path("outputs/deneme/roi.png"))
    args = parser.parse_args()

    if args.kaynak:
        config.use_video(args.kaynak)
        frame = load_frame(args.kaynak, args.kare)
    else:
        from lane import synthetic

        frame = synthetic.make_frame(curve=0.06).frame
    h, w = frame.shape[:2]
    img = draw_quad(draw_roi(frame), PerspectiveTransform((w, h)).src, config.SRC_DRAW_COLOR)
    print(save_image(args.cikti, img))
    print(f"Perspektif yamuğunun %{100 * coverage(config.PERSPECTIVE_SRC, frame.shape):.1f}'i "
          "ROI içinde (%100 olmalı)")
