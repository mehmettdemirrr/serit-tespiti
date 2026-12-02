"""Aşama 3 — ROI maskesi (sorumlu: Semih).

Sözleşme
    roi_vertices(shape) -> 4×2 int32 köşe dizisi (piksel), config.ROI_VERTICES'ten
    roi_mask(shape)     -> H×W, uint8, 0/1; yamuk içi 1
    apply_roi(binary)   -> H×W, uint8, 0/1; yalnızca yol bölgesi kalmış ikili görüntü
    `shape` NumPy sırasıdır: (yükseklik, genişlik).

GEÇİCİ GÖVDE: Semih değiştirecek; imzalar ve çıktı biçimi aynı kalmalı.
"""

import cv2
import numpy as np

from lane import config


def roi_vertices(shape):
    h, w = shape[:2]
    return np.round(config.to_pixels(config.ROI_VERTICES, (w, h))).astype(np.int32)


def roi_mask(shape):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [roi_vertices(shape)], 1)
    return mask


def apply_roi(binary):
    return cv2.bitwise_and(binary, roi_mask(binary.shape))
