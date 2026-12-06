"""Aşama 2 — Eşikleme (sorumlu: Semih).

Sözleşme
    threshold_parts(frame) -> ThresholdParts(color, edges, binary)
    threshold(frame)       -> binary
    Girdi : BGR kare (H×W×3, uint8)
    Çıktı : H×W, uint8, 0/1 değerli ikili görüntüler. `binary` renk ve kenar
            maskelerinin birleşimidir. 8 panelli görünüm için renk ve kenar
            maskeleri ayrı ayrı da döner.

GEÇİCİ GÖVDE: Hattın 4 Aralık'ta uçtan uca çalışması için basit bir sürüm.
Semih bu gövdeyi değiştirecek; imzalar ve çıktı biçimi aynı kalmalı
(tests/test_sozlesme.py bunu denetler).
"""

from typing import NamedTuple

import cv2
import numpy as np

from lane import config


class ThresholdParts(NamedTuple):
    color: np.ndarray  # beyaz/sarı renk maskesi, 0/1
    edges: np.ndarray  # kenar maskesi, 0/1
    binary: np.ndarray  # birleşim, 0/1


def threshold_parts(frame):
    k = config.BLUR_KERNEL
    blur = cv2.GaussianBlur(frame, (k, k), 0)

    lightness = cv2.cvtColor(blur, cv2.COLOR_BGR2HLS)[:, :, 1]
    lab_b = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)[:, :, 2]
    color = (lightness >= config.WHITE_L_MIN) | (lab_b >= config.YELLOW_B_MIN)

    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    sobel = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=config.SOBEL_KERNEL))
    scaled = np.uint8(255 * sobel / max(sobel.max(), 1e-6))
    lo, hi = config.SOBEL_X_THRESH
    edges = (scaled >= lo) & (scaled <= hi)

    return ThresholdParts(
        color=color.astype(np.uint8),
        edges=edges.astype(np.uint8),
        binary=(color | edges).astype(np.uint8),
    )


def threshold(frame):
    return threshold_parts(frame).binary
