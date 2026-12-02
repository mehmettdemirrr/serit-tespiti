"""Aşama 4 — Kuş bakışı dönüşümü (sorumlu: Semih).

Sözleşme
    pt = PerspectiveTransform(size)   # size = (genişlik, yükseklik)
    pt.M, pt.Minv                     # 3×3 matrisler: kamera → kuş bakışı, kuş bakışı → kamera
    pt.src, pt.dst                    # 4×2 float32 piksel noktaları (çizim için)
    pt.warp(img)   -> kuş bakışı görüntü; boyut ve dtype girdiyle aynı
    pt.unwarp(img) -> kamera görüntüsü;  boyut ve dtype girdiyle aynı
    0/1 ikili görüntü warp edildiğinde 0/1 kalır.

GEÇİCİ GÖVDE: Noktalar config.py'deki kaba değerler. Semih gerçek videoya göre
noktaları ayarlayacak; imzalar ve çıktı biçimi aynı kalmalı.
"""

import cv2

from lane import config


class PerspectiveTransform:
    def __init__(self, size, src=None, dst=None):
        self.size = tuple(size)
        self.src = config.to_pixels(src or config.PERSPECTIVE_SRC, self.size)
        self.dst = config.to_pixels(dst or config.PERSPECTIVE_DST, self.size)
        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.Minv = cv2.getPerspectiveTransform(self.dst, self.src)

    def warp(self, img):
        return cv2.warpPerspective(img, self.M, self.size, flags=cv2.INTER_LINEAR)

    def unwarp(self, img):
        return cv2.warpPerspective(img, self.Minv, self.size, flags=cv2.INTER_LINEAR)
