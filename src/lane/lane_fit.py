"""Aşama 5 — Şerit modeli (sorumlu: Mehmet).

Sözleşme
    fit_lanes(binary_warped, prev=None) -> LaneFit
    Girdi : kuş bakışı ikili görüntü (H×W, uint8, 0/1); varsa önceki karenin LaneFit'i
    Çıktı : LaneFit — sol ve sağ şerit katsayıları (x = a·y² + b·y + c, y piksel satırı),
            geçerlilik bayrağı ve hangi yöntemle bulunduğu.

GEÇİCİ GÖVDE: 5–8 Aralık'ta kayan pencere ve polinom uydurma ile doldurulacak.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LaneFit:
    left: np.ndarray | None = None  # [a, b, c]
    right: np.ndarray | None = None  # [a, b, c]
    valid: bool = False
    method: str = "yok"  # "pencere" | "onceki" | "takip" | "yok"


def fit_lanes(binary_warped, prev=None):
    return LaneFit()
