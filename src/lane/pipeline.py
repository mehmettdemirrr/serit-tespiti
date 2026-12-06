"""Aşama 1 — İşlem hattı (sorumlu: Mehmet).

Sözleşme
    pipe = LanePipeline(size)            # size = (genişlik, yükseklik)
    result = pipe.process(frame)         # -> FrameResult
    FrameResult, 8 panelli görünümün (debug_panel.py) tek girdisidir.

GEÇİCİ: 3–4 Aralık'ta uçtan uca hat iskeletiyle doldurulacak.
"""

from dataclasses import dataclass

import numpy as np

from lane.lane_fit import LaneFit


@dataclass
class FrameResult:
    index: int  # kare numarası
    frame: np.ndarray  # orijinal kare, BGR
    color_mask: np.ndarray  # renk eşiği, 0/1
    edge_mask: np.ndarray  # kenar eşiği, 0/1
    binary: np.ndarray  # renk + kenar birleşimi, 0/1
    roi_binary: np.ndarray  # ROI uygulanmış ikili, 0/1
    warped: np.ndarray  # orijinal karenin kuş bakışı, BGR
    warped_binary: np.ndarray  # kuş bakışı ikili, 0/1
    lane_vis: np.ndarray  # kuş bakışında pencereler ve eğriler, BGR
    fit: LaneFit  # şerit katsayıları ve geçerlilik
    output: np.ndarray  # şerit alanı boyanmış kare, BGR


class LanePipeline:
    def __init__(self, size):
        raise NotImplementedError("3–4 Aralık: Mehmet")

    def process(self, frame):
        raise NotImplementedError("3–4 Aralık: Mehmet")
