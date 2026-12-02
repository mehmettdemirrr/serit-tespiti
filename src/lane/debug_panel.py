"""Aşama 7 — Ara çıktı paneli ve karşılaştırma videosu (sorumlu: Semih).

Sözleşme
    make_panel(result)             -> BGR görüntü: FrameResult'tan 8 panelli düzen
                                      (orijinal, renk maskesi, kenar maskesi, birleşim,
                                      ROI, kuş bakışı, pencereler + eğriler, sonuç)
    side_by_side(original, output) -> BGR görüntü: giriş ve sonuç yan yana

0/1 ikili görüntüler gösterilirken 255 ile çarpılmalı.

11–13 Aralık'ta Semih dolduracak.
"""


def make_panel(result):
    raise NotImplementedError("11–13 Aralık: Semih")


def side_by_side(original, output):
    raise NotImplementedError("11–13 Aralık: Semih")
