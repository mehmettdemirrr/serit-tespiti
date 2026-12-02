"""Aşama 6 — Sonucu kareye geri çizme (sorumlu: Mehmet).

Sözleşme
    draw_lane(frame, fit, Minv) -> BGR kare (H×W×3, uint8)
    Girdi : orijinal BGR kare, lane_fit.LaneFit, perspective.PerspectiveTransform.Minv
    Çıktı : iki şerit arasındaki alanı boyanmış YENİ kare (girdi değiştirilmez).
            fit geçersizse karenin değişmemiş kopyası döner.

GEÇİCİ GÖVDE: 9–10 Aralık'ta boyama ve unwarp ile doldurulacak.
"""


def draw_lane(frame, fit, Minv):
    return frame.copy()
