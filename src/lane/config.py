"""Ayarlanabilir tüm sayılar (ortak dosya).

Kurallar
- Ayarlanabilir her sayı burada durur; modüllerin içine sayı gömülmez.
- Noktalar piksel değil, kare boyutuna göre ORAN olarak yazılır: (x / genişlik, y / yükseklik).
  Böylece aynı ayar 1280×720 ve 1920×1080 videoda çalışır. Piksele çevirmek için `to_pixels`.
- Bir değeri değiştiren, kendi bölümündeki değeri değiştirir; diğer kişinin bölümüne
  dokunmadan önce haber verir.
"""

import numpy as np

# --- Video (video_io.py — Mehmet) ---------------------------------------------------
VIDEO_CODEC = "mp4v"  # .mp4 çıktısı için FourCC

# --- Eşikleme (threshold.py — Semih) -----------------------------------------------
BLUR_KERNEL = 5  # Gauss bulanıklığı çekirdek boyu (tek sayı)
WHITE_L_MIN = 200  # HLS L kanalı: bunun üstü beyaz çizgi
YELLOW_B_MIN = 155  # LAB b kanalı: bunun üstü sarı çizgi
SOBEL_KERNEL = 3
SOBEL_X_THRESH = (40, 255)  # 0–255'e ölçeklenmiş |dI/dx| aralığı

# --- ROI (roi.py — Semih) -----------------------------------------------------------
# Yamuk yol bölgesi; sıra: sol-alt, sol-üst, sağ-üst, sağ-alt
ROI_VERTICES = ((0.05, 1.00), (0.42, 0.62), (0.58, 0.62), (0.95, 1.00))

# --- Perspektif (perspective.py — Semih) --------------------------------------------
# Kaynak: kameradaki yol yamuğu; hedef: kuş bakışındaki dikdörtgen.
# Sıra ikisinde de: sol-üst, sağ-üst, sağ-alt, sol-alt.
# KABA değerler (1280×720 örnek yol videosuna göre); Semih gerçek videoya göre ayarlayacak.
PERSPECTIVE_SRC = ((0.457, 0.639), (0.543, 0.639), (0.880, 1.000), (0.159, 1.000))
PERSPECTIVE_DST = ((0.25, 0.00), (0.75, 0.00), (0.75, 1.00), (0.25, 1.00))
SRC_DRAW_COLOR = (255, 0, 255)  # BGR mor: yamuğu ve hedef dikdörtgeni çizerken

# --- Şerit modeli (lane_fit.py — Mehmet) --------------------------------------------
N_WINDOWS = 9  # kayan pencere sayısı
WINDOW_MARGIN = 0.08  # pencere yarı genişliği (kuş bakışı genişliğinin oranı)
MIN_PIXELS_RECENTER = 50  # pencere bu kadar piksel bulursa ortası kaydırılır
MIN_PIXELS_FIT = 300  # bir şeride polinom uydurmak için gereken en az piksel
PRIOR_MARGIN = 0.06  # önceki eğrinin etrafında arama yarı genişliği (oran)
# Kuş bakışında beklenen şerit genişliği (oran); hedef dikdörtgenin genişliğinden gelir
LANE_WIDTH = PERSPECTIVE_DST[1][0] - PERSPECTIVE_DST[0][0]
LANE_WIDTH_TOLERANCE = 0.25  # genişlik beklenenden en çok ±%25 sapabilir

# --- Kareler arası takip (lane_fit.py — Mehmet) -------------------------------------
SMOOTH_FRAMES = 5  # son kaç geçerli karenin ortalaması alınır
MAX_LOST_FRAMES = 5  # bu kadar ardışık hatalı kareden sonra baştan (kayan pencere) aranır
MAX_JUMP = 0.05  # alt kenarda kareden kareye en büyük kayma (genişlik oranı)

# --- Çizim (overlay.py — Mehmet) ----------------------------------------------------
LANE_FILL_COLOR = (0, 200, 0)  # BGR
LANE_ALPHA = 0.35  # boyamanın saydamlığı
LEFT_LINE_COLOR = (0, 0, 255)  # BGR kırmızı
RIGHT_LINE_COLOR = (255, 0, 0)  # BGR mavi
LINE_ALPHA = 0.8  # şerit çizgilerinin saydamlığı
LINE_THICKNESS = 12  # kuş bakışında piksel
SHOW_STATUS = True  # sonuç karesinin sol üstüne şeridin nasıl bulunduğunu yaz
WINDOW_COLOR = (0, 255, 0)  # kuş bakışı çiziminde kayan pencereler (BGR yeşil)
FIT_CURVE_COLOR = (0, 255, 255)  # kuş bakışı çiziminde uydurulan eğriler (BGR sarı)


def to_pixels(points, size):
    """Oran olarak verilen noktaları piksele çevirir.

    points: ((x_oran, y_oran), ...); size: (genişlik, yükseklik).
    Döner: N×2 float32 dizi (cv2.getPerspectiveTransform'un istediği tip).
    """
    w, h = size
    return (np.asarray(points, dtype=np.float32) * np.float32([w, h])).astype(np.float32)
