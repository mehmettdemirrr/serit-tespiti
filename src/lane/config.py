"""Ayarlanabilir tüm sayılar (ortak dosya).

Kurallar
- Ayarlanabilir her sayı burada durur; modüllerin içine sayı gömülmez.
- Noktalar piksel değil, kare boyutuna göre ORAN olarak yazılır: (x / genişlik, y / yükseklik).
  Böylece aynı ayar 1280×720 ve 1920×1080 videoda çalışır. Piksele çevirmek için `to_pixels`.
- Bir değeri değiştiren, kendi bölümündeki değeri değiştirir; diğer kişinin bölümüne
  dokunmadan önce haber verir.
"""

from pathlib import Path

import numpy as np

# --- Video (video_io.py — Mehmet) ---------------------------------------------------
VIDEO_CODEC = "mp4v"  # .mp4 çıktısı için FourCC

# --- Eşikleme (threshold.py — Semih) -----------------------------------------------
# Yöntem threshold.py'nin başında. Canlı ayar: python -m lane.threshold ayar <video> --kare N
BLUR_KERNEL = 5  # Gauss bulanıklığı çekirdek boyu (tek sayı)
LINE_KERNEL_WIDTH = 0.08  # en geniş çizgi kesiti (kare genişliğinin oranı); top-hat ve
#                           çift kenar araması bu genişlikte yapılır
WHITE_L_MIN = 100  # HLS L: beyaz çizgi en az bu kadar parlak (gölgede ~100'e iner)
# Beş test kesitinin hepsinde ortak seçildi (docs/esik-ayari.md): 30'da açık renkli betonun
# dokusu çizgi sayılıyor, 60'ta aşınmış çizgi kayboluyordu; 50 ikisini de karşılıyor.
WHITE_CONTRAST_MIN = 50  # HLS L: çizgi çevresindeki zeminden en az bu kadar parlak
YELLOW_B_MIN = 150  # LAB b (128 = nötr): sarı çizgi en az bu kadar sarı (zemin ≤ 144, çizgi ≈ 162–175)
YELLOW_CONTRAST_MIN = 12  # LAB b: çizgi çevresindeki zeminden en az bu kadar sarı
EDGE_METHOD = "sobel"  # "sobel" ya da "canny"
SOBEL_KERNEL = 3
SOBEL_X_MIN = 20  # |dL/dx|, gri düzey basamağı ölçeğinde (ör. 20 = 20 düzeylik geçiş)
SOBEL_X_MAX = 255
SOBEL_DIR_THRESH = (0.0, 1.2)  # radyan, 0 = dikey kenar, π/2 ≈ 1.57 = yatay kenar
EDGE_REQUIRE_PAIR = True  # karşı kenarı LINE_KERNEL_WIDTH içinde olmayan kenarı at
CANNY_THRESH = (50, 150)  # EDGE_METHOD = "canny" için alt/üst eşik

# --- ROI (roi.py — Semih) -----------------------------------------------------------
# Yamuk yol bölgesi; sıra: sol-alt, sol-üst, sağ-üst, sağ-alt
# Perspektif kaynak yamuğunu (PERSPECTIVE_SRC) kapsamalı; virajlar için yanlara geniş.
ROI_VERTICES = ((0.05, 1.00), (0.42, 0.62), (0.58, 0.62), (0.95, 1.00))
ROI_DRAW_COLOR = (0, 255, 255)  # BGR sarı: panelde ROI yamuğu

# --- Perspektif (perspective.py — Semih) --------------------------------------------
# Kaynak: kameradaki yol yamuğu; hedef: kuş bakışındaki dikdörtgen.
# Sıra ikisinde de: sol-üst, sağ-üst, sağ-alt, sol-alt.
# Ana video (Udacity project_video, 1280×720) için ölçüldü: iki düz yol karesinde
# (data/duz_yol_1.jpg, duz_yol_2.jpg) sol ve sağ çizgiye satır satır doğru uyduruldu
# (en büyük sapma 1.6 px), yamuk iki resmin ortalamasından çıkarıldı. Kuş bakışında
# eğiklik 9–10 px, genişlik hatası %2 (önceki kaba noktalarla 38–40 px, %9).
# Denetlemek için: python -m lane.perspective kontrol data/duz_yol_1.jpg
PERSPECTIVE_SRC = ((0.455, 0.639), (0.548, 0.639), (0.867, 1.000), (0.165, 1.000))
PERSPECTIVE_DST = ((0.25, 0.00), (0.75, 0.00), (0.75, 1.00), (0.25, 1.00))
SRC_DRAW_COLOR = (255, 0, 255)  # BGR mor: yamuğu ve hedef dikdörtgeni çizerken

# Kamera açısı farklı videolar için kendi yamukları. Dosya adı (uzantısız) bu adlardan
# biriyle başlıyorsa use_video() PERSPECTIVE_SRC'yi onunla değiştirir; diğer videolarda
# yukarıdaki ana video değeri geçerlidir.
# zor_golge (Udacity challenge_video): 210–380. karelerdeki (7–13. sn) düz bölümde çizgi pikselleri
# toplanıp her çizgiye RANSAC ile doğru uyduruldu (en büyük sapma 4.4 px). Kaybolma noktası
# y≈440 (ana videoda ≈420); üst kenar ana videodakiyle aynı derinlik oranında seçildi.
PERSPECTIVE_BY_VIDEO = {
    "zor_golge": ((0.485, 0.663), (0.564, 0.663), (0.805, 1.000), (0.211, 1.000)),
    "kesit_asinmis": ((0.485, 0.663), (0.564, 0.663), (0.805, 1.000), (0.211, 1.000)),
}
DEFAULT_PERSPECTIVE_SRC = PERSPECTIVE_SRC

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


# --- Panel ve karşılaştırma videosu (debug_panel.py — Semih) --------------------------
PANEL_TILE_WIDTH = 480  # 8 panelin her biri (4×2 düzen → 1920 px genişlik)
PANEL_COLOR_ONLY = (0, 255, 0)  # BGR: birleşimde yalnız renk eşiğinden gelen pikseller
PANEL_EDGE_ONLY = (255, 128, 0)  # BGR: birleşimde yalnız kenardan gelen pikseller
COMPARE_WIDTH = 1920  # karşılaştırma videosunun toplam genişliği (giriş + sonuç)

# --- Değerlendirme (degerlendirme.py — ortak) ---------------------------------------
# Şerit merkezi kuş bakışının alt satırında bir karede kare genişliğinin bu oranından
# fazla kayarsa "ani sıçrama" sayılır (planın süreklilik ölçütü). 1280 px'te 25.6 px.
EVAL_JUMP = 0.02

def to_pixels(points, size):
    """Oran olarak verilen noktaları piksele çevirir.

    points: ((x_oran, y_oran), ...); size: (genişlik, yükseklik).
    Döner: N×2 float32 dizi (cv2.getPerspectiveTransform'un istediği tip).
    """
    w, h = size
    return (np.asarray(points, dtype=np.float32) * np.float32([w, h])).astype(np.float32)


def perspective_for(video_path):
    """Videonun perspektif kaynak yamuğu: PERSPECTIVE_BY_VIDEO'da adı varsa onunki,
    yoksa ana video değeri (DEFAULT_PERSPECTIVE_SRC)."""
    stem = Path(video_path).stem
    for prefix, src in PERSPECTIVE_BY_VIDEO.items():
        if stem.startswith(prefix):
            return src
    return DEFAULT_PERSPECTIVE_SRC


def use_video(video_path):
    """PERSPECTIVE_SRC'yi videoya göre ayarlar (hat ve araçlar videoyu açarken çağırır).
    Döner: kullanılan yamuk."""
    global PERSPECTIVE_SRC
    PERSPECTIVE_SRC = perspective_for(video_path)
    return PERSPECTIVE_SRC
