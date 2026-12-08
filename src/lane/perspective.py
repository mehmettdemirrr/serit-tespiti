"""Aşama 4 — Kuş bakışı dönüşümü (sorumlu: Semih).

Sözleşme
    pt = PerspectiveTransform(size)   # size = (genişlik, yükseklik)
    pt.M, pt.Minv                     # 3×3 matrisler: kamera → kuş bakışı, kuş bakışı → kamera
    pt.src, pt.dst                    # 4×2 float32 piksel noktaları (çizim için)
    pt.warp(img)   -> kuş bakışı görüntü; boyut ve dtype girdiyle aynı
    pt.unwarp(img) -> kamera görüntüsü;  boyut ve dtype girdiyle aynı
    0/1 ikili görüntü warp edildiğinde 0/1 kalır.

Yöntem
    Kameradaki yol yamuğu (PERSPECTIVE_SRC) kuş bakışında bir dikdörtgene (PERSPECTIVE_DST)
    eşlenir: cv2.getPerspectiveTransform 4 nokta çiftinden M'yi, ters yönden Minv'i çıkarır;
    cv2.warpPerspective görüntüyü dönüştürür. Yamuk düz bir yol karesinde şerit çizgilerinin
    üstüne oturursa kuş bakışında çizgiler dikey, aralarındaki genişlik de hedef dikdörtgenin
    genişliği (config.LANE_WIDTH) olur. lane_fit.py'nin hatalı kare kontrolü buna dayanır.

Noktaları seçmek ve denetlemek (resim ya da video karesi):
    python -m lane.perspective sec data/yol.mp4 --kare 120
        Pencerede sol şerit çizgisine 2, sağ şerit çizgisine 2 kez tıklanır; config.py'ye
        yapıştırılacak PERSPECTIVE_SRC satırı yazdırılır. r: baştan, Esc: çık.
    python -m lane.perspective kontrol data/yol.mp4 --kare 120
        outputs/perspektif/ altına kaynak yamuğu ve kuş bakışı görüntüyü yazar; kuş bakışında
        çizgilerin ne kadar dikey olduğunu ve genişliğin beklenenle farkını yazdırır.
    python -m lane.perspective
        Video verilmezse yapay kareyle aynı kontrol.
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from lane import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
# Kontrol raporunda "UYGUN" sayılan en büyük eğiklik (genişlik oranı). Ayar değil, yalnızca
# rapordaki yargı için; genişlik için lane_fit toleransının yarısı kullanılır.
MAX_TILT = 0.02


class PerspectiveTransform:
    def __init__(self, size, src=None, dst=None):
        """size: (genişlik, yükseklik). src/dst verilmezse config'teki oranlar kullanılır;
        verilirse onlar da oran olarak yorumlanır."""
        self.size = tuple(int(v) for v in size)
        self.src = config.to_pixels(config.PERSPECTIVE_SRC if src is None else src, self.size)
        self.dst = config.to_pixels(config.PERSPECTIVE_DST if dst is None else dst, self.size)
        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.Minv = cv2.getPerspectiveTransform(self.dst, self.src)

    def warp(self, img):
        return cv2.warpPerspective(img, self.M, self.size, flags=cv2.INTER_LINEAR)

    def unwarp(self, img):
        return cv2.warpPerspective(img, self.Minv, self.size, flags=cv2.INTER_LINEAR)

    def warp_points(self, points):
        """Kamera görünümündeki (x, y) noktalarını kuş bakışına taşır. N×2 float32 döner."""
        return _transform_points(points, self.M)

    def unwarp_points(self, points):
        """Kuş bakışındaki (x, y) noktalarını kamera görünümüne taşır. N×2 float32 döner."""
        return _transform_points(points, self.Minv)


def _transform_points(points, matrix):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)


def draw_quad(img, points, color, thickness=2):
    """Dört noktayı kapalı çokgen olarak çizilmiş YENİ görüntü döner (çizim yardımcısı)."""
    out = img.copy()
    pts = np.round(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], isClosed=True, color=color, thickness=thickness,
                  lineType=cv2.LINE_AA)
    return out


# --- Noktaları seçme --------------------------------------------------------------


def line_x_at(p1, p2, y):
    """(x1, y1)–(x2, y2) doğrusunun y satırındaki x'i."""
    (x1, y1), (x2, y2) = p1, p2
    if y1 == y2:
        raise ValueError("Bir çizginin iki noktası farklı satırlarda olmalı")
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1)


def src_from_lines(left_line, right_line, size, y_top=None, y_bottom=1.0):
    """Düz yolda iki şerit çizgisinin üstünden seçilmiş ikişer noktadan kaynak yamuğu.

    left_line, right_line: ((x, y), (x, y)) piksel; size: (genişlik, yükseklik).
    y_top, y_bottom: yamuğun üst ve alt kenarı (yükseklik oranı). y_top verilmezse
    config'teki mevcut üst kenar kullanılır.
    Döner: config.PERSPECTIVE_SRC biçiminde oranlar (sol-üst, sağ-üst, sağ-alt, sol-alt).
    """
    w, h = size
    if y_top is None:
        y_top = config.PERSPECTIVE_SRC[0][1]
    if not 0 <= y_top < y_bottom <= 1:
        raise ValueError("0 ≤ y_top < y_bottom ≤ 1 olmalı")
    corners = []
    for line, y in ((left_line, y_top), (right_line, y_top),
                    (right_line, y_bottom), (left_line, y_bottom)):
        x = line_x_at(*line, y * h)
        corners.append((round(x / w, 3), round(y, 3)))
    (lt, rt, rb, lb) = corners
    if not (lt[0] < rt[0] and lb[0] < rb[0]):
        raise ValueError("Sol çizgi sağ çizginin solunda olmalı (önce sol çizgiye tıklayın)")
    return tuple(corners)


def format_config(points, name="PERSPECTIVE_SRC"):
    """config.py'ye yapıştırılacak satır."""
    body = ", ".join(f"({x:.3f}, {y:.3f})" for x, y in points)
    return f"{name} = ({body})"


# --- Kuş bakışında düzlük kontrolü ----------------------------------------------------


class StraightnessReport(NamedTuple):
    left_bottom: float  # kuş bakışında sol çizginin alt üçte birdeki x'i (px)
    left_top: float  # ... üst üçte birdeki x'i
    right_bottom: float
    right_top: float
    expected_width: float  # config.LANE_WIDTH · genişlik (px)
    image_width: int  # kuş bakışı görüntünün genişliği (px)

    @property
    def width_bottom(self):
        return self.right_bottom - self.left_bottom

    @property
    def width_top(self):
        return self.right_top - self.left_top

    @property
    def max_tilt(self):
        """Çizgilerin üst ile alt arasındaki en büyük yatay kayması (px); düz yolda ~0."""
        return max(abs(self.left_top - self.left_bottom), abs(self.right_top - self.right_bottom))

    @property
    def width_error(self):
        """Genişliğin beklenenden en büyük göreli sapması (0.1 = %10)."""
        worst = max(abs(self.width_bottom - self.expected_width),
                    abs(self.width_top - self.expected_width))
        return worst / self.expected_width

    def summary(self):
        tol = config.LANE_WIDTH_TOLERANCE
        ok = self.width_error <= tol / 2 and self.max_tilt <= MAX_TILT * self.image_width
        verdict = "UYGUN" if ok else "AYAR GEREK"
        return (
            f"sol çizgi x: alt {self.left_bottom:.0f}, üst {self.left_top:.0f} | "
            f"sağ çizgi x: alt {self.right_bottom:.0f}, üst {self.right_top:.0f}\n"
            f"genişlik: alt {self.width_bottom:.0f} px, üst {self.width_top:.0f} px, "
            f"beklenen {self.expected_width:.0f} px (en büyük sapma %{100 * self.width_error:.0f}, "
            f"lane_fit toleransı %{100 * tol:.0f})\n"
            f"en büyük eğiklik: {self.max_tilt:.0f} px → {verdict}"
        )


def _peak_x(band, x0, x1):
    hist = band[:, x0:x1].sum(axis=0).astype(np.float64)
    if not hist.any():
        return float("nan")
    k = max(1, int(0.02 * band.shape[1]))
    hist = np.convolve(hist, np.ones(k) / k, mode="same")
    return float(x0 + np.argmax(hist))


def measure_straightness(binary_warped):
    """Düz yol karesinin kuş bakışı ikili görüntüsünde çizgilerin dikeyliği ve genişliği.

    Alt ve üst üçte birlik şeritlerde, sol ve sağ yarıdaki histogram tepeleri ölçülür.
    """
    h, w = binary_warped.shape
    mid = w // 2
    bottom = binary_warped[2 * h // 3:]
    top = binary_warped[: h // 3]
    return StraightnessReport(
        left_bottom=_peak_x(bottom, 0, mid),
        left_top=_peak_x(top, 0, mid),
        right_bottom=_peak_x(bottom, mid, w),
        right_top=_peak_x(top, mid, w),
        expected_width=config.LANE_WIDTH * w,
        image_width=w,
    )


# --- Komut satırı -----------------------------------------------------------------


def load_frame(path, index=0):
    """Resim dosyasını ya da videonun `index`. karesini BGR olarak okur.

    cv2.imread Türkçe karakterli yolları açamadığı için imdecode kullanılır.
    """
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Resim açılamadı: {path}")
        return img
    from lane import video_io

    return video_io.read_frame(path, index)


def _synthetic_frame():
    from lane import synthetic

    return synthetic.make_frame(dashed=False).frame


def check_frame(frame, out_dir, src=None):
    """Kaynak yamuğunu ve kuş bakışını PNG olarak yazar, düzlük raporunu döner."""
    from lane import roi, threshold
    from lane.video_io import save_image

    h, w = frame.shape[:2]
    pt = PerspectiveTransform((w, h), src=src)
    out_dir = Path(out_dir)
    save_image(out_dir / "kaynak.png", draw_quad(frame, pt.src, config.SRC_DRAW_COLOR))
    warped = pt.warp(frame)
    save_image(out_dir / "kus_bakisi.png", draw_quad(warped, pt.dst, config.SRC_DRAW_COLOR))
    binary_warped = pt.warp(roi.apply_roi(threshold.threshold(frame)))  # hattaki sırayla
    save_image(out_dir / "kus_bakisi_ikili.png", binary_warped * 255)
    return measure_straightness(binary_warped)


class _Picker:
    """Fareyle dört nokta toplar: önce sol çizgiye iki, sonra sağ çizgiye iki tıklama."""

    def __init__(self, frame):
        self.frame = frame
        self.points = []

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x, y))

    def render(self):
        img = self.frame.copy()
        for i, p in enumerate(self.points):
            color = (0, 0, 255) if i < 2 else (255, 0, 0)
            cv2.circle(img, p, 6, color, -1, cv2.LINE_AA)
        for a, b, color in ((0, 1, (0, 0, 255)), (2, 3, (255, 0, 0))):
            if len(self.points) > b:
                cv2.line(img, self.points[a], self.points[b], color, 2, cv2.LINE_AA)
        hint = ["sol cizgiye 2 tikla", "sol cizgiye 1 tikla", "sag cizgiye 2 tikla",
                "sag cizgiye 1 tikla", "Enter: kabul  r: bastan  Esc: cik"][len(self.points)]
        cv2.putText(img, hint, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2,
                    cv2.LINE_AA)
        return img


def pick_points(frame, y_top=None):
    """Etkileşimli nokta seçimi. Kabul edilirse PERSPECTIVE_SRC oranlarını, yoksa None döner."""
    h, w = frame.shape[:2]
    picker = _Picker(frame)
    window = "Perspektif noktalari"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, picker.on_mouse)
    src = None
    try:
        while True:
            img = picker.render()
            if len(picker.points) == 4:
                try:
                    src = src_from_lines(picker.points[:2], picker.points[2:], (w, h), y_top)
                    img = draw_quad(img, config.to_pixels(src, (w, h)), config.SRC_DRAW_COLOR)
                except ValueError as err:
                    print(f"Hata: {err}")
                    picker.points.clear()
                    continue
            cv2.imshow(window, img)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return None
            if key == ord("r"):
                picker.points.clear()
                src = None
            if key in (13, 10) and src is not None:
                return src
    finally:
        cv2.destroyWindow(window)


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lane.perspective")
    sub = parser.add_subparsers(dest="komut")
    for name, text in (("sec", "fareyle perspektif noktalarını seç"),
                       ("kontrol", "mevcut noktalarla kuş bakışını denetle")):
        p = sub.add_parser(name, help=text)
        p.add_argument("kaynak", type=Path, help="video ya da resim (düz yol karesi)")
        p.add_argument("--kare", type=int, default=0, help="videodaki kare numarası")
        p.add_argument("--cikti", type=Path, default=Path("outputs/perspektif"))
        if name == "sec":  # kontrol mevcut noktaları kullanır, üst kenar seçilmez
            p.add_argument("--ust", type=float, default=None,
                           help="yamuğun üst kenarı (yükseklik oranı); verilmezse config'teki")
    args = parser.parse_args(argv)

    if args.komut is None:
        report = check_frame(_synthetic_frame(), "outputs/perspektif")
        print("Yapay kare:\n" + report.summary())
        return

    config.use_video(args.kaynak)
    frame = load_frame(args.kaynak, args.kare)
    src = None
    if args.komut == "sec":
        src = pick_points(frame, args.ust)
        if src is None:
            print("Vazgeçildi.")
            return
        stem = Path(args.kaynak).stem
        profile = next((k for k in config.PERSPECTIVE_BY_VIDEO if stem.startswith(k)), None)
        if profile:
            print(f"\nBu videonun kendi yamuğu var: config.py'de PERSPECTIVE_BY_VIDEO[{profile!r}] "
                  "değerini şununla değiştirin:\n" + repr(src) + "\n")
        else:
            print("\nconfig.py'ye yapıştırın:\n" + format_config(src) + "\n")
    report = check_frame(frame, args.cikti, src=src)
    print(report.summary())
    print(f"Görüntüler: {args.cikti}")


if __name__ == "__main__":
    _main()
