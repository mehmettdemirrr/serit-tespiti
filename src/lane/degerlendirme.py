"""Değerlendirme (ortak): planın üç ölçütü, test kesiti başına.

    Doğruluk   : her kesitin etiket/etiketler.csv tablosundaki elle girilmiş etiketlerden
                 "doğru / kısmen / hatalı" oranları (debug_panel her 10. kareyi hazırlar).
    Tutarlılık : kuş bakışında iki şerit arasındaki genişliğin kareden kareye oynaması
                 (standart sapma ve iki kare arası ortalama fark) ve beklenen genişlikten
                 ortalama sapma.
    Süreklilik : şeridin hiç gösterilemediği kareler ("yok"), o karenin şeridi reddedilip
                 önceki karelerin sonucuyla devam edilen kareler ("takip") ve şerit
                 merkezinin bir karede EVAL_JUMP'tan fazla kaydığı ani sıçramalar.

Ölçümler kuş bakışının en alt satırında yapılır. Sıçrama iki türlü sayılır:
    ham        : her karenin kendi tespiti (yumuşatmasız; o karede şeride atanan piksellere
                 uydurulan eğri) bir önceki kareninkine göre. Hattın kareden kareye ne kadar
                 kararlı bulduğunu gösterir; tek karelik hatalı bir tespit gidiş ve dönüş
                 olarak iki sıçrama sayılır.
    gösterilen : hattın gösterdiği (son SMOOTH_FRAMES karenin ortalaması) şerit. Takipçi
                 MAX_JUMP'tan büyük kaymaları reddettiği için bu sayı yapısı gereği çok
                 küçük kalır; izleyicinin gördüğünü anlatır.
Genişlik ölçümleri hattın gösterdiği şeritten, yalnızca o karenin kendi tespitinin kabul
edildiği karelerde yapılır: "takip" karelerinde önceki karelerin şeridi tekrarlandığından
bunlar katılsaydı genişlik olduğundan kararlı görünürdü.

Etiketler yorumlanırken büyük/küçük harf ve Türkçe karakter fark etmez:
"doğru/dogru/d", "kısmen/kismen/k", "hatalı/hatali/h". Video adlarında * ve ? kullanılabilir
(PowerShell bunları açmadığı için betik kendisi açar).

    python -m lane.degerlendirme data/kesit_*.mp4
    python -m lane.degerlendirme data/kesit_duz.mp4 --etiket-kok outputs --cikti outputs/degerlendirme.md

Etiket tablosu her video için <etiket-kok>/<video adı>/etiket/etiketler.csv yolunda aranır;
debug_panel'in varsayılan çıktısıyla aynıdır (python -m lane.debug_panel --input <video>).
"""

import argparse
import glob
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lane import config, lane_fit, video_io

LABELS = ("dogru", "kismen", "hatali")
_FOLD = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
_ALIASES = {"dogru": "dogru", "d": "dogru", "kismen": "kismen", "k": "kismen",
            "hatali": "hatali", "h": "hatali"}


def normalize_label(text):
    """Elle yazılmış etiketi "dogru" / "kismen" / "hatali" / "" (boş) ya da None'a
    (tanınmayan) çevirir."""
    key = (text or "").strip().translate(_FOLD).lower()
    if not key:
        return ""
    return _ALIASES.get(key)


@dataclass
class ClipMetrics:
    name: str
    frames: int = 0
    methods: Counter = field(default_factory=Counter)
    widths: list = field(default_factory=list)  # kuş bakışı alt satırda şerit genişliği (px)
    width_steps: list = field(default_factory=list)  # ardışık iki kare arası genişlik farkı
    jumps: int = 0  # gösterilen (yumuşatılmış) şeritte ani sıçrama
    raw_jumps: int = 0  # karenin kendi (yumuşatmasız) tespitinde ani sıçrama
    expected_width: float = 0.0
    labels: Counter = field(default_factory=Counter)
    label_file: Path | None = None

    # --- süreklilik
    @property
    def shown(self):
        """Şeridin gösterildiği kare oranı (yok olmayan kareler)."""
        return 1 - self.methods["yok"] / self.frames if self.frames else 0.0

    # --- tutarlılık
    @property
    def width_std(self):
        return float(np.std(self.widths)) if self.widths else float("nan")

    @property
    def width_step(self):
        """İki ardışık kare arasında genişliğin ortalama mutlak değişimi (px); arada
        ölçülmeyen kare varsa o çift sayılmaz."""
        return float(np.mean(self.width_steps)) if self.width_steps else float("nan")

    @property
    def width_error(self):
        """Genişliğin beklenen genişlikten ortalama göreli sapması (0.05 = %5)."""
        if not self.widths or not self.expected_width:
            return float("nan")
        return float(np.mean(np.abs(np.array(self.widths) - self.expected_width))
                     / self.expected_width)

    # --- doğruluk
    @property
    def labelled(self):
        return sum(self.labels[k] for k in LABELS)

    def label_ratio(self, key):
        return self.labels[key] / self.labelled if self.labelled else float("nan")


def measure_clip(video_path, progress=False):
    """Videoyu hattan geçirip tutarlılık ve süreklilik ölçümlerini döner."""
    from tqdm import tqdm

    from lane.pipeline import LanePipeline

    video_path = Path(video_path)
    info = video_io.get_video_info(video_path)
    config.use_video(video_path)
    pipe = LanePipeline(info.size)
    w, h = info.size
    m = ClipMetrics(name=video_path.stem, expected_width=config.LANE_WIDTH * w)
    limit = config.EVAL_JUMP * w
    prev_center = prev_raw = prev_width = None  # önceki karenin değerleri (yoksa None)
    for index, frame in tqdm(video_io.read_frames(video_path), total=info.frame_count,
                             disable=not progress, unit="kare"):
        fit = pipe.process(frame, index=index).fit
        m.frames += 1
        m.methods[fit.method] += 1

        raw = raw_center(fit, h)
        if raw is not None and prev_raw is not None and abs(raw - prev_raw) > limit:
            m.raw_jumps += 1
        prev_raw = raw

        if fit.method == "yok" or fit.left is None or fit.right is None:
            prev_center = prev_width = None  # kayıptan sonraki ilk kare sıçrama sayılmaz
            continue
        left, right = np.polyval(fit.left, h - 1), np.polyval(fit.right, h - 1)
        center = (left + right) / 2
        if prev_center is not None and abs(center - prev_center) > limit:
            m.jumps += 1
        prev_center = center

        if fit.method == "takip":  # önceki karelerin şeridi: tutarlılığa katılmaz
            prev_width = None
            continue
        width = float(right - left)
        m.widths.append(width)
        if prev_width is not None:
            m.width_steps.append(abs(width - prev_width))
        prev_width = width
    return m


def raw_center(fit, h):
    """Karenin kendi tespitinin (yumuşatmasız) kuş bakışı alt satırdaki şerit merkezi:
    o karede iki şeride atanan piksellere yeniden eğri uydurulur. Piksel azsa None."""
    sides = []
    for pixels in (getattr(fit, "left_px", None), getattr(fit, "right_px", None)):
        coeffs = lane_fit.fit_polynomial(*pixels) if pixels is not None else None
        if coeffs is None:
            return None
        sides.append(np.polyval(coeffs, h - 1))
    return float(sum(sides) / 2)


def expand_paths(paths):
    """Joker karakterli (*, ?, [) adları dosyalara açar; eşleşme yoksa adı olduğu gibi
    bırakır (hata mesajı o adla verilir). PowerShell ve cmd bunları kendisi açmaz."""
    out = []
    for path in paths:
        text = str(path)
        matches = sorted(glob.glob(text)) if any(c in text for c in "*?[") else []
        out += [Path(p) for p in matches] or [Path(path)]
    return out


def read_label_counts(path):
    """etiketler.csv'deki etiketleri sayar: Counter(dogru=…, kismen=…, hatali=…, bos=…,
    bilinmeyen=…). Excel'in cp1254 kaydı da okunur."""
    from lane.debug_panel import read_labels

    rows, _extra = read_labels(path)
    counts = Counter()
    for row in rows.values():
        label = normalize_label(row.get("etiket"))
        counts["bilinmeyen" if label is None else (label or "bos")] += 1
    return counts


def label_path(label_root, video_path):
    return Path(label_root) / Path(video_path).stem / "etiket" / "etiketler.csv"


def _pct(x):
    return "–" if x != x else f"%{100 * x:.0f}"  # x != x: NaN


def _px(x):
    return "–" if x != x else f"{x:.1f}"


def report(metrics):
    """Ölçümleri Markdown tablosu olarak döner (rapora yapıştırılabilir)."""
    lines = [
        "| Kesit | Kare | Şerit gösterilen | Yok | Takip | Sıçrama (ham) | Sıçrama (gösterilen) | "
        "Genişlik std (px) | Kareler arası Δ (px) | Beklenenden sapma | Etiketli | Doğru | "
        "Kısmen | Hatalı |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        lines.append(
            f"| {m.name} | {m.frames} | {_pct(m.shown)} | {m.methods['yok']} | "
            f"{m.methods['takip']} | {m.raw_jumps} | {m.jumps} | {_px(m.width_std)} | "
            f"{_px(m.width_step)} | "
            f"{_pct(m.width_error)} | {m.labelled} | {_pct(m.label_ratio('dogru'))} | "
            f"{_pct(m.label_ratio('kismen'))} | {_pct(m.label_ratio('hatali'))} |")
    total = Counter()
    for m in metrics:
        total.update({k: m.labels[k] for k in LABELS})
    n = sum(total.values())
    if n:
        lines.append("")
        lines.append(f"Toplam {n} etiketli kare: doğru {_pct(total['dogru'] / n)}, "
                     f"kısmen {_pct(total['kismen'] / n)}, hatalı {_pct(total['hatali'] / n)}.")
    return "\n".join(lines)


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lane.degerlendirme")
    parser.add_argument("videolar", nargs="+", type=Path, help="test kesitleri")
    parser.add_argument("--etiket-kok", type=Path, default=Path("outputs"),
                        help="etiket tablolarının kök klasörü (varsayılan outputs)")
    parser.add_argument("--cikti", type=Path, default=Path("outputs/degerlendirme.md"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    metrics, warnings = [], []
    for video in expand_paths(args.videolar):
        try:
            m = measure_clip(video, progress=not args.quiet)
        except OSError as err:
            print(f"Hata: {err}", file=sys.stderr)
            return 1
        path = label_path(args.etiket_kok, video)
        if path.exists():
            try:
                m.labels = read_label_counts(path)
                m.label_file = path
            except ValueError as err:
                warnings.append(f"Uyarı: {path} okunamadı ({err}).")
            if m.labels["bilinmeyen"]:
                warnings.append(f"Uyarı: {path} içinde {m.labels['bilinmeyen']} etiket "
                                "tanınmadı (doğru / kısmen / hatalı yazılmalı).")
        else:
            warnings.append(f"Not: {video.stem} için etiket tablosu yok ({path}); "
                            f"python -m lane.debug_panel --input {video} ile hazırlanır.")
        metrics.append(m)

    text = report(metrics)
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    args.cikti.write_text(text + "\n", encoding="utf-8")
    print(text)
    for w in warnings:
        print(w)
    print(f"\nTablo: {args.cikti}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
