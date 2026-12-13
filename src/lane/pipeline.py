"""Aşama 1 — İşlem hattı (sorumlu: Mehmet).

Sözleşme
    pipe = LanePipeline(size)                 # size = (genişlik, yükseklik)
    result = pipe.process(frame, index=None)  # -> FrameResult
    process_video(input, output, ...)         # -> RunStats
    FrameResult, 8 panelli görünümün (debug_panel.py) tek girdisidir.

Tek kare denemesi (video verilmezse yapay kare kullanılır):
    python -m lane.pipeline [data/yol.mp4] [--kare 100]
    → outputs/deneme/ altına her ara çıktıyı PNG olarak yazar
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lane import config, lane_fit, overlay, roi, threshold, video_io
from lane.lane_fit import LaneFit
from lane.perspective import PerspectiveTransform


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


def binary_to_bgr(binary):
    """0/1 ikili görüntüyü gösterilebilir siyah-beyaz BGR'ye çevirir."""
    return np.dstack([binary * 255] * 3).astype(np.uint8)


class LanePipeline:
    def __init__(self, size):
        self.size = tuple(size)
        self.perspective = PerspectiveTransform(self.size)
        self.tracker = lane_fit.LaneTracker()
        self._next_index = 0

    def reset(self):
        """Yeni bir kesite geçerken önceki karelerin etkisini siler."""
        self.tracker.reset()

    def process(self, frame, index=None):
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"Kare {w}×{h}; hat {self.size[0]}×{self.size[1]} için kuruldu")
        if index is None:
            index = self._next_index
        self._next_index = index + 1

        parts = threshold.threshold_parts(frame)
        roi_binary = roi.apply_roi(parts.binary)
        warped_binary = self.perspective.warp(roi_binary)
        fit = self.tracker.update(warped_binary)
        output = overlay.draw_lane(frame, fit, self.perspective.Minv)
        if config.SHOW_STATUS:
            output = overlay.draw_status(output, [f"serit: {fit.method}"])

        return FrameResult(
            index=index,
            frame=frame,
            color_mask=parts.color,
            edge_mask=parts.edges,
            binary=parts.binary,
            roi_binary=roi_binary,
            warped=self.perspective.warp(frame),
            warped_binary=warped_binary,
            lane_vis=lane_fit.draw_fit(warped_binary, fit),
            fit=fit,
            output=output,
        )


@dataclass
class RunStats:
    frames: int = 0
    valid: int = 0
    methods: Counter = field(default_factory=Counter)

    def add(self, fit):
        self.frames += 1
        self.valid += int(fit.valid)
        self.methods[fit.method] += 1

    def summary(self):
        pct = 100 * self.valid / self.frames if self.frames else 0
        methods = ", ".join(f"{m} {n}" for m, n in self.methods.most_common())
        return (f"{self.frames} kare işlendi; şerit bulunan: {self.valid} (%{pct:.0f}); "
                f"yöntem: {methods or '-'}")


def process_video(input_path, output_path, start=0, end=None, on_result=None, progress=True):
    """Videonun [start, end) karelerini işler, boyanmış kareleri output_path'e yazar.

    on_result: her FrameResult ile çağrılır (ör. 8 panelli video yazmak için).
    """
    info = video_io.get_video_info(input_path)
    config.use_video(input_path)  # kamera açısı farklı videolar için kendi perspektif yamuğu
    pipe = LanePipeline(info.size)
    stats = RunStats()
    total = (min(end, info.frame_count) if end else info.frame_count) - start
    frames = video_io.read_frames(input_path, start, end)
    with video_io.VideoWriter(output_path, info.fps, info.size) as writer:
        for index, frame in tqdm(frames, total=max(total, 0), disable=not progress,
                                 unit="kare"):
            result = pipe.process(frame, index=index)
            writer.write(result.output)
            stats.add(result.fit)
            if on_result is not None:
                on_result(result)
    return stats


def save_intermediates(result, out_dir):
    """Bir FrameResult'ın bütün ara çıktılarını PNG olarak yazar."""
    out_dir = Path(out_dir)
    images = {
        "1_kare": result.frame,
        "2_renk": binary_to_bgr(result.color_mask),
        "3_kenar": binary_to_bgr(result.edge_mask),
        "4_ikili": binary_to_bgr(result.binary),
        "5_roi": binary_to_bgr(result.roi_binary),
        "6_kus_bakisi": result.warped,
        "7_seritler": result.lane_vis,
        "8_sonuc": result.output,
    }
    return [video_io.save_image(out_dir / f"{name}.png", img) for name, img in images.items()]


def _main(argv=None):
    """Tek kare denemesi; işlenen karenin FrameResult'ını döner."""
    parser = argparse.ArgumentParser(prog="python -m lane.pipeline")
    parser.add_argument("video", type=Path, nargs="?", help="yoksa yapay kare kullanılır")
    parser.add_argument("--kare", type=int, default=0, help="işlenecek kare numarası")
    parser.add_argument("--cikti", type=Path, default=Path("outputs/deneme"))
    args = parser.parse_args(argv)

    if args.video:
        config.use_video(args.video)  # process_video ile aynı perspektif yamuğu
        frame = video_io.read_frame(args.video, args.kare)
    else:
        from lane import synthetic

        frame = synthetic.make_frame(curve=0.06).frame
    h, w = frame.shape[:2]
    result = LanePipeline((w, h)).process(frame, index=args.kare)
    save_intermediates(result, args.cikti)
    print(f"Şerit {'bulundu' if result.fit.valid else 'bulunamadı'} "
          f"({result.fit.method}); ara çıktılar: {args.cikti}")
    return result


if __name__ == "__main__":
    _main()
