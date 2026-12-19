"""Aşama 1 — Video okuma/yazma ve kareleri dışa aktarma (sorumlu: Mehmet).

Sözleşme
    get_video_info(path)                          -> VideoInfo(width, height, fps, frame_count)
    read_frames(path, start=0, end=None, step=1)  -> (kare_no, BGR kare) üreteci
    read_frame(path, index)                       -> tek BGR kare
    VideoWriter(path, fps, size)                  -> .write(frame); `with` ile kullanılır
                                                     (codec, api, params: OpenCV arka ucu ve ayarları)
    export_frames(path, out_dir, ...)             -> yazılan PNG dosyalarının listesi
    cut_clip(src, dst, start_s, end_s)            -> yazılan kare sayısı (test kesitleri için)

Komut satırı:
    python -m lane.video_io bilgi data/yol.mp4
    python -m lane.video_io kareler data/yol.mp4 outputs/kareler --adim 10
    python -m lane.video_io kesit data/yol.mp4 data/viraj.mp4 --bas 12 --son 20
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2

from lane import config


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def size(self):
        return (self.width, self.height)

    @property
    def duration(self):
        return self.frame_count / self.fps


def _open(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video bulunamadı: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {path}")
    return cap


def get_video_info(path):
    cap = _open(path)
    try:
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def read_frames(path, start=0, end=None, step=1):
    """[start, end) aralığındaki her `step`. kareyi (kare_no, kare) olarak verir."""
    if step < 1:
        raise ValueError("step en az 1 olmalı")
    cap = _open(path)
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        index = start
        while end is None or index < end:
            if (index - start) % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield index, frame
            elif not cap.grab():  # atlanan kareyi çözmeden geç
                break
            index += 1
    finally:
        cap.release()


def read_frame(path, index):
    for _, frame in read_frames(path, start=index, end=index + 1):
        return frame
    raise IndexError(f"{path} içinde {index}. kare yok")


class VideoWriter:
    def __init__(self, path, fps, size, codec=config.VIDEO_CODEC, api=cv2.CAP_ANY, params=()):
        """api: OpenCV arka ucu (ör. cv2.CAP_MSMF); params: [cv2.VIDEOWRITER_PROP_*, değer, ...]."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = tuple(size)
        self.count = 0
        fourcc = cv2.VideoWriter.fourcc(*codec)
        self._writer = cv2.VideoWriter(str(self.path), api, fourcc, fps, self.size, list(params))
        if not self._writer.isOpened():
            raise IOError(f"Video yazılamıyor: {self.path} (codec {codec})")

    def write(self, frame):
        h, w = frame.shape[:2]
        if (w, h) != self.size or frame.ndim != 3:
            raise ValueError(f"Kare {w}×{h}×{frame.shape[2:]}; beklenen {self.size} BGR")
        self._writer.write(frame)
        self.count += 1

    def close(self):
        self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def save_image(path, img):
    """cv2.imwrite'ın aksine Türkçe karakterli yollarda da çalışır."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise IOError(f"Görüntü kodlanamadı: {path}")
    path.write_bytes(buf.tobytes())
    return path


def export_frames(path, out_dir, start=0, end=None, step=1, ext=".png"):
    out_dir = Path(out_dir)
    return [
        save_image(out_dir / f"kare_{index:06d}{ext}", frame)
        for index, frame in read_frames(path, start, end, step)
    ]


def cut_clip(src, dst, start_s, end_s):
    info = get_video_info(src)
    start, end = round(start_s * info.fps), round(end_s * info.fps)
    with VideoWriter(dst, info.fps, info.size) as writer:
        for _, frame in read_frames(src, start, end):
            writer.write(frame)
    return writer.count


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lane.video_io")
    sub = parser.add_subparsers(dest="komut", required=True)

    p = sub.add_parser("bilgi", help="video boyutu, fps, kare sayısı")
    p.add_argument("video", type=Path)

    p = sub.add_parser("kareler", help="kareleri PNG olarak dışa aktar")
    p.add_argument("video", type=Path)
    p.add_argument("klasor", type=Path)
    p.add_argument("--adim", type=int, default=1, help="her kaçıncı kare")
    p.add_argument("--bas", type=float, default=0.0, help="başlangıç (saniye)")
    p.add_argument("--son", type=float, default=None, help="bitiş (saniye)")

    p = sub.add_parser("kesit", help="videodan bir kesit kes")
    p.add_argument("video", type=Path)
    p.add_argument("cikti", type=Path)
    p.add_argument("--bas", type=float, required=True, help="başlangıç (saniye)")
    p.add_argument("--son", type=float, required=True, help="bitiş (saniye)")

    args = parser.parse_args(argv)
    if args.komut == "bilgi":
        info = get_video_info(args.video)
        print(f"{info.width}×{info.height}, {info.fps:.2f} fps, "
              f"{info.frame_count} kare ({info.duration:.1f} sn)")
    elif args.komut == "kareler":
        fps = get_video_info(args.video).fps
        end = None if args.son is None else round(args.son * fps)
        paths = export_frames(args.video, args.klasor, round(args.bas * fps), end, args.adim)
        print(f"{len(paths)} kare yazıldı: {args.klasor}")
    else:
        count = cut_clip(args.video, args.cikti, args.bas, args.son)
        print(f"{count} kare yazıldı: {args.cikti}")


if __name__ == "__main__":
    _main()
