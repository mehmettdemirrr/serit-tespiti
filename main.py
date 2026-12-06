"""Yol videosunda şerit tespiti — tek komutla çalışan betik.

    python main.py --input data/yol.mp4 --output outputs/sonuc.mp4
    python main.py --input data/yol.mp4 --output outputs/kesit.mp4 --start 12 --end 20
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lane.pipeline import process_video  # noqa: E402
from lane.video_io import get_video_info  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Yol videosunda şerit tespiti")
    parser.add_argument("--input", required=True, type=Path, help="giriş videosu")
    parser.add_argument("--output", required=True, type=Path, help="sonuç videosu (.mp4)")
    parser.add_argument("--start", type=float, default=0.0, help="başlangıç (saniye)")
    parser.add_argument("--end", type=float, default=None, help="bitiş (saniye)")
    parser.add_argument("--quiet", action="store_true", help="ilerleme çubuğunu gizle")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        fps = get_video_info(args.input).fps
    except (FileNotFoundError, IOError) as err:
        print(f"Hata: {err}", file=sys.stderr)
        return 1
    start = round(args.start * fps)
    end = None if args.end is None else round(args.end * fps)
    stats = process_video(args.input, args.output, start, end, progress=not args.quiet)
    print(stats.summary())
    print(f"Sonuç: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
