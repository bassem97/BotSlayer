"""Dump frames from recordings for labeling.

    python -m src.capture.frame_extractor data/raw_videos --every 1.0
"""
import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from src.capture.video_reader import VideoReader

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def find_videos(src):
    src = Path(src)
    return [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS
                                              and not p.name.endswith(".part.mp4"))  # crop_game still writing it


def extract_frames(video, out_dir, every=1.0, width=None):
    """Save one frame every `every` seconds to out_dir/<video stem>/. Returns the number written."""
    video = Path(video)
    out = Path(out_dir) / video.stem
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with VideoReader(video, width) as reader:
        step = max(1, round(every * reader.fps))
        for frame, _ in tqdm(reader.frames(step), total=reader.count(step), desc=video.name):
            cv2.imwrite(str(out / f"{video.stem}_{reader.index:06d}.jpg"), frame)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", default="data/raw_videos", help="video file or folder")
    ap.add_argument("--out", default="data/frames")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between saved frames")
    ap.add_argument("--width", type=int, default=540, help="resize width (match video.process_width)")
    args = ap.parse_args()
    for video in find_videos(args.src):
        print(f"{video.name}: {extract_frames(video, args.out, args.every, args.width)} frames")


if __name__ == "__main__":
    main()
