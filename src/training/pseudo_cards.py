"""Rebuild data/cards/<Card>/ from footage: the card model names hand/next crops, confident reads are kept.

    python -m src.training.pseudo_cards data/matches data/bot_matches --min-conf 0.98 --cap 30

Each clip uses its own layout (src/config/layouts.yaml; bot_* recordings: settings_bluestacks.yaml). Unsure crops
go to data/cards/_unsure/ (cap per clip) for a later pass. --skip <clip stem> leaves clips out (e.g. ones the model
is known to misread, labelled by hand instead).
"""
import argparse
from pathlib import Path

import cv2

from src.capture.frame_extractor import find_videos
from src.capture.video_reader import VideoReader
from src.config import load_settings, settings_for
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import UIRegions

BOT_SETTINGS = Path("src/config/settings_bluestacks.yaml")


def layout(video):
    return BOT_SETTINGS if Path(video).name.startswith("bot_") else settings_for(video)


def run(srcs, model, out, min_conf, cap, unsure_cap, every, skip):
    det = CardDetector(model)
    total = 0
    for video in (v for s in srcs for v in find_videos(s)):
        path = layout(video)
        if video.stem in skip or path is None:
            continue
        cfg = load_settings(path)
        ui = UIRegions(cfg["ui"])
        kept, unsure, last = {}, 0, {}
        try:
            reader = VideoReader(video, cfg["video"]["process_width"])
        except FileNotFoundError:
            continue
        with reader:
            step = max(1, round(every * reader.fps))
            for frame, _ in reader.frames(step):
                crops = [c for team in ui.teams for c in ui.get_card_regions(frame, team)]
                if not crops or any(c.size == 0 for c in crops):
                    break
                for i, ((label, conf), c) in enumerate(zip(det.predict(crops), crops)):
                    if i in last and cv2.absdiff(c, last[i]).mean() < 3:
                        continue  # slot unchanged: a duplicate adds nothing
                    last[i] = c
                    name = f"{video.stem}_{reader.index:06d}_{i}.png"
                    if conf >= min_conf:
                        if kept.get(label, 0) >= cap:
                            continue
                        kept[label] = kept.get(label, 0) + 1
                        d = out / label
                    elif unsure < unsure_cap:
                        unsure += 1
                        d = out / "_unsure"
                    else:
                        continue
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / name), c)
        n = sum(kept.values())
        total += n
        print(f"{video.name}: {n} crops, {len(kept)} cards, {unsure} unsure (total {total})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+")
    ap.add_argument("--model", default="models/cards/best.pt")
    ap.add_argument("--out", default="data/cards")
    ap.add_argument("--min-conf", type=float, default=0.98)
    ap.add_argument("--cap", type=int, default=30, help="crops per card per clip")
    ap.add_argument("--unsure-cap", type=int, default=20, help="unsure crops per clip")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    run(a.src, a.model, Path(a.out), a.min_conf, a.cap, a.unsure_cap, a.every, set(a.skip))


if __name__ == "__main__":
    main()
