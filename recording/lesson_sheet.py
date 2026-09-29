"""Quality gate for the lessons: an image sheet of random plays. Each cell is the clip's frame where the play's tag
rested, the tag circled (yellow), the lesson's tile boxed (red), the units the detector saw dotted (blue = the
player's, orange = the opponent's, name beside) and the card the model read written under it. Check by eye: the
box should sit where the card landed, under its tag, the name should match the tag's text, the dots the troops.

    python -m recording.lesson_sheet                  # 50 plays from data/plays -> data/plays/_gate/sheet.png
    python -m recording.lesson_sheet --n 100 --seed 2
    python -m recording.lesson_sheet --match Mohamed_Light   # one channel's clips only -> sheet_Mohamed_Light_0.png
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from src.capture.video_reader import VideoReader
from src.config import load_settings, settings_for
from src.game.tags import COLS, ROWS
from src.vision.ui_regions import ArenaCalibration

CLIP_DIRS = ("data/matches", "data/bot_matches")
CELL = 200  # px, square
OURS, THEIRS = (255, 120, 0), (0, 140, 255)  # BGR, as in the bot's watch overlay


def cell(clip, lesson):
    """One play drawn on its clip's frame, cropped around the tile."""
    cfg = load_settings(settings_for(clip))
    arena = ArenaCalibration(cfg["arena"])
    with VideoReader(clip, cfg["video"]["process_width"]) as reader:
        reader.seek(t=max(lesson["tag"][0], lesson["tag"][1] - 0.4))  # resting, before the text fades
        f = reader.get_frame()
    if f is None:
        return np.zeros((CELL + 20, CELL, 3), np.uint8)
    f = f.copy()
    x, y = lesson["tile"]
    x1, y1 = arena.to_pixels(x / COLS, y / ROWS, f.shape)
    x2, y2 = arena.to_pixels((x + 1) / COLS, (y + 1) / ROWS, f.shape)
    cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.circle(f, tuple(lesson["tag"][2:4]), 6, (0, 255, 255), 2)
    for name, ux, uy, ours in lesson.get("units", []):
        p = arena.to_pixels((ux + 0.5) / COLS, (uy + 0.5) / ROWS, f.shape)
        cv2.circle(f, p, 4, OURS if ours else THEIRS, -1)
        cv2.putText(f, name[:10], (p[0] + 5, p[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, OURS if ours else THEIRS, 1,
                    cv2.LINE_AA)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2 - CELL // 4  # the tag sits ~2.7 tiles above: keep both in view
    pad = cv2.copyMakeBorder(f, CELL, CELL, CELL, CELL, cv2.BORDER_CONSTANT)
    out = pad[cy + CELL // 2:cy + CELL // 2 + CELL, cx + CELL // 2:cx + CELL // 2 + CELL]
    label = np.zeros((20, CELL, 3), np.uint8)
    lone = "" if lesson["tag"][4] else " *"  # * = tag seen without its level line
    cv2.putText(label, f"{lesson['card']} {tuple(lesson['tile'])}{lone}"[:30], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([out, label])


def sheet(plays_root, n=50, seed=0, clip_dirs=CLIP_DIRS, cols=10, match=""):
    """-> image of n random plays that have a tile (fewer if there aren't n), from the clips whose name has `match`."""
    found = []
    for f in sorted(Path(plays_root).glob("*/lessons.jsonl")):
        if match not in f.parent.name:
            continue
        clip = next((p for d in clip_dirs if (p := Path(d) / f"{f.parent.name}.mp4").exists()), None)
        if clip is not None:
            found += [(clip, lesson) for lesson in map(json.loads, f.read_text(encoding="utf-8").splitlines())
                      if lesson["kind"] == "play" and lesson["tile"] is not None]
    pick = random.Random(seed).sample(found, min(n, len(found)))
    cells = [cell(clip, lesson) for clip, lesson in pick]
    cells += [np.zeros_like(cells[0])] * (-len(cells) % cols) if cells else []
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]) if cells else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plays", default="data/plays")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--match", default="", help="only clips whose name contains this (a channel)")
    args = ap.parse_args()
    img = sheet(args.plays, args.n, args.seed, match=args.match)
    if img is None:
        raise SystemExit(f"no plays with a tile in {args.plays}")
    out = Path(args.plays) / "_gate" / f"sheet_{args.match + '_' if args.match else ''}{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"-> {out}: count the cells whose red box is not under the yellow tag, or whose name is wrong")


if __name__ == "__main__":
    main()
