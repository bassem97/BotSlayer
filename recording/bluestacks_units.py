"""Labelled frames of our own troops from the bot's matches, for a fine-tune of the unit detector on BlueStacks.
Every play the bot makes is logged (data/bot_matches/bot_<time>.jsonl: frame, card, tile). The taps land about
1.5 s after that frame, the game then shows a deploy clock on the tile for about 1.5 s, and the troop appears the
moment the clock goes: that frame is labelled. Our card is the unit that appeared at the tile and wasn't there the
frame before (the tile is often crowded: a nearest-box rule labelled bystanders, clocks and tower bars); the
detector's box gets the card's class, or, when the detector missed a single-unit card, a box of the dataset's
median size standing on the tile. The detector's other confident boxes keep their own class, so a fine-tune forgets
nothing. Frames are the live view crop (bot.units.view), so training sees what the live eyes see.

    python -m recording.bluestacks_units                 # data/bot_matches -> data/datasets/units_bs (+ sheet.png)
    python -m recording.bluestacks_units --weights models/units/best.pt --out data/datasets/units_bs

Then the fine-tune (README step 5b) and the check: python -m recording.units_check.
"""
import argparse
import json
import random
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from bot.brain import COLS, ROWS, base
from bot.units import DATASET_SIZE, DATASET_VIEW, NOT_A_UNIT, view
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

ORIGINAL = Path("data/datasets/units")  # wty-yy's dataset in YOLO layout (src/training/units_dataset.py)
BLUESTACKS = "src/config/settings_bluestacks.yaml"
CLASS = {"Knight": "knight", "Archers": "archer", "Minions": "minion", "Musketeer": "musketeer", "Giant": "giant",
         "Mini P.E.K.K.A": "mini-pekka"}  # the starter deck's troops -> the detector's classes
UNITS = {"knight": 1, "musketeer": 1, "giant": 1, "mini-pekka": 1, "archer": 2, "minion": 3}  # units a card spawns
# A single-unit card's box when the detector misses it: the dataset's median box (w, h in 0-1 of the 568x896 view).
SPAWN = {"knight": (0.121, 0.076), "musketeer": (0.071, 0.067), "giant": (0.184, 0.107), "mini-pekka": (0.085, 0.058)}
CLOCK_FROM, CLOCK_TO, STEP = 15, 45, 3  # frames after the logged one where the deploy clock is looked for
NEAR = (0.6 / COLS, 1.0 / ROWS)  # our card's units appear this close to the clock's spot (a box's centre is above
# the feet); wider, and a bystander took the label (16 of 40 boxes wrong by eye on the first build)
SAME = (0.6 / COLS, 0.8 / ROWS)  # a box this close to one in the frame before is the same unit, not a new one
PSEUDO_CONF = 0.5  # the detector's other boxes kept as labels, with its own class, from this confidence
VAL_EVERY = 5  # matches: one in five to val, by a hash of the match's name
_arena = None


def split_of(match):
    return "val" if zlib.crc32(match.encode()) % VAL_EVERY == 0 else "train"


def tile_in_view(tile, arena):
    """A tile's centre -> (x, y) in 0-1 of the view crop."""
    fx, fy = arena.to_frame((tile[0] + 0.5) / COLS, (tile[1] + 0.5) / ROWS)
    (x0, y0), (x1, y1) = arena.to_frame(*DATASET_VIEW[:2]), arena.to_frame(*DATASET_VIEW[2:])
    return (fx - x0) / (x1 - x0), (fy - y0) / (y1 - y0)


def spawn_box(cls, at):
    """The box of a just-spawned troop of class `cls` whose feet stand at `at` (view coordinates), or None."""
    if cls not in SPAWN:
        return None
    w, h = SPAWN[cls]
    cx, cy = min(max(at[0], w / 2), 1 - w / 2), min(max(at[1] - h * 0.45, h / 2), 1 - h / 2)
    return cx, cy, w, h


def detections(v, detector):
    """The detector's boxes on the view image v -> (cx, cy, w, h, class name, confidence), in 0-1 of the view."""
    d = detector.detect(v)
    W, H = DATASET_SIZE
    return [(round(float(x1 + x2) / 2 / W, 6), round(float(y1 + y2) / 2 / H, 6), round(float(x2 - x1) / W, 6),
             round(float(y2 - y1) / H, 6), detector.names[int(c)], round(float(p), 6))
            for (x1, y1, x2, y2), c, p in zip(d.xyxy, d.class_id, d.confidence)]


def _near(boxes, at, r):
    return [b for b in boxes if abs(b[0] - at[0]) <= r[0] and abs(b[1] - at[1]) <= r[1]]


def spawn_frame(cap, frame, at, detector, arena=None):
    """The frame where the card played at `at` (logged at `frame`) has just spawned: the first, CLOCK_FROM to
    CLOCK_TO frames later, without a deploy clock near the tile after one was seen. The clock proves the tap
    landed and marks the deploy point. -> (frames after `frame`, the detections the step before, the detections
    there, the clock's last spot), or None: no clock (the tap didn't land), it never left, or the recording ended."""
    global _arena
    arena = arena or _arena or (_arena := ArenaCalibration(load_settings(BLUESTACKS)["arena"]))
    spot, before = None, []
    for lag in range(CLOCK_FROM, CLOCK_TO + 1, STEP):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame + lag)
        ok, f = cap.read()
        if not ok:
            return None
        boxes = detections(view(cv2.resize(f, (540, 960)), arena), detector)
        clocks = [b for b in _near(boxes, at, (1.5 / COLS, 1.5 / ROWS)) if b[4] == "clock"]
        if spot and not clocks:
            return lag, before, boxes, spot
        if clocks:
            spot = clocks[0][:2]
        before = boxes
    return None


def label_spawn(at, cls, before, after, ids):
    """Labels (class id, cx, cy, w, h) for the spawn frame: the unit-class boxes near `at` in `after` with no
    counterpart in `before` are our card's units (at most as many as it spawns, nearest first); a single unit the
    detector missed gets its spawn box; every other box at PSEUDO_CONF+ keeps its class."""
    units = [b for b in _near(after, at, NEAR) if b[4] not in NOT_A_UNIT]
    old = [a for a in before if a[4] not in NOT_A_UNIT]  # the clock sat on the spot: only units count as "there"
    new = [b for b in units if not any(abs(b[0] - a[0]) <= SAME[0] and abs(b[1] - a[1]) <= SAME[1] for a in old)]
    new = sorted(new, key=lambda b: abs(b[0] - at[0]) + abs(b[1] - at[1]))[:UNITS[cls]]
    labels = [(ids[cls], *b[:4]) for b in new]
    if not new and UNITS[cls] == 1:
        labels = [(ids[cls], *spawn_box(cls, at))]
    labels += [(ids[b[4]], *b[:4]) for b in after if b not in new and b[5] >= PSEUDO_CONF]
    return labels


def build(matches, out, detector, arena, say=print):
    """Every play log under `matches` -> <out>/images|labels/<split>/<match>_<frame> (the spawn frame of each troop
    play), and <out>/data.yaml (the original dataset's train set listed once, ours twice). -> counts per split and
    the matches skipped."""
    out, names = Path(out), yaml.safe_load((ORIGINAL / "data.yaml").read_text(encoding="utf-8"))["names"]
    ids = {n: i for i, n in names.items()}
    got = {"train": 0, "val": 0, "skipped": []}
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        match = log.stem
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1:  # no recording, or still being written
            got["skipped"].append(match)
            say(f"{match}: no recording to read, skipped")
            continue
        split, n = split_of(match), 0
        for line in log.read_text(encoding="utf-8").splitlines():
            play = json.loads(line)
            cls = CLASS.get(base(play["card"] or ""))
            if cls is None:
                continue
            found = spawn_frame(cap, play["frame"], tile_in_view(play["tile"], arena), detector, arena)
            if found is None:
                continue
            lag, before, after, spot = found
            labels = label_spawn(spot, cls, before, after, ids)
            cap.set(cv2.CAP_PROP_POS_FRAMES, play["frame"] + lag)
            ok, f = cap.read()
            if not ok or not labels:
                continue
            stem = f"{match}_{play['frame'] + lag}"
            for sub in ("images", "labels"):
                (out / sub / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), view(cv2.resize(f, (540, 960)), arena))
            (out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels))
            n += 1
        cap.release()
        got[split] += n
        say(f"{match}: {n} frames -> {split}")
    original = str((ORIGINAL / "images/train").resolve())
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": [original, "images/train", "images/train"], "val": "images/val",
        "names": names}, sort_keys=False), encoding="utf-8")
    return got


THEIR_HALF = 0.45  # a box whose centre is above this (in 0-1 of the view) stands on their half: theirs


def sides(out, to, ours=frozenset(CLASS.values()), size=48):
    """48 px crops for the side model from the labelled frames: our cards' boxes as ours, boxes on their half as
    theirs (our troops rarely stand there). -> counts."""
    out, to = Path(out), Path(to)
    names = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["names"]
    got = Counter()
    for f in sorted(out.glob("labels/*/*.txt")):
        img = cv2.imread(str(out / "images" / f.parent.name / f"{f.stem}.jpg"))
        H, W = img.shape[:2]
        for k, line in enumerate(f.read_text().splitlines()):
            c, cx, cy, w, h = line.split()
            side = "ours" if names[int(c)] in ours else "theirs" if float(cy) < THEIR_HALF else None
            if side is None:
                continue
            x, y = round(float(cx) * W), round(float(cy) * H)
            crop = img[max(0, y - size // 2):y + size // 2, max(0, x - size // 2):x + size // 2]
            if crop.shape[0] < size // 2 or crop.shape[1] < size // 2:
                continue
            (to / f.parent.name / side).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(to / f.parent.name / side / f"{f.stem}_{k}.jpg"), cv2.resize(crop, (size, size)))
            got[side] += 1
    return dict(got)


def sheet(out, n=50, seed=0, cols=10):
    """n random labelled frames with their boxes and class names drawn, for a check by eye."""
    out = Path(out)
    names = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["names"]
    files = sorted(out.glob("labels/*/*.txt"))
    cells = []
    for f in random.Random(seed).sample(files, min(n, len(files))):
        img = cv2.imread(str(out / "images" / f.parent.name / f"{f.stem}.jpg"))
        H, W = img.shape[:2]
        for line in f.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            x1, y1 = round((float(cx) - float(w) / 2) * W), round((float(cy) - float(h) / 2) * H)
            x2, y2 = round((float(cx) + float(w) / 2) * W), round((float(cy) + float(h) / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, names[int(c)][:12], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(cv2.resize(img, (284, 448)))
    cells += [np.zeros_like(cells[0])] * (-len(cells) % cols) if cells else []
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]) if cells else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/bot_matches")
    ap.add_argument("--out", default="data/datasets/units_bs")
    ap.add_argument("--settings", default=BLUESTACKS)
    ap.add_argument("--weights", default=None, help="the detector whose boxes become labels (default: the settings')")
    args = ap.parse_args()
    cfg = load_settings(args.settings)
    detector = UnitDetector(args.weights or cfg["models"]["units"], cfg["models"]["unit_min_conf"])
    got = build(args.matches, args.out, detector, ArenaCalibration(cfg["arena"]))
    print(f"train {got['train']} frames, val {got['val']} frames, skipped {len(got['skipped'])} match(es) "
          f"-> {args.out}")
    img = sheet(args.out)
    if img is not None:
        cv2.imwrite(str(Path(args.out) / "sheet.png"), img)
        print(f"-> {Path(args.out) / 'sheet.png'}: check by eye that the boxes sit on the troops with the right names")
    print("side crops:", sides(args.out, Path(args.out).parent / "sides_bs"))


if __name__ == "__main__":
    main()
