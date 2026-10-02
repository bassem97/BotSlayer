"""Labelled frames of our own troops from the bot's matches, for a fine-tune of the unit detector on BlueStacks.
Every play the bot makes is logged (data/bot_matches/bot_<time>.jsonl: frame, card, tile). The taps land about
1.5 s after that frame, the game then shows a deploy clock on the tile for about 1.5 s, and the troop lands on it
at once and stands there, still, until the clock goes (then it walks off: the first frame without the clock had it
a tile away). The second look in a row with the clock is labelled. Our card is the unit standing on the clock's
spot (its feet there: a box's centre sits above the feet), with the detector's box and the card's class, or, when
the detector missed a single-unit card, a box of the dataset's median size standing on the spot; a multi-unit
card with fewer than two boxes there gets no frame (one box is a bystander, most likely; none would teach the
troops as background). A play with no clock never landed: no label. The detector's other confident boxes keep
their own class, so a fine-tune forgets nothing. Frames are the live view crop (bot.units.view), so training sees
what the live eyes see.

    python -m recording.bluestacks_units                 # data/bot_matches -> data/datasets/units_bs (+ sheet.png)
    python -m recording.bluestacks_units --weights models/units/best.pt --out data/datasets/units_bs

Then the fine-tune (README step 5) and the check: python -m recording.units_check.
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

from bot.brain import COLS, ROWS, base, load_cards
from bot.units import DATASET_SIZE, DATASET_VIEW, NOT_A_UNIT, card_name, clock_theirs, view
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

ORIGINAL = Path("data/datasets/units")  # wty-yy's dataset in YOLO layout (src/training/units_dataset.py)
BLUESTACKS = "src/config/settings_bluestacks.yaml"
CLASS = {"Knight": "knight", "Archers": "archer", "Minions": "minion", "Musketeer": "musketeer", "Giant": "giant",
         "Mini P.E.K.K.A": "mini-pekka"}  # the starter deck's troops -> the detector's classes
UNITS = {"knight": 1, "musketeer": 1, "giant": 1, "mini-pekka": 1, "archer": 2, "minion": 3}  # units a card spawns
# A single-unit card's box when the detector misses it: the dataset's median box (w, h in 0-1 of the 568x896 view).
# Cards spawning several units: labelled only with their count in UNITS (one box of a group would teach the rest as
# background). For --all-cards (TV Royale replays show every card).
MULTI = frozenset({"Skeletons", "Skeleton Army", "Goblins", "Spear Goblins", "Goblin Gang", "Barbarians",
                   "Elite Barbarians", "Minion Horde", "Bats", "Guards", "Royal Recruits", "Wall Breakers",
                   "Royal Hogs", "Rascals", "Skeleton Dragons", "Three Musketeers", "Archers", "Minions",
                   "Goblin Demolisher", "Suspicious Bush", "Phoenix"})
SPAWN = {"knight": (0.121, 0.076), "musketeer": (0.071, 0.067), "giant": (0.184, 0.107), "mini-pekka": (0.085, 0.058)}
CLOCK_FROM, CLOCK_TO, STEP = 15, 45, 3  # frames after the logged one where the deploy clock is looked for
NEXT_NEAR = 2  # tiles: a later play this close could show its own clock in the window, which then ends before it
# Distances below are fractions of the view (568x896, the arena only): 1/COLS across and 1/ROWS down are about a tile.
NEAR = (0.6 / COLS, 1.0 / ROWS)  # our card's units stand this close to the clock's spot: the centre across, the
# feet down (wider, and a bystander took the label: 16 of 40 boxes wrong by eye on the first build)
REACH = (1.5 / COLS, 1.5 / ROWS)  # --reach: a troop walking off its clock is within this of its spot (TV Royale)
CLOCK_NEAR = (1.5 / COLS, 1.5 / ROWS)  # the deploy clock shows this close to the tapped tile
OVERLAP = 0.2  # a pseudo-label of a unit overlapping one of ours this much (IoU) is the same troop seen twice: dropped
PSEUDO_CONF = 0.5  # the detector's other boxes kept as labels, with its own class, from this confidence
VAL_EVERY = 5  # matches: one in five to val, by a hash of the match's name


def split_of(match):
    return "val" if zlib.crc32(match.encode()) % VAL_EVERY == 0 else "train"


def tile_in_view(tile, arena):
    """A tile's centre -> (x, y) in 0-1 of the view crop."""
    fx, fy = arena.to_frame((tile[0] + 0.5) / COLS, (tile[1] + 0.5) / ROWS)
    (x0, y0), (x1, y1) = arena.to_frame(*DATASET_VIEW[:2]), arena.to_frame(*DATASET_VIEW[2:])
    return (fx - x0) / (x1 - x0), (fy - y0) / (y1 - y0)


def tile_of(at, arena):
    """The inverse of tile_in_view: (x, y) in 0-1 of the view crop -> the tile it is on."""
    (x0, y0), (x1, y1) = arena.to_frame(*DATASET_VIEW[:2]), arena.to_frame(*DATASET_VIEW[2:])
    fx, fy = x0 + at[0] * (x1 - x0), y0 + at[1] * (y1 - y0)
    ax, ay = (fx - arena.left) / (arena.right - arena.left), (fy - arena.top) / (arena.bottom - arena.top)
    return min(COLS - 1, max(0, int(ax * COLS))), min(ROWS - 1, max(0, int(ay * ROWS)))


def card_classes(names, cards):
    """The detector's classes ({id: name}) -> {card: class} for every troop or building card in `cards` the
    detector has a class for, leaving out MULTI cards whose unit count isn't in UNITS."""
    out = {}
    for cls in names.values():
        card = card_name(cls, cards)
        if (card in cards and cards[card][1] in ("Troop", "Building") and (card not in MULTI or cls in UNITS)):
            out.setdefault(card, cls)
    return out


def play_class(card, classes, ids):
    """A logged play's card -> the class its troop is labelled with: its evolution's class for an evolved play
    ("Knight (Evo)") when the detector has one ("knight-evolution"), else the card's (`classes`); None if neither."""
    cls = classes.get(base(card or ""))
    return f"{cls}-evolution" if cls and "(Evo)" in card and f"{cls}-evolution" in ids else cls


def median_boxes(labels, names):
    """A YOLO labels folder and its classes ({id: name}) -> {name: (w, h)}, each class's median box (classes never
    boxed are left out): the stand-in for a troop of any card the detector misses (--all-cards)."""
    sizes = {}
    for f in Path(labels).glob("*.txt"):
        for line in f.read_text().splitlines():
            c, _, _, w, h = line.split()
            sizes.setdefault(names.get(int(c)), []).append((float(w), float(h)))
    return {n: (float(np.median([w for w, _ in v])), float(np.median([h for _, h in v])))
            for n, v in sizes.items() if n is not None}


def spawn_box(cls, at, sizes=SPAWN):
    """The box of a just-spawned troop of class `cls` whose feet stand at `at` (view coordinates), or None.
    `sizes`: {class: (w, h)}, SPAWN (the starter deck's) unless given."""
    if cls not in sizes:
        return None
    w, h = sizes[cls]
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


def _unit(name):
    """A troop or building, as the live eyes count them (bot.units.UnitEyes.skip): not a tower, bar, clock, pad..."""
    return name not in NOT_A_UNIT and not name.startswith("pad_")


def _stands(b, at):
    """How far a box's feet (the bottom of the box, its centre across) stand from `at`: (across, down)."""
    return abs(b[0] - at[0]), abs(b[1] + b[3] / 2 - at[1])


def _iou(a, b):
    w = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    h = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def last_lag(plays, i):
    """The last frame after plays[i]'s to look for its clock: CLOCK_TO, or earlier when a later play within
    NEXT_NEAR tiles could show its own clock in the window (a refused tap retried next to it, a support card)."""
    tx, ty = plays[i]["tile"]
    later = [p["frame"] for p in plays[i + 1:]
             if abs(p["tile"][0] - tx) <= NEXT_NEAR and abs(p["tile"][1] - ty) <= NEXT_NEAR]
    return min(CLOCK_TO, min(later) - plays[i]["frame"] + CLOCK_FROM - 1) if later else CLOCK_TO


THEIRS_SCAN = 10  # frames between looks for their clocks (a clock shows ~15 frames)


def _xyxy(b):
    """A box (cx, cy, w, h in 0-1 of the view) -> pixel corners on the view."""
    W, H = DATASET_SIZE
    return (b[0] - b[2] / 2) * W, (b[1] - b[3] / 2) * H, (b[0] + b[2] / 2) * W, (b[1] + b[3] / 2) * H


def their_clocks(cap, detector, arena, every=THEIRS_SCAN):
    """Their deploys in a recording: a red clock (theirs; ours is blue) seen at two looks STEP apart, once (a clock
    shows ~15 frames: the next scan look can see it again). -> [(frame of the second look, spot)]."""
    got, frame, n = [], 0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    while frame < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, f = cap.read()
        if not ok:
            break
        v = view(cv2.resize(f, (540, 960)), arena)
        clocks = [b for b in detections(v, detector) if b[4] == "clock" and clock_theirs(v, _xyxy(b))
                  and not any(frame - f <= 2 * every and abs(b[0] - s[0]) <= 1 / COLS and abs(b[1] - s[1]) <= 1 / ROWS
                              for f, s in got)]  # listed at the last look: the same deploy
        if clocks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame + STEP)
            ok, f = cap.read()
            if not ok:
                break
            again = detections(view(cv2.resize(f, (540, 960)), arena), detector)
            for c in clocks:
                near = [b for b in _near(again, c[:2], (0.5 / COLS, 0.5 / ROWS)) if b[4] == "clock"]
                if near:
                    got.append((frame + STEP, near[0][:2]))
        frame += every
    return got


def spawn_frame(cap, frame, at, detector, arena, until=CLOCK_TO, walk=False):
    """The frame where the card played at `at` (logged at `frame`) stands just spawned: the second look in a row,
    CLOCK_FROM to `until` frames later, with a deploy clock near the tile (the troop lands at the first look and
    stands over its clock until the clock goes; the first frame without the clock had it a tile away). The clock
    proves the tap landed and marks the deploy point. -> (frames after `frame`, the detections there, the clock's
    spot, the view image there), or None: no clock twice in a row (the tap didn't land, or a flicker), or the
    recording ended. With `walk`, the first look after that without the clock (the troop walking off it, as the
    check and the live eyes see it; the clock's spot kept), or None if the clock is still there at `until`."""
    seen, spot = False, None
    for lag in range(CLOCK_FROM, until + 1, STEP):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame + lag)
        ok, f = cap.read()
        if not ok:
            return None
        v = view(cv2.resize(f, (540, 960)), arena)
        boxes = detections(v, detector)
        clocks = [b for b in _near(boxes, at, CLOCK_NEAR) if b[4] == "clock"]
        if spot is not None and not clocks:
            return lag, boxes, spot, v
        if clocks and seen and spot is None:
            spot = min(clocks, key=lambda b: abs(b[0] - at[0]) + abs(b[1] - at[1]))[:2]
            if not walk:
                return lag, boxes, spot, v
        seen = bool(clocks)
    return None


def label_spawn(at, cls, boxes, ids, sizes=SPAWN, reach=None):
    """Labels (class id, cx, cy, w, h) for the spawn frame: the unit-class boxes standing on `at` (NEAR, by their
    feet) are our card's units, nearest first, at most as many as it spawns; a single unit the detector missed gets
    its spawn box; a multi-unit card with fewer than two boxes there gives no labels at all (no frame: one box is a
    bystander, most likely). Every other box at PSEUDO_CONF+ keeps its class, unless it overlaps one of ours (the
    same troop seen twice). With `reach` (walking, a moment after the clock went: TV Royale), our units are the
    unit boxes within it, whatever the detector named them, and a card with none gets no frame (never a guess)."""
    near = sorted((b for b in boxes if _unit(b[4]) and all(d <= r for d, r in zip(_stands(b, at), reach or NEAR))),
                  key=lambda b: sum(_stands(b, at)))[:UNITS.get(cls, 1)]
    if UNITS.get(cls, 1) > 1 and len(near) < 2:
        return []
    if not near and (reach or spawn_box(cls, at, sizes) is None):
        return []  # a card with no box of its own there and no dataset box to stand in for it
    ours = [(ids[cls], *b[:4]) for b in near] or [(ids[cls], *spawn_box(cls, at, sizes))]
    return ours + [(ids[b[4]], *b[:4]) for b in boxes if b not in near and b[5] >= PSEUDO_CONF
                   and (not _unit(b[4]) or not any(_iou(b, o[1:]) >= OVERLAP for o in ours))]


def build(matches, out, detector, arena, say=print, walk=False, classes=None, sizes=SPAWN, reach=None):
    """Every play log under `matches` -> <out>/images|labels/<split>/<match>_<frame> (the spawn frame of each troop
    play), and <out>/data.yaml (the original dataset's train set listed once, ours twice). -> counts per split, our
    labelled cards, the multi-unit plays left unboxed, and the matches skipped. `out` must be fresh: the stems of
    an older build would stay next to the new ones. `walk`: each troop at the first look after its clock went
    (spawn_frame), not over its clock. `classes`: {card: detector class} labelled (CLASS: our deck's troops)."""
    out, names = Path(out), yaml.safe_load((ORIGINAL / "data.yaml").read_text(encoding="utf-8"))["names"]
    if any(out.glob("*/*/*")):
        raise FileExistsError(f"{out} already holds a build: build into a fresh folder")
    ids = {n: i for i, n in names.items()}
    got = {"train": 0, "val": 0, "skipped": [], "cards": Counter(), "unboxed": Counter()}
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        match = log.stem
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1:  # no recording, or still being written
            got["skipped"].append(match)
            say(f"{match}: no recording to read, skipped")
            continue
        split, n = split_of(match), 0
        plays = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for i, play in enumerate(plays):
            cls = play_class(play["card"], classes or CLASS, ids)
            if cls is None:
                continue
            found = spawn_frame(cap, play["frame"], tile_in_view(play["tile"], arena), detector, arena,
                                last_lag(plays, i), walk)
            if found is None:
                continue
            lag, boxes, spot, v = found
            labels = label_spawn(spot, cls, boxes, ids, sizes, reach)
            if not labels:
                got["unboxed"][cls] += 1
                continue
            stem = f"{match}_{play['frame'] + lag}"
            for sub in ("images", "labels"):
                (out / sub / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), v)
            (out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels))
            got["cards"][cls] += 1
            n += 1
        cap.release()
        got[split] += n
        say(f"{match}: {n} frames -> {split}")
    original = str((ORIGINAL / "images/train").resolve())
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": [original, "images/train", "images/train"], "val": "images/val",
        "names": names}, sort_keys=False), encoding="utf-8")
    return got


SIDE_SIZE = 48  # the side model's crops: the box itself, resized (src/training/units_dataset.py's side_crops)


def side_crop(img, box):
    """A box (cx, cy, w, h in 0-1 of img) -> its crop at SIDE_SIZE, cut as the original side set and the live eyes
    cut it, or None when it falls off the image."""
    H, W = img.shape[:2]
    cx, cy, w, h = box
    crop = img[max(0, int((cy - h / 2) * H)):int((cy + h / 2) * H) + 1,
               max(0, int((cx - w / 2) * W)):int((cx + w / 2) * W) + 1]
    return cv2.resize(crop, (SIDE_SIZE, SIDE_SIZE)) if crop.size else None


LATER = 15  # frames after the second clock look: the clock is gone and the troop walks, as the live eyes see it
WALK = (1.5 / COLS, 1.5 / ROWS)  # how far its feet may be from the spot by then


def _walker(v, detector, spot):
    """The unit standing nearest to `spot` (by its feet, within WALK) on the view v, or None."""
    near = [b for b in detections(v, detector) if _unit(b[4]) and all(d <= r for d, r in zip(_stands(b, spot), WALK))]
    return min(near, key=lambda b: sum(_stands(b, spot))) if near else None


def _view_at(cap, frame, arena):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, f = cap.read()
    return view(cv2.resize(f, (540, 960)), arena) if ok else None


def sides(out, matches, to, detector, arena, later=LATER, say=print):
    """Crops for the side model, cut `later` frames after the deploy clock's second look, when the clock is gone and
    the troop walks (a crop over the clock gives the side away: theirs is red, ours blue): ours from our labelled
    frames in `out` (the unit then nearest our card's feet), theirs from their red clocks in the recordings under
    `matches` (their_clocks). -> counts; `say` names each recording it cannot read. `to` must be fresh."""
    out, to = Path(out), Path(to)
    if any(to.glob("*/*/*")):
        raise FileExistsError(f"{to} already holds crops: cut into a fresh folder")
    got, caps = Counter(), {}

    def capture(match):
        if match not in caps:
            caps[match] = cv2.VideoCapture(str(Path(matches) / f"{match}.mp4"))
        return caps[match]

    def cut(v, spot, path):
        b = _walker(v, detector, spot) if v is not None else None
        crop = side_crop(v, b[:4]) if b else None
        if crop is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), crop)
        return crop is not None

    try:
        for f in sorted(out.glob("labels/*/*.txt")):
            match, frame = f.stem.rsplit("_", 1)
            c, cx, cy, w, h = f.read_text().splitlines()[0].split()
            feet = (float(cx), float(cy) + float(h) / 2)
            got["ours"] += cut(_view_at(capture(match), int(frame) + later, arena), feet,
                               to / f.parent.name / "ours" / f"{f.stem}.jpg")
        for log in sorted(Path(matches).glob("bot_*.jsonl")):
            cap = capture(log.stem)
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1:
                say(f"{log.stem}: no recording to read, skipped")
                continue
            for k, (frame, spot) in enumerate(their_clocks(cap, detector, arena)):
                got["theirs"] += cut(_view_at(cap, frame + later, arena), spot,
                                     to / split_of(log.stem) / "theirs" / f"{log.stem}_{frame + later}_{k}.jpg")
    finally:
        for cap in caps.values():
            cap.release()
    return {k: int(n) for k, n in got.items()}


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
    ap.add_argument("--weights", default="models/units/best.pt",
                    help="the detector whose boxes become labels: the dataset model, which the fine-tune starts from")
    ap.add_argument("--walk", action="store_true",
                    help="label each troop at the first look after its clock went (walking), not over its clock")
    ap.add_argument("--reach", action="store_true",
                    help="with --walk: our troop is the detector's nearest unit box within walking reach of its clock, "
                         "renamed to the card played; none, no frame (TV Royale, where the clock moment is a spawn glow)")
    ap.add_argument("--all-cards", action="store_true",
                    help="label every troop or building card the detector has a class for (TV Royale replays)")
    ap.add_argument("--sides", action="store_true",
                    help="no build: cut the side model's crops from the build in --out to <out>/../sides_bs")
    args = ap.parse_args()
    cfg = load_settings(args.settings)
    detector, arena = UnitDetector(args.weights, cfg["models"]["unit_min_conf"]), ArenaCalibration(cfg["arena"])
    if args.sides:
        print("side crops:", sides(args.out, args.matches, Path(args.out).parent / "sides_bs", detector, arena))
        return
    names = yaml.safe_load((ORIGINAL / "data.yaml").read_text(encoding="utf-8"))["names"]
    classes = {**card_classes(names, load_cards()), **CLASS} if args.all_cards else None
    sizes = {**median_boxes(ORIGINAL / "labels/train", names), **SPAWN} if args.all_cards else SPAWN
    got = build(args.matches, args.out, detector, arena, walk=args.walk, classes=classes, sizes=sizes,
                reach=REACH if args.reach else None)
    print(f"train {got['train']} frames, val {got['val']} frames, skipped {len(got['skipped'])} match(es) "
          f"-> {args.out}")
    print(f"our cards boxed: {dict(got['cards'])}; multi-unit plays left unboxed: {dict(got['unboxed'])}")
    img = sheet(args.out)
    if img is not None:
        cv2.imwrite(str(Path(args.out) / "sheet.png"), img)
        print(f"-> {Path(args.out) / 'sheet.png'}: check by eye that the boxes sit on the troops with the right names")


if __name__ == "__main__":
    main()
