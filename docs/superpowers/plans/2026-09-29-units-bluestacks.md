# Unit Detector on BlueStacks (plan part 1, Task 4b) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The unit detector finds and names our own troops on BlueStacks, fine-tuned on labels the bot's own play logs give for free, measured on matches it didn't train on.

**Architecture:** Every play the bot makes is logged (`data/bot_matches/bot_<time>.jsonl`: frame, card, tile). 1.2-2.0 s after the tap the card's troop stands on that tile, so each logged troop play labels a frame: the detector's box nearest the tile gets the card's class, or, when the detector misses it, a box of the dataset's median size for that class standing on the tile; the detector's other confident boxes are kept as labels with their own class so it forgets nothing. Frames are the live view crop (`bot.units.view`, 568x896), so training and live see the same picture. The fine-tune starts from `models/units/best.pt` with the original dataset mixed in, goes to `models/units/bluestacks.pt`, and only the BlueStacks settings use it (the YouTube layouts keep the dataset model for the lessons). A check tool scores any weights on the held-out matches; the switch happens when it passes.

**Tech Stack:** Python 3.12 (.venv), ultralytics 8.4 (YOLO11s), supervision, OpenCV, NumPy. No new packages.

**Spec:** `docs/superpowers/specs/2026-09-28-clash-bot-design.md` ("What they saw": troop recognition; "Known gap": the live state lacks good units on BlueStacks). Part 1's open item: `docs/superpowers/plans/2026-09-28-m2-lessons.md`, Task 4b.

**Numbers this plan was written from (2026-09-29, 20 logged matches, 1,177 troop-play frames at 0.8 and 1.5 s):** the dataset model finds a unit within 2 tiles of the tapped tile on 32% of them; of those it reads 65% as ours and names 29% right (Knight seen as Ice Golem or Musketeer, Minions as Ice Golem, Archers as Musketeer; the Musketeer is right 79 times of 88). Why: wty-yy's dataset has 167 Knight boxes, 203 Archers, 239 Minions, 101 Giant, 47 Mini P.E.K.K.A, against 2,582 Musketeer and 3,633 Skeleton. The 50 matches played by tonight give ~1,200 logged troop plays of exactly those cards.

## Global Constraints

- Plain-script tests, no pytest: `python -m recording.test_bluestacks_units`, `python -m recording.test_units_check`.
- No new packages. Smart App Control blocks compiled wheels it doesn't know; torch, ultralytics, supervision, numpy and OpenCV load.
- Never delete or overwrite footage (`data/bot_matches`, `data/matches`, `data/youtube`). `data/bot_matches` is read, never written, by this plan.
- Models go to `models/units/` (git-ignored). `models/units/best.pt` (the dataset model) is never overwritten: the fine-tune writes `models/units/bluestacks.pt`.
- Tiles are `(x, y)` on 18 columns x 32 rows, y from the opponent's king (0) to ours (31); a tile marks a troop's feet.
- The GPU is shared with the live bot's eyes: never train while a match runs (the ranking run of 2026-09-29 ends ~21:45).
- Lines up to 120 characters; no AI attribution in commits; after each commit check for `[graphify hook] launching background rebuild`.

## Review Focus

- A play log whose recording is still being written (`moov atom not found`) or missing: the match is skipped with a message, nothing crashes (test in Task 1).
- A play at the arena's edge: the default box is clipped inside the image, never a negative or > 1 coordinate (test in Task 1).
- A play whose card wasn't read (`null`) or is a spell (Arrows, Fireball): no label, no crash (test in Task 1).
- The same match never lands in both train and val: the split is by match name (test in Task 1).
- A match with no plays, or frames past the recording's end: no files, no crash (test in Task 1).

---

### Task 1: The labelled frames from the play logs

**Files:**
- Create: `recording/bluestacks_units.py`
- Test: `recording/test_bluestacks_units.py`

**Interfaces:**
- Consumes: `bot.units.view(f, arena) -> 568x896 BGR`, `bot.units.DATASET_VIEW`, `bot.units.DATASET_SIZE`; `src.vision.unit_detector.UnitDetector.detect(frame) -> sv.Detections` (`.xyxy` pixel boxes, `.class_id`, `.confidence`); `src.vision.ui_regions.ArenaCalibration(cfg["arena"]).to_frame(ax, ay)`; `bot.brain.COLS, ROWS, base, load_cards`; the dataset's `data/datasets/units/data.yaml` (`names`: id -> class).
- Produces:
  - `CLASS: dict` card name -> detector class for the starter deck's six troops; `SPAWN: dict` class -> (w, h) median box; `LAGS = (12, 16, 20)`; `NEAR`; `PSEUDO_CONF = 0.5`; `VAL_EVERY = 5`.
  - `split_of(match: str) -> "train" | "val"`
  - `tile_in_view(tile, arena) -> (x, y)` in 0-1 of the view.
  - `spawn_box(cls, at) -> (cx, cy, w, h) | None`
  - `label_frame(v, at, cls, detector, ids, spawn=True) -> list[(class_id, cx, cy, w, h)]`
  - `build(matches, out, detector, arena, say=print) -> {"train": n, "val": n, "skipped": [match, ...]}` and writes `<out>/images/<split>/<match>_<frame>.jpg`, `<out>/labels/<split>/<match>_<frame>.txt`, `<out>/data.yaml`.
  - `sheet(out, n=50, seed=0) -> image` of n random labelled frames, boxes and class names drawn.
  - CLI: `python -m recording.bluestacks_units [--matches data/bot_matches] [--out data/datasets/units_bs] [--weights <from settings>]`.

- [x] **Step 1: Write the failing tests** (`recording/test_bluestacks_units.py`)

```python
"""Checks for the BlueStacks labels from the play logs (recording/bluestacks_units.py).
Run: python -m recording.test_bluestacks_units"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml

from bot.units import DATASET_SIZE
from recording.bluestacks_units import (CLASS, LAGS, SPAWN, build, label_frame, sheet, spawn_box, split_of,
                                        tile_in_view)
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration

ARENA = ArenaCalibration(load_settings("src/config/settings_bluestacks.yaml")["arena"])
IDS = {"knight": 37, "archer": 35, "musketeer": 71, "skeleton": 15, "giant": 105}


class FakeDetector:
    """Boxes given as (cx, cy, w, h) in 0-1 of the view, with a class id and a confidence."""

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, v):
        W, H = DATASET_SIZE
        if not self.boxes:
            return sv.Detections.empty()
        xyxy = np.array([[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                         for cx, cy, w, h, _, _ in self.boxes], np.float32)
        return sv.Detections(xyxy=xyxy, class_id=np.array([b[4] for b in self.boxes]),
                             confidence=np.array([b[5] for b in self.boxes], np.float32))


def test_a_spawned_troop_gets_the_datasets_box_standing_on_its_tile():
    cx, cy, w, h = spawn_box("knight", (0.5, 0.5))
    assert (w, h) == SPAWN["knight"] and cx == 0.5
    assert abs((cy + h / 2) - 0.5) < 0.02  # its feet on the tile (the box bottom), the body above
    cx, cy, w, h = spawn_box("giant", (0.01, 0.995))  # the arena's corner: clipped inside the image
    assert cx - w / 2 >= 0 and cy + h / 2 <= 1 + 1e-9
    assert spawn_box("archer", (0.5, 0.5)) is None  # two archers: only the detector can box them


def test_the_tile_maps_into_the_view_where_the_live_detector_looks():
    x, y = tile_in_view((9, 16), ARENA)  # the middle of the river
    assert 0.45 < x < 0.55 and 0.45 < y < 0.58, (x, y)
    x, y = tile_in_view((0, 31), ARENA)  # our bottom-left corner
    assert x < 0.1 and y > 0.9, (x, y)


def test_the_nearest_detection_becomes_our_card_and_the_rest_keep_their_class_when_sure():
    at = (0.5, 0.5)
    det = FakeDetector([(0.51, 0.47, 0.07, 0.07, IDS["musketeer"], 0.3),  # our Knight, misnamed, unsure
                        (0.2, 0.2, 0.05, 0.04, IDS["skeleton"], 0.7),  # someone else, sure
                        (0.8, 0.8, 0.05, 0.04, IDS["skeleton"], 0.3)])  # unsure: left out
    labels = label_frame(np.zeros((896, 568, 3), np.uint8), at, "knight", det, IDS)
    assert sorted(l[0] for l in labels) == [IDS["skeleton"], IDS["knight"]], labels
    knight = next(l for l in labels if l[0] == IDS["knight"])
    assert abs(knight[1] - 0.51) < 1e-6 and abs(knight[3] - 0.07) < 1e-6  # the detector's box, relabelled
    labels = label_frame(np.zeros((896, 568, 3), np.uint8), at, "knight", FakeDetector([]), IDS)
    assert labels == [(IDS["knight"], *spawn_box("knight", at))]  # missed: the spawn box
    assert label_frame(np.zeros((896, 568, 3), np.uint8), at, "knight", FakeDetector([]), IDS, spawn=False) == []
    assert label_frame(np.zeros((896, 568, 3), np.uint8), at, "archer", FakeDetector([]), IDS) == []
    two = FakeDetector([(0.48, 0.47, 0.05, 0.04, IDS["skeleton"], 0.3), (0.53, 0.47, 0.05, 0.04, IDS["giant"], 0.3)])
    labels = label_frame(np.zeros((896, 568, 3), np.uint8), at, "archer", two, IDS)
    assert [l[0] for l in labels] == [IDS["archer"], IDS["archer"]]  # both archers, whatever the detector said


def test_matches_split_by_name_one_in_five_to_val():
    assert split_of("bot_20260929_194224") == split_of("bot_20260929_194224")
    sides = [split_of(f"bot_2026092{i % 10}_{i:06d}") for i in range(1000)]
    assert 120 < sides.count("val") < 280, sides.count("val")


def write_match(d, name, plays, frames=40):
    w = cv2.VideoWriter(str(Path(d) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (540, 960))
    for i in range(frames):
        w.write(np.full((960, 540, 3), 60 + i, np.uint8))
    w.release()
    (Path(d) / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plays), encoding="utf-8")


def test_build_writes_a_frame_per_lag_for_troop_plays_and_skips_what_it_cannot_use():
    with tempfile.TemporaryDirectory() as d:
        plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},
                 {"frame": 5, "t": 0.5, "slot": 1, "card": "Arrows", "tile": [13, 12], "elixir": 6.0},  # a spell
                 {"frame": 8, "t": 0.8, "slot": 2, "card": None, "tile": [3, 17], "elixir": 6.0},  # unread
                 {"frame": 30, "t": 3.0, "slot": 3, "card": "Giant", "tile": [14, 27], "elixir": 5.0}]  # past the end
        write_match(d, "bot_20260929_000001", plays)
        write_match(d, "bot_20260929_000002", [])  # no plays
        (Path(d) / "bot_20260929_000003.jsonl").write_text(json.dumps(plays[0]) + "\n")  # no recording
        out = Path(d) / "units_bs"
        got = build(d, out, FakeDetector([]), ARENA, say=lambda m: None)
        assert got["skipped"] == ["bot_20260929_000003"], got
        assert got["train"] + got["val"] == 1, got  # the Knight at lag 12 (the spawn box); lags 16 and 20 have no box
        split = "val" if got["val"] else "train"
        img, = (out / "images" / split).glob("*.jpg")
        assert img.stem == f"bot_20260929_000001_{2 + LAGS[0]}"
        line, = (out / "labels" / split / f"{img.stem}.txt").read_text().splitlines()
        cls, *box = line.split()
        assert int(cls) == IDS["knight"] and len(box) == 4 and all(0 <= float(b) <= 1 for b in box), line
        data = yaml.safe_load((out / "data.yaml").read_text())
        assert data["names"][37] == "knight" and len(data["train"]) == 3 and data["val"] == "images/val"
        assert cv2.imread(str(img)).shape[:2] == (896, 568)
        assert sheet(out, n=5).shape[2] == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
```

- [x] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: `ModuleNotFoundError: No module named 'recording.bluestacks_units'`

- [x] **Step 3: Implement** (`recording/bluestacks_units.py`)

```python
"""Labelled frames of our own troops from the bot's matches, for a fine-tune of the unit detector on BlueStacks.
Every play the bot makes is logged (data/bot_matches/bot_<time>.jsonl: frame, card, tile); 1.2-2.0 s after the tap
the card's troop stands on that tile. The detector's box nearest the tile gets the card's class (or, when the
detector missed it, a box of the dataset's median size standing on the tile); the detector's other confident boxes
keep their own class. Frames are the live view crop (bot.units.view), so training sees what the live eyes see.

    python -m recording.bluestacks_units                 # data/bot_matches -> data/datasets/units_bs (+ sheet.png)
    python -m recording.bluestacks_units --weights models/units/best.pt --out data/datasets/units_bs

Then the fine-tune (README step 5b) and the check: python -m recording.units_check.
"""
import argparse
import json
import random
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

from bot.brain import COLS, ROWS, base
from bot.units import DATASET_SIZE, DATASET_VIEW, view
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

ORIGINAL = Path("data/datasets/units")  # wty-yy's dataset in YOLO layout (src/training/units_dataset.py)
CLASS = {"Knight": "knight", "Archers": "archer", "Minions": "minion", "Musketeer": "musketeer", "Giant": "giant",
         "Mini P.E.K.K.A": "mini-pekka"}  # the starter deck's troops -> the detector's classes
# A card's box when the detector misses it: the dataset's median box (w, h in 0-1 of the 568x896 view). Archers and
# Minions spawn 2 and 3 units: they get boxes only from the detector.
SPAWN = {"knight": (0.121, 0.076), "musketeer": (0.071, 0.067), "giant": (0.184, 0.107), "mini-pekka": (0.085, 0.058)}
LAGS = (12, 16, 20)  # frames after the tap (10 fps): spawned (1 s) and not yet far; the spawn box only at the first
NEAR = (2 / COLS, 2.5 / ROWS)  # a detection this close to the tile (x, y: its centre sits above the feet) is our troop
PSEUDO_CONF = 0.5  # the detector's other boxes kept as labels, with its own class, from this confidence
VAL_EVERY = 5  # matches: one in five to val, by a hash of the match's name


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


def label_frame(v, at, cls, detector, ids, spawn=True):
    """Labels (class id, cx, cy, w, h) for the view image v with our card `cls` just played at `at`: the detections
    within NEAR of the tile as the card's class (else its spawn box, when `spawn`), the others at PSEUDO_CONF+ with
    the detector's own class."""
    d = detector.detect(v)
    W, H = DATASET_SIZE
    boxes = [((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H, int(c), float(p))
             for (x1, y1, x2, y2), c, p in zip(d.xyxy, d.class_id, d.confidence)]
    near = [b for b in boxes if abs(b[0] - at[0]) <= NEAR[0] and abs(b[1] - at[1]) <= NEAR[1]]
    labels = [(ids[cls], *b[:4]) for b in near]
    if not near and spawn and spawn_box(cls, at):
        labels = [(ids[cls], *spawn_box(cls, at))]
    labels += [(b[4], *b[:4]) for b in boxes if b not in near and b[5] >= PSEUDO_CONF]
    return labels


def build(matches, out, detector, arena, say=print):
    """Every play log under `matches` -> <out>/images|labels/<split>/<match>_<frame>, and <out>/data.yaml (the
    original dataset's train set listed once, ours twice). -> counts per split and the matches skipped."""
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
            for lag in LAGS:
                cap.set(cv2.CAP_PROP_POS_FRAMES, play["frame"] + lag)
                ok, f = cap.read()
                if not ok:
                    break
                v = view(cv2.resize(f, (540, 960)), arena)
                labels = label_frame(v, tile_in_view(play["tile"], arena), cls, detector, ids, spawn=lag == LAGS[0])
                if not labels:
                    continue
                stem = f"{match}_{play['frame'] + lag}"
                for sub in ("images", "labels"):
                    (out / sub / split).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), v)
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels))
                n += 1
        got[split] += n
        say(f"{match}: {n} frames -> {split}")
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": [str((ORIGINAL / "images/train").resolve()), "images/train", "images/train"],
        "val": "images/val", "names": names}, sort_keys=False), encoding="utf-8")
    return got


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
            cv2.putText(img, names[int(c)][:12], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                        cv2.LINE_AA)
        cells.append(cv2.resize(img, (284, 448)))
    cells += [np.zeros_like(cells[0])] * (-len(cells) % cols) if cells else []
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]) if cells else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/bot_matches")
    ap.add_argument("--out", default="data/datasets/units_bs")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--weights", default=None, help="the detector whose boxes become labels (default: the settings')")
    args = ap.parse_args()
    cfg = load_settings(args.settings)
    detector = UnitDetector(args.weights or cfg["models"]["units"], cfg["models"]["unit_min_conf"])
    got = build(args.matches, args.out, detector, ArenaCalibration(cfg["arena"]))
    print(f"train {got['train']} frames, val {got['val']} frames, skipped {len(got['skipped'])} match(es) -> {args.out}")
    img = sheet(args.out)
    if img is not None:
        cv2.imwrite(str(Path(args.out) / "sheet.png"), img)
        print(f"-> {Path(args.out) / 'sheet.png'}: check by eye that the boxes sit on the troops with the right names")


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run the tests: all pass**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: five `ok  test_...` lines.

- [x] **Step 5: Build the real set and check the sheet by eye** (after the ranking run has ended: the detector shares the GPU with the live eyes)

```bash
.venv/Scripts/python.exe -u -m recording.bluestacks_units > data/datasets/units_bs.log 2>&1
```
Follow: `Get-Content data\datasets\units_bs.log -Wait -Tail 5`. Expected: one line per match, then `train N frames, val M frames`; ~3,000 frames from 50 matches. Open `data/datasets/units_bs/sheet.png`: the box under each play's name should sit on a troop of that name. Record the counts and the count of wrong boxes out of 50 here and in the handoff. More than 10 of 50 wrong: fix `NEAR` or `SPAWN` before training.
  Done 2026-09-29 (see the ledger's Task 1 rulings: the plan's nearest-box rule labelled the deploy clock and
  bystanders, 16 of 40 wrong; replaced by the clock-anchored spawn frame): **943 frames (705 train, 242 val) from
  50 matches, 7 of 40 boxes wrong by eye**. Labels of ours: Musketeer 469, Giant 323, Knight 291, Mini P.E.K.K.A 109,
  Minions 48, Archers 27 (multi-unit cards get a box only when the detector sees them).
  Redone 2026-09-30 after the branch review (ledger: the Final rulings): the label is the second look in a row with
  the clock (the troop stands still over it; the first clock-free frame had it a tile away), a unit is ours by its
  feet, a multi-unit card needs two boxes at the spot, a play's window ends before a neighbour's clock could show:
  **576 frames (431 train, 145 val), 0 of 50 crops wrong by eye** (our box: the detector's 325, guessed 251);
  Knight 207, Musketeer 152, Mini P.E.K.K.A 109, Giant 105, Minions 3; Archers (202 plays) and Minions (188) are
  left unboxed, the dataset model does not see them at the spot. The first two builds stay as `units_bs_v1`, `_v2`.

- [x] **Step 6: Commit**

```bash
git add recording/bluestacks_units.py recording/test_bluestacks_units.py
git commit -m "bluestacks_units: labelled frames of our own troops from the play logs, for the detector's fine-tune"
```

---

### Task 2: The fine-tune

**Files:**
- Modify: `src/training/train_units.py:19-33` (an `--lr0` option passed to `model.train`)

**Interfaces:**
- Consumes: `data/datasets/units_bs/data.yaml` from Task 1.
- Produces: `models/units/bluestacks.pt`; `runs/units_bs/train/` (curves, confusion matrix).

- [x] **Step 1: Add `--lr0`** (no test: a pass-through of one option to ultralytics)

In `main()`, after the `--export` argument:

```python
    ap.add_argument("--lr0", type=float, default=None, help="first learning rate; 0.002 to fine-tune given weights")
```

and the `model.train(...)` call gains, after `plots=True`:

```python
                **({"lr0": args.lr0} if args.lr0 else {})
```

- [x] **Step 2: Train** (only once no match is running; background, log in the repo)

```bash
.venv/Scripts/python.exe -u -m src.training.train_units --model models/units/best.pt --data data/datasets/units_bs/data.yaml --epochs 15 --lr0 0.002 --project runs/units_bs --out models/units/bluestacks.pt --export "" > runs/units_bs/train.log 2>&1
```
Follow: `Get-Content runs\units_bs\train.log -Wait -Tail 5`. Expected: 15 epochs (~4 min each on the RTX 5070 Ti at 960 px with ~8,500 images), `val mAP50` on `units_bs/val` printed at the end; `models/units/bluestacks.pt` written. `models/units/best.pt` untouched.

  Rerun 2026-09-30 on the rebuilt set with the working `--lr0` (SGD 0.002, 15 epochs, 38 min, `runs/units_bs/train`):
  its own val mAP50 peaks at epoch 7 (0.772), the last epoch 0.729; kept as `models/units/bluestacks_sgd.pt` (last)
  and `bluestacks_e7.pt`; not shipped, see Task 3. The first run's folder is `runs/units_bs_v1`.

- [x] **Step 3: The dataset model's own val, for the regression** (the fine-tune must not forget the other 195 classes)

```bash
.venv/Scripts/python.exe -c "from ultralytics import YOLO; print('original val mAP50', round(YOLO('models/units/bluestacks.pt').val(data='data/datasets/units/data.yaml', imgsz=896, batch=8, workers=0, verbose=False, plots=False, project='runs/units_bs', name='original_val', exist_ok=True).box.map50, 3))"
```
Expected: >= 0.90 (the dataset model: 0.953). Below 0.90: rerun Task 2 Step 2 with `--lr0 0.001 --epochs 10`.

- [x] **Step 4: Commit**

```bash
git add src/training/train_units.py
git commit -m "train_units: --lr0, to fine-tune given weights"
```

---

### Task 3: The check on held-out matches

**Files:**
- Create: `recording/units_check.py`
- Test: `recording/test_units_check.py`

**Interfaces:**
- Consumes: `recording.bluestacks_units.split_of, CLASS, LAGS`; `bot.units.UnitEyes(detector, sides, cards).units(f, arena) -> [Unit(name, x, y, ours, air, tank)]`; `bot.units.SIDES_MIN_CONF`; `src.vision.card_detector.CardDetector`.
- Produces: `check(matches, units, arena, lags=LAGS[:2]) -> {"n": int, "found": float, "ours": float, "name": float, "both": float}` over the val matches' troop plays; `passes(m) -> bool` (found >= 0.70 and name >= 0.70). CLI: `python -m recording.units_check [--weights W ...]` prints one line per weights and PASS / FAIL; the settings' weights by default.

- [x] **Step 1: Write the failing test** (`recording/test_units_check.py`)

```python
"""Checks for the detector check on the bot's matches (recording/units_check.py). Run: python -m recording.test_units_check"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from bot.units import Unit
from recording.bluestacks_units import split_of
from recording.units_check import check, passes
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration

ARENA = ArenaCalibration(load_settings("src/config/settings_bluestacks.yaml")["arena"])
VAL = next(f"bot_20260929_{i:06d}" for i in range(100) if split_of(f"bot_20260929_{i:06d}") == "val")
TRAIN = next(f"bot_20260929_{i:06d}" for i in range(100) if split_of(f"bot_20260929_{i:06d}") == "train")


class FakeUnits:
    """Answers every frame with the same units."""

    def __init__(self, units):
        self.answer = units

    def units(self, f, arena):
        return self.answer


def write_match(d, name, plays, frames=40):
    w = cv2.VideoWriter(str(Path(d) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (540, 960))
    for i in range(frames):
        w.write(np.full((960, 540, 3), 60 + i, np.uint8))
    w.release()
    (Path(d) / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plays), encoding="utf-8")


def test_the_check_scores_found_side_and_name_at_the_tile_on_val_matches_only():
    plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},
             {"frame": 6, "t": 0.6, "slot": 1, "card": "Arrows", "tile": [13, 12], "elixir": 6.0}]
    with tempfile.TemporaryDirectory() as d:
        write_match(d, VAL, plays)
        write_match(d, TRAIN, plays)  # a train match: not scored
        right = FakeUnits([Unit("Knight", 3, 18, True, False, False)])  # a tile below the feet: within reach
        m = check(d, right, ARENA)
        assert m == {"n": 2, "found": 1.0, "ours": 1.0, "name": 1.0, "both": 1.0}, m  # 2 lags x 1 val troop play
        wrong = FakeUnits([Unit("Ice Golem", 3, 18, False, False, False), Unit("Knight", 14, 27, True, False, False)])
        m = check(d, wrong, ARENA)
        assert m["found"] == 1.0 and m["ours"] == 0.0 and m["name"] == 0.0, m  # the far Knight doesn't count
        assert check(d, FakeUnits([]), ARENA)["found"] == 0.0
    assert passes({"found": 0.7, "name": 0.7}) and not passes({"found": 0.9, "name": 0.5})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
```

- [x] **Step 2: Run it to see it fail**

Run: `.venv/Scripts/python.exe -m recording.test_units_check`
Expected: `ModuleNotFoundError: No module named 'recording.units_check'`

- [x] **Step 3: Implement** (`recording/units_check.py`)

```python
"""How a unit detector reads our own troops on BlueStacks: at each logged troop play of the matches held out from
the fine-tune (recording.bluestacks_units.split_of), 1.2 and 1.6 s after the tap, is there a unit within 2 tiles
of the tile, read as ours, with the card's name?

    python -m recording.units_check                                                 # the settings' weights
    python -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt

The dataset model (2026-09-29, 20 matches, all splits): found 0.32, ours 0.65, name 0.29, both 0.24.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from bot.brain import base, load_cards
from bot.units import SIDES_MIN_CONF, UnitEyes
from recording.bluestacks_units import CLASS, LAGS, split_of
from src.config import load_settings
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

FOUND_FROM, NAME_FROM = 0.70, 0.70  # the gate: a unit at the tile this often, named right this often when found


def check(matches, units, arena, lags=LAGS[:2]):
    """-> rates over the val matches' troop plays at each lag: found (a unit within 2 tiles of the tile), and of
    those: ours, name (the card's), both."""
    n = Counter()
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        if split_of(log.stem) != "val":
            continue
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        for line in log.read_text(encoding="utf-8").splitlines():
            play = json.loads(line)
            card = base(play["card"] or "")
            if card not in CLASS:
                continue
            for lag in lags:
                cap.set(cv2.CAP_PROP_POS_FRAMES, play["frame"] + lag)
                ok, f = cap.read()
                if not ok:
                    break
                tx, ty = play["tile"]
                near = [u for u in units.units(cv2.resize(f, (540, 960)), arena)
                        if abs(u.x - tx) <= 2 and abs(u.y - ty) <= 2.5]
                n["n"] += 1
                if near:
                    u = min(near, key=lambda u: abs(u.x - tx) + abs(u.y - ty))
                    n["found"] += 1
                    n["ours"] += u.ours
                    n["name"] += u.name == card
                    n["both"] += u.ours and u.name == card
    f = max(1, n["found"])
    return {"n": n["n"], "found": n["found"] / max(1, n["n"]), "ours": n["ours"] / f, "name": n["name"] / f,
            "both": n["both"] / f}


def passes(m):
    return m["found"] >= FOUND_FROM and m["name"] >= NAME_FROM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/bot_matches")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--weights", nargs="*", default=None)
    args = ap.parse_args()
    cfg, cards = load_settings(args.settings), load_cards()
    arena, sides = ArenaCalibration(cfg["arena"]), CardDetector(cfg["models"]["sides"], SIDES_MIN_CONF)
    for w in args.weights or [cfg["models"]["units"]]:
        m = check(args.matches, UnitEyes(UnitDetector(w, cfg["models"]["unit_min_conf"]), sides, cards), arena)
        print(f"{w}: {m['n']} play frames; found {m['found']:.2f}, of those ours {m['ours']:.2f}, name {m['name']:.2f}, "
              f"both {m['both']:.2f} -> {'PASS' if passes(m) else 'FAIL'} (found >= {FOUND_FROM}, name >= {NAME_FROM})")


if __name__ == "__main__":
    main()
```

- [x] **Step 4: Run the tests: all pass**

Run: `.venv/Scripts/python.exe -m recording.test_units_check`
Expected: `ok  test_the_check_scores_found_side_and_name_at_the_tile_on_val_matches_only`

- [x] **Step 5: Score both models on the held-out matches**

```bash
.venv/Scripts/python.exe -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt > runs/units_bs/check.log 2>&1
```
Expected: two lines; the fine-tuned one PASS. FAIL on `found`: more frames (the next matches) or a lower `unit_min_conf` in the settings (0.25) checked the same way; FAIL on `name` with `found` fine: the labels (Task 1's sheet) or more epochs. Record both lines here and in the handoff.
  Done 2026-09-29 (`runs/units_bs/check.log`; the check counts landed plays only, see the ledger: 61% of the
  logged plays landed, 482 play frames): dataset model found 0.57, ours 0.56, name 0.48, both 0.40; **fine-tuned
  (the last epoch, not the trainer's pick) found 0.60, ours 0.68, name 0.62, both 0.53**: FAIL on the 0.70 gates,
  better on every count; original val mAP50 0.945 (dataset model 0.953). A 0.25 cut raised found to 0.41 (over
  all plays) for every model alike and lowered name: not taken. Next round: more logged matches (Archers 27 and
  Minions 48 labels), and the gate.
  Redone 2026-09-30 with one reference detector finding the clocks (the same 484 frames for every weights, 63% of
  the plays landed): the SGD retrain's last epoch found 0.46 / ours 0.63 / name 0.56 / both 0.50, its epoch 7
  0.54 / 0.64 / 0.56 / 0.50, **the first fine-tune 0.60 / 0.68 / 0.62 / 0.53**, the dataset model 0.57 / 0.56 /
  0.48 / 0.40; at their deploys 0.91-0.92 read as theirs for every detector (the dataset side model). The fixed
  labels did not beat the first fine-tune: two suspects, the learning rate (40x the accidental one) and the
  training moment (a troop over its clock; the check and the live eyes see it walking). See the handoff.
  Then run B (the rebuilt set, the first fine-tune's own AdamW at 0.00005): 0.50 / 0.60 / 0.56 / 0.48, so not the
  learning rate; and the size test (the first build's labels cut to 431 train frames): 0.58 / 0.67 / 0.62 / 0.53,
  so not the size. The rebuilt labels themselves lose; the likeliest part is their moment (the troop over its
  clock). `runs/units_bs_auto_check.log`, `runs/units_bs_small_check.log`. The walk round (`--walk`, the first look
  after the clock went, the rules unchanged; `runs/units_bs_walk/check.log`): 0.61 / 0.64 / 0.65 / 0.53, a tie with
  the first fine-tune; `bluestacks.pt` stays, `bluestacks_walk.pt` beside it.

- [x] **Step 6: Commit**

```bash
git add recording/units_check.py recording/test_units_check.py
git commit -m "units_check: how a detector reads our own troops at the bot's logged plays, on held-out matches"
```

---

### Task 4: The live eyes use it

**Files:**
- Modify: `src/config/settings_bluestacks.yaml` (`models.units`)
- Modify: `README.md` (step 5: the fine-tune commands)
- Modify: `docs/superpowers/plans/2026-09-28-m2-lessons.md` (Task 4b's open item), `docs/HANDOFF.md`

- [x] **Step 1: Point the BlueStacks settings at the fine-tuned model** (only after Task 3's PASS)

In `src/config/settings_bluestacks.yaml`, `models.units: models/units/best.pt` becomes `models/units/bluestacks.pt`. The YouTube layouts (`settings_ryley.yaml` and the others) keep `best.pt`: the lessons come from YouTube footage.
  2026-09-30: `bluestacks.pt` stays the first fine-tune (restored from `bluestacks_v1.pt` after the retrain on the
  fixed labels scored lower on the fair check, Task 3).

- [x] **Step 2: README step 5, after the three training commands**

```markdown
   On BlueStacks the dataset model misnames most troops (Knight as Ice Golem, Minions as Ice Golem). The bot's own
   matches label them: every play it makes is logged with its tile, and the troop stands there a second later.
   ```bash
   .venv/Scripts/python.exe -m recording.bluestacks_units                  # play logs -> data/datasets/units_bs (+ sheet.png to check by eye)
   .venv/Scripts/python.exe -m src.training.train_units --model models/units/best.pt --data data/datasets/units_bs/data.yaml --epochs 15 --lr0 0.002 --project runs/units_bs --out models/units/bluestacks.pt --export ""
   .venv/Scripts/python.exe -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt   # on held-out matches: found / ours / name
   ```
   `settings_bluestacks.yaml` points at `bluestacks.pt`; the YouTube layouts keep the dataset model.
```

- [x] **Step 3: Tick Task 4b in part 1's plan and note it in the handoff**, with Task 3's two lines. Then the user checks a live battle in `--watch` (dots on our troops with their names) and plays a few matches: `hybrid-giant-v2` and `giant-v2` both use the units (the counter-push and the threats' air/tank).

- [x] **Step 4: Commit**

```bash
git add src/config/settings_bluestacks.yaml README.md docs
git commit -m "eyes: the BlueStacks settings use the fine-tuned unit detector (held-out matches: found <x>, name <y>)"
```

---

### Task 5 (only if Task 3 leaves `ours` under 0.85): the side model on BlueStacks

The side model (ours / theirs, 48 px crops, `models/sides/best.pt`) was trained on the dataset too. Task 3's `ours` rate says whether it reads our troops as ours on BlueStacks; the dataset model reads 65%.

**Files:**
- Modify: `recording/bluestacks_units.py` (a `sides(out, matches, ...)` step next to `build`)
- Test: `recording/test_bluestacks_units.py`

**Interfaces:**
- Produces: `data/datasets/sides_bs/{train,val}/{ours,theirs}/*.jpg` (48 px crops); `models/sides/bluestacks.pt`.

- [x] **Step 1: Write the failing test** (append to `recording/test_bluestacks_units.py`)

```python
def test_side_crops_come_from_our_labelled_boxes_and_from_boxes_on_their_half():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "units_bs"
        for sub in ("images/train", "labels/train"):
            (out / sub).mkdir(parents=True)
        cv2.imwrite(str(out / "images/train/m_12.jpg"), np.full((896, 568, 3), 90, np.uint8))
        (out / "labels/train/m_12.txt").write_text(f"{IDS['knight']} 0.5 0.8 0.1 0.08\n{IDS['skeleton']} 0.3 0.2 0.05 0.04\n"
                                                    f"{IDS['skeleton']} 0.6 0.7 0.05 0.04\n")
        (out / "data.yaml").write_text(yaml.safe_dump({"names": {37: "knight", 15: "skeleton"}}))
        got = sides(out, Path(d) / "sides_bs", ours={"knight"})
        assert got == {"ours": 1, "theirs": 1}, got  # our Knight; the skeleton on their half; not the one on ours
        assert cv2.imread(str(next((Path(d) / "sides_bs/train/ours").glob("*.jpg")))).shape[:2] == (48, 48)
```

- [x] **Step 2: Run it to see it fail**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: `ImportError: cannot import name 'sides'` (add `sides` to the test's import line first)

- [x] **Step 3: Implement** (in `recording/bluestacks_units.py`, after `build`)

```python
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
```

with `from collections import Counter` added to the imports, and in `main()` after the sheet:

```python
    print("sides:", sides(args.out, Path(args.out).parent / "sides_bs"))
```

- [x] **Step 4: Run the tests: all pass**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: six `ok` lines.

- [x] **Step 5: Fine-tune the side model and check** (no match running)

```bash
.venv/Scripts/python.exe -u -m src.training.train_cards --data data/datasets/sides_bs --model models/sides/best.pt --imgsz 48 --epochs 10 --project runs/sides_bs --out models/sides/bluestacks.pt --export "" > runs/sides_bs/train.log 2>&1
```
Follow: `Get-Content runs\sides_bs\train.log -Wait -Tail 5`. Then `models.sides: models/sides/bluestacks.pt` in `settings_bluestacks.yaml` and Task 3's check again (`--weights models/units/bluestacks.pt`): `ours` should pass 0.85. Record the line.
  Done 2026-09-29 (`runs/sides_bs/train.log`, `runs/sides_bs/check.log`): crops ours 1,267 / theirs 5,591; the side
  model's val top-1 0.986 (dataset model 0.983 on its own crops); the check with it, same 482 play frames:
  **found 0.60, ours 0.87 (was 0.68), name 0.62, both 0.62 (was 0.53)**: `ours` passes 0.85; the settings keep
  `models/sides/bluestacks.pt`.
  Reverted 2026-09-30 after the branch review: the check scores `ours` only at our own plays (a side model that
  says ours to everything scores 1.0), the crops called any Knight or Musketeer ours (669 of 1,267 were
  pseudo-labels, 175 on their half) and their-half HUD boxes theirs (5,289 of 5,591), and they were fixed 48 px
  windows, not the box crops the live eyes cut. `sides()` is removed; the settings keep `models/sides/best.pt`.
  Next round: label their troops from their own deploy clocks (the same trick mirrored), add a `theirs` rate to
  the check, then judge a side model.

- [x] **Step 6: Commit**

```bash
git add recording/bluestacks_units.py recording/test_bluestacks_units.py src/config/settings_bluestacks.yaml docs
git commit -m "bluestacks_units: side-model crops from the labelled frames; the BlueStacks settings use the fine-tuned side model"
```

---

## Out of scope, noted

- Live threats from the detector instead of the level-badge finder (`units.threats`): a separate decision once
  Task 3's numbers are in; the enemy side gets no new labels from this plan beyond the pseudo-labels.
- Other decks' cards: `CLASS` covers the starter deck; a Log Bait run needs its eight added.
- Re-running the lessons with the fine-tuned model: no; the lessons are YouTube footage, the dataset model fits it.
