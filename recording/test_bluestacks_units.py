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
from recording.bluestacks_units import (CLOCK_FROM, CLOCK_TO, SPAWN, STEP, build, label_spawn, sheet, spawn_box,
                                        spawn_frame, split_of, tile_in_view)
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration

ARENA = ArenaCalibration(load_settings("src/config/settings_bluestacks.yaml")["arena"])
NAMES = {37: "knight", 35: "archer", 71: "musketeer", 15: "skeleton", 105: "giant", 2: "clock", 9: "text"}
IDS = {n: i for i, n in NAMES.items()}


def det(boxes):
    """(cx, cy, w, h, class name, confidence) in 0-1 of the view -> what the detector returns."""
    W, H = DATASET_SIZE
    if not boxes:
        return sv.Detections.empty()
    xyxy = np.array([[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                     for cx, cy, w, h, _, _ in boxes], np.float32)
    return sv.Detections(xyxy=xyxy, class_id=np.array([IDS[b[4]] for b in boxes]),
                         confidence=np.array([b[5] for b in boxes], np.float32))


class FakeDetector:
    """Answers call by call (spawn_frame looks at the lags in order): `per_call` box lists, then `always`."""

    def __init__(self, per_call=(), always=()):
        self.per_call, self.always, self.names, self.calls = list(per_call), list(always), NAMES, 0

    def detect(self, v):
        self.calls += 1
        return det(self.per_call[self.calls - 1] if self.calls <= len(self.per_call) else self.always)


def write_match(d, name, plays, frames=60):
    w = cv2.VideoWriter(str(Path(d) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (540, 960))
    for i in range(frames):
        w.write(np.full((960, 540, 3), 60 + i, np.uint8))
    w.release()
    (Path(d) / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plays), encoding="utf-8")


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


def test_our_card_is_the_unit_that_appeared_at_the_tile_not_one_that_was_already_there():
    at = (0.5, 0.5)
    there = (0.56, 0.49, 0.05, 0.04, "skeleton", 0.7)  # standing a tile from the spot before the spawn
    clock = (0.5, 0.5, 0.05, 0.05, "clock", 0.9)
    new = (0.51, 0.48, 0.07, 0.07, "musketeer", 0.3)  # our Knight, misnamed, unsure
    labels = label_spawn(at, "knight", [there, clock], [there, new, (0.2, 0.2, 0.05, 0.04, "text", 0.8)], IDS)
    assert sorted(labels) == sorted([(IDS["knight"], *new[:4]), (IDS["skeleton"], *there[:4]),
                                     (IDS["text"], 0.2, 0.2, 0.05, 0.04)]), labels
    assert label_spawn(at, "knight", [clock], [clock], IDS) == [(IDS["knight"], *spawn_box("knight", at)),
                                                                (IDS["clock"], *clock[:4])]  # missed: the spawn box
    assert label_spawn(at, "archer", [], [], IDS) == []  # two archers the detector missed: nothing to box
    two = [(0.48, 0.48, 0.05, 0.04, "skeleton", 0.3), (0.52, 0.48, 0.05, 0.04, "giant", 0.3)]
    assert [l[0] for l in label_spawn(at, "archer", [], two, IDS)] == [IDS["archer"]] * 2  # whatever it called them
    three = [(0.48, 0.48, 0.05, 0.04, "skeleton", 0.6), (0.52, 0.48, 0.05, 0.04, "giant", 0.6),
             (0.5, 0.45, 0.05, 0.04, "skeleton", 0.6)]
    assert len(label_spawn(at, "knight", [], three, IDS)) == 3  # one Knight; the other two, sure, keep their class
    assert sum(l[0] == IDS["knight"] for l in label_spawn(at, "knight", [], three, IDS)) == 1
    far = [(0.56, 0.48, 0.05, 0.04, "skeleton", 0.3)]  # a tile away: not what we just played
    assert label_spawn(at, "knight", [], far, IDS) == [(IDS["knight"], *spawn_box("knight", at))]


def test_the_spawn_frame_is_the_first_without_the_deploy_clock_after_one_was_seen():
    at = (0.5, 0.5)
    clock = (0.5, 0.5, 0.05, 0.05, "clock", 0.9)
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [])
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        looks = len(range(CLOCK_FROM, 31, STEP))  # the clock at the tile from +1.5 s to +3.0 s: 6 looks
        clock = (0.51, 0.49, 0.05, 0.05, "clock", 0.9)  # a little off the tile: the exact deploy point
        lag, before, after, spot = spawn_frame(cap, 2, at, FakeDetector([[clock]] * looks))
        assert lag == 33 and before == [clock] and after == [] and spot == (0.51, 0.49), (lag, before, after, spot)
        assert spawn_frame(cap, 2, at, FakeDetector()) is None  # no clock ever: the tap didn't land, or a miss
        every = len(range(CLOCK_FROM, CLOCK_TO + 1, STEP))
        assert spawn_frame(cap, 2, at, FakeDetector([[clock]] * every)) is None  # never left: no spawn to label
        assert spawn_frame(cap, 50, at, FakeDetector()) is None  # past the recording's end
        cap.release()  # Windows won't delete the temp video while it is open


def test_matches_split_by_name_one_in_five_to_val():
    assert split_of("bot_20260929_194224") == split_of("bot_20260929_194224")
    sides = [split_of(f"bot_2026092{i % 10}_{i:06d}") for i in range(1000)]
    assert 120 < sides.count("val") < 280, sides.count("val")


def test_build_writes_the_spawn_frame_of_each_troop_play_and_skips_what_it_cannot_use():
    with tempfile.TemporaryDirectory() as d:
        plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},
                 {"frame": 5, "t": 0.5, "slot": 1, "card": "Arrows", "tile": [13, 12], "elixir": 6.0},  # a spell
                 {"frame": 8, "t": 0.8, "slot": 2, "card": None, "tile": [3, 17], "elixir": 6.0},  # unread
                 {"frame": 50, "t": 5.0, "slot": 3, "card": "Giant", "tile": [14, 27], "elixir": 5.0}]  # past the end
        write_match(d, "bot_20260929_000001", plays)
        write_match(d, "bot_20260929_000002", [])  # no plays
        (Path(d) / "bot_20260929_000003.jsonl").write_text(json.dumps(plays[0]) + "\n")  # no recording
        out = Path(d) / "units_bs"
        at = tile_in_view((3, 17), ARENA)
        clock = (*at, 0.05, 0.05, "clock", 0.9)
        got = build(d, out, FakeDetector([[clock]] * 6), ARENA, say=lambda m: None)  # the Knight's clock, 6 looks
        assert got["skipped"] == ["bot_20260929_000003"], got
        assert got["train"] + got["val"] == 1, got  # the Knight at its spawn frame; the Giant is past the end
        split = "val" if got["val"] else "train"
        img, = (out / "images" / split).glob("*.jpg")
        assert img.stem == "bot_20260929_000001_35"  # logged at 2, the clock gone at +33
        line, = (out / "labels" / split / f"{img.stem}.txt").read_text().splitlines()
        cls, *box = line.split()
        assert int(cls) == 37 and len(box) == 4 and all(0 <= float(b) <= 1 for b in box), line
        data = yaml.safe_load((out / "data.yaml").read_text())
        assert data["names"][37] == "knight" and len(data["train"]) == 3 and data["val"] == "images/val"
        assert cv2.imread(str(img)).shape[:2] == (896, 568)
        assert sheet(out, n=5).shape[2] == 3


def test_side_crops_come_from_our_labelled_boxes_and_from_boxes_on_their_half():
    from recording.bluestacks_units import sides
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "units_bs"
        for sub in ("images/train", "labels/train"):
            (out / sub).mkdir(parents=True)
        cv2.imwrite(str(out / "images/train/m_12.jpg"), np.full((896, 568, 3), 90, np.uint8))
        (out / "labels/train/m_12.txt").write_text(f"{IDS['knight']} 0.5 0.8 0.1 0.08\n"
                                                    f"{IDS['skeleton']} 0.3 0.2 0.05 0.04\n"
                                                    f"{IDS['skeleton']} 0.6 0.7 0.05 0.04\n")
        (out / "data.yaml").write_text(yaml.safe_dump({"names": {37: "knight", 15: "skeleton"}}))
        got = sides(out, Path(d) / "sides_bs", ours={"knight"})
        assert got == {"ours": 1, "theirs": 1}, got  # our Knight; the skeleton on their half; not the one on ours
        assert cv2.imread(str(next((Path(d) / "sides_bs/train/ours").glob("*.jpg")))).shape[:2] == (48, 48)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
