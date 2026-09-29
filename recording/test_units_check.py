"""Checks for the detector check on the bot's matches (recording/units_check.py).
Run: python -m recording.test_units_check"""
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


def write_match(d, name, plays, frames=60):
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
