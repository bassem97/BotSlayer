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


class WalkingUnits(FakeUnits):
    """Answers only from frame `after` on (write_match's frames are grey, 57 + their index once read back): the
    troop stands over its clock before, and the detector sees the clock."""

    def __init__(self, units, after):
        super().__init__(units)
        self.after = after

    def units(self, f, arena):
        return self.answer if round(float(np.median(f[:8, :8]))) - 57 >= self.after else []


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
        assert m == {"n": 2, "found": 1.0, "ours": 1.0, "name": 1.0, "both": 1.0, "landed": 1.0}, m  # 2 lags x 1 play
        wrong = FakeUnits([Unit("Ice Golem", 3, 18, False, False, False), Unit("Knight", 14, 27, True, False, False)])
        m = check(d, wrong, ARENA)
        assert m["found"] == 1.0 and m["ours"] == 0.0 and m["name"] == 0.0, m  # the far Knight doesn't count
        assert check(d, FakeUnits([]), ARENA)["found"] == 0.0
    assert passes({"found": 0.7, "name": 0.7}) and not passes({"found": 0.9, "name": 0.5})


def test_with_known_cards_every_card_the_detector_names_is_scored_not_only_the_starter_decks():
    plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Hog Rider", "tile": [3, 17], "elixir": 9.0}]
    with tempfile.TemporaryDirectory() as d:
        write_match(d, VAL, plays)
        hog = FakeUnits([Unit("Hog Rider", 3, 18, True, False, False)])
        assert check(d, hog, ARENA)["n"] == 0  # the starter deck's cards only, by default
        m = check(d, hog, ARENA, known={"Hog Rider"})
        assert m["n"] == 2 and m["name"] == 1.0, m


class FakeDetector:
    """A deploy clock at the tile for the first `looks` calls, then nothing."""

    def __init__(self, at, looks=2):
        import numpy as np
        import supervision as sv
        from bot.units import DATASET_SIZE
        W, H = DATASET_SIZE
        cx, cy = at
        self.names, self.calls, self.looks = {2: "clock"}, 0, looks
        self.clock = sv.Detections(xyxy=np.array([[(cx - 0.025) * W, (cy - 0.025) * H, (cx + 0.025) * W,
                                                    (cy + 0.025) * H]], np.float32),
                                   class_id=np.array([2]), confidence=np.array([0.9], np.float32))
        self.none = sv.Detections.empty()

    def detect(self, v):
        self.calls += 1
        return self.clock if self.calls <= self.looks else self.none


def test_plays_that_never_landed_are_left_out_when_a_detector_looks_for_the_clock():
    from recording.bluestacks_units import tile_in_view
    plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},
             {"frame": 100, "t": 10.0, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0}]  # no clock ever
    with tempfile.TemporaryDirectory() as d:
        write_match(d, VAL, plays, frames=160)
        right = FakeUnits([Unit("Knight", 3, 18, True, False, False)])
        m = check(d, right, ARENA, detector=FakeDetector(tile_in_view((3, 17), ARENA)))
        assert m["n"] == 2 and m["landed"] == 0.5 and m["found"] == 1.0, m  # the first play's 2 lags; half landed
        assert check(d, right, ARENA)["landed"] == 1.0  # without a detector every play counts


def test_a_refused_play_retried_next_to_it_does_not_count_as_landed_on_the_retrys_clock():
    from recording.bluestacks_units import tile_in_view
    plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},  # refused, and
             {"frame": 5, "t": 0.5, "slot": 0, "card": "Knight", "tile": [3, 18], "elixir": 9.0}]  # retried a tile off
    with tempfile.TemporaryDirectory() as d:
        write_match(d, VAL, plays)
        det = FakeDetector(tile_in_view((3, 17), ARENA), looks=3)  # a clock at the first three looks
        m = check(d, FakeUnits([Unit("Knight", 3, 18, True, False, False)]), ARENA, detector=det)
        assert m["n"] == 2 and m["landed"] == 0.5, m  # the retry landed; the first play never did
        assert det.calls == 3, det.calls  # the first play looked once: its window ended where the retry could clock


def test_the_check_scores_their_deploys_read_as_theirs():
    from recording.bluestacks_units import tile_in_view, tile_of
    from recording.units_check import check_theirs, passes_sides
    for tile in ((9, 8), (0, 31)):
        assert tile_of(tile_in_view(tile, ARENA), ARENA) == tile
    from recording.test_bluestacks_units import RED, write_match as write_painted
    with tempfile.TemporaryDirectory() as d:
        spot = tile_in_view((9, 8), ARENA)
        write_painted(d, VAL, [], frames=60, paint=[((*spot, 0.05, 0.05), RED)])  # their red clock at the spot
        theirs = WalkingUnits([Unit("Knight", 9, 8, False, False, False)], after=15)  # on their half, read as theirs
        m = check_theirs(d, theirs, ARENA, FakeDetector(spot, looks=2))  # a clock at the first two looks of the scan
        assert m["n"] == 2 and m["found"] == 1.0 and m["theirs"] == 1.0, m  # one deploy, looked at with the clock gone
        # (frames 3 + 15 and 3 + 21: the troop walks off its clock from frame 15 on)
        ours = FakeUnits([Unit("Knight", 9, 8, True, False, False)])  # read as ours: the side model is wrong
        assert check_theirs(d, ours, ARENA, FakeDetector(spot, looks=2))["theirs"] == 0.0
    assert passes_sides(0.9, 0.9) and not passes_sides(0.9, 0.5) and not passes_sides(0.5, 0.9)


def test_the_check_refuses_weights_that_are_not_there():
    import contextlib
    import io
    import sys
    from recording import units_check
    argv, err = sys.argv, io.StringIO()
    sys.argv = ["units_check", "--reference", "models/units/not_there.pt"]
    try:
        with contextlib.redirect_stderr(err):
            units_check.main()
        assert False, "every weights would have scored 0: no clocks found"
    except SystemExit as e:
        assert e.code == 2 and "models/units/not_there.pt" in err.getvalue(), err.getvalue()
    finally:
        sys.argv = argv


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
