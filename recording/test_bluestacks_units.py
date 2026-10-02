"""Checks for the BlueStacks labels from the play logs (recording/bluestacks_units.py).
Run: python -m recording.test_bluestacks_units"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml

from bot.units import DATASET_SIZE, DATASET_VIEW
from recording.bluestacks_units import (CLOCK_FROM, CLOCK_TO, SPAWN, STEP, build, label_spawn, last_lag, sheet,
                                        spawn_box, spawn_frame, split_of, tile_in_view)
from src.config import load_settings
from src.vision.ui_regions import ArenaCalibration

ARENA = ArenaCalibration(load_settings("src/config/settings_bluestacks.yaml")["arena"])
NAMES = {37: "knight", 35: "archer", 71: "musketeer", 15: "skeleton", 105: "giant", 2: "clock", 9: "text",
         198: "pad_king"}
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


class FrameDetector(FakeDetector):
    """Answers by the frame it is shown (write_match's frames are grey, 60 + their index; read back 57 + the index,
    mp4v's colour conversion takes 3 off): `at(i)` -> box list."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def detect(self, v):
        self.calls += 1
        return det(self.at(round(float(np.median(v[:8, :8]))) - 57))


RED, BLUE = (0, 0, 255), (255, 0, 0)  # BGR: their deploy clock is red, ours blue


def frame_rect(box, arena, w=540, h=960):
    """A box (cx, cy, w, h in 0-1 of the view) -> (x1, y1, x2, y2) pixels of a w x h frame."""
    (vx0, vy0), (vx1, vy1) = arena.to_frame(*DATASET_VIEW[:2]), arena.to_frame(*DATASET_VIEW[2:])
    cx, cy, bw, bh = box
    return (int((vx0 + (cx - bw / 2) * (vx1 - vx0)) * w), int((vy0 + (cy - bh / 2) * (vy1 - vy0)) * h),
            int((vx0 + (cx + bw / 2) * (vx1 - vx0)) * w), int((vy0 + (cy + bh / 2) * (vy1 - vy0)) * h))


def write_match(d, name, plays, frames=60, paint=()):
    """A grey recording, with `paint`: (view box, BGR colour) squares on every frame, e.g. a deploy clock."""
    w = cv2.VideoWriter(str(Path(d) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (540, 960))
    for i in range(frames):
        img = np.full((960, 540, 3), 60 + i, np.uint8)
        for box, colour in paint:
            x1, y1, x2, y2 = frame_rect(box, ARENA)
            img[y1:y2, x1:x2] = colour
        w.write(img)
    w.release()
    (Path(d) / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plays), encoding="utf-8")


def test_a_spawned_troop_gets_the_datasets_box_standing_on_its_tile():
    cx, cy, w, h = spawn_box("knight", (0.5, 0.5))
    assert (w, h) == SPAWN["knight"] and cx == 0.5
    assert abs((cy + h / 2) - 0.5) < 0.02  # its feet on the tile (the box bottom), the body above
    cx, cy, w, h = spawn_box("giant", (0.01, 0.995))  # the arena's corner: clipped inside the image
    assert cx - w / 2 >= 0 and cy + h / 2 <= 1 + 1e-9
    cx, cy, w, h = spawn_box("giant", (0.99, 0.01))  # the other corner
    assert cx + w / 2 <= 1 + 1e-9 and cy - h / 2 >= 0
    assert spawn_box("archer", (0.5, 0.5)) is None  # two archers: only the detector can box them



def test_any_card_gets_its_median_dataset_box_when_the_detector_misses_it():
    from recording.bluestacks_units import median_boxes
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.txt").write_text("3 0.5 0.5 0.10 0.20\n5 0.2 0.2 0.30 0.30\n")
        (Path(d) / "b.txt").write_text("3 0.4 0.4 0.14 0.24\n3 0.6 0.6 0.12 0.22\n")
        sizes = median_boxes(d, {3: "witch", 5: "cannon", 7: "royal-ghost"})
    assert sizes == {"witch": (0.12, 0.22), "cannon": (0.3, 0.3)}, sizes
    cx, cy, w, h = spawn_box("witch", (0.5, 0.5), sizes)
    assert (w, h) == (0.12, 0.22) and abs((cy + h / 2) - 0.5) < 0.02
    assert spawn_box("royal-ghost", (0.5, 0.5), sizes) is None  # never boxed in the dataset: no guess

def test_the_tile_maps_into_the_view_where_the_live_detector_looks():
    x, y = tile_in_view((9, 16), ARENA)  # the middle of the river
    assert 0.45 < x < 0.55 and 0.45 < y < 0.58, (x, y)
    x, y = tile_in_view((0, 31), ARENA)  # our bottom-left corner
    assert x < 0.1 and y > 0.9, (x, y)


def test_our_card_is_the_unit_standing_on_the_spot_by_its_feet():
    at = (0.5, 0.5)
    giant = (0.5, 0.4465, 0.184, 0.107, "musketeer", 0.8)  # feet on the spot, centre 48 px above: our Giant, misnamed
    assert label_spawn(at, "giant", [giant], IDS) == [(IDS["giant"], *giant[:4])]  # ours once, not a musketeer too
    stand = (0.56, 0.49, 0.05, 0.04, "skeleton", 0.7)  # a tile away: not what we played; kept as what it is
    assert label_spawn(at, "knight", [stand], IDS) == [(IDS["knight"], *spawn_box("knight", at)),
                                                        (IDS["skeleton"], *stand[:4])]  # missed: the spawn box
    low = (0.5, 0.505, 0.121, 0.076, "skeleton", 0.9)  # feet a row and a half under the spot, on top of the guess
    assert label_spawn(at, "knight", [low], IDS) == [(IDS["knight"], *spawn_box("knight", at))]  # one troop, one box
    assert label_spawn(at, "archer", [], IDS) == []  # two archers the detector missed: nothing to box, no frame
    assert label_spawn(at, "archer", [stand], IDS) == []  # a bystander only: the same
    one = [(0.5, 0.48, 0.05, 0.04, "skeleton", 0.9)]  # one box on the spot for a pair: a bystander, most likely
    assert label_spawn(at, "archer", one, IDS) == []
    pair = [(0.48, 0.48, 0.05, 0.04, "skeleton", 0.3), (0.52, 0.48, 0.05, 0.04, "giant", 0.3)]
    assert [l[0] for l in label_spawn(at, "archer", pair, IDS)] == [IDS["archer"]] * 2  # whatever it called them
    three = [(0.48, 0.48, 0.05, 0.04, "skeleton", 0.6), (0.52, 0.48, 0.05, 0.04, "giant", 0.6),
             (0.5, 0.45, 0.05, 0.04, "skeleton", 0.6)]
    labels = label_spawn(at, "knight", three, IDS)
    assert len(labels) == 3 and [l[0] for l in labels].count(IDS["knight"]) == 1  # the nearest; the others, sure, stay
    pad = (0.5, 0.48, 0.05, 0.04, "pad_king", 0.9)  # a pad marker on the spot: not a unit, kept as what it is
    assert label_spawn(at, "knight", [pad], IDS) == [(IDS["knight"], *spawn_box("knight", at)), (IDS["pad_king"], *pad[:4])]
    clock = (0.5, 0.47, 0.06, 0.06, "clock", 0.9)  # the clock under our troop overlaps its box: still a clock
    assert label_spawn(at, "knight", [clock], IDS) == [(IDS["knight"], *spawn_box("knight", at)), (IDS["clock"], *clock[:4])]


def test_the_spawn_frame_is_the_second_look_in_a_row_with_the_deploy_clock():
    at = (0.5, 0.5)
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [])
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        clock = (0.51, 0.49, 0.05, 0.05, "clock", 0.9)  # a little off the tile: the exact deploy point
        lag, boxes, spot, img = spawn_frame(cap, 2, at, FakeDetector([[clock]] * 6), ARENA)
        assert lag == CLOCK_FROM + STEP and boxes == [clock] and spot == (0.51, 0.49), (lag, boxes, spot)
        assert img.shape == (896, 568, 3)  # the view at that frame, as the detector saw it: nothing to decode again
        far = (0.56, 0.46, 0.05, 0.05, "clock", 0.95)  # another clock a tile off, surer: the nearer one is ours
        assert spawn_frame(cap, 2, at, FakeDetector([[far, clock]] * 2), ARENA)[2] == (0.51, 0.49)
        assert spawn_frame(cap, 2, at, FakeDetector([[clock], [], [clock], [clock]]), ARENA)[0] == 24  # a flicker
        assert spawn_frame(cap, 2, at, FakeDetector(), ARENA) is None  # no clock ever: the tap did not land, or a miss
        assert spawn_frame(cap, 2, at, FakeDetector([[clock]]), ARENA) is None  # seen once only
        assert spawn_frame(cap, 2, at, FakeDetector([[clock]] * 6), ARENA, until=CLOCK_FROM) is None  # one look only
        assert spawn_frame(cap, 50, at, FakeDetector(), ARENA) is None  # past the end of the recording
        cap.release()  # Windows will not delete the temp video while it is open


def test_the_walk_moment_is_the_first_look_after_the_clock_went():
    at = (0.5, 0.5)
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [])
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        clock = (0.51, 0.49, 0.05, 0.05, "clock", 0.9)
        knight = (0.5, 0.45, 0.06, 0.08, "knight", 0.8)  # walking off its clock
        lag, boxes, spot, _ = spawn_frame(cap, 2, at, FakeDetector([[clock]] * 3 + [[knight]]), ARENA, walk=True)
        assert lag == CLOCK_FROM + 3 * STEP and boxes == [knight] and spot == (0.51, 0.49), (lag, boxes, spot)
        assert spawn_frame(cap, 2, at, FakeDetector([[clock]] * 11), ARENA, walk=True) is None  # never went
        assert spawn_frame(cap, 2, at, FakeDetector([[clock], [knight]]), ARENA, walk=True) is None  # seen once
        cap.release()


def test_a_plays_window_ends_before_a_neighbouring_plays_clock_can_show():
    plays = [{"frame": 10, "tile": [3, 17]}, {"frame": 20, "tile": [4, 18]}, {"frame": 30, "tile": [14, 5]}]
    assert last_lag(plays, 0) == 24  # the next play, a tile away, shows its own clock from frame 35
    assert last_lag(plays, 1) == CLOCK_TO  # the play after it is across the arena
    assert last_lag(plays, 2) == CLOCK_TO
    assert last_lag([plays[0], dict(plays[0])], 0) < CLOCK_FROM  # a double tap: nothing to look at



def test_every_single_unit_troop_or_building_gets_its_class():
    """TV Royale replays show every card: each one the detector has a class for is labelled, but a card spawning
    several units only once their count is known (one box of a group would teach the rest as background)."""
    from recording.bluestacks_units import card_classes
    names = {0: "knight", 1: "hog-rider", 2: "skeleton", 3: "barbarian", 4: "archer", 5: "cannon", 6: "clock",
             7: "king-tower", 8: "the-log"}
    cards = {"Knight": (3, "Troop"), "Hog Rider": (4, "Troop"), "Skeletons": (1, "Troop"), "Barbarians": (5, "Troop"),
             "Archers": (3, "Troop"), "Cannon": (3, "Building"), "The Log": (2, "Spell")}
    got = card_classes(names, cards)
    assert got == {"Knight": "knight", "Hog Rider": "hog-rider", "Archers": "archer", "Cannon": "cannon"}, got


def test_an_evolved_play_is_labelled_with_its_evolution_class():
    from recording.bluestacks_units import play_class
    classes, ids = {"Knight": "knight", "Bats": "bat"}, {"knight": 37, "knight-evolution": 38, "bat": 4}
    assert play_class("Knight (Evo)", classes, ids) == "knight-evolution"
    assert play_class("Knight", classes, ids) == "knight"
    assert play_class("Bats (Evo)", classes, ids) == "bat"  # no evolution class for it: the plain one
    assert play_class("Arrows", classes, ids) is None and play_class(None, classes, ids) is None


def test_a_walking_troop_is_the_detectors_nearest_box_within_reach_renamed_never_a_guess():
    """TV Royale: over its clock a troop is still a golden spawn glow; a moment after the clock goes it walks, a tile
    or so off, in its own look. The detector's box nearest the spot within REACH is it, whatever it named it."""
    from recording.bluestacks_units import REACH
    ids = {"witch": 10, "ice-golem": 11, "knight": 37}
    at = (0.5, 0.5)
    walked = (0.5 + 0.9 / 18, 0.5 - 0.03, 0.06, 0.06, "ice-golem", 0.7)  # its feet ~a tile off; misnamed
    far = (0.5 + 3 / 18, 0.5, 0.06, 0.06, "knight", 0.9)  # 3 tiles away: someone else
    labels = label_spawn(at, "witch", [walked, far], ids, reach=REACH)
    assert labels[0] == (10, *walked[:4]), labels  # ours, renamed to the card played
    assert (37, *far[:4]) in labels  # the other keeps its own class
    assert label_spawn(at, "witch", [far], ids, reach=REACH) == []  # nothing in reach: no frame, no guessed box

def test_matches_split_by_name_one_in_five_to_val():
    assert split_of("bot_20260929_194224") == split_of("bot_20260929_194224")
    sides = [split_of(f"bot_2026092{i % 10}_{i:06d}") for i in range(1000)]
    assert 120 < sides.count("val") < 280, sides.count("val")


def test_build_writes_the_spawn_frame_of_each_troop_play_and_skips_what_it_cannot_use():
    with tempfile.TemporaryDirectory() as d:
        plays = [{"frame": 2, "t": 0.2, "slot": 0, "card": "Knight", "tile": [3, 17], "elixir": 9.0},  # refused...
                 {"frame": 5, "t": 0.5, "slot": 1, "card": "Arrows", "tile": [13, 12], "elixir": 6.0},  # a spell
                 {"frame": 6, "t": 0.6, "slot": 0, "card": "Knight", "tile": [3, 18], "elixir": 9.0},  # ...and retried
                 {"frame": 8, "t": 0.8, "slot": 2, "card": None, "tile": [13, 17], "elixir": 6.0},  # unread
                 {"frame": 30, "t": 3.0, "slot": 1, "card": "Knight", "tile": [14, 27], "elixir": 9.0},  # far away
                 {"frame": 50, "t": 5.0, "slot": 3, "card": "Giant", "tile": [14, 27], "elixir": 5.0}]  # past the end
        write_match(d, "bot_20260929_000001", plays)
        write_match(d, "bot_20260929_000002", [])  # no plays
        (Path(d) / "bot_20260929_000003.jsonl").write_text(json.dumps(plays[0]) + "\n")  # no recording
        out = Path(d) / "units_bs"
        at = tile_in_view((3, 17), ARENA)
        clock, far = (*at, 0.05, 0.05, "clock", 0.9), (*tile_in_view((14, 27), ARENA), 0.05, 0.05, "clock", 0.9)
        # the first Knight: 2 looks, no clock; the retry: its clock twice; the far one: its clock twice
        det, said = FakeDetector([[], [], [clock], [clock], [far], [far]]), []
        got = build(d, out, det, ARENA, say=said.append)
        assert got["skipped"] == ["bot_20260929_000003"] and any("skipped" in m for m in said), (got, said)
        assert got["train"] + got["val"] == 2 and det.calls == 6, (got, det.calls)  # two frames, at their spawn frames
        assert got["train"] * got["val"] == 0, got  # one match, one split
        assert got["cards"] == {"knight": 2} and not got["unboxed"], got
        split = "val" if got["val"] else "train"
        img, img2 = sorted((out / "images" / split).glob("*.jpg"))
        assert (img.stem, img2.stem) == ("bot_20260929_000001_24", "bot_20260929_000001_48")  # +15 and +18 after each
        ours, clock = (out / "labels" / split / f"{img.stem}.txt").read_text().splitlines()
        cls, *box = ours.split()
        assert int(cls) == 37 and len(box) == 4 and all(0 <= float(b) <= 1 for b in box), ours
        data = yaml.safe_load((out / "data.yaml").read_text())
        assert data["names"][37] == "knight" and len(data["train"]) == 3 and data["val"] == "images/val"
        assert data["names"][int(clock.split()[0])] == "clock"  # still on the tile, kept as what it is
        assert cv2.imread(str(img)).shape[:2] == (896, 568)
        assert sheet(out, n=5).shape[2] == 3
        try:
            build(d, out, FakeDetector(), ARENA, say=lambda m: None)
            assert False, "built over an existing set: the old frames would stay"
        except FileExistsError:
            pass
        ours_clock = (*at, 0.05, 0.05, "clock", 0.9)  # `clock` is a label line by now
        walk = FakeDetector([[], [], [ours_clock], [ours_clock], [], [far], [far], []])  # each clock twice, then gone
        build(d, Path(d) / "units_walk", walk, ARENA, say=lambda m: None, walk=True)
        stems = sorted(f.stem for f in (Path(d) / "units_walk" / "images" / split).glob("*.jpg"))
        assert stems == ["bot_20260929_000001_27", "bot_20260929_000001_51"], stems  # the first look without it


def test_their_deploys_are_the_red_clocks_seen_twice():
    from recording.bluestacks_units import their_clocks
    mine = (*tile_in_view((3, 17), ARENA), 0.05, 0.05, "clock", 0.9)  # our clock: blue
    other = (0.5, 0.25, 0.05, 0.05, "clock", 0.9)  # theirs: red, on their half
    close = (*tile_in_view((4, 18), ARENA), 0.05, 0.05, "clock", 0.9)  # theirs, red, right next to our play
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [], frames=60, paint=[(mine[:4], BLUE), (other[:4], RED), (close[:4], RED)])
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        # looks every 10 frames: 0, 10, 20, 30, 40, 50, and a second look 3 frames after any red clock
        det = FakeDetector([[], [mine], [mine], [other], [other], [close], [close], []])
        got = their_clocks(cap, det, ARENA)
        near = (round(close[0], 6), round(close[1], 6))  # detections round to 6 places
        assert got == [(33, (0.5, 0.25)), (43, near)] and det.calls == 8, (got, det.calls)
        assert their_clocks(cap, FakeDetector([[], [], [], [other]]), ARENA) == []  # seen once: a flicker
        cap.release()


def test_a_red_clock_that_two_looks_catch_is_one_deploy():
    from recording.bluestacks_units import their_clocks
    other = (0.5, 0.25, 0.05, 0.05, "clock", 0.9)  # theirs: red, on their half
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [], frames=90, paint=[(other[:4], RED)])
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        shows = lambda i: [other] if 8 <= i <= 25 or 48 <= i <= 65 else []  # noqa: E731  two deploys, 18 frames each
        got = their_clocks(cap, FrameDetector(shows), ARENA)
        assert [f for f, _ in got] == [13, 53], got  # the looks at 20 and 60 see the same clocks again
        cap.release()


def test_side_crops_say_which_recordings_they_skip():
    from recording.bluestacks_units import sides
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "units_bs" / "labels" / "train").mkdir(parents=True)
        (Path(d) / "bot_20260929_000000.jsonl").write_text("")  # a play log whose recording was never written
        said = []
        assert sides(Path(d) / "units_bs", d, Path(d) / "sides_bs", FakeDetector(), ARENA, say=said.append) == {}
        assert said == ["bot_20260929_000000: no recording to read, skipped"], said


def test_side_crops_are_the_troops_walking_off_their_clocks():
    from recording.bluestacks_units import SIDE_SIZE, sides
    match = next(f"bot_20260929_{i:06d}" for i in range(100) if split_of(f"bot_20260929_{i:06d}") == "train")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "units_bs"
        for sub in ("images/train", "labels/train"):
            (out / sub).mkdir(parents=True)
        cv2.imwrite(str(out / f"images/train/{match}_24.jpg"), np.full((896, 568, 3), 90, np.uint8))
        (out / f"labels/train/{match}_24.txt").write_text(f"{IDS['knight']} 0.5 0.8 0.1 0.08\n"
                                                          f"{IDS['clock']} 0.5 0.84 0.05 0.05\n")
        (out / "data.yaml").write_text(yaml.safe_dump({"names": NAMES}))
        other = (0.5, 0.25, 0.05, 0.05, "clock", 0.9)
        write_match(d, match, [], paint=[(other[:4], RED)])  # the recording, with their red clock painted
        walker = (0.5, 0.79, 0.06, 0.06, "skeleton", 0.6)  # our Knight 1.5 s later: walked half a tile up
        away = (0.5, 0.20, 0.06, 0.06, "skeleton", 0.6)  # theirs, likewise, from the clock at 0.25
        # ours: one look at frame 24 + 15; their_clocks: frames 0, 10, 13, 20, 30, 40, 50; theirs: 13 + 15
        det = FakeDetector([[walker], [], [other], [other], [], [], [], [], [away]])
        got = sides(out, d, Path(d) / "sides_bs", det, ARENA)
        assert got == {"ours": 1, "theirs": 1} and det.calls == 9, (got, det.calls)
        grey = {}
        for side in ("ours", "theirs"):
            img, = (Path(d) / "sides_bs" / "train" / side).glob("*.jpg")
            crop = cv2.imread(str(img))
            assert crop.shape[:2] == (SIDE_SIZE, SIDE_SIZE)
            grey[side] = float(np.median(crop)) - 57  # the frame it was cut from (grey 57 + its index, read back)
        assert abs(grey["ours"] - (24 + 15)) <= 4 and abs(grey["theirs"] - (13 + 15)) <= 4, grey  # the clock gone
        try:
            sides(out, d, Path(d) / "sides_bs", FakeDetector(), ARENA)
            assert False, "cut over existing crops"
        except FileExistsError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
