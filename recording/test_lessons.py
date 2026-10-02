"""Lesson extraction on synthetic clips with a known play. Run: python -m recording.test_lessons"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from bot.brain import load_cards
from recording.lesson_sheet import CELL, cell, sheet
from recording.lessons import extract, legal_tiles, match_tags, placeable
from src.game.tags import COLS, OFFSET, ROWS, Tag
from src.vision.ui_regions import ArenaCalibration
from tests.test_smoke import CFG, synth_frame, write_video

HAND = ["Knight", "Archers", "Giant", "Arrows", "Minions"]  # 4 in hand + next
AFTER = ["Minions", "Archers", "Giant", "Arrows", "Fireball"]  # Knight played from slot 1, Minions took its place
CARDS = load_cards()


class Script:
    """Card model stand-in: reads HAND on the first `switch` frames it is shown; then the played slot reads empty for
    13 frames (1.3 s, as the game refills a slot), then AFTER."""

    def __init__(self, switch, hand=HAND, after=AFTER):
        self.calls, self.switch, self.hand, self.after = 0, switch, hand, after

    def classify(self, crops):
        self.calls += 1
        if self.calls <= self.switch:
            labels = self.hand
        elif self.calls <= self.switch + 13:
            labels = [None] + self.hand[1:4] + self.after[4:]
        else:
            labels = self.after
        return [(c, 0.9 if c else 0.0) for c in labels]


def draw_tag(f, tile, arena):
    """The game's tag for a play on `tile` (see tests/test_tags.py)."""
    cx, cy = arena.to_pixels((tile[0] + 0.5 + OFFSET[0]) / COLS, (tile[1] + 0.5 + OFFSET[1]) / ROWS, f.shape)
    for i, (text, scale) in enumerate((("Knight", 0.6), ("lvl.3", 0.45))):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        mask = np.zeros(f.shape[:2], np.uint8)
        cv2.putText(mask, text, (round(cx - tw / 2), round(cy + th / 2 + 18 * i)), cv2.FONT_HERSHEY_DUPLEX, scale,
                    255, 2)
        f[cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0] = (20, 20, 20)  # the dark outline, thick enough for mp4v
        f[mask > 0] = (255, 255, 255)
    return f


def clip_with_a_play(path, fps):
    """40 s of battle; at 20 s the Knight lands on tile (9, 22) and its tag shows for 1.2 s."""
    arena = ArenaCalibration(CFG["arena"])  # extract() uses the layout's box as it is
    frames = [synth_frame(elixir=6.0) for _ in range(40 * fps)]
    for i in range(20 * fps, round(21.2 * fps)):
        draw_tag(frames[i], (9, 22), arena)
    write_video(path, frames, fps)


def test_a_clip_gives_its_play_with_the_tile_and_waits_around_it():
    for fps in (10, 20):  # 20 fps: read every 2nd frame, same lessons
        with tempfile.TemporaryDirectory() as d:
            clip, out = Path(d) / "synthetic_m01.mp4", Path(d) / "plays"
            clip_with_a_play(clip, fps)
            report = extract(clip, Script(switch=200), out, CARDS)  # frame 200 read = 20.0 s
            assert "1 plays (1 with a tile)" in report, report
            lessons = [json.loads(line) for line in (out / clip.stem / "lessons.jsonl").read_text().splitlines()]
            assert all(lesson["units"] == [] for lesson in lessons)  # no unit detector given: the field is there, empty
            plays = [x for x in lessons if x["kind"] == "play"]
            assert len(plays) == 1, plays
            p = plays[0]
            assert (p["card"], p["slot"], p["tile"]) == ("Knight", 1, [9, 22]), p
            assert abs(p["tag"][0] - 20.0) < 0.05 and abs(p["tag"][1] - 21.1) < 0.05, p["tag"]  # tag start, end
            assert p["tag"][4] == 1, p["tag"]  # seen with its level line
            assert p["hand"] == HAND[:4] and p["next"] == "Minions", p  # what they saw: the Knight still in hand
            assert 5.5 <= p["elixir"] <= 6.5 and 19.8 <= p["t_battle"] <= 20.0, p  # when the Knight left the slot
            assert cv2.imread(str(out / clip.stem / p["img"])).shape == (256, 144, 3)
            waits = [x for x in lessons if x["kind"] == "wait"]
            assert len(waits) >= 12 and all(abs(w["t"] - p["t"]) > 1.5 for w in waits), [w["t"] for w in waits]
            assert all(w["card"] is None and w["tile"] is None for w in waits)
            assert "done already" in extract(clip, Script(switch=200), out, CARDS)  # resumable
            assert not (out / f"{clip.stem}.part").exists()


def test_the_gate_sheet_draws_each_play_on_its_clip():
    with tempfile.TemporaryDirectory() as d:
        clip, out = Path(d) / "synthetic_m01.mp4", Path(d) / "plays"
        clip_with_a_play(clip, 10)
        extract(clip, Script(switch=200), out, CARDS)
        img = sheet(out, n=50, clip_dirs=(d,))
        assert img.shape == (CELL + 20, CELL * 10, 3), img.shape  # one play, padded to a row of 10
        red = (img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)
        assert red[:, :CELL].sum() > 20 and not red[:, CELL:].any()  # the tile's box, in the first cell only
        assert sheet(Path(d) / "nothing", clip_dirs=(d,)) is None
        lesson = next(x for x in map(json.loads, (out / clip.stem / "lessons.jsonl").read_text().splitlines())
                      if x["tile"] is not None)
        lesson["units"] = [["Knight", lesson["tile"][0], lesson["tile"][1] + 1, True]]  # a unit seen: a blue dot
        c = cell(clip, lesson)
        assert ((c[..., 0] == 255) & (c[..., 1] == 120) & (c[..., 2] == 0)).sum() > 10


class BothHands:
    """Card model stand-in for a layout showing both hands (TV Royale): extract() reads ours, then theirs, each
    frame; `ours` and `theirs` answer in turn."""

    def __init__(self, ours, theirs):
        self.scripts, self.calls = (ours, theirs), 0

    def classify(self, crops):
        self.calls += 1
        return self.scripts[(self.calls - 1) % 2].classify(crops)


def test_with_their_hand_on_screen_their_plays_go_to_their_own_file():
    import yaml
    import recording.lessons as lessons
    theirs_hand = ["Hog Rider", "Freeze", "Guards", "Minions", "Executioner"]
    theirs_after = ["Executioner", "Freeze", "Guards", "Minions", "Bats"]  # Hog Rider played from slot 1
    with tempfile.TemporaryDirectory() as d:
        layout = Path(d) / "settings_both.yaml"
        ui = dict(CFG["ui"], enemy={"hand": [[x1, 0.02, x2, 0.08] for x1, _, x2, _ in CFG["ui"]["friendly"]["hand"]],
                                    "next_card": [0.03, 0.03, 0.09, 0.07], "elixir": [0.09, 0.01, 0.97, 0.02]})
        layout.write_text(yaml.safe_dump(dict(CFG, ui=ui)), encoding="utf-8")
        clip, out = Path(d) / "synthetic_m01.mp4", Path(d) / "plays"
        clip_with_a_play(clip, 10)
        found, lessons.settings_for = lessons.settings_for, lambda c: layout
        try:
            report = extract(clip, BothHands(Script(switch=200), Script(switch=100, hand=theirs_hand,
                                                                        after=theirs_after)), out, CARDS,
                             theirs=True)
        finally:
            lessons.settings_for = found
        assert "1 plays" in report and "1 of theirs" in report, report
        ours = [json.loads(x) for x in (out / clip.stem / "lessons.jsonl").read_text().splitlines()]
        assert [x["card"] for x in ours if x["kind"] == "play"] == ["Knight"]  # theirs never mixed into ours
        (t,) = [json.loads(x) for x in (out / clip.stem / "their_plays.jsonl").read_text().splitlines()]
        assert (t["card"], t["slot"], t["tile"]) == ("Hog Rider", 1, None), t  # the tile: from its red clock later
        assert t["hand"] == theirs_hand[:4] and 9.8 <= t["t_battle"] <= 10.0, t


def test_a_clip_whose_hand_never_reads_gives_no_lessons():
    with tempfile.TemporaryDirectory() as d:
        clip, out = Path(d) / "synthetic_m01.mp4", Path(d) / "plays"
        clip_with_a_play(clip, 10)
        blind = Script(switch=0, hand=[None] * 5, after=[None] * 5)
        assert "0 plays (0 with a tile), 0 waits" in extract(clip, blind, out, CARDS)


def test_a_troop_tile_must_be_somewhere_the_game_lets_it_go():
    up = {"enemy_left": "up", "enemy_right": "up"}
    assert placeable("Knight", (3, 24), up, CARDS) and placeable("Fireball", (3, 5), up, CARDS)  # spells anywhere
    assert not placeable("Knight", (3, 10), up, CARDS)  # the enemy's half: a label or banner read as its tag
    assert not placeable("Knight", (9, 28), up, CARDS)  # inside our king tower
    assert placeable("Knight", (3, 11), {"enemy_left": "destroyed", "enemy_right": "up"}, CARDS)  # the pocket
    assert not placeable("Knight", (14, 11), {"enemy_left": "destroyed", "enemy_right": "up"}, CARDS)
    assert placeable("Unknown Card", (3, 10), up, CARDS)  # not in cards.json: can't judge, keep


def test_quick_plays_get_their_own_tags_and_a_play_without_one_gets_none():
    a, b = Tag(10.1, 11.3, (100, 300), (100, 300)), Tag(10.7, 11.9, (400, 300), (400, 300))
    drag = Tag(40.0, 42.5, (200, 500), (260, 380))  # dragged for 1.5 s, then left at the drop spot for 1 s
    late = Tag(51.2, 52.4, (300, 300), (300, 300))  # the tag of the play at 51.2; the one at 50.0 left none
    banner = Tag(60.0, 61.0, (270, 200), (270, 200), paired=False)  # a lone line closer in time than the real tag
    real = Tag(60.2, 61.4, (100, 500), (100, 500), paired=True)
    plays = [{"t": 10.0}, {"t": 10.6}, {"t": 30.0}, {"t": 40.0}, {"t": 50.0}, {"t": 51.2}, {"t": 60.0}]
    match_tags(plays, [b, drag, late, a, banner, real])
    assert [p["tag"] for p in plays] == [a, b, None, drag, None, late, real], [p["tag"] for p in plays]


def test_legal_tiles_is_placeable_on_every_tile():
    for card in ("Knight", "Cannon", "Fireball", "Miner", "Berserker"):  # troop, building, spell, anywhere, unknown
        for towers in ({}, {"enemy_left": "destroyed"}, {"enemy_left": "destroyed", "enemy_right": "destroyed"}):
            ok = legal_tiles(card, towers, CARDS)
            assert ok.shape == (ROWS, COLS), ok.shape
            assert all(ok[y, x] == placeable(card, (x, y), towers, CARDS)
                       for y in range(ROWS) for x in range(COLS)), (card, towers)
    # the wall behind our king tower (rows 30-31, its columns) takes no card: the learned brain tapped (8, 31) 274
    # times in five live matches (2026-09-29) and the game refused every one; (3, 27) behind a princess tower lands
    assert not placeable("Knight", (8, 31), {}, CARDS) and not placeable("Knight", (9, 30), {}, CARDS)
    assert placeable("Knight", (3, 27), {}, CARDS) and placeable("Fireball", (8, 31), {}, CARDS)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
