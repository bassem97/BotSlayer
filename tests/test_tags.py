"""Tag finder on synthetic frames. Run: python -m tests.test_tags"""
import cv2
import numpy as np

from src.config import load_settings
from src.game.tags import COLS, OFFSET, ROWS, StaticSpots, TagTracker, find_tags, tag_tile
from src.vision.ui_regions import ArenaCalibration

ARENA = ArenaCalibration(load_settings("src/config/settings_bluestacks.yaml")["arena"])


def arena_frame():
    return np.full((960, 540, 3), (60, 170, 110), np.uint8)  # grass green, no white anywhere


def put_lines(f, cx, cy, lines, outline=True):
    """White text lines centred on x = cx, the first at y = cy, each 18 px below the last; outlined in black like
    the game's tags."""
    for i, (text, scale) in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        mask = np.zeros(f.shape[:2], np.uint8)
        cv2.putText(mask, text, (round(cx - tw / 2), round(cy + th / 2 + 18 * i)), cv2.FONT_HERSHEY_DUPLEX, scale,
                    255, 2)
        if outline:
            f[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = (20, 20, 20)
        f[mask > 0] = (255, 255, 255)
    return f


def draw_tag(f, tile, name="Musketeer"):
    """The game's tag for a play on `tile`: the name line OFFSET from the tile's centre, "lvl.3" below it."""
    cx, cy = ARENA.to_pixels((tile[0] + 0.5 + OFFSET[0]) / COLS, (tile[1] + 0.5 + OFFSET[1]) / ROWS, f.shape)
    return put_lines(f, cx, cy, [(name, 0.6), ("lvl.3", 0.45)])


def test_a_tag_gives_its_tile():
    for tile in ((3, 27), (14, 18), (9, 24), (9, 10)):  # (4, 10)-ish tags sit on a tower label spot
        pts = find_tags(draw_tag(arena_frame(), tile), ARENA)
        assert len(pts) == 1 and pts[0][2], (tile, pts)  # found, with its level line
        assert tag_tile(*pts[0][:2], (960, 540), ARENA) == tile, (tile, tag_tile(*pts[0][:2], (960, 540), ARENA))


def test_a_lone_name_line_is_a_tag_but_tower_labels_and_level_lines_are_not():
    x, y = ARENA.to_pixels(4.5 / COLS, (27.5 + OFFSET[1]) / ROWS, (960, 540))
    f = put_lines(arena_frame(), x, y, [("Giant", 0.6)])  # its "lvl.3" line lost over our tower's pale stone
    assert [(tag_tile(*p[:2], f.shape, ARENA), p[2]) for p in find_tags(f, ARENA)] == [((4, 27), False)]
    x, y = ARENA.to_pixels(4 / COLS, 22.9 / ROWS, (960, 540))  # our left princess tower's label spot
    g = put_lines(arena_frame(), x, y, [("1624", 0.6), ("lvl.3", 0.45)])
    assert find_tags(g, ARENA) == [], find_tags(g, ARENA)


def test_white_without_a_dark_outline_is_not_text():
    x, y = ARENA.to_pixels(9 / COLS, 20 / ROWS, (960, 540))
    f = put_lines(arena_frame(), x, y, [("Musketeer", 0.6), ("lvl.3", 0.45)], outline=False)  # snow, glow, a bar
    assert find_tags(f, ARENA) == [], find_tags(f, ARENA)


def test_static_spots_are_labels_not_tags():
    spots = StaticSpots()
    for i in range(100):  # a king's health label on 90% of frames, a tag on 12
        spots.add([(270, 700)] * (i % 10 != 0) + [(130, 400)] * (40 <= i < 52))
    assert spots.static((272, 698)) and not spots.static((130, 400))


def test_two_tags_at_once_stay_apart():
    f = draw_tag(draw_tag(arena_frame(), (3, 20)), (14, 20), name="Knight")
    assert sorted(tag_tile(*p[:2], f.shape, ARENA) for p in find_tags(f, ARENA)) == [(3, 20), (14, 20)]


def test_tracker_keeps_real_tags_and_the_drop_spot_of_a_drag():
    tr, done = TagTracker(), []
    for i in range(12):  # a tapped card's tag: 1.2 s at one spot
        done += tr.update(i * 0.1, [(100, 400)])
    done += tr.update(1.2, []) + tr.update(2.0, [])  # ends once gone for more than GAP
    assert len(done) == 1 and done[0].last == (100, 400) and abs(done[0].start) < 1e-9, done
    tr = TagTracker()
    assert tr.update(0.0, [(300, 300)]) + tr.update(0.7, []) == []  # a blip is not a tag
    tr = TagTracker()
    for i in range(4):  # 0.3 s of a lone line (a spell flash, a popup): too short without a level line
        tr.update(i * 0.1, [(300, 300, False)])
    assert tr.flush() == []
    for i in range(4):  # the same 0.3 s with its level line: a tag
        tr.update(i * 0.1, [(300, 300, True)])
    assert len(tr.flush()) == 1
    tr, done = TagTracker(), []
    for i in range(20):  # dragged down 5 px a frame for 1 s, then left at the drop spot for 1 s
        done += tr.update(i * 0.1, [(200, 300 + min(i, 10) * 5)])
    done += tr.flush()
    assert len(done) == 1 and done[0].first == (200, 300) and done[0].last == (200, 350), done
    assert done[0].spot == (200, 350), done[0].spot  # where it rested, not where the drag began
    tr = TagTracker()
    for i in range(12):  # a tapped tag whose last frame, fading, broke up and read 20 px off
        tr.update(i * 0.1, [(100, 400) if i < 11 else (80, 400)])
    assert tr.flush()[0].spot == (100, 400)
    tr, done = TagTracker(), []
    for i in range(12):  # two tags at once, far apart: two appearances
        done += tr.update(i * 0.1, [(100, 400), (400, 400)])
    done += tr.flush()
    assert sorted(g.last for g in done) == [(100, 400), (400, 400)], done


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
