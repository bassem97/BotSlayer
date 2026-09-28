"""Name tags the game shows over the arena where a card is placed ("Knight" / "lvl.3"): where each play landed.

Only the recording player's plays get a tag. A tapped card's tag appears at the drop spot; a dragged card's tag
follows the finger and then stays at the drop spot for about a second, so a tag's LAST position is the drop spot.
Checked with recording.lessons on 8 of the bot's recordings (the run log holds every play's tile): 88% of 188
plays get a tile, 89% of those within one tile of the logged one (96% leaving out a dozen mis-paired plays).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

COLS, ROWS = 18, 32
# Tiles: the tag's name line minus the centre of the play's tile, on the bot's recordings (39 plays). x is -0.4 in the
# left lane and +0.3 in the right (the layout's width is a little off): 0 overall.
OFFSET = (0.0, -2.68)
TOWER_COLS, TOWER_ROWS = (4, 14), (5.1, 7.4, 22.9)  # princess towers' health labels: they flash like tags when hit
MIN_SECONDS, MAX_SECONDS = 0.3, 4.0  # a tag shows ~1.2 s after a tap, longer while a card is dragged
LONE_SECONDS = 0.6  # a tag never seen with its level line must last this long: spell flashes and popups don't
GAP = 0.5  # s a tag may vanish (covered by a spell, broken up while fading) and still be the same tag
REACH = 80  # px (540 wide) a dragged tag may move between two frames


OUTLINED = 0.5  # share of a line's white pixels within 2 px of a dark outline: tags 0.7-0.95; health numbers on bars,
# snow, frost and spell glow 0.03-0.4 (bot recordings and the video pilot)


def text_lines(frame, arena):
    """White outlined text lines over the arena: [(cx, cy, w, h)] in pixels. White = HSV S <= 40, V >= 215; the game
    draws tag letters with a thick dark outline, which white effects and health numbers on bars don't have."""
    h = frame.shape[0]
    top, bottom = (min(h, max(0, round(arena.to_frame(0, a)[1] * h))) for a in (0.0, 1.0))
    hsv = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 215), (179, 40, 255)) > 0
    near_dark = cv2.dilate((hsv[..., 2] < 90).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    joined = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = []
    for x, y, w, lh, _ in stats[1:]:
        box = white[y:y + lh, x:x + w]
        if w >= 15 and 8 <= lh <= 30 and box.mean() > 0.2                 and (box & near_dark[y:y + lh, x:x + w]).sum() >= OUTLINED * box.sum():
            out.append((x + w / 2, y + top + lh / 2, w, lh))
    return out


def tag_tile(px, py, shape, arena):
    """A tag's name-line centre (pixels) -> the play's tile (x, y), OFFSET removed; None off the arena."""
    ax, ay = arena.to_arena(px, py, shape)
    x, y = ax * COLS - OFFSET[0] - 0.5, ay * ROWS - OFFSET[1] - 0.5
    if not (-0.5 <= x < COLS - 0.5 and -0.5 <= y < ROWS - 0.5):
        return None
    return int(round(x)), int(round(y))


def find_tags(frame, arena):
    """-> [(px, py, paired)] name-line centres of the tags in this frame: a white line >= 30 px wide that is not the
    "lvl.N" line under another one, and not at a princess tower's health label; paired = its level line is below it
    (the level line often vanishes over a tower's pale stone). Steady labels are dropped per clip by StaticSpots."""
    lines = text_lines(frame, arena)
    out = []
    for cx, cy, w, _ in lines:
        if w < 30 or any(abs(ax - cx) < (aw + w) / 2 and 8 < cy - ay < 30 for ax, ay, aw, _ in lines):
            continue  # a line overlapping one right above it: the level line (the name above may be in pieces)
        paired = any(abs(bx - cx) < (bw + w) / 2 and 8 < by - cy < 30 for bx, by, bw, _ in lines)
        ax, ay = arena.to_arena(cx, cy, frame.shape)
        if min(abs(ax * COLS - c) for c in TOWER_COLS) <= 1.2 and min(abs(ay * ROWS - r) for r in TOWER_ROWS) <= 0.7:
            continue
        out.append((cx, cy, paired))
    return out


class StaticSpots:
    """Where white text sits for much of a clip (tower and king health labels, overlays): tags there are labels that
    flickered. add() every frame's find_tags points, then static(point) at the end."""
    CELL, SHARE = 12, 0.2  # px; share of frames

    def __init__(self):
        self.frames, self.cells = 0, {}

    def add(self, points):
        self.frames += 1
        for x, y, *_ in points:
            key = (round(x / self.CELL), round(y / self.CELL))
            self.cells[key] = self.cells.get(key, 0) + 1

    def static(self, point):
        cx, cy = round(point[0] / self.CELL), round(point[1] / self.CELL)
        seen = max(self.cells.get((cx + dx, cy + dy), 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        return seen > self.SHARE * max(1, self.frames)


@dataclass
class Tag:
    start: float  # s, first seen
    end: float  # s, last seen
    first: tuple  # (px, py) where it appeared
    last: tuple  # (px, py) where it was last seen
    path: list = field(default_factory=list)  # every (px, py) it was seen at
    paired: bool = False  # seen with its level line at least once

    @property
    def spot(self):
        """The drop spot: the median of its last 5 positions (a dragged tag rests there; a fading one breaks up)."""
        return tuple(float(v) for v in np.median(np.array((self.path or [self.last])[-5:]), 0))


class TagTracker:
    """Per-frame tags -> appearances. update(t, points) returns the tags that just ended; flush() the rest."""

    def __init__(self):
        self.live = []

    def update(self, t, points):
        """points: find_tags output, (px, py, paired); plain (px, py) counts as paired."""
        for px, py, *rest in points:
            p, paired = (px, py), bool(rest[0]) if rest else True
            near = [g for g in self.live
                    if g.end < t and t - g.end <= GAP and abs(g.last[0] - p[0]) + abs(g.last[1] - p[1]) <= REACH]
            if near:
                g = min(near, key=lambda g: abs(g.last[0] - p[0]) + abs(g.last[1] - p[1]))
                g.end, g.last, g.paired = t, p, g.paired or paired
                g.path.append(p)
            else:
                self.live.append(Tag(t, t, p, p, [p], paired))
        done = [g for g in self.live if t - g.end > GAP]
        self.live = [g for g in self.live if t - g.end <= GAP]
        return [g for g in done if self._real(g)]

    def flush(self):
        done, self.live = self.live, []
        return [g for g in done if self._real(g)]

    @staticmethod
    def _real(g):
        return (MIN_SECONDS if g.paired else LONE_SECONDS) <= g.end - g.start <= MAX_SECONDS
