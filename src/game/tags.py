"""Name tags the game shows over the arena where a card is placed ("Knight" / "lvl.3"): where each play landed.

Only the recording player's plays get a tag. A tapped card's tag appears at the drop spot; a dragged card's tag
follows the finger and then stays at the drop spot for about a second, so a tag's LAST position is the drop spot.
Measured on the bot's own recordings (run logs give every play's tile): found for 81% of plays, 92% within one tile.
"""
from dataclasses import dataclass

import cv2

COLS, ROWS = 18, 32
OFFSET = (-0.36, -2.68)  # tiles: the tag's name line minus the centre of the play's tile (bot recordings, 39 plays)
TOWER_COLS, TOWER_ROWS = (4, 14), (5.1, 7.4, 22.9)  # princess towers' health labels: they flash like tags when hit
MIN_SECONDS, MAX_SECONDS = 0.3, 4.0  # a tag shows ~1.2 s after a tap, longer while a card is dragged
GAP = 0.25  # s a tag may vanish (covered by a spell) and still be the same tag
REACH = 80  # px (540 wide) a dragged tag may move between two frames


def text_lines(frame, arena):
    """White text lines over the arena: [(cx, cy, w, h)] in pixels. White = HSV S <= 40, V >= 215."""
    h = frame.shape[0]
    top, bottom = (min(h, max(0, round(arena.to_frame(0, a)[1] * h))) for a in (0.0, 1.0))
    hsv = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 215), (179, 40, 255))
    joined = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    return [(x + w / 2, y + top + lh / 2, w, lh) for x, y, w, lh, _ in stats[1:]
            if w >= 15 and 8 <= lh <= 30 and white[y:y + lh, x:x + w].mean() / 255 > 0.2]


def tag_tile(px, py, shape, arena):
    """A tag's name-line centre (pixels) -> the play's tile (x, y), OFFSET removed; None off the arena."""
    ax, ay = arena.to_arena(px, py, shape)
    x, y = ax * COLS - OFFSET[0] - 0.5, ay * ROWS - OFFSET[1] - 0.5
    if not (-0.5 <= x < COLS - 0.5 and -0.5 <= y < ROWS - 0.5):
        return None
    return int(round(x)), int(round(y))


def find_tags(frame, arena):
    """-> [(px, py)] name-line centres of the tags in this frame: a line >= 30 px wide with a shorter line centred
    right below it ("lvl.N"), not at a princess tower's health label."""
    lines = text_lines(frame, arena)
    out = []
    for cx, cy, w, _ in lines:
        if w < 30 or not any(abs(bx - cx) < 20 and 8 < by - cy < 30 and bw < w for bx, by, bw, _ in lines):
            continue
        ax, ay = arena.to_arena(cx, cy, frame.shape)
        if min(abs(ax * COLS - c) for c in TOWER_COLS) <= 1.2 and min(abs(ay * ROWS - r) for r in TOWER_ROWS) <= 0.7:
            continue
        out.append((cx, cy))
    return out


@dataclass
class Tag:
    start: float  # s, first seen
    end: float  # s, last seen
    first: tuple  # (px, py) where it appeared
    last: tuple  # (px, py) where it was last seen: the drop spot


class TagTracker:
    """Per-frame tags -> appearances. update(t, points) returns the tags that just ended; flush() the rest."""

    def __init__(self):
        self.live = []

    def update(self, t, points):
        for p in points:
            near = [g for g in self.live
                    if g.end < t and t - g.end <= GAP and abs(g.last[0] - p[0]) + abs(g.last[1] - p[1]) <= REACH]
            if near:
                g = min(near, key=lambda g: abs(g.last[0] - p[0]) + abs(g.last[1] - p[1]))
                g.end, g.last = t, p
            else:
                self.live.append(Tag(t, t, p, p))
        done = [g for g in self.live if t - g.end > GAP]
        self.live = [g for g in self.live if t - g.end <= GAP]
        return [g for g in done if MIN_SECONDS <= g.end - g.start <= MAX_SECONDS]

    def flush(self):
        done, self.live = self.live, []
        return [g for g in done if MIN_SECONDS <= g.end - g.start <= MAX_SECONDS]
