"""Where things are on screen: fixed UI crops and the arena coordinate system."""
import math

import cv2
import numpy as np

ARENA_TILES = (18, 32)  # the arena grid is 18 tiles wide, 32 tall


def crop(frame, box):
    """Crop a frame-normalized [x1, y1, x2, y2] box; the part of it inside the frame (fitted arena boxes may run off
    the frame's edge, and a negative index would wrap around)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in box)
    return frame[round(y1 * h):round(y2 * h), round(x1 * w):round(x2 * w)]


def tile_distance(a, b):
    """Distance in arena tiles between two arena-normalized (x, y) points."""
    return math.hypot((a[0] - b[0]) * ARENA_TILES[0], (a[1] - b[1]) * ARENA_TILES[1])


def match_hud_visible(frame, low, high):
    """The card panel is on screen: at least 8% of the rows in the bottom 20% are 4%+ elixir magenta. Measured
    10-100% during matches (elixir bar + card cost drops), under 3% on menus, VS and result screens, purple ones too.
    UI colours are the same on every map, so this tells a battle apart where the arena can't."""
    h = frame.shape[0]
    rows = cv2.inRange(cv2.cvtColor(frame[round(0.8 * h):], cv2.COLOR_BGR2HSV), low, high).mean(axis=1) / 255
    return (rows >= 0.04).mean() >= 0.08


class UIRegions:
    """Hand, next-card and elixir boxes per side. Our panel is always on screen; the opponent's only in replays."""

    def __init__(self, cfg):  # settings["ui"]
        self.boxes = {team: cfg[team] for team in ("friendly", "enemy") if team in cfg}
        self.teams = list(self.boxes)

    def get_hand_regions(self, frame, team="friendly"):
        return [crop(frame, b) for b in self.boxes[team]["hand"]]

    def get_next_card_region(self, frame, team="friendly"):
        return crop(frame, self.boxes[team]["next_card"])

    def get_elixir_region(self, frame, team="friendly"):
        return crop(frame, self.boxes[team]["elixir"])

    def get_card_regions(self, frame, team="friendly"):
        """4 hand slots + next card: the 5 crops the card classifier reads per side."""
        return self.get_hand_regions(frame, team) + [self.get_next_card_region(frame, team)]


class ArenaCalibration:
    """Arena box inside the frame; converts pixels <-> arena-normalized coords (x, y in 0..1).

    The arena is mirror-symmetric about the river, so the river is always y = 0.5, the bridges sit on it at
    `bridges_x`, and lanes split at x = 0.5. Calibration finds the river and re-centres the configured box on it.
    """

    def __init__(self, cfg):  # settings["arena"]
        self.left, self.top, self.right, self.bottom = cfg["box"]
        self.bridges_x = cfg["bridges_x"]
        self.towers = {name: tuple(p) for name, p in cfg["towers"].items()}

    def find_river(self, frames, search=0.06, span=0.18, min_score=0.1):
        """Frame-normalized y of the river, or None. Uses shapes, not colour: every map paints the river differently
        (water, pink, ice), but its lanes, bridges, tower spots and tiles mirror across the river on all of them. The
        river is the row the edges of the frames' median (troops erased) mirror best about, within `search` of the
        configured box's centre, comparing `span` of the frame height on each side.
        The river's place on screen is fixed per layout (maps change colours, not positions), so the box must be
        centred on it (recording.fit_layout does that) and the search only absorbs small crop differences. A wider
        search can land on our princess towers' row, 0.18 below the river: seen on an old-UI channel's grass map.
        Checked on 51 clips from every channel: on the river in all 50 battle clips; the teal finder it replaced
        found 17 and put 3 of those on teal ice."""
        # ponytail: lands ~0.008 of the frame height (a third of a tile) from the water's centre; add a fixed
        # correction if unit positions ever need it.
        grey = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]), 0).astype(np.float32)
        grey = cv2.GaussianBlur(grey, (3, 3), 0)
        edges = np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1)) + np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0))
        h, w = edges.shape
        edges = edges[:, round(0.04 * w):round(0.96 * w)]  # the arena's side walls sit outside the mirror
        d, mid = round(span * h), (self.top + self.bottom) / 2
        best, river = min_score, None
        for y in range(max(d, round((mid - search) * h)), min(h - d, round((mid + search) * h))):
            above, below = edges[y - d:y][::-1].ravel(), edges[y:y + d].ravel()  # row y-1-k faces row y+k
            above, below = above - above.mean(), below - below.mean()
            norm = math.sqrt(float((above * above).sum()) * float((below * below).sum()))
            if norm and (score := float((above * below).sum()) / norm) > best:  # a blank frame has no edges
                best, river = score, y / h
        return river

    def calibrate(self, frames):
        """Re-centre the arena on the river found in these frames. Returns False (config box kept) if none found."""
        river = self.find_river(frames)
        if river is None:
            return False
        # ponytail: only the vertical offset is detected; arena height/width come from config (fixed resolution).
        shift = river - (self.top + self.bottom) / 2
        self.top += shift
        self.bottom += shift
        return True

    def to_arena(self, px, py, shape):
        h, w = shape[:2]
        return (px / w - self.left) / (self.right - self.left), (py / h - self.top) / (self.bottom - self.top)

    def to_frame(self, x, y):
        """Arena-normalized -> frame-normalized."""
        return self.left + x * (self.right - self.left), self.top + y * (self.bottom - self.top)

    def to_pixels(self, x, y, shape):
        fx, fy = self.to_frame(x, y)
        return round(fx * shape[1]), round(fy * shape[0])

    @staticmethod
    def lane(x):
        return "left" if x < 0.5 else "right"

    @staticmethod
    def side(y):
        """Whose half of the arena a point is in."""
        return "friendly" if y > 0.5 else "enemy"
