"""Where things are on screen: fixed UI crops and the arena coordinate system."""
import math

import cv2
import numpy as np

ARENA_TILES = (18, 32)  # the arena grid is 18 tiles wide, 32 tall


def crop(frame, box):
    """Crop a frame-normalized [x1, y1, x2, y2] box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    return frame[round(y1 * h):round(y2 * h), round(x1 * w):round(x2 * w)]


def tile_distance(a, b):
    """Distance in arena tiles between two arena-normalized (x, y) points."""
    return math.hypot((a[0] - b[0]) * ARENA_TILES[0], (a[1] - b[1]) * ARENA_TILES[1])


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
        self.river_low = np.array(cfg["river_hsv_low"], np.uint8)
        self.river_high = np.array(cfg["river_hsv_high"], np.uint8)

    def detect_river(self, frame):
        """Frame-normalized y of the river centre, or None if no water band is visible."""
        h = frame.shape[0]
        y1, y2 = round(self.top * h), round(self.bottom * h)
        hsv = cv2.cvtColor(frame[y1:y2], cv2.COLOR_BGR2HSV)
        rows = cv2.inRange(hsv, self.river_low, self.river_high).mean(axis=1) / 255
        k = max(1, h // 100)  # river is a few tiles thick; smooth so single blue rows don't win
        rows = np.convolve(rows, np.ones(k) / k, "same")
        i = int(rows.argmax())
        # Water spans the arena width except the two bridges, so a real river row is mostly blue.
        return (y1 + i) / h if rows[i] > 0.4 else None

    def calibrate(self, frames):
        """Re-centre the arena on the median detected river. Returns False (config box kept) if none found."""
        ys = [y for f in frames if (y := self.detect_river(f)) is not None]
        if not ys:
            return False
        # ponytail: only the vertical offset is detected; arena height/width come from config (fixed resolution).
        shift = float(np.median(ys)) - (self.top + self.bottom) / 2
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
