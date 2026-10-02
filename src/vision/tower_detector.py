"""Tower up/destroyed status without a trained model.

Each tower patch is compared with how it looked at the start. A destroyed tower becomes rubble and stays
dissimilar; troops walking past or a spell landing only dip the similarity for a few seconds.
"""
import cv2
import numpy as np

from src.vision.ui_regions import crop, match_hud_visible


class TowerDetector:
    def __init__(self, arena, cfg, ui):  # settings["arena"], settings["ui"]
        self.arena = arena
        self.hud = (np.array(ui["elixir_hsv_low"], np.uint8), np.array(ui["elixir_hsv_high"], np.uint8))
        self.patch = cfg["tower_patch"]
        self.threshold = cfg["tower_similarity"]
        self.hold = cfg["tower_destroyed_after"]
        self.settle = cfg["tower_settle"]
        self.start = None
        self.refs = {}
        self.low_since = {}
        self.fell_at = {}  # tower -> time it started looking destroyed (status flips `hold` seconds later)
        self.status = {name: "unknown" for name in arena.towers}

    def _gray(self, frame, name):
        (x, y), (pw, ph) = self.arena.towers[name], self.patch
        box = (*self.arena.to_frame(x - pw / 2, y - ph / 2), *self.arena.to_frame(x + pw / 2, y + ph / 2))
        patch = crop(frame, box)
        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.size else None  # None: outside the frame

    def update(self, frame, t):
        """-> {tower name: "unknown" | "up" | "destroyed"}. References are stored on the first frame showing the arena."""
        # ponytail: a recording that starts with a tower already down reads that rubble as "up".
        if not self.refs:
            if not match_hud_visible(frame, *self.hud):  # loading / VS screen: the battle hasn't started
                return dict(self.status)
            self.start = t
            # A tower outside the frame (a video cut to the game can lose the enemy king) stays "unknown".
            self.refs = {name: patch for name in self.status if (patch := self._gray(frame, name)) is not None}
        for name, ref in self.refs.items():
            if self.status[name] == "destroyed":  # towers never come back; end screens can fake a match
                continue
            patch = self._gray(frame, name)
            score = cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)[0, 0]
            if score >= self.threshold:
                self.low_since.pop(name, None)
                self.status[name] = "up"
            elif t - self.low_since.setdefault(name, t) >= self.hold:
                # Too early for a tower to fall: the reference was covered. A king never falls while the battle
                # runs (its fall ends it): it woke up when a princess tower fell, and looks so from then on.
                if t - self.start < self.settle or name.endswith("_king"):
                    self.refs[name] = patch
                    self.low_since.pop(name, None)
                else:
                    self.status[name] = "destroyed"
                    self.fell_at[name] = self.low_since[name]
        return dict(self.status)
