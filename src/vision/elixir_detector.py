"""Elixir estimate from the elixir bar (V1: OpenCV pixel analysis)."""
import cv2
import numpy as np


class ElixirDetector:
    def __init__(self, cfg):  # settings["ui"]
        self.low = np.array(cfg["elixir_hsv_low"], np.uint8)
        self.high = np.array(cfg["elixir_hsv_high"], np.uint8)
        self.number = cfg.get("elixir_number", 0.0)  # share of the bar's left end the elixir count is drawn over

    def estimate(self, crop):
        """Elixir 0-10 (one decimal) from a crop of the bar, or None for an empty crop."""
        if crop.size == 0:
            return None
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), self.low, self.high)
        cols = np.flatnonzero(mask.mean(axis=0) > 127)  # columns that are mostly magenta
        gap = max(2, crop.shape[1] // 30)  # segment dividers are thinner than this; real gaps are wider
        if len(cols) == 0 or cols[0] > gap:
            return 0.0
        # The fill is a prefix of the bar broken only by dividers: its end is the first real gap, not a column count.
        # A gap that starts under the elixir count (live battles draw it on the bar) is the digit, not the end.
        breaks = [k for k in np.flatnonzero(np.diff(cols) > gap) if cols[k] >= self.number * crop.shape[1]]
        end = cols[breaks[0]] if len(breaks) else cols[-1]
        return round(10 * float(end + 1) / crop.shape[1], 1)
