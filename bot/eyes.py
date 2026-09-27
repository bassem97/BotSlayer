"""What the bot sees: one frame -> State (which screen; in a battle: hand, next card, elixir)."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.vision.elixir_detector import ElixirDetector
from src.vision.ui_regions import UIRegions, crop, match_hud_visible

TEMPLATES = Path(__file__).with_name("templates")
MATCH = 0.8  # template score for "this button is on screen" (own screen >= 0.9, others < 0.8, Task 1)


@dataclass
class State:
    screen: str  # "battle", "menu" (Battle button), "button" (OK and friends), "other"
    hand: list = field(default_factory=list)  # 4 card names; None = unsure or empty slot
    next_card: str | None = None
    elixir: float | None = None
    button: tuple | None = None  # frame-normalized centre of the recognised button
    name: str | None = None  # which template matched


def load_templates(folder=TEMPLATES):
    """screens.yaml: {name: {file, kind}} -> {name: (image, kind)}."""
    spec = yaml.safe_load((Path(folder) / "screens.yaml").read_text(encoding="utf-8"))
    return {name: (cv2.imread(str(Path(folder) / s["file"])), s["kind"]) for name, s in spec.items()}


class Eyes:
    def __init__(self, cfg, detector, templates, width=540):
        self.ui, self.elixir = UIRegions(cfg["ui"]), ElixirDetector(cfg["ui"])
        self.low, self.high = (np.array(cfg["ui"][k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
        self.detector, self.templates, self.width = detector, templates, width
        # The big elixir drop left of the bar: magenta in every battle frame (0.60 of the box on BlueStacks), absent
        # from menus and card reveals (<= 0.01), which can still show enough magenta icons to pass match_hud_visible.
        x1, y1, _, y2 = cfg["ui"]["friendly"]["elixir"]
        self.drop = [max(0.0, x1 - 0.08), y1 - 0.01, x1, y2 + 0.01]

    def _magenta(self, frame, box):
        return cv2.inRange(cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2HSV), self.low, self.high).mean() / 255

    def read(self, frame):
        f = cv2.resize(frame, (self.width, round(frame.shape[0] * self.width / frame.shape[1])))
        if f.std() < 5:  # blank: minimised window, black loading frame
            return State("other")
        if match_hud_visible(f, self.low, self.high) and self._magenta(f, self.drop) >= 0.3:
            labels = [label for label, _ in self.detector.classify(self.ui.get_card_regions(f))]
            if any(labels):  # chest openings have a magenta floor under the drop spot too, but no cards
                return State("battle", hand=labels[:4], next_card=labels[4],
                             elixir=self.elixir.estimate(self.ui.get_elixir_region(f)))
        for name, (tpl, kind) in self.templates.items():
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(f, tpl, cv2.TM_CCOEFF_NORMED))
            if score >= MATCH:
                th, tw = tpl.shape[:2]
                return State(kind, button=((x + tw / 2) / f.shape[1], (y + th / 2) / f.shape[0]), name=name)
        return State("other")
