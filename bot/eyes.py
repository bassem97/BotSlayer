"""What the bot sees: one frame -> State (which screen; in a battle: hand, next card, elixir)."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from bot.brain import COLS, ROWS
from src.vision.elixir_detector import ElixirDetector
from src.vision.ui_regions import ArenaCalibration, UIRegions, crop, match_hud_visible

TEMPLATES = Path(__file__).with_name("templates")
MATCH = 0.8  # template score for "this button is on screen" (own screen >= 0.9, others < 0.8, Task 1)
OUR_HALF_FROM = 0.47  # arena y where enemy troops count as attacking: our half plus the bridges
MIN_MARK = 18  # px (540-wide frame): smaller red specks are effects, and our own deploy stopwatch is 15-16


@dataclass
class State:
    screen: str  # "battle", "menu" (Battle button), "button" (OK and friends), "other"
    hand: list = field(default_factory=list)  # 4 card names; None = unsure or empty slot
    next_card: str | None = None
    elixir: float | None = None
    button: tuple | None = None  # frame-normalized centre of the recognised button
    name: str | None = None  # which template matched
    threats: list = field(default_factory=list)  # enemy troops on our half: (tile x, tile y, units)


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
        self.arena = ArenaCalibration(cfg["arena"])

    def _magenta(self, frame, box):
        return cv2.inRange(cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2HSV), self.low, self.high).mean() / 255

    def _threats(self, f):
        """Enemy troops on our half from their red health bars and level badges (ours are blue): [(tile x, tile y,
        units)], nearest our king first. Markers within 2 tiles are one group (a swarm); a troop stands a tile below
        its marker. Checked on a live match: its attacks and a swarm found, no marks when none were over."""
        h = f.shape[0]
        top, bottom = (min(h, max(0, round(self.arena.to_frame(0, a)[1] * h))) for a in (OUR_HALF_FROM, 1.0))
        hsv = cv2.cvtColor(f[top:bottom], cv2.COLOR_BGR2HSV)
        # Deep red only: enemy markers measured at hue 172-177 and 3-5; our deploy stopwatch and the Sudden Death
        # letters are orange-red (6-8).
        red = cv2.inRange(hsv, (0, 150, 120), (4, 255, 255)) | cv2.inRange(hsv, (170, 150, 120), (179, 255, 255))
        _, _, stats, centres = cv2.connectedComponentsWithStats(red)
        groups = []  # [sum x, sum y, count] in tiles
        for (cx, cy), area in zip(centres[1:], stats[1:, cv2.CC_STAT_AREA]):
            if area < MIN_MARK:
                continue
            ax, ay = self.arena.to_arena(cx, cy + top, f.shape)
            tx, ty = ax * COLS, ay * ROWS
            if not 0.5 <= tx <= COLS - 0.5:  # the arena walls: red flashes at Sudden Death, never a troop
                continue
            for g in groups:
                if abs(g[0] / g[2] - tx) <= 2 and abs(g[1] / g[2] - ty) <= 2:
                    g[0], g[1], g[2] = g[0] + tx, g[1] + ty, g[2] + 1
                    break
            else:
                groups.append([tx, ty, 1])
        threats = [(min(COLS - 1, int(sx / k)), min(ROWS - 1, int(sy / k) + 1), k) for sx, sy, k in groups]
        return sorted(threats, key=lambda th: -th[1])

    def read(self, frame):
        f = cv2.resize(frame, (self.width, round(frame.shape[0] * self.width / frame.shape[1])))
        if f.std() < 5:  # blank: minimised window, black loading frame
            return State("other")
        if match_hud_visible(f, self.low, self.high) and self._magenta(f, self.drop) >= 0.3:
            labels = [label for label, _ in self.detector.classify(self.ui.get_card_regions(f))]
            if any(labels):  # chest openings have a magenta floor under the drop spot too, but no cards
                return State("battle", hand=labels[:4], next_card=labels[4],
                             elixir=self.elixir.estimate(self.ui.get_elixir_region(f)), threats=self._threats(f))
        for name, (tpl, kind) in self.templates.items():
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(f, tpl, cv2.TM_CCOEFF_NORMED))
            if score >= MATCH:
                th, tw = tpl.shape[:2]
                return State(kind, button=((x + tw / 2) / f.shape[1], (y + th / 2) / f.shape[0]), name=name)
        return State("other")
