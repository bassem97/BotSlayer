"""What the bot sees: one frame -> State (which screen; in a battle: hand, next card, elixir, units, threats,
towers)."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from bot.brain import COLS, ROWS, Threat
from bot.units import enrich
from src.vision.elixir_detector import ElixirDetector
from src.vision.tower_detector import TowerDetector
from src.vision.ui_regions import ArenaCalibration, UIRegions, crop, match_hud_visible

TEMPLATES = Path(__file__).with_name("templates")
MATCH = 0.8  # template score for "this button is on screen" (own screen >= 0.9, others < 0.8, Task 1)
COLOUR_DIFF = 30  # mean |patch - template| of a matched button: 3.6 on the menu, ~100 dimmed under a popup
OUR_HALF_FROM = 0.47  # arena y where enemy troops count as attacking: our half plus the bridges
TANK_BAR = 30  # px (540-wide frame): a health bar this long is a tank's (enemy Giant 33-40, small troops <= 15)
BAR_MAX = 60  # px: longer is scenery, not a bar (the river bank's dark line read as 70-240 px bars: false tanks)
WINNER = cv2.imread(str(TEMPLATES / "winner.png"), cv2.IMREAD_GRAYSCALE)  # "WINNER!" from a result screen
WINNER_MATCH = 0.8  # grey score: 0.99-1.00 on BlueStacks result screens, <= 0.55 on menus, Trophy Road, battles
AGAIN = cv2.imread(str(TEMPLATES / "play_again.png"))  # result screen's Play Again, left of OK (Sept 2026)
WINNER_WIN_BELOW = 0.3  # frame height: ours sits at 0.40, over our banner; the opponent's banner is above 0.3


@dataclass
class State:
    screen: str  # "battle", "menu" (Battle button), "button" (OK and friends), "other"
    hand: list = field(default_factory=list)  # 4 card names; None = unsure or empty slot
    next_card: str | None = None
    elixir: float | None = None
    button: tuple | None = None  # frame-normalized centre of the recognised button
    name: str | None = None  # which template matched
    threats: list = field(default_factory=list)  # enemy groups on our half: [Threat]
    units: list = field(default_factory=list)  # every troop and building seen: [Unit]; empty without the detector
    clocks: list = field(default_factory=list)  # deploy clocks seen, tiles: a play of theirs or ours, ~1.5 s each
    their_elixir: float | None = None  # what they hold at most, counted from their plays (bot.elixir); the loop sets it
    towers: dict = field(default_factory=dict)  # in a battle: {tower: "up" | "destroyed" | "unknown"}
    winner: str | None = None  # on the result screen: "win" | "loss"; None = no "WINNER!" found (yet, or a draw)
    again: tuple | None = None  # on the result screen: centre of Play Again (straight to the next match), if shown


def read_winner(f, tpl=WINNER):
    """Result screen (540 wide) -> "win" if "WINNER!" is over our banner (bottom), "loss" if over the opponent's
    (top), None if it isn't there. Grey match: the text's colour may differ for the opponent."""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    _, score, _, (_, y) = cv2.minMaxLoc(cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED))
    if score < WINNER_MATCH:
        return None
    return "win" if (y + tpl.shape[0] / 2) / f.shape[0] > WINNER_WIN_BELOW else "loss"


def load_templates(folder=TEMPLATES):
    """screens.yaml: {name: {file, kind}} -> {name: (image, kind)}."""
    spec = yaml.safe_load((Path(folder) / "screens.yaml").read_text(encoding="utf-8"))
    return {name: (cv2.imread(str(Path(folder) / s["file"])), s["kind"]) for name, s in spec.items()}


class Eyes:
    def __init__(self, cfg, detector, templates, width=540, units=None):
        self.ui, self.elixir = UIRegions(cfg["ui"]), ElixirDetector(cfg["ui"])
        self.units = units if units is not None and units.ready else None  # a UnitEyes with weights, else badges
        self.low, self.high = (np.array(cfg["ui"][k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
        self.detector, self.templates, self.width = detector, templates, width
        # The big elixir drop left of the bar: magenta in every battle frame (0.60 of the box on BlueStacks), absent
        # from menus and card reveals (<= 0.01), which can still show enough magenta icons to pass match_hud_visible.
        x1, y1, _, y2 = cfg["ui"]["friendly"]["elixir"]
        self.drop = [max(0.0, x1 - 0.08), y1 - 0.01, x1, y2 + 0.01]
        self.arena = ArenaCalibration(cfg["arena"])
        self.cfg = cfg
        self.new_battle()

    def new_battle(self):
        """Towers are read against how they looked at the start of the battle (src/vision/tower_detector.py): a new
        battle needs new references. Checked on 3 BlueStacks recordings: the tower that fell, when it fell."""
        self.towers = TowerDetector(self.arena, self.cfg["arena"], self.cfg["ui"])

    def _magenta(self, frame, box):
        return cv2.inRange(cv2.cvtColor(crop(frame, box), cv2.COLOR_BGR2HSV), self.low, self.high).mean() / 255

    def _threats(self, f):
        """Enemy troops on our half, one per red level badge with a white number (ours are blue): [(tile x, tile y,
        troops, tank)], nearest our king first. Badges within 2 tiles are one group; a troop stands a tile below its
        badge; tank = a health bar of TANK_BAR px or more (bars show once a troop is hit). Checked on live matches:
        attacks, a swarm and an enemy Giant found; our Giant's red belt, our stopwatch, Sudden Death and wall flashes
        ignored."""
        h = f.shape[0]
        top, bottom = (min(h, max(0, round(self.arena.to_frame(0, a)[1] * h))) for a in (OUR_HALF_FROM, 1.0))
        hsv = cv2.cvtColor(f[top:bottom], cv2.COLOR_BGR2HSV)
        # Deep red only: enemy badges measured at hue 172-177 and 3-5; our stopwatch and Sudden Death are 6-8.
        red = cv2.inRange(hsv, (0, 150, 120), (4, 255, 255)) | cv2.inRange(hsv, (170, 150, 120), (179, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 200), (179, 70, 255)) > 0
        bar_px = (red > 0) | (hsv[..., 2] <= 90)  # a health bar: red where full, dark where lost
        _, _, stats, _ = cv2.connectedComponentsWithStats(red)
        groups = []  # [sum x, sum y, troops, tank] in tiles
        for x, y, w, bh, area in stats[1:]:
            if not 8 <= bh <= 20 or area < 25 or white[y:y + bh, x:x + min(w, bh + 2)].sum() < 4:
                continue  # no white number: a belt, a flash, text
            runs = [int(np.argmin(np.append(bar_px[row, x + bh:], False))) for row in range(y, y + bh)]
            bar = max((r for r in runs if r <= BAR_MAX), default=0)  # shadow rows drop out
            ax, ay = self.arena.to_arena(x + bh / 2, y + bh / 2 + top, f.shape)  # the badge, not badge + bar
            tx, ty = ax * COLS, ay * ROWS
            if not 0.5 <= tx <= COLS - 0.5:  # the arena walls
                continue
            for g in groups:
                if abs(g[0] / g[2] - tx) <= 2 and abs(g[1] / g[2] - ty) <= 2:
                    g[0], g[1], g[2], g[3] = g[0] + tx, g[1] + ty, g[2] + 1, g[3] or bar >= TANK_BAR
                    break
            else:
                groups.append([tx, ty, 1, bar >= TANK_BAR])
        threats = [Threat(min(COLS - 1, int(sx / k)), min(ROWS - 1, int(sy / k) + 1), k, tank)
                   for sx, sy, k, tank in groups]
        return sorted(threats, key=lambda th: -th[1])

    def read(self, frame, t=0.0):
        f = cv2.resize(frame, (self.width, round(frame.shape[0] * self.width / frame.shape[1])))
        if f.std() < 5:  # blank: minimised window, black loading frame
            return State("other")
        if match_hud_visible(f, self.low, self.high) and self._magenta(f, self.drop) >= 0.3:
            labels = [label for label, _ in self.detector.classify(self.ui.get_card_regions(f))]
            if any(labels):  # chest openings have a magenta floor under the drop spot too, but no cards
                units = self.units.units(f, self.arena) if self.units else []
                return State("battle", hand=labels[:4], next_card=labels[4],
                             elixir=self.elixir.estimate(self.ui.get_elixir_region(f)),
                             threats=enrich(self._threats(f), units), units=units,
                             clocks=self.units.clocks if self.units else [], towers=self.towers.update(f, t))
        for name, (tpl, kind) in self.templates.items():
            if button := find(f, tpl):
                result = name == "ok_result"
                return State(kind, button=button, name=name, winner=read_winner(f) if result else None,
                             again=find(f, AGAIN) if result else None)
        return State("other")


def find(f, tpl):
    """Frame-normalized centre of the button `tpl` on f, or None."""
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(f, tpl, cv2.TM_CCOEFF_NORMED))
    th, tw = tpl.shape[:2]
    # The score ignores uniform dimming: a popup over the menu still scores 0.99 for its Battle button.
    if score >= MATCH and np.abs(f[y:y + th, x:x + tw].astype(int) - tpl).mean() < COLOUR_DIFF:
        return (x + tw / 2) / f.shape[1], (y + th / 2) / f.shape[0]
    return None
