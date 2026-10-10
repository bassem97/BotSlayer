"""What the bot sees: one frame -> State (which screen; in a battle: hand, next card, elixir, units, threats,
towers)."""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from bot.brain import COLS, ROWS, Threat
from bot.units import TRACK, enrich, with_velocity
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
# The enemy towers' HP numbers on the 540 x 960 BlueStacks frame (px): the box to look in, the x every number starts
# at (right of the level badge; the king's only shows once the king is hit), its row in DIGITS. A princess box has
# the digits' own rows: its bar flashes white under them when hit, and a light tower roof sits over them. The king's
# digits overlap its bar: a flash merges them into one blob, read as none.
HP_BOXES = {"enemy_left": ((104, 131, 165, 140), 112, 0),
            "enemy_king": ((235, 15, 310, 31), 258, 1),
            "enemy_right": ((387, 131, 450, 140), 395, 0)}
# Ours, on their blue bars (rows 3 of DIGITS: the enemy's templates read 636 as 535 and a full 1750 not at all).
OUR_HP_BOXES = {"friendly_left": ((104, 598, 160, 611), 112, 3), "friendly_right": ((387, 598, 443, 611), 396, 3)}
HP_ANCHOR = 3  # px: a number starting further than this from its x has lost its first digit: not read
HP_GAP = 3  # px between two digits of one number (0-2 measured); wider: a digit lost in the middle
GLYPH = 12  # px: a digit is scaled to this height and centred in a GLYPH x GLYPH square
DIGIT_H = (9, 14)  # px: a digit's height (9-13 in the boxes); the king tower's white trim is 8 or less
DIGIT_W = 9  # px: a digit's width (a 1 is 4-5); a blob twice as wide is two digits touching (the 58 of 1584)
HP_MATCH = 0.6  # correlation with the best digit template; below it the number is not read
DIGIT_S = 75  # the digits' most saturation (22-70 measured): the king tower's salmon trim (79-105) touches the last
# digit on some kings and cost it (2603 read as 260)
# 0-9 side by side, each the mean of its GLYPH-square masks in labelled numbers from BlueStacks battles (Sept 2026):
# row 0 the princess towers' HP (their boxes cut the digits' top and bottom rows), row 1 the king's (37 numbers
# between them), row 2 the match clock's (30 readings), row 3 our princess towers' (26 numbers read by eye; on 9
# unseen, 6 read right and 3 not at all, under the bar's white flash).
DIGITS = cv2.imread(str(TEMPLATES / "digits.png"), cv2.IMREAD_GRAYSCALE)
# The match clock on the 540 x 960 frame: its M:SS digits (white; they flash red over the last 30 s, not read) and
# the box's left edge, dark in normal time and pink in overtime.
CLOCK_BOX, CLOCK_EDGE = (458, 22, 534, 50), (446, 24, 454, 48)
CLOCK_H, CLOCK_W = (17, 25), 16  # px: its digits' height (19-22) and width (14-19; a 1 is 7-8)
OVERTIME_V = 120  # the edge's mean brightness: ~30 in normal time, ~200 in overtime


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
    named: bool = False  # the unit detector looked at this frame (then `units` empty means it saw none)
    clocks: list = field(default_factory=list)  # deploy clocks seen: (x, y, theirs: red), ~1.5 s each
    their_elixir: float | None = None  # what they hold, an estimate from their plays (bot.elixir); the loop sets it
    their_cards: dict = field(default_factory=dict)  # {card: their deploys named so} this battle; the loop sets it
    our_cards: dict = field(default_factory=dict)  # {card: when we last played it} this battle; the loop sets it
    towers: dict = field(default_factory=dict)  # in a battle: {tower: "up" | "destroyed" | "unknown"}
    tower_hp: dict = field(default_factory=dict)  # in a battle: {enemy tower: HP} for those read and trusted (TowerHP)
    tower_hit: dict = field(default_factory=dict)  # {enemy tower: when its trusted HP last went down}
    our_hp: dict = field(default_factory=dict)  # in a battle: {our princess tower: HP} read and trusted (TowerHP)
    their_level: int = None  # in a battle: their king tower's level (read_level), once read
    time_left: float | None = None  # in a battle: seconds on the match clock (MatchClock), None until it has read
    overtime: bool = False  # the clock is overtime's (crowns level: the first to take a tower wins)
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


def hp_glyphs(patch, height=DIGIT_H, width=DIGIT_W):
    """BGR patch -> [(x, mask)] for each digit, left to right: white blobs (the enemy's digits are pink-white) of a
    digit's height on one line; a blob as wide as k digits is cut at its k - 1 thinnest columns."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] >= 180) & (hsv[..., 1] <= DIGIT_S)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    blobs = sorted((s for s in stats[1:] if height[0] <= s[3] <= height[1]), key=lambda s: s[0])
    top = np.median([s[1] for s in blobs]) if blobs else 0
    glyphs = []
    for x, y, w, h, _ in blobs:
        if abs(y - top) > 3:  # not on the number's line
            continue
        g, k = m[y:y + h, x:x + w], max(1, round(w / width))
        cols = g.sum(0)
        cuts = [0] + [min(range(max(1, w * i // k - 2), min(w - 1, w * i // k + 3)), key=lambda c: cols[c])
                      for i in range(1, k)] + [w]
        glyphs += [(x + a, g[:, a:b]) for a, b in zip(cuts, cuts[1:])]
    return glyphs


def glyph_canvas(g):
    """A digit's mask -> GLYPH x GLYPH floats: scaled to GLYPH high, its width kept (a 1 stays thin), centred."""
    ys, xs = np.nonzero(g)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    w = max(1, min(GLYPH, round(g.shape[1] * GLYPH / g.shape[0])))
    canvas = np.zeros((GLYPH, GLYPH), np.float32)
    canvas[:, (GLYPH - w) // 2:(GLYPH - w) // 2 + w] = cv2.resize(g, (w, GLYPH), interpolation=cv2.INTER_AREA)
    return canvas


def read_digit(g, digits):
    """A digit's mask -> 0-9, or None when no template in `digits` (a row of DIGITS) correlates HP_MATCH or
    better."""
    c = glyph_canvas(g).ravel()
    c = c - c.mean()
    scores = []
    for d in range(10):
        t = digits[:, d * GLYPH:(d + 1) * GLYPH].ravel().astype(np.float32)
        t = t - t.mean()
        scores.append(float(c @ t) / (np.linalg.norm(c) * np.linalg.norm(t) + 1e-6))
    best = int(np.argmax(scores))
    return best if scores[best] >= HP_MATCH else None


LEVEL_DIGIT = (slice(26, 46), slice(261, 279))  # their king tower's level badge, the digit (540x960 frame)
LEVEL_MATCH = 0.55  # the digit's outline must overlap a known one this much (IoU): else unknown, never a guess


@lru_cache(maxsize=1)
def _level_digits():
    """bot/templates/levels/<n>.png: the dark outline of each digit seen on their king's badge (2 and 4 to 9 so far; 9 since 2026-10-10, when it read as 5 or 8:
    a level not among them reads unknown; crop one from a match to add it)."""
    return {int(p.stem): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in (TEMPLATES / "levels").glob("*.png")}


def read_level(f):
    """Their king tower's level, off its badge (a 540-wide frame) -> int, or None when it reads like no known digit."""
    dark = cv2.cvtColor(np.ascontiguousarray(f[LEVEL_DIGIT]), cv2.COLOR_BGR2GRAY) < 90
    scores = {n: (dark & t).sum() / max(1, (dark | t).sum()) for n, t in _level_digits().items()}
    best = max(scores, key=scores.get, default=None)
    return best if best is not None and scores[best] >= LEVEL_MATCH else None


def read_hp(f, boxes=HP_BOXES):
    """A 540-wide battle frame -> {enemy tower: its HP; None when no number is read: a king not yet hit, a fallen
    tower, a digit not recognised, one lost (the number off its start, or a gap inside it)}."""
    hp = {}
    for name, ((x1, y1, x2, y2), start, row) in boxes.items():
        hp[name] = None
        glyphs = [(x1 + x, g) for x, g in hp_glyphs(f[y1:y2, x1:x2])]
        if not glyphs or abs(glyphs[0][0] - start) > HP_ANCHOR:
            continue
        if any(xb - (xa + ga.shape[1]) > HP_GAP for (xa, ga), (xb, _) in zip(glyphs, glyphs[1:])):
            continue
        digits = [read_digit(g, DIGITS[row * GLYPH:(row + 1) * GLYPH]) for _, g in glyphs]
        if None not in digits:
            hp[name] = int("".join(map(str, digits)))
    return hp


class TowerHP:
    """What read_hp says that can be trusted: a number read the same for CONFIRM seconds (unread frames between don't
    count against it), or RECOVER seconds when it is a tower's first or more than BIG_DROP under the last trusted
    (a digit lost reads 10 times lower); never above the last trusted one: HP never comes back. A tower whose number
    has gone unread for STALE seconds is left out until it reads again: a fallen tower's number goes, and the tower
    detector takes 8 s to call the rubble. On 6 BlueStacks battles, a digit lost to a flash, a troop or the king's
    trim lasted a few frames."""
    CONFIRM, RECOVER, BIG_DROP, STALE = 0.4, 2.0, 700, 1.0  # s, s, HP (a Fireball and a Mini P.E.K.K.A hit: ~500), s

    def __init__(self):
        self.new_battle()

    def new_battle(self):
        self.hp, self.run, self.read_at = {}, {}, {}  # tower -> trusted HP; (value being read, since); last read
        self.hit = {}  # tower -> when its trusted HP last went down: something of ours is on it

    def update(self, readings, t):
        """{tower: HP or None} read at t -> {tower: trusted HP}, only towers with one, read in the last STALE s."""
        for tower, value in readings.items():
            if value is None:
                continue
            self.read_at[tower] = t
            trusted = self.hp.get(tower, float("inf"))
            if value > trusted:  # a misread: HP never comes back
                continue
            seen, since = self.run.get(tower, (None, t))
            if value == trusted:  # the trusted number still shows: whatever was read under it didn't hold
                self.run.pop(tower, None)
            elif seen != value:
                self.run[tower] = (value, t)
            elif t - since >= (self.RECOVER if trusted - value > self.BIG_DROP else self.CONFIRM):
                if tower in self.hp:
                    self.hit[tower] = t
                self.hp[tower] = value
        return {tower: hp for tower, hp in self.hp.items() if t - self.read_at[tower] <= self.STALE}


def read_clock(f):
    """A 540-wide battle frame -> (seconds left, overtime) off the match clock's M:SS, or None when it isn't read
    (red, covered, a digit not recognised)."""
    x1, y1, x2, y2 = CLOCK_BOX
    glyphs = hp_glyphs(f[y1:y2, x1:x2], CLOCK_H, CLOCK_W)  # the colon's dots are too small to count
    digits = [read_digit(g, DIGITS[2 * GLYPH:3 * GLYPH]) for _, g in glyphs]
    if len(digits) != 3 or None in digits or digits[1] > 5:
        return None
    ex1, ey1, ex2, ey2 = CLOCK_EDGE
    overtime = cv2.cvtColor(f[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2HSV)[..., 2].mean() > OVERTIME_V
    return 60 * digits[0] + 10 * digits[1] + digits[2], bool(overtime)


class MatchClock:
    """The match clock from read_clock: a reading counts once one read HOLD to 3 s before agrees with it (within
    AGREE, after the time between them), so a misread alone never does; between readings it runs down with the
    loop's own clock (the last 30 s flash red, unread)."""
    HOLD, AGREE = 0.5, 1.5  # s

    def __init__(self):
        self.new_battle()

    def new_battle(self):
        self.left, self.overtime, self.at, self.recent = None, False, None, []

    def update(self, reading, t):
        """(seconds, overtime) or None read at t -> (seconds left or None, overtime)."""
        if reading is not None:
            secs, overtime = reading
            self.recent = [r for r in self.recent if t - r[0] <= 3.0]
            if any(ot == overtime and t - rt >= self.HOLD and abs(rs - (t - rt) - secs) <= self.AGREE
                   for rt, rs, ot in self.recent):
                self.left, self.overtime, self.at = secs, overtime, t
            self.recent.append((t, secs, overtime))
        if self.left is None:
            return None, False
        return max(0.0, self.left - (t - self.at)), self.overtime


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
        self.hp, self.our_hp, self.clock = TowerHP(), TowerHP(), MatchClock()
        self.their_level = None  # read off their king's badge until it reads as a known digit
        self.looks = []  # [(t, units)] of the last TRACK s: how fast each enemy unit walks (units.with_velocity)

    def _their_level(self, f):
        if getattr(self, "their_level", None) is None:
            self.their_level = read_level(f)
        return self.their_level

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
                units = with_velocity(units, self.looks, t)
                self.looks = [(lt, us) for lt, us in self.looks if t - lt <= TRACK[1]] + [(t, units)]
                time_left, overtime = self.clock.update(read_clock(f), t)
                return State("battle", hand=labels[:4], next_card=labels[4],
                             elixir=self.elixir.estimate(self.ui.get_elixir_region(f)),
                             threats=enrich(self._threats(f), units), units=units,
                             clocks=self.units.clocks if self.units else [], towers=self.towers.update(f, t),
                             tower_hp=self.hp.update(read_hp(f), t), tower_hit=dict(self.hp.hit),
                             time_left=time_left, overtime=overtime, named=self.units is not None,
                             our_hp=self.our_hp.update(read_hp(f, OUR_HP_BOXES), t),
                             their_level=self._their_level(f))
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
