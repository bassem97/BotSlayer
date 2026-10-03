"""Units on the arena. The troop detector (models/units/best.pt, trained on wty-yy's Clash-Royale-Detection-Dataset:
201 classes, every troop, building, spell effect, tower and HUD element boxed) finds them; the side model
(models/sides/best.pt, a 48 px crop classifier) says whose each one is. Units -> the threats the brains defend
against: enemy groups on our half, with air/ground and tank known, which the level-badge finder can't tell."""
from collections import namedtuple

import cv2

from bot.brain import COLS, ROWS, Threat

# Tile x, y of its feet (the box's bottom centre); vx, vy: tiles/s it walked over the last second (with_velocity),
# None when not measured.
Unit = namedtuple("Unit", "name x y ours air tank vx vy", defaults=(None, None))
TRACK = (0.6, 1.6)  # s back: the look an enemy unit's velocity is measured against (tiles are whole: over ~1 s)
REACH = 2.5  # tiles/s: no troop walks faster (official speeds: 120 = 2 tiles/s, the fastest); plus a tile of slack
ATTACK_ROW = 15  # first row where an enemy troop counts as attacking: our half plus the bridges (eyes.OUR_HALF_FROM)
GROUP = 2  # tiles: units this close are one group
SIDES_MIN_CONF = 0.55  # below it the side comes from the half of the arena the unit stands on
# The dataset's frames show this part of the arena (arena coordinates: x0, y0, x1, y1), stretched to DATASET_SIZE:
# the side walls cut, top of the enemy king to the bottom of ours, no card bar. Fitted on the six towers the
# detector finds (a BlueStacks battle: all within 0.003 of the dataset's median tower centres). A whole frame
# instead (card bar and all) finds almost no troops.
DATASET_VIEW = (0.048, 0.0, 0.949, 0.993)
DATASET_SIZE = (568, 896)  # w, h

# Detector classes that aren't a troop or building: towers and their bars, HUD, spell effects, deploy pads.
NOT_A_UNIT = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "dagger-duchess-tower-bar",
              "tower-bar", "king-tower-bar", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected",
              "skeleton-king-bar", "zap", "giant-snowball", "rage", "the-log", "arrows", "earthquake", "clone",
              "tornado", "dirt", "fireball", "bomb", "freeze", "poison", "lightning", "rocket", "graveyard", "mirror",
              "axe", "goblin-ball", "skeleton-king-skill", "tesla-evolution-shock", "evolution-symbol",
              "ice-spirit-evolution-symbol", "zap-evolution", "barbarian-barrel", "goblin-barrel", "royal-delivery",
              "pad_belong"}
AIR = {"minion", "bat", "bat-evolution", "mega-minion", "balloon", "baby-dragon", "inferno-dragon", "electro-dragon",
       "skeleton-dragon", "lava-hound", "lava-pup", "flying-machine", "phoenix-big", "phoenix-small",
       "skeleton-barrel"}
TANKS = {"giant", "golem", "royal-giant", "royal-giant-evolution", "pekka", "mega-knight", "electro-giant",
         "lava-hound", "giant-skeleton", "goblin-giant", "elixir-golem-big"}
# Class -> card where "hog-rider" -> "Hog Rider" (or + "s", or P.E.K.K.A) doesn't give it: parts and split forms.
CARD = {"elixir-golem-big": "Elixir Golem", "elixir-golem-mid": "Elixir Golem", "elixir-golem-small": "Elixir Golem",
        "goblin-brawler": "Goblin Cage", "zappy": "Zappies", "phoenix-big": "Phoenix", "phoenix-small": "Phoenix",
        "phoenix-egg": "Phoenix", "hog": "Hog Rider", "rascal-boy": "Rascals", "rascal-girl": "Rascals",
        "x-bow": "X-Bow", "lava-pup": "Lava Hound", "golemite": "Golem", "little-prince": "Little Prince",
        "royal-guardian": "Little Prince"}


def card_name(cls, cards):
    """Detector class -> its card's name in `cards` (evolutions and parts to their card); the class itself if none."""
    cls = cls.removesuffix("-evolution")
    if cls in CARD:
        return CARD[cls]
    plain = cls.replace("-", " ").title().replace("Pekka", "P.E.K.K.A")
    return next((c for c in (plain, plain + "s") if c in cards), cls)


def with_velocity(units, looks, t):
    """`units` seen at `t`, each enemy one with the velocity (vx, vy, tiles/s) from the nearest of its name in the
    oldest of `looks` ([(t, units)]) TRACK s back, within its REACH; mismatched, unseen then, or ours: None."""
    back = [(lt, us) for lt, us in looks if TRACK[0] <= t - lt <= TRACK[1]]
    if not back:
        return list(units)
    lt, then = min(back, key=lambda look: look[0])
    dt, out = t - lt, []
    for u in units:
        near = [p for p in then if not p.ours and p.name == u.name and abs(p.x - u.x) + abs(p.y - u.y) <= REACH * dt + 1]
        p = min(near, key=lambda p: abs(p.x - u.x) + abs(p.y - u.y), default=None)
        out.append(u if u.ours or p is None else u._replace(vx=(u.x - p.x) / dt, vy=(u.y - p.y) / dt))
    return out


class UnitEyes:
    """Detector + side model -> units on a frame. Not `ready` until the detector's weights exist; the eyes then keep
    the level-badge finder."""

    def __init__(self, detector, sides, cards):
        self.detector, self.sides = detector, sides
        names = detector.names
        self.names = {i: card_name(n, cards) for i, n in names.items()}
        self.skip = {i for i, n in names.items() if n in NOT_A_UNIT or n.startswith("pad_")}
        self.clock = {i for i, n in names.items() if n == "clock"}
        self.clocks = []  # the deploy clocks on the last frame: (x, y, theirs), a tile each; theirs when red
        self.air = {i for i, n in names.items() if n in AIR}
        self.tank = {i for i, n in names.items() if n in TANKS}

    @property
    def ready(self):
        return self.detector.model is not None

    def units(self, f, arena):
        """Frame -> [Unit], each at its box's bottom centre (where a troop stands). Detected on the DATASET_VIEW part
        of the frame, framed as the detector was trained; side from the side model on the same view, else from the
        half it stands on."""
        v = view(f, arena)
        d = self.detector.detect(v)
        boxes = [(xyxy, int(c)) for xyxy, c in zip(d.xyxy, d.class_id) if int(c) not in self.skip]
        self.clocks = [(*self._tile((x1 + x2) / 2, (y1 + y2) / 2), clock_theirs(v, (x1, y1, x2, y2)))
                       for (x1, y1, x2, y2), c in zip(d.xyxy, d.class_id) if int(c) in self.clock]
        crops = [v[int(y1):int(y2) + 1, int(x1):int(x2) + 1] for (x1, y1, x2, y2), _ in boxes]
        sides = self.sides.classify([c if c.size else v[:1, :1] for c in crops]) if crops else []
        (vx0, vy0, vx1, vy1), (w, h) = DATASET_VIEW, DATASET_SIZE
        units = []
        for ((x1, y1, x2, y2), c), (side, _) in zip(boxes, sides):
            ay = vy0 + y2 / h * (vy1 - vy0)
            x, y = self._tile((x1 + x2) / 2, y2)
            units.append(Unit(self.names[c], x, y, bool(ay >= 0.5) if side is None else side == "ours",
                              c in self.air, c in self.tank))
        return units

    @staticmethod
    def _tile(vx, vy):
        """A point of the view (pixels) -> the tile it is on."""
        (vx0, vy0, vx1, vy1), (w, h) = DATASET_VIEW, DATASET_SIZE
        ax, ay = vx0 + vx / w * (vx1 - vx0), vy0 + vy / h * (vy1 - vy0)
        return min(COLS - 1, max(0, int(ax * COLS))), min(ROWS - 1, max(0, int(ay * ROWS)))


def clock_theirs(v, xyxy):
    """A deploy clock's box on the view -> True when the deploy is theirs: their clock face is red, ours blue
    (measured on the bot's recordings: red minus blue -86 to -23 on ours, +22 to +180 on theirs)."""
    x1, y1, x2, y2 = xyxy
    cx, cy, qw, qh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    face = v[max(0, int(cy - qh)):int(cy + qh) + 1, max(0, int(cx - qw)):int(cx + qw) + 1]
    if not face.size:
        return False
    b, _, r = face.reshape(-1, 3).mean(0)
    return bool(r > b)


def view(f, arena):
    """The DATASET_VIEW part of a frame at DATASET_SIZE (black where it runs off the frame)."""
    h, w = f.shape[:2]
    (x0, y0), (x1, y1) = (arena.to_frame(*DATASET_VIEW[:2]), arena.to_frame(*DATASET_VIEW[2:]))
    x0, x1, y0, y1 = round(x0 * w), round(x1 * w), round(y0 * h), round(y1 * h)
    pad = cv2.copyMakeBorder(f, max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w), cv2.BORDER_CONSTANT)
    top, left = max(0, y0), max(0, x0)
    return cv2.resize(pad[top:top + y1 - y0, left:left + x1 - x0], DATASET_SIZE, interpolation=cv2.INTER_AREA)


def enrich(badge_threats, units):
    """The level-badge finder's threats, with what the detector knows about the enemy units near each (within GROUP
    tiles): air when every one of them flies, tank when one is. The live bot uses this: on BlueStacks' arena the
    detector sees towers and bars well but most troops below its confidence cut (0.26-0.40 on a Log Bait battle),
    while the badges find every troop, so they keep deciding where the threats are."""
    enemy = [u for u in units if not u.ours]
    out = []
    for th in badge_threats:
        near = [u for u in enemy if abs(u.x - th.x) <= GROUP and abs(u.y - th.y) <= GROUP]
        out.append(th._replace(air=bool(near) and all(u.air for u in near), tank=th.tank or any(u.tank for u in near)))
    return out


def threats(units, from_row=ATTACK_ROW):
    """Enemy units from `from_row` down, grouped within GROUP tiles -> [Threat], nearest our king first. A group is
    air when every troop in it flies (a Log can't hit it), a tank group when one of them is a tank. For footage the
    detector reads well (the YouTube clips); the live bot uses enrich() until it is tuned on BlueStacks frames."""
    groups = []  # [sum x, sum y, n, tank, air]
    for u in units:
        if u.ours or u.y < from_row:
            continue
        for g in groups:
            if abs(g[0] / g[2] - u.x) <= GROUP and abs(g[1] / g[2] - u.y) <= GROUP:
                g[0], g[1], g[2], g[3], g[4] = g[0] + u.x, g[1] + u.y, g[2] + 1, g[3] or u.tank, g[4] and u.air
                break
        else:
            groups.append([u.x, u.y, 1, u.tank, u.air])
    return sorted((Threat(int(sx / n), int(sy / n), n, tank, air) for sx, sy, n, tank, air in groups),
                  key=lambda th: -th.y)
