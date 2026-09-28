"""Units on the arena. The troop detector (models/units/best.pt, trained on wty-yy's Clash-Royale-Detection-Dataset:
201 classes, every troop, building, spell effect, tower and HUD element boxed) finds them; the side model
(models/sides/best.pt, a 48 px crop classifier) says whose each one is. Units -> the threats the brains defend
against: enemy groups on our half, with air/ground and tank known, which the level-badge finder can't tell."""
from collections import namedtuple

from bot.brain import COLS, ROWS, Threat

Unit = namedtuple("Unit", "name x y ours air tank")  # tile x, y of its feet (the box's bottom centre)
ATTACK_ROW = 15  # first row where an enemy troop counts as attacking: our half plus the bridges (eyes.OUR_HALF_FROM)
GROUP = 2  # tiles: units this close are one group
SIDES_MIN_CONF = 0.55  # below it the side comes from the half of the arena the unit stands on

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


class UnitEyes:
    """Detector + side model -> units on a frame. Not `ready` until the detector's weights exist; the eyes then keep
    the level-badge finder."""

    def __init__(self, detector, sides, cards):
        self.detector, self.sides = detector, sides
        names = detector.names
        self.names = {i: card_name(n, cards) for i, n in names.items()}
        self.skip = {i for i, n in names.items() if n in NOT_A_UNIT or n.startswith("pad_")}
        self.air = {i for i, n in names.items() if n in AIR}
        self.tank = {i for i, n in names.items() if n in TANKS}

    @property
    def ready(self):
        return self.detector.model is not None

    def units(self, f, arena):
        """Frame -> [Unit], each at its box's bottom centre (where a troop stands). Side from the side model, else
        from the half it stands on."""
        d = self.detector.detect(f)
        boxes = [(xyxy, int(c)) for xyxy, c in zip(d.xyxy, d.class_id) if int(c) not in self.skip]
        crops = [f[int(y1):int(y2) + 1, int(x1):int(x2) + 1] for (x1, y1, x2, y2), _ in boxes]
        sides = self.sides.classify([c if c.size else f[:1, :1] for c in crops]) if crops else []
        units = []
        for ((x1, y1, x2, y2), c), (side, _) in zip(boxes, sides):
            ax, ay = arena.to_arena((x1 + x2) / 2, y2, f.shape)
            x, y = min(COLS - 1, max(0, int(ax * COLS))), min(ROWS - 1, max(0, int(ay * ROWS)))
            units.append(Unit(self.names[c], x, y, bool(ay >= 0.5) if side is None else side == "ours",
                              c in self.air, c in self.tank))
        return units


def threats(units, from_row=ATTACK_ROW):
    """Enemy units from `from_row` down, grouped within GROUP tiles -> [Threat], nearest our king first. A group is
    air when every troop in it flies (a Log can't hit it), a tank group when one of them is a tank."""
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
