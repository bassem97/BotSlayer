"""Decisions: State -> Play(slot, tile) or None (wait).

Tiles are the arena's 18 x 32 grid: x from the left, y from the opponent's king tower (0) to ours (31); the river is
rows 15-16. Troops go on our half only (pockets after a tower falls: later); spells anywhere.
"""
import json
import math
from functools import lru_cache
from collections import namedtuple
from dataclasses import dataclass, replace
from pathlib import Path

from src.vision.ui_regions import ARENA_TILES

CARDS_JSON = Path("data/cards/_reference/cards.json")
COLS, ROWS = ARENA_TILES
OWN_FIRST_ROW = 17
GROUND_ONLY = {"The Log", "Barbarian Barrel", "Earthquake"}  # spells that can't touch an air group
# What our level-5 spells kill of the troops met here (levels 5-7): Arrows 3 x 69 = 207, Fireball 388 area damage.
# Barbarians, Knights, a Mini P.E.K.K.A, Musketeers outlive both: on 2026-09-30, 40 of our Arrows and 24 Fireballs
# landed on Barbarians, and half our defensive spells on no enemy unit at all (runs/review/spell_aim_0930.log).
_LIGHT = {"Skeletons", "Goblins", "Spear Goblins", "Minions", "Minion Horde", "Bats", "Princess", "Dart Goblin",
          "Fire Spirit", "Ice Spirit", "Electro Spirit", "Heal Spirit", "Skeleton Army", "Goblin Gang", "Rascal Girls"}
SPELL_KILLS = {"Arrows": _LIGHT,
               "Fireball": _LIGHT | {"Archers", "Bomber", "Firecracker", "Magic Archer", "Zappies",
                                     "Skeleton Dragons", "Mother Witch", "Flying Machine"}}
SPELL_RADIUS = {"Arrows": 3.5, "Fireball": 2.5}  # tiles
SPELL_NEEDS = {"Arrows": 3, "Fireball": 2}  # troops it kills under it for the spell to be worth its elixir
# Troops a spell may not kill but leaves all but dead for the tower: worth it on CRIPPLE_NEEDS of them. Fireball (4) on
# Barbarians (5, five of them): in 27 of the 48 pushes that took a tower from v6 and v7 (2026-10-01; the user's idea).
SPELL_CRIPPLES, CRIPPLE_NEEDS = {"Fireball": frozenset({"Barbarians"})}, 3
# Troops our level-5 Arrows (207) leave all but dead for the tower here: with SPELL_KILLS, what a spell on our half is
# worth, each card seen under it once at its elixir; worth casting from the spell's own elixir (the user, 2026-10-03:
# Archers and a Bomber crossed with 4-5 elixir held and no Arrows went, "even Archers alone are worth Arrows"; the
# detector sees two Archers walking together as one box, so counting troops saw too few).
SPELL_HURTS = {"Arrows": frozenset({"Archers", "Bomber", "Firecracker"})}
# Troops a card of these brings: a card counts in full once all of them but one are seen (two Archers as one box),
# else in part (a lone Minion left of three is no Arrows' worth). The rest bring one.
TROOPS = {"Archers": 2, "Rascal Girls": 2, "Goblins": 3, "Spear Goblins": 3, "Minions": 3, "Skeletons": 3, "Bats": 5,
          "Minion Horde": 6, "Goblin Gang": 6, "Skeleton Army": 15}
SWARM_FULL = 4  # troops of a swarm card (Skeleton Army 15, Minion Horde, Goblin Gang 6) seen for it to count in full
LEAD = 1.5  # tiles an enemy troop walks toward our tower while a spell is on its way (aimed there: +10% caught)
# A spell's flight: from the look it was decided on to its landing, a + b s a tile from our king tower (KING). Measured
# where the troop detector first sees the spell on its tile, 2026-10-04: 102 Fireballs (1.18 + 0.088 d; a Fireball
# on their tower, 24.6 tiles: 3.2-3.6 s, as this says) and 24 Arrows (1.44 + 0.075 d): about 2.3 s on our half.
KING = (9.0, 29.5)
SPELL_FLIGHT = {"Fireball": (1.18, 0.088), "Arrows": (1.44, 0.075)}
# The lead from how a troop was seen to move (units.with_velocity, whole tiles a second apart): moving or not, and then
# its card's official speed (RoyaleAPI: 60 = 1 tile/s; the rest 1). On 223 tracked troops, 2.2 s on: the measured
# velocity itself misses by a median 3.0 tiles, this by 1.6 (65% within a Fireball's 2.5; the old 1.5 tiles: 48%).
MOVING = 0.5  # tiles/s
SPEED = {"Goblins": 2.0, "Spear Goblins": 2.0, "Goblin Gang": 2.0, "Bats": 2.0, "Fire Spirit": 2.0, "Ice Spirit": 2.0,
         "Electro Spirit": 2.0, "Heal Spirit": 2.0, "Dart Goblin": 2.0, "Hog Rider": 2.0, "Skeletons": 1.5,
         "Skeleton Army": 1.5, "Minions": 1.5, "Minion Horde": 1.5, "Skeleton Dragons": 1.5, "Firecracker": 1.5,
         "Giant": 0.75}
OUR_TOWERS = ((3.5, 25.5), (14.5, 25.5))  # left, right princess towers (tile centres)
OURS_ALIVE = 20.0  # s a troop of ours may still be about after we played it
KILL_ROW = 21  # a defender meets a push no further out than this: inside our princess tower's reach
BEHIND_ROW = 27  # a ranged defender stands behind its lane's princess tower (rows 24-26)
# Their troops that can't hit air: a push of only these gets our air troop first (it can't be touched).
NO_AIR = frozenset({"Barbarians", "Elite Barbarians", "Knight", "Mini P.E.K.K.A", "P.E.K.K.A", "Skeletons",
                    "Skeleton Army", "Goblins", "Bomber", "Giant", "Hog Rider", "Ice Golem", "Valkyrie",
                    "Prince", "Dark Prince", "Miner", "Mighty Miner", "Royal Giant", "Golem", "Battle Ram",
                    "Mega Knight", "Lumberjack", "Bandit", "Goblin Cage", "Giant Skeleton", "Tombstone"})
# A lone one of these on our half is left to the tower: a defender for it costs more than it does.
LONE_OK = frozenset({"Skeletons", "Goblins", "Spear Goblins", "Bats", "Ice Spirit", "Fire Spirit",
                     "Electro Spirit", "Heal Spirit"})
KING_TILES = (range(7, 11), range(26, 32))  # our king tower and the wall behind it: no troop lands (lessons.KING)

# A group of enemy troops on our half: tile of its centre, how many, a tank among them, all of them flying. The
# level-badge finder never knows `air` (False); the unit detector does.
Threat = namedtuple("Threat", "x y n tank air", defaults=(False,))


@dataclass(frozen=True)
class Play:
    slot: int  # 0-3, left to right
    tile: tuple  # (x, y)


def load_cards(path=CARDS_JSON):
    """Card name -> (elixir, type); type is "Troop", "Spell" or "Building"."""
    return {c["name"]: (c["elixir"], c["type"]) for c in json.loads(Path(path).read_text(encoding="utf-8"))}


def base(name):
    """Evo and Hero forms cost and behave like the card for placement."""
    return name.replace(" (Evo)", "").replace(" (Hero)", "")


def legal(card_type, tile):
    x, y = tile
    return 0 <= x < COLS and 0 <= y < ROWS and (card_type == "Spell" or y >= OWN_FIRST_ROW)


def ahead(u, card):
    """Where enemy unit `u` will be when `card` lands on it. Measured moving (u.vx, u.vy: MOVING tiles/s or more): its
    card's official SPEED over the spell's flight to it, toward our princess tower of its lane; measured standing: where
    it stands; never measured: LEAD tiles on. Never past that tower."""
    tx, ty = OUR_TOWERS[int(u.x >= COLS / 2)]
    lead = LEAD
    if getattr(u, "vx", None) is not None:
        a, b = SPELL_FLIGHT.get(card, SPELL_FLIGHT["Fireball"])
        fly = a + b * math.hypot(u.x + 0.5 - KING[0], u.y - KING[1])
        lead = SPEED.get(u.name, 1.0) * fly if math.hypot(u.vx, u.vy) >= MOVING else 0.0
    d = math.hypot(tx - u.x, ty - u.y)
    k = min(lead, d) / d if d else 0.0
    return u.x + (tx - u.x) * k, u.y + (ty - u.y) * k


def placeable(x, y):
    """A troop's tile where the game takes it: never the last row (it refused all 292 taps there, 2026-09-30) nor our
    king tower (in front of it instead)."""
    y = min(y, ROWS - 2)
    return (x, KING_TILES[1].start - 1) if x in KING_TILES[0] and y in KING_TILES[1] else (x, y)


def spell_units(units, our_cards, t):
    """The units a spell may count: not one read as theirs named like a card we played in the last OURS_ALIVE s
    (our_cards: {card: when}). The side model reads a third of our troops as theirs: 6 of the lane rule's spells on
    "their" Minions (we play Minions) killed nothing, 2026-09-30. Their deploys' names can't clear a card: our own
    troop by their clock gives its name to their deploy ("Minions" so in 4 of 6 matches that named it)."""
    doubt = {base(c) for c, when in (our_cards or {}).items() if t - when <= OURS_ALIVE}
    return [u for u in units if u.ours or u.name not in doubt]


def spell_catch(card, tile, units, names=None):
    """How many enemy troops `card` kills (or of `names`) that will be under it, thrown on `tile`."""
    names = SPELL_KILLS[card] if names is None else names
    cx, cy = tile[0] + 0.5, tile[1] + 0.5
    return sum(math.hypot(cx - x, cy - y) <= SPELL_RADIUS[card]
               for x, y in (ahead(u, card) for u in units if not u.ours and u.name in names))


def spell_target(card, units, names=None):
    """-> (tile, caught): where `card` catches the most enemy troops it kills (or of `names`), where they will be;
    (None, 0) if none."""
    names = SPELL_KILLS[card] if names is None else names
    spots = {(min(COLS - 1, max(0, int(x))), min(ROWS - 1, max(0, int(y))))
             for x, y in (ahead(u, card) for u in units if not u.ours and u.name in names)}
    return max(((tile, spell_catch(card, tile, units, names)) for tile in sorted(spots)), key=lambda tc: tc[1],
               default=(None, 0))


@lru_cache(maxsize=1)
def _costs():
    return {name: elixir for name, (elixir, _) in load_cards().items()}


def spell_value(card, units):
    """-> (tile, value): where `card`, on our half and the river, falls on the most elixir of cards it kills or
    hurts (SPELL_KILLS, SPELL_HURTS; each card at its elixir times the share of its TROOPS seen, all but one being
    all, where its troops will be); (None, 0) if none. SPELL_CRIPPLES keep their own count (CRIPPLE_NEEDS)."""
    names = SPELL_KILLS[card] | SPELL_HURTS.get(card, frozenset())
    mine = [u for u in units if not u.ours and u.name in names and u.y >= OWN_FIRST_ROW - 3]
    best = (None, 0)
    for u in mine:
        x, y = ahead(u, card)
        tile = (min(COLS - 1, max(0, int(x))), min(ROWS - 1, max(0, int(y))))
        under = [v.name for v in mine if math.hypot(tile[0] + 0.5 - ahead(v, card)[0],
                                                     tile[1] + 0.5 - ahead(v, card)[1]) <= SPELL_RADIUS[card]]
        value = elixir_of(under)
        if value > best[1]:
            best = (tile, value)
    return best


# The user's (2026-10-06): Arrows always on these, ALWAYS_NEEDS of them under it ("just throw arrows on spear goblins,
# goblins and minions, and minion horde also"; Goblin Gang and Skeleton Army are the same swarms).
ALWAYS = {"Arrows": frozenset({"Goblins", "Spear Goblins", "Minions", "Minion Horde", "Goblin Gang", "Skeleton Army"})}
ALWAYS_NEEDS = 2
KILL_SLACK = 1  # elixir the cards a spell kills may cost under it (the user, 2026-10-05: a Fireball on Skeletons and
# an Electro Spirit, three troops but 2 elixir)


def cards_value(card, tile, units):
    """The elixir of the cards `card` kills under it on `tile` (each at its cost times the share of its TROOPS seen,
    all but one being all, where its troops will be)."""
    under = [u.name for u in units if not u.ours and u.name in SPELL_KILLS[card]
             and math.hypot(tile[0] + 0.5 - ahead(u, card)[0], tile[1] + 0.5 - ahead(u, card)[1]) <= SPELL_RADIUS[card]]
    return elixir_of(under)


def elixir_of(names):
    """The elixir of the cards these units (their names, as seen) are: each card at its cost times the share of its
    TROOPS seen, all but one being all; a swarm (SWARM_FULL troops or more a card) in full once SWARM_FULL are seen;
    more Skeletons than one card brings are a Skeleton Army (the user, 2026-10-06: an army always gets Arrows; the
    detector names its skeletons Skeletons)."""
    names = list(names)
    if names.count("Skeletons") > TROOPS["Skeletons"]:
        names = ["Skeleton Army" if n == "Skeletons" else n for n in names]
    costs = _costs()

    def share(n):
        k = TROOPS.get(n, 1)
        return min(1.0, names.count(n) / (SWARM_FULL if k >= SWARM_FULL else max(1, k - 1)))
    return sum(costs.get(n, 0) * share(n) for n in set(names))


def spell_worth(card, units):
    """-> (tile, names): where `card` is worth its elixir most, on SPELL_NEEDS troops it kills or on CRIPPLE_NEEDS it
    leaves all but dead (SPELL_CRIPPLES; on our half and the river only: a defence), each against its own need, and
    which names counted; (None, None) if nowhere (the review: 2 Archers on their half took a Fireball meant for 5
    Barbarians at our tower)."""
    best = (0.0, None, None)
    always = ALWAYS.get(card, frozenset())
    tile, caught = spell_target(card, units, always) if always else (None, 0)
    if caught >= ALWAYS_NEEDS:  # the user's rule: these get it, no count nor elixir check
        best = (float(caught), tile, always)
    kill_tile, killed = spell_target(card, units)
    if killed >= SPELL_NEEDS[card] and cards_value(card, kill_tile, units) >= _costs()[card] - KILL_SLACK:
        best = (killed / SPELL_NEEDS[card], kill_tile, SPELL_KILLS[card])
    if card in SPELL_CRIPPLES:
        names = SPELL_CRIPPLES[card]
        tile, caught = spell_target(card, [u for u in units if u.y >= OWN_FIRST_ROW - 3], names)
        if caught >= CRIPPLE_NEEDS and caught / CRIPPLE_NEEDS > best[0]:
            best = (caught / CRIPPLE_NEEDS, tile, names)
    tile, value = spell_value(card, units)
    if value >= _costs()[card] and value / _costs()[card] > best[0]:  # an even trade or better
        best = (value / _costs()[card], tile, SPELL_KILLS[card] | SPELL_HURTS.get(card, frozenset()))
    return best[1], best[2]


class RuleBrain:
    """M1: plays the starter deck without seeing troops. A Giant from the back of a lane when elixir allows, or at the
    bridge in front of our troops left from a defence (a counter-push, when the eyes see them), support troops behind
    it while it walks, the cheapest troop to the bridge when elixir is about to overflow, spells on the
    enemy princess tower of the lane. It only has to play whole matches legally; the learned brain replaces it."""
    LABEL = "giant-v39"  # (v38 with Archers or Minions first at a badge the detector saw no troop at, the rule scan;
    # v38: v37 with the Knight at the bridge at full elixir before the Giant behind the king, the user,
    # 2026-10-11; v37: v36 with the defending Musketeer two rows on, (8, 21) / (9, 21), the value model; v36: v35 with the counter-push back to v34's, 5 s and them at 6 or less, the value model; v35: v34 with the counter-push 10 s after a push is beaten and while they hold 8 or less, the value model; v34: v33 with their king read at level 9 too, bot.eyes: 9s were read as 5 or 8 since 10-10 01:30; v33: v32 with Minions first on a P.E.K.K.A, the user, 2026-10-10; v32: v31 with a card in hand trusted only once two looks in a row agree, bot.loop; v31: v30 with the Finisher chipping a tower our two spells take one after the other, the
    # user, 2026-10-08; v30: v28 with a Hog Rider answered without the defence gap nor a lane held by a defender sent
    # before it, and the Finisher keeping its spell's elixir while a tower it takes waits out its quiet: the situation
    # bank, 2026-10-07; v28:v27 with the next defender without the gap at 7 elixir against a push of 3 or more, 2026-10-06; v27: v26 with Arrows always on Goblins, Spear Goblins, Minions, Minion Horde, the user, 2026-10-06; v26: v25 with a lone Knight answered by Minions or the Mini P.E.K.K.A, 2026-10-06; v25: v24 with their Mortar or X-Bow answered, the user, 2026-10-06; v24: v23 with a spell only after its target stayed worth it 0.4 s, the user, 2026-10-06; v23: v22 with a Skeleton Army always worth Arrows, the user, 2026-10-06; v22: v21 with Musketeer and Archers defending from the middle, as the pros do, 2026-10-06; v21: v20 with no spell on cards worth more than an elixir under it, the user, 2026-10-05; v20: v19 with the Musketeer sniping their Wizard once it is on our Giant, the user, 2026-10-05; v19: v18 with the Giant behind our king tower at full elixir, the pros' spot, 2026-10-05; v18: v17 with the user's answers to Barbarians: Fireball, Minions (a Knight first when something there hits air), a Mini P.E.K.K.A a few tiles on, never on top, Archers in the middle under both towers, 2026-10-04; v17: v16 with the Mini P.E.K.K.A on the user's Hog Rider spot, (2, 21) or (15, 21), 2026-10-03, and on a Giant at the bridge only with its elixir there as the Giant came, else on (3, 21) or (14, 21), always in its face (2 rows on from its badge), and spells led by how each troop walked in the last second over the spell's flight to it, 2026-10-04; v16: v15 with spell kills from the card table at their level, read off their king's badge, 2026-10-03; v15: v14 with the Mini P.E.K.K.A on a Hog Rider or Battle Ram the detector sees once, its lane remembered 3 s, the user, 2026-10-03; v14: v13 with spells worth their elixir: a card under it at its cost, Arrows on Archers and Bombers, the user's rule, 2026-10-03; v13: v9k never sitting on full elixir while the net waits, bot.bughunt; v9k: v9 with a king never read destroyed, 2026-10-02 14:10) its results in results.csv; "giant" up to 2026-09-29: the Giant always from the back;
    # "giant-v2" up to 2026-09-30: a spell on any group big enough, killed or not; "giant-v3" up to 2026-09-30
    # evening: a Knight under an air group, and (guarded) a push without a troop of ours left to the net; "giant-v4"
    # up to 2026-09-30 18:00: spells on badge groups when the detector saw no one, on our own Minions read as theirs,
    # and (guarded) no counter-push; "giant-v5" up to 2026-09-30 21:30: defenders met a push 2 tiles on wherever it
    # was (the bridge: beyond our tower's reach), ranged ones in front of it, the Knight first over melee
    # "giant-v6" up to 2026-10-01: (guarded) the counter-push only with 7 elixir held; "giant-v7" up to 2026-10-01
    # 17:00: no Fireball on Barbarians ("giant-v8", on its own branch: pairs, no better than v7)
    LANES = (3, 14)  # columns of the left and right lane
    BACK, BRIDGE = 27, 18  # rows: behind our princess towers; our side of the bridge
    ENEMY_TOWER_ROW = 5
    TANKS = {"Giant"}
    PUSH_SECONDS = 8.0  # support goes behind the Giant this long after it is placed
    DEFENDERS = ("Knight", "Musketeer", "Archers", "Minions", "Mini P.E.K.K.A")  # Mini P.E.K.K.A last: kept for tanks
    AIR_DEFENDERS = ("Musketeer", "Archers", "Minions")  # those of them that hit an air group
    RANGED = ("Musketeer", "Archers")
    # Where a RANGED defender stands, a left and a right push's: the middle, in front of our king (the pros, the
    # lessons: Musketeer there in 62% of 244 defensive plays, Archers 56% of 644; behind the push's tower 7% and 4%).
    # None: behind the lane's princess tower (BEHIND_ROW), as before.
    RANGED_SPOTS = ((8, 23), (9, 23))
    # v37 (recording.value_model, 219 matches): the rules' Musketeer on RANGED_SPOTS -107 +- 22 HP a play over the
    # state's prediction (627 plays), the net's at (8, 21) / (9, 21) +76 +- 35 (205): two rows nearer the river
    FORWARD_SPOTS = {"Musketeer": ((8, 21), (9, 21))}
    OVER_MELEE = ("Minions",)  # first over a push that can't hit air
    # v39 (recording.rule_scan's breakdown, 7,000 plays): at a badge with no enemy troop seen near it the Musketeer lost
    # -127 older / -134 recent HP a play over the state's prediction, the Knight -78 / -68, the Archers gained +24 / +16
    UNSEEN_FIRST = ("Archers", "Minions")
    TANK_KILLER = "Mini P.E.K.K.A"  # a Giant (big tank) always gets the Mini P.E.K.K.A, never Arrows (user's rule)
    # No tank's health bar, but they go for our towers: the tank killer's too, once named among their cards (bot.elixir
    # TheirDeploys; the Hog Rider in 24 of 2026-09-30's 85 matches). KEPT_FOR: what it is kept for.
    TANK_KILLER_FOR = frozenset({"Hog Rider", "Battle Ram", "Ram Rider"})
    RUSH_MEMORY = 3.0  # s a lane where one was seen stays theirs: the detector names them in few looks (fast)
    # The user's spot (a screenshot, 2026-10-03): the Mini P.E.K.K.A here, just outside the lane's princess tower
    # toward the river, counters a Hog Rider without a hit on the tower. Columns left, right; one past it: right at it.
    RUSH_SPOTS, RUSH_SPOT_ROW = (2, 15), 21
    # The user, 2026-10-04: a Giant gets it at the bridge (right at it) when its elixir was there as the Giant came;
    # saved up for after, on the Hog Rider's spot one tile toward the middle.
    TANK_SPOTS = (3, 14)
    BARBS, COVER, BARB_GAP = 2, 8.0, 4  # Barbarians seen in a push for the user's answers; s a Knight covers Minions;
    # rows a Mini P.E.K.K.A goes on from them
    MIDDLE = ((8, 24), (9, 24))  # in front of our king, a left and a right push's: both princess towers reach it
    # Rows in front of a tank's read tile (its badge, drawn over its head) the tank killer goes: in its face, toward our
    # tower, never behind it (the user, 2026-10-04: it went right at it, a row on, and met the support behind it).
    FACE = 2
    # The user, 2026-10-10: Minions first on a P.E.K.K.A, it can't hit air (the situation bank, 20261008_012529: our
    # Mini P.E.K.K.A met it alone at the bridge, the tower 2,184 -> 31); in our tower's reach, as on Barbarians
    AIR_FIRST, AIR_FIRST_ANSWER = frozenset({"P.E.K.K.A"}), "Minions"
    KEPT_FOR = TANK_KILLER_FOR | {"Giant", "Golem", "Royal Giant", "P.E.K.K.A", "Mega Knight", "Electro Giant",
                                  "Giant Skeleton", "Goblin Giant", "Elixir Golem"}
    SPELLS = (("Arrows", 3), ("Fireball", 2))  # spell, enemy troops in one group worth it (Fireball: Archers too)
    TANK_MEMORY = 6.0  # s a tank seen in a lane stays a tank: its bar shows only once it is hit, and flickers
    DEFEND_GAP = 4.0  # s between defensive plays: let the last defender work
    # Elixir from which, against a push of FLUSH_PUSH troops or more, the next defender (a troop) goes without
    # DEFEND_GAP (bot.bughunt, 10-06: Ice Golem, Wizard, Musketeer, Bandit took a tower while 7-8 elixir was held).
    FLUSH, FLUSH_PUSH = 7.0, 3
    SPELL_CONFIRM = 0.4  # s a spell's target must stay worth it, every look, before the spell goes (a one-look misread)
    OVERFLOW = 9.0  # elixir at which waiting wastes it

    def __init__(self, cards):
        self.cards, self.lane, self.push_until, self.defended_at = cards, 0, float("-inf"), float("-inf")
        self.push_row = self.BACK  # where support goes behind the Giant
        self.tank_seen = {}  # lane (0 left, 1 right) -> last time a tank was seen there
        self.rush_seen = {}  # lane -> last time one of TANK_KILLER_FOR was seen there
        self.tank_ready = {}  # lane -> the tank killer affordable when that lane's tank was first seen
        self.covered = {}  # lane -> when a Knight went in front of Barbarians there, to cover our Minions
        self.spell_since = {}  # spell -> since when every look found it worth its elixir (worth)
        self.elixir = 0.0  # the elixir on the look being decided
        self.saving = None  # the last time it waited for the tank killer's elixir
        self.answer = None  # why its last defence was played: "tank", "spell" or "defender"

    def decide(self, state, t):
        rushers = self._rushers(state, t)  # seen crossing too, before their badge is read on our half
        if state.elixir is None:
            return None
        self.elixir = state.elixir
        options = [(i, base(c)) for i, c in enumerate(state.hand)
                   if c and base(c) in self.cards and self.cards[base(c)][0] <= state.elixir]
        self.why = "attack"
        if state.threats:  # under attack: defend, or keep the elixir for the next defence
            units = getattr(state, "units", None) or []
            named = getattr(state, "named", False) or bool(units)  # the detector looked (no units: none there)
            self.why = "defence"
            return self._defend([Threat(*th) for th in state.threats], options, t, {base(c) for c in state.hand if c},
                                spell_units(units, getattr(state, "our_cards", None), t) if named else None,
                                rushers, spell_units(units, getattr(state, "our_cards", None), t),
                                getattr(state, "towers", None) or {})
        return self._attack(state, options, t)

    def _rushers(self, state, t):
        """Where a troop the tank killer is for stands -> [(x, y)]: one the detector names now, or a push in a lane
        where it named one in the last RUSH_MEMORY s (in a whole match it named the Hog Rider in 3 half-second looks,
        the Battle Ram in 1; waiting for them to be named among their cards at a deploy too, it never answered them:
        the user, 2026-10-03)."""
        lane = lambda x: int(x >= COLS / 2)  # noqa: E731
        now = [(u.x, u.y) for u in getattr(state, "units", None) or () if not u.ours and u.name in self.TANK_KILLER_FOR]
        for x, _ in now:
            self.rush_seen[lane(x)] = t
        recent = {ln for ln, when in self.rush_seen.items() if 0 <= t - when <= self.RUSH_MEMORY}
        return now + [(th[0], th[1]) for th in state.threats if lane(th[0]) in recent]

    def _counter_lane(self, state):
        """The lane (0 left, 1 right) where our troops are still standing on our half after a defence, or None."""
        lanes = [int(u.x >= COLS / 2) for u in getattr(state, "units", ()) if u.ours and u.y >= OWN_FIRST_ROW]
        return max((0, 1), key=lanes.count) if lanes else None

    def _attack(self, state, options, t):
        troops = [(i, c) for i, c in options if self.cards[c][1] == "Troop" and c not in self.TANKS]
        for i, c in options:
            if c in self.TANKS and (lane := self._counter_lane(state)) is not None:
                # a counter-push: our troops left from a defence walk behind it (pros: 51% of later Giants)
                self.lane, self.push_row = lane, self.BRIDGE + 3
                self.push_until = t + self.PUSH_SECONDS
                return Play(i, (self.LANES[lane], self.BRIDGE))
            if c in self.TANKS and state.elixir >= 8:  # enough left over to support it
                self.push_until, self.push_row = t + self.PUSH_SECONDS, self.BACK
                return Play(i, (self.LANES[self.lane], self.BACK))
        x = self.LANES[self.lane]
        if t < self.push_until and troops:
            return Play(troops[0][0], (x, self.push_row))
        return self._overflow(state, options, troops, x)

    def _overflow(self, state, options, troops, x):
        if state.elixir >= self.OVERFLOW:
            if troops:
                i, _ = min(troops, key=lambda o: self.cards[o[1]][0])
                self.lane = 1 - self.lane  # next overflow play goes to the other lane
                return Play(i, (x, self.BRIDGE))
            spells = [(i, c) for i, c in options if self.cards[c][1] == "Spell"]
            if spells:
                return Play(spells[0][0], (x, self.ENEMY_TOWER_ROW))
        return None

    def _tank_tile(self, x, y):
        return placeable(x, max(OWN_FIRST_ROW, y + self.FACE))  # in its face

    def worth(self, card, units, t):
        """spell_worth's tile once `card` has been worth it on every look for SPELL_CONFIRM s, else None (the user,
        2026-10-06: Arrows on two Skeletons one look named Archers; the tower killed them before it landed)."""
        tile, _ = spell_worth(card, units)
        if tile is None:
            self.spell_since.pop(card, None)
            return None
        since = self.spell_since.setdefault(card, t)
        return tile if t - since >= self.SPELL_CONFIRM else None

    def _defend(self, threats, options, t, in_hand, units=None, rushers=(), seen=(), towers=None):
        """A tank gets the Mini P.E.K.K.A right at it; the biggest group of small troops gets the first spell in SPELLS
        it is big enough for, never a tank's group (with the unit detector's names: the first spell with SPELL_NEEDS
        troops it kills on our half, where they will be when it lands, aimed there); otherwise the first defender in
        DEFENDERS goes 2 tiles in front of
        the attacker nearest our king (the tank, if there is one), never on the river. One play per DEFEND_GAP. With a
        tank coming and the Mini P.E.K.K.A in hand but not yet affordable, it waits for the elixir instead of spending
        it on something else; inside the gap too, with it affordable, `saving` says so (the Guarded brain waits). A
        threat with one of `rushers` in it (TANK_KILLER_FOR: their Hog Rider) gets the Mini P.E.K.K.A too when it can
        go, else is met like any other: never waited for, never remembered as a tank's lane (review, 2026-09-30)."""
        lane = lambda x: int(x >= COLS / 2)  # noqa: E731
        for th in threats:
            if th.tank:
                if not 0 <= t - self.tank_seen.get(lane(th.x), float("-inf")) <= self.TANK_MEMORY:  # a new one
                    self.tank_ready[lane(th.x)] = any(c == self.TANK_KILLER for _, c in options)
                self.tank_seen[lane(th.x)] = t
        threats = [th._replace(tank=th.tank or 0 <= t - self.tank_seen.get(lane(th.x), float("-inf"))
                               <= self.TANK_MEMORY) for th in threats]
        slot = {}
        for i, c in options:
            slot.setdefault(c, i)
        tanks = [th for th in threats if th.tank]
        rush = [th for th in threats if any(abs(x - th.x) <= 2 and abs(y - th.y) <= 2 for x, y in rushers)]
        within = t - self.defended_at < self.DEFEND_GAP
        # A Hog Rider (TANK_KILLER_FOR) skips the gap too: it is on our tower in 2 s (the situation bank, 20261007_200347:
        # it came 2 s after our Archers, the Knight in hand, and took the tower inside the gap)
        flush = within and (rush or self.elixir >= self.FLUSH and max((th.n for th in threats), default=0)
                            >= self.FLUSH_PUSH)
        gap = within and not flush  # flush: troops only, never a second spell on the same push
        if flush:
            slot = {c: i for c, i in slot.items() if self.cards[c][1] != "Spell"}
        air_first = self.AIR_FIRST_ANSWER in slot and any(not u.ours and base(u.name) in self.AIR_FIRST for u in seen)
        if tanks and self.TANK_KILLER in in_hand and (gap or self.TANK_KILLER not in slot) and not air_first:
            self.saving = t  # the Guarded brain waits too
            return None  # the Mini P.E.K.K.A is coming, or goes once the last defender has worked: save the elixir
        if gap:
            return None
        group = max((th for th in threats if not th.tank), key=lambda th: th.n, default=None)
        spell = spell_tile = None
        for s, n in self.SPELLS if group and not flush else ():
            if s not in slot or (group.air and s in GROUND_ONLY):
                continue
            if units is not None and s in SPELL_KILLS:  # the detector names them: only troops the spell kills count
                tile = self.worth(s, [u for u in units if u.y >= OWN_FIRST_ROW - 3], t)
                if tile:
                    spell, spell_tile = s, tile
                    break
            elif group.n >= n:
                spell, spell_tile = s, (min(max(group.x, 0), COLS - 1), min(max(group.y, 0), ROWS - 1))
                break
        target = max(tanks or rush or threats, key=lambda th: th.y)
        play = why = None
        pekka = [u for u in seen if not u.ours and base(u.name) in self.AIR_FIRST
                 and abs(u.x - target.x) <= 3 and abs(u.y - target.y) <= 3]
        if pekka and self.AIR_FIRST_ANSWER in slot:
            p = max(pekka, key=lambda u: u.y)
            play, why = Play(slot[self.AIR_FIRST_ANSWER], placeable(min(max(round(p.x), 0), COLS - 1),
                                                                    max(OWN_FIRST_ROW, KILL_ROW, round(p.y) + 2))), "pekka"
        elif pekka and self.TANK_KILLER in slot:  # no Minions: the tank killer where our tower helps, never the bridge
            p = max(pekka, key=lambda u: u.y)
            play, why = Play(slot[self.TANK_KILLER], placeable(min(max(round(p.x), 0), COLS - 1),
                                                               max(OWN_FIRST_ROW, KILL_ROW, round(p.y) + self.FACE))), "pekka"
        elif not tanks and (barbs := self._barbarians(threats, slot, seen, towers or {}, t)):
            play, why = barbs, "barbarians"
        elif not tanks and (knight := self._lone_knight(threats, slot, seen)):
            play, why = knight, "knight"
        elif not tanks and rush and self.TANK_KILLER in slot and target.y <= self.RUSH_SPOT_ROW:
            play, why = Play(slot[self.TANK_KILLER], (self.RUSH_SPOTS[lane(target.x)], self.RUSH_SPOT_ROW)), "tank"
        elif (tanks and self.TANK_KILLER in slot and not self.tank_ready.get(lane(target.x), True)
              and target.y <= self.RUSH_SPOT_ROW):
            spot = (self.TANK_SPOTS[lane(target.x)], max(self.RUSH_SPOT_ROW, target.y + self.FACE))
            play, why = Play(slot[self.TANK_KILLER], spot), "tank"
        elif (tanks or rush) and self.TANK_KILLER in slot:
            play, why = Play(slot[self.TANK_KILLER], self._tank_tile(min(max(target.x, 0), COLS - 1), target.y)), "tank"
        elif spell:
            play, why = Play(slot[spell], spell_tile), "spell"
        elif defender := self.defender(target, slot, seen, towers, looked=units is not None):
            play, why = defender, "rush" if rush else "defender"
        if play and not legal(self.cards[dict(options)[play.slot]][1], play.tile):
            play = None  # a threat reading gone wrong must never become an illegal tap
        if play:
            self.defended_at, self.answer = t, why
            self.why = why
        return play

    def _lone_knight(self, threats, slot, seen):
        """Their Knight alone in a push (it hit our towers in 17 of 30 losses on 10-06, alone in 12 of 16 hits, ours a
        level or two under it): Minions over it (it can't hit air), else the Mini P.E.K.K.A in its face -> Play, or
        None (Minions in hand: the rule for a push that can't hit air already sends them)."""
        for th in threats:
            near = [u for u in seen if not u.ours and abs(u.x - th.x) <= 3 and abs(u.y - th.y) <= 3]
            if th.n != 1 or [u.name for u in near] != ["Knight"]:
                continue
            k = near[0]
            if "Minions" in slot:
                return None
            if self.TANK_KILLER in slot:
                return Play(slot[self.TANK_KILLER], self._tank_tile(min(max(k.x, 0), COLS - 1), k.y))
        return None

    def _barbarians(self, threats, slot, seen, towers, t):
        """The user's answers to Barbarians (2026-10-04; they did the most damage to our towers in 86 losses), for the
        first push with BARBS of them seen: a Fireball on them (CRIPPLE_NEEDS seen: worth its elixir); Minions when
        nothing with them hits air (NO_AIR), or once a Knight of ours went in front of them in that lane in the last
        COVER s (it covers the Minions), else that Knight; a Mini P.E.K.K.A never on top of them ("they will destroy
        him instantly") but BARB_GAP rows on, short of the tower; Archers in the MIDDLE, never behind the tower (they
        turn there, under both princess towers) -> Play, or None."""
        for th in threats:
            near = [u for u in seen if not u.ours and abs(u.x - th.x) <= 3 and abs(u.y - th.y) <= 3]
            barbs = [u for u in near if u.name == "Barbarians"]
            if len(barbs) < self.BARBS:
                continue
            lane = int(th.x >= COLS / 2)
            x, y = min(max(round(sum(u.x for u in barbs) / len(barbs)), 0), COLS - 1), max(u.y for u in barbs)
            tile = spell_target("Fireball", barbs, {"Barbarians"})[0] if len(barbs) >= CRIPPLE_NEEDS else None
            if "Fireball" in slot and tile:
                return Play(slot["Fireball"], tile)
            covered = 0 <= t - self.covered.get(lane, float("-inf")) <= self.COVER
            if "Minions" in slot and (covered or all(u.name in NO_AIR for u in near)):
                return Play(slot["Minions"], placeable(x, max(OWN_FIRST_ROW, KILL_ROW, y + 2)))  # in our tower's reach
            if "Knight" in slot and "Minions" in self.cards:
                self.covered[lane] = t
                return Play(slot["Knight"], placeable(x, max(OWN_FIRST_ROW, KILL_ROW, y + 2)))
            if self.TANK_KILLER in slot and y + self.BARB_GAP <= OUR_TOWERS[lane][1] - 1.5:  # the tower's front row
                return Play(slot[self.TANK_KILLER], placeable(x, max(KILL_ROW, y + self.BARB_GAP)))
            if "Archers" in slot:
                return Play(slot["Archers"], self.MIDDLE[lane])
        return None

    def defender(self, threat, slot, units=(), towers=None, looked=False):
        """The first of DEFENDERS in `slot` ({card: slot}) for `threat` -> Play, or None. For an air group one that
        hits air; for a push of only troops that can't hit air (NO_AIR: the enemy units within 4 tiles, as many as its
        badges, `units` without those that may be ours: spell_units), OVER_MELEE first. A RANGED one stands on its RANGED_SPOTS (else behind the lane's princess tower while it stands); any other 2 tiles in front of the
        push but no further out than KILL_ROW, in the tower's reach (v5, 2026-09-30: a Knight met on the bridge while a
        troop walked past it onto the tower)."""
        near = [u.name for u in units if not u.ours and abs(u.x - threat.x) <= 4 and abs(u.y - threat.y) <= 4]
        order = self.AIR_DEFENDERS if threat.air else self.DEFENDERS
        if not threat.air and len(near) >= threat.n and set(near) <= NO_AIR:  # every troop there seen, none hits air
            order = self.OVER_MELEE + order
        elif looked and not threat.air and not near:  # the detector looked and saw no troop at the badge: the cheap
            # ranged or flying ones first
            order = self.UNSEEN_FIRST + order
        card = next((d for d in order if d in slot), None)
        if card is None:
            return None
        lane = int(threat.x >= COLS / 2)
        if card in self.RANGED and self.RANGED_SPOTS:
            return Play(slot[card], self.FORWARD_SPOTS.get(card, self.RANGED_SPOTS)[lane])
        if card in self.RANGED and (towers or {}).get(("friendly_left", "friendly_right")[lane]) != "destroyed":
            return Play(slot[card], placeable(self.LANES[lane], BEHIND_ROW))
        return Play(slot[card], placeable(min(max(threat.x, 0), COLS - 1), max(OWN_FIRST_ROW, KILL_ROW, threat.y + 2)))


class LogBaitBrain(RuleBrain):
    """Log Bait, the version played most in the clips (Ryley, 75 matches). Defence: Inferno Tower in the middle for a
    tank, The Log through a swarm, else Knight, Goblin Gang, Ice Spirit, Princess in front of the attacker. Attack: the
    Goblin Barrel on a princess tower whenever there's elixir for it (behind a Knight or Goblin Gang at the bridge when
    both are in hand), Rocket on the tower with elixir to spare, the Princess at the bridge; while defending, elixir
    piling up goes into a Barrel or Rocket on the other lane. A Barrel or Rocket kept back clogs the 4-card hand: the
    first Log Bait batch never threw one and lost 0-3 with 2 cards to play."""
    LABEL = "logbait"
    DECK = ("Goblin Barrel", "Princess", "Goblin Gang", "Knight", "Inferno Tower", "Rocket", "The Log", "Ice Spirit")
    TANKS = frozenset()
    DEFENDERS = ("Knight", "Goblin Gang", "Ice Spirit", "Princess")
    AIR_DEFENDERS = ("Goblin Gang", "Ice Spirit", "Princess")  # the Spear Goblins among the gang hit air
    RANGED, OVER_MELEE, RANGED_SPOTS, FORWARD_SPOTS, UNSEEN_FIRST = ("Princess",), (), None, {}, ()
    TANK_KILLER = "Inferno Tower"
    SPELLS = (("The Log", 3),)
    INFERNO = ((7, 22), (10, 22))  # left / right lane tank: the middle of our half, pulls it off the tower
    BAIT = ("Knight", "Goblin Gang")  # go first when there's elixir for both, the Goblin Barrel follows
    BARREL_AFTER = 5.0
    BARREL_FROM = 4.0  # elixir: the Barrel (3) and one left for an Ice Spirit
    ROCKET_FROM = 8.0
    PRINCESS_FROM = 7.0
    COUNTER_FROM = 8.0  # elixir while under attack, the last defender still working: attack the other lane

    def decide(self, state, t):
        play = super().decide(state, t)
        if play is None and state.threats and state.elixir is not None and state.elixir >= self.COUNTER_FROM:
            options = [(i, base(c)) for i, c in enumerate(state.hand)
                       if c and base(c) in self.cards and self.cards[base(c)][0] <= state.elixir]
            self.lane = 1 - int(state.threats[0][0] >= COLS / 2)  # away from the attack
            if spell := next(((i, c) for i, c in options if c in ("Goblin Barrel", "Rocket")), None):
                return Play(spell[0], (self.LANES[self.lane], self.ENEMY_TOWER_ROW))
        return play

    def _tank_tile(self, x, y):
        return self.INFERNO[int(x >= COLS / 2)]

    def _attack(self, state, options, t):
        slot = {}
        for i, c in options:
            slot.setdefault(c, i)
        x = self.LANES[self.lane]
        tower = (x, self.ENEMY_TOWER_ROW)
        if t < self.push_until and "Goblin Barrel" in slot:
            self.push_until = float("-inf")
            self.lane = 1 - self.lane  # the next push goes to the other lane
            return Play(slot["Goblin Barrel"], tower)
        if state.elixir >= 7 and "Goblin Barrel" in slot:
            if bait := next((c for c in self.BAIT if c in slot), None):
                self.push_until = t + self.BARREL_AFTER
                return Play(slot[bait], (x, self.BRIDGE))
        if state.elixir >= self.BARREL_FROM and "Goblin Barrel" in slot:
            self.lane = 1 - self.lane
            return Play(slot["Goblin Barrel"], tower)
        if state.elixir >= self.ROCKET_FROM and "Rocket" in slot:
            return Play(slot["Rocket"], tower)
        if state.elixir >= self.PRINCESS_FROM and "Princess" in slot:
            return Play(slot["Princess"], (x, self.BRIDGE))
        troops = [(i, c) for i, c in options if self.cards[c][1] == "Troop"]
        return self._overflow(state, options, troops, x)


class Finisher:
    """Any brain, but a spell goes on an enemy tower the spells in hand can take (one, or one after the other) before
    anything else: the user's rule after a king was left at 164 while Fireball and Arrows went on troops
    (2026-09-30). The cheapest spell that takes it alone, else the biggest affordable; short of elixir it waits for a
    king (its fall ends the battle) and for a princess tower unless a defence is on. A tower whose HP went down in the
    last QUIET seconds is left to what is hitting it: at 12:14 a Fireball thrown at 104 landed on the rubble our
    troops had just made. In the last TIEBREAK seconds of overtime (crowns level, or it would be over) every spell
    goes on their weakest tower, taken or not: the side whose weakest tower has less HP loses the draw. The tower's
    HP and the clock are the eyes' (State.tower_hp, State.tower_hit, State.time_left, State.overtime)."""
    # Our level-5 spells on this server's crown towers, read off the HP numbers in our recordings (Sept 2026): Fireball
    # 75 (2 hits, 620 -> 545 and 503 -> 428), Arrows 3 x 14 (8 hits). The wiki's tables (level 5: 117 and 3 x 17) are
    # from before the June 2026 cuts (to 25% and 20%: 97, 3 x 14); the Fireball here is lower still. A level up adds
    # ~10%: measure again (each play's note keeps the towers' HP).
    TOWER_DAMAGE = {"Fireball": 75, "Arrows": 42}
    TOWERS = {"enemy_left": (3, 5), "enemy_king": (8, 2), "enemy_right": (14, 5)}  # the tile a spell goes on
    FLIGHT = 3.0  # s: a spell thrown at a tower lands and its HP reads again before another follows
    QUIET = 2.0  # s without its HP going down: nothing of ours is taking the tower
    # ...unless a troop of ours stands at it (within ON_TOWER tiles of its spell tile): at 17:26 on 2026-10-01 our
    # Giant's last hit took a tower from 56 to rubble, the 56 unchanged for 2 s, and a Fireball went on the rubble.
    ON_TOWER = (3, 4)  # tiles across, tiles down
    TIEBREAK = 8.0  # s of overtime left: a Fireball thrown now (~3 s to land) still counts

    def __init__(self, brain, cards):
        self.brain, self.cards, self.cast = brain, cards, {}

    def new_battle(self, t):
        self.cast = {}
        if hasattr(self.brain, "new_battle"):
            self.brain.new_battle(t)

    def decide(self, state, t):
        spells = {base(c): i for i, c in enumerate(state.hand) if c and base(c) in self.TOWER_DAMAGE}
        towers, hit = getattr(state, "towers", None) or {}, getattr(state, "tower_hit", None) or {}
        hp = {tw: left for tw, left in (getattr(state, "tower_hp", None) or {}).items() if tw in self.TOWERS}
        time_left = getattr(state, "time_left", None)
        if getattr(state, "overtime", False) and time_left is not None and time_left <= self.TIEBREAK and hp:
            ready = [s for s in spells if self.cards[s][0] <= (state.elixir or 0)]
            if ready:
                weakest = min(hp, key=hp.get)
                self.cast[weakest] = t
                self.why = "finish (tiebreak)"
                return Play(spells[max(ready, key=self.TOWER_DAMAGE.get)], self.TOWERS[weakest])
        ours = [(u.x, u.y) for u in getattr(state, "units", None) or () if u.ours]
        keep = 0  # elixir kept for a spell that takes a tower alone once its QUIET is out
        for tower, left in sorted(hp.items(), key=lambda th: th[1]):
            (tx, ty), (dx, dy) = self.TOWERS[tower], self.ON_TOWER
            if (towers.get(tower) == "destroyed" or t - self.cast.get(tower, float("-inf")) < self.FLIGHT
                    or any(abs(x - tx) <= dx and 0 <= y - ty <= dy for x, y in ours)
                    or not spells or sum(self.TOWER_DAMAGE.values()) < left):  # both our spells, one after the
                # other: the one in hand chips it now (the user, 2026-10-08: their king at 144 for 9 s, the Fireball
                # in hand, the Arrows just gone on troops; 100 alone was short, so nothing went)
                continue
            if t - hit.get(tower, float("-inf")) < self.QUIET:
                keep = max(keep, min((self.cards[s][0] for s in spells if self.TOWER_DAMAGE[s] >= left), default=0))
                continue
            ready = [s for s in spells if self.cards[s][0] <= (state.elixir or 0)]
            alone = [s for s in ready if self.TOWER_DAMAGE[s] >= left]
            if ready:
                spell = min(alone, key=lambda s: self.cards[s][0]) if alone else max(ready, key=self.TOWER_DAMAGE.get)
                self.cast[tower] = t
                self.why = "finish"
                return Play(spells[spell], self.TOWERS[tower])
            if tower == "enemy_king" or not state.threats:
                return None  # save the elixir for it
        # The brain under it sees the elixir less what is kept: it plays what is left, its timers right
        under = replace(state, elixir=state.elixir - keep) if keep and state.elixir is not None else state
        play = self.brain.decide(under, t)
        self.why = getattr(self.brain, "why", None)  # why the play under it went: the play log says
        if play and keep and (card := base(state.hand[play.slot])) not in spells and (
                (state.elixir or 0) - self.cards[card][0] < keep):
            self.why = "keeping the finish"  # the situation bank, 20261007_214715: a Knight took the Fireball's 4
            return None
        return play


CARD_LEVELS = Path(__file__).with_name("card_levels.json")  # every card's numbers at every level: recording.card_levels
FRIENDLY_LEVEL = 11  # friendlies put every card and tower at level 11, both sides (the user, 2026-10-03)


@lru_cache(maxsize=1)
def _levels():
    return json.loads(CARD_LEVELS.read_text(encoding="utf-8"))


def card_level(card, level):
    """A card's official numbers at `level` -> {hp (a unit's), damage (a hit's; a spell's whole), tower_damage (a
    spell's on a crown tower), units}: those the file has; {} for a card it doesn't know."""
    c = _levels().get(base(card), {})
    out = {k: c[k][str(level)] for k in ("hp", "damage", "tower_damage") if str(level) in c.get(k, {})}
    return {**out, "units": c["units"]} if "units" in c else out


def kills(spell, ours, theirs):
    """The cards whose units our `spell` at level `ours` kills outright at their level `theirs`."""
    damage = card_level(spell, ours).get("damage")
    return frozenset(n for n in _levels() if damage and card_level(n, theirs).get("hp", damage + 1) <= damage)


def kills_at(spell, level):
    """kills() with both at `level` (a friendly)."""
    return kills(spell, level, level)


# Our spells' levels on the server: read off our deck (bot.deck, bot.loop at the menu: set_our_levels) once it is; till
# then level 3, as measured (Fireball 75 and Arrows 3 x 14 on a crown tower, 2026-10-03).
OUR_LEVELS = {"Fireball": 3, "Arrows": 3}
MEASURED_KILLS = {spell: frozenset(names) for spell, names in SPELL_KILLS.items()}  # the hand-made lists
THEIR_LEVEL = {}  # "level": theirs, once read (set_their_level): our levels' kill lists are redone against it


def set_their_level(level):
    """What our spells (at OUR_LEVELS) kill against an opponent at `level` (their king's badge: bot.eyes.read_level),
    from the card table; a name the table lacks (the detector's "Rascal Girls") keeps its measured entry."""
    THEIR_LEVEL["level"] = level
    for spell, measured in MEASURED_KILLS.items():
        SPELL_KILLS[spell] = kills(spell, OUR_LEVELS[spell], level) | {n for n in measured if not card_level(n, level)}


def set_our_levels(levels):
    """Our cards' levels ({card: level}, off our deck): our spells' among them set the Finisher's tower damage and,
    against their level once read, what they kill."""
    OUR_LEVELS.update({s: levels[s] for s in OUR_LEVELS if s in levels})
    Finisher.TOWER_DAMAGE = {s: card_level(s, OUR_LEVELS[s])["tower_damage"] for s in Finisher.TOWER_DAMAGE}
    if "level" in THEIR_LEVEL:
        set_their_level(THEIR_LEVEL["level"])


def friendly_levels():
    """Our spells at FRIENDLY_LEVEL from here on: the Finisher's tower damage (Fireball 159, Arrows 93) and what they
    kill there (Arrows: Archers, Bombers, Firecrackers, Wall Breakers too; Barbarians, 716, outlive a 688 Fireball).
    bot.loop --friendly calls it once; on the server our level-3 spells keep their measured numbers."""
    Finisher.TOWER_DAMAGE = {s: card_level(s, FRIENDLY_LEVEL)["tower_damage"] for s in Finisher.TOWER_DAMAGE}
    for spell in SPELL_KILLS:
        SPELL_KILLS[spell] = frozenset(SPELL_KILLS[spell]) | kills_at(spell, FRIENDLY_LEVEL)


BRAINS = {"giant": RuleBrain, "logbait": LogBaitBrain}  # --deck: the deck set in the game
