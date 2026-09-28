"""Decisions: State -> Play(slot, tile) or None (wait).

Tiles are the arena's 18 x 32 grid: x from the left, y from the opponent's king tower (0) to ours (31); the river is
rows 15-16. Troops go on our half only (pockets after a tower falls: later); spells anywhere.
"""
import json
from dataclasses import dataclass
from pathlib import Path

CARDS_JSON = Path("data/cards/_reference/cards.json")
COLS, ROWS = 18, 32
OWN_FIRST_ROW = 17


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


class RuleBrain:
    """M1: plays the starter deck without seeing troops. A Giant from the back of a lane when elixir allows, support
    troops behind it while it walks, the cheapest troop to the bridge when elixir is about to overflow, spells on the
    enemy princess tower of the lane. It only has to play whole matches legally; the learned brain replaces it."""
    LANES = (3, 14)  # columns of the left and right lane
    BACK, BRIDGE = 27, 18  # rows: behind our princess towers; our side of the bridge
    ENEMY_TOWER_ROW = 5
    TANKS = {"Giant"}
    PUSH_SECONDS = 8.0  # support goes behind the Giant this long after it is placed
    DEFENDERS = ("Mini P.E.K.K.A", "Knight", "Musketeer", "Archers", "Minions")  # best first
    SWARM = 4  # enemy markers in one group worth a spell
    DEFEND_GAP = 4.0  # s between defensive plays: let the last defender work
    OVERFLOW = 9.0  # elixir at which waiting wastes it

    def __init__(self, cards):
        self.cards, self.lane, self.push_until, self.defended_at = cards, 0, float("-inf"), float("-inf")

    def decide(self, state, t):
        if state.elixir is None:
            return None
        options = [(i, base(c)) for i, c in enumerate(state.hand)
                   if c and base(c) in self.cards and self.cards[base(c)][0] <= state.elixir]
        if state.threats:  # under attack: defend, or keep the elixir for the next defence
            return self._defend(state.threats, options, t)
        troops = [(i, c) for i, c in options if self.cards[c][1] == "Troop" and c not in self.TANKS]
        x = self.LANES[self.lane]
        for i, c in options:
            if c in self.TANKS and state.elixir >= 8:  # enough left over to support it
                self.push_until = t + self.PUSH_SECONDS
                return Play(i, (x, self.BACK))
        if t < self.push_until and troops:
            return Play(troops[0][0], (x, self.BACK))
        if state.elixir >= self.OVERFLOW:
            if troops:
                i, _ = min(troops, key=lambda o: self.cards[o[1]][0])
                self.lane = 1 - self.lane  # next overflow play goes to the other lane
                return Play(i, (x, self.BRIDGE))
            spells = [(i, c) for i, c in options if self.cards[c][1] == "Spell"]
            if spells:
                return Play(spells[0][0], (x, self.ENEMY_TOWER_ROW))
        return None

    def _defend(self, threats, options, t):
        """Arrows (else Fireball) on the biggest swarm; otherwise the best defender 2 tiles in front of the attacker
        nearest our king, never on the river. One play per DEFEND_GAP."""
        if t - self.defended_at < self.DEFEND_GAP:
            return None
        slot = {}
        for i, c in options:
            slot.setdefault(c, i)
        swarms = [th for th in threats if th[2] >= self.SWARM]
        play = None
        if swarms and (spell := next((s for s in ("Arrows", "Fireball") if s in slot), None)):
            x, y, _ = max(swarms, key=lambda th: th[2])
            play = Play(slot[spell], (min(max(x, 0), COLS - 1), min(max(y, 0), ROWS - 1)))
        elif defender := next((d for d in self.DEFENDERS if d in slot), None):
            x, y, _ = max(threats, key=lambda th: th[1])
            play = Play(slot[defender], (min(max(x, 0), COLS - 1), max(OWN_FIRST_ROW, min(ROWS - 1, y + 2))))
        if play and not legal(self.cards[dict(options)[play.slot]][1], play.tile):
            play = None  # a threat reading gone wrong must never become an illegal tap
        if play:
            self.defended_at = t
        return play
