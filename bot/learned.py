"""The learned brain (M2 part 2): what a pro would play in this spot, learned from the lessons. Everything the live
bot and the training share lives here, so the two can't see different inputs: the Encoder (a lesson or a live state
-> unit planes on the 18x32 grid, a numbers vector, hand tokens), the net, and LearnedBrain.decide(state, t)."""
import numpy as np

from bot.brain import COLS, ROWS, base
from bot.units import AIR, TANKS, card_name

PLANES = 7  # 0/1 our/their troops, 2/3 our/their air, 4/5 our/their buildings, 6 their tanks
MAX_COUNT = 3.0  # units per cell and plane: more counts as this many
TOWERS = ("enemy_left", "enemy_king", "enemy_right", "friendly_left", "friendly_king", "friendly_right")
TOWER_VALUE = {"up": 1.0, "destroyed": 0.0}  # anything else (unknown, not read): 0.5
MATCH_SECONDS = 300.0  # 3 min + overtime
SCALARS = 3 + len(TOWERS)  # elixir / 10, elixir read, seconds / 300, the towers
INPUTS = ("planes", "scalars", "theirs", "slots", "costs", "playable")
UNK = 0  # vocab[0] is "<unk>"


class Encoder:
    def __init__(self, vocab, cards):
        self.vocab, self.cards = list(vocab), cards
        self.index = {name: i for i, name in enumerate(self.vocab)}
        self.air = {card_name(c, cards) for c in AIR}
        self.tank = {card_name(c, cards) for c in TANKS}

    def token(self, name):
        return self.index.get(name, UNK) if name else UNK

    def cost(self, name):
        return self.cards.get(base(name), (None,))[0] if name else None

    def encode(self, hand, next_card, elixir, t_battle, towers, units):
        planes = np.zeros((PLANES, ROWS, COLS), np.float32)
        theirs = np.zeros(len(self.vocab), np.float32)
        for name, x, y, ours in units:
            x, y, side = min(COLS - 1, max(0, int(x))), min(ROWS - 1, max(0, int(y))), 0 if ours else 1
            planes[side, y, x] += 1
            if name in self.air:
                planes[2 + side, y, x] += 1
            if self.cards.get(base(name), (None, None))[1] == "Building":
                planes[4 + side, y, x] += 1
            if not ours:
                planes[6, y, x] += name in self.tank
                theirs[self.token(name)] = 1.0
        hand = (list(hand) + [None] * 4)[:4]
        costs = [self.cost(c) for c in hand]
        scalars = [0.0 if elixir is None else elixir / 10, float(elixir is not None),
                   min(t_battle, MATCH_SECONDS) / MATCH_SECONDS] + [TOWER_VALUE.get(towers.get(t), 0.5) for t in TOWERS]
        return {"planes": np.minimum(planes, MAX_COUNT) / MAX_COUNT,
                "scalars": np.array(scalars, np.float32),
                "theirs": theirs,
                "slots": np.array([self.token(c) for c in hand] + [self.token(next_card)], np.int64),
                "costs": np.array([(c or 0) / 10 for c in costs], np.float32),
                "playable": np.array([c is not None and (elixir is None or k is None or k <= elixir)
                                      for c, k in zip(hand, costs)], bool)}
