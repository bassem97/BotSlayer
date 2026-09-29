"""Checks for the learned brain's shared parts (bot/learned.py). Run: python -m tests.test_learned"""
from bot.brain import load_cards
from bot.learned import Encoder

CARDS = load_cards()
VOCAB = ["<unk>", "Knight", "Minions", "Giant", "Cannon"]


def test_encoder_puts_units_on_their_cells_and_masks_what_cannot_be_played():
    enc = Encoder(VOCAB, CARDS)
    x = enc.encode(["Knight", None, "Giant", "Berserker"], "Minions", 4.0, 350.0,
                   {"enemy_left": "destroyed", "friendly_king": "unknown"},
                   [("Minions", 3, 20, False), ("Giant", 9, 18, False), ("Cannon", 8, 24, True), ("Knight", 40, -3, True)])
    p = x["planes"]
    assert p.shape == (7, 32, 18)
    assert p[1, 20, 3] > 0 and p[3, 20, 3] > 0 and p[6, 20, 3] == 0  # their Minions: a troop, flying, no tank
    assert p[6, 18, 9] > 0 and p[4, 24, 8] > 0 and p[0, 24, 8] > 0  # their Giant: a tank; our Cannon: a building
    assert p[0, 0, 17] > 0  # off the grid: clamped to the nearest cell
    assert list(x["slots"]) == [1, 0, 3, 0, 2]  # Berserker isn't in the vocabulary: <unk>
    assert list(x["playable"]) == [True, False, False, True]  # empty slot; Giant 5 > 4 elixir; unknown cost: allowed
    s = x["scalars"]
    assert s[2] == 1.0 and s[3] == 0.0 and s[7] == 0.5 and s[4] == 0.5  # 300 s cap; enemy_left down; unknown; missing
    assert x["theirs"][2] == 1 and x["theirs"][3] == 1 and x["theirs"][4] == 0  # their Minions and Giant, not our Cannon
    y = enc.encode(["Knight", "Giant", "Minions", "Cannon"], None, None, 0.0, {}, [])
    assert all(y["playable"]) and y["scalars"][1] == 0.0  # elixir unread: nothing masked for cost


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
