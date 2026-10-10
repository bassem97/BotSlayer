"""python -m recording.test_value_model"""
import random

import numpy as np

from recording.value_model import auc, held_out, play_features, report, state_features


def example(i, card, swing):
    return {"clip": f"bot_{i // 10}.mp4", "card": card, "tile": [3, 20], "why": "net", "elixir": 5.0,
            "units": [["Knight", 3, 21, False]], "left": 100.0, "ot": False, "swing": swing,
            "hp": {"enemy_left": 2000, "enemy_right": None, "friendly_left": 1900, "friendly_right": 1900}}


def test_auc_ranks_gains_over_losses():
    y = np.array([100, -100, 50, -50])
    assert auc(np.array([1.0, 0.0, 2.0, -1.0]), y) == 1.0 and auc(np.array([0.0, 1.0, -1.0, 2.0]), y) == 0.0


def test_the_play_adds_what_the_card_tells_on_unseen_matches():
    rnd = random.Random(0)
    xs = [example(i, c, (300 if c == "Giant" else -300) + rnd.gauss(0, 50))
          for i, c in enumerate(rnd.choice(["Giant", "Knight"]) for _ in range(400))]
    v, y = held_out(xs, state_features)
    q, _ = held_out(xs, lambda x: state_features(x) + play_features(x))
    assert auc(q, y) > 0.95 and abs(auc(v, y) - 0.5) < 0.15, (auc(q, y), auc(v, y))  # the state alone can't tell
    assert "Q (state + play)" in report(xs)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
