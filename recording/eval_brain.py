"""The learned brain's offline test (spec: before BlueStacks): on videos it never trained on, how often it picks the
card the player picked and puts it within 1 / 2 tiles of theirs, against a random legal move and the rule brain;
also for the starter deck's cards alone, and on the hands that hold 3-4 starter-deck cards, like the bot's own (the
starter-card numbers over all hands flatter the rule brain: in a pro's mixed hand the one starter card is the only
card it knows how to play, so it is "right" whenever the pro played that card). Timing (play when they played,
wait when they waited) is scored apart: a brain that waits whenever unsure would otherwise score 0 on card choice
however well it picks cards.

    python -m recording.eval_brain                   # test split -> table + models/brain/eval.json

The rule brain is fed each clip's lessons in order but its plays aren't carried out, so its timers (push, defend gap)
drift from what it would do live: a baseline, not its live strength.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from bot.brain import RuleBrain, base, load_cards
from bot.eyes import State
from bot.learned import Encoder, LearnedBrain, strict_tiles
from bot.units import Unit, threats
from recording.brain_data import read, split

STARTER = {"Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"}


def evaluate(lessons, predict, only=None):
    """predict(lesson, force) -> (choice, tile): choice 0 = wait, 1-4 = hand slot as the lessons count them; tile
    (x, y) for the card it chose, or None. force: pick a card, never wait. play / wait: how often it played when the
    player played and waited when they waited (force off); card, card_tile1/2: with force on, the player's card and
    a tile within 1 / 2 of theirs. only: a set of (clip, t): score those lessons alone (the rule brain's plays)."""
    n = Counter()
    for x in lessons:
        if only is not None and (x["clip"], x["t"]) not in only:
            continue
        choice, _ = predict(x, False)
        if x["kind"] == "wait":
            n["waits"] += 1
            n["wait_ok"] += choice == 0
            continue
        n["play_ok"] += choice != 0
        choice, tile = predict(x, True)
        for pre in ("", "starter_") if base(x["card"]) in STARTER else ("",):
            n[pre + "plays"] += 1
            ok = choice == x["slot"]
            n[pre + "card_ok"] += ok
            if x["tile"] is not None:
                n[pre + "tiled"] += 1
                d = max(abs(tile[0] - x["tile"][0]), abs(tile[1] - x["tile"][1])) if ok and tile else 99
                n[pre + "tile1"] += d <= 1
                n[pre + "tile2"] += d <= 2
    rate = lambda a, b: n[a] / max(1, n[b])  # noqa: E731
    return {"card": rate("card_ok", "plays"), "play": rate("play_ok", "plays"), "wait": rate("wait_ok", "waits"),
            "card_tile1": rate("tile1", "tiled"),
            "card_tile2": rate("tile2", "tiled"), "starter_card": rate("starter_card_ok", "starter_plays"),
            "starter_card_tile1": rate("starter_tile1", "starter_tiled"), "plays": n["plays"], "waits": n["waits"]}


def learned(brain):
    def predict(x, force):
        p = brain.choose(x["hand"], x["next"], x["elixir"], x["t_battle"], x["towers"], x["units"], force)
        return (0, None) if p is None else (p.slot + 1, p.tile)
    return predict


def random_legal(cards, seed=0):
    rng, enc = random.Random(seed), Encoder(["<unk>"], cards)

    def predict(x, force):
        playable = enc.encode(x["hand"], x["next"], x["elixir"], x["t_battle"], x["towers"], [])["playable"]
        options = ([] if force else [0]) + [i + 1 for i, ok in enumerate(playable) if ok]
        if not options:
            return 0, None
        choice = rng.choice(options)
        if choice == 0:
            return 0, None
        ys, xs = np.nonzero(strict_tiles(x["hand"][choice - 1], x["towers"], cards))
        k = rng.randrange(len(ys))
        return choice, (int(xs[k]), int(ys[k]))
    return predict


def rule(cards):
    brains, said, enc = {}, {}, Encoder(["<unk>"], cards)

    def predict(x, force):  # no force for the rule brain: its wait stays a wait (a miss on card choice)
        key = (x["clip"], x["t"])
        if key not in said:  # asked once per lesson: a second decide() would move its timers
            said[key] = decide(x)
            if said[key][0]:
                predict.played.add(key)
        return said[key]

    def decide(x):
        brain = brains.setdefault(x["clip"], RuleBrain(cards))
        units = [Unit(n, ux, uy, o, n in enc.air, n in enc.tank) for n, ux, uy, o in x["units"]]
        p = brain.decide(State("battle", hand=list(x["hand"]), next_card=x["next"], elixir=x["elixir"], units=units,
                               threats=threats(units)), x["t_battle"])
        return (0, None) if p is None else (p.slot + 1, p.tile)
    predict.played = set()  # the lessons it chose to play on: where it's compared with the learned brain
    return predict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plays", default="data/plays")
    ap.add_argument("--model", default="models/brain/best.pt")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--out", default="models/brain/eval.json")
    args = ap.parse_args()
    cards = load_cards()
    lessons = [x for x in read(args.plays) if split(x["clip"]) == args.split]
    brain, rule_brain = learned(LearnedBrain(args.model, cards)), rule(cards)
    rows = {"learned": evaluate(lessons, brain), "rule brain": evaluate(lessons, rule_brain),
            "random legal": evaluate(lessons, random_legal(cards))}
    # the rule brain can't be made to pick a card, so it's compared where it did pick one
    on_rule = {"learned": evaluate(lessons, brain, rule_brain.played),
               "rule brain": evaluate(lessons, rule_brain, rule_brain.played)}
    heavy = [x for x in lessons if sum(1 for c in x["hand"] if c and base(c) in STARTER) >= 3]
    own = {"learned": evaluate(heavy, brain), "rule brain": evaluate(heavy, rule_brain),
           "random legal": evaluate(heavy, random_legal(cards))}
    keys = ("card", "card_tile1", "card_tile2", "starter_card", "starter_card_tile1", "play", "wait")
    for title, table in ((f"{args.split}: {rows['learned']['plays']} plays, {rows['learned']['waits']} waits", rows),
                         (f"on the {on_rule['rule brain']['plays']} plays where the rule brain played", on_rule),
                         (f"on the {own['learned']['plays']} plays and {own['learned']['waits']} waits from hands "
                          "holding 3-4 starter-deck cards, like the bot's own", own)):
        print(title)
        print(f"{'':14s}" + "".join(f"{k:>20s}" for k in keys))
        for name, m in table.items():
            print(f"{name:14s}" + "".join(f"{m[k]:>20.3f}" for k in keys))
    ok = all(rows["learned"][k] > rows["random legal"][k] and on_rule["learned"][k] > on_rule["rule brain"][k]
             for k in ("card", "card_tile1"))
    print("PASS: beats a random legal move, and the rule brain where it played" if ok
          else "FAIL: doesn't beat both baselines")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"split": args.split, "pass": ok, **rows, "on_rule_plays": on_rule,
                                          "starter_hands": own}, indent=2))


if __name__ == "__main__":
    main()
