"""The learned brain's offline test (spec: before BlueStacks): on videos it never trained on, how often it picks the
card the player picked (or waits when they waited), and puts it within 1 / 2 tiles of theirs, against a random legal
move and the rule brain; also for the starter deck's cards alone.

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


def evaluate(lessons, predict):
    n = Counter()
    for x in lessons:
        choice, tile = predict(x)
        if x["kind"] == "wait":
            n["waits"] += 1
            n["wait_ok"] += choice == 0
            continue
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
    return {"card": rate("card_ok", "plays"), "wait": rate("wait_ok", "waits"), "card_tile1": rate("tile1", "tiled"),
            "card_tile2": rate("tile2", "tiled"), "starter_card": rate("starter_card_ok", "starter_plays"),
            "starter_card_tile1": rate("starter_tile1", "starter_tiled"), "plays": n["plays"], "waits": n["waits"]}


def learned(brain):
    def predict(x):
        p = brain.choose(x["hand"], x["next"], x["elixir"], x["t_battle"], x["towers"], x["units"])
        return (0, None) if p is None else (p.slot + 1, p.tile)
    return predict


def random_legal(cards, seed=0):
    rng, enc = random.Random(seed), Encoder(["<unk>"], cards)

    def predict(x):
        playable = enc.encode(x["hand"], x["next"], x["elixir"], x["t_battle"], x["towers"], [])["playable"]
        choice = rng.choice([0] + [i + 1 for i, ok in enumerate(playable) if ok])
        if choice == 0:
            return 0, None
        ys, xs = np.nonzero(strict_tiles(x["hand"][choice - 1], x["towers"], cards))
        k = rng.randrange(len(ys))
        return choice, (int(xs[k]), int(ys[k]))
    return predict


def rule(cards):
    brains, enc = {}, Encoder(["<unk>"], cards)

    def predict(x):
        brain = brains.setdefault(x["clip"], RuleBrain(cards))
        units = [Unit(n, ux, uy, o, n in enc.air, n in enc.tank) for n, ux, uy, o in x["units"]]
        p = brain.decide(State("battle", hand=list(x["hand"]), next_card=x["next"], elixir=x["elixir"], units=units,
                               threats=threats(units)), x["t_battle"])
        return (0, None) if p is None else (p.slot + 1, p.tile)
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
    rows = {"learned": evaluate(lessons, learned(LearnedBrain(args.model, cards))),
            "rule brain": evaluate(lessons, rule(cards)), "random legal": evaluate(lessons, random_legal(cards))}
    keys = ("card", "wait", "card_tile1", "card_tile2", "starter_card", "starter_card_tile1")
    print(f"{args.split}: {rows['learned']['plays']} plays, {rows['learned']['waits']} waits")
    print(f"{'':14s}" + "".join(f"{k:>20s}" for k in keys))
    for name, m in rows.items():
        print(f"{name:14s}" + "".join(f"{m[k]:>20.3f}" for k in keys))
    ok = all(rows["learned"][k] > max(rows["rule brain"][k], rows["random legal"][k]) for k in ("card", "card_tile1"))
    print("PASS: beats the rule brain and a random legal move" if ok else "FAIL: doesn't beat both baselines")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"split": args.split, "pass": ok, **rows}, indent=2))


if __name__ == "__main__":
    main()
