"""The simulator brain: copy human ladder games (IL_Replay) in RoyaleSim, then measure the copy there.

    python -m sim.train --matches 50 --epochs 2 --games 20     # pilot: the whole pipeline in minutes
    python -m sim.train --matches 20000                         # the real clone (hours, GPU)
    python -m sim.train --eval-only runs/sim/clone              # measure a clone again

The recipe the public Clash Royale bots share (docs/HANDOFF.md, 2026-11-27): their plays come from replays (exact card,
tile, time; no vision), re-simulated play by play in the engine so every 0.5 s decision of both seats is a row; a
network learns to copy them (royaleimitate.clone: masked cross-entropy, best epoch on held-out matches); then it is
measured in the simulator, where a battle takes seconds instead of 4 minutes. PPO from the clone comes after.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from royalegym import CallableOpponent, DefendOpponent, FirstAffordableOpponent, evaluate, make_env
from royaleimitate import clone, from_replays
from royalelearn import Learner

# The Giant starter deck, in the engine's names (bot.brain's GIANT_DECK)
DECK = ["Knight", "Archer", "Giant", "Minions", "Fireball", "Arrows", "MiniPekka", "Musketeer"]
DATA = Path("data/il_replay")  # snapshot of VanguardX101/IL_Replay (252,238 ladder games)
RUNS = Path("runs/sim")


def build_env():
    """Both seats play our deck (the Learner needs a top-level function)."""
    return make_env(deck=DECK)


def learner():
    return Learner(build_env, save_dir=str(RUNS / "learner"), n_envs=1)


def measure(actor_dir, games):
    """The clone against the engine's two scripted bots, the same seeds both ways round -> {opponent: result}."""
    bot = Learner.load_policy(actor_dir, greedy=False)  # greedy never plays: waiting is the likeliest move each step
    me = CallableOpponent(lambda obs, mask: bot(obs))
    out = {}
    for name, opp in (("first_affordable", FirstAffordableOpponent()), ("defend", DefendOpponent())):
        r = evaluate(me, opp, build_env, games=games, names=("clone", name))
        print(f"clone vs {name}: {r}", flush=True)
        out[name] = str(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, default=1000, help="human games to replay (skipped ones don't count)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--games", type=int, default=100, help="simulator games per scripted opponent")
    ap.add_argument("--out", default=str(RUNS / "clone"))
    ap.add_argument("--eval-only", help="an actor folder: measure it, train nothing")
    args = ap.parse_args()
    if args.eval_only:
        return measure(args.eval_only, args.games)
    lrn = learner()
    demos = from_replays(lrn, RUNS / f"demos_{args.matches}", matches=args.matches, data_dir=DATA)
    digest = clone(lrn, demos, args.out, epochs=args.epochs)
    results = measure(args.out, args.games)
    log = RUNS / "runs.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M}", "matches": args.matches,
                            "epochs": args.epochs, "actor": args.out, "digest": digest, **results}) + "\n")


if __name__ == "__main__":
    main()
