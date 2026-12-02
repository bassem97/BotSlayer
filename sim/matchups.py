"""A deck bot's win rate against each field deck, the same network on both seats, both seats with their Evo forms
(sim.decks.FIELD_EVOS) and the real game's tap delay: which matchups training should lean on.

    python -m sim.matchups --bot runs/sim/ppo_gyfield/bot_v2 --deck "user graveyard" --evolved Knight,FirespiritHut
"""
import argparse

from royalegym import make_env
from royaleimitate import replays as R
from royalelearn import Learner

from sim.decks import DECKS, EXTRA_DECKS, FIELD_EVOS
from sim.ppo import DELAY_TICKS, EvoDeckCurriculum


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", required=True)
    ap.add_argument("--deck", default="user graveyard")
    ap.add_argument("--evolved", default="Knight,FirespiritHut")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--skip", default="", help="field decks already measured, comma-separated")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(2)  # one battle at a time: torch's default (a thread a core) took 18 of 24 cores from training
    bot = Learner.load_policy(args.bot, greedy=False)
    rates = {}
    for name, cards in {**DECKS, **EXTRA_DECKS}.items():
        if name == args.deck or name in args.skip.split(","):
            continue
        m = EvoDeckCurriculum(DECKS[args.deck], evolved=args.evolved.split(","), seat="blue", pool=[cards],
                              field_evolved=[[cards, FIELD_EVOS[name]]])
        env = make_env(state_mutator=m, command_delay_ticks=DELAY_TICKS)
        won = 0.0
        for g in range(args.games):
            obs, _ = env.reset(seed=g)
            while env.agents:
                obs, *_ = env.step({a: int(bot(obs[a])) for a in env.agents})
            w = R._battle_env(env).battle_state.winner  # 0: blue, our deck
            won += 0.5 if w == -1 else float(w == 0)
        rates[name] = won / args.games
        print(f"{args.deck} vs {name}: {won:g}/{args.games}", flush=True)
    print("\nweakest first:")
    for name in sorted(rates, key=rates.get):
        print(f"  {rates[name]:5.0%}  {name}")


if __name__ == "__main__":
    main()
