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
from collections import Counter
from datetime import datetime
from pathlib import Path

from royalegym import CallableOpponent, DefendOpponent, FirstAffordableOpponent, evaluate, make_env
import royaleimitate.replays as replays
from royaleimitate import clone, from_replays
from royalelearn import Learner

# Training uses every game's own decks (all the cards the engine has). Only the test below picks decks: the Giant
# starter deck (the live bot's, in the engine's names), and random decks for every card.
DECK = ["Knight", "Archer", "Giant", "Minions", "Fireball", "Arrows", "MiniPekka", "Musketeer"]
DATA = Path("data/il_replay")  # snapshot of VanguardX101/IL_Replay (252,238 ladder games)
RUNS = Path("runs/sim")


def build_env():
    """Both seats play the Giant deck (the Learner needs a top-level function)."""
    return make_env(deck=DECK)


def build_env_random():
    """Eight random cards a seat, new each battle: how the clone plays across all the cards."""
    return make_env(deck="random")


# RoyaleAPI's keys for three cards RoyaleSim models under the client's own names, missing from royaleimitate 0.2.17's
# replay_cards.json, so every game with one was skipped as "card not in the catalogue" (1 in 6 games). The engine plays
# them (its tests dark_magic.rs, enchant.rs; MergeMaiden picks its form by elixir: 6+ flying, 3+ ground).
replays.CARD_NAMES.update({"void": "DarkMagic", "rune-giant": "GiantBuffer", "spirit-empress": "MergeMaiden"})

KEPT = Counter()  # games the engine refused part-way, kept up to there: why -> how many


def replay_keeping_partial(env, battle, plan, seed):
    """royaleimitate.replays._replay (0.2.17), except that a game the engine refuses part-way keeps its decisions up
    to the refusal instead of being dropped whole (the user, 2026-11-27: "don't drop anything"). The reasons:
    "play refused by the engine" (the re-run drifted from the real game, e.g. a tower still standing that fell in the
    real one) and "card not in hand" (its cycle went out of step). Up to there the rows are as good as any. A game
    refused at its first decision has nothing to keep and is still skipped. Games with a card the engine doesn't have
    (Void, Rune Giant, Spirit Empress in RoyaleSim 0.1.59) never reach this: nothing can replay them."""
    from collections import deque

    import numpy as np
    from royalegym.protocol import EMPTY_CARD, MatchSetup, ShuffleMode

    names = {card.name: card.card_id for card in battle.engine.cards()}
    parser = battle.action_parser
    tiles_x, tiles_y = parser.nx // parser.pitch_div, parser.ny // parser.pitch_div
    setup = MatchSetup(decks=[[names[name] for name in deck] for deck in plan.decks], shuffle=int(ShuffleMode.NONE))
    obs, _info = env.reset(seed=seed, options={"setup": setup})
    waiting = [deque(plan.plays[0]), deque(plan.plays[1])]
    rows, step = [], 0

    def stop(why):
        if not rows:
            return why
        KEPT[why] += 1
        return rows

    while env.agents:
        state = battle.battle_state
        actions = {}
        for seat, agent in enumerate(replays._AGENTS):
            action = 0
            queue = waiting[seat]
            if queue and queue[0].tick <= state.tick:
                play = queue.popleft()
                hand = list(state.players[seat].hand)
                card = names[play.card]
                if card not in hand or card == EMPTY_CARD:
                    return stop("card not in hand")
                x = min(play.x * parser.nx // (tiles_x * replays._UNITS_PER_TILE), parser.nx - 1)
                y = min(play.y * parser.ny // (tiles_y * replays._UNITS_PER_TILE), parser.ny - 1)
                if seat == 1:  # Red acts in its own frame, turned half a turn
                    x, y = parser.nx - 1 - x, parser.ny - 1 - y
                action = parser.encode(hand.index(card), x, y)
                if not obs[agent]["action_mask"][action]:
                    return stop("play refused by the engine")
            actions[agent] = action
            rows.append((agent, {k: np.array(v) for k, v in obs[agent].items()}, action, step))
        obs, _rewards, _terminated, _truncated, _info = env.step(actions)
        step += 1
    return rows


def learner():
    return Learner(build_env, save_dir=str(RUNS / "learner"), n_envs=1)


def measure(actor_dir, games):
    """The clone against the engine's two scripted bots, the same seeds both ways round, with the Giant deck and with
    random decks -> {"deck/opponent": result}."""
    bot = Learner.load_policy(actor_dir, greedy=False)  # greedy never plays: waiting is the likeliest move each step
    me = CallableOpponent(lambda obs, mask: bot(obs))
    out = {}
    for deck, env in (("giant", build_env), ("random", build_env_random)):
        for name, opp in (("first_affordable", FirstAffordableOpponent()), ("defend", DefendOpponent())):
            r = evaluate(me, opp, env, games=games, names=("clone", name))
            print(f"{deck} decks, clone vs {name}: {r.wins}-{r.losses}-{r.draws} ({r})", flush=True)
            out[f"{deck}/{name}"] = str(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, default=1000, help="human games to replay (skipped ones don't count)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--games", type=int, default=100, help="simulator games per scripted opponent")
    ap.add_argument("--out", default=str(RUNS / "clone"))
    ap.add_argument("--eval-only", help="an actor folder: measure it, train nothing")
    ap.add_argument("--deck", help="only games where a player used this deck of sim.decks.DECKS (e.g. 'user graveyard'): "
                                   "the guide's recipe, clone the deck you'll play, then PPO on top")
    ap.add_argument("--overlap", type=int, default=6, help="with --deck: cards of the 8 a player's deck must share")
    ap.add_argument("--drop-partial", action="store_true",
                    help="royaleimitate's own replay: a game the engine refuses part-way is dropped whole")
    args = ap.parse_args()
    if args.eval_only:
        return measure(args.eval_only, args.games)
    if not args.drop_partial:
        replays._replay = replay_keeping_partial
    keep, tag = None, ""
    if args.deck:
        from sim.decks import DECKS

        mine = set(DECKS[args.deck])
        keep = lambda match: any(len(mine & set(deck)) >= args.overlap for deck in match.decks)  # noqa: E731
        tag = f"_{args.deck.replace(' ', '-')}{args.overlap}"
    lrn = learner()
    demos = from_replays(lrn, RUNS / f"demos_{args.matches}{tag}{'' if args.drop_partial else '_partial'}",
                         matches=args.matches, data_dir=DATA, keep=keep)
    print(f"kept part-way: {dict(KEPT) or 'none'} (counted as written above)", flush=True)
    digest = clone(lrn, demos, args.out, epochs=args.epochs)
    results = measure(args.out, args.games)
    log = RUNS / "runs.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M}", "matches": args.matches,
                            "epochs": args.epochs, "actor": args.out, "digest": digest, **results}) + "\n")


if __name__ == "__main__":
    main()
