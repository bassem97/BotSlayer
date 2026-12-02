"""Play-time lookahead: before a play, try the network's few best candidates (and waiting) in a twin of the battle and
keep the one that comes out ahead a few seconds later. The public bots' biggest single gain (2026-11-28 research:
+71% against the same bot without it; 0.625 -> 0.944 against a scripted one).

The twin is a fresh RoyaleSim battle started from the moment as the bot knows it (MatchSetup: clock, both elixirs,
tower HP, every unit as a spawn at its spot and HP, our hand in order, their deck guessed from the cards they have
shown), then played forward with the network on both seats.

    python -m sim.lookahead --model runs/sim/ppo_w4 --games 20     # network + lookahead vs the network, simulator
"""
import argparse
import time
from collections import Counter

import numpy as np
import royalegym.protocol as P
from royalegym import make_env
from royaleimitate import replays as R

DELAY_TICKS = 22  # the live tap-to-land delay, ~1.1 s
# Their unshown cards: common ones, so the twin's opponent has a believable hand before they've cycled their deck.
FILL = ["Knight", "Fireball", "Musketeer", "Zap", "Valkyrie", "Log", "HogRider", "Archer", "MiniPekka", "Arrows"]


class Twin:
    """A RoyaleSim battle started from a BattleState, played forward by `policy` on both seats."""

    def __init__(self, policy, delay=DELAY_TICKS):
        self.policy = policy
        self.env = make_env(deck="random", command_delay_ticks=delay)
        self.env.reset(seed=0)
        engine = R._battle_env(self.env).engine
        self.arena, self.cards = engine.arena(), list(engine.cards())
        self.ids = {c.name: c.card_id for c in self.cards}

    def setup(self, st, their_plays):
        """BattleState (ours = team 0) + their plays so far (card ids, oldest first) -> MatchSetup."""
        me = st.players[0]
        ours = [c for c in list(me.hand) + [me.next_card] if c != P.EMPTY_CARD]
        # ponytail: our deck beyond hand + next repeats them; the twin only plays a few seconds, rarely past the next card
        ours = (ours * 8)[:8] if ours else [self.ids["Knight"]] * 8
        recent = list(dict.fromkeys(reversed(their_plays)))[:4]  # their last plays sit behind their hand
        seen = list(dict.fromkeys(their_plays))
        theirs = [c for c in seen if c not in recent] + [c for c in reversed(recent)]
        theirs += [self.ids[n] for n in FILL if self.ids[n] not in theirs]
        spawns = []
        for e in st.entities:
            if e.tower_slot >= 0:
                continue
            info = self.cards[e.card_id]
            hp = -1 if e.hp <= 0 or e.hp >= info.hitpoints else int(e.hp)
            spec = P.SpawnSpec(team=e.team, card_id=e.card_id, x=int(e.x), y=int(e.y), hp=hp)
            if P.spawn_violation(self.arena, self.cards, spec) is None:
                spawns.append(spec)
        return P.MatchSetup(decks=[ours, theirs[:8]], shuffle=int(P.ShuffleMode.NONE), start_tick=int(st.tick),
                            elixir_milli=[int(st.players[0].elixir_milli), int(st.players[1].elixir_milli)],
                            tower_hp=[list(map(int, st.players[t].tower_hp)) for t in (0, 1)], spawns=spawns)

    def rollout(self, setup, first, steps, seed):
        """Play `first` (our action index) now, then `steps` decisions of the network on both seats -> score."""
        obs, _ = self.env.reset(seed=seed, options={"setup": setup})
        start = R._battle_env(self.env).battle_state
        for i in range(steps):
            if not self.env.agents:
                break
            acts = {a: int(self.policy(obs[a])) for a in self.env.agents}
            if i == 0:
                acts["blue"] = first
            obs, *_ = self.env.step(acts)
        return score(start, R._battle_env(self.env).battle_state, self.cards)


def board(st, team, cards):
    """The elixir worth of a team's units on the board, each counted by its remaining HP."""
    per_card = Counter(e.card_id for e in st.entities if e.tower_slot < 0 and e.team == team)
    worth = 0.0
    for e in st.entities:
        if e.tower_slot < 0 and e.team == team:
            c = cards[e.card_id]
            worth += c.elixir * max(0, e.hp) / max(1, c.hitpoints or e.max_hp or 1) / per_card[e.card_id]
    return worth


def score(a, b, cards):
    """How much better team 0 stands at `b` than at `a`: tower HP traded (1 a thousand), crowns, the board's worth."""
    if b.game_over and b.winner >= 0:
        return 100.0 if b.winner == 0 else -100.0
    lost = [sum(a.players[t].tower_hp) - sum(b.players[t].tower_hp) for t in (0, 1)]
    crowns = (b.players[0].crowns - a.players[0].crowns) - (b.players[1].crowns - a.players[1].crowns)
    worth = (board(b, 0, cards) - board(a, 0, cards)) - (board(b, 1, cards) - board(a, 1, cards))
    return (lost[1] - lost[0]) / 1000 + 3 * crowns + 0.3 * worth


class Lookahead:
    """Picks among the network's candidates by rolling each forward in the twin."""

    def __init__(self, policy, k=3, rollouts=2, steps=12, samples=24):
        self.twin, self.policy = Twin(policy), policy
        self.k, self.rollouts, self.steps, self.samples = k, rollouts, steps, samples

    def candidates(self, obs, first):
        drawn = Counter(int(self.policy(obs)) for _ in range(self.samples))
        plays = [a for a, _ in drawn.most_common() if a not in (0, first)]
        return [first] + plays[: self.k - 1] + [0]

    def choose(self, st, obs, first, their_plays):
        """BattleState + the network's own pick -> the action to play (0 = wait)."""
        if first == 0:
            return 0
        setup = self.twin.setup(st, their_plays)
        best, best_score = first, None
        for a in self.candidates(obs, first):
            s = np.mean([self.twin.rollout(setup, a, self.steps, seed) for seed in range(self.rollouts)])
            if best_score is None or s > best_score + 1e-9:
                best, best_score = a, s
        return best


def setup_env(against):
    """The battle env: random decks, or (`against` a field deck name) our Graveyard deck with its Evos against that
    deck with its own, both seats with the live tap delay -- the RoyaleBot setup."""
    if not against:
        return lambda: make_env(deck="random")
    from sim.decks import DECKS, EXTRA_DECKS, FIELD_EVOS
    from sim.ppo import DELAY_TICKS as LIVE_DELAY, EvoDeckCurriculum

    every = {**DECKS, **EXTRA_DECKS}
    return lambda: make_env(command_delay_ticks=LIVE_DELAY, state_mutator=EvoDeckCurriculum(
        every["user graveyard"], evolved=["Knight", "FirespiritHut"], seat="blue", pool=[every[against]],
        field_evolved=[[every[against], FIELD_EVOS.get(against, [])]]))


def duel(model, games, seed0=0, make=setup_env(None)):
    """The network with lookahead (blue) against the same network without (red), random decks; their deck known to
    the lookahead only as the cards they have played, as live."""
    from royalelearn import Learner

    bot = Learner.load_policy(model, greedy=False)
    look = Lookahead(bot)
    wins = losses = draws = 0
    spent, asked = 0.0, 0
    for g in range(games):
        env = make()
        obs, _ = env.reset(seed=seed0 + g)
        battle = R._battle_env(env)
        their, last_hand = [], list(battle.battle_state.players[1].hand)
        while env.agents:
            st = battle.battle_state
            hand = list(st.players[1].hand)
            their += [c for c in last_hand if c not in hand and c != P.EMPTY_CARD]  # cards that left their hand
            last_hand = hand
            first = int(bot(obs["blue"]))
            if first:
                t = time.time()
                first = look.choose(st, obs["blue"], first, their)
                spent, asked = spent + time.time() - t, asked + 1
            obs, *_ = env.step({"blue": first, "red": int(bot(obs["red"]))})
        w = battle.battle_state.winner
        wins, losses, draws = wins + (w == 0), losses + (w == 1), draws + (w == -1)
        print(f"game {g + 1}: {'win' if w == 0 else 'loss' if w == 1 else 'draw'}  ({wins}-{losses}-{draws}; "
              f"{spent / max(1, asked):.2f} s a lookahead)", flush=True)
    return wins, losses, draws


def plain(model, games, seed0=0, make=setup_env(None)):
    """The control for duel(): the same battles with the network alone on both seats (the seat and seeds' own bias)."""
    from royalelearn import Learner

    bot = Learner.load_policy(model, greedy=False)
    result = [0, 0, 0]
    for g in range(games):
        env = make()
        obs, _ = env.reset(seed=seed0 + g)
        while env.agents:
            obs, *_ = env.step({a: int(bot(obs[a])) for a in env.agents})
        result[[0, 1, 2][R._battle_env(env).battle_state.winner]] += 1  # winner -1 (draw) -> index 2
    return tuple(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/sim/ppo_w4")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0, help="first battle seed (blue wins ~58% of seeds 0-59 by itself)")
    ap.add_argument("--plain", action="store_true", help="the control: the network without lookahead on both seats")
    ap.add_argument("--against", default="", help="a field deck: our Graveyard deck (Evos, tap delay) against it")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(2)
    make = setup_env(args.against)
    if args.plain:
        print("plain vs plain: %d-%d-%d" % plain(args.model, args.games, args.seed0, make))
    else:
        print("lookahead vs plain: %d-%d-%d" % duel(args.model, args.games, args.seed0, make))


if __name__ == "__main__":
    main()
