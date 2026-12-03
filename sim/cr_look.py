"""Play-time lookahead for the crforge bot: before a play, the battle as it stands is copied into K battles of a
scratch vector (VectorBattle.fork_from, as our seat knows it: the enemy's unseen hand dealt again, random numbers of
their own), each takes one candidate -- the network's top plays and waiting -- and the network plays both seats on
from there, all K in one batch, for `horizon` decisions. The candidate whose battle ends best wins: the result when it
ends, else the network's own value of our seat's position. `delay`: the candidate is given that many decisions on, our
seat waiting until then, as a play is live (10 ticks after the frame it was decided on). The live twin copies itself (sim.cr_live.Twin.fork_into,
its towers the game's); replay_of writes it as a replay document (sim.cr_imitate).

    python -m sim.cr_look --bot runs/cr/gy16/best.pt --games 32      # lookahead vs the plain bot, crforge
"""
import argparse
import time

import numpy as np
import torch

import sim.cr_live as C

ARENA = "Arena1"  # any arenas row: a written replay names one; the battle does not read it


def replay_of(twin):
    """The live twin's battle as a replay document (VectorEnv.replayJson's recipe, through the LiveBattle's env)."""
    import jpype

    def private(obj, name):
        f = obj.getClass().getDeclaredField(name)
        f.setAccessible(True)
        return f.get(obj)

    def call(obj, name):
        m = obj.getClass().getDeclaredMethod(name)
        m.setAccessible(True)
        return m.invoke(obj)

    env = private(twin.lb, "env")
    w = jpype.JClass("org.crforge.core.battle.replay.ScenarioWriter")(call(env, "tables"))
    battle = env.battle()
    plan = w.plan(battle, call(env, "deckLevels"), call(env, "arenas"))
    doc = w.write(plan, battle.getBattle().getTick())
    return str(jpype.JClass("com.fasterxml.jackson.databind.ObjectMapper")().writeValueAsString(doc))


class Look:
    def __init__(self, model, obs_ints, *, k=6, horizon=24, threads=12, samples=4, delay=0):
        from crforge_env import VectorBattle

        self.model, self.obs_ints, self.k, self.horizon, self.samples = model, obs_ints, k, horizon, samples
        self.delay = delay
        self.S = VectorBattle(k * samples, threads, install=C.INSTALL, tables=C.TABLES)
        self.s = self.S.schema
        self.last, self.forks = None, 0
        self.device = next(model.parameters()).device  # the network's: on the CPU a lookahead took 1.9 s (2026-12-03)

    def forward(self, obs, mask):
        with torch.no_grad():
            lg, v = self.model(torch.from_numpy(obs[:, : self.obs_ints].copy()).to(self.device),
                               torch.from_numpy(mask.astype(bool)).to(self.device))
        return lg.cpu(), v.cpu()

    def choose(self, fork, seat, obs, mask, first):
        """The action to play: `first` (the network's pick) unless another candidate does better a few seconds on.
        `fork(S, targets, seeds)`: copies of the battle now, as `seat` knows it, into S's battles `targets`."""
        t0 = time.perf_counter()
        logits, _ = self.forward(obs[None], mask[None])
        lg = logits[0].numpy()
        legal = np.flatnonzero(mask)
        top = [int(a) for a in legal[np.argsort(-lg[legal])]]
        cands = list(dict.fromkeys([first] + top[: self.k - 2] + [self.s.wait]))[: self.k]
        cands += [cands[0]] * (self.k - len(cands))
        cands = cands * self.samples  # each candidate in `samples` battles: the play-on is sampled, as the bot plays
        S, k = self.S, self.k * self.samples
        fork(S, list(range(k)), [self.forks + i for i in range(k)])
        self.forks += k
        score = np.full(k, np.nan)
        for step in range(self.delay + self.horizon):
            for side in (0, 1):
                o, m = S.observations[:, side], S.masks[:, side]
                m = m.copy()
                m[:, self.s.first_ability:] = 0
                lgt, _ = self.forward(o, m)
                # sampled: the network waits most decisions, so its likeliest action is nearly always the wait and a
                # greedy play-on is two players standing still (2026-12-02)
                S.actions[:, side] = torch.distributions.Categorical(logits=lgt).sample().numpy()
            if step < self.delay:
                S.actions[:, seat] = self.s.wait
            elif step == self.delay:  # a candidate no longer legal when it lands is a wait
                S.actions[:, seat] = np.where(S.masks[np.arange(k), seat][np.arange(k), cands] != 0, cands, self.s.wait)
            S.step()
            done = S.dones.astype(bool) & np.isnan(score)
            for i in np.flatnonzero(done):
                w = int(S.infos[i, self.s.info["winner"]])
                score[i] = 2.0 if w == seat else -2.0 if w in (0, 1) else 0.0
            if not np.isnan(score).any():
                break
        open_ = np.isnan(score)
        if open_.any():
            _, v = self.forward(S.observations[:, seat], S.masks[:, seat])
            score[open_] = v.numpy()[open_]
        score = score.reshape(self.samples, self.k).mean(0)
        cands = cands[: self.k]
        best = cands[int(np.argmax(score))]  # ties keep the network's own pick: it is listed first
        self.last = (time.perf_counter() - t0, cands, score)
        return best


class Fork:
    """The lookahead for a whole vector of battles at once (sim.cr_eval): the battles are forked as their seats know
    them (VectorBattle.fork_from: the enemy's unseen hand dealt again, random numbers of their own), not replayed, and
    every fork of every battle plays on in one batch. As Look: each candidate in `samples` forks, the network plays
    both seats for `horizon` decisions, a fork's score its result or the network's value of our seat's position."""

    def __init__(self, model, obs_ints, device, *, k=6, horizon=24, samples=4, lookers=40, threads=12, delay=0):
        from crforge_env import VectorBattle

        self.model, self.obs_ints, self.device = model, obs_ints, device
        self.k, self.horizon, self.samples, self.lookers, self.delay = k, horizon, samples, lookers, delay
        self.S = VectorBattle(lookers * k * samples, threads, install=C.INSTALL, tables=C.TABLES)
        self.s, self.forks = self.S.schema, 0

    def choose(self, v, envs, seats, logits, first):
        """envs: the battles of `v` whose pick `first` is a play; seats: our seat in each; logits: our masked ones
        (len(envs), actions). -> the action to play in each: `first` unless another candidate's forks end better."""
        out = np.array(first)
        for at in range(0, len(envs), self.lookers):  # ponytail: a chunk a scratch vector; a bigger vector if it is slow
            part = slice(at, at + self.lookers)
            out[part] = self._chunk(v, envs[part], seats[part], logits[part], out[part])
        return out

    def _chunk(self, v, envs, seats, logits, first):
        S, s, K = self.S, self.s, self.k * self.samples
        cands = np.zeros((len(envs), K), dtype=np.int64)
        for j, i in enumerate(envs):
            legal = torch.nonzero(logits[j] > -1e8).squeeze(1)
            top = legal[torch.argsort(-logits[j][legal])][: self.k - 2].tolist()
            c = list(dict.fromkeys([int(first[j])] + top + [s.wait]))[: self.k]
            cands[j] = (c + [c[0]] * (self.k - len(c))) * self.samples
            seeds = [self.forks + x for x in range(K)]
            self.forks += K
            S.fork_from(v, int(i), int(seats[j]), list(range(j * K, (j + 1) * K)), shuffles=seeds, seeds=seeds)
        used = np.arange(len(envs) * K)
        ours = np.repeat(seats, K)
        score = np.full(len(used), np.nan)

        def net(side):
            m = S.masks[used, side].astype(bool)
            m[:, s.first_ability:] = False
            with torch.no_grad():
                return self.model(torch.from_numpy(S.observations[used, side, : self.obs_ints]).to(self.device),
                                  torch.from_numpy(m).to(self.device))

        for step in range(self.delay + self.horizon):
            S.actions[:] = s.wait
            for side in (0, 1):
                S.actions[used, side] = torch.distributions.Categorical(logits=net(side)[0]).sample().cpu().numpy()
            if step < self.delay:
                S.actions[used, ours] = s.wait
            elif step == self.delay:
                c = cands.reshape(-1)
                S.actions[used, ours] = np.where(S.masks[used, ours][used, c] != 0, c, s.wait)
            S.step()
            for i in np.flatnonzero(S.dones[used].astype(bool) & np.isnan(score)):
                w = int(S.infos[i, s.info["winner"]])
                score[i] = 2.0 if w == ours[i] else -2.0 if w in (0, 1) else 0.0
            if not np.isnan(score).any():
                break
        if np.isnan(score).any():
            value = np.where(ours == 0, net(0)[1].cpu().numpy(), net(1)[1].cpu().numpy())
            score = np.where(np.isnan(score), value, score)
        best = score.reshape(len(envs), self.samples, self.k).mean(1).argmax(1)  # ties: the network's own pick, first
        return cands[np.arange(len(envs)), best]


def duel(args):
    """Our deck (seat 0) with lookahead against the field decks (seat 1), both the same network; --plain for the
    control without lookahead on the same battles."""
    from crforge_env import LadderConfig, VectorBattle

    from sim.cr_ppo import EVERY, OURS, ex, field, setup, slots

    from sim.cr_net import load

    torch.set_num_threads(4)
    names = field(args.games)
    G = VectorBattle(args.games, 4, install=C.INSTALL, tables=C.TABLES, config=LadderConfig(arena=ARENA))
    s = G.schema
    model, ck = load(args.bot, s, G.vocabulary_size, args.device)
    obs_ints = s.header_ints + ck.get("entities", 64) * s.entity_ints
    look = None if args.plain else Look(model, obs_ints, k=args.k, horizon=args.horizon, samples=args.samples)
    if args.mirror:  # both seats our deck: seat 0's extras (--aim, the lookahead) against the bare network
        names = [OURS] * args.games
    G.reset([5000 + i for i in range(args.games)], [list(EVERY[OURS])] * args.games, [list(EVERY[d]) for d in names],
            slots0=[slots(OURS, EVERY[OURS])] * args.games, slots1=[slots(d, EVERY[d]) for d in names],
            setup0=setup(), setup1=setup())
    result = np.full(args.games, np.nan)
    vocab = C.Twin().names if args.aim else None
    spent = []
    while np.isnan(result).any():
        acts = []
        for side in (0, 1):
            m = G.masks[:, side].copy()
            m[:, s.first_ability:] = 0
            if args.aim and side == 0:
                m = m.astype(bool)
                for i in range(args.games):
                    C.aim(s, vocab, G.observations[i, 0], m[i])
            with torch.no_grad():
                lg, _ = model(torch.from_numpy(G.observations[:, side, :obs_ints].copy()).to(args.device),
                              torch.from_numpy(m.astype(bool)).to(args.device))
            acts.append(torch.distributions.Categorical(logits=lg).sample().cpu().numpy())
        if look:
            for i in np.flatnonzero(np.isnan(result) & (acts[0] != s.wait)):
                m = G.masks[i, 0].copy()
                m[s.first_ability:] = 0
                acts[0][i] = look.choose(lambda S, to, seeds, i=i: S.fork_from(G, int(i), 0, to, shuffles=seeds, seeds=seeds),
                                         0, G.observations[i, 0], m.astype(bool), int(acts[0][i]))
                spent.append(look.last[0])
        G.actions[:, 0], G.actions[:, 1] = acts
        G.step()
        for i in np.flatnonzero(G.dones.astype(bool) & np.isnan(result)):
            w = int(G.infos[i, s.info["winner"]])
            result[i] = 1.0 if w == 0 else 0.5 if w == s.winner_draw else 0.0
    per = {d: result[[j for j, x in enumerate(names) if x == d]].mean() for d in dict.fromkeys(names)}
    ms = f", {1000 * np.mean(spent):.0f} ms a lookahead (p95 {1000 * np.percentile(spent, 95):.0f})" if spent else ""
    print(f"{'plain' if args.plain else 'lookahead'}: {result.sum():g}/{args.games} ({result.mean():.0%}){ms}")
    print("  " + ", ".join(f"{d} {x:.0%}" for d, x in per.items() if d in ("pekka bridge", "user pekka", "bridge spam")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", required=True)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=24, help="decisions (4 a second)")
    ap.add_argument("--samples", type=int, default=4, help="battles a candidate")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--aim", action="store_true", help="seat 0's spells only where they reach an enemy (sim.cr_live.aim)")
    ap.add_argument("--mirror", action="store_true", help="seat 1 plays our deck too")
    duel(ap.parse_args())
