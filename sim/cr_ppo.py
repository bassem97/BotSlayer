"""PPO on crforge (the tick-exact simulator, on Null's own game data 16.635.93): our deck as Null's deals it (Evo Knight,
Evo Furnace, Hero Ice Wizard) against the field decks with their Evos, Pekka bridge / user Pekka / bridge spam weighted.

The network, the reward (result + tower balance) and the update are crforge's examples/ppo.py, imported as they are.
What is ours: the decks, the opponents (self-play, a league of our past versions on the field seat, crforge's
ScriptedBot, --field-bot: a network of other people's play on the field seat), and the promotion gate (a version is
kept as `best` only when it beats the best on our matchups).

    python -m sim.cr_ppo --out runs/cr/gy --hours 24
"""
import argparse
import csv
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from sim.decks import DECKS, EXTRA_DECKS, FIELD_EVOS

CRFORGE = Path(__file__).resolve().parents[2] / "crforge"
INSTALL = str(CRFORGE / "env/build/install/env")
TABLES = str(Path.home() / ".crforge/tables/16.635.93")
JAVA = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
os.environ["JAVA_HOME"] = JAVA  # this PC's JAVA_HOME names Java 17; crforge needs 21
_spec = importlib.util.spec_from_file_location("crforge_ppo", CRFORGE / "python/examples/ppo.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

EVERY = {**DECKS, **EXTRA_DECKS}
OURS = "user graveyard"
OUR_FORMS = {"Knight": 1, "FirespiritHut": 1, "IceWizard": 2}  # Null's: Evo Knight, Evo Furnace, Hero Ice Wizard
WEIGHTS = {"pekka bridge": 3, "user pekka": 3, "bridge spam": 3}
LEVEL = 16  # Null's ladder: towers and cards at 16 (live King Tower 7728, Princess 4858, Knight 2822; 2026-12-01)


def setup():
    from crforge_env import SideSetup

    return SideSetup(king_level=LEVEL, tower_level=LEVEL, card_levels=[LEVEL] * 8)


def slots(name, deck):
    return [OUR_FORMS.get(c, 0) for c in deck] if name == OURS else [int(c in FIELD_EVOS.get(name, ())) for c in deck]


def field(n):
    """n field deck names, each drawn as often as its weight, spread evenly."""
    pool = [d for d in EVERY if d != OURS for _ in range(WEIGHTS.get(d, 1))]
    return [pool[i % len(pool)] for i in range(n)]


def sample(logits):
    return Categorical(logits=logits).sample()


class Battles:
    """A VectorBattle whose battle i is our deck (seat 0) against field deck names[i] (seat 1)."""

    def __init__(self, n, threads, seed):
        from crforge_env import VectorBattle

        self.names = field(n)
        self.v = VectorBattle(n, threads, install=INSTALL, tables=TABLES)
        ours = list(EVERY[OURS])
        self.v.reset([int(seed + i) for i in range(n)], [ours] * n, [list(EVERY[d]) for d in self.names],
                     slots0=[slots(OURS, ours)] * n, slots1=[slots(d, EVERY[d]) for d in self.names],
                     setup0=setup(), setup1=setup())


def play_off(a, b, battles, obs_ints, device, games=4):
    """`a` on our deck (seat 0) against `b` on the field decks (seat 1): won share over `games` battles a field
    deck slot, greedy-free (both sample, as they play)."""
    v, s = battles.v, battles.v.schema
    n, won, done = v.count, np.zeros(v.count), np.zeros(v.count)
    names, played = v.metadata["vocabulary"]["names"], {}
    seeds = [10_000 + i for i in range(n)]
    v.reset(seeds, [list(EVERY[OURS])] * n, [list(EVERY[d]) for d in battles.names],
            slots0=[slots(OURS, EVERY[OURS])] * n, slots1=[slots(d, EVERY[d]) for d in battles.names],
            setup0=setup(), setup1=setup())
    with torch.no_grad():
        while done.min() < games:
            acts = []
            for seat, m in ((0, a), (1, b)):
                o = torch.from_numpy(v.observations[:, seat, :obs_ints]).to(device)
                k = torch.from_numpy(v.masks[:, seat].astype(bool)).to(device)
                acts.append(sample(m(o, k)[0]).cpu().numpy())
            v.actions[:, 0], v.actions[:, 1] = acts
            hands = v.observations[:, 0][:, list(s.header["hand_card"])]
            for i, act in enumerate(acts[0]):
                if 0 < act < s.first_ability:
                    card = names[hands[i, s.decode(int(act))[0]]]
                    played[card] = played.get(card, 0) + 1
            v.step()
            for i in np.flatnonzero(v.dones):
                if done[i] < games:
                    w = int(v.infos[i, s.info["winner"]])
                    won[i] += 1.0 if w == 0 else 0.5 if w == s.winner_draw else 0.0
                    done[i] += 1
    play_off.played = played
    return won.sum() / done.sum(), {d: won[[i for i, x in enumerate(battles.names) if x == d]].sum()
                                    / done[[i for i, x in enumerate(battles.names) if x == d]].sum()
                                    for d in WEIGHTS}


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    (out / "league").mkdir(parents=True, exist_ok=True)
    B = Battles(args.envs, args.threads, args.seed)
    v, s = B.v, B.v.schema
    v.write_metadata(out / "metadata.json")
    entities = min(args.entities, s.max_entities)
    obs_ints = s.header_ints + entities * s.entity_ints
    from sim.cr_net import make  # here: sim.cr_net takes `ex` from this module

    arch = args.arch  # the network's shape: a run goes on with the one it started with
    for path in (out / "best.pt", args.init):
        if path and Path(path).exists():
            arch = torch.load(path, map_location="cpu", weights_only=False).get("arch") or "mlp"
            break
    new = lambda: make(s, v.vocabulary_size, entities, arch).to(device)
    model = new()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    update = decisions = 0
    if (out / "last.pt").exists():  # resume
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        update, decisions = ck["update"], ck["decisions"]
        print(f"resumed at update {update}", flush=True)
    elif args.init:  # a fresh run from another checkpoint's network (sim.cr_bc's imitation bot)
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
        save_init = out / "best.pt"
        if not save_init.exists():
            torch.save({"model": model.state_dict(), "update": 0, "decisions": 0, "entities": entities,
                        "metadata": v.metadata, "arch": arch}, save_init)
        print(f"started from {args.init}", flush=True)
    human = None
    if (args.human or args.init) and args.human_kl > 0:
        human = new()
        human.load_state_dict(torch.load(args.human or args.init, map_location=device, weights_only=False)["model"])
        human.eval()
    best = new()
    best.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"] if (out / "best.pt").exists()
                         else model.state_dict())
    best.eval()
    gate = Battles(4 * len(set(field(10_000))), args.threads, 99) if args.gate_every else None
    scripted = __import__("crforge_env").ScriptedBot()
    scripted.bind(v)
    srng = [np.random.default_rng([args.seed, i]) for i in range(args.envs)]

    # Battle groups: self-play (we play both seats), league (seat 1 a frozen past version), scripted (seat 1 rules).
    n = args.envs
    group = np.array(["self"] * n, dtype=object)
    group[rng.permutation(n)[: int(n * args.league)]] = "league"
    rest = np.flatnonzero(group == "self")
    group[rest[: int(n * args.scripted)]] = "scripted"
    if args.field_bot:  # spread over the field decks, as the league's battles are
        group[rng.permutation(np.flatnonzero(group == "self"))[: int(n * args.field)]] = "field"
    env_at = np.concatenate([np.arange(n), np.flatnonzero(group == "self")])
    seat_at = np.concatenate([np.zeros(n, int), np.ones(int((group == "self").sum()), int)])
    league_at, scripted_at = np.flatnonzero(group == "league"), np.flatnonzero(group == "scripted")
    rival = new()
    rival.eval()
    others = [(league_at, rival)]
    if args.field_bot:
        from sim.cr_net import load

        others.append((np.flatnonzero(group == "field"), load(args.field_bot, s, v.vocabulary_size, device)[0]))

    def pick_rival():
        snaps = sorted((out / "league").glob("*.pt"))
        rival.load_state_dict(torch.load(rng.choice(snaps), map_location=device, weights_only=False)["model"] if snaps
                              else model.state_dict())

    def save(path, **extra):
        torch.save({"model": model.state_dict(), "update": update, "decisions": decisions, "entities": entities,
                    "metadata": v.metadata, "arch": arch, **extra}, path)

    log = (out / "curve.csv").open("a", newline="")
    steps, seats = args.steps, len(env_at)
    b_obs = torch.zeros((steps, seats, obs_ints), dtype=torch.int32, device=device)
    b_masks = torch.zeros((steps, seats, s.actions), dtype=torch.bool, device=device)
    b_act = torch.zeros((steps, seats), dtype=torch.long, device=device)
    b_logp, b_val, b_rew, b_done, b_valid = (torch.zeros((steps, seats), device=device) for _ in range(5))
    resetting = np.zeros(n, dtype=bool)
    # --delay, --lock: our seat as the live link lets it play. A play is given `delay` decisions after it was decided
    # and nothing is decided for `lock` decisions after it (live a play has left the hand 30 to 40 ticks after its
    # frame, out/_delay.py, 20 of them the game's own delay, which crforge has); the other seat plays at once.
    late, busy, ours_at = [], np.zeros(n, dtype=int), np.arange(n)
    start = time.time()
    pick_rival()

    def read():
        o = v.observations[env_at, seat_at, :obs_ints]
        return (torch.from_numpy(o).to(device), torch.from_numpy(v.masks[env_at, seat_at].astype(bool)).to(device), o)

    while time.time() - start < args.hours * 3600:
        update += 1
        won = lost = 0
        for t in range(steps):
            o, m, raw = read()
            if args.lock:
                held = torch.from_numpy(np.flatnonzero(busy > 0)).to(device)
                m[held] = False
                m[held, s.wait] = True
            with torch.no_grad():
                logits, values = model(o, m)
                dist = Categorical(logits=logits)
                a = dist.sample()
                for at, net in others:
                    if len(at):
                        lo = torch.from_numpy(v.observations[at, 1, :obs_ints]).to(device)
                        lm = torch.from_numpy(v.masks[at, 1].astype(bool)).to(device)
                        v.actions[at, 1] = sample(net(lo, lm)[0]).cpu().numpy()
            b_obs[t], b_masks[t], b_act[t] = o, m, a
            b_logp[t], b_val[t] = dist.log_prob(a), values
            b_valid[t] = torch.from_numpy(~resetting[env_at]).to(device)
            before = ex.tower_balance(s, raw)
            act = a.cpu().numpy()
            if args.delay or args.lock:
                mine = act[:n].copy()
                mine[resetting] = s.wait
                busy = np.maximum(np.where(mine != s.wait, args.lock, busy) - 1, 0)
                late.append(mine)
                land = late.pop(0) if len(late) > args.delay else np.full(n, s.wait)
                land[~v.masks[ours_at, 0].astype(bool)[ours_at, land]] = s.wait  # no longer legal when it lands
                act[:n] = land
            v.actions[env_at, seat_at] = act
            for i in scripted_at:
                if not resetting[i]:
                    v.actions[i, 1] = scripted(v.observations[i, 1], v.masks[i, 1], srng[i])
            v.step()
            done = v.dones.astype(bool)
            busy[done] = 0  # a battle over: its play on the way is dropped
            for q in late:
                q[done] = s.wait
            cut = (done & (v.infos[:, s.info["winner"]] == s.winner_none))[env_at]
            after = ex.tower_balance(s, v.observations[env_at, seat_at, : s.header_ints])
            r = v.rewards[env_at, seat_at] + args.shaping * (after - before) * ~cut
            r = torch.from_numpy(r.astype(np.float32)).to(device) + args.gamma * b_val[t] * torch.from_numpy(cut).to(device)
            b_rew[t] = r * b_valid[t]
            b_done[t] = torch.from_numpy(done[env_at].astype(np.float32)).to(device)
            for i in np.flatnonzero(done & ~resetting & (group != "self")):
                w = int(v.infos[i, s.info["winner"]])
                won, lost = won + (w == 0), lost + (w == 1)
            decisions += int((~resetting[env_at]).sum())
            resetting = done

        with torch.no_grad():
            nxt = model(*read()[:2])[1]
        adv, last = torch.zeros_like(b_rew), torch.zeros(seats, device=device)
        for t in reversed(range(steps)):
            run = 1.0 - b_done[t]
            follow = nxt if t == steps - 1 else b_val[t + 1]
            delta = b_rew[t] + args.gamma * follow * run - b_val[t]
            adv[t] = last = delta + args.gamma * args.gae_lambda * run * last
        ret = adv + b_val
        kept = b_valid.flatten().nonzero().squeeze(1)
        flat = [x.flatten(0, 1) for x in (b_obs, b_masks, b_act, b_logp, adv, ret)]
        for _ in range(args.epochs):
            for idx in kept[torch.randperm(len(kept), device=device)].chunk(args.minibatches):
                ob, mk, ac, olp, ad, tg = (x[idx] for x in flat)
                logits, value = model(ob, mk)
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(ac) - olp).exp()
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - args.clip, 1 + args.clip) * ad).mean()
                vl = 0.5 * (value - tg).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pl + args.value_coef * vl - args.entropy_coef * ent
                if human is not None:  # stay near the imitation bot's play (AlphaStar's KL to the human policy)
                    with torch.no_grad():
                        lq = torch.log_softmax(human(ob, mk)[0], 1)
                    lp = torch.log_softmax(logits, 1)
                    kl = torch.where(mk, lp.exp() * (lp - lq), torch.zeros_like(lp)).sum(1).mean()
                    loss = loss + args.human_kl * kl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()

        sec = time.time() - start
        print(f"update {update:5d}  decisions {decisions:11,d}  {decisions / max(sec, 1):6.0f}/s  vs the others "
              f"won {won} lost {lost}  value {vl.item():.3f}  entropy {ent.item():.3f}" +
              (f"  kl to human {kl.item():.3f}" if human is not None else ""), flush=True)
        if update % args.league_every == 0:
            save(out / "league" / f"u{update:06d}.pt")
            pick_rival()
        if update % 10 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update,
                        "decisions": decisions}, out / "last.pt")
        if gate and update % args.gate_every == 0:
            model.eval()
            rate, hard = play_off(model, best, gate, obs_ints, device)
            used = play_off.played  # the new version's cards (the base play-off below overwrites it)
            base, _ = play_off(best, best, gate, obs_ints, device)
            model.train()
            promoted = rate > base + args.margin
            print(f"gate   update {update}: new {rate:.1%} vs best's own {base:.1%} on our matchups -> "
                  f"{'PROMOTED' if promoted else 'kept best'}  hard decks " +
                  ", ".join(f"{d} {x:.0%}" for d, x in hard.items()) + "  our plays " +
                  ", ".join(f"{c} {n}" for c, n in sorted(used.items(), key=lambda x: -x[1])), flush=True)
            csv.writer(log).writerow([update, decisions, round(sec), f"{rate:.3f}", f"{base:.3f}", int(promoted)])
            log.flush()
            if promoted:
                best.load_state_dict(model.state_dict())
                save(out / "best.pt", gate=rate, base=base)
                save(out / f"best_u{update:06d}.pt", gate=rate, base=base)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/cr/gy")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--init", help="a checkpoint whose network a fresh run starts from (sim.cr_bc's best.pt)")
    p.add_argument("--arch", default="mlp", help="sim.cr_net shape of a run started from nothing")
    p.add_argument("--human-kl", type=float, default=0.0, help="with --init: weight of the KL to that network")
    p.add_argument("--human", help="the network of --human-kl when it is not --init's (a run begun from a later one)")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--entities", type=int, default=64)
    p.add_argument("--league", type=float, default=0.3, help="share of battles whose field seat is a past version")
    p.add_argument("--scripted", type=float, default=0.1, help="share of battles against crforge's ScriptedBot")
    p.add_argument("--league-every", type=int, default=50, help="updates between league snapshots")
    p.add_argument("--gate-every", type=int, default=100)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--shaping", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--decks", help="more field decks, a JSON {name: 8 cards} (sim/live_decks.json: the 145 met on Null's)")
    p.add_argument("--delay", type=int, default=0, help="our seat's plays are given this many decisions late (live: 2)")
    p.add_argument("--lock", type=int, default=0, help="our seat decides nothing for this many decisions after a play (live: 7)")
    p.add_argument("--field-bot", help="a network playing the field seat in --field of the battles (runs/cr/bc_all/best.pt: "
                   "the imitation of every deck's replays, so the field decks as people play them)")
    p.add_argument("--field", type=float, default=0.4, help="share of battles against --field-bot")
    args = p.parse_args()
    if args.decks:  # ponytail: their cards plain (no Evo or Hero slots); the forms the frames show them in, if it matters
        import json

        EVERY.update(json.loads(Path(args.decks).read_text()))
    train(args)


if __name__ == "__main__":
    main()
