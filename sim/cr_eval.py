"""The fixed evaluation suite of the crforge bots: a checkpoint on our deck against

- random   a uniformly random legal action each decision (field decks),
- greedy   crforge's rule-based ScriptedBot (field decks),
- cycle    the hand's cards in turn, each as soon as it can be paid, at a fixed point of alternating lanes (field decks),
- frozen   the network the work started from, on our deck too (backups/baseline-2026-12-02/cr/bc_allgy/best.pt),
- best     (--best) the current best, on our deck too: the head-to-head of a candidate.

--decks FILE is another measure, never compared with the suite's: the field is the file's decks (sim/live_decks.json,
the 145 met on Null's, their cards plain) and "fieldnet" is the frozen network playing them.

GAMES battles an opponent, our seat 0 in the even battles and 1 in the odd ones, each field deck met from both seats,
battle i of an opponent always seed SEED + i and the same field deck; both networks sample, as they play, and press no ability (the live link has none).
A win is 1, a draw or a battle the clock cut 0.5; the interval is the mean's 95% one (1.96 sd / sqrt n).
The setup is not to change once eval/baseline.json exists: every later number is compared with it.

    python -m sim.cr_eval --bot runs/cr/bc_allgy/best.pt --out eval/baseline.json
    python -m sim.cr_eval --bot NEW.pt --best BEST.pt --out eval/NAME.json
    python -m sim.cr_eval --check          # 8 battles an opponent on the CPU: legal actions, both seats, same twice
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import sim.cr_live as C

from sim.cr_ppo import EVERY, INSTALL, OURS, TABLES, field, sample, setup, slots

GAMES, ENVS, SEED = 1000, 250, 20_000
FROZEN = "backups/baseline-2026-12-02/cr/bc_allgy/best.pt"
SCRIPTED = ("random", "greedy", "cycle")


def interval(scores):
    """Mean and its 95% interval."""
    x = np.asarray(scores, dtype=float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def cycle_action(s, types, obs, mask, state):
    """The simple-cycle bot's action. state: [next hand slot, plays made]. Troops at the bridge, buildings in the
    middle of our side, spells on the enemy's Princess Tower, lanes alternating; the legal tile nearest that point."""
    k, tiles = state[0] % 4, s.cols * s.rows
    legal = np.flatnonzero(mask[1 + k * tiles: 1 + (k + 1) * tiles])
    if not len(legal):
        return s.wait
    kind = types.get(int(obs[s.header["hand_card"][k]]), "troop")
    x = 3.5 if state[1] % 2 == 0 else 14.5
    tx, ty = (x, 25.5) if kind == "spell" else (8.5, 9.5) if kind == "building" else (x, 14.5)
    d = (legal % s.cols + 0.5 - tx) ** 2 + (legal // s.cols + 0.5 - ty) ** 2
    state[0] += 1
    state[1] += 1
    return int(1 + k * tiles + legal[d.argmin()])


def match(v, model, rival, games, seed, device, mirror, obs_ints, aim=False, rival_aim=False, look=None, lag=None, rival_lag=None, lead=0):
    """`model` on our deck against `rival` -- "random" / "greedy" / "cycle" on the field decks, or a network on our
    deck (mirror) -- over `games` battles. -> scores (1 / 0.5 / 0), battles the clock cut, illegal actions sent.
    aim: `model`'s spells only where they reach an enemy (sim.cr_live.aim, as the live bot plays); rival_aim: a network rival's too.
    look: `model`'s plays through this lookahead (sim.cr_look.Fork).
    lag: (every, delay, lock), `model` as the live link lets it play: a decision only every `every`-th one, its play
    given `delay` decisions later, and nothing decided for `lock` decisions after it. Live a play has left our hand 30
    to 40 ticks after the frame it was decided on (out/_delay.py, 1,184 plays), 20 of them the game's own play delay,
    which crforge has (PLAY_DELAY_TICKS); the bot decides again only then. So 1,2,7. rival_lag: a network rival's too.
    lead: `model` sees every unit where its move takes it in `lead` decisions (sim.cr_live.lead), when its play is given."""
    s, n = v.schema, v.count
    ours, at = list(EVERY[OURS]), np.arange(n)
    # battles 2k and 2k + 1 are one field deck from our two seats (dealt one a battle, 9 decks of 12 met one seat only)
    names = [OURS] * games if mirror else [d for d in field((games + 1) // 2) for _ in (0, 1)][:games]
    types, names_of = v.card_types(), v.metadata["vocabulary"]["names"]
    greedy = __import__("crforge_env").ScriptedBot()
    greedy.bind(v)
    scores, cut, illegal = [], 0, 0
    torch.manual_seed(seed)
    for start in range(0, games, n):
        live = min(n, games - start)
        deck = [names[start + i] if i < live else OURS for i in range(n)]
        seat = np.array([(start + i) % 2 for i in range(n)])  # our seat: sides swapped evenly
        d0 = [ours if seat[i] == 0 else list(EVERY[deck[i]]) for i in range(n)]
        d1 = [ours if seat[i] == 1 else list(EVERY[deck[i]]) for i in range(n)]
        n0 = [OURS if seat[i] == 0 else deck[i] for i in range(n)]
        n1 = [OURS if seat[i] == 1 else deck[i] for i in range(n)]
        v.reset([seed + start + i for i in range(n)], d0, d1, slots0=[slots(a, b) for a, b in zip(n0, d0)],
                slots1=[slots(a, b) for a, b in zip(n1, d1)], setup0=setup(), setup1=setup())
        rng = [np.random.default_rng([seed, start + i]) for i in range(n)]
        turn = [[0, 0] for _ in range(n)]
        result = np.full(n, np.nan)
        result[live:] = 0  # battles past the count: not played for a score
        step, held = 0, {0: ([], np.zeros(n, dtype=int)), 1: ([], np.zeros(n, dtype=int))}

        def slow(who, a, side, lag):
            late, busy = held[who]
            a[(busy > 0) | (step % lag[0] > 0)] = s.wait
            busy[:] = np.maximum(np.where(a != s.wait, lag[2], busy) - 1, 0)
            late.append(a)
            a = late.pop(0) if len(late) > lag[1] else np.full(n, s.wait)
            gone = ~v.masks[at, side].astype(bool)[at, a]
            match.late = [x + y for x, y in zip(getattr(match, "late", [0, 0]), (int((a != s.wait).sum()), int(gone.sum())))]
            a[gone] = s.wait  # no longer legal when it lands
            return a
        while np.isnan(result).any():
            on = np.flatnonzero(np.isnan(result))

            def net(m, side, aim=False, lead=0):
                k = v.masks[at, side].astype(bool)
                k[:, s.first_ability:] = False
                for i in on if aim else ():
                    C.aim(s, names_of, v.observations[i, side[i]], k[i])
                o = v.observations[at, side, :obs_ints]
                if lead:
                    o = np.stack([C.lead(s, x, lead) for x in o])
                with torch.no_grad():
                    lg, _ = m(torch.from_numpy(o).to(device), torch.from_numpy(k).to(device))
                return sample(lg).cpu().numpy(), lg

            a, lg = net(model, seat, aim, lead)
            if look:
                plays = on[(a[on] != s.wait) & (held[0][1][on] == 0)]  # not while a delayed play is on its way
                if len(plays):
                    a[plays] = look.choose(v, plays, seat[plays], lg[plays], a[plays])
            if lag:
                a = slow(0, a, seat, lag)
            b = np.zeros(n, dtype=np.int64)
            if not isinstance(rival, str):
                b = net(rival, 1 - seat, rival_aim)[0]
                if rival_lag:
                    b = slow(1, b, 1 - seat, rival_lag)
            else:
                for i in on:
                    o, k = v.observations[i, 1 - seat[i]], v.masks[i, 1 - seat[i]].astype(bool)
                    if rival == "random":
                        b[i] = rng[i].choice(np.flatnonzero(k))
                    elif rival == "greedy":
                        b[i] = greedy(o, k, rng[i])
                    else:
                        b[i] = cycle_action(s, types, o, k, turn[i])
            step += 1
            illegal += int((~v.masks[at, seat].astype(bool)[at, a]).sum() + (~v.masks[at, 1 - seat].astype(bool)[at, b]).sum())
            v.actions[:] = 0
            v.actions[on, seat[on]], v.actions[on, 1 - seat[on]] = a[on], b[on]
            v.step()
            for i in np.flatnonzero(v.dones.astype(bool) & np.isnan(result)):
                w = int(v.infos[i, s.info["winner"]])
                result[i] = 1.0 if w == seat[i] else 0.0 if w == 1 - seat[i] else 0.5
                cut += w == s.winner_none
        scores += list(result[:live])
    return scores, int(cut), illegal


def run(bot, rivals, games, seed, device, envs=ENVS, threads=12, aim=False, best_aim=False, look=False, horizon=24, lag=None, best_lag=False, lead=0, look_delay=None):
    """rivals: {name: "random" | "greedy" | "cycle" | a checkpoint's path}. -> {name: the numbers}."""
    from crforge_env import VectorBattle

    from sim.cr_net import load

    v = VectorBattle(min(envs, games), threads, install=INSTALL, tables=TABLES)
    s = v.schema
    model, ck = load(bot, s, v.vocabulary_size, device)
    obs_ints = s.header_ints + ck.get("entities", 64) * s.entity_ints
    if look:
        from sim.cr_look import Fork

        look = Fork(model, obs_ints, device, horizon=horizon, threads=threads, delay=(lag[1] if lag else 0) if look_delay is None else look_delay)
    out = {}
    for name, rival in rivals.items():
        t0 = time.time()
        other = rival if rival in SCRIPTED else load(rival, s, v.vocabulary_size, device)[0]
        scores, cut, illegal = match(v, model, other, games, seed, device, rival not in SCRIPTED and name != "fieldnet", obs_ints, aim,
                                     best_aim and name == "best", look or None, lag, lag if best_lag and name == "best" else None, lead)
        mean, lo, hi = interval(scores)
        out[name] = {"games": len(scores), "wins": scores.count(1.0), "draws": scores.count(0.5),
                     "losses": scores.count(0.0), "cut_by_clock": cut, "illegal_actions": illegal,
                     "score": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                     "even_seat_score": round(float(np.mean(scores[0::2])), 4),
                     "odd_seat_score": round(float(np.mean(scores[1::2])), 4)}
        if rival not in SCRIPTED:
            out[name]["rival"] = {"path": str(rival), "sha256": sha(rival)}
        if lag:
            print(f"delayed plays {match.late[0]}, no longer legal when they landed {match.late[1]}", flush=True)
            out[name]["delayed_plays"], out[name]["delayed_refused"], match.late = *match.late, [0, 0]
        print(f"{name:8s} {mean:.1%} [{lo:.1%}, {hi:.1%}]  {out[name]['wins']}-{out[name]['draws']}-{out[name]['losses']} "
              f"(seat 0 {out[name]['even_seat_score']:.1%}, seat 1 {out[name]['odd_seat_score']:.1%})  "
              f"{time.time() - t0:.0f} s", flush=True)
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check():
    a = run(FROZEN, {"random": "random", "greedy": "greedy", "cycle": "cycle", "frozen": FROZEN}, 8, SEED, "cpu", envs=8)
    assert all(r["games"] == 8 and r["illegal_actions"] == 0 for r in a.values()), a
    b = run(FROZEN, {"cycle": "cycle"}, 8, SEED, "cpu", envs=8)
    assert a["cycle"] == b["cycle"], "the same seed gave another result"
    assert abs(interval([1, 0] * 500)[2] - 0.531) < 1e-3
    print("ok: 8 battles an opponent, no illegal action, the same seed the same result")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot")
    ap.add_argument("--best", help="the current best: the head-to-head")
    ap.add_argument("--out")
    ap.add_argument("--only", help="comma list of opponents (default: all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=SEED, help="another seed set: the noise check only, never a comparison")
    ap.add_argument("--aim", action="store_true", help="--bot's spells only where they reach an enemy (sim.cr_live.aim)")
    ap.add_argument("--best-aim", action="store_true", help="--best's spells too (the best since candidate 5 plays with it)")
    ap.add_argument("--look", action="store_true", help="--bot's plays through the lookahead (sim.cr_look.Fork)")
    ap.add_argument("--horizon", type=int, default=24, help="--look's decisions played on (live, 24 do not fit the link's half second)")
    ap.add_argument("--decks", help="the field from this JSON {name: 8 cards} instead: its own measure, with --only greedy,fieldnet")
    ap.add_argument("--lag", help="EVERY,DELAY,LOCK: --bot as the live link lets it play (1,2,7: the play given 10 ticks late, nothing decided for 35); its own measure")
    ap.add_argument("--lead", type=int, default=0, help="--bot sees the units where they will be this many decisions on (with --lag: 2)")
    ap.add_argument("--look-delay", type=int, help="the lookahead's own idea of the delay (default: --lag's; 0: as it played live until 2026-12-03)")
    ap.add_argument("--games", type=int, default=GAMES, help="fewer battles: a first look only, never a number of the suite")
    ap.add_argument("--best-lag", action="store_true", help="--best under --lag too: the head-to-head as both would play live")
    ap.add_argument("--fieldnet", default=FROZEN, help="--decks' fieldnet: another network on the field decks")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.decks:
        ours = EVERY[OURS]
        EVERY.clear()
        EVERY.update({OURS: ours, **json.loads(Path(args.decks).read_text())})
    if args.check:
        check()
    else:
        rivals = {"random": "random", "greedy": "greedy", "cycle": "cycle", "frozen": FROZEN, "fieldnet": args.fieldnet}
        if not args.decks:
            del rivals["fieldnet"]
        if args.best:
            rivals["best"] = args.best
        if args.only:
            rivals = {k: rivals[k] for k in args.only.split(",")}
        res = {"bot": {"path": args.bot, "sha256": sha(args.bot), "aim": args.aim, "look": args.look, "horizon": args.horizon, "decks": args.decks, "lag": args.lag, "best_lag": args.best_lag, "lead": args.lead, "look_delay": args.look_delay}, "games": args.games, "seed": args.seed,
               "when": time.strftime("%Y-%m-%d %H:%M"), "opponents": run(args.bot, rivals, args.games, args.seed, args.device, aim=args.aim, best_aim=args.best_aim, look=args.look, horizon=args.horizon,
                                lag=args.lag and tuple(int(x) for x in args.lag.split(",")), best_lag=args.best_lag, lead=args.lead, look_delay=args.look_delay)}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
