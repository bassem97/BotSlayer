"""Imitation data from real games: the IL_Replay dataset (data/il_replay, 252k top-ladder replays from RoyaleAPI, both
decks with their Evo / Hero forms, every play's card, tick and point) turned into crforge's own training rows.

Each replay is rebuilt in a crforge twin (sim.cr_live: both decks dealt in the order their first plays show, each play
given on its tick), the twin writes its battle as a crforge replay document (sim.cr_look.replay_of), and crforge's
ReplayLabeller labels that: at every decision of each seat, the observation and mask the bot is shown and the play the
player made (or the wait). Rows are kept for the plays and a share of the waits, the observation cut to what the
network reads.

    python -m sim.cr_imitate convert --cards graveyard --replays 5000 --out data/il_rows/gy     # rows, a shard a batch
    python -m sim.cr_imitate check --replays 20                                                   # tick offset, drops
"""
import argparse
import glob
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

import sim.cr_live as C

DATA = "data/il_replay/replays/*.parquet"
# RoyaleAPI card keys whose crforge row name the plain spelling does not give
KEYS = {"barbarian-barrel": "BarbLog", "elite-barbarians": "AngryBarbarians", "royal-ghost": "Ghost",
        "giant-snowball": "Snowball", "ice-spirit": "IceSpirits", "skeleton-barrel": "SkeletonBalloon",
        "sparky": "ZapMachine", "dart-goblin": "BlowdartGoblin", "bandit": "Assassin", "void": "DarkMagic",
        "furnace": "FirespiritHut", "lumberjack": "RageBarbarian", "guards": "SkeletonWarriors",
        "fire-spirit": "FireSpirits", "rune-giant": "GiantBuffer", "spirit-empress": "MergeMaiden",
        "the-log": "Log"}
WAIT_KEEP = 0.15  # share of the wait rows kept (those with a play open): the bot must learn when not to play too


def _norm(s):
    return s.lower().replace("-", "").replace("_", "").replace(" ", "").replace(".", "")


def card_names():
    """RoyaleAPI card key (form suffix cut) -> crforge card row name."""
    names = {}
    T = Path(C.TABLES)
    for f in ("spells_characters.json", "spells_buildings.json", "spells_other.json"):
        for name, r in json.load(open(T / f, encoding="utf-8"))["rows"].items():
            c = r["columns"]
            if c.get("NotInUse"):
                continue
            for alias in (name, c.get("IconFile") or "", (c.get("TID") or "").replace("TID_SPELL_", "")):
                if alias:
                    names.setdefault(_norm(alias), name)
    return names


NAMES = None


def crforge_card(key):
    """(crforge name, slot flag) of a deck entry's card key: '-ev1' an Evo (1), '-hero' a Hero (2)."""
    global NAMES
    NAMES = NAMES or card_names()
    flag = 0
    for suffix, f in (("-ev1", 1), ("-ev2", 1), ("-hero", 2)):
        if key.endswith(suffix):
            key, flag = key[: -len(suffix)], f
    name = KEYS.get(key) or NAMES.get(_norm(key))
    if name is None:
        raise KeyError(f"no crforge card for {key!r}")
    return name, flag


def dealt_order(deck, plays):
    """The 8 cards in an order a deal could have given them: by first play (the first 4 played start in the hand, the
    next 4 come from the queue in that order -- each is drawn by then), the never-played last. After the deal a played
    card goes to the queue's end whatever the order, so this order holds every play the real one did."""
    first = list(dict.fromkeys(c for c in plays if c in deck))
    return first + [c for c in deck if c not in first]


def replay(payload):
    """A RoyaleAPI replay payload -> (decks [side][8], flags [side]{card: flag}, plays [(tick, side, card, x, y)]).
    Side 0 is the dataset's `team` (its plays at the bottom, low y, as the live twin's side 0)."""
    d = json.loads(payload)
    b = d["battle"]
    decks, flags = [], []
    for side in ("team", "opponent"):
        cards = [crforge_card(c["card_key"]) for c in b[side]["players"][0]["deck"]]
        decks.append([n for n, _ in cards])
        flags.append({n: f for n, f in cards if f})
    plays = []
    for e in d["events"]:
        if e.get("kind") != "play_card":
            continue
        side = 0 if e["side"] == "team" else 1
        try:
            card = crforge_card(e["card_key"])[0]
        except KeyError:
            continue
        w = e["coordinates"]["native_world_units"]
        plays.append((int(e["replay_tick_20hz"]), side, card, int(w["x"]), int(w["y"])))
    return decks, flags, plays


def rebuild(twin, decks, flags, plays, offset):
    """The replay's battle in the twin, each play given `offset` ticks after its recorded tick (back-dated by the
    twin's play delay, as live). -> plays dropped (card not in hand / never affordable)."""
    order = [dealt_order(decks[s], [c for _, side, c, _, _ in plays if side == s]) for s in (0, 1)]
    twin.start(order, {0: dict(flags[0]), 1: dict(flags[1])})
    for t, side, card, x, y in plays:
        twin.add(t + offset, side, card, x, y)
    twin.desync = 0
    end = max([t for t, *_ in plays] + [0]) + offset + C.RETRY + 1
    twin.advance(end)
    return twin.desync


def payloads(cards=(), limit=None, part=(0, 1)):
    """Replay payloads in the dataset's order, those whose either deck holds all of `cards` (crforge names); `part`
    (k, n): only the dataset's files k, k+n, k+2n... (n processes side by side)."""
    import pyarrow.parquet as pq

    n = 0
    for f in sorted(glob.glob(DATA))[part[0]::part[1]]:
        for p in pq.read_table(f, columns=["payload_json"]).column(0).to_pylist():
            if cards:
                b = json.loads(p)["battle"]
                try:
                    if not any(set(cards) <= {crforge_card(c["card_key"])[0] for c in b[s]["players"][0]["deck"]}
                               for s in ("team", "opponent")):
                        continue
                except KeyError:
                    continue
            yield p
            n += 1
            if limit and n >= limit:
                return


def check(args):
    """Rebuilds replays at tick offsets 0 and 20: the offset that drops fewer plays is the dataset's tick convention."""
    twin = C.Twin()
    for offset in (0, C.DELAY):
        total = dropped = 0
        t0 = time.perf_counter()
        for p in payloads(args.cards, args.replays):
            decks, flags, plays = replay(p)
            dropped += rebuild(twin, decks, flags, plays, offset)
            total += len(plays)
        print(f"offset {offset}: {dropped}/{total} plays dropped, {(time.perf_counter() - t0) / args.replays:.2f} s a "
              f"replay", flush=True)


def convert(args):
    from crforge_env import labels as L

    from sim.cr_look import replay_of

    twin = C.Twin()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    obs_ints = twin.s.header_ints + 64 * twin.s.entity_ints  # what sim.cr_ppo's network reads
    tmp = Path(tempfile.mkdtemp(prefix="il_", dir=out))
    out = out / f"part{args.part[0]}"
    out.mkdir(exist_ok=True)
    batch, shard, stats = [], 0, {"replays": 0, "plays": 0, "dropped": 0, "rows": 0, "bad": 0}
    t0 = time.perf_counter()

    def flush():
        nonlocal batch, shard
        if not batch:
            return
        run = L.label_replays(batch, C.INSTALL, C.TABLES, threads=args.threads)
        O, M, A, S = [], [], [], []
        for r in run.replays:
            play = r.actions != 0
            open_ = r.masks[:, 1:].any(1)
            keep = play | (open_ & (rng.random(len(play)) < WAIT_KEEP))
            keep &= (r.flags & (L.FLAGS["inexpressible"] | L.FLAGS["label_masked"])) == 0
            O.append(r.observations[keep, :obs_ints].astype(np.int32))
            M.append(np.packbits(r.masks[keep].astype(bool), axis=1))
            A.append(r.actions[keep])
            S.append(r.seats[keep])
        stats["bad"] += len(run.unreadable)
        if O:
            np.savez_compressed(out / f"shard_{shard:04d}.npz", obs=np.concatenate(O), masks=np.concatenate(M),
                                actions=np.concatenate(A), seats=np.concatenate(S))
            stats["rows"] += sum(len(a) for a in A)
        shard += 1
        for f in batch:
            os.remove(f)
        batch = []
        took = time.perf_counter() - t0
        print(f"{stats['replays']} replays, {stats['rows']} rows, plays dropped {stats['dropped']}/{stats['plays']}, "
              f"unreadable {stats['bad']}, {took / stats['replays']:.2f} s a replay", flush=True)
        (out / "stats.json").write_text(json.dumps(stats))

    for p in payloads(args.cards, args.replays, args.part):
        try:
            decks, flags, plays = replay(p)
            stats["dropped"] += rebuild(twin, decks, flags, plays, args.offset)
        except Exception as e:  # a card or battle the core refuses: the replay is left out
            stats["bad"] += 1
            print(f"left out: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        stats["plays"] += len(plays)
        stats["replays"] += 1
        f = tmp / f"r{stats['replays']:06d}.json"
        f.write_text(replay_of(twin))
        batch.append(str(f))
        if len(batch) >= args.batch:
            flush()
    flush()
    (out / "metadata.json").write_text(json.dumps({"obs_ints": obs_ints, **stats}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("check", "convert"))
    ap.add_argument("--cards", default="Graveyard", help="comma-separated crforge names a deck must hold ('' for all)")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--offset", type=int, default=C.DELAY, help="ticks from a recorded play to the twin's run tick")
    ap.add_argument("--out", default="data/il_rows/gy")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--part", default="0/1", help="k/n: this process's share of the dataset's files")
    a = ap.parse_args()
    a.part = tuple(int(x) for x in a.part.split("/"))
    a.cards = [c for c in a.cards.split(",") if c]
    {"check": check, "convert": convert}[a.what](a)
