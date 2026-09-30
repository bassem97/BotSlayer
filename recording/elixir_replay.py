"""The opponent-elixir count (bot.elixir) checked on IL_Replay, where both players' plays are known: run the count
for each side from its plays alone and ask how often the card played was affordable by the count. A count that
is right can afford every play (docs/elixir-counting.md: 98% on 300 matches).

    python -m recording.elixir_replay                 # 300 matches
    python -m recording.elixir_replay --matches 2000
"""
import argparse
import re
from pathlib import Path

from bot.brain import load_cards
from bot.elixir import OpponentElixir

REPLAYS = Path("data/il_replay/actions")
# Cards newer than data/cards/_reference/cards.json, costs derived from IL_Replay's decks (docs/elixir-counting.md).
NEWER = {"berserker": 2, "vines": 3, "goblinstein": 5, "void": 5, "boss-bandit": 6, "spirit-empress": 6,
         "goblin-curse": 2, "little-prince": 3, "ronin": 5, "suspicious-bush": 2, "goblin-demolisher": 4,
         "rune-giant": 4, "goblin-machine": 5}
ABILITY = 2  # a champion's ability: 1 to 3 elixir, the cost is not in the replay


def key(name):
    """'P.E.K.K.A', 'pekka', 'The Log', 'the-log' -> one key."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def costs_by_key(cards):
    return ({key(n): (c[0] if isinstance(c, tuple) else c) for n, c in cards.items()}
            | {key(n): c for n, c in NEWER.items()})


def replay(plays, cards):
    """plays: (t, side, card key or None, kind) in time order, one match. -> (plays counted, plays the count could
    afford)."""
    costs = costs_by_key(cards)
    count, n, ok = {}, 0, 0
    for t, side, card, kind in plays:
        e = count.setdefault(side, OpponentElixir(costs))
        cost = ABILITY if kind == "activate_ability" else costs.get(key(card)) if card else None
        e.update(t)
        n += 1
        ok += e.elixir + 1e-9 >= (cost if cost is not None else 0)
        e.elixir = max(0.0, e.elixir - (cost if cost is not None else ABILITY))
    return n, ok


def main():
    import polars as pl
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, default=300)
    args = ap.parse_args()
    cards = load_cards()
    cols = ["replay_tag", "event_index", "kind", "side", "card_key", "time_seconds"]
    n = ok = matches = 0
    for f in sorted(REPLAYS.glob("*.parquet")):
        a = pl.read_parquet(f, columns=cols).sort(["replay_tag", "event_index"])
        for tag, m in a.group_by("replay_tag", maintain_order=True):
            plays = [(r["time_seconds"], r["side"], r["card_key"], r["kind"]) for r in m.to_dicts()]
            dn, dok = replay(plays, cards)
            n, ok, matches = n + dn, ok + dok, matches + 1
            if matches >= args.matches:
                break
        if matches >= args.matches:
            break
    print(f"{matches} matches, {n} plays: {ok / max(1, n):.1%} affordable by the count")


if __name__ == "__main__":
    main()
