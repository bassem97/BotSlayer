"""Which kinds of play gain or lose HP? Every (rule, card, spot) of the bot's plays, the swing over what the state
foretold (recording.value_model's V, held out by match), in the recent versions and the older ones side by side.

    python -m recording.rule_scan                  # runs/value/examples.jsonl -> runs/value/rule_scan.txt
    python -m recording.rule_scan --recent-from 36

One play's outcome can't be told from the play (the value model: the play adds nothing over the state, linear or a
small net, 5,700 plays); a kind of play played hundreds of times can. A finding counts only when both eras say so, 2
standard errors from zero each way (2026-10-10: the counter-push's +130 came from the older versions alone, v35 widened
it and went 14-26; the Musketeer's row 23, -101 older and -114 recent, held: v37).
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from recording.value_model import EXAMPLES, base, held_out, state_features

RESULTS = Path("data/bot_matches/results.csv")
RECENT_FROM = 31  # versions from this one on count as recent (the bot since the Finisher's chip, 10-08)
MIN_PLAYS = 25


def spot(tile):
    tx, ty = tile
    mx = tx if tx < 9 else 17 - tx
    if ty < 15:
        return "their half"
    if ty <= 18:
        return "bridge (15-18)"
    if mx >= 7:
        return f"middle row {ty}"
    return "lane 19-25" if ty <= 25 else "back 26+"


def stats(r):
    return len(r), float(np.mean(r)), float(np.std(r) / math.sqrt(len(r)))


def scan(xs, residual, era):
    """Plays, their swing less V's, era(play) -> 'recent' | 'older' -> [(key, recent stats, older stats, both)]."""
    g = defaultdict(lambda: {"recent": [], "older": []})
    for x, d in zip(xs, residual):
        g[(x["why"] or "-", base(x["card"]), spot(x["tile"]))][era(x)].append(d)
    out = []
    for key, eras in g.items():
        new, old = (stats(eras[e]) if len(eras[e]) >= MIN_PLAYS else None for e in ("recent", "older"))
        if not new and not old:
            continue
        sure = lambda s: s and abs(s[1]) >= 2 * s[2]  # noqa: E731
        both = bool(sure(new) and sure(old) and (new[1] > 0) == (old[1] > 0))
        out.append((key, new, old, both))
    return sorted(out, key=lambda r: (r[1] or r[2])[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recent-from", type=int, default=RECENT_FROM, help="versions from this one on are recent")
    args = ap.parse_args()
    deck = {r["clip"]: r["deck"] for r in csv.DictReader(open(RESULTS, encoding="utf-8"))}

    def number(x):  # "guarded-giant-v37-finish" -> 37 (0: a label without a version)
        v = deck.get(x["clip"], "").split("-finish")[0].split("-")[-1]
        return int(v[1:]) if v[:1] == "v" and v[1:].isdigit() else 0
    xs = [json.loads(s) for s in EXAMPLES.read_text(encoding="utf-8").splitlines() if s.strip()]
    xs = [x for x in xs if x["tile"]]
    v, y = held_out(xs, state_features)
    fmt = lambda s: f"{s[0]:4d} {s[1]:+6.0f} +- {s[2]:3.0f}" if s else " " * 18  # noqa: E731
    lines = [f"{len(xs)} plays; recent = v{args.recent_from} on; HP over the state's prediction, 15 s on",
             f"  {'rule':22s} {'card':15s} {'spot':16s} {'recent':>18s}   {'older':>18s}"]
    for (why, card, s), new, old, both in scan(xs, y - v, lambda x: "recent" if number(x) >= args.recent_from else "older"):
        lines.append(f"  {why:22s} {card:15s} {s:16s} {fmt(new)}   {fmt(old)}{'   <-- both eras' if both else ''}")
    text = "\n".join(lines)
    print(text)
    (EXAMPLES.parent / "rule_scan.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
