"""How each brain played, beyond its win rate: one line per deck label in data/bot_matches/results.csv.

    python -m bot.scorecard                              # today's matches
    python -m bot.scorecard --since "2026-09-30 14:13"   # from then on

Wins alone can't judge a change against these opponents: the spell A/B of 2026-09-30 tied 4-6 and 4-6 while what
its spells caught, and how long our towers stood, differed. The columns:

    lost    matches where our first princess tower fell; med: the median second it fell; by60: how many in the first
            minute (30 of the day's 34 losses began with one, 18 of them by 60 s)
    took    matches where we took a princess tower of theirs; med: the median second
    spells  our defensive spells (on our half or the river) a match; under: enemy troops under each 0.3 s before it
            lands; kills: those of them it kills (brain.SPELL_KILLS); none: the share that kill nothing
    full    the share of the battle at full elixir (elixir wasted); atfull: the share of our plays made at full
    answer  the median seconds from an enemy push reaching our half (the threats the brains defend against) to our
            first play on our half or the river; unans: the share of pushes it never answered

Each clip is read once through the live eyes and the unit detector, 2 frames a second (~30 s a match); its numbers
are kept in runs/scorecard/<clip>.json.
"""
import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

import cv2

from bot.brain import SPELL_KILLS, SPELL_RADIUS, base
from bot.loop import OUT, PERIOD, read_results, tally

CACHE = Path("runs/scorecard")
VERSION = 1  # of a clip's numbers: cached ones of another version are read again
EVERY = 5  # frames between two readings (the recordings run at 1 / PERIOD fps)
KING = (9.0, 29.0)  # our king tower: our spells fly from it
SPEED = {"Fireball": 7.25, "Arrows": 10.8}  # tiles a second, measured on tower hits; it leaves 0.5 s after the tap
DEFENCE_ROW = 14  # a play from this row down is defence: our half or the river
PUSH_GAP = 3.0  # s without an enemy troop on our half: the next one starts a new push
FULL = 9.9  # elixir read as full


def pushes(threat_s, gap=PUSH_GAP):
    """The seconds (in order) at which enemy troops were on our half -> [(start, end)] of each push."""
    out = []
    for s in threat_s:
        if out and s - out[-1][1] <= gap:
            out[-1][1] = s
        else:
            out.append([s, s])
    return [tuple(p) for p in out]


def answer_times(pushes, plays, late=EVERY * PERIOD):
    """-> for each push, the seconds from its start to our first play (s, tile row), in order, on our half or the
    river before it ended (`late` s after its last reading); None if it was never answered."""
    return [next((round(s - a, 1) for s, row in plays if a <= s <= b + late and row >= DEFENCE_ROW), None)
            for a, b in pushes]


def read_clip(mp4, notes, eyes):
    """A recorded battle and its plays (bot.loop.Recorder) -> its numbers."""
    fps = 1 / PERIOD
    looks = {}  # frame -> [(spell, its centre)]: our defensive spells, 0.3 s before they land
    for n in notes:
        card, (x, y) = base(n["card"]), n["tile"]
        if card in SPEED and y >= DEFENCE_ROW:
            fly = 0.5 + math.dist(KING, (x + 0.5, y + 0.5)) / SPEED[card]
            looks.setdefault(n["frame"] + round(fps * fly) - 3, []).append((card, (x + 0.5, y + 0.5)))
    v, k, full, threat_s, spells = cv2.VideoCapture(str(mp4)), 0, [], [], []
    eyes.new_battle()
    while True:
        ok, f = v.read()
        if not ok:
            break
        if k % EVERY == 0 or k in looks:
            s = eyes.read(f, k / fps)
            if s.screen == "battle":
                if k % EVERY == 0 and s.elixir is not None:
                    full.append(s.elixir >= FULL)
                if k % EVERY == 0 and s.threats:
                    threat_s.append(k / fps)
                for card, c in looks.get(k, ()):
                    under = [u for u in s.units if not u.ours and math.dist(c, (u.x, u.y)) <= SPELL_RADIUS[card]]
                    spells.append((card, len(under), sum(u.name in SPELL_KILLS[card] for u in under)))
        k += 1
    fell = eyes.towers.fell_at
    first = lambda side: min((t for tw, t in fell.items() if tw in (f"{side}_left", f"{side}_right")),  # noqa: E731
                             default=None)
    return {"version": VERSION, "seconds": k / fps, "lost": first("friendly"), "took": first("enemy"),
            "spells": spells, "full": sum(full) / len(full) if full else None, "plays": len(notes),
            "plays_full": sum((n.get("elixir") or 0) >= FULL for n in notes),
            "answers": answer_times(pushes(threat_s), [(n["frame"] / fps, n["tile"][1]) for n in notes])}


def score(rows, recs):
    """One deck label's rows of results.csv and its clips' numbers -> the scorecard's numbers (None: nothing to
    measure)."""
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    median = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    lost = [r["lost"] for r in recs if r["lost"] is not None]
    took = [r["took"] for r in recs if r["took"] is not None]
    spells = [s for r in recs for s in r["spells"]]
    answers = [a for r in recs for a in r["answers"]]
    plays = sum(r["plays"] for r in recs)
    return {"n": len(recs), "result": tally(rows)[2], "lost": len(lost), "lost_s": median(lost),
            "lost_60": sum(t <= 60 for t in lost), "took": len(took), "took_s": median(took),
            "spells": len(spells) / len(recs) if recs else None, "under": mean([u for _, u, _ in spells]),
            "kills": mean([k for *_, k in spells]), "none": mean([k == 0 for *_, k in spells]),
            "full": mean([r["full"] for r in recs if r["full"] is not None]),
            "at_full": sum(r["plays_full"] for r in recs) / plays if plays else None,
            "answer": median([a for a in answers if a is not None]), "unanswered": mean([a is None for a in answers])}


COLUMNS = (("label", 26), ("W-L", 11), ("lost", 6), ("med", 5), ("by60", 5), ("took", 6), ("med", 5), ("spells", 7),
           ("under", 6), ("kills", 6), ("none", 5), ("full", 5), ("atfull", 7), ("answer", 7), ("unans", 5))


def line(label, sc):
    fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
    cells = (label, sc["result"], f"{sc['lost']}/{sc['n']}", fmt(sc["lost_s"], ".0f"), str(sc["lost_60"]),
             f"{sc['took']}/{sc['n']}", fmt(sc["took_s"], ".0f"), fmt(sc["spells"], ".1f"), fmt(sc["under"], ".2f"),
             fmt(sc["kills"], ".2f"), fmt(sc["none"], ".0%"), fmt(sc["full"], ".0%"), fmt(sc["at_full"], ".0%"),
             fmt(sc["answer"], ".1f"), fmt(sc["unanswered"], ".0%"))
    return " ".join(c.ljust(w) for c, (_, w) in zip(cells, COLUMNS)).rstrip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=f"{datetime.now():%Y-%m-%d}",
                    help='the first match counted: "YYYY-MM-DD[ HH:MM[:SS]]" (default: today)')
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    args = ap.parse_args()
    rows = [r for r in read_results() if r["time"] >= args.since and r["clip"] and (OUT / r["clip"]).exists()]
    eyes, recs = None, {}
    for i, r in enumerate(rows, 1):
        cache = CACHE / Path(r["clip"]).with_suffix(".json").name
        rec = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        if rec.get("version") != VERSION:
            if eyes is None:
                from bot.loop import live_eyes
                from src.config import load_settings
                eyes = live_eyes(load_settings(args.settings))
            print(f"reading {r['clip']} ({i}/{len(rows)})", flush=True)
            notes_path = (OUT / r["clip"]).with_suffix(".jsonl")
            notes = [json.loads(n) for n in open(notes_path, encoding="utf-8")] if notes_path.exists() else []
            rec = read_clip(OUT / r["clip"], notes, eyes)
            CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rec), encoding="utf-8")
        recs[r["clip"]] = rec
    print(" ".join(name.ljust(w) for name, w in COLUMNS).rstrip())
    for label in sorted({r["deck"] for r in rows}):
        group = [r for r in rows if r["deck"] == label]
        print(line(label, score(group, [recs[r["clip"]] for r in group])))


if __name__ == "__main__":
    main()
