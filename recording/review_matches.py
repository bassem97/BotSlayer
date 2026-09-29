"""The bot's own matches, wins against losses: each recording in data/bot_matches read again through the live eyes
(2 frames a second, badge threats, no unit detector) for what a rule change should move.

    python -m recording.review_matches                 # every deck; per-match rows to data/bot_matches/review.csv
    python -m recording.review_matches --deck giant

Per match: elixir wasted (share of the time at 10), plays (elixir drops), seconds to answer an attack (a threat on
our half after a quiet spell -> our next play), when we lost our first tower and took theirs.
"""
import argparse
import csv
import statistics
from pathlib import Path

import cv2

from bot.eyes import Eyes, load_templates
from bot.loop import OUT, RESULTS, read_results
from src.config import load_settings
from src.vision.card_detector import CardDetector

STEP = 0.5  # s between frames read
FULL = 9.8  # elixir that counts as full: regenerating is wasted
DROP = 1.5  # elixir lost between two reads that counts as a play (0.5 s regenerates at most ~0.36, x2 late)
QUIET = 2.0  # s without a threat before a new one counts as an attack
FIELDS = ("full", "plays_min", "answer", "lost_first", "took_first")


def review(path, eyes, step=STEP):
    """-> the match's numbers, or None when no battle frame was read."""
    c = cv2.VideoCapture(str(path))
    fps = c.get(cv2.CAP_PROP_FPS) or 10.0
    eyes.new_battle()
    n = full = plays = 0
    last_e = last_threat = attack = None
    answers, lost, took, i = [], None, None, 0
    while True:
        ok, f = c.read()
        if not ok:
            break
        t, i = i / fps, i + 1
        if (i - 1) % max(1, round(step * fps)):
            continue
        s = eyes.read(f, t)
        if s.screen != "battle" or s.elixir is None:
            continue
        n += 1
        full += s.elixir >= FULL
        played = last_e is not None and last_e - s.elixir >= DROP
        plays += played
        last_e = s.elixir
        if s.threats:
            if last_threat is None or t - last_threat > QUIET:
                attack = attack if attack is not None else t
            last_threat = t
        if played and attack is not None:
            answers.append(t - attack)
            attack = None
        towers = s.towers or {}
        if lost is None and any(towers.get(k) == "destroyed" for k in ("friendly_left", "friendly_right")):
            lost = t
        if took is None and any(towers.get(k) == "destroyed" for k in ("enemy_left", "enemy_right")):
            took = t
    if not n:
        return None
    seconds = n * step
    return {"seconds": round(seconds), "full": round(full / n, 3), "plays_min": round(plays / seconds * 60, 1),
            "answer": round(statistics.median(answers), 1) if answers else None, "lost_first": lost, "took_first": took}


def summary(rows):
    for result in ("win", "loss"):
        group = [r for r in rows if r["result"] == result]
        parts = []
        for k in FIELDS:
            vals = [float(r[k]) for r in group if r[k] not in (None, "")]
            share = f" ({len(vals)}/{len(group)})" if k in ("lost_first", "took_first") else ""
            parts.append(f"{k} {statistics.median(vals):.2f}{share}" if vals else f"{k} -")
        print(f"{result:5} {len(group):3} matches: " + ", ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--out", default=str(OUT / "review.csv"))
    args = ap.parse_args()
    cfg = load_settings(args.settings)
    eyes = Eyes(cfg, CardDetector(cfg["models"]["cards"], cfg["models"]["card_min_conf"]), load_templates())
    results = [r for r in read_results(RESULTS) if r["result"] in ("win", "loss") and r["clip"]
               and (OUT / r["clip"]).exists() and (not args.deck or r["deck"] == args.deck)]
    rows = []
    for k, r in enumerate(results, 1):
        m = review(OUT / r["clip"], eyes)
        if m:
            rows.append({"clip": r["clip"], "deck": r["deck"], "result": r["result"], **m})
            print(f"{k}/{len(results)} {r['clip']} {r['deck']} {r['result']}: {m}", flush=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["clip", "deck", "result", "seconds", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    for deck in sorted({r["deck"] for r in rows}):
        print(f"--- {deck} (medians; lost/took: time of the first princess tower, matches where it happened)")
        summary([r for r in rows if r["deck"] == deck])


if __name__ == "__main__":
    main()
