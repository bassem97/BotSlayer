"""The value model's data (step 2: learn from the outcomes of our own matches): every play of the bot, with what it
saw then and the princess towers' HP swing over the next HORIZON s (theirs lost less ours).

    python -m recording.value_data                     # every recording with a result -> runs/value/examples.jsonl
    python -m recording.value_data --since "2026-10-08 00:00"

Each recording is read once through the live eyes, 2 looks a second (as bot.bughunt), into runs/value/<clip>.json.
The question this data answers first: does what the bot saw and played predict the swing better than chance? Only if
it does is a brain that ranks plays by it worth building.
"""
import argparse
import json
from pathlib import Path

CACHE = Path("runs/value")
HORIZON = 15.0  # s after a play whose tower HP swing is its outcome
THEIRS, OURS = ("enemy_left", "enemy_right"), ("friendly_left", "friendly_right")
VERSION = 1


def hp_at(timeline, t, tower):
    """A princess tower's HP at t: the last read at or before t; 0 once it reads destroyed; None before any read."""
    hp = None
    for s in timeline:
        if s["t"] > t:
            break
        if s["towers"].get(tower) == "destroyed":
            hp = 0
        elif (v := (s["hp"] if tower in THEIRS else s["our"]).get(tower)) is not None:
            hp = v
    return hp


def swing(timeline, t, horizon=HORIZON):
    """Their princess towers' HP lost less ours, from t to t + horizon (towers unread at t count as unchanged)."""
    def lost(tower):
        a, b = hp_at(timeline, t, tower), hp_at(timeline, t + horizon, tower)
        return 0 if a is None or b is None else a - b
    return sum(lost(tw) for tw in THEIRS) - sum(lost(tw) for tw in OURS)


def examples(timeline, notes, clip, result):
    """A match's timeline and its plays -> one example a play: what was seen at it, the play, the swing after it.
    Plays too close to the end for a whole HORIZON are left out (the battle's end cuts their outcome)."""
    end = timeline[-1]["t"] if timeline else 0
    out = []
    for n in notes:
        t = n["frame"] / 10
        if t + HORIZON > end:
            continue
        seen = max((s for s in timeline if s["t"] <= t), key=lambda s: s["t"], default=None)
        if seen is None:
            continue
        out.append({"clip": clip, "result": result, "t": t, "card": n["card"], "tile": n["tile"], "why": n.get("why"),
                    "elixir": seen["elixir"], "hand": seen["hand"], "units": seen["units"],
                    "hp": {tw: hp_at(timeline, t, tw) for tw in THEIRS + OURS}, "left": n.get("left"),
                    "ot": n.get("ot"), "swing": swing(timeline, t)})
    return out


def read_match(mp4, eyes):
    """A recorded battle -> its timeline, 2 looks a second."""
    import cv2

    from bot.scorecard import EVERY, PERIOD
    fps = 1 / PERIOD
    v, k, timeline = cv2.VideoCapture(str(mp4)), 0, []
    eyes.new_battle()
    while True:
        ok, f = v.read()
        if not ok:
            break
        if k % EVERY == 0:
            s = eyes.read(f, k / fps)
            if s.screen == "battle":
                timeline.append({"t": round(k / fps, 1), "elixir": s.elixir, "hand": s.hand, "hp": dict(s.tower_hp),
                                 "our": dict(s.our_hp), "towers": dict(s.towers),
                                 "units": [[u.name, round(u.x, 1), round(u.y, 1), u.ours] for u in s.units]})
        k += 1
    return timeline


def main():
    from bot.loop import OUT, read_results
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    args = ap.parse_args()
    rows = [r for r in read_results() if r["time"] >= args.since and r["clip"] and r["result"] in ("win", "loss")
            and (OUT / r["clip"]).exists()]
    eyes, out = None, []
    CACHE.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, 1):
        mp4 = OUT / r["clip"]
        cache = CACHE / mp4.with_suffix(".json").name
        rec = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        if rec.get("version") != VERSION:
            if eyes is None:
                from bot.loop import live_eyes
                from src.config import load_settings
                eyes = live_eyes(load_settings(args.settings))
            print(f"reading {r['clip']} ({i}/{len(rows)})", flush=True)
            rec = {"version": VERSION, "timeline": read_match(mp4, eyes)}
            cache.write_text(json.dumps(rec), encoding="utf-8")
        notes_path = mp4.with_suffix(".jsonl")
        notes = [json.loads(n) for n in open(notes_path, encoding="utf-8")] if notes_path.exists() else []
        out += examples(rec["timeline"], notes, r["clip"], r["result"])
    (CACHE / "examples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    print(f"{len(rows)} matches, {len(out)} plays -> {CACHE / 'examples.jsonl'}")


if __name__ == "__main__":
    main()
