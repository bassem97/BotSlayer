"""How a unit detector reads our own troops on BlueStacks: at each logged troop play of the matches held out from
the fine-tune (recording.bluestacks_units.split_of), at the spawn and 0.6 s later, is there a unit within 2 tiles
of the tile, read as ours, with the card's name?

    python -m recording.units_check                                                 # the settings' weights
    python -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt

The dataset model (2026-09-29, 20 matches, all splits, at 0.8 and 1.5 s): found 0.32, ours 0.65, name 0.29, both 0.24.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from bot.brain import base, load_cards
from bot.units import SIDES_MIN_CONF, UnitEyes
from recording.bluestacks_units import CLASS, split_of
from src.config import load_settings
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

LAGS = (33, 39)  # frames after the logged one: the troop has just spawned (the taps land ~1.5 s after the frame, the
# deploy clock then shows ~1.5 s), and 0.6 s later
FOUND_FROM, NAME_FROM = 0.70, 0.70  # the gate: a unit at the tile this often, named right this often when found


def check(matches, units, arena, lags=LAGS):
    """-> rates over the val matches' troop plays at each lag: found (a unit within 2 tiles of the tile), and of
    those: ours, name (the card's), both."""
    n = Counter()
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        if split_of(log.stem) != "val":
            continue
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        for line in log.read_text(encoding="utf-8").splitlines():
            play = json.loads(line)
            card = base(play["card"] or "")
            if card not in CLASS:
                continue
            for lag in lags:
                cap.set(cv2.CAP_PROP_POS_FRAMES, play["frame"] + lag)
                ok, f = cap.read()
                if not ok:
                    break
                tx, ty = play["tile"]
                near = [u for u in units.units(cv2.resize(f, (540, 960)), arena)
                        if abs(u.x - tx) <= 2 and abs(u.y - ty) <= 2.5]
                n["n"] += 1
                if near:
                    u = min(near, key=lambda u: abs(u.x - tx) + abs(u.y - ty))
                    n["found"] += 1
                    n["ours"] += u.ours
                    n["name"] += u.name == card
                    n["both"] += u.ours and u.name == card
        cap.release()
    f = max(1, n["found"])
    return {"n": n["n"], "found": n["found"] / max(1, n["n"]), "ours": n["ours"] / f, "name": n["name"] / f,
            "both": n["both"] / f}


def passes(m):
    return m["found"] >= FOUND_FROM and m["name"] >= NAME_FROM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/bot_matches")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--weights", nargs="*", default=None)
    args = ap.parse_args()
    cfg, cards = load_settings(args.settings), load_cards()
    arena, sides = ArenaCalibration(cfg["arena"]), CardDetector(cfg["models"]["sides"], SIDES_MIN_CONF)
    for w in args.weights or [cfg["models"]["units"]]:
        m = check(args.matches, UnitEyes(UnitDetector(w, cfg["models"]["unit_min_conf"]), sides, cards), arena)
        print(f"{w}: {m['n']} play frames; found {m['found']:.2f}, of those ours {m['ours']:.2f}, "
              f"name {m['name']:.2f}, both {m['both']:.2f} -> {'PASS' if passes(m) else 'FAIL'} "
              f"(found >= {FOUND_FROM}, name >= {NAME_FROM})")


if __name__ == "__main__":
    main()
