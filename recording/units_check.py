"""How a unit detector reads our own troops on BlueStacks: at each logged troop play of the matches held out from
the fine-tune (recording.bluestacks_units.split_of), at the spawn and 0.6 s later, is there a unit within 2 tiles
of the tile, read as ours, with the card's name? Only plays that landed count (a deploy clock seen at the tile
twice in a row): a quarter of the logged plays never did (a refused tap), and are nobody's miss. Then their
troops: at each deploy of theirs (a red clock, recording.bluestacks_units.their_clocks), 1.5 s and 2.1 s after it,
the clock gone and the troop walking, is there a unit within 2 tiles, read as theirs? The side model passes when
both sides are read right 85% of the time. One --reference detector finds the clocks for every weights checked.

    python -m recording.units_check                                                 # the settings' weights
    python -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt
    python -m recording.units_check --settings <a copy with another side model>    # a side model

The dataset model (2026-09-29, 20 matches, all splits, at 0.8 and 1.5 s): found 0.32, ours 0.65, name 0.29, both 0.24.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from bot.brain import base, load_cards
from bot.units import SIDES_MIN_CONF, UnitEyes
from recording.bluestacks_units import CLASS, card_classes, last_lag, spawn_frame, split_of, their_clocks, tile_in_view, tile_of
from src.config import load_settings
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import ArenaCalibration
from src.vision.unit_detector import UnitDetector

LAGS = (33, 39)  # frames after the logged one: the troop has just spawned (the taps land ~1.5 s after the frame, the
# deploy clock then shows ~1.5 s), and 0.6 s later
FOUND_FROM, NAME_FROM = 0.70, 0.70  # the gate: a unit at the tile this often, named right this often when found
SIDES_FROM = 0.85  # the gate for a side model: our troops read as ours, theirs as theirs, this often


def check(matches, units, arena, lags=LAGS, detector=None, known=CLASS):
    """-> rates over the val matches' troop plays at each lag: found (a unit within 2 tiles of the tile), and of
    those: ours, name (the card's), both; landed: the share of plays kept. With a `detector`, a play with no deploy
    clock (spawn_frame) is left out: the tap never landed (its window ends where a neighbouring play could show
    its own clock, as in the build). The CLI passes one reference detector here for every weights it checks, so a
    model that misses clocks cannot shrink its own denominator. Only plays of `known` cards are scored (the starter
    deck's by default; --all-cards: every card the detector has a class for)."""
    n = Counter()
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        if split_of(log.stem) != "val":
            continue
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        plays = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for i, play in enumerate(plays):
            card = base(play["card"] or "")
            if card not in known:
                continue
            n["plays"] += 1
            if detector and spawn_frame(cap, play["frame"], tile_in_view(play["tile"], arena), detector, arena,
                                        last_lag(plays, i)) is None:
                continue
            n["landed"] += 1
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
            "both": n["both"] / f, "landed": n["landed"] / max(1, n["plays"])}


def passes(m):
    return m["found"] >= FOUND_FROM and m["name"] >= NAME_FROM


def check_theirs(matches, units, arena, detector, lags=(15, 21)):
    """-> over the val matches' deploys of theirs (their_clocks): n frames, found (a unit within 2 tiles of the
    clock's tile 1.5 s and 2.1 s after the second look with the clock: the clock is gone and the troop walks, as the
    live eyes see it; their clock is red, ours blue, and a crop over it would give the side away), of those theirs
    (read as not ours)."""
    n = Counter()
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        if split_of(log.stem) != "val":
            continue
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        for frame, spot in their_clocks(cap, detector, arena):
            tx, ty = tile_of(spot, arena)
            for lag in lags:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame + lag)
                ok, f = cap.read()
                if not ok:
                    break
                near = [u for u in units.units(cv2.resize(f, (540, 960)), arena)
                        if abs(u.x - tx) <= 2 and abs(u.y - ty) <= 2.5]
                n["n"] += 1
                if near:
                    n["found"] += 1
                    n["theirs"] += not min(near, key=lambda u: abs(u.x - tx) + abs(u.y - ty)).ours
        cap.release()
    return {"n": n["n"], "found": n["found"] / max(1, n["n"]), "theirs": n["theirs"] / max(1, n["found"])}


def passes_sides(ours, theirs):
    return ours >= SIDES_FROM and theirs >= SIDES_FROM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/bot_matches")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--weights", nargs="*", default=None)
    ap.add_argument("--all-cards", action="store_true",
                    help="score every troop or building card the detector has a class for (TV Royale), not only "
                         "the starter deck's")
    ap.add_argument("--reference", default="models/units/best.pt",
                    help="the detector that finds the deploy clocks (which plays landed, their deploys): the same "
                         "frames for every weights checked")
    args = ap.parse_args()
    cfg, cards = load_settings(args.settings), load_cards()
    weights = args.weights or [cfg["models"]["units"]]
    if missing := [w for w in (args.reference, *weights) if not Path(w).is_file()]:
        ap.error(f"no weights at {', '.join(missing)}: a detector without them finds nothing and scores 0")
    arena, sides = ArenaCalibration(cfg["arena"]), CardDetector(cfg["models"]["sides"], SIDES_MIN_CONF)
    reference = UnitDetector(args.reference, cfg["models"]["unit_min_conf"])
    for w in weights:
        detector = UnitDetector(w, cfg["models"]["unit_min_conf"])
        eyes = UnitEyes(detector, sides, cards)
        known = card_classes(detector.names, cards) if args.all_cards else CLASS
        m = check(args.matches, eyes, arena, detector=reference, known=known)
        print(f"{w}: {m['landed']:.0%} of the plays landed, {m['n']} play frames; found {m['found']:.2f}, of those "
              f"ours {m['ours']:.2f}, "
              f"name {m['name']:.2f}, both {m['both']:.2f} -> {'PASS' if passes(m) else 'FAIL'} "
              f"(found >= {FOUND_FROM}, name >= {NAME_FROM})")
        t = check_theirs(args.matches, eyes, arena, reference)
        print(f"  theirs, at their deploys: {t['n']} frames; found {t['found']:.2f}, of those theirs {t['theirs']:.2f} "
              f"-> side model {'PASS' if passes_sides(m['ours'], t['theirs']) else 'FAIL'} "
              f"(ours and theirs >= {SIDES_FROM})")


if __name__ == "__main__":
    main()
