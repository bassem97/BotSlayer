"""TV Royale lessons get the tile of each troop or building play from its deploy clock (the old name tags don't show
in TV Royale), then become play logs for the detector's labels (recording.bluestacks_units):

    python -m recording.lessons data/tvroyale --out data/plays_tv_both --theirs --units models/units/bluestacks_1001.pt
    python -m recording.tv_tiles data/plays_tv_both     # tiles: ours from blue clocks, theirs from red ones
    python -m recording.tv_tiles data/plays_tv_both --logs
    python -m recording.bluestacks_units --matches data/tvroyale_logs_both --settings src/config/settings_TVRoyale.yaml \\
        --walk --reach --all-cards --weights models/units/bluestacks_1001.pt --out data/datasets/<fresh>

A play's tile: the first clock of its player's colour (ours blue, the bottom player; theirs red) that shows within
WINDOW s after the card left the hand and wasn't there in the LOOKBACK s before it. Spells have no clock and keep tile
null. lessons.jsonl is kept as lessons_tags.jsonl the first time. --logs: data/tvroyale_logs_both/bot_<clip>.jsonl
(both sides, theirs marked "side": "theirs") and data/tvroyale_logs/ (ours only, for recording.units_check), each next
to a hard link to the clip, the frames 15 earlier as the bot logs its plays (the tap lands ~1.5 s after)."""
import argparse
import json
import os
from pathlib import Path

WINDOW, LOOKBACK, STEP, NEAR = 3.0, 1.0, 0.2, 1.5  # s, s, s, tiles: the same clock seen again
CLIPS, LOG_SHIFT = Path("data/tvroyale"), -15


def new_clock(clocks_at, t, theirs):
    """`clocks_at(t)` -> [(x, y, theirs)] in tiles. -> [x, y] of the first clock of that side new after t, or None.
    Ours: the lowest on screen when several (nearest our side); theirs: the highest."""
    mine = lambda s: [(x, y) for x, y, th in clocks_at(s) if th == theirs]  # noqa: E731
    before = [c for k in range(int(LOOKBACK / STEP)) for c in mine(t - LOOKBACK + k * STEP)]
    for k in range(int(WINDOW / STEP)):
        new = [c for c in mine(t + k * STEP) if all(abs(c[0] - b[0]) > NEAR or abs(c[1] - b[1]) > NEAR for b in before)]
        if new:
            return list(max(new, key=lambda c: c[1]) if not theirs else min(new, key=lambda c: c[1]))
    return None


def tiles(clip_dir, clocks_at, cards):
    """One lessons folder: tiles for our plays (lessons.jsonl) and theirs (their_plays.jsonl, if there).
    -> (plays, troops, found) over both."""
    from bot.brain import base
    d, n = Path(clip_dir), [0, 0, 0]
    tags = d / "lessons_tags.jsonl"
    if not tags.exists():
        (d / "lessons.jsonl").rename(tags)
    for src, dst, theirs in ((tags, d / "lessons.jsonl", False), (d / "their_plays.jsonl",) * 2 + (True,)):
        if not src.exists():
            continue
        rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines()]
        for r in rows:
            if r.get("kind", "play") != "play":
                continue
            n[0] += 1
            if cards.get(base(r["card"] or ""), (0, "Spell"))[1] == "Spell" or r["tile"]:
                continue
            n[1] += 1
            if (tile := new_clock(clocks_at, r["t"], theirs)) is not None:
                r["tile"], r["tile_from"] = tile, "clock"
                n[2] += 1
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tuple(n)


def logs(plays_root, both=Path("data/tvroyale_logs_both"), ours=Path("data/tvroyale_logs")):
    """Play logs of every finished lessons folder. -> (our plays, theirs) with a tile."""
    n = [0, 0]
    for d in sorted(Path(plays_root).iterdir()):
        if d.name.endswith(".part") or not (d / "lessons.jsonl").exists():
            continue
        read = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []  # noqa: E731
        row = lambda p: {"frame": round(p["t"] * 10) + LOG_SHIFT, "card": p["card"], "tile": p["tile"]}  # noqa: E731
        mine = [row(p) for p in read(d / "lessons.jsonl") if p["kind"] == "play" and p["tile"]]
        theirs = [dict(row(p), side="theirs") for p in read(d / "their_plays.jsonl") if p["tile"]]
        for out, rows in ((both, sorted(mine + theirs, key=lambda r: r["frame"])), (ours, mine)):
            out.mkdir(parents=True, exist_ok=True)
            (out / f"bot_{d.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            if not (out / f"bot_{d.name}.mp4").exists():
                os.link(CLIPS / f"{d.name}.mp4", out / f"bot_{d.name}.mp4")  # a second name for the clip, no copy
        n = [n[0] + len(mine), n[1] + len(theirs)]
    return tuple(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plays", nargs="?", default="data/plays_tv_both", help="lessons folders (recording.lessons --out)")
    ap.add_argument("--logs", action="store_true", help="write the play logs instead")
    args = ap.parse_args()
    if args.logs:
        mine, theirs = logs(args.plays)
        return print(f"{mine} of our plays and {theirs} of theirs with a tile")
    import cv2

    from bot.brain import load_cards
    from bot.units import SIDES_MIN_CONF, UnitEyes
    from src.config import load_settings
    from src.vision.card_detector import CardDetector
    from src.vision.ui_regions import ArenaCalibration
    from src.vision.unit_detector import UnitDetector
    cfg, cards = load_settings("src/config/settings_TVRoyale.yaml"), load_cards()
    units = UnitEyes(UnitDetector(cfg["models"]["units"], cfg["models"]["unit_min_conf"]),
                     CardDetector(cfg["models"]["sides"], SIDES_MIN_CONF), cards)
    arena, total = ArenaCalibration(cfg["arena"]), [0, 0, 0]
    for d in sorted(p for p in Path(args.plays).iterdir() if p.is_dir() and not p.name.endswith(".part")):
        v = cv2.VideoCapture(str(CLIPS / f"{d.name}.mp4"))

        def clocks_at(t):
            v.set(cv2.CAP_PROP_POS_FRAMES, round(t * 10))
            ok, f = v.read()
            if not ok:
                return []
            units.units(f, arena)
            return list(units.clocks)
        n = tiles(d, clocks_at, cards)
        total = [a + b for a, b in zip(total, n)]
        print(f"{d.name}: {n[0]} plays, {n[1]} troops or buildings without a tile, {n[2]} found by their clock",
              flush=True)
    print(f"=== done: {total[0]} plays, {total[1]} troops or buildings, {total[2]} with a tile")


if __name__ == "__main__":
    main()
