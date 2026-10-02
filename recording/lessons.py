"""Lessons from match clips: each play the recording player made (card, hand slot, tile) with what they saw just
before it (arena image, the units on the board and whose they are, hand + next, elixir, seconds since the battle
started, towers up/down), plus sampled waits: moments with elixir to spend where they didn't play.

    python -m recording.lessons                       # every clip in data/matches -> data/plays/<clip>/
    python -m recording.lessons data/matches/X.mp4    # one clip
    python -m recording.lessons --summary             # counts over data/plays
    python -m recording.lessons data/tvroyale --out data/plays_tv --theirs   # TV Royale: their plays too

Per clip: data/plays/<clip>/lessons.jsonl (one lesson a line) and img/<n>.jpg (the arena, 144x256). With --theirs,
a layout that shows their hand too (TV Royale) also gives their_plays.jsonl: each card the top player played (card,
slot, hand, next, when; the tile null: it comes from their red deploy clock), kept apart so nothing training on our
plays reads them. Resumable: a clip is done once its folder exists; it is written as <clip>.part and renamed at the end, so a killed run redoes it.
"""
import argparse
import json
import os
import shutil
from collections import Counter, deque
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from bot.brain import base, load_cards
from bot.units import SIDES_MIN_CONF, UnitEyes
from src.capture.frame_extractor import find_videos
from src.capture.video_reader import VideoReader
from src.config import load_settings, settings_for
from src.game.event_detector import Hand
from src.game.tags import COLS, ROWS, StaticSpots, TagTracker, find_tags, tag_tile
from src.vision.card_detector import CardDetector
from src.vision.elixir_detector import ElixirDetector
from src.vision.tower_detector import TowerDetector
from src.vision.unit_detector import UnitDetector
from src.vision.ui_regions import ArenaCalibration, UIRegions, crop, match_hud_visible

FPS = 10  # frames read per second of clip
LOOKBACK = 0.2  # s before a card left its slot: what the player saw when they picked it
KEEP = 4.0  # s of recent frames kept: a slot refills ~1.3 s after its card left, the play is known only then
WAIT_EVERY, QUIET = 2.0, 1.5  # s between wait samples; no play this close to one
TAG_BEFORE, TAG_AFTER = 0.3, 0.6  # s: a play's tag starts this close around the moment its card left the slot
# (bot recordings and video pilot alike: median +0.1 s, 75% within +0.3 s; later ones were mostly other white text)
SKIP = {"settings_videoplayback.yaml", "settings_Nicolau_Teixeira.yaml"}  # elixir box off: left out of M2 (spec)
IMG = (144, 256)  # stored arena image, w x h
MIN_CLIP = 30.0  # s: shorter clips are look-alike screens the bot saved, not matches
OWN_ROWS, POCKET_ROWS = 16, 10  # first row a troop may go: our half (a row of slack for tags); a fallen tower's pocket
KING = (range(7, 11), range(26, 32))  # our king tower's tiles and the wall behind it (rows 30-31): nothing goes there
ANYWHERE = {"Miner", "Goblin Drill"}  # troops and buildings that deploy on any tile


def arena_image(frame, arena):
    return cv2.resize(crop(frame, (*arena.to_frame(0, 0), *arena.to_frame(1, 1))), IMG, interpolation=cv2.INTER_AREA)


def placeable(card, tile, towers, cards):
    """Could the player have put this card on this tile? Spells (and ANYWHERE cards) anywhere; troops and buildings
    on our half, or in a pocket once that side's enemy princess tower is down, never on our king tower. A card missing
    from cards.json: yes (can't judge). Tags that fail this were a banner or a label, not the play's tag."""
    kind = cards.get(base(card), (None, None))[1]
    if kind in (None, "Spell") or base(card) in ANYWHERE:
        return True
    x, y = tile
    if x in KING[0] and y in KING[1]:
        return False
    side = "enemy_left" if x < COLS / 2 else "enemy_right"
    return y >= OWN_ROWS or (towers.get(side) == "destroyed" and y >= POCKET_ROWS)


def legal_tiles(card, towers, cards):
    """placeable() for every tile at once -> bool array (ROWS, COLS)."""
    kind = cards.get(base(card), (None, None))[1]
    ok = np.zeros((ROWS, COLS), bool)
    if kind in (None, "Spell") or base(card) in ANYWHERE:
        ok[:] = True
        return ok
    ok[OWN_ROWS:] = True
    if towers.get("enemy_left") == "destroyed":
        ok[POCKET_ROWS:, :COLS // 2] = True
    if towers.get("enemy_right") == "destroyed":
        ok[POCKET_ROWS:, COLS // 2:] = True
    ok[KING[1].start:KING[1].stop, KING[0].start:KING[0].stop] = False
    return ok

def match_tags(plays, tags):
    """Give each play the tag it made: one that started within [t - TAG_BEFORE, t + TAG_AFTER] of the moment its card
    left the slot (a dragged card's tag appears as the drag starts, a tapped one's as it lands). Tags seen with their
    level line first (a lone white line may be a banner or a health bar), then closest in time; each tag and play used
    once, so a play whose tag was missed doesn't take the next play's. Sets play["tag"]."""
    pairs = sorted((not g.paired, abs(g.start - p["t"]), i, j) for i, p in enumerate(plays) for j, g in enumerate(tags)
                   if p["t"] - TAG_BEFORE <= g.start <= p["t"] + TAG_AFTER)
    for p in plays:
        p["tag"] = None
    used = set()
    for _, _, i, j in pairs:
        if plays[i]["tag"] is None and j not in used:
            plays[i]["tag"] = tags[j]
            used.add(j)


def extract(clip, detector, out_root, cards, units=None, theirs=False):
    """One clip -> out_root/<clip stem>/. Returns a one-line report. `units`: a ready UnitEyes, or None (no units).
    `theirs`: their hand read too, where the layout shows it (--theirs)."""
    clip, out_root = Path(clip), Path(out_root)
    done, part = out_root / clip.stem, out_root / f"{clip.stem}.part"
    if done.exists():
        return f"{clip.name}: done already"
    sp = settings_for(clip)
    if sp is None or Path(sp).name in SKIP:
        return f"{clip.name}: skipped (no usable layout)"
    cfg = load_settings(sp)
    low, high = (np.array(cfg["ui"][k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
    with VideoReader(clip, cfg["video"]["process_width"]) as reader:
        if reader.duration < MIN_CLIP:
            return f"{clip.name}: skipped (shorter than {MIN_CLIP:.0f} s)"
        # The fitted layout's arena box, not a per-clip river search: on the bot's recordings (true tiles known) the
        # search moved the box 0.64 tile on the desert arena and put every tag a row off.
        ui, arena = UIRegions(cfg["ui"]), ArenaCalibration(cfg["arena"])
        elixir, hand = ElixirDetector(cfg["ui"]), Hand(cfg["events"]["stable_frames"])
        towers, tracker, spots = TowerDetector(arena, cfg["arena"], cfg["ui"]), TagTracker(), StaticSpots()
        recent, plays, waits, tags, start, next_wait, shape = deque(), [], [], [], None, 0.0, None
        last_read = [0.0] * 4  # per slot: when it last showed the card the hand holds there
        their_hand = Hand(cfg["events"]["stable_frames"]) if theirs and "enemy" in ui.teams else None
        their_read, their_plays = [0.0] * 4, []
        for frame, t in reader.frames(max(1, round(reader.fps / FPS))):
            if start is None:
                if not match_hud_visible(frame, low, high):
                    continue  # loading / VS screen
                start, next_wait, shape = t, t + WAIT_EVERY, frame.shape
            labels = [label for label, _ in detector.classify(ui.get_card_regions(frame))]
            seen = {"t": t, "hand": list(hand.cards), "next": hand.next_card, "towers": towers.update(frame, t),
                    "elixir": elixir.estimate(ui.get_elixir_region(frame)), "img": arena_image(frame, arena),
                    "frame": frame}
            recent.append(seen)
            while recent[0]["t"] < t - KEEP:
                recent.popleft()
            last_read = [t if label is not None and label == card else last for label, card, last
                         in zip(labels, hand.cards, last_read)]
            for card, slot in hand.update(labels):  # known once the slot refills; the card left at last_read
                left = last_read[slot - 1]
                before = next((s for s in reversed(recent) if s["t"] <= left - LOOKBACK), recent[0])
                plays.append({**before, "t": left, "card": card, "slot": slot})
            if their_hand:
                labels = [label for label, _ in detector.classify(ui.get_card_regions(frame, "enemy"))]
                their_read = [t if label is not None and label == card else last for label, card, last
                              in zip(labels, their_hand.cards, their_read)]
                hand_was, next_was = list(their_hand.cards), their_hand.next_card
                their_plays += [{"t": their_read[slot - 1], "card": card, "slot": slot, "hand": hand_was, "next": next_was}
                           for card, slot in their_hand.update(labels)]
            points = find_tags(frame, arena)
            spots.add(points)
            tags += tracker.update(t, points)
            if t >= next_wait:
                next_wait = t + WAIT_EVERY
                costs = [cards[base(c)][0] for c in seen["hand"] if c and base(c) in cards]
                if costs and seen["elixir"] is not None and seen["elixir"] >= min(costs):
                    waits.append(seen)
        tags += tracker.flush()
    if start is None:
        return f"{clip.name}: skipped (no battle frames: the layout doesn't fit)"
    match_tags(plays, [g for g in tags if not spots.static(g.spot)])
    for p in plays:
        if p["tag"] is not None and not placeable(p["card"], tag_tile(*p["tag"].spot, shape, arena) or (0, 0),
                                                  p["towers"], cards):
            p["tag"] = None
    waits = [w for w in waits if all(abs(w["t"] - p["t"]) > QUIET for p in plays)]
    if part.exists():
        shutil.rmtree(part)  # a killed run's leftovers
    (part / "img").mkdir(parents=True)
    with open(part / "lessons.jsonl", "w", encoding="utf-8") as out:
        for n, s in enumerate(sorted(plays + waits, key=lambda s: s["t"])):
            cv2.imwrite(str(part / "img" / f"{n:04d}.jpg"), s["img"], [cv2.IMWRITE_JPEG_QUALITY, 85])
            tag = s.get("tag")
            out.write(json.dumps({
                "kind": "play" if "card" in s else "wait", "t": round(s["t"], 2), "t_battle": round(s["t"] - start, 2),
                "card": s.get("card"), "slot": s.get("slot"), "tile": tag and tag_tile(*tag.spot, shape, arena),
                "tag": tag and [round(tag.start, 2), round(tag.end, 2), round(tag.spot[0]), round(tag.spot[1]),
                                int(tag.paired)],
                "hand": s["hand"], "next": s["next"], "elixir": s["elixir"], "towers": s["towers"],
                "units": [[u.name, u.x, u.y, u.ours] for u in units.units(s["frame"], arena)] if units else [],
                "img": f"img/{n:04d}.jpg"}) + "\n")
    if their_hand:
        (part / "their_plays.jsonl").write_text("".join(json.dumps({
            "t": round(x["t"], 2), "t_battle": round(x["t"] - start, 2), "card": x["card"], "slot": x["slot"],
            "tile": None, "hand": x["hand"], "next": x["next"]}) + "\n" for x in their_plays), encoding="utf-8")
    part.rename(done)
    found = sum(p["tag"] is not None for p in plays)
    return (f"{clip.name}: {len(plays)} plays ({found} with a tile), {len(waits)} waits"
            + (f", {len(their_plays)} of theirs" if their_hand else ""))


_detector = _units = None


def _work(clip, out_root, model, min_conf, units_model, sides_model, theirs=False):
    """Pool worker: the models load once per process, on its first clip. A failure is reported, not raised."""
    global _detector, _units
    if _detector is None:
        _detector = CardDetector(model, min_conf)
        _units = UnitEyes(UnitDetector(units_model), CardDetector(sides_model, SIDES_MIN_CONF), load_cards())
    try:
        return extract(clip, _detector, out_root, load_cards(), _units if _units.ready else None, theirs)
    except Exception as e:  # noqa: BLE001 - one bad clip must not stop a long batch; it is redone next run
        return f"{Path(clip).name}: FAILED, will retry next run ({type(e).__name__}: {e})"


def summary(out_root):
    kinds, cards, tiles, clips, seen = Counter(), Counter(), 0, 0, 0
    for f in Path(out_root).glob("*/lessons.jsonl"):
        clips += 1
        for line in f.read_text(encoding="utf-8").splitlines():
            lesson = json.loads(line)
            kinds[lesson["kind"]] += 1
            if lesson["kind"] == "play":
                cards[base(lesson["card"])] += 1
                tiles += lesson["tile"] is not None
            seen += len(lesson.get("units", []))
    print(f"{clips} clips: {kinds['play']} plays ({tiles} with a tile, "
          f"{100 * tiles / max(1, kinds['play']):.0f}%), {kinds['wait']} waits, "
          f"{seen / max(1, kinds['play'] + kinds['wait']):.1f} units seen per lesson")
    starter = ["Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"]
    print("starter deck plays: " + ", ".join(f"{c} {cards[c]}" for c in starter))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", default="data/matches", help="clip or folder of clips")
    ap.add_argument("--out", default="data/plays")
    ap.add_argument("--jobs", type=int, default=max(1, min(3, (os.cpu_count() or 2) // 4)), help="clips in parallel")
    ap.add_argument("--model", default="models/cards/best.pt")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--units", default="models/units/best.pt", help="troop detector; without it lessons get no units")
    ap.add_argument("--sides", default="models/sides/best.pt")
    ap.add_argument("--theirs", action="store_true", help="their plays too, where the layout shows their hand")
    ap.add_argument("--summary", action="store_true", help="count the lessons already extracted, then stop")
    args = ap.parse_args()
    if args.summary:
        return summary(args.out)
    clips = [c for c in find_videos(args.src) if not (Path(args.out) / c.stem).exists()]
    print(f"{len(clips)} clip(s) to do", flush=True)
    work = partial(_work, out_root=args.out, model=args.model, min_conf=args.min_conf, units_model=args.units,
                   sides_model=args.sides, theirs=args.theirs)
    with Pool(max(1, min(args.jobs, len(clips)))) as pool:
        for line in pool.imap_unordered(work, clips):
            print(line, flush=True)


if __name__ == "__main__":
    main()
