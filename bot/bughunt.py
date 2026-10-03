"""Bug hunter: the bot's recorded matches, read again, for plain mistakes, each with the match and the second to look
at. Wins can't find these (an A/B of 20 matches a side sees only a 25-30 point difference); the user's eye found the
biggest ones so far (a Fireball on rubble, a king left at 52 HP), this looks for their kind in every match.

    python -m bot.bughunt                              # today's matches
    python -m bot.bughunt --since "2026-10-03 00:20"   # from then on

The checks (`incidents`):

    elixir leak       full elixir for LEAK s or more
    wasted spell      a defensive spell of ours that landed on no one: no level badge of theirs within its reach 0.3 s
                      before it lands (the detector's boxes missed the troops under 3 of 3 checked by eye)
    spell on rubble   a spell on an enemy tower that was already down
    missed finish     an enemy tower a spell in hand takes (Finisher.TOWER_DAMAGE), the elixir for it there, for
                      MISS_FOR s
    refused tap       the card played still in its slot REFUSED_AFTER s later: the game refused the tile
    lost with elixir  a princess tower of ours fell with LOST_ELIXIR or more held in the LOST_LOOK s before (median)
    unanswered push   a push on our half UNANSWERED s with no troop of ours in its lane, and elixir for one

Each match is read once through the live eyes, 2 frames a second (as bot.scorecard), into runs/bughunt/<clip>.json;
the report goes to runs/review/bughunt_<date>.txt too.
"""
import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

from bot.brain import COLS, Finisher, base, load_cards

LEAK, MISS_FOR, REFUSED_AFTER, LOST_ELIXIR, LOST_LOOK, UNANSWERED, PUSH_GAP = 4.0, 5.0, 2.0, 6.0, 5.0, 8.0, 3.0
FULL, OUR_HALF, TROOP_FROM = 9.8, 15, 3.0  # elixir; the first row of our half; the cheapest troop's elixir
VERSION = 2  # of a match's cached timeline (2: a spell's victims by the level badges, not the detector's boxes)
CACHE = Path("runs/bughunt")
SPELLS = Finisher.TOWER_DAMAGE  # {spell: its damage on a crown tower}
TOWER_OF = {tile: name for name, tile in Finisher.TOWERS.items()}  # the tile a tower spell goes on -> the tower


def _stretches(timeline, hit, gap=0.6):
    """[(first t, last t)] of the runs of samples where hit(sample), a gap of up to `gap` s inside one."""
    out = []
    for s in timeline:
        if hit(s):
            if out and s["t"] - out[-1][1] <= gap:
                out[-1][1] = s["t"]
            else:
                out.append([s["t"], s["t"]])
    return [tuple(r) for r in out]


def _at(timeline, t):
    """The last sample at or before t (the first one if none)."""
    return max((s for s in timeline if s["t"] <= t), key=lambda s: s["t"], default=timeline[0])


def incidents(timeline, notes, under, cards=None):
    """A match's samples ({t, elixir, hand, hp: enemy towers' HP, towers: status, threats: [[x, y]] on our half,
    ours: [[x, y]] of our troops}), its plays ({t, card, tile, slot}) and {play index: enemy units under it} for its
    defensive spells -> [{kind, t, detail}] by time."""
    cards, out = cards or load_cards(), []
    step = min((b["t"] - a["t"] for a, b in zip(timeline, timeline[1:])), default=0.5)
    for a, b in _stretches(timeline, lambda s: (s["elixir"] or 0) >= FULL):
        if b + step - a >= LEAK:
            out.append({"kind": "elixir leak", "t": a, "detail": f"full for {b + step - a:.0f} s"})
    for i, n in enumerate(notes):
        card = base(n["card"] or "")
        if under.get(i) == 0:
            out.append({"kind": "wasted spell", "t": n["t"], "detail": f"{card} at {tuple(n['tile'])} on no one"})
        tower = TOWER_OF.get(tuple(n["tile"]))
        if card in SPELLS and tower and _at(timeline, n["t"])["towers"].get(tower) == "destroyed":
            out.append({"kind": "spell on rubble", "t": n["t"], "detail": f"{card} on {tower}, already down"})
        if n.get("slot") is not None:
            later = [s for s in timeline if n["t"] + REFUSED_AFTER <= s["t"] <= n["t"] + REFUSED_AFTER + 1.0]
            if later and all(n["slot"] < len(s["hand"]) and s["hand"][n["slot"]] == n["card"] for s in later):
                out.append({"kind": "refused tap", "t": n["t"], "detail": f"{card} at {tuple(n['tile'])}"})
    towers = {tw for s in timeline for tw in s["hp"]}
    for tw in sorted(towers):
        def takers(s, tw=tw):  # the spells in hand that take the tower alone
            left = s["hp"].get(tw)
            return [] if left is None or s["towers"].get(tw) == "destroyed" else [
                base(c) for c in s["hand"] if c and base(c) in SPELLS and SPELLS[base(c)] >= left]
        for a, b in _stretches(timeline, lambda s: takers(s)):
            stretch = [s for s in timeline if a <= s["t"] <= b]  # its elixir there at some moment (spent on troops
            # between, the 52-HP king of 2026-10-02 never had it 5 s on end)
            acted = any(TOWER_OF.get(tuple(n["tile"])) == tw and a <= n["t"] <= b for n in notes)  # a spell on it
            if (b + step - a >= MISS_FOR and not acted
                    and any(cards[c][0] <= (s["elixir"] or 0) for s in stretch for c in takers(s))):
                left = _at(timeline, a)["hp"][tw]
                out.append({"kind": "missed finish", "t": a, "detail": f"{tw} at {left} HP for {b + step - a:.0f} s"})
    for tw in ("friendly_left", "friendly_right"):
        fell = next((s["t"] for s in timeline if s["towers"].get(tw) == "destroyed"), None)
        held = [s["elixir"] for s in timeline if fell is not None and fell - LOST_LOOK <= s["t"] < fell
                and s["elixir"] is not None]
        if held and statistics.median(held) >= LOST_ELIXIR:
            out.append({"kind": "lost with elixir", "t": fell,
                        "detail": f"{tw} fell, {statistics.median(held):.1f} elixir held"})
    for lane in (0, 1):
        in_lane = lambda xy, lane=lane: int(xy[0] >= COLS / 2) == lane and xy[1] >= OUR_HALF  # noqa: E731
        for a, b in _stretches(timeline, lambda s: any(in_lane(th) for th in s["threats"]), PUSH_GAP):
            push = [s for s in timeline if a <= s["t"] <= b]
            if (b + step - a >= UNANSWERED and not any(in_lane(u) for s in push for u in s["ours"])
                    and statistics.median([s["elixir"] or 0 for s in push]) >= TROOP_FROM):
                out.append({"kind": "unanswered push", "t": a,
                            "detail": f"{('left', 'right')[lane]} lane, {b + step - a:.0f} s with none of ours"})
    return sorted(out, key=lambda i: i["t"])


def read_match(mp4, notes, eyes):
    """A recorded battle and its plays (bot.loop.Recorder) -> (timeline, {play index: enemy units under it})."""
    import cv2

    from bot.brain import SPELL_RADIUS
    from bot.scorecard import DEFENCE_ROW, EVERY, KING, PERIOD, SPEED
    fps = 1 / PERIOD
    looks = {}  # frame -> [play index]: our defensive spells, 0.3 s before they land
    for i, n in enumerate(notes):
        card, (x, y) = base(n["card"]), n["tile"]
        if card in SPEED and y >= DEFENCE_ROW:
            fly = 0.5 + math.dist(KING, (x + 0.5, y + 0.5)) / SPEED[card]
            looks.setdefault(n["frame"] + round(fps * fly) - 3, []).append(i)
    v, k, timeline, under = cv2.VideoCapture(str(mp4)), 0, [], {}
    eyes.new_battle()
    while True:
        ok, f = v.read()
        if not ok:
            break
        if k % EVERY == 0 or k in looks:
            s = eyes.read(f, k / fps)
            if s.screen == "battle":
                if k % EVERY == 0:
                    timeline.append({"t": round(k / fps, 1), "elixir": s.elixir, "hand": s.hand,
                                     "hp": dict(s.tower_hp), "towers": dict(s.towers),
                                     "threats": [[th[0], th[1]] for th in s.threats],
                                     "ours": [[round(u.x, 1), round(u.y, 1)] for u in s.units if u.ours]})
                for i in looks.get(k, ()):
                    c = (notes[i]["tile"][0] + 0.5, notes[i]["tile"][1] + 0.5)
                    card = base(notes[i]["card"])
                    under[i] = sum(th[2] for th in s.threats  # a group's badge sits at its middle: a tile of slack
                                   if math.dist(c, (th[0] + 0.5, th[1] + 0.5)) <= SPELL_RADIUS[card] + 1)
        k += 1
    return timeline, under


def main():
    from bot.loop import OUT, read_results
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=f"{datetime.now():%Y-%m-%d}", help='"YYYY-MM-DD[ HH:MM]" (default: today)')
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    args = ap.parse_args()
    since = args.since.replace("T", " ")
    rows = [r for r in read_results() if r["time"] >= since and r["clip"] and (OUT / r["clip"]).exists()]
    eyes, cards, found = None, load_cards(), []
    for i, r in enumerate(rows, 1):
        mp4 = OUT / r["clip"]
        notes_path = mp4.with_suffix(".jsonl")
        notes = [json.loads(n) for n in open(notes_path, encoding="utf-8")] if notes_path.exists() else []
        for n in notes:
            n["t"] = round(n["frame"] / 10, 1)  # the recording's clock, as the timeline's
        cache = CACHE / mp4.with_suffix(".json").name
        rec = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        if rec.get("version") != VERSION:
            if eyes is None:
                from bot.loop import live_eyes
                from src.config import load_settings
                eyes = live_eyes(load_settings(args.settings))
            print(f"reading {r['clip']} ({i}/{len(rows)})", flush=True)
            timeline, under = read_match(mp4, notes, eyes)
            rec = {"version": VERSION, "timeline": timeline, "under": under}
            CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rec), encoding="utf-8")
        if rec["timeline"]:
            under = {int(k): v for k, v in rec["under"].items()}
            found += [dict(x, clip=r["clip"], deck=r["deck"], result=r["result"])
                      for x in incidents(rec["timeline"], notes, under, cards)]
    lines = [f"{len(rows)} matches since {since}: {len(found)} incidents"]
    for kind in sorted({x["kind"] for x in found}, key=lambda k: -sum(x["kind"] == k for x in found)):
        mine = [x for x in found if x["kind"] == kind]
        lines.append(f"\n== {kind}: {len(mine)} in {len({x['clip'] for x in mine})} matches")
        lines += [f"  {x['clip'][4:19]} {int(x['t']) // 60}:{int(x['t']) % 60:02d}  {x['result']:4}  {x['detail']}"
                  for x in mine]
    report = "\n".join(lines)
    print(report)
    out = Path("runs/review") / f"bughunt_{datetime.now():%m%d_%H%M}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
