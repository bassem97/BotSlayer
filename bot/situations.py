"""The situation bank: moments of recorded matches where the bot went wrong, each with what it should have done.
Every version replays them all (the live eyes and brain through bot.loop in watch mode, nothing tapped) before it
plays a match: a fix that breaks an older one shows here in minutes, not after 50 matches of noise.

    python -m bot.situations add bot_20261007_214715.mp4 --at 137 --expect tower@136-140 --note "36 HP, Fireball in hand"
    python -m bot.situations                       # replay every one: pass or fail, and what the brain played
    python -m bot.situations --model models/brain/deck.pt

A situation: its recording's window (--before s before --at to --after s after, cut into data/situations/<name>.mp4:
the recording itself may go) and its expectations, all of which must hold for the plays the brain makes in it:

    play             any play
    card:Arrows      that card played
    no-card:Fireball that card never played
    lane:left        a troop (not the Giant, not a spell) played into that lane (left: x < 9) on our half
    lane:left*2      ...at least twice (any kind takes *N: N such plays)
    row:Knight>=21   every Knight played on row 21 or nearer our king (none played: holds)
    tower            a spell on an enemy tower's tile (the Finisher)
    tower@136-140    ...only the plays made 136 to 140 s into the battle count (any kind takes @FROM-TO)

Open loop: the frames are the recording's, so a play changes nothing on screen: judge what the brain decides first,
not how a fight would go on. Two things are put right as near as the recording tells: a card it played is out of its
hand for CYCLE s, and the elixir it sees is the screen's plus what the recorded bot spent in the window (its play log,
kept with the situation) less what it spent.
"""
import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

import cv2

from bot.brain import COLS, Finisher, RuleBrain, base, load_cards

BANK = Path("data/situations")  # the clips (data/: not in git)
LIST = Path("tests/situations.jsonl")  # the situations, in git (data/ was lost once, 2026-10-07)
FPS = 10  # bot.loop.Recorder's
OUR_HALF = 15
TOWER_TILES = {tuple(t) for t in Finisher.TOWERS.values()}
# s a card the replay played stays out of its hand: 4 more plays bring it back (8 cards, 4 in hand), seldom under 5 s.
# ponytail: a fixed guess; the recording's hand can't tell (the loop looks again only 1 s after a play, by then a
# card that cycled fast already shows again)
CYCLE = 5.0
ELIXIR_LAG = 0.5  # s from a recorded tap to its elixir off the bar (20261007_214715: Knight at 138.3, the bar 138.6-138.8)


def holds(expect, plays, cards):
    """One expectation against the brain's plays ([{t, card, tile, why}]) -> True/False."""
    expect, _, when = expect.partition("@")
    if when:
        a, b = map(float, when.split("-"))
        plays = [p for p in plays if a <= p["t"] <= b]
    expect, _, times = expect.partition("*")
    kind, _, arg = expect.partition(":")
    need = int(times or 1)
    if kind == "play":
        return len(plays) >= need
    if kind == "card":
        return sum(base(p["card"]) == arg for p in plays) >= need
    if kind == "no-card":
        return not any(base(p["card"]) == arg for p in plays)
    if kind == "lane":
        lane = ("left", "right").index(arg)
        return sum(int(p["tile"][0] >= COLS / 2) == lane and p["tile"][1] >= OUR_HALF
                   and base(p["card"]) not in RuleBrain.TANKS and cards[base(p["card"])][1] != "Spell"
                   for p in plays) >= need
    if kind == "row":  # row:Mini P.E.K.K.A>=21: every play of that card on row 21 or nearer our king
        card, _, row = arg.partition(">=")
        return all(p["tile"][1] >= int(row) for p in plays if base(p["card"]) == card)
    if kind == "tower":
        return sum(tuple(p["tile"]) in TOWER_TILES and cards[base(p["card"])][1] == "Spell" for p in plays) >= need
    raise ValueError(f"unknown expectation {expect!r}")


class Spy:
    """The brain, its plays written down (with the card the hand showed)."""

    def __init__(self, brain, clock, real=(), cards=None):
        self.brain, self.clock, self.plays = brain, clock, []
        self.out = {}  # a card it played -> when
        self.real, self.cards = real, cards  # the recorded bot's plays ([t, card]) and the cards' costs

    def elixir(self, seen):
        """The elixir on screen, plus what the recorded bot spent so far, less what this brain spent (0 to 10)."""
        if seen is None or not self.cards:
            return seen
        cost = lambda c: self.cards.get(base(c), (0,))[0]  # noqa: E731
        now = self.clock()
        spent = sum(cost(c) for t, c in self.real if t + ELIXIR_LAG <= now) - sum(cost(p["card"]) for p in self.plays)
        return min(10.0, max(0.0, seen + spent))

    def decide(self, state, t):
        state = replace(state, elixir=self.elixir(state.elixir))
        play = self.brain.decide(state, t)
        if play and t - self.out.get(state.hand[play.slot], float("-inf")) < CYCLE:
            return None  # it left our hand when played (the recording's hand still shows it: open loop)
        if play:
            self.out[state.hand[play.slot]] = t
            self.plays.append({"t": round(self.clock(), 1), "card": state.hand[play.slot], "tile": list(play.tile),
                               "why": getattr(self.brain, "why", None)})
        return play

    def __getattr__(self, name):  # why, new_battle, ...
        return getattr(self.brain, name)


class Frames:
    def __init__(self, path):
        self.v = cv2.VideoCapture(str(path))
        self.k = -1

    def grab(self):
        ok, f = self.v.read()
        self.k += 1
        return f if ok else None


def replay(path, eyes, brain, start=0.0, real=(), cards=None):
    """A situation's clip (`start` s into its battle) through the live loop (watch mode) -> the brain's plays. `real`:
    the recorded bot's plays ([t, card]) whose elixir goes back on screen, `cards` their costs."""
    import tempfile

    from bot.loop import Loop
    frames = Frames(path)
    clock = lambda: start + frames.k / FPS  # noqa: E731  (the battle's clock: the net reads the match second)
    spy = Spy(brain, clock, real, cards)
    loop = Loop(frames, eyes, spy, None, matches=1, watch=True, clock=clock, say=lambda m: None,
                unknown_dir=tempfile.gettempdir())
    total = int(frames.v.get(cv2.CAP_PROP_FRAME_COUNT))
    while frames.k < total - 1:
        loop.step()
    return spy.plays


def cut(src, dst, start, end):
    v = cv2.VideoCapture(str(src))
    v.set(cv2.CAP_PROP_POS_FRAMES, round(start * FPS))
    w = None
    for _ in range(round((end - start) * FPS)):
        ok, f = v.read()
        if not ok:
            break
        if w is None:
            w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (f.shape[1], f.shape[0]))
        w.write(f)
    if w is None:
        raise SystemExit(f"{src}: nothing at {start:.0f}-{end:.0f} s")
    w.release()


def real_plays(mp4, start, end):
    """The recorded bot's plays in a window, from its play log -> [[s into the recording, card]]."""
    notes = Path(mp4).with_suffix(".jsonl")
    rows = [json.loads(n) for n in notes.read_text(encoding="utf-8").splitlines()] if notes.exists() else []
    return [[n["frame"] / FPS, n["card"]] for n in rows if start <= n["frame"] / FPS <= end]


def load():
    f = LIST
    return [json.loads(s) for s in f.read_text(encoding="utf-8").splitlines() if s.strip()] if f.exists() else []


def add(args):
    from bot.loop import OUT
    name = args.name or f"{re.sub(r'^bot_|\.mp4$', '', args.clip)}_{args.at:.0f}"
    if any(s["name"] == name for s in load()):
        raise SystemExit(f"{name} is in the bank already")
    for e in args.expect:
        holds(e, [], load_cards())  # an unknown kind fails here, not at the next replay
    BANK.mkdir(parents=True, exist_ok=True)
    start, end = max(0.0, args.at - args.before), args.at + args.after
    cut(OUT / args.clip, BANK / f"{name}.mp4", start, end)
    entry = {"name": name, "clip": args.clip, "start": start, "end": end, "expect": args.expect,
             "note": args.note or "", "real": real_plays(OUT / args.clip, start, end)}
    with open(LIST, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"added {name}: {', '.join(args.expect)}")


def run(args):
    from bot.loop import live_eyes, make_brain
    from src.config import load_settings
    bank = [s for s in load() if not args.only or s["name"] in args.only]
    if not bank:
        return print(f"no situations in {LIST}")
    cards, eyes = load_cards(), live_eyes(load_settings(args.settings))
    failed = 0
    for s in bank:
        brain, _ = make_brain("guarded", "giant", cards, args.model)  # fresh: its clocks and memory from this clip
        plays = replay(BANK / f"{s['name']}.mp4", eyes, brain, s["start"], s.get("real", ()), cards)
        bad = [e for e in s["expect"] if not holds(e, plays, cards)]
        failed += bool(bad)
        shown = "; ".join(f"{p['t']:.1f} {p['card']} {tuple(p['tile'])} ({p['why']})" for p in plays) or "no play"
        print(f"{'FAIL' if bad else 'ok  '}  {s['name']}  {', '.join(bad or s['expect'])}  [{s['note']}]\n"
              f"      {shown}", flush=True)
    print(f"\n{len(bank) - failed} of {len(bank)} pass")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/brain/best.pt")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--only", nargs="+", help="these situations' names")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("add", help="a moment of a recording (data/bot_matches) into the bank")
    a.add_argument("clip")
    a.add_argument("--at", type=float, required=True, help="s into the recording")
    a.add_argument("--before", type=float, default=8.0)
    a.add_argument("--after", type=float, default=3.0)
    a.add_argument("--expect", nargs="+", required=True)
    a.add_argument("--note")
    a.add_argument("--name")
    args = ap.parse_args()
    raise SystemExit(add(args) if args.cmd == "add" else bool(run(args)))


if __name__ == "__main__":
    main()
