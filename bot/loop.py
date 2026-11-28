"""The bot: BlueStacks screen -> eyes -> brain -> hands, match after match.

    python -m bot.loop --watch        # shows what it reads and would tap; never taps
    python -m bot.loop --matches 3    # plays 3 matches with the guarded brain, then stops at the menu
    python -m bot.loop --matches 3 --brain rules    # the deck's rule brain instead (or learned, hybrid)
    python -m bot.loop --matches 3 --deck logbait   # the deck set in the game: giant (starter, default) or logbait
    python -m bot.loop --friendly --matches 3      # friendlies against a person: they invite, it plays

F12 stops it at once; a file data/bot_matches/STOP makes the battle being played the last (OK, not Play Again, then
it stops at the menu; delete the file to play again). Every battle is saved to data/bot_matches/bot_<date>_<time>.mp4. Between battles it taps only
the buttons in bot/templates/screens.yaml (Battle, or the stop, only once the menu has stayed 10 s: Trophy Road can
open over it); on any other screen it waits, and after 15 s (60 s right after Battle: matchmaking) says so, saves a screenshot to
data/bot_matches/unknown/ (to add that screen later) and taps through it (a reward chest, a reward, Trophy Road: the
user's OK) at two empty spots by turns, at most TAPS_MAX times, until the next menu or battle. While matches are left, the result screen's Play Again goes straight to the next one. Closing BlueStacks
stops the run.

Each result ("WINNER!" over our banner or the opponent's) is added to data/bot_matches/results.csv with the result
screen saved to data/bot_matches/results/, and the win rate is printed after every match:

    python -m bot.loop --stats        # win rate per day and all time
"""
import argparse
import csv
import ctypes
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2

from bot.brain import BRAINS, Finisher, load_cards, set_our_levels
from bot.deck import BATTLE_TAB, CARDS_TAB, read_levels
from bot.elixir import OpponentElixir, TheirDeploys
from bot.units import SIDES_MIN_CONF, UnitEyes
from bot.eyes import Eyes, State, load_templates
from bot.hands import ADB, AdbShell, Hands, connect, screen_size
from bot.screen import WindowCapture
from src.config import load_settings
from src.vision.card_detector import CardDetector
from src.vision.unit_detector import UnitDetector

STOP_KEY = 0x7B  # F12
PERIOD = 0.1  # s between frames
COOLDOWN = 1.0  # s after a play before the next: the hand is still animating
BATTLE_GAP = 3.0  # s without the card panel before a battle is over (it flickers when every card is greyed)
STEADY = 1.5  # s a button stays on screen before it is tapped (animations still running)
DECK_WAIT = 2.0  # s on the Cards tab before its frame is read (the tab slides in)
MENU_SETTLE = 10.0  # s the menu stays before Battle is tapped or the run ends: Trophy Road opens over it ~7 s in
UNKNOWN_AFTER = 15.0  # s on an unrecognised screen before asking for help
MATCHMAKING = 60.0  # s instead, right after Battle: the VS screen stays up while it searches for an opponent
FLICKER = 1.0  # s: an unreadable frame or two inside a known screen (animations) keeps its wait going
STUCK = 60.0  # s on known screens without a tap or a battle: something keeps it from settling, ask for help
MIN_BATTLE = 30.0  # s: a shorter "battle" was a look-alike screen and does not use up a match
OUT = Path("data/bot_matches")
STOP_FILE = OUT / "STOP"  # there: the battle being played is the last (the user's "finish this match and stop")
TAP_THROUGH = ((0.5, 0.39), (0.5, 0.96))  # frame-normalized: the arena's empty middle, the bottom middle (Trophy
# Road's OK; on the menu, the Battle tab): what tapped today's reward chests and Trophy Road away (2026-10-02)
TAP_EVERY, TAPS_MAX = 1.0, 60  # s between taps on an unknown screen; taps on one before it only waits
RESULTS = OUT / "results.csv"  # time,result,clip,source,deck; result win | loss | unknown (no "WINNER!": draw/missed)
# their_level: their king's level badge in that battle (bot.eyes.read_level; blank: unread, and every row before
# 2026-10-07): the server matches by trophies, so a better bot meets stronger players and its win rate alone stays ~50%
FIELDS = ["time", "result", "clip", "source", "deck", "their_level"]
LEVELS_FILE = OUT / "our_levels.json"  # our deck's levels as last read off the Cards tab


def tally(rows):
    """-> (wins, losses, 'W-L (P%)'); unknown results are left out."""
    w, n = sum(r["result"] == "win" for r in rows), sum(r["result"] in ("win", "loss") for r in rows)
    return w, n - w, f"{w}-{n - w} ({100 * w / n:.0f}%)" if n else "0-0"


def read_results(path=RESULTS):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(path=RESULTS):
    rows = read_results(path)
    for day in sorted({r["time"][:10] for r in rows}):
        print(day, tally([r for r in rows if r["time"].startswith(day)])[2])
    for deck in sorted({r["deck"] for r in rows}):
        print("deck", deck, tally([r for r in rows if r["deck"] == deck])[2])
    for level in sorted({r.get("their_level") for r in rows} - {None, ""}):
        print("their level", level, tally([r for r in rows if r.get("their_level") == level])[2])
    print("all time", tally(rows)[2], f"({len(rows)} matches)")


class Recorder:
    """Battles to MP4, 540x960 at 1/PERIOD fps, one file per battle. Each play the bot makes goes to a .jsonl of the
    same name, with the frame it was decided on: our own troops on BlueStacks, labelled for the unit detector."""

    def __init__(self, folder=OUT):
        self.folder, self.writer, self.last, self.frames = Path(folder), None, None, 0

    def write(self, frame):
        if self.writer is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.last = self.folder / f"bot_{datetime.now():%Y%m%d_%H%M%S}.mp4"
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1 / PERIOD, (540, 960))
            self.frames = 0
        self.writer.write(cv2.resize(frame, (540, 960)))
        self.frames += 1

    def note(self, **play):
        if self.writer is not None:
            with open(self.last.with_suffix(".jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"frame": self.frames - 1, **play}) + "\n")

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class Overlay:
    """--watch window: the frame, what the bot reads (hand, elixir, every unit with its name, blue = ours, orange =
    theirs; threats ringed in orange, tagged air / tank), and the last tap it would have made."""

    OURS, THEIRS = (255, 120, 0), (0, 140, 255)  # BGR

    def __init__(self, hands):
        self.hands, self.last = hands, None

    def __call__(self, frame, state, play):
        if frame is None:
            return
        cv2.imshow("bot - watch mode, no taps", self.draw(frame, state, play))
        cv2.waitKey(1)

    def lines(self, state):
        """The text at the top: what the bot reads, then their elixir on a line of its own (a hand of long names fills
        the first), `~`: counted from their clocks, an estimate."""
        if state.screen != "battle":
            return [f"{state.screen} {state.name or ''}"[:80]]
        return [f"{state.hand} next {state.next_card} elixir {state.elixir}"[:80], f"theirs ~{state.their_elixir}"]

    def draw(self, frame, state, play):
        """-> the 540x960 image shown."""
        self.last = play or self.last
        img = cv2.resize(frame, (540, 960))
        for i, line in enumerate(self.lines(state)):
            cv2.putText(img, line, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        if state.screen == "battle":
            for u in state.units:
                x, y = self.hands.tile_norm((u.x, u.y))
                p = (round(x * 540), round(y * 960))
                cv2.circle(img, p, 5, self.OURS if u.ours else self.THEIRS, -1)
                cv2.putText(img, u.name[:12], (p[0] + 6, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            self.OURS if u.ours else self.THEIRS, 1, cv2.LINE_AA)
            for th in state.threats:
                x, y = self.hands.tile_norm((th.x, th.y))
                p = (round(x * 540), round(y * 960))
                cv2.circle(img, p, 22, self.THEIRS, 2)
                tag = " ".join(t for t, on in (("tank", th.tank), ("air", th.air)) if on) or str(th.n)
                cv2.putText(img, tag, (p[0] - 20, p[1] - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.THEIRS, 1,
                            cv2.LINE_AA)
        if self.last and state.screen == "battle":
            for (x, y), colour in ((self.hands.card_norm(self.last.slot), (0, 255, 0)),
                                   (self.hands.tile_norm(self.last.tile), (0, 0, 255))):
                cv2.circle(img, (round(x * 540), round(y * 960)), 14, colour, 3)
        return img


class Loop:
    def __init__(self, screen, eyes, brain, hands, matches=1, watch=False, recorder=None, stop=lambda: False,
                 clock=time.monotonic, say=print, show=None, unknown_dir=OUT / "unknown", sleep=time.sleep,
                 results=None, deck="giant", stop_file=None, friendly=False, read_deck=None):
        self.screen, self.eyes, self.brain, self.hands = screen, eyes, brain, hands
        self.matches_left, self.watch, self.recorder = matches, watch, recorder
        self.stop, self.clock, self.say, self.show, self.sleep = stop, clock, say, show, sleep
        self.unknown_dir = Path(unknown_dir)
        self.in_battle, self.last_battle, self.last_play = False, float("-inf"), float("-inf")
        self.battle_start = 0.0
        self.game_app = None  # the package in front when a battle starts: the only app the tap-through may tap
        self.button, self.button_since, self.pressed_at, self.pressed = None, 0.0, float("-inf"), None
        self.other_since, self.warned = None, False
        self.progress, self.stuck_warned = None, False  # last tap or battle frame; the STUCK warning given
        self.results, self.result_due, self.run_results, self.deck = results and Path(results), False, [], deck
        self.their = TheirDeploys(OpponentElixir(load_cards()))  # their elixir, counted from their deploy clocks
        self.ours = {}  # card -> when we last played it, this battle
        self.stop_file = stop_file and Path(stop_file)
        self.friendly = friendly  # a friendly against the user: never Battle, never a tap on their invite screens
        self.their_level = None  # the opponent's level the spells' kill lists were last set for
        self.battle_level = None  # this battle's opponent's level, once read (results.csv)
        self.seen_hand = []  # the hand as last read (a card counts once two looks agree)
        self.taps, self.tapped_at = 0, float("-inf")  # taps on the unknown screen showing, and the last one's time
        # Our deck's levels (bot.deck): read_deck(frame) -> {card: level}, looked at once from the menu, before its
        # first Battle; deck_at: when the Cards tab was opened (the frame DECK_WAIT s on is read).
        self.read_deck, self.deck_read, self.deck_at = read_deck, False, None

    def step(self):
        """Handle one frame. False = stop."""
        if self.stop():
            self.say("stopped (F12)")
            return False
        frame, now = self.screen.grab(), self.clock()
        if self.deck_at is not None:  # on the Cards tab, opened from the menu
            if now - self.deck_at >= DECK_WAIT:
                self._look_at_deck(frame, now)
            return True
        state = self.eyes.read(frame, now) if frame is not None else State("other")
        play = None
        self.progress = self.progress or now
        if state.screen == "battle":
            self.progress, self.stuck_warned = now, False
            self.button, self.other_since, self.warned, self.taps = None, None, False, 0
            if not self.in_battle:
                if self.result_due:  # the result screen was never seen
                    self._result("unknown", None)
                self.in_battle, self.battle_start, self.pressed, self.ours = True, now, None, {}
                self.seen_hand = []
                self.battle_level = None  # this opponent's, once read: kept with the result
                if hasattr(self.eyes, "new_battle"):
                    self.eyes.new_battle()  # the towers are read against this battle's start
                if hasattr(self.brain, "new_battle"):
                    self.brain.new_battle(now)  # the learned brain's battle clock
                self.their.new_battle(now)
                shell = getattr(self.hands, "shell", None)
                if self.game_app is None and hasattr(shell, "foreground"):
                    self.game_app = shell.foreground()
                self.say("battle started")
            self.last_battle = now
            self.battle_level = getattr(state, "their_level", None) or self.battle_level
            if not self.friendly and (level := getattr(state, "their_level", None)) and level != self.their_level:
                from bot.brain import set_their_level
                set_their_level(level)  # what our level-3 spells kill against them
                self.their_level = level
                self.say(f"their level: {level}")
            # A card counts once two looks in a row agree (bot.bughunt, 20261008_020707: one frame read the Giant's
            # slot as Archers, the next card sliding in over it; the tap "for Archers" put our Giant in our half)
            last, self.seen_hand = self.seen_hand, list(state.hand)
            state = replace(state, hand=[c if i < len(last) and last[i] == c else None
                                         for i, c in enumerate(state.hand)])
            self.their.look(now, state.clocks, state.units)
            state.their_elixir, state.their_cards = round(self.their.count.elixir, 2), dict(self.their.cards)
            state.our_cards = dict(self.ours)
            if self.recorder:
                self.recorder.write(frame)
            if (now - self.last_play >= COOLDOWN and (play := self.brain.decide(state, now))
                    and state.hand[play.slot] is None):
                play = None  # a slot not read twice alike: never tapped
            if play:
                self.last_play = now
                self.their.our_play(now, play.tile)
                self.ours[state.hand[play.slot]] = now
                if self.watch:
                    self.say(f"would play slot {play.slot + 1} ({state.hand[play.slot]}) at tile {play.tile}")
                else:
                    self.hands.play(play)
                    why = getattr(self.brain, "why", None)
                    self.say(f"played slot {play.slot + 1} ({state.hand[play.slot]}) at tile {play.tile}"
                             + (f" ({why})" if why else ""))
                    if self.recorder:
                        self.recorder.note(t=round(now - self.battle_start, 2), slot=play.slot,
                                           card=state.hand[play.slot], tile=list(play.tile), elixir=state.elixir,
                                           theirs=state.their_elixir, hp=getattr(state, "tower_hp", {}),
                                           left=None if (left := getattr(state, "time_left", None)) is None
                                           else round(left, 1), ot=getattr(state, "overtime", False),
                                           their=sorted(state.their_cards), why=why)
        else:
            if self.in_battle and now - self.last_battle >= BATTLE_GAP:
                self.in_battle = False
                if self.recorder:
                    self.recorder.close()
                if (length := self.last_battle - self.battle_start) >= MIN_BATTLE:
                    self.matches_left -= 1
                    self.say(f"battle over; {max(self.matches_left, 0)} match(es) left")
                    self.result_due = bool(self.results) and not self.watch
                else:
                    self.say(f"ignored a {length:.0f} s look-alike battle")
            if not self.in_battle:  # a panel flicker inside the gap still belongs to the battle
                if state.screen in ("menu", "button"):
                    self.other_since, self.warned, self.taps = None, False, 0
                    if self.result_due and state.winner:
                        self._result(state.winner, frame)
                    if self._steady(state, now):
                        if self.stop_file and self.matches_left > 0 and self.stop_file.exists():
                            self.matches_left = 0
                            self.say(f"stop file ({self.stop_file}): no more matches")
                        if state.screen == "menu" and self.matches_left <= 0:
                            self.say("all matches played")
                            return False
                        if self.result_due:  # tapping past the result screen without a "WINNER!"
                            self._result("unknown", frame)
                        if (state.screen == "menu" and self.read_deck and not self.deck_read and not self.watch
                                and not self.friendly):  # our levels first: the user upgrades between runs
                            self.hands.press(CARDS_TAB)
                            self.deck_at = now
                        elif not (self.friendly and state.screen == "menu"):  # they invite: wait for their battle
                            self._press(state, now)
                    elif now - self.progress >= STUCK and not self.stuck_warned:
                        self.stuck_warned = True
                        self.say(f"on {state.name} for {STUCK:.0f} s without tapping: please check the screen; "
                                 "screenshot saved")
                        self._snapshot(frame)
                else:
                    self._wait_on_unknown(frame, now)
        if self.show:
            self.show(frame, state, play)
        return True

    def _steady(self, state, now):
        if state.name != self.button:
            self.button, self.button_since = state.name, now
        wait = MENU_SETTLE if state.screen == "menu" else STEADY
        return now - self.button_since >= wait and now - self.pressed_at >= STEADY

    def _press(self, state, now):
        self.pressed_at = self.button_since = self.progress = now  # still there after the tap: wait again
        self.stuck_warned = False
        self.pressed = state.screen
        name, button = state.name, state.button
        if state.again and self.matches_left > 0:  # Play Again: straight to matchmaking, no menu in between
            name, button, self.pressed = "play_again", state.again, "menu"
        if self.watch:
            self.say(f"would press {name}")
        else:
            self.hands.press(button)
            self.say(f"pressed {name}")

    def _look_at_deck(self, frame, now):
        """The Cards tab's frame -> our levels to the brain (bot.brain.set_our_levels); back to Battle either way."""
        levels = self.read_deck(frame) if frame is not None else {}
        self.hands.press(BATTLE_TAB)
        self.deck_at, self.deck_read = None, True
        self.button, self.button_since = None, now  # the menu settles again before Battle
        if levels:
            set_our_levels(levels)
            self.say("our levels: " + ", ".join(f"{c} {n}" for c, n in sorted(levels.items())))
            if self.results:  # for the next runs of a batch (--known-levels): no Cards tab before each match
                LEVELS_FILE.write_text(json.dumps(levels), encoding="utf-8")
        else:
            self.say("our deck not read: levels kept")

    def _result(self, result, frame):
        """Adds the match to the results file, saves its result screen, says the win rate."""
        self.result_due = False
        stamp = datetime.now()
        clip = self.recorder.last.name if self.recorder and self.recorder.last else ""
        new = not self.results.exists()
        self.results.parent.mkdir(parents=True, exist_ok=True)
        with open(self.results, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(FIELDS)
            w.writerow([f"{stamp:%Y-%m-%d %H:%M:%S}", result, clip, "result screen", self.deck,
                        self.battle_level or ""])
        if frame is not None:  # to check the reading by eye
            shots = self.results.parent / "results"
            shots.mkdir(exist_ok=True)
            cv2.imwrite(str(shots / f"{stamp:%Y%m%d_%H%M%S}_{result}.jpg"), cv2.resize(frame, (540, 960)))
        self.run_results.append({"result": result})
        deck = [r for r in read_results(self.results) if r["deck"] == self.deck]
        self.say(f"result: {result}; this run {tally(self.run_results)[2]}, {self.deck} all time {tally(deck)[2]}")

    def _wait_on_unknown(self, frame, now):
        if self.other_since is None:
            self.other_since = now
        if now - self.other_since >= FLICKER:  # a real change of screen: the next button waits from scratch
            self.button = None
        if now - self.other_since >= (MATCHMAKING if self.pressed == "menu" else UNKNOWN_AFTER) and not self.warned:
            self.warned = True
            self.say("unknown screen for 15 s: " + ("waiting (friendly: the screens are theirs)" if self.friendly else
                     "tapping through it") + "; I carry on at the menu or the next battle")
            self._snapshot(frame)
        if self.warned and not self.friendly and self.taps < TAPS_MAX and now - self.tapped_at >= TAP_EVERY:
            # Never tap another app: Null's Royale once handed the screen to Google Play mid-battle (2026-11-28) and the
            # tap-through went on in the Play Store, then on the home screen (it opened another app). The game is the
            # app that was in front when a battle started; anything else in front -> bring the game back instead.
            shell = getattr(self.hands, "shell", None)
            front = shell.foreground() if self.game_app and hasattr(shell, "foreground") else None
            if front and front != self.game_app:
                self.tapped_at = now
                self.say(f"{front} is in front, not the game: bringing {self.game_app} back")
                shell.launch(self.game_app)
                return
            point = TAP_THROUGH[self.taps % len(TAP_THROUGH)]
            self.taps, self.tapped_at = self.taps + 1, now
            if not self.watch:
                self.hands.press(point)
            if self.taps == TAPS_MAX:
                self.say(f"tapped {TAPS_MAX} times and still on it: please check the screen")

    def _snapshot(self, frame):
        if frame is not None:
            self.unknown_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.unknown_dir / f"{datetime.now():%Y%m%d_%H%M%S}.png"), frame)

    def run(self):
        try:
            while True:
                start = self.clock()
                if not self.step():
                    break
                self.sleep(max(0.0, PERIOD - (self.clock() - start)))
        except ConnectionError as e:
            self.say(f"stopped: {e}")
        finally:
            if self.recorder:
                self.recorder.close()


def make_brain(name, deck, cards, model):
    """--brain: "rules" (the deck's rule brain), "learned" (the net alone), "hybrid" (the rules say when, the net
    what and where) or "guarded" (the net, except the rules' tank killer on a tank and spell on a swarm), each under
    the Finisher (a spell on a tower it can take first). -> (brain, the deck name its results are kept under: the rule
    brains' win rate stays apart, and since the finisher, "-finish")."""
    if name == "sim":  # the simulator-trained network alone (sim.live), no rules and no finisher: a clean test of it
        from sim.live import SimBrain
        return SimBrain(model), "sim"  # it plays whatever deck is set in the game: --deck doesn't apply (use --tag)
    if name == "sim-look":  # the same network, each play checked against its next best and waiting in a twin
        from sim.live import SimBrain
        return SimBrain(model, lookahead=True), "sim-look"
    rules = BRAINS[deck](cards)
    if name == "rules":
        brain, label = rules, rules.LABEL
    else:
        from bot.learned import Guarded, Hybrid, LearnedBrain  # torch: only loaded when a learned brain is asked for
        learned = LearnedBrain(model, cards)
        if name == "learned":
            brain, label = learned, f"learned-{deck}"
        else:
            brain, label = (Hybrid if name == "hybrid" else Guarded)(rules, learned), f"{name}-{rules.LABEL}"
    return Finisher(brain, cards), f"{label}-finish"


def live_eyes(cfg):
    """The eyes the bot plays with: its hand and elixir, the towers, and every unit with its side."""
    units = UnitEyes(UnitDetector(cfg["models"]["units"], cfg["models"]["unit_min_conf"]),
                     CardDetector(cfg["models"]["sides"], SIDES_MIN_CONF), load_cards())
    return Eyes(cfg, CardDetector(cfg["models"]["cards"], cfg["models"]["card_min_conf"]), load_templates(), units=units)


def one_bot(lock):
    """The lock only one playing bot holds (2026-10-05: two runs at once tapped the same game for 33 minutes) -> its
    open file (held till closed or the process ends), or None when another bot has it."""
    import msvcrt
    Path(lock).parent.mkdir(parents=True, exist_ok=True)
    f = open(lock, "a+")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close()
        return None
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true", help="show what it reads and would tap; never tap")
    ap.add_argument("--matches", type=int, default=1, help="battles to play before stopping at the menu")
    ap.add_argument("--deck", choices=BRAINS, default="giant", help="the deck set in the game (giant: the starter deck)")
    ap.add_argument("--brain", choices=("learned", "rules", "hybrid", "guarded", "sim", "sim-look"), default="guarded",
                    help="guarded: the trained net, but a tank always gets the tank killer and a swarm the spell (the "
                         "default since 2026-09-30: 9-6 against learned's 8-7, with half as many plays made at full "
                         "elixir); learned: the net alone; rules: the deck's rule brain; hybrid: rules say when, the "
                         "net what and where; sim: the network trained in RoyaleSim (sim.train / sim.ppo; --model its "
                         "run folder, e.g. runs/sim/clone_10k)")
    ap.add_argument("--model", default="models/brain/best.pt", help="the learned brain (recording.train_brain)")
    ap.add_argument("--tag", help="added to the results' deck label (bot.batches --models: which learned brain)")
    ap.add_argument("--known-levels", action="store_true", help="our levels from " + str(LEVELS_FILE) + " (read this run of batches already): no Cards tab before the battle")
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    ap.add_argument("--device", default="127.0.0.1:16384")  # MuMu instance 0; BlueStacks was 127.0.0.1:5555
    ap.add_argument("--adb", default=ADB)
    ap.add_argument("--window", default=None, help='the MuMu instance window to capture (default "BotSlayer"; '
                                                    'Null\'s Royale: "NullsRoyale" with --device 127.0.0.1:16416)')
    ap.add_argument("--stats", action="store_true", help="print the win rate per day and all time, then exit")
    ap.add_argument("--friendly", action="store_true",
                    help="a friendly against a person: never tap Battle nor their invite screens; play what starts")
    args = ap.parse_args()
    if args.stats:
        return stats()
    if STOP_FILE.exists():
        return print(f"{STOP_FILE} is there (a run was told to stop): delete it to play")
    held = one_bot(OUT / "bot.lock")  # noqa: F841 (held while this process plays)
    if held is None and not args.watch:
        return print("another bot is playing (data/bot_matches/bot.lock): not starting a second one")
    cfg = load_settings(args.settings)
    eyes = live_eyes(cfg)
    if not args.watch:
        connect(args.device, args.adb)  # a network device (BlueStacks) drops adb when it restarts
    hands = Hands(None if args.watch else AdbShell(args.device, args.adb), cfg,
                  (1, 1) if args.watch else screen_size(args.device, args.adb))
    stop = lambda: bool(ctypes.windll.user32.GetAsyncKeyState(STOP_KEY) & 0x8000)  # noqa: E731
    say = lambda m: print(f"{datetime.now():%H:%M:%S} {m}", flush=True)  # noqa: E731
    if args.friendly:
        from bot.brain import friendly_levels
        friendly_levels()  # every card at level 11 there: our spells do more
    known = args.known_levels and LEVELS_FILE.exists()
    if known:
        set_our_levels(json.loads(LEVELS_FILE.read_text(encoding="utf-8")))
    brain, deck = make_brain(args.brain, args.deck, load_cards(), args.model)
    deck = f"{deck}-{args.tag}" if args.tag else deck
    Loop(WindowCapture(args.window) if args.window else WindowCapture(), eyes, brain, hands, args.matches, args.watch, Recorder(), stop, say=say,
         show=Overlay(hands) if args.watch else None, results=RESULTS, deck=f"{deck}-friendly" if args.friendly else deck, stop_file=STOP_FILE,
         friendly=args.friendly,  # friendlies apart: a person, not the server's players
         read_deck=None if known else lambda frame: read_levels(frame, eyes.detector.classify)).run()


if __name__ == "__main__":
    main()
