"""Checks for the bot's parts with fakes: no BlueStacks, no adb. Run: python -m tests.test_bot"""
import dataclasses
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from bot.brain import COLS, ROWS, Finisher, LogBaitBrain, Play, RuleBrain, Threat, base, legal, load_cards
from bot.eyes import OUR_HP_BOXES, WINNER, Eyes, MatchClock, State, TowerHP, read_clock, read_hp, read_winner
from bot.units import DATASET_SIZE, DATASET_VIEW, Unit, UnitEyes, card_name, enrich, threats as unit_threats
from bot.hands import Hands, parse_size
from bot.loop import TAP_THROUGH, TAPS_MAX, Loop, Overlay, Recorder, read_results
from src.vision.ui_regions import ArenaCalibration
from tests.test_smoke import CFG, H, W, synth_frame, write_video

RuleBrain.SPELL_CONFIRM = 0.0  # one look is enough in these tests; its own test sets it


class FakeDetector:
    def __init__(self, labels):
        self.labels = labels

    def classify(self, crops):
        return [(self.labels[i % len(self.labels)], 0.9) for i in range(len(crops))]


def test_eyes_reads_a_battle():
    eyes = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {})
    s = eyes.read(synth_frame(elixir=6.0))
    assert s.screen == "battle" and s.hand == ["Knight", "Giant", None, "Arrows"] and s.next_card == "Musketeer", s
    assert abs(s.elixir - 6.0) < 0.5, s.elixir
    big = cv2.resize(synth_frame(elixir=6.0), (2 * W, 2 * H))  # the live window is not 540 wide
    assert eyes.read(big).screen == "battle"


def test_eyes_finds_known_buttons_and_nothing_else():
    tpl = np.repeat(np.random.default_rng(3).integers(0, 255, (40, 110, 1), np.uint8), 3, 2)  # grey: no magenta
    eyes = Eyes(CFG, FakeDetector(["Knight"]), {"ok": (tpl, "button"), "battle": (tpl[:, ::-1].copy(), "menu")})
    busy = np.full((H, W, 3), 90, np.uint8)
    busy[:, ::2] = 140  # a screen with no known button
    menu = busy.copy()
    menu[800:840, 200:310] = tpl[:, ::-1]
    s = eyes.read(menu)
    assert s.screen == "menu" and s.name == "battle", s
    assert abs(s.button[0] - 255 / W) < 0.01 and abs(s.button[1] - 820 / H) < 0.01, s.button
    assert eyes.read(busy).screen == "other"
    assert eyes.read(np.zeros((H, W, 3), np.uint8)).screen == "other"  # blank: minimised or loading
    dimmed = (menu * 0.35).astype(np.uint8)  # a popup's backdrop dims the menu: its Battle button is not tappable
    assert eyes.read(dimmed).screen == "other", eyes.read(dimmed)


def test_eyes_read_the_towers_and_start_over_each_battle():
    eyes = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {})
    arena = ArenaCalibration(CFG["arena"])
    assert set(eyes.read(synth_frame(), 0.0).towers.values()) == {"up"}
    (x, y), (pw, ph) = arena.towers["friendly_left"], CFG["arena"]["tower_patch"]
    rubble = synth_frame()
    (x1, y1), (x2, y2) = arena.to_pixels(x - pw, y - ph, rubble.shape), arena.to_pixels(x + pw, y + ph, rubble.shape)
    rubble[y1:y2, x1:x2] = (20, 20, 20)
    eyes.read(rubble, 40.0)
    towers = eyes.read(rubble, 49.0).towers  # looking like rubble for 9 s, past the 30 s settling time
    assert towers["friendly_left"] == "destroyed" and towers["enemy_left"] == "up", towers
    eyes.new_battle()
    assert eyes.read(rubble, 60.0).towers["friendly_left"] == "up"  # a new battle: towers compared afresh


def test_eyes_read_the_enemy_towers_hp():
    """tests/tower_hp.png: the enemy HP numbers of two BlueStacks battles (Sept 2026), everything else blacked out:
    the king at 164 with the left tower down and the right at 1476, then 1584 and 1890 with the king untouched."""
    bands = cv2.imread(str(Path(__file__).with_name("tower_hp.png")))
    for band, want in zip((bands[:150], bands[150:]), ({"enemy_left": None, "enemy_king": 164, "enemy_right": 1476},
                                                        {"enemy_left": 1584, "enemy_king": None, "enemy_right": 1890})):
        frame = np.zeros((960, 540, 3), np.uint8)
        frame[:150] = band
        assert read_hp(frame) == want, (read_hp(frame), want)



def test_eyes_read_our_own_towers_hp():
    """tests/our_hp.png: our towers' HP row (y 590-615) of a BlueStacks battle at 28 s and 33 s: the left at 1689 then
    1140, the right untouched at 1750. Our digits sit on a blue bar and read wrong with the enemy's templates."""
    bands = cv2.imread(str(Path(__file__).with_name("our_hp.png")))
    for k, left in enumerate((1689, 1140)):
        frame = np.zeros((960, 540, 3), np.uint8)
        frame[590:615] = bands[25 * k:25 * (k + 1)]
        assert read_hp(frame, OUR_HP_BOXES) == {"friendly_left": left, "friendly_right": 1750}, read_hp(frame, OUR_HP_BOXES)

def test_eyes_never_read_a_tower_lower_than_it_is():
    """A number read short is what would waste a spell: a lost digit reads nothing instead."""
    frame = np.zeros((960, 540, 3), np.uint8)
    frame[:150] = cv2.imread(str(Path(__file__).with_name("tower_hp.png")))[:150]  # the right tower at 1476
    flash = frame.copy()
    flash[140:148, 390:450] = (235, 225, 250)  # its bar flashes white under the digits when hit
    assert read_hp(flash)["enemy_right"] == 1476
    for x1, x2 in ((400, 409), (394, 399)):  # the 4 gone (1_76), the 1 gone (_476)
        lost = frame.copy()
        lost[126:142, x1:x2] = 0
        assert read_hp(lost)["enemy_right"] is None, (x1, read_hp(lost))


def timer_frame(k):
    """tests/timer.png: the match clock's box (x 440-540, y 0-56) from a BlueStacks battle: 2:48, overtime 1:40,
    then 0:24 in red (the last 30 s flash red)."""
    frame = np.zeros((960, 540, 3), np.uint8)
    frame[:56, 440:540] = cv2.imread(str(Path(__file__).with_name("timer.png")))[56 * k:56 * (k + 1)]
    return frame


def test_eyes_read_the_match_clock():
    assert read_clock(timer_frame(0)) == (168, False)
    assert read_clock(timer_frame(1)) == (100, True)  # overtime: the box turns pink
    assert read_clock(timer_frame(2)) is None  # red digits are not read: the clock runs on from the last white ones
    assert read_clock(np.zeros((960, 540, 3), np.uint8)) is None


def test_the_clock_runs_down_between_readings_and_ignores_a_misread():
    clock = MatchClock()
    assert clock.update((168, False), 0.0) == (None, False)  # one reading alone doesn't count
    assert clock.update((167, False), 1.0) == (167, False)  # the next agrees with it
    assert clock.update(None, 11.5) == (156.5, False)  # unread (red, a flash): it runs down with the loop's clock
    assert clock.update((105, False), 12.0) == (156, False)  # a misread nothing earlier agrees with is ignored
    clock.update((119, True), 30.0)
    assert clock.update((118, True), 31.0) == (118, True)  # overtime
    clock.new_battle()
    assert clock.update(None, 32.0) == (None, False)


def test_eyes_tell_the_brain_each_enemy_towers_trusted_hp():
    eyes = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {})
    frame = synth_frame()
    frame[:150] = cv2.imread(str(Path(__file__).with_name("tower_hp.png")))[:150]  # king 164, right tower 1476
    assert eyes.read(frame, 0.0).tower_hp == {}
    assert eyes.read(frame, 2.5).tower_hp == {"enemy_king": 164, "enemy_right": 1476}  # held 2 s: trusted
    eyes.new_battle()
    assert eyes.read(frame, 3.0).tower_hp == {}  # a new battle trusts nothing yet


def test_tower_hp_trusts_a_number_only_once_it_holds():
    hp, t = TowerHP(), 0.0

    def see(value, seconds):
        nonlocal t
        for _ in range(round(seconds / 0.1)):
            t += 0.1
            out = hp.update({"enemy_king": value}, t)
        return out.get("enemy_king")

    assert see(3312, 1.0) is None  # a first number holds 2 s before it counts
    assert see(3312, 1.2) == 3312
    assert see(2900, 0.6) == 2900  # a step down holds 0.4 s
    assert see(290, 1.5) == 2900  # a digit lost (2900 -> 290): a drop that big holds 2 s ...
    assert see(2900, 0.1) == 2900 and see(290, 1.5) == 2900  # ... unbroken by the trusted number
    assert see(7900, 1.0) == 2900  # HP never comes back: a 1 read as 7 is ignored
    assert see(None, 0.8) == 2900  # unread for a moment (a flash) changes nothing ...
    assert see(None, 0.4) is None  # ... unread for over a second, the tower may be down: no HP until it reads again
    assert see(2900, 0.1) == 2900
    assert see(2700, 0.2) == 2900 and see(2500, 0.6) == 2500  # the HP moving on starts the hold again
    assert see(164, 2.5) == 164  # a real big drop (a push while unread) counts once it holds 2 s
    assert t - 0.6 < hp.hit["enemy_king"] < t  # when the trusted HP last went down (the 164 trusted): troops on it
    hp.new_battle()
    assert hp.update({"enemy_king": 164}, t) == {} and hp.hit == {}


def test_eyes_needs_the_elixir_drop_for_a_battle():
    """A menu with purple icons along the bottom is not a battle: the elixir bar's big drop must be where the layout
    puts it (BlueStacks' main menu and card-reveal screens fooled the card-panel check alone)."""
    eyes = Eyes(CFG, FakeDetector(["Knight"]), {})
    menu = np.full((H, W, 3), 90, np.uint8)
    menu[:, ::2] = 140
    for x in range(100, 540, 90):
        menu[850:900, x:x + 50] = (230, 50, 210)  # magenta icons in the card panel's strip
    assert eyes.read(menu).screen == "other"
    # A chest opening has a magenta floor everywhere, drop spot included: no card reads there, so no battle.
    assert Eyes(CFG, FakeDetector([None]), {}).read(synth_frame()).screen == "other"


def enemy_badge(frame, ax, ay, bar=0):
    """An enemy troop's level badge (red square, white number) at an arena-normalized point, with a health bar `bar`
    px long to its right."""
    x, y = ArenaCalibration(CFG["arena"]).to_pixels(ax, ay, frame.shape)
    frame[y - 6:y + 6, x - 6:x + 6] = (40, 30, 230)  # red (BGR)
    frame[y - 3:y + 3, x - 2:x + 1] = (255, 255, 255)  # its number
    if bar:
        frame[y - 2:y + 2, x + 6:x + 6 + bar] = (40, 30, 230)
    return frame


def test_eyes_sees_enemy_troops_on_our_half():
    eyes = Eyes(CFG, FakeDetector(["Knight"]), {})
    s = eyes.read(enemy_badge(synth_frame(), 4.5 / 18, 22.5 / 32))  # centre of tile (4, 22)
    assert s.threats == [Threat(4, 23, 1, False)], s.threats  # the troop stands a tile below its badge
    f = synth_frame()
    for dx in (0, 0.04, 0.08):
        enemy_badge(f, 0.7 + dx, 0.6)  # three troops together: one group of 3
    enemy_badge(f, 0.3, 0.2)  # on their half: not attacking yet
    s = eyes.read(f)
    assert len(s.threats) == 1 and s.threats[0][2:] == (3, False, False), s.threats
    assert eyes.read(enemy_badge(synth_frame(), 0.25, 0.7, bar=40)).threats[0][3]  # a long health bar: a tank
    f = enemy_badge(synth_frame(), 0.25, 0.7, bar=10)
    x, y = ArenaCalibration(CFG["arena"]).to_pixels(0.25, 0.7, f.shape)
    f[y - 1:y + 1, x + 16:x + 200] = 30  # the river bank's dark line behind a small troop's bar (live: 2 false tanks)
    assert eyes.read(f).threats == [Threat(4, 23, 1, False)], eyes.read(f).threats
    assert eyes.read(synth_frame()).threats == []


def test_eyes_ignores_red_that_is_not_an_enemy():
    """Our Giant's red belt, our deploy stopwatch, the Sudden Death overlay and red flashes on the arena walls all
    fooled the first live defence runs: an enemy troop is a red badge with a white number."""
    eyes, arena = Eyes(CFG, FakeDetector(["Knight"]), {}), ArenaCalibration(CFG["arena"])
    f = synth_frame()
    x, y = arena.to_pixels(0.25, 0.75, f.shape)
    f[y - 5:y + 5, x - 11:x + 11] = (40, 30, 230)  # a Giant's red belt: red, but no number
    x, y = arena.to_pixels(0.6, 0.7, f.shape)
    cv2.circle(f, (x, y), 6, (20, 70, 235), -1)  # orange-red stopwatch
    x, y = arena.to_pixels(0.005, 0.7, f.shape)
    f[y - 10:y + 10, x - 2:x + 3] = (40, 30, 230)  # a red flash on the wall
    assert eyes.read(f).threats == [], eyes.read(f).threats


CARDS = load_cards()
STARTER = ["Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"]


def battle(hand, elixir, threats=()):
    return State("battle", hand=hand, elixir=elixir, threats=list(threats))


class Knights:
    """The brain under the finisher: a Knight at the bridge, always."""
    def __init__(self):
        self.battles = []

    def decide(self, state, t):
        return Play(0, (3, 17))

    def new_battle(self, t):
        self.battles.append(t)


def finish_state(hp, elixir=10.0, threats=(), towers=None, hit=None, hand=("Knight", "Fireball", "Arrows", "Giant"),
                 time_left=None, overtime=False):
    s = battle(list(hand), elixir, threats)
    s.tower_hp, s.towers, s.tower_hit, s.time_left, s.overtime = hp, towers or {}, hit or {}, time_left, overtime
    return s


def test_finisher_spends_every_spell_on_their_weakest_tower_as_overtime_ends():
    """Crowns level at the end of overtime: the side whose weakest tower has less HP loses."""
    brain, hp = Finisher(Knights(), load_cards()), {"enemy_left": 900, "enemy_right": 1500}
    end = finish_state(hp, time_left=6.0, overtime=True, hit={"enemy_left": 99.5})  # hit just now: no matter
    assert brain.decide(end, 100.0) == Play(1, Finisher.TOWERS["enemy_left"])  # the Fireball first: slower to land
    after = finish_state(hp, time_left=5.0, overtime=True, hand=("Knight", "Minions", "Arrows", "Giant"))
    assert brain.decide(after, 101.0) == Play(2, Finisher.TOWERS["enemy_left"])  # the Arrows right behind it
    assert brain.decide(finish_state(hp, time_left=30.0, overtime=True), 102.0) == Play(0, (3, 17))  # not yet
    assert brain.decide(finish_state(hp, time_left=6.0), 103.0) == Play(0, (3, 17))  # normal time: crowns decide
    assert brain.decide(finish_state(hp, time_left=0.0, overtime=True), 104.0) == Play(1, (3, 5))  # 0.0 is a time


def test_finisher_leaves_a_tower_to_the_troops_still_hitting_it():
    """12:14 on 2026-09-30: a Fireball thrown at a tower at 104 our troops were taking down landed on its rubble."""
    brain = Finisher(Knights(), load_cards())
    assert brain.decide(finish_state({"enemy_right": 104}, hit={"enemy_right": 9.0}), 10.0) == Play(0, (3, 17))
    assert brain.decide(finish_state({"enemy_right": 104}, hit={"enemy_right": 9.0}), 11.5) == Play(1, (14, 5))

def test_finisher_keeps_the_spells_elixir_while_it_waits_out_the_quiet():
    """The situation bank, 20261007_214715: our Fireball took their tower to 36; waiting out its QUIET, the Knight went
    on a lone troop with 4.1 elixir and the Fireball had to wait 8 s more. Plays that leave the spell's cost go on."""
    brain, hit = Finisher(Knights(), load_cards()), {"enemy_right": 9.5}
    hand = ("Knight", "Archers", "Fireball", "Giant")
    assert brain.decide(finish_state({"enemy_right": 36}, 4.1, hit=hit, hand=hand), 10.0) is None  # keeps the 4
    assert brain.why == "keeping the finish", brain.why
    assert brain.decide(finish_state({"enemy_right": 36}, 8.0, hit=hit, hand=hand), 10.0) == Play(0, (3, 17))  # 5 left
    assert brain.decide(finish_state({"enemy_right": 36}, 4.1, hit=hit, hand=hand), 11.6) == Play(2, (14, 5))


def test_finisher_leaves_a_tower_our_troops_stand_at():
    """17:26 on 2026-10-01 (the user saw it): our Giant knocked their left tower down while its 56 still showed, its
    HP unchanged for 2 s (the last hit took it from 56 to rubble), and a Fireball went on the rubble."""
    brain = Finisher(Knights(), load_cards())
    s = finish_state({"enemy_left": 56}, hit={"enemy_left": 6.0})
    s.units = [Unit("Giant", 3, 7, True, False, True)]
    assert brain.decide(s, 10.0) == Play(0, (3, 17))  # ours at it: it's theirs to take
    s.units = [Unit("Giant", 3, 7, False, False, True), Unit("Knight", 14, 7, True, False, False)]
    assert brain.decide(s, 10.0) == Play(1, (3, 5))  # one of theirs there, ours at the other tower: spell it

def test_finisher_spells_a_tower_they_can_take_before_anything_else():
    brain = Finisher(Knights(), load_cards())
    # measured on this server's towers (level 5): Fireball 75, Arrows 3 x 14; the king left at 164 was out of reach
    assert brain.decide(finish_state({"enemy_king": 164}), 0.0) == Play(0, (3, 17))
    king = Play(1, Finisher.TOWERS["enemy_king"])  # Fireball first: the Arrows alone won't take 110
    assert brain.decide(finish_state({"enemy_king": 110, "enemy_left": 1500}), 0.0) == king
    assert brain.decide(finish_state({"enemy_king": 110}), 1.0) == Play(0, (3, 17))  # the Fireball is on its way
    assert brain.decide(finish_state({"enemy_king": 35}), 4.0) == Play(2, Finisher.TOWERS["enemy_king"])
    assert brain.decide(finish_state({"enemy_right": 40}), 4.0) == Play(2, Finisher.TOWERS["enemy_right"])  # the
    # cheapest spell that takes it alone
    assert brain.decide(finish_state({"enemy_left": 500}), 9.0) == Play(0, (3, 17))  # out of the spells' reach
    assert brain.decide(finish_state({"enemy_left": 40}, towers={"enemy_left": "destroyed"}), 9.0) == Play(0, (3, 17))


def test_finisher_chips_a_tower_our_two_spells_take_one_after_the_other():
    """The user, 2026-10-08 (23:55's match): their king at 144, the Fireball in hand, the Arrows just thrown on troops:
    100 alone short of it, so nothing went till the end. The one in hand now, the other once it cycles back."""
    brain = Finisher(Knights(), load_cards())  # Fireball 75 and Arrows 42 here: 117 together
    hand = ("Knight", "Fireball", "Minions", "Giant")
    assert brain.decide(finish_state({"enemy_king": 100}, hand=hand), 0.0) == Play(1, Finisher.TOWERS["enemy_king"])
    assert brain.why == "finish"
    assert brain.decide(finish_state({"enemy_king": 150}, hand=hand), 9.0) == Play(0, (3, 17))  # past both: no chip


def test_finisher_saves_the_elixir_for_a_tower_it_can_take():
    brain = Finisher(Knights(), load_cards())
    assert brain.decide(finish_state({"enemy_king": 110}, elixir=2.0, threats=[Threat(3, 20, 3, False)]), 0.0) is None
    assert brain.decide(finish_state({"enemy_left": 110}, elixir=2.0), 0.0) is None
    under_attack = finish_state({"enemy_left": 110}, elixir=2.0, threats=[Threat(3, 20, 3, False)])
    assert brain.decide(under_attack, 0.0) == Play(0, (3, 17))  # a princess tower waits for the defence


def test_finisher_starts_each_battle_afresh():
    inner = Knights()
    brain = Finisher(inner, load_cards())
    brain.decide(finish_state({"enemy_king": 40}), 0.0)
    brain.new_battle(0.5)  # a new battle: no spell of the last one is still on its way
    assert inner.battles == [0.5] and brain.decide(finish_state({"enemy_king": 40}), 1.0) == Play(2, (8, 2))


def test_rule_brain_defends_before_anything_else():
    brain = RuleBrain(CARDS)
    p = brain.decide(battle(["Giant", "Knight", "Mini P.E.K.K.A", "Arrows"], 8.0, [(4, 22, 1, False)]), 0.0)
    assert p == Play(1, (4, 24)), p  # Knight in front of it, not a Giant push; Mini P.E.K.K.A kept for tanks
    assert brain.decide(battle(["Giant", "Knight", "Archers", "Arrows"], 8.0, [(4, 22, 1, False)]), 1.0) is None
    q = brain.decide(battle(["Giant", "Knight", "Archers", "Arrows"], 8.0, [(4, 22, 1, False)]), 5.0)
    assert q == Play(1, (4, 24)), q  # still there after the 4 s gap: next defender


def test_rule_brain_answers_a_giant_with_mini_pekka_never_arrows():
    brain = RuleBrain(CARDS)
    p = brain.decide(battle(["Knight", "Arrows", "Mini P.E.K.K.A", "Musketeer"], 5.0, [(4, 22, 1, True)]), 0.0)
    assert p == Play(2, (4, 24)), p  # Mini P.E.K.K.A in its face, never behind it
    q = RuleBrain(CARDS).decide(battle(["Arrows", "Knight", None, None], 5.0, [(4, 22, 4, True)]), 0.0)
    assert q == Play(1, (4, 24)), q  # no Mini P.E.K.K.A in hand: a troop, never Arrows on a tank
    wait = RuleBrain(CARDS).decide(battle(["Minions", "Mini P.E.K.K.A", "Arrows", None], 3.1, [(4, 22, 1, True)]), 0.0)
    assert wait is None, wait  # Mini P.E.K.K.A in hand but 3.1 elixir: wait for it, don't spend the elixir elsewhere


def test_rule_brain_meets_a_giant_at_the_bridge_only_with_the_elixir_there_when_it_comes():
    """The user, 2026-10-04: always in the Giant's face (toward our tower), never behind it. With its elixir there
    when the Giant comes, at the bridge; saved up for after, on the Hog Rider's spot one tile toward the middle:
    (3, 21) left, (14, 21) right, unless that is behind the Giant."""
    hand = ["Knight", "Arrows", "Mini P.E.K.K.A", "Musketeer"]
    assert RuleBrain(CARDS).decide(battle(hand, 5.0, [(3, 17, 1, True)]), 0.0) == Play(2, (3, 19))  # bridge
    for x, spot in ((3, (3, 21)), (14, (14, 21))):
        rules = RuleBrain(CARDS)
        assert rules.decide(battle(hand, 3.1, [(x, 17, 1, True)]), 0.0) is None  # saving for it
        later = rules.decide(battle(hand, 4.0, [(x, 19, 1, True)]), 2.0)
        assert later == Play(2, spot), later
    rules = RuleBrain(CARDS)
    rules.decide(battle(hand, 3.1, [(4, 17, 1, True)]), 0.0)
    assert rules.decide(battle(hand, 4.0, [(4, 23, 1, True)]), 4.0) == Play(2, (4, 25))  # past the spot: in its face
    rules = RuleBrain(CARDS)
    rules.decide(battle(hand, 3.1, [(3, 17, 1, True)]), 0.0)
    assert rules.decide(battle(hand, 4.0, [(3, 20, 1, True)]), 3.0) == Play(2, (3, 22))  # the spot behind it: in its face


def test_rule_brain_arrows_a_swarm_and_stays_on_its_half():
    brain = RuleBrain(CARDS)
    p = brain.decide(battle(["Knight", "Arrows", "Musketeer", "Giant"], 5.0, [(13, 20, 5, False), (4, 25, 1, False)]), 0.0)
    assert p == Play(1, (13, 20)), p  # swarm: Arrows right on it (the other threat is nearer our king but single)
    q = RuleBrain(CARDS).decide(battle(["Knight", "Giant", None, None], 5.0, [(9, 15, 1, False)]), 0.0)
    assert q == Play(0, (9, 21)), q  # an attacker on the bridge: met in our tower's reach, never on the river


def test_rule_brain_fireballs_a_pair_and_keeps_arrows_for_swarms():
    p = RuleBrain(CARDS).decide(battle(["Knight", "Fireball", "Arrows", "Giant"], 5.0, [(4, 22, 2, False)]), 0.0)
    assert p == Play(1, (4, 22)), p  # two troops (Archers): Fireball, not Arrows, not a Knight
    q = RuleBrain(CARDS).decide(battle(["Knight", "Fireball", "Arrows", "Giant"], 5.0, [(4, 22, 4, False)]), 0.0)
    assert q == Play(2, (4, 22)), q  # a swarm: Arrows first
    r = RuleBrain(CARDS).decide(battle(["Knight", "Fireball", "Arrows", "Giant"], 5.0, [(4, 22, 2, True)]), 0.0)
    assert r == Play(0, (4, 24)), r  # a tank's group never gets a spell


def test_arrows_are_worth_it_on_cards_worth_their_elixir_seen_on_our_half():
    """The user, 2026-10-03 (match 4 of the third v13 batch, 0:47): Archers (3) and a Bomber (2) crossed and no Arrows
    went, "even Archers alone are worth Arrows". Our level-5 Arrows leave Archers and the Bomber all but dead for the
    tower; the detector sees two Archers walking together as one box. A spell on our half is worth it when the cards it
    kills or cripples there cost at least the spell, each card once."""
    from bot.brain import spell_worth
    them = lambda *named: [Unit(n, 4, y, False, False, False) for n, y in named]  # noqa: E731
    assert spell_worth("Arrows", them(("Archers", 18)))[0] is not None  # one box: Archers, 3 elixir = Arrows
    assert spell_worth("Arrows", them(("Archers", 18), ("Bomber", 18)))[0] is not None  # 5 for 3
    assert spell_worth("Arrows", them(("Goblins", 17), ("Firecracker", 16)))[0] is not None  # 1:26 that match
    assert spell_worth("Arrows", them(("Skeletons", 18)))[0] is None  # 1 elixir: the tower's
    assert spell_worth("Arrows", them(("Minions", 18)))[0] is None  # one Minion seen of three: 1.5 of 3
    assert spell_worth("Arrows", them(("Minions", 18), ("Minions", 19)))[0] is not None  # two of three: all of them
    assert spell_worth("Arrows", them(("Knight", 18), ("Barbarians", 18)))[0] is None  # Arrows hurt neither much
    assert spell_worth("Arrows", them(("Archers", 6)))[0] is None  # on their half: no defence to make


def test_rule_brain_spells_only_what_the_spell_kills_and_aims_where_they_will_be():
    """2026-09-30: half our defensive spells landed on no enemy unit, and 40 Arrows and 24 Fireballs on Barbarians,
    which outlive both at our level. With the unit detector's names, a spell needs troops it kills under it."""
    hand = ["Knight", "Fireball", "Arrows", "Giant"]
    s = battle(hand, 6.0, [(4, 20, 4, False)])
    s.units = [Unit("Barbarians", 4, 20 + i % 2, False, False, False) for i in range(4)]
    p = RuleBrain(CARDS).decide(s, 0.0)
    assert hand[p.slot] == "Fireball", p  # v9: they outlive it, all but dead, for the tower (SPELL_CRIPPLES)
    s.hand = hand = ["Knight", "Minions", "Arrows", "Giant"]
    p = RuleBrain(CARDS).decide(s, 0.0)
    assert hand[p.slot] != "Arrows", p  # Arrows still leaves them standing: a troop, not a spell they walk through
    s = battle(hand, 6.0, [(13, 19, 3, False)])
    s.units = [Unit("Goblins", 13 + i % 2, 19, False, False, False) for i in range(3)]
    p = RuleBrain(CARDS).decide(s, 0.0)
    assert hand[p.slot] == "Arrows" and p.tile[1] > 19, p  # aimed ahead, toward our tower: where they'll be
    s = battle(hand, 6.0, [(4, 22, 4, False)])  # no unit detector (badges only): the swarm rule as before
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(2, (4, 22))



def test_rule_brain_answers_an_air_group_with_a_card_that_hits_air():
    p = RuleBrain(CARDS).decide(battle(["Knight", "Mini P.E.K.K.A", "Musketeer", "Giant"], 8.0,
                                       [(4, 22, 3, False, True)]), 0.0)
    assert p == Play(2, (8, 21)), p  # Minions overhead: the Knight first in line can't touch them, the Musketeer can
    # (from the middle)
    q = RuleBrain(CARDS).decide(battle(["Knight", "Mini P.E.K.K.A", "Giant", None], 8.0, [(4, 22, 3, False, True)]), 0.0)
    assert q is None, q  # nothing in hand hits air: no troop thrown under them


def test_units_carry_how_fast_they_walk_and_spells_lead_by_it():
    """The user, 2026-10-04: "you are missing too many fireballs, you don't measure that the troops are moving". Of
    tonight's 71 spells on our half, the troops left standing were mostly behind where it fell (Spear Goblins and
    Skeleton Dragons stop to shoot): every troop was led 1.5 tiles. Now each is led by how it moved in the last second,
    over the spell's flight to it; one standing gets none. Measured on 223 tracked troops 2.2 s on (2026-10-04): their
    velocity over 2 s misses by a median 3.0 tiles (whole tiles, a second apart); moving or not from it, then the
    card's official speed toward our tower: 1.6 (65% within a Fireball's 2.5, the old 1.5 tiles on 48%)."""
    from bot.brain import ahead
    from bot.units import with_velocity
    before = [Unit("Goblins", 4, 17, False, False, False), Unit("Spear Goblins", 6, 18, False, False, False),
              Unit("Knight", 4, 22, True, False, False)]
    now = [Unit("Goblins", 4, 19, False, False, False), Unit("Spear Goblins", 6, 18, False, False, False),
           Unit("Archers", 12, 20, False, False, False), Unit("Knight", 4, 21, True, False, False)]
    got = with_velocity(now, [(9.0, before)], 10.0)
    assert (got[0].vx, got[0].vy) == (0.0, 2.0), got[0]  # walked 2 tiles in a second
    assert (got[1].vx, got[1].vy) == (0.0, 0.0), got[1]  # stood
    assert got[2].vx is None and got[3].vx is None, got  # not seen then; ours: none
    assert ahead(got[1], "Fireball") == (6, 18)  # standing: where it stands
    x, y = ahead(got[0], "Fireball")  # moving: its official speed (Goblins 2 tiles/s) over the flight, to our tower
    fly = 1.18 + 0.088 * ((4.5 - 9) ** 2 + (19 - 29.5) ** 2) ** 0.5
    assert abs(((x - 4) ** 2 + (y - 19) ** 2) ** 0.5 - 2 * fly) < 1e-9 and x < 4 and y > 23, (x, y)
    slow = ahead(got[0]._replace(name="Archers", vy=0.3, vx=0.6), "Fireball")  # 1 tile/s however it was measured
    assert abs(((slow[0] - 4) ** 2 + (slow[1] - 19) ** 2) ** 0.5 - fly) < 1e-9, slow
    x, y = ahead(Unit("Goblins", 4, 19, False, False, False), "Fireball")
    assert abs(((x - 4) ** 2 + (y - 19) ** 2) ** 0.5 - 1.5) < 1e-9, (x, y)  # never measured: 1.5 tiles to the tower
    far = with_velocity([Unit("Goblins", 4, 19, False, False, False)],
                        [(9.0, [Unit("Goblins", 14, 19, False, False, False)])], 10.0)
    assert far[0].vx is None, far  # 10 tiles in a second: another Goblin, not this one


def test_with_elixir_to_spare_defenders_go_together():
    """bot.bughunt, 2026-10-06 15:44: Ice Golem, Wizard, Musketeer and Bandit took our tower (1,900 in 6 s) while
    the bot held 7-8 elixir and put a defender down every 6 s, waiting DEFEND_GAP after each. With FLUSH elixir it
    doesn't wait."""
    hand = ["Knight", "Archers", "Musketeer", "Giant"]
    rules = RuleBrain(CARDS)
    assert rules.decide(battle(hand, 8.0, [(3, 21, 4, False)]), 0.0)
    assert rules.decide(battle(hand, 7.0, [(3, 22, 4, False)]), 1.0)  # 7 elixir left: the next goes now
    rules = RuleBrain(CARDS)
    rules.decide(battle(hand, 6.0, [(3, 21, 4, False)]), 0.0)
    assert rules.decide(battle(hand, 4.0, [(3, 22, 4, False)]), 1.0) is None  # short of it: let the first work


def test_a_lone_knight_gets_minions_or_the_mini_pekka():
    """Their Knight (level 8 against ours at 6) hit our towers in 17 of 30 losses on 10-06, alone in 12 of 16 hits;
    our Knight, Musketeer or Archers went in front of it. A lone Knight can't hit air: Minions; else the Mini
    P.E.K.K.A in its face, which wins the melee."""
    knight = [Unit("Knight", 3, 19, False, False, False)]

    def push(hand):
        s = battle(hand, 5.0, [(3, 19, 1, False)])
        s.units = knight
        return s
    hand = ["Knight", "Minions", "Musketeer", "Giant"]
    p = RuleBrain(CARDS).decide(push(hand), 0.0)
    assert p.slot == 1, p  # Minions over it
    hand = ["Knight", "Mini P.E.K.K.A", "Musketeer", "Giant"]
    p = RuleBrain(CARDS).decide(push(hand), 0.0)
    assert p == Play(1, (3, 21)), p  # the Mini P.E.K.K.A in its face


def test_a_spell_waits_for_a_second_look_at_its_target():
    """The user, 2026-10-06 (a screenshot): Arrows on nothing. Two Skeletons left from a push crossed the bridge; one
    look named one Archers (worth Arrows), the tower killed both before the Arrows landed 2.2 s later. A spell goes
    once its target was worth it on looks SPELL_CONFIRM s apart, every look between agreeing."""
    hand = ["Arrows", "Giant", None, None]  # no defender to play meanwhile: only the spell to decide
    archers = [Unit("Archers", 3, 18, False, False, False)]
    skeletons = [Unit("Skeletons", 3, 17, False, False, False)]

    def look(units):
        s = battle(hand, 4.0, [(3, 17, 2, False)])
        s.units = units
        return s
    rules = RuleBrain(CARDS)
    rules.SPELL_CONFIRM = 0.4
    rules.decide(look(skeletons), 0.0)
    p = rules.decide(look(archers), 0.2)
    assert p is None or hand[p.slot] != "Arrows", p  # one look: not yet
    p = rules.decide(look(archers), 0.4)
    assert p is None or hand[p.slot] != "Arrows", p  # 0.2 s of it
    p = rules.decide(look(archers), 0.7)
    assert p and hand[p.slot] == "Arrows", p  # 0.5 s, every look agreeing: thrown
    rules = RuleBrain(CARDS)
    rules.SPELL_CONFIRM = 0.4
    rules.decide(look(archers), 0.0)
    rules.decide(look(skeletons), 0.3)  # the look between says no
    p = rules.decide(look(archers), 0.6)
    assert p is None or hand[p.slot] != "Arrows", p


def test_arrows_always_go_on_goblins_spear_goblins_and_minions():
    """The user, 2026-10-06 (a screenshot, our tower down): "just throw arrows on spear goblins, goblins and minions,
    and minion horde also". Two of them under it are enough, whatever the troop count or elixir rule says."""
    from bot.brain import spell_worth
    for name in ("Goblins", "Spear Goblins", "Minions", "Minion Horde", "Goblin Gang"):
        two = [Unit(name, 3 + i, 20, False, name.startswith("Minion"), False) for i in range(2)]
        assert spell_worth("Arrows", two)[0] is not None, name
    hand = ["Knight", "Arrows", "Musketeer", "Minions"]
    s = battle(hand, 5.0, [(13, 21, 3, False)])
    s.units = [Unit("Spear Goblins", 13, 21, False, False, False), Unit("Goblins", 14, 21, False, False, False)]
    assert RuleBrain(CARDS).decide(s, 0.0).slot == 1  # Arrows, not a defender
    one = [Unit("Goblins", 3, 20, False, False, False)]
    assert spell_worth("Arrows", one)[0] is None  # a lone leftover: the tower's


def test_a_skeleton_army_always_gets_arrows():
    """The user, 2026-10-06: "skeleton army should always be hit by arrows". Its 15 skeletons are seen a few at a
    time and v21's elixir check counted 8 of them at 8/14 of the card; the detector may also name them Skeletons, 1
    elixir a card. A swarm card counts in full once SWARM_FULL of it are seen, and more Skeletons than one card
    brings are an army."""
    from bot.brain import spell_worth
    army = [Unit("Skeleton Army", 3 + i % 3, 19 + i // 3, False, False, False) for i in range(5)]
    assert spell_worth("Arrows", army)[0] is not None
    named = [Unit("Skeletons", 3 + i % 3, 19 + i // 3, False, False, False) for i in range(5)]
    assert spell_worth("Arrows", named)[0] is not None  # 5 Skeletons: more than one card's 3
    three = [Unit("Skeletons", 3 + i, 19, False, False, False) for i in range(3)]
    assert spell_worth("Arrows", three)[0] is None  # one Skeletons card (1 elixir): not worth Arrows
    hand = ["Knight", "Arrows", "Musketeer", "Giant"]
    s = battle(hand, 4.0, [(4, 20, 6, False)])
    s.units = army
    assert RuleBrain(CARDS).decide(s, 0.0).slot == 1  # the rule brain throws them


def test_no_fireball_on_cheap_troops():
    """The user, 2026-10-05: a Fireball (4) on Skeletons and an Electro Spirit (1 + 1). Counting troops, three of
    them were worth it; the cards it kills must be worth the spell, a single elixir short at most."""
    from bot.brain import spell_worth
    cheap = [Unit("Skeletons", 3, 19, False, False, False), Unit("Skeletons", 4, 19, False, False, False),
             Unit("Electro Spirit", 3, 20, False, False, False)]
    assert spell_worth("Fireball", cheap)[0] is None
    archers = [Unit("Archers", 3, 19, False, False, False), Unit("Archers", 4, 19, False, False, False)]
    assert spell_worth("Fireball", archers)[0] is not None  # Archers (3): one short, still worth it
    goblins = [Unit("Goblins", 3 + i % 2, 19, False, False, False) for i in range(3)]
    assert spell_worth("Arrows", goblins)[0] is not None  # Arrows (3) on Goblins (2), as before


def test_rule_brain_answers_barbarians_the_users_way():
    """The user, 2026-10-04 (Barbarians did the most damage to our towers in 86 losses): a Fireball on them; Minions
    when nothing with them hits air, else a Knight first to cover the Minions; a Mini P.E.K.K.A not on top of them
    ("they will destroy him instantly") but a few tiles on, where they walk into it; or Archers behind the tower."""
    barbs = [Unit("Barbarians", 3 + i % 2, 19 + i // 2, False, False, False) for i in range(4)]

    def push(hand, units=barbs, elixir=4.0):
        s = battle(hand, elixir, [(3, 19, 4, False)])
        s.units = list(units)
        return s
    p = RuleBrain(CARDS).decide(push(["Knight", "Fireball", "Minions", "Archers"]), 0.0)
    assert p.slot == 1 and abs(p.tile[0] - 3.5) <= 2 and 19 <= p.tile[1] <= 23, p  # Fireball, on them
    p = RuleBrain(CARDS).decide(push(["Knight", "Minions", "Mini P.E.K.K.A", "Giant"]), 0.0)
    assert p.slot == 1, p  # Minions: nothing there hits air
    covered = barbs + [Unit("Archers", 4, 18, False, False, False)]
    rules, hand = RuleBrain(CARDS), ["Knight", "Minions", "Mini P.E.K.K.A", "Giant"]
    p = rules.decide(push(hand, covered), 0.0)
    assert p.slot == 0 and p.tile[1] >= 21, p  # Archers with them: the Knight first, in front
    p = rules.decide(push(hand, covered), 5.0)
    assert p and p.slot == 1, p  # then the Minions, behind the Knight
    p = RuleBrain(CARDS).decide(push(["Mini P.E.K.K.A", "Giant", "Arrows", None], covered), 0.0)
    assert p.slot == 0 and p.tile[1] >= 19 + 4, p  # never on top of them: a few tiles on
    at_tower = [u._replace(y=24) for u in covered]
    s = battle(["Mini P.E.K.K.A", "Archers", "Giant", None], 4.0, [(3, 24, 4, False)])
    s.units = at_tower
    p = RuleBrain(CARDS).decide(s, 0.0)
    assert p.slot == 1 and p.tile == (8, 24), p  # at the tower already: Archers in the middle, not the Mini P.E.K.K.A
    # (the user: never behind the tower; in the middle the Barbarians turn to them under both princess towers)
    right = [u._replace(x=u.x + 11) for u in at_tower]
    s = battle(["Mini P.E.K.K.A", "Archers", "Giant", None], 4.0, [(14, 24, 4, False)])
    s.units = right
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(1, (9, 24))  # the right lane's: the middle from its side


def test_rule_brain_answers_their_hog_rider_with_the_tank_killer():
    """The user, 2026-10-03: a Battle Ram and a Hog Rider took no Mini P.E.K.K.A. In that match the detector named
    the Hog Rider in 3 half-second looks and the Battle Ram in 1 (they are fast), and never among their cards at a
    deploy, which the rule waited for: one sighting in a push is enough now, and its lane is remembered RUSH_MEMORY s."""
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Musketeer"]
    s = battle(hand, 6.0, [(14, 20, 1, False)])
    s.units = [Unit("Hog Rider", 14, 20, False, False, False)]
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(1, (15, 21))  # seen in the push: the Mini P.E.K.K.A on its spot
    rules = RuleBrain(CARDS)
    seen = battle(hand, 6.0, [])  # the Battle Ram seen crossing, no badge read yet
    seen.units = [Unit("Battle Ram", 13, 15, False, False, False)]
    rules.decide(seen, 0.0)
    after = battle(hand, 6.0, [(13, 19, 1, False)])  # a second on: its badge, the detector no longer names it
    assert rules.decide(after, 1.0) == Play(1, (15, 21)), rules.decide(after, 1.0)  # remembered: the Mini P.E.K.K.A


def test_a_threat_no_troop_is_seen_at_gets_archers_or_minions_first():
    """recording.rule_scan's breakdown (2026-10-11, 7,000 plays): a defender sent at a badge with no enemy troop seen
    near it, the Musketeer -127 older / -134 recent HP over the state's prediction, the Knight -78 / -68, the Archers
    +24 / +16: the cheap ranged or flying ones first there; a troop seen keeps the order (the Knight first)."""
    hand = ["Knight", "Musketeer", "Archers", "Giant"]
    unseen = battle(hand, 6.0, [(4, 20, 1, False)])
    unseen.units = [Unit("Knight", 9, 6, False, False, False)]  # theirs, but far up their half: none at the badge
    p = RuleBrain(CARDS).decide(unseen, 0.0)
    assert p and hand[p.slot] == "Archers", p
    seen = battle(hand, 6.0, [(4, 20, 1, False)])
    seen.units = [Unit("Valkyrie", 4, 20, False, False, False)]
    p = RuleBrain(CARDS).decide(seen, 0.0)
    assert p and hand[p.slot] == "Knight", p


def test_their_pekka_gets_minions_first():
    """The user, 2026-10-10 (the situation bank, 20261008_012529: our Mini P.E.K.K.A met their P.E.K.K.A alone at the
    bridge and the tower went from 2,184 to 31): Minions first on a P.E.K.K.A, it can't hit air."""
    hand = ["Mini P.E.K.K.A", "Minions", "Knight", "Arrows"]
    s = battle(hand, 7.0, [(14, 18, 1, True)])
    s.units = [Unit("P.E.K.K.A", 14, 18, False, False, True)]
    rules = RuleBrain(CARDS)
    p = rules.decide(s, 0.0)
    assert p and hand[p.slot] == "Minions" and p.tile[0] in (13, 14, 15) and p.tile[1] >= 21, p  # in our tower's reach
    assert rules.why == "pekka", rules.why
    no_minions = battle(["Mini P.E.K.K.A", "Archers", "Knight", "Arrows"], 7.0, [(14, 18, 1, True)])
    no_minions.units = s.units
    p = RuleBrain(CARDS).decide(no_minions, 0.0)
    assert p and p.slot == 0 and p.tile[1] >= 21, p  # none in hand: the tank killer, in our tower's reach (the bank:
    # at the bridge, (14, 18), it met the P.E.K.K.A alone; the Giant's bridge spot is the user's for Giants)
    giant = battle(hand, 7.0, [(14, 18, 1, True)])
    giant.units = [Unit("Giant", 14, 18, False, False, True)]
    assert RuleBrain(CARDS).decide(giant, 0.0).slot == 0  # a Giant still gets the Mini P.E.K.K.A (the user's rule)
    poor = battle(hand, 3.5, [(14, 18, 1, True)])  # the Mini P.E.K.K.A's 4 not there yet, the Minions' 3 are
    poor.units = s.units
    p = RuleBrain(CARDS).decide(poor, 0.0)
    assert p and hand[p.slot] == "Minions", p  # no saving for the tank killer: the Minions go


def test_rule_brain_meets_their_hog_rider_on_the_users_spot():
    """The user, 2026-10-03 (a screenshot): the Mini P.E.K.K.A on tile (2, 21), just outside our left princess tower
    toward the river, counters a Hog Rider without a hit on the tower; (15, 21) on the right. One already past that
    row gets it right at it, as before."""
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Musketeer"]
    left = battle(hand, 6.0, [(3, 18, 1, False)])
    left.units = [Unit("Hog Rider", 3, 18, False, False, False)]
    assert RuleBrain(CARDS).decide(left, 0.0) == Play(1, (2, 21))
    past = battle(hand, 6.0, [(4, 23, 1, False)])
    past.units = [Unit("Hog Rider", 4, 23, False, False, False)]
    assert RuleBrain(CARDS).decide(past, 0.0) == Play(1, (4, 25))


def test_rule_brain_never_saves_for_their_hog_rider_nor_remembers_it_as_a_tank():
    """Review, 2026-09-30: a named Hog Rider marked a tank took the Giant's rule, waiting for the Mini P.E.K.K.A's
    elixir (and 6 s of the lane as a tank's) while it hit our tower."""
    rules, hand = RuleBrain(CARDS), ["Knight", "Musketeer", "Mini P.E.K.K.A", "Fireball"]
    hog = battle(hand, 3.0, [(14, 22, 1, False)])
    hog.units, hog.their_cards = [Unit("Hog Rider", 14, 22, False, False, False)], {"Hog Rider": 1}
    assert rules.decide(hog, 0.0) == Play(0, (14, 24))  # the Mini P.E.K.K.A short of elixir: the Knight now
    after = battle(hand, 3.0, [(14, 20, 2, False)])  # the Hog Rider gone, two more in its lane
    assert rules.decide(after, 5.0) == Play(0, (14, 22))  # no tank remembered there, no waiting


def test_rule_brain_never_puts_a_defender_where_the_game_refuses_it():
    at_king = RuleBrain(CARDS).decide(battle(["Knight", "Giant", None, None], 5.0, [(8, 27, 1, False)]), 0.0)
    assert at_king == Play(0, (8, 25)), at_king  # 2 tiles on is our king tower: in front of it instead
    back = RuleBrain(CARDS).decide(battle(["Knight", "Giant", None, None], 5.0, [(3, 30, 1, False)]), 0.0)
    assert back == Play(0, (3, 30)), back  # never the last row: the game refused all 292 taps there


def test_rule_brain_spells_nothing_where_the_detector_saw_no_troop_it_kills():
    """2026-09-30's A/B: 11 of the new rules' 21 defensive spells went on a badge group while the detector ran and saw
    no troop they kill: a frame without units fell back to the count rule meant for when there's no detector."""
    hand = ["Knight", "Fireball", "Arrows", "Giant"]
    s = battle(hand, 6.0, [(4, 22, 4, False)])
    s.named = True  # the detector looked and saw nothing
    assert hand[RuleBrain(CARDS).decide(s, 0.0).slot] == "Knight"


def test_rule_brain_never_spells_troops_like_ours_while_ours_may_be_about():
    """The A/B's 7 spells on troops named like cards of our own deck (6 on Minions) killed something once: we play
    Minions too, and the side model reads a third of ours as theirs."""
    hand = ["Musketeer", "Fireball", "Arrows", "Giant"]
    s = battle(hand, 6.0, [(13, 19, 3, False, True)])
    s.units = [Unit("Minions", 13 + i % 2, 19, False, True, False) for i in range(3)]
    s.our_cards = {"Minions": 10.0}  # ours went down at 10 s
    assert RuleBrain(CARDS).decide(s, 15.0) == Play(0, (9, 21))  # 5 s on: likely ours, read as theirs; the Musketeer
    assert hand[RuleBrain(CARDS).decide(s, 31.0).slot] == "Arrows"  # 21 s on: ours are gone, these are theirs


def test_rule_brain_meets_a_push_inside_our_towers_range():
    """v5, 2026-09-30: our Knight met their Knight and Bomber on the bridge, beyond our tower's reach, while one of
    them walked past it onto the tower (1453 to 86 in 12 s)."""
    p = RuleBrain(CARDS).decide(battle(["Knight", "Giant", None, None], 5.0, [(13, 16, 2, False)]), 0.0)
    assert p == Play(0, (13, 21)), p  # it comes to us, into the tower's range


def test_rule_brain_puts_a_ranged_defender_in_the_middle():
    """The pros (the lessons, 2026-10-06): on defence the Musketeer goes in the middle in 62% of 244 plays, the
    Archers in 56% of 644, behind the push's tower in 7% and 4%; the push turns to them under both princess towers."""
    s = battle(["Musketeer", "Giant", None, None], 5.0, [(4, 18, 2, False)])
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(0, (8, 21))  # v37: two rows on (the value model, 219 matches: the
    # rules' Musketeer at row 23 -107 +- 22 HP a play over the state's prediction, the net's at (8, 21) +76 +- 35)
    s = battle(["Archers", "Giant", None, None], 5.0, [(14, 18, 2, False)])
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(0, (9, 23))  # a right push: the middle from its side


def test_rule_brain_sends_minions_over_a_push_that_cannot_hit_air():
    """v5: Barbarians took a tower in 14 s through a Musketeer, a Knight and Archers placed one after another."""
    hand = ["Knight", "Minions", "Musketeer", "Giant"]
    s = battle(hand, 6.0, [(4, 18, 5, False)])
    s.units = [Unit("Barbarians", 4 + i % 2, 18, False, False, False) for i in range(5)]
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(1, (4, 21))  # nothing of theirs there hits air
    s.units.append(Unit("Spear Goblins", 4, 17, False, False, False))
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(0, (4, 21))  # the Spear Goblins would: the Knight
    s.units = [Unit("Barbarians", 4, 18, False, False, False)]  # 5 badges, the detector saw 1: the rest unknown
    assert RuleBrain(CARDS).decide(s, 0.0) == Play(0, (4, 21))  # not sure none hits air: the Knight
    s.units = [Unit("Knight", 4 + i % 2, 18, False, False, False) for i in range(5)]
    s.our_cards = {"Knight": 0.0}  # "their" Knights, ours a second ago: likely ours, read as theirs
    p = RuleBrain(CARDS).decide(s, 1.0)
    assert p.slot == 1, p  # none of theirs seen at the badges then: Minions first (v39), not the Knight


def test_rule_brain_fireballs_barbarians():
    """v9, the user's idea: Fireball (4) on Barbarians (5), in 27 of the 48 pushes that took a tower from v6 and v7;
    it leaves them all but dead for the tower."""
    s = battle(["Fireball", "Knight", "Giant", "Musketeer"], 5.0, [(4, 19, 5, False)])
    s.units = [Unit("Barbarians", 3 + i % 3, 19, False, False, False) for i in range(4)]
    p = RuleBrain(CARDS).decide(s, 0.0)
    assert p.slot == 0 and abs(p.tile[0] - 4) <= 1 and p.tile[1] >= 19, p  # on them, where they walk to
    s.units = s.units[:2]  # 2 of them: not worth 4 elixir
    assert RuleBrain(CARDS).decide(s, 0.0).slot != 0
    s.units = [Unit("Barbarians", 3 + i % 3, 19, False, False, False) for i in range(4)]
    s.hand = ["Arrows", "Knight", "Giant", "Musketeer"]  # Arrows doesn't hurt them enough
    assert RuleBrain(CARDS).decide(s, 0.0).slot != 0

def test_cards_table_has_the_starter_deck():
    assert [c for c in STARTER if c not in CARDS] == []
    assert CARDS["Giant"] == (5, "Troop") and CARDS["Arrows"] == (3, "Spell")


def test_rule_brain_waits_without_elixir():
    assert RuleBrain(CARDS).decide(battle(["Giant", "Musketeer", "Fireball", "Knight"], 2.0), 0.0) is None


def test_rule_brain_pushes_with_the_giant_then_supports_it():
    brain = RuleBrain(CARDS)
    p = brain.decide(battle(["Knight", "Giant", "Arrows", "Musketeer"], 8.0), 10.0)
    assert p == Play(1, (RuleBrain.LANES[0], RuleBrain.BACK)), p
    q = brain.decide(battle(["Knight", "Minions", "Arrows", "Musketeer"], 4.0), 13.0)
    assert q == Play(0, (RuleBrain.LANES[0], RuleBrain.BACK)), q  # support follows the Giant's lane


def test_rule_brain_counter_pushes_with_the_giant_at_the_bridge():
    # 74 of our matches: the losses almost never took a tower (1 of 41). Pros put a Giant at the back to open (80%)
    # but at the bridge later (51%), in front of the troops left from a defence
    left = [Unit("Knight", 4, 24, True, False, False), Unit("Musketeer", 3, 26, True, False, False)]
    s = State("battle", hand=["Knight", "Giant", "Arrows", "Musketeer"], elixir=5.0, units=left)
    brain = RuleBrain(CARDS)
    brain.lane = 1
    p = brain.decide(s, 10.0)
    assert p == Play(1, (RuleBrain.LANES[0], RuleBrain.BRIDGE)), p  # their lane, 5 elixir is enough
    q = brain.decide(battle(["Knight", "Minions", "Arrows", "Musketeer"], 4.0), 13.0)
    assert q == Play(0, (RuleBrain.LANES[0], RuleBrain.BRIDGE + 3)), q  # support right behind it
    theirs = [Unit("Knight", 4, 24, False, False, False), Unit("Archers", 14, 12, True, False, False)]
    r = RuleBrain(CARDS).decide(State("battle", hand=["Knight", "Giant", "Arrows", "Musketeer"], elixir=5.0,
                                      units=theirs), 10.0)
    assert r is None, r  # only their troop on our half, ours across the river: no counter-push, 5 < 8 elixir


def test_rule_brain_spends_before_elixir_overflows():
    brain = RuleBrain(CARDS)
    p = brain.decide(battle(["Musketeer", "Knight", "Fireball", "Arrows"], 9.5), 0.0)
    assert p is not None and p.slot == 1 and p.tile[1] == RuleBrain.BRIDGE, p  # cheapest troop to the bridge
    q = brain.decide(battle([None, "Fireball", None, "Arrows"], 9.5), 1.0)
    assert q is not None and q.slot == 1 and q.tile[1] == RuleBrain.ENEMY_TOWER_ROW, q  # only spells: a tower


def test_rule_brain_plays_only_known_affordable_cards_on_legal_tiles():
    rng, brain = np.random.default_rng(0), RuleBrain(CARDS)
    for t in range(500):
        hand = [None if rng.random() < 0.2 else str(rng.choice(STARTER + ["Not A Card"])) for _ in range(4)]
        threats = [(int(rng.integers(0, 19)), int(rng.integers(14, 32)), int(rng.integers(1, 8)), bool(rng.random() < 0.3))
                   for _ in range(rng.integers(0, 3))]
        s = battle(hand, float(rng.uniform(0, 10)), threats)
        if p := brain.decide(s, float(t)):
            card = hand[p.slot]
            assert card is not None and base(card) in CARDS, (hand, p)
            cost, kind = CARDS[base(card)]
            assert cost <= s.elixir and legal(kind, p.tile), (hand, s.elixir, p)



def test_log_bait_infernos_a_tank_and_logs_a_swarm():
    hand = ["Knight", "Inferno Tower", "The Log", "Princess"]
    p = LogBaitBrain(CARDS).decide(battle(hand, 6.0, [(4, 22, 1, True)]), 0.0)
    assert p == Play(1, (7, 22)), p  # Inferno Tower in the middle, on the tank's side
    q = LogBaitBrain(CARDS).decide(battle(hand, 6.0, [(14, 22, 1, True)]), 0.0)
    assert q == Play(1, (10, 22)), q
    assert LogBaitBrain(CARDS).decide(battle(hand, 4.0, [(4, 22, 1, True)]), 0.0) is None  # save up for the Inferno
    r = LogBaitBrain(CARDS).decide(battle(hand, 6.0, [(13, 20, 4, False)]), 0.0)
    assert r == Play(2, (13, 20)), r  # a swarm: The Log through it


def test_watch_overlay_draws_units_and_threats():
    class Grid:
        def tile_norm(self, tile):
            return (tile[0] + 0.5) / COLS, (tile[1] + 0.5) / ROWS

        def card_norm(self, slot):
            return 0.5, 0.9

    state = State("battle", hand=["Knight"], elixir=5.0, units=[Unit("Knight", 4, 25, True, False, False),
                                                                Unit("Minions", 13, 20, False, True, False)],
                  threats=[Threat(13, 20, 1, False, True)])
    img = Overlay(Grid()).draw(synth_frame(), state, None)
    ours = (img[..., 0] == 255) & (img[..., 1] == 120) & (img[..., 2] == 0)
    theirs = (img[..., 0] == 0) & (img[..., 1] == 140) & (img[..., 2] == 255)
    ky, kx = round((25 + 0.5) / ROWS * 960), round((4 + 0.5) / COLS * 540)
    assert ours[ky - 6:ky + 6, kx - 6:kx + 6].any() and not ours[:ky - 40].any()  # our Knight's dot, only there
    my, mx = round((20 + 0.5) / ROWS * 960), round((13 + 0.5) / COLS * 540)
    assert theirs[my - 24:my + 24, mx - 24:mx + 24].sum() > 60, "the Minions dot and the threat ring"


def test_watch_shows_their_elixir_on_a_line_of_its_own_as_an_estimate():
    hand = ["Mini P.E.K.K.A (Evo)", "Barbarian Barrel", "Goblin Gang", "Inferno Tower"]  # the longest names
    state = State("battle", hand=hand, next_card="Ice Spirit", elixir=7.0, their_elixir=6.25)
    lines = Overlay(None).lines(state)
    assert lines[-1] == "theirs ~6.25" and all(len(line) <= 80 for line in lines), lines  # counted, not a bound


def test_log_bait_never_logs_an_air_swarm():
    hand = ["Knight", "Inferno Tower", "The Log", "Princess"]
    p = LogBaitBrain(CARDS).decide(battle(hand, 6.0, [Threat(13, 20, 4, False, air=True)]), 0.0)
    assert p == Play(3, (14, 27)), p  # Minions: the Princess (behind the tower), never a Log they fly over nor a Knight


def test_units_become_threats_with_air_and_tanks_known():
    us = [Unit("Minions", 4, 20, False, True, False), Unit("Minions", 5, 21, False, True, False),
          Unit("Giant", 13, 18, False, False, True), Unit("Knight", 13, 19, False, False, False),
          Unit("Knight", 4, 25, True, False, False), Unit("Musketeer", 4, 8, False, False, False)]  # ours; theirs, far
    assert unit_threats(us) == [Threat(4, 20, 2, False, True), Threat(13, 18, 2, True, False)], unit_threats(us)


def test_badge_threats_learn_air_and_tanks_from_the_detector():
    badges = [Threat(13, 20, 3, False), Threat(4, 22, 1, False), Threat(9, 25, 1, False)]
    us = [Unit("Minions", 13, 20, False, True, False), Unit("Minions", 14, 21, False, True, False),
          Unit("Giant", 4, 21, False, False, True), Unit("Knight", 9, 25, True, False, False)]  # ours: not a clue
    assert enrich(badges, us) == [Threat(13, 20, 3, False, True), Threat(4, 22, 1, True, False),
                                  Threat(9, 25, 1, False, False)], enrich(badges, us)
    assert enrich(badges, []) == badges  # nothing detected: the badges as they are


def test_detector_classes_map_to_card_names():
    cards = load_cards()
    classes = ("hog-rider", "mini-pekka", "skeleton", "knight-evolution", "x-bow", "lava-pup", "dirt")
    got = [card_name(c, cards) for c in classes]
    assert got == ["Hog Rider", "Mini P.E.K.K.A", "Skeletons", "Knight", "X-Bow", "Lava Hound", "dirt"], got


def test_unit_eyes_put_a_troop_at_its_feet_and_ask_the_side_model():
    import supervision as sv

    class Det:
        model, names, shape = object(), {0: "hog-rider", 1: "text", 2: "clock"}, None

        def detect(self, f):
            Det.shape = f.shape
            return sv.Detections(xyxy=np.array([[264, 500, 304, 600], [10, 10, 50, 30], [270, 180, 300, 210]], float),
                                 class_id=np.array([0, 1, 2]), confidence=np.array([0.9, 0.9, 0.9]))

    class Sides:
        def classify(self, crops):
            return [("theirs", 0.9)] * len(crops)

    from recording.test_bluestacks_units import frame_rect
    eyes, arena = UnitEyes(Det(), Sides(), load_cards()), ArenaCalibration(CFG["arena"])
    (x0, y0, x1, y1), (w, h) = DATASET_VIEW, DATASET_SIZE
    frame = synth_frame()
    fx1, fy1, fx2, fy2 = frame_rect((285 / w, 195 / h, 30 / w, 30 / h), arena, frame.shape[1], frame.shape[0])
    frame[fy1:fy2, fx1:fx2] = (0, 0, 255)  # their deploy clock: red
    [u] = eyes.units(frame, arena)  # "text" is HUD, the clock is not a unit
    assert Det.shape[:2] == DATASET_SIZE[::-1], Det.shape  # detected on the view the dataset shows, at its size
    ax, ay = x0 + 284 / w * (x1 - x0), y0 + 600 / h * (y1 - y0)  # its feet, back in arena coordinates
    assert u == Unit("Hog Rider", int(ax * COLS), int(ay * ROWS), False, False, False), u
    cx, cy = x0 + 285 / w * (x1 - x0), y0 + 195 / h * (y1 - y0)  # the deploy clock, by its centre
    assert eyes.clocks == [(int(cx * COLS), int(cy * ROWS), True)], eyes.clocks  # theirs: red, for the count
    frame[fy1:fy2, fx1:fx2] = (255, 0, 0)  # ours: blue
    eyes.units(frame, arena)
    assert eyes.clocks[0][2] is False
    state = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {}, units=eyes).read(frame)
    assert state.screen == "battle" and state.clocks == eyes.clocks, state
    assert state.named and not Eyes(CFG, FakeDetector(["Knight"]), {}).read(frame).named  # the detector looked, or not


def test_log_bait_sends_the_goblin_barrel_behind_a_knight():
    brain = LogBaitBrain(CARDS)
    p = brain.decide(battle(["Knight", "Goblin Barrel", "Princess", "The Log"], 8.0), 0.0)
    assert p == Play(0, (3, 18)), p  # Knight to the bridge first: it draws the tower's fire
    q = brain.decide(battle(["Ice Spirit", "Goblin Barrel", "Princess", "The Log"], 5.0), 2.0)
    assert q == Play(1, (3, 5)), q  # then the Goblin Barrel on that lane's princess tower
    r = LogBaitBrain(CARDS).decide(battle(["Rocket", "The Log", "Inferno Tower", "Ice Spirit"], 8.0), 0.0)
    assert r == Play(0, (3, 5)), r  # Rocket the tower once there's elixir to spare: never let it clog the hand


def test_log_bait_never_sits_on_the_goblin_barrel():
    p = LogBaitBrain(CARDS).decide(battle(["Goblin Barrel", "The Log", "Inferno Tower", "Rocket"], 4.0), 0.0)
    assert p == Play(0, (3, 5)), p  # no Knight or Gang to send first: throw it anyway
    brain = LogBaitBrain(CARDS)
    brain.decide(battle(["Knight", "The Log", "Inferno Tower", "Princess"], 5.0, [(4, 22, 1, False)]), 0.0)  # defends
    q = brain.decide(battle(["Goblin Barrel", "The Log", "Inferno Tower", "Princess"], 8.0, [(4, 22, 1, False)]), 1.0)
    assert q == Play(0, (14, 5)), q  # still under attack, defender just placed, elixir piling up: counter on the other lane


def test_log_bait_plays_only_known_affordable_cards_on_legal_tiles():
    deck = LogBaitBrain.DECK
    assert [c for c in deck if c not in CARDS] == []
    rng, brain = np.random.default_rng(1), LogBaitBrain(CARDS)
    for t in range(500):
        hand = [None if rng.random() < 0.2 else str(rng.choice(deck)) for _ in range(4)]
        threats = [(int(rng.integers(0, 19)), int(rng.integers(14, 32)), int(rng.integers(1, 8)), bool(rng.random() < 0.3))
                   for _ in range(rng.integers(0, 3))]
        s = battle(hand, float(rng.uniform(0, 10)), threats)
        if p := brain.decide(s, float(t)):
            cost, kind = CARDS[base(hand[p.slot])]
            assert cost <= s.elixir and legal(kind, p.tile), (hand, s.elixir, p)



def test_scorecard_times_each_push_until_our_answer():
    from bot.scorecard import answer_times, pushes
    seen = [(10.0, {0}), (10.5, {0, 1}), (12.0, {1}), (20.0, {1}), (20.5, {1}), (30.0, {0})]  # (s, lanes with some)
    lane_pushes = [(10.0, 10.5, 0), (10.5, 12.0, 1), (20.0, 20.5, 1), (30.0, 30.0, 0)]
    assert pushes(seen) == lane_pushes  # lane by lane; 3 s without one there: a new push
    plays = [(3.0, 3, 20, "Knight"), (5.0, 4, 26, "Archers"), (11.0, 14, 5, "Knight"), (11.5, 14, 20, "Arrows"),
             (11.8, 14, 20, "Giant"), (12.3, 14, 22, "Knight"), (26.0, 3, 25, "Knight")]
    # 7 s before the first (too early), 5 s before it (sent already: 0 s); on their half, a spell, a Giant (it walks
    # past the push), then the second's answer; none for the third; the fourth's sent 4 s before it
    assert answer_times(lane_pushes, plays, CARDS) == [0.0, 1.8, None, 0.0]


def test_scorecard_scores_a_brain_over_its_matches():
    from bot.scorecard import score
    rows = [{"result": "win"}, {"result": "loss"}]
    recs = [{"lost": 50.0, "took": None, "spells": [["Arrows", 2, 1], ["Fireball", 1, 0]], "full": 0.2, "plays": 10,
             "plays_full": 1, "answers": [1.0, None], "hp60": 1750, "margin": -1.0},
            {"lost": None, "took": 90.0, "spells": [], "full": 0.4, "plays": 10, "plays_full": 3, "answers": [2.0, 3.0],
             "hp60": 250, "margin": 0.5}]
    sc = score(rows, recs)
    assert sc["result"] == "1-1 (50%)" and (sc["n"], sc["lost"], sc["lost_s"], sc["lost_60"]) == (2, 1, 50.0, 1)
    assert (sc["took"], sc["took_s"], sc["spells"]) == (1, 90.0, 1.0)
    assert (sc["under"], sc["kills"], sc["none"]) == (1.5, 0.5, 0.5)
    assert abs(sc["full"] - 0.3) < 1e-9 and sc["at_full"] == 0.2 and (sc["answer"], sc["unanswered"]) == (2.0, 0.25)
    assert sc["hp60"] == 1000.0 and sc["margin"] == -0.25  # the median HP lost in the first minute; mean margin



def test_scorecard_margin_is_their_princess_towers_lost_less_ours():
    from bot.scorecard import margin
    first = {"enemy_left": 2000, "enemy_right": 2000, "friendly_left": 1750, "friendly_right": 1750}
    last = {"enemy_left": 1000, "enemy_right": 2000, "friendly_left": 875, "friendly_right": 1750}
    assert margin(first, last, {}) == 0.0  # half a tower each
    assert margin(first, last, {"enemy_right": 90.0}) == 1.0  # theirs down: all of it, whatever was read last
    assert margin({}, {}, {"friendly_left": 40.0}) == -1.0  # nothing read: only what fell counts


def test_scorecard_compares_two_brains_match_by_match():
    from bot.scorecard import compare
    a = [{"result": "win", "margin": 1.0, "hp60": 0}] * 6 + [{"result": "loss", "margin": -0.5, "hp60": 500}] * 4
    b = [{"result": "win", "margin": 0.5, "hp60": 400}] * 4 + [{"result": "loss", "margin": -1.0, "hp60": 900}] * 6
    p = compare(a, b)  # one-sided p-values that a beats b
    assert set(p) == {"wins", "margin", "hp60"} and all(0 <= v <= 1 for v in p.values()), p
    assert p["margin"] < p["wins"] < 0.5 and p["hp60"] < 0.01, p  # margins split them sooner than wins
    assert compare(b, a)["margin"] > 0.5

def test_scorecard_reads_a_recorded_battle():
    from bot.scorecard import read_clip
    eyes = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {})
    with tempfile.TemporaryDirectory() as d:
        mp4 = Path(d) / "bot.mp4"
        write_video(mp4, [synth_frame(elixir=10.0 if i < 10 else 5.0) for i in range(20)])
        notes = [{"frame": 2, "card": "Arrows", "tile": [9, 20], "elixir": 10.0},  # lands 1.3 s later: frame 15
                 {"frame": 12, "card": "Knight", "tile": [3, 18], "elixir": 5.0}]
        rec = read_clip(mp4, notes, eyes)
    assert rec["seconds"] == 2.0 and rec["full"] == 0.5 and (rec["plays"], rec["plays_full"]) == (2, 1), rec
    assert rec["spells"] == [("Arrows", 0, 0)] and rec["answers"] == [] and rec["lost"] is rec["took"] is None, rec
    assert rec["hp60"] == 0 and rec["margin"] == 0.0, rec  # no HP read, no tower down: nothing lost

class FakeShell:
    def __init__(self):
        self.cmds = []

    def run(self, cmd):
        self.cmds.append(cmd)


def test_hands_tap_the_card_then_the_tile():
    shell = FakeShell()
    hands = Hands(shell, CFG, (1440, 2560))
    x1, y1, x2, y2 = CFG["ui"]["friendly"]["hand"][2]
    assert hands.card_point(2) == (round((x1 + x2) / 2 * 1440), round((y1 + y2) / 2 * 2560))
    left, top, right, bottom = CFG["arena"]["box"]
    assert hands.tile_point((0, 0)) == (round((left + (right - left) * 0.5 / 18) * 1440),
                                        round((top + (bottom - top) * 0.5 / 32) * 2560))
    hands.play(Play(2, (0, 0)))
    assert shell.cmds == [f"input tap {x} {y}" for x, y in (hands.card_point(2), hands.tile_point((0, 0)))]
    hands.press((0.5, 0.9))
    assert shell.cmds[-1] == "input tap 720 2304"


def test_parse_screen_size():
    assert parse_size("Physical size: 1440x2560\n") == (1440, 2560)
    assert parse_size("Physical size: 1440x2560\nOverride size: 1080x1920\n") == (1080, 1920)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Script:
    """Screen and eyes in one: every grab gives a small frame, every read the next scripted state."""

    def __init__(self, states):
        self.states, self.i = states, 0

    def grab(self):
        return np.full((8, 8, 3), 100, np.uint8)

    def read(self, frame, t=None):
        s = self.states[min(self.i, len(self.states) - 1)]
        self.i += 1
        return s


class FakeHands:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def play(self, p):
        if self.fail:
            raise ConnectionError("adb shell ended")
        self.calls.append(("play", p))

    def press(self, point):
        self.calls.append(("press", point))


class AlwaysPlay:
    def decide(self, state, t):
        return Play(0, (3, 27))


MENU = State("menu", button=(0.5, 0.78), name="battle")
OK = State("button", button=(0.5, 0.9), name="ok_result")
ROAD = State("button", button=(0.5, 0.96), name="ok_road")
FIGHT = State("battle", hand=["Knight"] * 4, elixir=9.0)
UNKNOWN = State("other")


def drive(states, dt=0.1, hands=None, brain=None, **kw):
    """Step a loop through `states`, dt seconds apart -> (hands, messages, still running)."""
    clock, hands, said, script = Clock(), hands or FakeHands(), [], Script(states)
    loop = Loop(script, script, brain or AlwaysPlay(), hands, clock=clock, say=said.append, **kw)
    running = True
    for _ in states:
        if not (running := loop.step()):
            break
        clock.t += dt
    return hands, said, running


def test_the_loop_counts_their_deploys_from_the_clocks_and_tells_the_brain():
    seen = []

    class Brain:
        def decide(self, state, t):
            seen.append(state.their_elixir)
            return Play(0, (3, 27)) if len(seen) == 2 else None  # one play of ours at the start (its 2nd look: the hand confirmed)

    mine = State("battle", hand=["Knight"] * 4, elixir=9.0, clocks=[(4, 27)])  # our own clock, a tile off the tap
    theirs = State("battle", hand=["Knight"] * 4, elixir=9.0, clocks=[(9, 8)])
    clock, script = Clock(), Script([FIGHT, FIGHT, mine, mine, theirs, theirs, FIGHT])
    loop = Loop(script, script, Brain(), FakeHands(), clock=clock, say=lambda m: None)
    for _ in range(7):
        loop.step()
        clock.t += 1.0
    assert len(loop.their.count.plays) == 1, loop.their.count.plays  # theirs once (two frames), ours not at all
    assert seen[0] == 5.0 and seen[4] > 5.0 and seen[5] < seen[4] - 2 and seen[6] > seen[5], seen  # 5, regenerating, theirs
    # (taken on their clock's second frame: a clock's side is sure once it has shown 0.35 s)



def test_the_loop_names_their_deploys_and_tells_the_brain():
    seen = []

    class Brain:
        def decide(self, state, t):
            seen.append(dict(state.their_cards))

    hog = State("battle", hand=["Knight"] * 4, elixir=9.0, clocks=[(9, 8, True)],
                units=[Unit("Hog Rider", 9, 8, False, False, False)])
    walked = State("battle", hand=["Knight"] * 4, elixir=9.0)
    clock, script = Clock(), Script([FIGHT, hog, hog, hog, walked, walked, walked, walked])
    loop = Loop(script, script, Brain(), FakeHands(), clock=clock, say=lambda m: None)
    for _ in range(8):
        loop.step()
        clock.t += 0.5
    assert seen[0] == {} and seen[-2] == {} and seen[-1] == {"Hog Rider": 1}, seen  # named 1.5 s after its clock


def test_the_loop_tells_the_brain_when_each_of_our_cards_last_went():
    seen = []

    class Brain:
        def decide(self, state, t):
            seen.append(dict(state.our_cards))
            return Play(0, (3, 27))

    clock, script = Clock(), Script([FIGHT, FIGHT, FIGHT])
    loop = Loop(script, script, Brain(), FakeHands(), clock=clock, say=lambda m: None)
    for _ in range(3):
        loop.step()
        clock.t += 1.0
    assert seen == [{}, {}, {"Knight": 1.0}], seen  # the first look's hand unconfirmed: nothing played on it

def test_the_loop_tells_the_eyes_and_the_brain_when_a_battle_starts():
    class Eyes_(Script):
        started = []

        def new_battle(self):
            self.started.append("eyes")

    class Brain(AlwaysPlay):
        def new_battle(self, t):
            Eyes_.started.append(("brain", t))

    clock, script = Clock(), Eyes_([MENU, FIGHT, FIGHT, FIGHT])
    loop = Loop(script, script, Brain(), FakeHands(), clock=clock, say=lambda m: None)
    for _ in range(4):
        loop.step()
        clock.t += 0.5
    assert Eyes_.started == ["eyes", ("brain", 0.5)], Eyes_.started  # once, when the battle began


def test_a_card_read_once_in_a_slot_is_not_played_till_a_second_look_agrees():
    """bot.bughunt, 20261008_020707 at 179.8 s: one frame read the slot holding the Giant as Archers (the next card
    sliding in over it); the bot tapped it "for Archers" and our Giant went to the middle of our half."""
    misread = State("battle", hand=["Archers", "Knight", "Knight", "Knight"], elixir=9.0)
    fight = State("battle", hand=["Giant", "Knight", "Knight", "Knight"], elixir=9.0)
    seen = []

    class Seen:
        def decide(self, state, t):
            seen.append(state.hand[0])
    drive([fight] * 2 + [misread] * 2 + [fight] * 2, brain=Seen())
    assert seen == [None, "Giant", None, "Archers", None, "Giant"], seen


def test_loop_plays_with_a_cooldown():
    hands, _, _ = drive([FIGHT] * 20)  # 2 s of battle
    assert [c[0] for c in hands.calls] == ["play", "play"], hands.calls


def test_the_recorder_notes_each_play_with_its_frame():
    with tempfile.TemporaryDirectory() as d:
        rec = Recorder(Path(d))
        drive([FIGHT] * 20, recorder=rec)  # 2 s of battle, a play every second
        rec.close()
        notes = [json.loads(line) for line in rec.last.with_suffix(".jsonl").read_text().splitlines()]
    assert len(notes) == 2 and all(n["card"] == "Knight" and n["tile"] == [3, 27] and n["slot"] == 0 and
                                   n["frame"] == round(n["t"] * 10) for n in notes), notes  # the frame it was seen on
    assert all(n["hp"] == {} and n["left"] is None and n["ot"] is False for n in notes)  # no HP, no clock read: synthetic
    assert all(n["their"] == [] for n in notes)  # none of their cards named yet


def test_watch_mode_never_taps():
    hands, said, _ = drive([MENU] * 110 + [FIGHT] * 20 + [UNKNOWN] * 40 + [OK] * 30, watch=True)
    assert hands.calls == [] and any("would press" in m for m in said) and any("would play" in m for m in said)


def test_battle_survives_a_panel_flicker():
    _, said, _ = drive([FIGHT] * 10 + [UNKNOWN] * 20 + [FIGHT] * 10)  # 2 s without the panel < BATTLE_GAP
    assert sum("battle started" in m for m in said) == 1 and not any("battle over" in m for m in said), said


def test_eyes_reads_who_won_from_where_winner_is():
    f = np.full((960, 540, 3), 60, np.uint8)
    th, tw = WINNER.shape
    ours, theirs = f.copy(), f.copy()
    ours[371:371 + th, 198:198 + tw] = WINNER[..., None]  # over our banner (bluestacks_rec1, a win)
    theirs[100:100 + th, 198:198 + tw] = WINNER[..., None]  # over the opponent's, at the top
    assert (read_winner(ours), read_winner(theirs), read_winner(f)) == ("win", "loss", None)


def test_each_result_is_saved_with_the_win_rate():
    won, lost = (State("button", button=(0.5, 0.9), name="ok_result", winner=w) for w in ("win", "loss"))
    match = [FIGHT] * 400 + [UNKNOWN] * 40
    with tempfile.TemporaryDirectory() as d:
        results = Path(d) / "results.csv"
        states = [MENU] * 110 + match + [won] * 30 + [MENU] * 110 + match + [lost] * 30 + [MENU] * 110 + match +             [OK] * 30 + [MENU] * 110
        _, said, _ = drive(states, matches=3, results=results)
        assert [r["result"] for r in read_results(results)] == ["win", "loss", "unknown"], said
        assert "result: loss; this run 1-1 (50%), giant all time 1-1 (50%)" in said, said
        assert len(list((Path(d) / "results").glob("*.jpg"))) == 3  # result screens, to check by eye
        _, said, _ = drive([MENU] * 110 + match + [won] * 30 + [MENU] * 110, matches=1, results=results)
        assert "result: win; this run 1-0 (100%), giant all time 2-1 (67%)" in said, said  # all time spans runs


def test_each_result_keeps_that_battles_opponent_level():
    won = State("button", button=(0.5, 0.9), name="ok_result", winner="win")
    seen = dataclasses.replace(FIGHT, their_level=7)
    with tempfile.TemporaryDirectory() as d:
        results = Path(d) / "results.csv"
        states = ([MENU] * 110 + [seen] * 400 + [UNKNOWN] * 40 + [won] * 30 + [MENU] * 110 + [FIGHT] * 400 +
                  [UNKNOWN] * 40 + [won] * 30 + [MENU] * 110)
        import bot.brain as b
        kept = dict(b.SPELL_KILLS), dict(b.THEIR_LEVEL)  # the loop sets their level for our spells: put back after
        try:
            drive(states, matches=2, results=results)
        finally:
            b.SPELL_KILLS.update(kept[0])
            b.THEIR_LEVEL.clear()
            b.THEIR_LEVEL.update(kept[1])
        assert [r["their_level"] for r in read_results(results)] == ["7", ""]  # the second's never read: not the first's


def test_a_situations_expectations_judge_the_brains_plays():
    from bot.situations import holds
    cards = load_cards()
    plays = [{"card": "Giant", "tile": [3, 20]}, {"card": "Arrows", "tile": [4, 22]},
             {"card": "Knight (Evo)", "tile": [14, 22]}, {"card": "Fireball", "tile": list(Finisher.TOWERS["enemy_left"])}]
    assert holds("play", plays, cards) and not holds("play", [], cards)
    assert holds("card:Knight", plays, cards) and not holds("card:Minions", plays, cards)
    assert holds("no-card:Minions", plays, cards) and not holds("no-card:Arrows", plays, cards)
    assert holds("lane:right", plays, cards)  # the Knight
    assert not holds("lane:left", plays, cards)  # only the Giant and a spell went there
    assert holds("tower", plays, cards) and not holds("tower", plays[:3], cards)
    assert holds("row:Knight>=22", plays, cards) and not holds("row:Knight>=23", plays, cards)
    assert holds("row:Minions>=30", plays, cards)  # none played
    assert not holds("lane:right*2", plays, cards) and holds("lane:right*2", plays + plays[2:3], cards)
    timed = [dict(p, t=float(10 * i)) for i, p in enumerate(plays)]  # at 0, 10, 20, 30 s
    assert holds("tower@25-35", timed, cards) and not holds("tower@0-25", timed, cards)


def test_a_situation_replay_takes_a_played_card_out_of_the_hand_for_its_cycle():
    from bot.situations import CYCLE, Spy

    class Always:
        def decide(self, state, t):
            return Play(0, (3, 20))
    spy = Spy(Always(), lambda: 0.0)
    knight = State("battle", hand=["Knight", "Arrows", "Giant", "Minions"], elixir=9.0)
    gone = State("battle", hand=["Archers", "Arrows", "Giant", "Minions"], elixir=9.0)
    assert spy.decide(knight, 0.0) and spy.decide(knight, 1.0) is None  # the recording still shows it: played already
    assert spy.decide(gone, 2.0)  # another card goes
    assert spy.decide(knight, CYCLE) and len(spy.plays) == 3  # back from its cycle
    now = [5.0]
    spent = Spy(Always(), lambda: now[0], real=[[4.0, "Knight"], [4.8, "Arrows"], [9.0, "Giant"]], cards=load_cards())
    assert spent.elixir(2.0) == 5.0  # the recorded Knight (3) given back; its Arrows not off the bar yet, nor the Giant
    spent.decide(gone, 5.0)  # this brain's Archers (3)
    assert spent.elixir(2.0) == 2.0 and spent.elixir(9.5) == 9.5  # ...taken off; never past 10


def test_play_again_between_matches_and_ok_after_the_last():
    result = State("button", button=(0.6, 0.9), name="ok_result", winner="win", again=(0.35, 0.9))
    match = [FIGHT] * 400 + [UNKNOWN] * 40
    hands, said, running = drive([MENU] * 110 + match + [result] * 20 + [UNKNOWN] * 100 + match + [result] * 20 +
                                 [MENU] * 110, matches=2)
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert presses == [MENU.button, result.again, result.button], presses  # Battle, Play Again, then OK
    assert not any("unknown screen" in m for m in said), said  # matchmaking after Play Again gets its 60 s
    assert not running and "all matches played" in said[-1], said


def test_a_known_screen_that_flickers_still_gets_its_tap():
    flicker = ([MENU] * 6 + [UNKNOWN]) * 30  # 21 s of menu, unreadable one frame in 7 (an animation)
    hands, said, _ = drive(flicker + [FIGHT] * 20, matches=1)
    assert ("press", MENU.button) in hands.calls, said


def test_known_screens_that_never_settle_ask_for_help_once():
    with tempfile.TemporaryDirectory() as d:
        hands, said, _ = drive([OK, ROAD] * 400, unknown_dir=Path(d))  # 80 s, the button name changing every frame
        assert sum("without tapping" in m for m in said) == 1 and hands.calls == [], said
        assert len(list(Path(d).glob("*.png"))) == 1


def test_the_eyes_read_their_king_level_off_its_badge():
    """Their level sets what our level-3 spells kill (their king's level on its badge: 2 to 7 in our matches)."""
    from bot.eyes import LEVEL_DIGIT, read_level
    f = synth_frame()
    assert read_level(f) is None  # no badge: unknown, never a guess
    for level in (2, 4, 5, 6, 7, 8, 9):
        digit = cv2.imread(str(Path("bot/templates/levels") / f"{level}.png"), 0)
        g = f.copy()
        g[LEVEL_DIGIT][digit > 0] = (20, 20, 20)  # the digit's dark outline on the yellow badge
        g[LEVEL_DIGIT][digit == 0] = (40, 200, 230)
        assert read_level(g) == level, (level, read_level(g))
    # A real level-9 badge (2026-10-10, 04:06: read as 5 and some as 8 before its template, our spells' kill lists set
    # for level 5). Only the top of the frame is kept.
    real = np.zeros((960, 540, 3), np.uint8)
    real[:80] = cv2.imread("tests/level9.png")
    assert read_level(real) == 9


def test_what_our_spells_kill_follows_their_level():
    """Our Fireball and Arrows are level 3 on the server (75 and 3 x 14 on a tower, as measured). Level-3 Arrows (190)
    leave level-7 Archers (229 HP) standing, as the measured kill list said, but kill level-5 ones (190)."""
    from bot.brain import kills
    assert "Archers" not in kills("Arrows", 3, 7) and "Archers" in kills("Arrows", 3, 5)
    assert {"Goblins", "Minions", "Skeletons"} <= kills("Arrows", 3, 7)
    assert "Archers" in kills("Fireball", 3, 7) and "Musketeer" not in kills("Fireball", 3, 7)


def test_their_level_sets_the_kill_lists_and_names_the_table_lacks_keep_theirs():
    import bot.brain as brain
    saved = {k: frozenset(v) for k, v in brain.SPELL_KILLS.items()}
    try:
        brain.set_their_level(5)
        assert "Archers" in brain.SPELL_KILLS["Arrows"] and "Rascal Girls" in brain.SPELL_KILLS["Arrows"]
        brain.set_their_level(7)  # the next opponent
        assert "Archers" not in brain.SPELL_KILLS["Arrows"] and "Goblins" in brain.SPELL_KILLS["Arrows"]
    finally:
        brain.SPELL_KILLS.clear()
        brain.SPELL_KILLS.update(saved)


def test_every_card_has_its_numbers_at_every_level():
    """bot/card_levels.json (recording.card_levels): the official numbers, per level."""
    from bot.brain import card_level, kills_at
    assert card_level("Archers", 11)["hp"] == 304 and card_level("Barbarians", 11)["hp"] == 716
    assert card_level("Fireball", 3)["tower_damage"] == 75  # as measured on the server: our Fireball is level 3
    assert card_level("Fireball", 11)["tower_damage"] == 159 and card_level("Arrows", 11)["damage"] == 366
    assert card_level("Nothing", 11) == {} and card_level("Archers", 99) == {"units": 2}
    arrows = kills_at("Arrows", 11)  # at equal levels: a troop with no more HP than the spell's damage
    assert {"Archers", "Bomber", "Wall Breakers", "Goblins"} <= arrows and "Barbarians" not in arrows
    assert "Barbarians" not in kills_at("Fireball", 11) and "Musketeer" not in kills_at("Fireball", 11)


def test_friendly_levels_make_our_spells_stronger_for_the_finisher_and_the_kill_lists():
    """Friendlies put every card and tower at level 11 (the user, 2026-10-03): our level-5 numbers undersold our
    spells there. Deck Shop's level-11 tables: Fireball 688 (159 on a tower), Arrows 366 (93); Archers, Bombers,
    Firecrackers 304 HP, Wall Breakers 330, Barbarians 716 (they outlive the Fireball: still crippled, not killed)."""
    import bot.brain as brain
    saved = dict(brain.Finisher.TOWER_DAMAGE), {k: set(v) for k, v in brain.SPELL_KILLS.items()}
    try:
        brain.friendly_levels()
        assert brain.Finisher.TOWER_DAMAGE == {"Fireball": 159, "Arrows": 93}, brain.Finisher.TOWER_DAMAGE
        assert {"Archers", "Bomber", "Firecracker", "Wall Breakers"} <= brain.SPELL_KILLS["Arrows"]
        assert "Barbarians" not in brain.SPELL_KILLS["Fireball"]
        s = battle(["Knight", "Fireball", "Arrows", "Giant"], 6.0, [])
        s.tower_hp = {"enemy_left": 150}  # a Fireball takes it now, as one level-5 one never would (75)
        assert Finisher(RuleBrain(CARDS), CARDS).decide(s, 0.0) == Play(1, (3, 5))
    finally:
        brain.Finisher.TOWER_DAMAGE = saved[0]
        brain.SPELL_KILLS.clear()
        brain.SPELL_KILLS.update({k: frozenset(v) for k, v in saved[1].items()})


def test_friendly_mode_never_taps_battle_nor_unknown_screens_and_plays_what_starts():
    """A friendly against the user: they invite, the bot never starts a battle of its own (Battle on the menu would
    queue a server match) nor taps through their invite screens; it plays the battle that starts and stops after."""
    states = [MENU] * 150 + [UNKNOWN] * 300 + [FIGHT] * 400 + [OK] * 60 + [MENU] * 120
    hands, said, running = drive(states, matches=1, friendly=True)
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert MENU.button not in presses and OK.button in presses, presses  # no Battle; the result's OK
    assert any(c[0] == "play" for c in hands.calls) and not running and "all matches played" in said[-1], said
    assert presses == [OK.button], presses  # 30 s on the invite screens: no taps


def test_only_one_bot_plays_at_a_time():
    """2026-10-05 18:02-18:35: a second run started while one played, two bots tapping the same game (20 results
    thrown out). The loop holds a lock; a second one refuses to start."""
    from bot.loop import one_bot
    lock = Path(tempfile.mkdtemp()) / "bot.lock"
    first = one_bot(lock)
    assert first is not None
    assert one_bot(lock) is None  # taken
    first.close()
    again = one_bot(lock)
    assert again is not None  # free once the first is done
    again.close()


def test_the_pass_royale_claims_only_free_rewards():
    """The user, 2026-10-07: collect the Pass Royale's free tier, never anything paid. A Claim is looked for in the
    free column only (the paid column has the green Upgrade!, a purchase); the screen is told by its header."""
    from bot.pass_royale import claim_point, on_pass
    f = cv2.imread("tests/pass_royale.jpg")
    assert on_pass(f) and not on_pass(synth_frame())
    assert on_pass(cv2.imread("tests/pass_royale_scrolled.jpg"))  # scrolled, its header half off the top (it once
    # tapped the paid column's middle 25 times, taking that for a reward opening)
    from bot.pass_royale import REVEAL
    assert REVEAL[1] > 0.9  # reward openings are tapped through at the bottom (the Pass screen's OK), never mid-screen
    x, y = claim_point(f)
    assert x < 0.36 and abs(x - 0.16) < 0.03 and abs(y - 0.72) < 0.02, (x, y)  # tier 35's free Claim
    g = f.copy()
    g[:, :int(0.36 * g.shape[1])] = (180, 90, 20)  # no Claim in the free column
    assert claim_point(g) is None  # the Upgrade! button (paid column) is never taken for one
    x, y = claim_point(cv2.imread("tests/pass_royale_claim_all.jpg"))  # the user: "Claim Rewards" too
    assert x < 0.42 and abs(x - 0.31) < 0.04 and abs(y - 0.355) < 0.03, (x, y)


def test_our_levels_are_read_off_the_battle_deck():
    """The user, 2026-10-04: "take a look at the deck every time we land on the main screen". The Cards tab's Battle
    Deck (tests/deck_tab.jpg, the live window's 831 x 1478) names each card's level under its art."""
    from bot.deck import read_levels
    names = ["Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"]
    seen = []

    def classify(crops):
        seen.append(len(crops))
        return [(n, 1.0) for n in names]
    levels = read_levels(cv2.imread("tests/deck_tab.jpg"), classify)
    assert seen == [8], seen  # the 8 cards' art
    assert levels == {"Knight": 6, "Archers": 8, "Minions": 9, "Arrows": 7, "Fireball": 6, "Giant": 7,
                      "Mini P.E.K.K.A": 6, "Musketeer": 5}, levels
    assert read_levels(synth_frame(), classify) == {}  # no deck there: nothing read


def test_our_levels_set_the_finishers_damage_and_what_our_spells_kill():
    from bot import brain
    before = dict(brain.Finisher.TOWER_DAMAGE), dict(brain.OUR_LEVELS), {k: v for k, v in brain.SPELL_KILLS.items()}
    try:
        brain.set_their_level(8)
        assert "Archers" not in brain.SPELL_KILLS["Arrows"]  # level-3 Arrows against level 8
        brain.set_our_levels({"Fireball": 6, "Arrows": 7, "Knight": 6})
        assert brain.Finisher.TOWER_DAMAGE == {"Fireball": 100, "Arrows": 64}, brain.Finisher.TOWER_DAMAGE
        assert "Archers" in brain.SPELL_KILLS["Arrows"]  # level-7 Arrows: their level kept, the lists redone
    finally:
        brain.Finisher.TOWER_DAMAGE, brain.SPELL_KILLS = before[0], before[2]
        brain.OUR_LEVELS.clear(), brain.OUR_LEVELS.update(before[1]), brain.THEIR_LEVEL.clear()


def test_the_loop_looks_at_the_deck_from_the_menu_before_its_battle():
    from bot import brain
    from bot.deck import BATTLE_TAB, CARDS_TAB
    before = dict(brain.Finisher.TOWER_DAMAGE), dict(brain.OUR_LEVELS)
    try:
        steps = [MENU] * 12 + [UNKNOWN] * 3 + [MENU] * 14  # 1 s apart: the menu settles 10 s
        hands, said, _ = drive(steps, dt=1.0, matches=1, read_deck=lambda frame: {"Fireball": 6})
        presses = [c[1] for c in hands.calls if c[0] == "press"]
        assert presses[:3] == [CARDS_TAB, BATTLE_TAB, MENU.button], presses  # the deck once, then Battle
        assert brain.Finisher.TOWER_DAMAGE["Fireball"] == 100 and any("Fireball 6" in m for m in said), said
        hands, said, _ = drive(steps, dt=1.0, matches=1, read_deck=lambda frame: {})
        assert [c[1] for c in hands.calls][:3] == [CARDS_TAB, BATTLE_TAB, MENU.button]  # unread: levels kept
        hands, _, _ = drive(steps, dt=1.0, matches=1, read_deck=lambda frame: {"Fireball": 6}, watch=True)
        assert hands.calls == [], hands.calls  # watch mode taps nothing
    finally:
        brain.Finisher.TOWER_DAMAGE = before[0]
        brain.OUR_LEVELS.clear(), brain.OUR_LEVELS.update(before[1])


def test_between_matches_taps_known_buttons_and_stops_at_the_menu():
    hands, said, running = drive([MENU] * 110 + [FIGHT] * 400 + [OK] * 50 + [MENU] * 110, matches=1)
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert presses.count(MENU.button) == 1 and OK.button in presses, hands.calls  # Battle once, then OK
    assert not running and "all matches played" in said[-1], said


def test_after_the_last_match_it_waits_for_trophy_road_and_taps_its_ok():
    states = [MENU] * 110 + [FIGHT] * 400 + [OK] * 30 + [MENU] * 70 + [ROAD] * 30 + [MENU] * 110
    hands, said, running = drive(states, matches=1)  # Trophy Road opens over the menu 7 s in (bluestacks_rec1)
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert ROAD.button in presses and not running and "all matches played" in said[-1], (said, presses)


def test_a_short_look_alike_battle_does_not_use_up_a_match():
    states = [MENU] * 110 + [FIGHT] * 400 + [UNKNOWN] * 40 + [FIGHT] * 20 + [UNKNOWN] * 40 + [MENU] * 110
    hands, said, running = drive(states, matches=2)  # 40 s battle, then a 2 s one (a screen that looks like it)
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert running and presses.count(MENU.button) == 2, (said, presses)  # still 1 match left: Battle again


def test_live_mode_says_what_it_taps():
    _, said, _ = drive([MENU] * 110 + [FIGHT] * 5)
    assert any(m.startswith("pressed battle") for m in said) and any(m.startswith("played slot 1") for m in said), said


def test_matchmaking_after_battle_waits_longer_before_asking_for_help():
    _, said, _ = drive([MENU] * 110 + [UNKNOWN] * 400)  # Battle pressed, then 40 s on the VS screen: still searching
    assert not any("unknown screen" in m for m in said), said
    with tempfile.TemporaryDirectory() as d:
        _, said, _ = drive([MENU] * 110 + [UNKNOWN] * 700, unknown_dir=Path(d))  # 70 s: something is wrong
    assert sum("unknown screen" in m for m in said) == 1, said


def test_a_closed_bluestacks_window_stops_the_run():
    from bot.screen import WindowCapture
    cap = WindowCapture.__new__(WindowCapture)
    cap.main = cap.hwnd = 0  # the window is gone (BlueStacks closed or restarting)
    try:
        cap.grab()
    except ConnectionError:
        return
    raise AssertionError("grab() on a closed window must raise ConnectionError: run() turns it into 'stopped: ...'")


def test_unknown_screen_warns_once_saves_it_then_taps_through_it_at_two_empty_spots():
    """A reward chest, a reward reveal, Trophy Road after a match: the user lets the bot tap them away (2026-10-01 and
    -02), at the arena's empty middle and the bottom middle (Trophy Road's OK) by turns, a second apart."""
    with tempfile.TemporaryDirectory() as d:
        hands, said, _ = drive([UNKNOWN] * 200, unknown_dir=Path(d))  # 20 s
        assert sum("unknown screen" in m for m in said) == 1, said
        assert len(list(Path(d).glob("*.png"))) == 1
    presses = [c[1] for c in hands.calls if c[0] == "press"]
    assert presses[:2] == [TAP_THROUGH[0], TAP_THROUGH[1]] and 4 <= len(presses) <= 6, presses  # from 15 s, 1 a second
    hands, _, _ = drive([UNKNOWN] * 2000)  # 200 s: a screen taps don't move on gets TAPS_MAX taps, no more
    assert len(hands.calls) == TAPS_MAX, len(hands.calls)


def test_a_stop_file_makes_the_battle_being_played_the_last():
    with tempfile.TemporaryDirectory() as d:
        stop = Path(d) / "STOP"
        result = State("button", button=(0.6, 0.9), name="ok_result", winner="win", again=(0.35, 0.9))
        states = [MENU] * 110 + [FIGHT] * 400 + [UNKNOWN] * 40 + [result] * 20 + [MENU] * 110
        clock, hands, said, script = Clock(), FakeHands(), [], Script(states)
        loop = Loop(script, script, AlwaysPlay(), hands, matches=5, clock=clock, say=said.append, stop_file=stop)
        for i, _ in enumerate(states):
            if i == 300:
                stop.touch()  # mid-battle: "finish this match and stop"
            if not loop.step():
                break
            clock.t += 0.1
        presses = [c[1] for c in hands.calls if c[0] == "press"]
        assert presses == [MENU.button, result.button], presses  # OK, never Play Again
        assert any("stop file" in m for m in said) and "all matches played" in said[-1], said


def test_minimised_window_taps_nothing():
    class Gone:
        def grab(self):
            return None
    said, hands = [], FakeHands()
    loop = Loop(Gone(), Script([FIGHT]), AlwaysPlay(), hands, clock=Clock(), say=said.append)
    assert all(loop.step() for _ in range(5)) and hands.calls == []


def test_lost_adb_stops_the_run_with_a_message():
    said, script = [], Script([FIGHT])
    Loop(script, script, AlwaysPlay(), FakeHands(fail=True), say=said.append, sleep=lambda s: None).run()
    assert any("stopped: adb shell ended" in m for m in said), said


def test_f12_stops_at_once():
    said, script = [], Script([FIGHT])
    assert Loop(script, script, AlwaysPlay(), FakeHands(), stop=lambda: True, say=said.append).step() is False
    assert said == ["stopped (F12)"]


def test_tap_through_never_taps_another_app():
    """Null's handed the screen to Google Play mid-battle and the tap-through went on there (2026-11-28)."""
    class Shell:
        def __init__(self, front):
            self.front, self.launched = front, []

        def foreground(self):
            return self.front

        def launch(self, package):
            self.launched.append(package)

    for front, taps in (("com.android.vending", 0), ("nullsroyale.rel.free", 1)):
        hands = FakeHands()
        hands.shell = Shell(front)
        loop = Loop(None, None, None, hands, say=lambda m: None)
        loop.game_app, loop.warned, loop.other_since, loop.tapped_at = "nullsroyale.rel.free", True, 0.0, -1e9
        loop._wait_on_unknown(None, 100.0)
        assert len(hands.calls) == taps, (front, hands.calls)
        assert hands.shell.launched == ([] if taps else ["nullsroyale.rel.free"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
