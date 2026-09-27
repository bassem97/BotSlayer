"""Checks for the bot's parts with fakes: no BlueStacks, no adb. Run: python -m tests.test_bot"""
import cv2
import numpy as np

from bot.brain import Play, RuleBrain, base, legal, load_cards
from bot.eyes import Eyes, State
from bot.hands import Hands, parse_size
from tests.test_smoke import CFG, H, W, synth_frame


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


CARDS = load_cards()
STARTER = ["Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"]


def battle(hand, elixir):
    return State("battle", hand=hand, elixir=elixir)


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
        s = battle(hand, float(rng.uniform(0, 10)))
        if p := brain.decide(s, float(t)):
            card = hand[p.slot]
            assert card is not None and base(card) in CARDS, (hand, p)
            cost, kind = CARDS[base(card)]
            assert cost <= s.elixir and legal(kind, p.tile), (hand, s.elixir, p)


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
