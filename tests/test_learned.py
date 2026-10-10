"""Checks for the learned brain's shared parts (bot/learned.py). Run: python -m tests.test_learned"""
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from bot.brain import COLS, ROWS, base, legal, load_cards
from bot.eyes import State
from bot.units import Unit
from bot.brain import Finisher, Play, RuleBrain
from bot.learned import BrainNet, Encoder, Guarded, Hybrid, LearnedBrain, save

RuleBrain.SPELL_CONFIRM = 0.0  # one look is enough in these tests (test_bot has its own)
from bot.loop import make_brain

CARDS = load_cards()
VOCAB = ["<unk>", "Knight", "Minions", "Giant", "Cannon"]


def test_encoder_puts_units_on_their_cells_and_masks_what_cannot_be_played():
    enc = Encoder(VOCAB, CARDS)
    x = enc.encode(["Knight", None, "Giant", "Berserker"], "Minions", 4.0, 350.0,
                   {"enemy_left": "destroyed", "friendly_king": "unknown"},
                   [("Minions", 3, 20, False), ("Giant", 9, 18, False), ("Cannon", 8, 24, True),
                    ("Knight", 40, -3, True)])
    p = x["planes"]
    assert p.shape == (7, 32, 18)
    assert p[1, 20, 3] > 0 and p[3, 20, 3] > 0 and p[6, 20, 3] == 0  # their Minions: a troop, flying, no tank
    assert p[6, 18, 9] > 0 and p[4, 24, 8] > 0 and p[0, 24, 8] > 0  # their Giant: a tank; our Cannon: a building
    assert p[0, 0, 17] > 0  # off the grid: clamped to the nearest cell
    assert list(x["slots"]) == [1, 0, 3, 0, 2]  # Berserker isn't in the vocabulary: <unk>
    assert list(x["playable"]) == [True, False, False, True]  # empty slot; Giant 5 > 4 elixir; unknown cost: allowed
    s = x["scalars"]
    assert s[2] == 1.0 and s[3] == 0.0  # 300 s cap; enemy_left down
    assert s[7] == 0.5 and s[4] == 0.5  # friendly_king unknown; enemy_king not read
    assert x["theirs"][2] == 1 and x["theirs"][3] == 1 and x["theirs"][4] == 0  # their Minions, Giant; not our Cannon
    y = enc.encode(["Knight", "Giant", "Minions", "Cannon"], None, None, 0.0, {}, [])
    assert all(y["playable"]) and y["scalars"][1] == 0.0  # elixir unread: nothing masked for cost


def batch(x):
    return {k: torch.as_tensor(v)[None] for k, v in x.items()}


def test_the_net_never_chooses_what_cannot_be_played():
    net = BrainNet(len(VOCAB))
    x = batch(Encoder(VOCAB, CARDS).encode(["Knight", None, "Giant", "Minions"], "Cannon", 3.0, 10.0, {}, []))
    choice, tile = net(**x)
    assert choice.shape == (1, 5) and tile is None
    assert choice[0, 2] < -1e8 and choice[0, 3] < -1e8  # slot 2 empty, Giant not affordable (choice = slot + 1)
    mask = torch.zeros(1, ROWS, COLS, dtype=torch.bool)
    mask[0, 20, 4] = True
    _, tile = net(**x, card=torch.tensor([1]), tile_mask=mask)
    assert tile.shape == (1, ROWS * COLS) and int(tile[0].argmax()) == 20 * COLS + 4


def test_learned_brain_plays_only_legal_tiles_and_restarts_its_clock_each_battle():
    with tempfile.TemporaryDirectory() as d:
        net = BrainNet(len(VOCAB))
        torch.nn.init.constant_(net.wait.bias, -100.0)  # always plays something
        save(net, VOCAB, Path(d) / "brain.pt")
        brain = LearnedBrain(Path(d) / "brain.pt", CARDS)
    for hand in (["Knight", "Giant", "Minions", "Cannon"], ["Fireball", "The Log", "Knight", "Archers"]):
        p = brain.decide(State("battle", hand=hand, next_card="Knight", elixir=10.0), 100.0)
        kind = CARDS[base(hand[p.slot])][1]
        assert legal(kind, p.tile) and (kind == "Spell" or p.tile[1] >= 17), (hand, p)
    assert brain.start == 100.0
    brain.decide(State("battle", hand=["Knight"] * 4, elixir=5.0), 101.0)
    assert brain.start == 100.0  # the same battle
    brain.decide(State("battle", hand=["Knight"] * 4, elixir=5.0), 200.0)
    assert brain.start == 200.0  # 99 s without a decision: a new battle
    p = brain.decide(State("battle", hand=[None, None, None, "Knight"], elixir=5.0), 201.0)
    assert p.slot == 3, p  # an unread slot is never chosen


def test_a_forced_choice_picks_a_card_even_when_the_net_would_wait():
    with tempfile.TemporaryDirectory() as d:
        net = BrainNet(len(VOCAB))
        torch.nn.init.constant_(net.wait.bias, 100.0)  # always waits
        save(net, VOCAB, Path(d) / "brain.pt")
        brain = LearnedBrain(Path(d) / "brain.pt", CARDS)
    hand = ["Knight", None, "Giant", "Minions"]
    assert brain.choose(hand, None, 3.0, 10.0, {}, []) is None
    p = brain.choose(hand, None, 3.0, 10.0, {}, [], force=True)
    assert p is not None and p.slot in (0, 3), p  # Knight or Minions: the empty slot and the Giant (5) stay out
    assert brain.choose([None] * 4, None, 3.0, 10.0, {}, [], force=True) is None  # nothing to play at all


def test_it_plays_when_playing_at_all_is_likely_not_only_when_one_card_beats_waiting():
    # the full-run net ranks play moments well (val AUC 0.70) but its argmax almost never plays (8% of the pros'
    # plays): their plays split over four slots, so "wait" tops any single slot. From P(play) 0.4 it plays
    with tempfile.TemporaryDirectory() as d:
        save(BrainNet(len(VOCAB)), VOCAB, Path(d) / "brain.pt")
        brain = LearnedBrain(Path(d) / "brain.pt", CARDS)

    def net(p_wait):
        def forward(**x):
            slots = torch.full((1, 4), float(np.log((1 - p_wait) / 4)))
            choice = torch.cat([torch.tensor([[float(np.log(p_wait))]]), slots], 1)
            return choice, torch.zeros(1, ROWS * COLS) if "card" in x else None
        return forward

    hand = ["Knight", "Minions", "Knight", "Minions"]
    brain.net = net(0.5)  # wait 0.5 beats each card's 0.125, but playing at all is 0.5
    assert brain.choose(hand, None, 9.0, 60.0, {}, []) is not None
    brain.net = net(0.7)
    assert brain.choose(hand, None, 9.0, 60.0, {}, []) is None
    assert brain.choose(hand, None, 9.0, 60.0, {}, [], force=True) is not None


def test_a_refused_tile_is_not_tapped_again_that_battle():
    # live 2026-09-29: the net tapped a tile the game refused, and again every second for the whole match (the
    # card stayed in its slot, the elixir at 10). A landed card leaves its slot: the same card still there a moment
    # after a play means the tile was refused, so it is masked until the next battle
    with tempfile.TemporaryDirectory() as d:
        net = BrainNet(len(VOCAB))
        torch.nn.init.constant_(net.wait.bias, -100.0)  # always plays
        save(net, VOCAB, Path(d) / "brain.pt")
        brain = LearnedBrain(Path(d) / "brain.pt", CARDS)
    hand = ["Knight", "Giant", "Minions", "Cannon"]
    brain.new_battle(0.0)
    first = brain.decide(State("battle", hand=hand, elixir=10.0), 1.0)
    again = brain.decide(State("battle", hand=hand, elixir=10.0), 2.5)  # the Knight is still in slot 1: refused
    assert first is not None and again is not None and again.tile != first.tile, (first, again)
    later = brain.decide(State("battle", hand=hand, elixir=10.0), 20.0)
    assert later.tile != first.tile, later  # stays refused for the battle
    brain.new_battle(100.0)
    assert brain.decide(State("battle", hand=hand, elixir=10.0), 101.0).tile == first.tile  # a new battle forgets
    brain.new_battle(200.0)
    brain.decide(State("battle", hand=hand, elixir=10.0), 201.0)
    moved = brain.decide(State("battle", hand=["Giant", "Minions", "Cannon", "Archers"], elixir=7.0), 202.5)
    assert moved is not None and not brain.refused, brain.refused  # the Knight left its slot: it landed


def test_the_loop_can_restart_the_battle_clock_between_quick_rematches():
    with tempfile.TemporaryDirectory() as d:
        save(BrainNet(len(VOCAB)), VOCAB, Path(d) / "brain.pt")
        brain = LearnedBrain(Path(d) / "brain.pt", CARDS)
    brain.decide(State("battle", hand=["Knight"] * 4, elixir=5.0), 100.0)
    brain.new_battle(110.0)  # Play Again: the next battle 10 s later, sooner than NEW_BATTLE
    brain.decide(State("battle", hand=["Knight"] * 4, elixir=5.0), 112.0)
    assert brain.start == 110.0, brain.start


def shy_brain(d):
    """A saved net that always waits unless forced."""
    net = BrainNet(len(VOCAB))
    torch.nn.init.constant_(net.wait.bias, 100.0)
    save(net, VOCAB, Path(d) / "brain.pt")
    return Path(d) / "brain.pt"


def test_hybrid_plays_when_the_rule_brain_would_and_what_the_net_picks():
    class Rules:
        def __init__(self, play):
            self.play = play

        def decide(self, state, t):
            return self.play

    with tempfile.TemporaryDirectory() as d:
        learned = LearnedBrain(shy_brain(d), CARDS)
    state = State("battle", hand=["Knight", None, "Giant", "Minions"], elixir=3.0)
    assert Hybrid(Rules(None), learned).decide(state, 1.0) is None  # the rule brain waits: so does it
    p = Hybrid(Rules(Play(2, (3, 27))), learned).decide(state, 2.0)
    assert p.slot in (0, 3), p  # the net's pick, though it would have waited; never the unaffordable Giant


def test_hybrid_defends_on_the_rule_brains_tile_and_keeps_the_tank_killer():
    class Rules:
        TANK_KILLER = "Mini P.E.K.K.A"

        def __init__(self, play):
            self.play = play

        def decide(self, state, t):
            return self.play

    with tempfile.TemporaryDirectory() as d:
        learned = LearnedBrain(shy_brain(d), CARDS)
    hand = ["Knight", "Mini P.E.K.K.A", "Giant", "Minions"]
    attacked = State("battle", hand=hand, elixir=3.0, threats=[(14, 20, 2, False, False)])  # 3: no Mini P.E.K.K.A
    p = Hybrid(Rules(Play(0, (14, 22))), learned).decide(attacked, 1.0)
    assert p.slot in (0, 3) and p.tile == (14, 22), p  # the net's card, in front of the attacker
    p = Hybrid(Rules(Play(1, (14, 21))), learned).decide(attacked, 2.0)
    assert p == Play(1, (14, 21)), p  # the Mini P.E.K.K.A for a tank stays
    spell = State("battle", hand=["Knight", "Arrows", "Giant", "Minions"], elixir=4.0, threats=[(14, 8, 3, False, False)])
    rule_play = Play(1, (14, 8))  # Arrows on the enemy half: a troop can't go there
    p = Hybrid(Rules(rule_play), learned).decide(spell, 3.0)
    assert p == rule_play or spell.hand[p.slot] == "Arrows", p



def test_hybrid_never_leaves_the_net_to_take_a_play_it_overruled_for_a_refused_tile():
    class Rules:
        TANK_KILLER = "Mini P.E.K.K.A"

        def decide(self, state, t):
            return Play(1, (14, 21))  # the tank killer at the tank

    with tempfile.TemporaryDirectory() as d:
        net = BrainNet(len(VOCAB))
        torch.nn.init.constant_(net.wait.bias, -100.0)  # always plays
        save(net, VOCAB, Path(d) / "brain.pt")
        learned = LearnedBrain(Path(d) / "brain.pt", CARDS)
    hand = ["Knight", "Mini P.E.K.K.A", "Minions", "Giant"]
    learned.new_battle(0.0)
    tank = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, True, False)])
    assert Hybrid(Rules(), learned).decide(tank, 1.0) == Play(1, (14, 21))  # the rules' play, not the net's
    learned.decide(State("battle", hand=hand, elixir=6.0), 2.5)
    assert not learned.refused, learned.refused  # the net's card still in hand: never taken for a refused tile

class NetPlays:
    """A learned brain that always plays slot 0 at (9, 24)."""

    def __init__(self):
        self.asked = 0

    def decide(self, state, t, force=False):
        self.asked += 1
        return Play(0, (9, 24))

    def overruled(self):
        pass

    def new_battle(self, t):
        pass


class NetSpells:
    """A learned brain that plays Arrows at (9, 20) when it holds them, else slot 0 at (9, 24)."""

    def __init__(self):
        self.hands = []

    def decide(self, state, t, force=False):
        self.hands.append(list(state.hand))
        if "Arrows" in state.hand:
            return Play(state.hand.index("Arrows"), (9, 20))
        return Play(0, (9, 24))

    def overruled(self):
        pass

    def new_battle(self, t):
        pass


def test_guarded_hides_a_spell_with_nothing_to_kill_from_the_net_and_aims_the_one_it_plays():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    knight = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, False, False)],
                   units=[Unit("Knight", 14, 20, False, False, False)])
    net = NetSpells()
    assert Guarded(RuleBrain(CARDS), net).decide(knight, 1.0) == Play(0, (9, 24))  # no Arrows on a Knight
    assert "Arrows" not in net.hands[-1]
    skeletons = State("battle", hand=hand, elixir=6.0,
                      units=[Unit("Minions", 14 + i % 2, 22, False, True, False) for i in range(3)])  # not
    # Skeletons: 1 elixir is no Arrows' worth (the user, 2026-10-05)
    p = Guarded(RuleBrain(CARDS), NetSpells()).decide(skeletons, 1.0)
    assert hand[p.slot] == "Arrows" and abs(p.tile[0] - 14) <= 1 and p.tile[1] >= 22, p  # on them, not at (9, 20)



def test_guarded_hides_spells_when_the_detector_saw_nothing_they_kill_or_troops_like_ours_about():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    net = NetSpells()
    Guarded(RuleBrain(CARDS), net).decide(State("battle", hand=hand, elixir=6.0, named=True), 1.0)
    assert "Arrows" not in net.hands[-1]  # the detector looked and saw no one: no target
    minions = State("battle", hand=hand, elixir=6.0, our_cards={"Minions": 0.0},
                    units=[Unit("Minions", 14 + i % 2, 22, False, True, False) for i in range(3)])
    Guarded(RuleBrain(CARDS), net).decide(minions, 1.0)
    assert "Arrows" not in net.hands[-1]  # "their" Minions a second after ours went down: ours, likely
    p = Guarded(RuleBrain(CARDS), net).decide(minions, 21.0)
    assert hand[p.slot] == "Arrows" and p.tile[0] >= 13, p  # ours 21 s ago, gone by now: theirs, the spell on them

def test_guarded_keeps_the_rule_brains_answer_to_barbarians():
    hand = ["Knight", "Minions", "Giant", "Arrows"]
    s = State("battle", hand=hand, elixir=4.0, threats=[(3, 19, 4, False, False)],
              units=[Unit("Barbarians", 3 + i % 2, 19 + i // 2, False, False, False) for i in range(4)])
    p = Guarded(RuleBrain(CARDS), NetPlays()).decide(s, 1.0)
    assert hand[p.slot] == "Minions", p  # not the net's Knight at (9, 24)


def test_at_full_elixir_the_giant_goes_behind_our_king_tower():
    """The pros' Giant at the back (the lessons, 6,600 matches; their footage: right behind the king tower), where it
    walks longest and the elixir comes back for support; the bot's full-elixir play was the net's, a lone Knight at
    the bridge most often (44% of 150 matches since 10-03). Row 30: its last row refused every tap."""
    hand = ["Musketeer", "Giant", "Minions", "Arrows"]  # no Knight (since v38 the Knight at the bridge goes first)
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    p = brain.decide(State("battle", hand=hand, elixir=9.2), 4.0)
    assert p == Play(1, (8, 30)) and brain.why == "giant behind the king", (p, brain.why)
    brain.rules.lane = 1
    assert brain.decide(State("battle", hand=hand, elixir=9.2), 30.0) == Play(1, (9, 30))  # its lane: the right
    no_giant = Guarded(RuleBrain(CARDS), NetWaits()).decide(State("battle", hand=["Archers", "Minions", "Arrows",
                                                                                   "Musketeer"], elixir=9.2), 4.0)
    assert no_giant is None or no_giant.tile != (8, 30), no_giant  # no Giant: the net's, as before


def test_at_full_elixir_the_knight_goes_to_the_bridge_first():
    """The user, 2026-10-11 ("try the knight at the bridge at full elixir"): recording.rule_scan, the net's Knight at
    the bridge +93 (recent) / +130 (older) HP a play over the state's prediction, +125 at full elixir; the Giant behind
    the king +2 / -70."""
    hand = ["Knight", "Giant", "Minions", "Arrows"]
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    p = brain.decide(State("battle", hand=hand, elixir=9.2), 4.0)
    assert p == Play(0, (RuleBrain.LANES[0], RuleBrain.BRIDGE)) and brain.why == "knight at the bridge", (p, brain.why)
    brain.rules.lane = 1
    assert brain.decide(State("battle", hand=hand, elixir=9.2), 30.0) == Play(0, (RuleBrain.LANES[1], RuleBrain.BRIDGE))
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(State("battle", hand=hand, elixir=7.0), 4.0) is None  # not full


def test_the_musketeer_snipes_the_wizard_locked_on_our_giant():
    """The user, 2026-10-05 (a screenshot): our Giant from the back, their Wizard dropped on it: wait till the Wizard
    locks on the Giant, then the Musketeer behind the Giant snipes it out."""
    hand = ["Mini P.E.K.K.A", "Fireball", "Musketeer", "Arrows"]
    giant = Unit("Giant", 3, 14, True, False, True)
    locked = State("battle", hand=hand, elixir=7.0, units=[giant, Unit("Wizard", 3, 10, False, False, False)])
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    p = brain.decide(locked, 30.0)
    assert p == Play(2, (3, 17)) and brain.why == "snipe", (p, brain.why)  # behind the Giant, on our side
    far = State("battle", hand=hand, elixir=7.0, units=[giant, Unit("Wizard", 3, 5, False, False, False)])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(far, 30.0) is None  # not on the Giant yet: wait for it
    alone = State("battle", hand=hand, elixir=7.0, units=[Unit("Wizard", 3, 10, False, False, False)])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(alone, 30.0) is None  # no Giant of ours there
    poor = State("battle", hand=hand, elixir=3.0, units=locked.units)
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(poor, 30.0) is None  # the Musketeer's 4 not there yet


def test_their_mortar_gets_a_troop_it_cannot_hit():
    """The user, 2026-10-06 (a screenshot): their Mortar at their bridge shelled our tower and the bot never went for
    it. A Mortar can't hit air nor what stands under it: Minions at our bridge in its lane, else the Mini P.E.K.K.A,
    else the Knight, else a Fireball on it (the pros' most common answer); once, while that troop may be at it."""
    mortar = Unit("Mortar", 14, 13, False, False, False)
    calm = State("battle", hand=["Knight", "Minions", "Arrows", "Giant"], elixir=6.0, units=[mortar])
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    p = brain.decide(calm, 30.0)
    assert p == Play(1, (14, 17)) and brain.why == "mortar", (p, brain.why)  # Minions: it can't hit air
    assert brain.decide(calm, 32.0) is None  # sent: not twice
    p = Guarded(RuleBrain(CARDS), NetWaits()).decide(
        State("battle", hand=["Knight", "Mini P.E.K.K.A", "Arrows", "Giant"], elixir=6.0, units=[mortar]), 30.0)
    assert p == Play(1, (14, 17)), p  # no Minions: the Mini P.E.K.K.A under it
    p = Guarded(RuleBrain(CARDS), NetWaits()).decide(
        State("battle", hand=["Fireball", "Arrows", "Giant", "Archers"], elixir=6.0, units=[mortar]), 30.0)
    assert p and p.slot == 0 and abs(p.tile[0] - 14) <= 1 and abs(p.tile[1] - 13) <= 1, p  # a Fireball on it


def test_each_play_says_why():
    """The user, 2026-10-04: the play log says why each card went, to see which rule played it."""
    from bot.brain import Finisher
    hand = ["Knight", "Minions", "Giant", "Arrows"]
    barbs = State("battle", hand=hand, elixir=4.0, threats=[(3, 19, 4, False, False)],
                  units=[Unit("Barbarians", 3 + i % 2, 19 + i // 2, False, False, False) for i in range(4)])
    brain = Finisher(Guarded(RuleBrain(CARDS), NetPlays()), CARDS)
    assert brain.decide(barbs, 1.0) and brain.why == "barbarians", brain.why
    assert brain.decide(State("battle", hand=hand, elixir=6.0), 10.0) and brain.why == "net", brain.why
    hp = State("battle", hand=hand, elixir=6.0, tower_hp={"enemy_left": 30})
    assert brain.decide(hp, 20.0) and brain.why == "finish", brain.why


def test_guarded_answers_a_tank_with_the_tank_killer_and_a_swarm_with_the_spell():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    tank = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, True, False)])
    p = Guarded(RuleBrain(CARDS), NetPlays()).decide(tank, 1.0)
    assert base(hand[p.slot]) == "Mini P.E.K.K.A" and p.tile == (14, 22), p  # the user's rule: never missed, in its face
    swarm = State("battle", hand=hand, elixir=6.0, threats=[(4, 22, 4, False, False)])
    p = Guarded(RuleBrain(CARDS), NetPlays()).decide(swarm, 1.0)
    assert base(hand[p.slot]) == "Arrows" and p.tile == (4, 22), p


def test_guarded_leaves_every_other_play_to_the_net_and_the_rules_timer_alone():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    rules, net = RuleBrain(CARDS), NetPlays()
    brain = Guarded(rules, net)
    one = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, False, False)])  # a lone troop
    assert brain.decide(one, 1.0) == Play(0, (9, 24)) and net.asked == 1  # the net's play, not the rules' Knight
    tank = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, True, False)])
    assert base(hand[brain.decide(tank, 2.0).slot]) == "Mini P.E.K.K.A"  # a second later: the defence gap not spent
    quiet = State("battle", hand=hand, elixir=9.5)
    push, lane = rules.push_until, rules.lane
    assert brain.decide(quiet, 3.0) == Play(0, (9, 24))
    assert (rules.push_until, rules.lane) == (push, lane)  # no attack timer or lane of the rules moved


def test_guarded_saves_the_elixir_for_the_tank_killer_it_holds():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    tank = State("battle", hand=hand, elixir=3.0, threats=[(14, 20, 1, True, False)])  # 3: the Mini P.E.K.K.A is 4
    net = NetPlays()
    assert Guarded(RuleBrain(CARDS), net).decide(tank, 1.0) is None and net.asked == 0  # wait for it, spend nothing


def test_guarded_keeps_the_tank_killers_elixir_inside_the_rules_defence_gap():
    rules, net = RuleBrain(CARDS), NetPlays()
    brain = Guarded(rules, net)
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    swarm = State("battle", hand=hand, elixir=6.0, threats=[(4, 22, 4, False, False)])
    assert base(hand[brain.decide(swarm, 1.0).slot]) == "Arrows"  # the rules' spell: their defence gap starts
    hand = ["Knight", "Mini P.E.K.K.A", "Fireball", "Minions"]
    for elixir in (3.0, 6.0):  # a tank a second later, the Mini P.E.K.K.A short of elixir, then affordable
        tank = State("battle", hand=hand, elixir=elixir, threats=[(14, 20, 1, True, False)])
        assert brain.decide(tank, 2.0) is None and net.asked == 0, elixir  # the net spends none of it
    tank = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, True, False)])
    assert base(hand[brain.decide(tank, 5.5).slot]) == "Mini P.E.K.K.A"  # the gap over: the tank killer goes


def test_guarded_takes_the_rules_play_for_a_tank_or_a_swarm_not_for_a_lone_troop():
    net = NetPlays()
    hand = ["Giant", "Mini P.E.K.K.A", "Arrows", "Fireball"]  # no defender left but the tank killer
    lone = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 1, False, False)])
    assert Guarded(RuleBrain(CARDS), net).decide(lone, 1.0) == Play(0, (9, 24)) and net.asked == 1  # the net's


def test_guarded_waits_only_when_the_rules_waited_on_this_call():
    net = NetPlays()
    brain = Guarded(RuleBrain(CARDS), net)
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    tank = State("battle", hand=hand, elixir=3.0, threats=[(14, 20, 1, True, False)])
    assert brain.decide(tank, 1.0) is None  # saving for the Mini P.E.K.K.A
    lone = State("battle", hand=hand, elixir=3.0, threats=[(4, 22, 1, False, False)])  # the same moment, no tank
    assert brain.decide(lone, 1.0) == Play(0, (4, 24)) and net.asked == 1  # an old `saving` is no reason to wait
    # (the play: the rules' Knight, since the net's goes to the other lane)



def test_a_hog_rider_gets_a_troop_at_once_even_in_a_lane_just_defended():
    """The situation bank, 20261007_200347 (a tower lost, 6-8 elixir held): our Archers went to the middle, (9, 23),
    for a lone badge at the right bridge; 2 s on their Hog Rider was named in that lane, the Knight in hand and 5
    elixir. The rules' defence gap and the Guarded brain's held lane both waited; the Hog Rider took the tower."""
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    first = State("battle", hand=["Archers", "Arrows", "Minions", "Giant"], elixir=8.1,
                  threats=[(14, 16, 1, False, False)])
    assert brain.decide(first, 76.6).tile == (9, 23)  # the ranged defender in the middle: the right lane held
    hog = State("battle", hand=["Knight", "Arrows", "Minions", "Giant"], elixir=5.1, threats=[(14, 16, 1, False, False)],
                units=[Unit("Hog Rider", 13, 18, False, False, False)])
    p = brain.decide(hog, 78.5)
    assert p and hog.hand[p.slot] in ("Knight", "Minions") and p.tile[0] >= 9 and p.tile[1] >= 15, p
    assert brain.why == "rush", brain.why


class NetWaits:
    def decide(self, state, t, force=False):
        return None

    def overruled(self):
        pass

    def new_battle(self, t):
        pass


class NetWaitsUnlessForced(NetWaits):
    def decide(self, state, t, force=False):
        return Play(1, (9, 24)) if force else None


def test_guarded_never_sits_on_full_elixir_while_the_net_waits():
    """bot.bughunt, 2026-10-03: in 5 of 114 matches the bot sat on full elixir 4-11 s at the start, nothing on our
    half: the net chose to wait, and with no threat nothing else plays (the rule brain's overflow play never came)."""
    calm = State("battle", hand=["Fireball", "Archers", "Giant", "Minions"], elixir=10.0)  # no Knight (v38: it goes first)
    assert Guarded(RuleBrain(CARDS), NetWaitsUnlessForced()).decide(calm, 1.0) == Play(2, (8, 30))  # the Giant
    no_giant = replace(calm, hand=["Fireball", "Archers", "Musketeer", "Minions"])
    assert Guarded(RuleBrain(CARDS), NetWaitsUnlessForced()).decide(no_giant, 1.0) == Play(1, (9, 24))  # the net's
    assert Guarded(RuleBrain(CARDS), NetWaitsUnlessForced()).decide(replace(calm, elixir=7.0), 1.0) is None


def test_guarded_sends_the_tank_killer_kept_back_when_no_other_defender_is_in_hand():
    """bot.bughunt, 2026-10-02 22:32: 16 s without a play, 6 to 9 elixir, while a push took our right tower from 1278
    to 38: the hand was the Mini P.E.K.K.A (kept for their tank), two spells and the Giant, so no defender at all."""
    hand = ["Mini P.E.K.K.A", "Fireball", "Arrows", "Giant"]
    seen = [Unit("Valkyrie", 14, 22, False, False, False), Unit("Knight", 13, 22, False, False, False)]  # spells
    push = State("battle", hand=hand, elixir=9.0, threats=[(14, 22, 3, False, False)], units=seen, named=True,
                 their_cards={"Giant": 1.0, "Knight": 2.0, "Archers": 3.0, "Minions": 4.0})  # kill neither; a tank
    play = Guarded(RuleBrain(CARDS), NetWaits()).decide(push, 30.0)
    assert play is not None and play.slot == 0 and play.tile[0] >= 9, play  # the Mini P.E.K.K.A, that lane
    with_knight = replace(push, hand=["Mini P.E.K.K.A", "Fireball", "Knight", "Giant"])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(with_knight, 30.0).slot == 2  # still kept while a Knight is


def test_guarded_sends_a_troop_to_a_push_in_a_lane_without_one_of_ours():
    """2026-09-30: of the 25 losses whose first tower fell in the first 75 s, 12 had no troop of ours in that lane
    while the push took it (13 s on average), 13 met it with a spell first, 6 sent troops to the other lane."""
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    left = State("battle", hand=hand, elixir=6.0, threats=[(4, 20, 2, False, False)])
    brain = Guarded(RuleBrain(CARDS), NetPlays())  # the net's Knight goes to (9, 24): the right lane
    assert brain.decide(left, 1.0) == Play(0, (4, 22))  # the rules' Knight in front of the push instead
    assert brain.decide(left, 3.0) == Play(0, (9, 24))  # the lane has its troop: the net's play again
    assert brain.decide(left, 7.5) == Play(0, (4, 22))  # 6 s on and the push still there: another troop
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(left, 1.0) == Play(0, (4, 22))  # waiting is no defence
    right = State("battle", hand=hand, elixir=6.0, threats=[(14, 20, 2, False, False)])
    assert Guarded(RuleBrain(CARDS), NetPlays()).decide(right, 1.0) == Play(0, (9, 24))  # the net's troop is there


def test_guarded_counts_neither_a_giant_nor_a_spell_as_a_lanes_troop():
    brain = Guarded(RuleBrain(CARDS), NetPlays())
    giant = State("battle", hand=["Giant", "Knight", "Arrows", "Minions"], elixir=9.0)
    assert brain.decide(giant, 1.0) == Play(0, (9, 24))  # the net's Giant, right lane, no attack
    push = State("battle", hand=["Knight", "Giant", "Arrows", "Minions"], elixir=6.0, threats=[(14, 20, 2, False, False)])
    assert brain.decide(push, 2.0) == Play(0, (9, 24))  # the net's Knight: in that lane
    brain = Guarded(RuleBrain(CARDS), NetPlays())
    brain.decide(giant, 1.0)
    push = State("battle", hand=["Arrows", "Knight", "Giant", "Minions"], elixir=6.0, threats=[(14, 20, 2, False, False)])
    assert brain.decide(push, 2.0) == Play(1, (14, 22))  # the net's Arrows at (9, 24) don't hold it, the Giant didn't


def test_guarded_sends_the_tank_killer_to_a_lane_once_they_show_nothing_it_is_kept_for():
    hand = ["Giant", "Mini P.E.K.K.A", "Arrows", "Fireball"]  # the tank killer the only troop for a lane
    push = State("battle", hand=hand, elixir=6.0, threats=[(4, 20, 1, False, False)])
    assert Guarded(RuleBrain(CARDS), NetPlays()).decide(push, 1.0) == Play(0, (9, 24))  # nothing known: kept
    push.their_cards = {"Goblins": 1, "Knight": 2, "Bomber": 1, "Hog Rider": 1}
    assert Guarded(RuleBrain(CARDS), NetPlays()).decide(push, 1.0) == Play(0, (9, 24))  # their Hog Rider: kept
    push.their_cards = {"Goblins": 1, "Knight": 2, "Bomber": 1, "Skeletons": 1}
    assert Guarded(RuleBrain(CARDS), NetPlays()).decide(push, 1.0) == Play(1, (4, 22))  # half their deck, no tank


def test_guarded_never_leaves_the_net_to_take_a_play_it_overruled_for_a_refused_tile():
    """The lane rule plays the rules' defender instead of the net's play: the net's card stays in its slot, which the
    net would read as the game refusing its tile, masked for the rest of the battle."""
    with tempfile.TemporaryDirectory() as d:
        net = BrainNet(len(VOCAB))
        torch.nn.init.constant_(net.wait.bias, -100.0)  # always plays
        save(net, VOCAB, Path(d) / "brain.pt")
        learned = LearnedBrain(Path(d) / "brain.pt", CARDS)
    hand = ["Knight", "Musketeer", "Archers", "Minions"]
    learned.new_battle(0.0)
    own = learned.choose(hand, None, 6.0, 1.0, {}, [])  # where the net plays
    x = 3 if own.tile[0] >= COLS / 2 else 14  # a push in the other lane
    brain = Guarded(RuleBrain(CARDS), learned)
    brain.new_battle(0.0)
    p = brain.decide(State("battle", hand=hand, elixir=6.0, threats=[(x, 20, 2, False, False)]), 1.0)
    assert (p.tile[0] >= COLS / 2) == (x >= COLS / 2), (own, p)  # the rules' defender, in the push's lane
    brain.decide(State("battle", hand=hand, elixir=6.0), 2.5)
    assert not learned.refused, learned.refused


def test_guarded_never_waits_on_their_hog_rider():
    hand = ["Knight", "Musketeer", "Mini P.E.K.K.A", "Arrows"]
    hog = State("battle", hand=hand, elixir=6.0, threats=[(14, 22, 1, False, False)],
                units=[Unit("Hog Rider", 14, 22, False, False, False)], their_cards={"Hog Rider": 1})
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(hog, 1.0) == Play(2, (14, 24))  # the Mini P.E.K.K.A in its face
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    swarm = State("battle", hand=hand, elixir=9.0, threats=[(4, 22, 4, False, False)])
    assert base(hand[brain.decide(swarm, 0.0).slot]) == "Arrows"  # the rules' spell: their defence gap starts
    assert brain.decide(hog, 1.0) == Play(2, (14, 24))  # inside the gap: no gap for a Hog Rider, its tank killer


def test_guarded_sends_a_troop_after_its_spell_on_a_push():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    swarm = State("battle", hand=hand, elixir=9.0, threats=[(4, 22, 4, False, False)])
    assert base(hand[brain.decide(swarm, 0.0).slot]) == "Arrows"
    assert brain.decide(swarm, 1.0) == Play(0, (4, 24))  # a spell doesn't hold the lane: a troop follows it



def test_guarded_counter_pushes_with_the_giant_once_a_push_it_met_is_beaten():
    """A push of theirs met by a troop of ours, then gone: the Giant at that lane's bridge, in front of the defenders
    left standing, while they are short of elixir (the punish rule, without our lane rule's defence, went 5-10)."""
    hand = ["Knight", "Giant", "Arrows", "Minions"]
    push = State("battle", hand=hand, elixir=9.0, threats=[(4, 20, 2, False, False)])
    quiet = State("battle", hand=hand, elixir=9.0, units=[Unit("Knight", 4, 21, True, False, False)])
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    assert brain.decide(push, 1.0) == Play(0, (4, 22))  # met: the lane's Knight
    assert brain.decide(quiet, 2.0) is None  # the first look after our play's cooldown: one missed frame, perhaps
    assert brain.decide(push, 2.1) is None  # still fighting
    assert brain.decide(quiet, 3.0) is None  # gone a moment
    assert brain.decide(quiet, 4.0) == Play(1, (3, 18))  # gone 1 s: beaten; the Giant at the left bridge
    assert brain.decide(quiet, 5.0) is None  # once a push
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    brain.decide(push, 1.0)
    brain.decide(quiet, 7.0)
    assert brain.decide(quiet, 8.0) is None  # 7 s after it went: too late, they have their elixir back (v35's 10 s
    # went 14-26, its defenders after the extra counters -81 HP: v36 put the 5 s back)


def test_guarded_counter_pushes_only_for_a_push_it_met_with_a_defender_left_and_the_elixir():
    hand = ["Knight", "Giant", "Arrows", "Minions"]
    ours = [Unit("Knight", 4, 21, True, False, False)]
    push = State("battle", hand=hand, elixir=9.0, threats=[(4, 20, 2, False, False)])
    quiet = State("battle", hand=hand, elixir=9.0, units=ours)

    def after(brain, state):  # the push met at 1 s (or not), gone from 3 s: what goes at 4 s
        brain.decide(state, 3.0)
        return brain.decide(state, 4.0)

    unmet = Guarded(RuleBrain(CARDS), NetWaits())
    unmet.decide(State("battle", hand=["Arrows", "Fireball", "Giant", None], elixir=9.0,
                       threats=[(4, 20, 2, False, False)]), 1.0)  # the rules' Fireball: no troop for it in hand
    assert after(unmet, quiet) is None  # met by a spell only
    for state in (State("battle", hand=hand, elixir=8.0),  # none of ours left on our half: the Giant would go alone
                  State("battle", hand=hand, elixir=4.0, units=ours),  # not even the Giant's 5
                  State("battle", hand=hand, elixir=9.0, their_elixir=8.0, units=ours)):  # they hold 8
        brain = Guarded(RuleBrain(CARDS), NetWaits())
        brain.decide(push, 1.0)
        assert after(brain, state) is None, state
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    brain.decide(push, 1.0)
    brain.decide(quiet, 3.0)
    brain.held[0] = 3.5  # a troop of ours sent there after the push went: it was met all the same
    assert brain.decide(quiet, 4.0) == Play(1, (3, 18))
    brain = Guarded(RuleBrain(CARDS), NetWaits())
    brain.decide(push, 1.0)
    five = State("battle", hand=hand, elixir=5.0, units=ours)
    assert after(brain, five) == Play(1, (3, 18))  # the Giant's 5 is enough: after a defence we held 7 after 24 of 150


def test_guarded_leaves_a_lone_cheap_troop_to_the_tower():
    hand = ["Knight", "Mini P.E.K.K.A", "Arrows", "Minions"]
    lone = State("battle", hand=hand, elixir=6.0, threats=[(4, 20, 1, False, False)],
                 units=[Unit("Skeletons", 4, 20, False, False, False)])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(lone, 1.0) is None  # a leftover Skeleton: the tower's
    knight = State("battle", hand=hand, elixir=6.0, threats=[(4, 20, 1, False, False)],
                   units=[Unit("Knight", 4, 20, False, False, False)])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(knight, 1.0) == Play(3, (4, 22))  # a Knight: Minions over it


def test_guarded_never_lets_a_lone_troop_hide_a_push_or_a_swarm():
    """Review: a Skeleton by our king hid their Barbarians in the other lane; a Skeleton Army under one badge (its
    bodies all named Skeletons) was left to the tower."""
    hand = ["Knight", "Mini P.E.K.K.A", "Musketeer", "Minions"]
    two = State("battle", hand=hand, elixir=8.0, threats=[(4, 25, 1, False, False), (13, 20, 4, False, False)],
                units=[Unit("Skeletons", 4, 25, False, False, False)]
                + [Unit("Barbarians", 13 + i % 2, 20, False, False, False) for i in range(4)])
    p = Guarded(RuleBrain(CARDS), NetWaits()).decide(two, 1.0)
    assert p is not None and p.tile[0] >= 9, p  # the Barbarians' lane gets its troop
    army = State("battle", hand=hand, elixir=8.0, threats=[(4, 20, 1, False, False)],
                 units=[Unit("Skeletons", 4 + i % 2, 20 + i // 2, False, False, False) for i in range(6)])
    assert Guarded(RuleBrain(CARDS), NetWaits()).decide(army, 1.0) is not None  # six under one badge: not lone


def test_guarded_lets_the_net_fireball_barbarians():
    class NetFireball:
        def decide(self, state, t, force=False):
            return Play(state.hand.index("Fireball"), (4, 20)) if "Fireball" in state.hand else None
    units = [Unit("Barbarians", 3 + i % 3, 19, False, False, False) for i in range(4)]
    calm = State("battle", hand=["Fireball", "Knight", "Giant", "Musketeer"], elixir=5.0, threats=[], units=units)
    p = Guarded(RuleBrain(CARDS), NetFireball()).decide(calm, 1.0)
    assert p and p.slot == 0, p  # not hidden from the net: they're worth it
    calm.units = units + [Unit("Archers", 14, 10, False, False, False), Unit("Archers", 15, 10, False, False, False)]
    p = Guarded(RuleBrain(CARDS), NetFireball()).decide(calm, 1.0)
    assert p.tile[1] >= 19 and p.tile[0] <= 6, p  # 4 Barbarians on our half beat 2 Archers on theirs (the review)
    calm.units = units[:2]
    assert Guarded(RuleBrain(CARDS), NetFireball()).decide(calm, 1.0) is None  # 2 of them: hidden
    calm.units = [u._replace(y=5) for u in units]
    assert Guarded(RuleBrain(CARDS), NetFireball()).decide(calm, 1.0) is None  # on their half: not a defence

def test_the_loop_builds_the_brain_it_is_asked_for_and_labels_its_results():
    with tempfile.TemporaryDirectory() as d:
        model = shy_brain(d)
        rules, deck = make_brain("rules", "giant", CARDS, model)
        learned, ldeck = make_brain("learned", "giant", CARDS, model)
        hybrid, hdeck = make_brain("hybrid", "logbait", CARDS, model)
        guarded, gdeck = make_brain("guarded", "giant", CARDS, model)
    # every brain plays under the finisher, its results apart from before it ("-finish")
    assert all(isinstance(b, Finisher) for b in (rules, learned, hybrid, guarded))
    assert isinstance(guarded.brain, Guarded) and gdeck == "guarded-giant-v38-finish"
    assert isinstance(rules.brain, RuleBrain) and deck == "giant-v38-finish"  # each version keeps its own win rate
    assert isinstance(learned.brain, LearnedBrain) and ldeck == "learned-giant-finish"
    assert isinstance(hybrid.brain, Hybrid) and type(hybrid.brain.rules).__name__ == "LogBaitBrain"
    assert hdeck == "hybrid-logbait-finish"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
