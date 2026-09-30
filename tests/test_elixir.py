"""Checks for the opponent's elixir count (bot/elixir.py). Run: python -m tests.test_elixir"""
from bot.elixir import RATE, UNKNOWN, OpponentElixir, TheirDeploys

COSTS = {"Knight": 3, "Fireball": 4, "Giant": 5}


def test_the_count_starts_at_five_regenerates_and_caps_at_ten():
    e = OpponentElixir(COSTS)
    e.new_battle(0.0)
    assert e.elixir == 5.0
    e.update(2.8)
    assert abs(e.elixir - 6.0) < 1e-9  # one elixir every 2.8 s
    e.update(30.0)
    assert e.elixir == 10.0 and e.leaked > 0  # capped: what they did not spend leaked
    e.played(30.0, "Giant")
    assert e.elixir == 5.0
    e.played(30.0, None)  # a play the eyes could not name: the decks' average
    assert abs(e.elixir - (5.0 - UNKNOWN)) < 1e-9
    e.played(30.0, "Fireball")  # more than the count holds: a play of theirs we missed; the floor is 0
    assert e.elixir == 0.0
    assert e.advantage(7.0) == 7.0 and e.low and not e.full
    e.update(60.0)
    assert e.full and not e.low


def test_regeneration_doubles_at_two_minutes_and_triples_at_four():
    e = OpponentElixir(COSTS)
    e.new_battle(0.0)
    for _ in range(3):
        e.played(119.0, "Giant")  # from a full bar down to 0
    e.update(121.0)  # one second at 1x, one at 2x
    assert abs(e.elixir - 3 * RATE) < 1e-9, e.elixir
    for _ in range(2):
        e.played(239.0, "Giant")
    e.update(241.0)  # one second at 2x, one at 3x
    assert abs(e.elixir - 5 * RATE) < 1e-9, e.elixir


def test_a_new_battle_starts_the_count_again():
    e = OpponentElixir(COSTS)
    e.new_battle(0.0)
    e.played(10.0, "Giant")
    e.new_battle(500.0)
    assert e.elixir == 5.0 and e.leaked == 0.0
    e.update(500.0 + 2.8)
    assert abs(e.elixir - 6.0) < 1e-9  # the clock counts from the new battle's start


def test_a_late_time_never_gives_the_same_seconds_twice():
    e, once = OpponentElixir(COSTS), OpponentElixir(COSTS)
    for c in (e, once):
        c.new_battle(0.0)
        c.played(1.0)
    e.update(10.0)
    e.update(5.0)  # a play reported late
    e.update(10.0)
    once.update(10.0)
    assert abs(e.elixir - once.elixir) < 1e-9, (e.elixir, once.elixir)


def test_what_they_spent_since_a_moment_gives_the_trade_of_an_exchange():
    e = OpponentElixir(COSTS)
    e.new_battle(0.0)
    e.played(10.0, "Giant")
    e.played(12.0, "Knight")
    assert e.spent_since(9.0) == 8.0 and e.spent_since(11.0) == 3.0 and e.spent_since(13.0) == 0.0
    assert e.trade(9.0, ours=4.0) == 4.0  # they put 8 on the exchange, we 4 and held: plus 4 for us
    assert e.trade(11.0, ours=5.0) == -2.0  # we overspent on their Knight
    e.new_battle(100.0)
    assert e.spent_since(0.0) == 0.0  # a new battle forgets the last one


def test_their_deploys_are_the_clocks_that_are_not_ours_counted_once_each():
    d = TheirDeploys(OpponentElixir(COSTS))
    d.new_battle(0.0)
    assert d.look(1.0, [(9, 8)]) == 0  # a clock on their half: sure once it has shown 0.35 s
    assert d.look(1.4, [(9, 8)]) == 1 and abs(d.count.elixir - (5 + 1.4 * RATE - UNKNOWN)) < 1e-9
    assert d.look(1.8, [(10, 8)]) == 0  # the same clock, still showing
    assert d.look(4.5, [(9, 8)]) + d.look(4.9, [(9, 8)]) == 1  # gone and back: a new deploy there
    d.our_play(10.0, (3, 17))
    assert d.look(11.5, [(4, 18)]) + d.look(11.9, [(4, 18)]) == 0  # our own clock, a tile from where we tapped
    assert d.look(12.0, [(4, 18), (14, 5)]) + d.look(12.4, [(4, 18), (14, 5)]) == 1  # theirs across the arena
    assert d.look(15.0, [(4, 18)]) + d.look(15.4, [(4, 18)]) == 1  # 5 s after our tap: our clock is long gone
    d.new_battle(100.0)
    assert d.count.elixir == 5.0 and d.look(100.5, [(9, 8)]) + d.look(100.9, [(9, 8)]) == 1
    d.new_battle(200.0)
    d.our_play(200.0, (3, 17))
    assert d.look(201.5, [(4, 18, True)]) + d.look(201.9, [(4, 18, True)]) == 1  # red next to our tap: theirs
    assert d.look(210.0, [(4, 18, False)]) + d.look(210.4, [(4, 18, False)]) == 0  # a blue clock: ours, whoever tapped


def test_a_clock_is_one_play_while_it_shows_and_a_clock_beside_it_or_after_it_is_another():
    def plays(*clocks, step=0.1):  # clocks: (tile, shown from, to, missed looks); a look every `step` s
        d = TheirDeploys(OpponentElixir(COSTS))
        d.new_battle(0.0)
        n = 0
        for i in range(1, round(10 / step)):
            t = round(i * step, 1)
            n += d.look(t, [c for c, a, b, miss in clocks if a <= t < b and i not in miss])
        return n

    tank = ((3, 12), 1.0, 2.5, ())
    assert plays(((3, 12), 1.0, 2.5, (15, 16, 17))) == 1  # three missed looks in a row: still the one clock
    assert plays(tank, step=0.8) == 1  # a slow loop: seen on the last look, 0.8 s ago
    assert plays(tank, ((4, 12), 2.5, 2.6, ())) == 1  # a look a tile off, as it goes: the same clock
    assert plays(tank, ((3, 11), 3.5, 5.0, ())) == 2  # the support a tile behind, a second after the tank's clock
    assert plays(tank, ((3, 11), 1.5, 3.0, ())) == 2  # the support beside the tank's clock, both showing
    assert plays(tank, ((3, 10), 2.5, 4.0, ()), ((3, 12), 4.0, 5.5, ()), ((3, 10), 5.5, 7.0, ())) == 4  # a lane push


def test_our_clock_flashing_red_on_its_first_frame_and_its_pulse_stays_ours():
    # bot_20260929_212335, every frame: our blue clock reads red on its first frame (one or two) and on its pulse a
    # second later, the box half as big again; their clocks read red on every frame
    d = TheirDeploys(OpponentElixir(COSTS))
    d.new_battle(0.0)
    n = 0
    for i in range(10, 30):  # our clock at (8, 23) from 1.0 s, theirs at (4, 15) from 1.2 s
        n += d.look(i / 10, [(8, 23, i in (10, 11, 20))] + ([(4, 15, True)] if i >= 12 else []))
    assert n == 1, n  # theirs, never our flashing clock


def test_a_new_battle_forgets_our_taps_and_the_clocks_showing():
    d = TheirDeploys(OpponentElixir(COSTS))
    d.new_battle(0.0)
    d.our_play(99.0, (9, 8))
    assert d.look(99.5, [(4, 8, True)]) + d.look(99.9, [(4, 8, True)]) == 1  # theirs, showing as the battle ends
    d.new_battle(100.0)
    both = [(9, 8), (4, 8, True)]  # a clock where we tapped last battle; theirs where it showed
    assert d.look(100.2, both) + d.look(100.6, both) == 2



def test_each_deploy_of_theirs_is_named_by_the_troop_most_seen_on_its_spot():
    from bot.units import Unit
    d = TheirDeploys(OpponentElixir(COSTS))
    d.new_battle(0.0)
    hog, far = Unit("Hog Rider", 13, 12, False, False, False), Unit("Goblins", 4, 5, False, False, False)
    knight = Unit("Knight", 14, 13, True, False, False)  # ours beside it, read as ours
    for i in range(10, 30):  # their clock at (13, 12) from 1.0 s to 2.5 s, the Hog Rider on its spot from 1.5 s
        t = i / 10
        d.look(t, [(13, 12, True)] if t < 2.5 else [], ([hog] if t >= 1.5 else []) + [knight, far])
    assert d.cards == {}  # still naming: the troop can stand on its spot up to 1.5 s after the clock went
    for i in range(30, 45):
        d.look(i / 10, [], [hog, knight])
    assert d.cards == {"Hog Rider": 1}, d.cards
    for i in range(50, 70):  # our blue clock with our Musketeer on it: not theirs, never named
        d.look(i / 10, [(4, 18, False)], [Unit("Musketeer", 4, 18, False, False, False)])
    assert d.cards == {"Hog Rider": 1}, d.cards
    d.new_battle(100.0)
    assert d.cards == {}


def test_a_deploy_takes_the_name_most_seen_on_its_spot():
    from bot.units import Unit
    d = TheirDeploys(OpponentElixir(COSTS))
    d.new_battle(0.0)
    hog, misread = Unit("Hog Rider", 13, 12, False, False, False), Unit("Knight", 13, 12, False, False, False)
    for i in range(10, 45):  # their clock at (13, 12) to 2.5 s; the troop on it read a Knight twice, a Hog Rider after
        t = i / 10
        d.look(t, [(13, 12, True)] if t < 2.5 else [], [misread] if i in (15, 16) else [hog])
    assert d.cards == {"Hog Rider": 1}, d.cards

def test_the_replay_check_counts_each_side_and_the_plays_the_count_could_afford():
    from recording.elixir_replay import key, replay
    assert key("P.E.K.K.A") == key("pekka") and key("The Log") == key("the-log") and key("X-Bow") == key("x-bow")
    plays = [(10.0, "team", "giant", "play_card"), (10.5, "opponent", "knight", "play_card"),
             (11.0, "team", "giant", "play_card"),  # 0.4 left after the first: not affordable by the count
             (12.0, "opponent", None, "activate_ability")]  # an ability: checked at its guessed cost, 2
    n, ok = replay(plays, {"Giant": (5, "Troop"), "Knight": (3, "Troop")})
    assert (n, ok) == (4, 3), (n, ok)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
