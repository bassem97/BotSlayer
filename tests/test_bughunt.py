"""bot.bughunt's checks on synthetic timelines. Run: python -m tests.test_bughunt"""
from bot.bughunt import incidents


def look(t, elixir=5.0, hand=("Knight", "Archers", "Giant", "Minions"), hp=None, towers=None, threats=(), ours=()):
    return {"t": t, "elixir": elixir, "hand": list(hand), "hp": hp or {}, "towers": towers or {},
            "threats": list(threats), "ours": list(ours)}


def kinds(found):
    return [i["kind"] for i in found]


def test_a_quiet_match_has_no_incidents():
    assert incidents([look(t / 2) for t in range(120)], []) == []


def test_full_elixir_for_seconds_is_a_leak_once_per_stretch():
    tl = [look(t / 2, elixir=10.0 if 20 <= t < 32 else 5.0) for t in range(60)]  # 10 to 16 s at full
    found = incidents(tl, [])
    assert kinds(found) == ["elixir leak"] and found[0]["t"] == 10.0 and "6 s" in found[0]["detail"], found


def test_a_spell_on_rubble():
    notes = [{"t": 5.0, "card": "Fireball", "tile": [3, 5]}, {"t": 20.0, "card": "Fireball", "tile": [3, 5]}]
    tl = [look(t / 2, towers={"enemy_left": "destroyed" if t >= 30 else "up"}) for t in range(60)]
    found = incidents(tl, notes)  # the second Fireball went on the fallen tower
    assert kinds(found) == ["spell on rubble"] and found[0]["t"] == 20.0, found


def test_a_tower_a_spell_could_finish_left_standing_is_a_missed_finish():
    hand = ("Knight", "Fireball", "Giant", "Minions")
    tl = [look(t / 2, elixir=6.0, hand=hand, hp={"enemy_king": 52 if t >= 10 else 600}) for t in range(40)]
    found = incidents(tl, [])
    assert kinds(found) == ["missed finish"] and found[0]["t"] == 5.0, found
    poor = [dict(x, elixir=2.0) for x in tl]  # no elixir for it: not a miss
    assert incidents(poor, []) == []
    spent = [dict(x, elixir=6.0 if i % 6 == 0 else 2.0) for i, x in enumerate(tl)]  # the elixir there now and then,
    assert kinds(incidents(spent, [])) == ["missed finish"]  # spent on troops between (the 52-HP king, 2026-10-02)
    thrown = [{"t": 8.0, "card": "Arrows", "tile": [8, 2]}]  # a spell on that tower inside the stretch: it acted
    assert incidents(spent, thrown) == []  # (2026-10-02 19:09: Arrows at 73 HP, short of Fireball's elixir)


def test_a_card_still_in_its_slot_after_the_play_is_a_refused_tap():
    tl = [look(t / 2) for t in range(40)]  # the Knight never leaves slot 1
    found = incidents(tl, [{"t": 5.0, "card": "Knight", "tile": [3, 22], "slot": 0}])
    assert kinds(found) == ["refused tap"], found
    moved = [look(t / 2, hand=("Minions", "Archers", "Giant", "Musketeer") if t >= 11 else
                  ("Knight", "Archers", "Giant", "Minions")) for t in range(40)]
    assert incidents(moved, [{"t": 5.0, "card": "Knight", "tile": [3, 22], "slot": 0}]) == []


def test_a_tower_lost_is_judged_on_the_elixir_before_it_fell_not_before_the_tracker_said_so():
    """The tower tracker calls a tower down FELL_LAG s after it fell (it must look like rubble that long): 2 of 2
    "lost with elixir" checked by eye were rubble already, the bot's elixir back up by the time it said so."""
    tl = [look(t / 2, elixir=2.0 if t < 40 else 7.0, towers={"friendly_left": "destroyed" if t >= 50 else "up"})
          for t in range(70)]  # fell at 17 s with 2 elixir; read as down at 25 s, 7 elixir by then
    assert incidents(tl, []) == []


def test_a_tower_lost_with_elixir_in_hand_and_a_push_left_alone():
    tl = [look(t / 2, elixir=7.0, threats=[[3, 22]] if 10 <= t < 40 else [],
               towers={"friendly_left": "destroyed" if t >= 40 else "up"}) for t in range(60)]
    found = incidents(tl, [])
    assert sorted(kinds(found)) == ["lost with elixir", "unanswered push"], found
    sent = [{"t": 6.0, "card": "Archers", "tile": [3, 27], "slot": 1}]  # a troop of ours played into that lane
    assert kinds(incidents([dict(x, hand=["Knight", "Minions", "Giant", "Musketeer"]) for x in tl], sent)) == [
        "lost with elixir"]  # (the detector misses ours: 2 of 2 "left alone" checked by eye had them, 2026-10-03)
    spell = [{"t": 6.0, "card": "Arrows", "tile": [3, 22], "slot": 1}]  # a spell alone is no troop there
    assert "unanswered push" in kinds(incidents(tl, spell))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
