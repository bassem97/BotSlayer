"""python -m recording.test_value_data"""
from recording.value_data import examples, hp_at, swing


def look(t, hp=None, our=None, towers=None):
    return {"t": t, "elixir": 5.0, "hand": ["Knight"] * 4, "hp": hp or {}, "our": our or {}, "towers": towers or {},
            "units": []}


TIMELINE = [look(0, {"enemy_left": 2000}, {"friendly_left": 1900}),
            look(10, {"enemy_left": 1500}, {"friendly_left": 1900}),
            look(20, {}, {"friendly_left": 1700}, {"enemy_left": "destroyed"}),
            look(40, {}, {"friendly_left": 1700}, {"enemy_left": "destroyed"})]


def test_a_towers_hp_is_its_last_read_and_zero_once_destroyed():
    assert hp_at(TIMELINE, 5, "enemy_left") == 2000 and hp_at(TIMELINE, 10, "enemy_left") == 1500
    assert hp_at(TIMELINE, 25, "enemy_left") == 0
    assert hp_at(TIMELINE, 25, "enemy_right") is None  # never read


def test_the_swing_is_their_hp_lost_less_ours():
    assert swing(TIMELINE, 0, 15) == 500  # theirs 2000 -> 1500, ours unchanged
    assert swing(TIMELINE, 10, 15) == 1500 - 200  # theirs fell, ours lost 200


def test_each_play_gets_what_was_seen_and_the_swing_after_it_unless_the_end_cuts_it():
    notes = [{"frame": 50, "card": "Giant", "tile": [3, 17], "why": "net"},
             {"frame": 300, "card": "Knight", "tile": [3, 20], "why": "defender"}]  # 30 s: 15 s on is past the end
    got = examples(TIMELINE, notes, "bot_x.mp4", "win")
    assert len(got) == 1 and got[0]["card"] == "Giant" and got[0]["swing"] == 2000 - 200, got  # 5 s -> 20 s: theirs down
    assert got[0]["hp"]["enemy_left"] == 2000 and got[0]["result"] == "win"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
