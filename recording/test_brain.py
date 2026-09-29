"""Checks for the learned brain's data, training and offline test on synthetic lessons. Run:
python -m recording.test_brain"""
import json
import tempfile
from pathlib import Path

from bot.brain import COLS, load_cards
from bot.learned import Encoder
from recording.brain_data import Examples, build_vocab, read, split, video
from recording.eval_brain import evaluate, random_legal, rule
from recording.train_brain import train

CARDS = load_cards()
UP = {t: "up" for t in ("enemy_left", "enemy_king", "enemy_right", "friendly_left", "friendly_king", "friendly_right")}


def lesson(kind, t, hand, elixir, card=None, slot=None, tile=None, units=()):
    return {"kind": kind, "t": t, "t_battle": t, "card": card, "slot": slot, "tile": tile, "tag": None, "hand": hand,
            "next": "Arrows", "elixir": elixir, "towers": UP, "units": [list(u) for u in units], "img": "img/0000.jpg"}


def write(root, clip, lessons):
    (Path(root) / clip).mkdir(parents=True)
    (Path(root) / clip / "lessons.jsonl").write_text("\n".join(json.dumps(x) for x in lessons) + "\n")


def test_lessons_are_read_by_clip_and_split_by_video():
    with tempfile.TemporaryDirectory() as d:
        write(d, "Chan_abc_m02", [lesson("wait", 5.0, ["Knight"] * 4, 3.0), lesson("wait", 1.0, ["Knight"] * 4, 3.0)])
        write(d, "Chan_abc_m01", [lesson("wait", 9.0, ["Knight"] * 4, 3.0)])
        write(d, "Chan_abc_m03.part", [lesson("wait", 2.0, ["Knight"] * 4, 3.0)])  # a killed run's leftovers
        got = read(d)
        want = [("Chan_abc_m01", 9.0), ("Chan_abc_m02", 1.0), ("Chan_abc_m02", 5.0)]
        assert [(x["clip"], x["t"]) for x in got] == want, got
    assert video("Chan_abc_m12") == "Chan_abc" and split("Chan_abc_m01") == split("Chan_abc_m09")  # one video, one side
    sides = [split(f"Video{i}_m01") for i in range(1000)]
    assert 0.7 < sides.count("train") / 1000 < 0.9 and sides.count("test") > 50 and sides.count("val") > 50


def test_examples_label_the_slot_and_tile_and_drop_plays_whose_slot_holds_another_card():
    lessons = [lesson("wait", 1.0, ["Knight", "Giant", "Minions", "Cannon"], 2.0),
               lesson("play", 2.0, ["Knight", "Giant", "Minions", "Cannon"], 9.0, "Giant", 2, [4, 20],
                      units=[("Minions", 3, 20, False)]),
               lesson("play", 3.0, ["Knight", "Giant", "Minions", "Cannon"], 9.0, "Minions", 3, None),
               # the Fireball play below says slot 1, which holds a Knight
               lesson("play", 4.0, ["Knight", "Giant", "Minions", "Cannon"], 9.0, "Fireball", 1, [5, 5])]
    for x in lessons:
        x["clip"] = "C_m01"
    vocab = build_vocab(lessons)
    assert vocab[0] == "<unk>" and {"Knight", "Giant", "Minions", "Cannon", "Fireball", "Arrows"} <= set(vocab)
    ex = Examples(lessons, Encoder(vocab, CARDS), CARDS)
    assert len(ex) == 3  # the Fireball play's slot held a Knight: left out
    wait, giant, minions = ex[0], ex[1], ex[2]
    assert wait["choice"] == 0 and wait["tile"] == -1 and wait["card"] == 0
    assert giant["choice"] == 2 and giant["tile"] == 20 * COLS + 4 and giant["card"] == vocab.index("Giant")
    assert giant["tile_mask"][20, 4] and not giant["tile_mask"][5, 4]  # a troop: our half only
    assert minions["choice"] == 3 and minions["tile"] == -1  # a play without a tile still teaches the choice


def test_a_play_read_just_before_its_elixir_arrived_keeps_its_slot_allowed():
    # pros drag a card as the elixir comes in: 15% of plays read 1-2 elixir short of the card's cost. The played
    # slot must stay open or its label sits under a masked logit and the loss explodes (seen: val loss 1e8)
    x = lesson("play", 2.0, ["Knight", "Giant", "Minions", "Cannon"], 2.0, "Giant", 2, [4, 27])  # Giant costs 5
    x["clip"] = "C_m01"
    vocab = build_vocab([x])
    item = Examples([x], Encoder(vocab, CARDS), CARDS)[0]
    assert list(item["playable"]) == [False, True, False, False], item["playable"]  # only the played slot opens
    assert item["tile_mask"][27, 4]


def test_training_learns_when_to_wait_and_where_the_giant_goes():
    hand = ["Knight", "Giant", "Minions", "Cannon"]
    lessons = []
    for i in range(32):
        lessons.append(lesson("wait", float(i), hand, 1.0 + (i % 3) * 0.3))  # little elixir: wait
        # plenty of elixir: the Giant at the back left
        lessons.append(lesson("play", i + 0.5, hand, 8.0 + (i % 3) * 0.5, "Giant", 2, [4, 27]))
    for x in lessons:
        x["clip"] = "C_m01"
    vocab = build_vocab(lessons)
    ex = Examples(lessons, Encoder(vocab, CARDS), CARDS)
    net, m = train(ex, ex, vocab, epochs=40, batch=16, lr=3e-3, say=lambda *a: None)
    assert m["val_choice"] == 1.0 and m["val_tile"] == 1.0, m


def test_offline_test_scores_a_perfect_player_a_random_one_and_the_rule_brain():
    hand = ["Knight", "Giant", "Minions", "Arrows"]
    lessons = [lesson("wait", 1.0, hand, 2.0), lesson("play", 2.0, hand, 9.0, "Giant", 2, [3, 27]),
               lesson("play", 3.0, hand, 9.0, "Knight", 1, [14, 22], units=[("Minions", 14, 20, False)])]
    for x in lessons:
        x["clip"] = "C_m01"
    perfect = evaluate(lessons, lambda x, force: (0, None) if x["kind"] == "wait" and not force
                       else (x["slot"] or 1, tuple(x["tile"] or (0, 0))))
    assert perfect["card"] == perfect["wait"] == perfect["play"] == perfect["card_tile1"] == 1.0, perfect
    assert perfect["plays"] == 2 and perfect["starter_card"] == 1.0  # Giant and Knight are starter-deck cards
    two_off = lambda x, force: (x["slot"] or 1, ((x["tile"] or (0, 0))[0] + 2, (x["tile"] or (0, 0))[1]))  # noqa
    off = evaluate(lessons, two_off)
    assert off["card"] == 1.0 and off["card_tile1"] == 0.0 and off["card_tile2"] == 1.0, off
    assert off["wait"] == 0.0 and off["play"] == 1.0  # never waits
    # a brain that always waits unless forced still gets its card choice scored: timing and card are apart
    shy = lambda x, force: (x["slot"], tuple(x["tile"])) if force and x["kind"] == "play" else (0, None)  # noqa
    m = evaluate(lessons, shy)
    assert m["card"] == 1.0 and m["play"] == 0.0 and m["wait"] == 1.0, m
    for predict in (random_legal(CARDS), rule(CARDS)):
        m = evaluate(lessons, predict)
        assert 0.0 <= m["card"] <= 1.0 and m["plays"] == 2 and m["waits"] == 1, m


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
