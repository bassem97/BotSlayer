"""Checks on synthetic frames with known answers. Run: python -m tests.test_smoke"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.advisor.rule_engine import RuleEngine
from src.capture.video_reader import VideoReader
from src.config import load_settings
from src.game.event_detector import EventDetector
from src.game.lane_pressure import lane_pressure
from src.game.state import GameState
from src.main import run
from src.tracking.state_tracker import StateTracker
from src.training.dataset_builder import apply_names
from src.vision.elixir_detector import ElixirDetector
from src.vision.tower_detector import TowerDetector
from src.vision.ui_regions import ArenaCalibration, UIRegions, crop

CFG = load_settings()
W, H = 540, 960
BOX = (0.1, 0.1, 0.2, 0.2)


def synth_frame(elixir=5.0, river_y=0.45, index=0, river=(230, 180, 60)):
    """Arena mirrored about a river of colour `river`, a card panel and both elixir bars: ours at `elixir`, the
    opponent's at 10 - elixir."""
    rng = np.random.default_rng(0)  # same texture every frame, like a static arena
    y = round(river_y * H)
    texture = rng.integers(0, 40, (H, W, 1), np.uint8)
    n = min(y, H - y)
    texture[y:y + n] = texture[y - n:y][::-1]  # like a real arena, the two halves mirror across the river
    f = cv2.add(np.full((H, W, 3), (60, 140, 60), np.uint8), np.repeat(texture, 3, 2))
    f[y - 10:y + 10] = river
    for bx in CFG["arena"]["bridges_x"]:
        f[y - 12:y + 12, round(bx * W) - 30:round(bx * W) + 30] = (90, 110, 140)  # wooden bridges
    for x1, _, x2, y2 in CFG["ui"]["friendly"]["hand"]:  # magenta cost drop at the foot of each card
        cv2.circle(f, (round((x1 + x2) / 2 * W), round(y2 * H) - 12), 12, (230, 50, 210), -1)
    for team, value in (("friendly", elixir), ("enemy", 10 - elixir)):
        x1, y1, x2, y2 = CFG["ui"][team]["elixir"]
        cv2.circle(f, (round(x1 * W) - 20, round((y1 + y2) / 2 * H)), 16, (230, 50, 210), -1)  # the big elixir drop
        bar = f[round(y1 * H):round(y2 * H), round(x1 * W):round(x2 * W)]
        bar[:] = (40, 20, 40)
        bar[:, :round(bar.shape[1] * value / 10)] = (230, 50, 210)  # magenta fill
        for k in range(1, 10):
            bar[:, round(bar.shape[1] * k / 10)] = (20, 10, 20)  # segment dividers
    f[:40, :40] = index * 10  # frame index, readable after compression
    return f


def write_video(path, frames, fps=10):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        out.write(f)
    out.release()


def test_video_reader():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "v.mp4"
        write_video(path, [synth_frame(index=i) for i in range(20)])
        with VideoReader(path) as r:
            assert (r.fps, r.frame_count) == (10, 20)
            got = [(r.index, round(t, 2), int(f[20, 20, 0])) for f, t in r.frames(step=3)]
            assert [g[:2] for g in got] == [(i, i / 10) for i in range(0, 20, 3)], got
            assert all(abs(v - i * 10) <= 5 for i, _, v in got), got
            r.seek(frame=7)
            f = r.get_frame()
            assert (r.index, round(r.timestamp, 2)) == (7, 0.7) and abs(int(f[20, 20, 0]) - 70) <= 5
        with VideoReader(path, width=270) as r:
            assert r.get_frame().shape == (480, 270, 3)


def test_arena_calibration():
    """The river is found from the arena's mirrored shapes, whatever colour the map paints it."""
    _, top, _, bottom = CFG["arena"]["box"]
    river_y = (top + bottom) / 2 + 0.04  # the video is cropped a little differently from the settings
    for river in ((230, 180, 60), (200, 60, 230), (60, 140, 60)):  # teal water, pink river, same colour as the ground
        arena = ArenaCalibration(CFG["arena"])
        assert arena.calibrate([synth_frame(river_y=river_y, river=river)]), river
        assert abs((arena.top + arena.bottom) / 2 - river_y) < 0.01, (river, arena.top, arena.bottom)
    x, y = arena.to_arena(*arena.to_pixels(0.3, 0.7, (H, W)), (H, W))
    assert abs(x - 0.3) < 0.01 and abs(y - 0.7) < 0.01
    assert not ArenaCalibration(CFG["arena"]).calibrate([np.zeros((H, W, 3), np.uint8)])
    # The river sits at a fixed place per layout: a mirror axis far from it is a tower row, not the river.
    assert not ArenaCalibration(CFG["arena"]).calibrate([synth_frame(river_y=(top + bottom) / 2 - 0.12)])


def test_crop_keeps_to_the_frame():
    f = np.arange(100 * 50 * 3, dtype=np.uint8).reshape(100, 50, 3)
    assert crop(f, (-0.2, -0.1, 0.5, 0.5)).shape == (50, 25, 3)  # a box above/left of the frame: its visible part
    assert (crop(f, (-0.2, -0.1, 0.5, 0.5)) == f[:50, :25]).all()


def test_towers_wait_for_card_panel():
    """Tower references come from the first frame with the card panel, not a loading or VS screen showing the arena."""
    towers = TowerDetector(ArenaCalibration(CFG["arena"]), CFG["arena"], CFG["ui"])
    loading = synth_frame()
    loading[round(0.8 * H):] = 0
    assert set(towers.update(loading, 0.0).values()) == {"unknown"}
    assert set(towers.update(synth_frame(), 0.5).values()) == {"up"}


def test_a_king_that_wakes_up_stays_up_while_a_princess_tower_falls():
    """A princess tower down wakes their king (its cannon turns, its look changes for good): on 2026-10-02 that read
    the king as destroyed, and the Finisher left it at 52 HP with a Fireball in hand. A king's fall ends the battle,
    so a king never reads destroyed: its reference is taken again."""
    arena = ArenaCalibration(CFG["arena"])
    towers = TowerDetector(arena, CFG["arena"], CFG["ui"])
    f = synth_frame()
    towers.update(f, 0.0)
    changed = f.copy()
    rng = np.random.default_rng(1)
    for name in ("enemy_king", "enemy_left"):  # a new look at both: the king awake, the princess tower rubble
        (x, y), (pw, ph) = arena.towers[name], CFG["arena"]["tower_patch"]
        (x1, y1), (x2, y2) = (arena.to_pixels(x + s * pw / 2, y + s * ph / 2, f.shape) for s in (-1, 1))
        changed[y1:y2, x1:x2] = rng.integers(0, 255, (y2 - y1, x2 - x1, 3), np.uint8)
    for t in range(40, 60):
        status = towers.update(changed, float(t))
    assert status["enemy_left"] == "destroyed" and status["enemy_king"] == "up", status


def test_a_tower_outside_the_frame_stays_unknown():
    """Videos cut to the game by crop_game can lose the enemy king's tower above the frame."""
    arena_cfg = {**CFG["arena"], "box": [0.0, -0.2, 1.0, 0.8]}
    towers = TowerDetector(ArenaCalibration(arena_cfg), arena_cfg, CFG["ui"])
    status = towers.update(synth_frame(), 0.5)
    assert status["enemy_king"] == "unknown" and status["friendly_king"] == "up", status


def test_elixir():
    ui, det = UIRegions(CFG["ui"]), ElixirDetector(CFG["ui"])
    for e in np.arange(0, 10.01, 0.3):
        frame = synth_frame(elixir=e)
        est, enemy = det.estimate(ui.get_elixir_region(frame)), det.estimate(ui.get_elixir_region(frame, "enemy"))
        assert abs(est - e) < 0.5 and abs(enemy - (10 - e)) < 0.5, (e, est, enemy)


def test_elixir_number_on_bar():
    """Live battles draw the elixir count over the bar's left end: that gap must not end the fill."""
    bar = np.full((10, 376, 3), (40, 20, 40), np.uint8)
    bar[:, :236] = (230, 50, 210)  # 6.3 elixir
    bar[:, 8:23] = (255, 255, 255)  # the digit
    assert ElixirDetector(CFG["ui"]).estimate(bar) < 1  # without the setting the digit reads as the fill's end
    assert abs(ElixirDetector({**CFG["ui"], "elixir_number": 0.07}).estimate(bar) - 6.3) < 0.2


def test_card_played_from_hand_change():
    ev = EventDetector(CFG["events"], ArenaCalibration(CFG["arena"]).towers)
    start = ["Knight", "Fireball", "Skeletons", "Musketeer", "Valkyrie"]
    for i in range(3):
        assert ev.on_hand(i, start) == []  # first fill of the hand is not a play
    hand = ev.hands["friendly"]
    assert hand.cards == start[:4] and hand.next_card == "Valkyrie"
    ev.on_hand(3, ["Knight", None, "Skeletons", "Musketeer", "Valkyrie"])  # card-play animation
    after = ["Knight", "Valkyrie", "Skeletons", "Musketeer", "Hog Rider"]
    events = [e for k in range(3) for e in ev.on_hand(4 + k, after)]
    assert [e["event"] for e in events] == ["friendly_played_fireball"], events
    misread = ["Knight", "Valkyrie", "Goblins", "Musketeer", "Hog Rider"]
    for k in range(3):
        ev.on_hand(10 + k, misread)  # steady misread, not the next card: corrected, not played
    assert hand.cards[2] == "Goblins" and len(ev.log) == 1


def test_enemy_hand_replaces_spawn_guessing():
    ev = EventDetector(CFG["events"], ArenaCalibration(CFG["arena"]).towers, ["friendly", "enemy"])
    for k in range(3):
        ev.on_hand(k, ["Giant", "Zap", "Minions", "Archers", "Hog Rider"], "enemy")
    events = [e for k in range(3) for e in ev.on_hand(3 + k, ["Hog Rider", "Zap", "Minions", "Archers", "Giant"], "enemy")]
    assert [e["event"] for e in events] == ["enemy_played_giant"], events
    spawned, _, _ = StateTracker().update(6.0, [(1, "tank", 0.5, 0.2, BOX)])
    names = [e["event"] for e in ev.on_tracks(6.0, spawned, [], [], [])]
    assert names == ["enemy_troop_spawned"], names  # no "enemy_played_tank" guess: the hand said Giant


def test_tracks_and_track_events():
    st = StateTracker(lost_seconds=1.0)
    ev = EventDetector(CFG["events"], ArenaCalibration(CFG["arena"]).towers)
    spawned, _, _ = st.update(0.0, [(1, "tank", 0.2, 0.3, BOX), (2, "spell_effect", 0.8, 0.2, BOX)])
    assert {tr.id: tr.team for tr in spawned} == {1: "enemy", 2: "friendly"}  # spells land on the far side
    names = [e["event"] for e in ev.on_tracks(0.0, spawned, [], [], st.tracks.values())]
    assert names == ["enemy_troop_spawned", "friendly_cast_spell", "enemy_played_tank"], names
    _, crossed, _ = st.update(0.5, [(1, "tank", 0.2, 0.75, BOX)])
    assert [tr.id for tr in crossed] == [1]
    names = [e["event"] for e in ev.on_tracks(0.5, [], crossed, [], st.tracks.values())]
    assert names == ["enemy_crossed_bridge", "friendly_tower_attacked"], names
    _, _, died = st.update(2.0, [])
    assert sorted(tr.id for tr in died) == [1, 2] and not st.tracks


def test_pressure_and_rules():
    enemy = [{"type": "tank", "x": 0.2, "y": 0.75, "lane": "left"},
             {"type": "air", "x": 0.25, "y": 0.8, "lane": "left"},
             {"type": "air", "x": 0.27, "y": 0.8, "lane": "left"}]
    pressure = lane_pressure(enemy, CFG["units"]["value"], CFG["pressure"]["levels"])
    assert pressure == {"left": "high", "right": "none"}, pressure
    state = GameState(timestamp=1.0, hand=["Knight", "Fireball", "Zap", "Musketeer"], next_card="Valkyrie",
                      elixir=2.0, friendly_units=[], enemy_units=enemy, towers={}, tower_pressure=pressure)
    recs = RuleEngine(CFG["advisor"]).evaluate(state)
    assert recs == ["Heavy pressure on left: defend now", "Fireball the left cluster", "Wait: elixir below 3"], recs


def test_apply_names():
    with tempfile.TemporaryDirectory() as d:
        unsorted, dest = Path(d) / "_unsorted", Path(d) / "cards"
        for group, n in (("group_000", 2), ("group_001", 1), ("group_002", 1)):
            (unsorted / group).mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(unsorted / group / f"{group}_{i}.png"), np.zeros((4, 4, 3), np.uint8))
        (unsorted / "names.txt").write_text("# header = ignored\ngroup_000 = Barbarian Barrel  # ? guess\n"
                                            "group_001 = skip\ngroup_002 = Barbarian Barrel\n")
        apply_names(unsorted, dest)
        assert len(list((dest / "Barbarian Barrel").glob("*.png"))) == 3  # two groups merged under one name
        assert (unsorted / "group_001").is_dir() and not (unsorted / "group_000").exists()


def test_pipeline_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "game.mp4"
        truth = [min(10.0, i * 0.3) for i in range(30)]
        write_video(video, [synth_frame(elixir=e) for e in truth])
        cfg = {**CFG, "models": {**CFG["models"], "cards": "missing.pt", "units": "missing.pt"}}
        run(video, cfg, d)
        states = [json.loads(line) for line in (Path(d) / "game.jsonl").read_text().splitlines()]
        step = cfg["video"]["frame_step"]
        assert len(states) == len(truth[::step])
        assert all(abs(s["elixir"] - e) < 0.5 for s, e in zip(states, truth[::step]))
        assert all(abs(s["enemy_elixir"] - (10 - e)) < 0.5 for s, e in zip(states, truth[::step]))
        assert states[-1]["towers"]["friendly_king"] == "up"
        assert (Path(d) / "game_annotated.mp4").stat().st_size > 0
        # Live battles hide the opponent's panel: without ui.enemy, only our side is read.
        live = {**cfg, "ui": {k: v for k, v in cfg["ui"].items() if k != "enemy"}}
        run(video, live, d, annotate=False)
        states = [json.loads(line) for line in (Path(d) / "game.jsonl").read_text().splitlines()]
        assert states[-1]["enemy_elixir"] is None and states[-1]["enemy_hand"] is None and states[-1]["elixir"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
