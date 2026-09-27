"""Watch a Clash Royale recording and reconstruct the game state. Offline video analysis only.

    python -m src.main data/raw_videos/game.mp4              # -> out/game.jsonl, out/game_events.json,
                                                             #    out/game_annotated.mp4
    python -m src.main data/raw_videos/game.mp4 --calibrate  # -> out/game_calibration.png: check the UI boxes
    python -m src.main data/raw_videos                       # every match in the folder, one output set each
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rich import print
from tqdm import tqdm

from src.advisor.rule_engine import RuleEngine
from src.capture.frame_extractor import find_videos
from src.capture.video_reader import VideoReader
from src.config import SETTINGS_PATH, load_settings, settings_for
from src.game.event_detector import EventDetector
from src.game.lane_pressure import lane_pressure
from src.game.state import GameState
from src.tracking.bytetrack_wrapper import ByteTrackWrapper
from src.tracking.state_tracker import StateTracker
from src.vision.card_detector import CardDetector
from src.vision.elixir_detector import ElixirDetector
from src.vision.tower_detector import TowerDetector
from src.vision.ui_regions import ArenaCalibration, UIRegions
from src.vision.unit_detector import UnitDetector
from src.visualization.overlay import draw_calibration, draw_state


def sample_frames(reader, n=12):
    """n frames spread over the video (skips intro/outro screens), then rewinds the reader."""
    frames = []
    for t in np.linspace(0, reader.duration, n + 2)[1:-1]:
        reader.seek(t=t)
        if (f := reader.get_frame()) is not None:
            frames.append(f)
    reader.seek(frame=0)
    return frames


def observe(tracked, names, arena, shape):
    """Tracked pixel detections -> [(id, type, x, y, bbox)] in arena coords. Drops towers and anything off-arena."""
    obs = []
    if not len(tracked):
        return obs
    for xyxy, cls, tid in zip(tracked.xyxy, tracked.class_id, tracked.tracker_id):
        x1, y1, x2, y2 = map(float, xyxy)  # numpy float32 isn't JSON-serializable
        unit_type = names[int(cls)]
        (ax1, ay1), (ax2, ay2) = arena.to_arena(x1, y1, shape), arena.to_arena(x2, y2, shape)
        x, y = (ax1 + ax2) / 2, (ay1 + ay2) / 2
        if unit_type != "tower" and 0 <= x <= 1 and 0 <= y <= 1:  # towers are fixed; tower_detector covers them
            obs.append((int(tid), unit_type, x, y, (ax1, ay1, ax2, ay2)))
    return obs


def calibrate(video, cfg, out_dir, settings_path=SETTINGS_PATH):
    with VideoReader(video, cfg["video"]["process_width"]) as reader:
        frames = sample_frames(reader)
    if not frames:
        raise SystemExit(f"no readable frames in {video}")
    ui, arena = UIRegions(cfg["ui"]), ArenaCalibration(cfg["arena"])
    found = arena.calibrate(frames)
    frame = frames[len(frames) // 2]
    path = Path(out_dir) / f"{Path(video).stem}_calibration.png"
    cv2.imwrite(str(path), draw_calibration(frame, ui, arena))
    elixir = {team: ElixirDetector(cfg["ui"]).estimate(ui.get_elixir_region(frame, team)) for team in ui.teams}
    print(f"river {'found' if found else '[red]not found[/red] (config box kept)'}, "
          f"arena y {arena.top:.3f}-{arena.bottom:.3f}, elixir on this frame {elixir}")
    print(f"-> {path}  (edit {settings_path} until the boxes sit on the UI)")


def run(video, cfg, out_dir="out", annotate=True, show=False):
    video, out_dir = Path(video), Path(out_dir)
    reader = VideoReader(video, cfg["video"]["process_width"])
    step = cfg["video"]["frame_step"]
    ui, arena = UIRegions(cfg["ui"]), ArenaCalibration(cfg["arena"])
    if not arena.calibrate(sample_frames(reader)):
        print("[yellow]river not found; using the configured arena box[/yellow]")

    models = cfg["models"]
    cards = CardDetector(models["cards"], models["card_min_conf"])
    units = UnitDetector(models["units"], models["unit_min_conf"])
    for name, detector in (("cards", cards), ("units", units)):
        if detector.model is None:
            print(f"[yellow]no model at {models[name]}: {name} stay empty until you train one[/yellow]")
    elixir = ElixirDetector(cfg["ui"])
    lost = cfg["tracking"]["lost_seconds"]
    tracker, tracks = ByteTrackWrapper(reader.fps / step, lost, models["track_min_conf"]), StateTracker(lost)
    towers = TowerDetector(arena, cfg["arena"], cfg["ui"])
    events = EventDetector(cfg["events"], arena.towers, ui.teams)
    advisor = RuleEngine(cfg["advisor"])

    writer = None
    with open(out_dir / f"{video.stem}.jsonl", "w", encoding="utf-8") as states_out:
        for frame, t in tqdm(reader.frames(step), total=reader.count(step), desc=video.name):
            labels = [label for label, _ in cards.classify([c for team in ui.teams for c in ui.get_card_regions(frame, team)])]
            new_events = []
            for i, team in enumerate(ui.teams):
                new_events += events.on_hand(t, labels[5 * i:5 * i + 5], team)

            tracked = tracker.update(units.detect(frame), t)
            spawned, crossed, died = tracks.update(t, observe(tracked, units.names, arena, frame.shape))
            alive = [tr.to_dict() for tr in tracks.tracks.values()]
            new_events += events.on_tracks(t, spawned, crossed, died, tracks.tracks.values())
            tower_status = towers.update(frame, t)
            new_events += events.on_towers(t, tower_status, towers.fell_at)

            enemy = [u for u in alive if u["team"] == "enemy"]
            ours, theirs = events.hands["friendly"], events.hands.get("enemy")
            state = GameState(
                timestamp=round(t, 3), hand=list(ours.cards), next_card=ours.next_card,
                elixir=elixir.estimate(ui.get_elixir_region(frame)),
                enemy_hand=list(theirs.cards) if theirs else None, enemy_next_card=theirs.next_card if theirs else None,
                enemy_elixir=elixir.estimate(ui.get_elixir_region(frame, "enemy")) if theirs else None,
                friendly_units=[u for u in alive if u["team"] == "friendly"], enemy_units=enemy,
                towers=tower_status,
                tower_pressure=lane_pressure(enemy, cfg["units"]["value"], cfg["pressure"]["levels"]),
                events=new_events)
            state.recommendations = advisor.evaluate(state)
            states_out.write(json.dumps(state.to_dict()) + "\n")

            if annotate or show:
                img = draw_state(frame, state, arena, [e for e in events.log if t - e["time"] < 3][-6:])
                if annotate:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), reader.fps / step,
                                                 (img.shape[1], img.shape[0]))
                    writer.write(img)
                if show:
                    cv2.imshow("clash_ai", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    reader.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    (out_dir / f"{video.stem}_events.json").write_text(json.dumps(events.log, indent=1), encoding="utf-8")
    return events.log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="video files and/or folders of videos")
    ap.add_argument("--config", help="settings file; default: per clip from src/config/layouts.yaml")
    ap.add_argument("--out", default="out")
    ap.add_argument("--calibrate", action="store_true", help="only draw the UI/arena boxes on a sample frame")
    ap.add_argument("--no-video", action="store_true", help="skip writing the annotated MP4")
    ap.add_argument("--show", action="store_true", help="live preview window (q quits)")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    videos = [v for src in args.videos for v in find_videos(src)]
    if not videos:
        raise SystemExit(f"no videos found in {args.videos}")
    for video in videos:
        path = args.config or settings_for(video)
        if path is None:
            print(f"{video.name}: skipped, its channel never shows the hand (src/config/layouts.yaml)")
            continue
        cfg = load_settings(path)
        if args.calibrate:
            calibrate(video, cfg, args.out, path)
        else:
            log = run(video, cfg, args.out, annotate=not args.no_video, show=args.show)
            print(f"{video.name}: {len(log)} events -> {args.out}/")


if __name__ == "__main__":
    main()
