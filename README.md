# Clash AI

Reconstructs Clash Royale game state from gameplay video (hand, next card, elixir, units, towers, lane pressure,
events, recommendations), and a bot (`bot/`) that plays in BlueStacks with it: it reads the emulator window and taps
through adb. The bot is for a private server, Training Camp and friendly battles, not the official ladder. It never
logs in: you open the game yourself.

## Bot (BlueStacks)

BlueStacks in portrait (1440x2560), ADB on (Settings > Advanced), the game open on the main menu. Keep the window
open (it may be behind others, not minimised).

```bash
.venv/Scripts/python.exe -m bot.screen             # check: captures the game window, prints the frame rate
.venv/Scripts/python.exe -m bot.loop --watch       # shows what it reads and would tap; never taps
.venv/Scripts/python.exe -m bot.loop --matches 3   # 3 matches with the guarded brain (the learned brain, but a tank always gets the Mini P.E.K.K.A and a swarm the spell); F12 stops it
.venv/Scripts/python.exe -m bot.loop --matches 3 --brain learned  # the learned brain alone (8-7; guarded 9-6, 2026-09-30)
.venv/Scripts/python.exe -m bot.loop --matches 3 --brain rules    # the deck's rule brain instead (7-8; learned 9-4, 2026-09-29)
.venv/Scripts/python.exe -m bot.loop --matches 3 --brain hybrid   # rules say when, the learned brain what and where
.venv/Scripts/python.exe -m bot.loop --matches 3 --deck logbait   # Log Bait set in the game (default: giant)
.venv/Scripts/python.exe -m bot.loop --stats       # win rate per day and all time
.venv/Scripts/python.exe -m bot.scorecard --since "2026-09-30 14:13"  # per brain: when our first tower fell, what our spells caught, elixir wasted, time to answer a push
```

After every match it prints the result and the win rate (this run and all time). Results are kept in
`data/bot_matches/results.csv` under the brain's label (`giant-v2` for the current Giant rules, `logbait`,
`hybrid-giant-v2`, `learned-giant`, `guarded-giant-v2`), so each version keeps its own win rate; each row has its result screen in
`data/bot_matches/results/` to check by eye. The winner is read from where "WINNER!" sits (over our banner or the
opponent's); `unknown` (a draw, or the screen was missed) is left out of the rate.

Battles are saved to `data/bot_matches/`, each with the plays the bot made next to it (`bot_<time>.jsonl`: frame,
time, slot, card, tile, elixir, and `theirs`: the opponent's elixir as the bot counts it from their deploy clocks,
an estimate: high when it missed a play, low when their cards cost less than 3.5 on average; their clock is red and
ours blue, so `--watch` and a hand-played match count right too; `--watch` shows it on a line of its own,
`theirs ~`). Unknown screens between matches are never tapped: tap through them yourself when it
asks; their screenshots land in `data/bot_matches/unknown/` to be added to `bot/templates/screens.yaml`. Closing
BlueStacks stops the run.

```bash
.venv/Scripts/python.exe -m recording.review_matches               # the recordings read again: wins against losses
.venv/Scripts/python.exe -m recording.review_matches --deck giant-v2
```
Per match (`data/bot_matches/review.csv`): elixir wasted at 10, plays a minute, seconds to answer an attack, when
the first tower fell and when the first was taken; then the medians for wins and for losses.

Lessons for its learned brain (M2), from the match clips: every play the recording player made (card, tile) with
what they saw just before it.

```bash
.venv/Scripts/python.exe -m recording.lessons --jobs 4    # data/matches -> data/plays/<clip>/ (hours; resumable)
.venv/Scripts/python.exe -m recording.lessons --summary   # plays, share with a tile, per starter card
.venv/Scripts/python.exe -m recording.lesson_sheet        # quality gate: 50 random plays drawn on their clips
.venv/Scripts/python.exe -m recording.lesson_sheet --match Mohamed_Light   # one channel's clips only
```

## Setup

```bash
py install 3.12              # signed python.org build: Windows App Control blocks uv's own venv launcher
py -V:3.12 -m venv .venv
uv sync                      # installs into that venv; CUDA 12.8 torch (needed for RTX 50xx)
uv run python -m tests.test_smoke
```

## Workflow (cards first, troops last)

1. **Record** a match in portrait and drop the MP4 into `data/raw_videos/`. For YouTube gameplay (downloading, then
   splitting compilations into one MP4 per match) see [recording/README.md](recording/README.md).
2. **Calibrate** the screen layout for your device:
   `uv run python -m src.main data/raw_videos/game.mp4 --calibrate`
   Open `out/game_calibration.png`, then edit the boxes in `src/config/settings.yaml` until they sit on the hand
   slots, next card and elixir bar. The arena's vertical position is found automatically from the river.
   The shipped settings fit 1080x2340 **replays**, which show both players' hands and elixir. Live battles hide the
   opponent's panel and use a different layout: for those, delete `ui.enemy` and recalibrate `ui.friendly`
   (keep one settings file per layout and pick it with `--config`).
3. **Cards**: collect, label, train
   ```bash
   uv run python -m src.training.dataset_builder label-cards data/raw_videos
   #   look at data/cards/_unsorted/overview_*.png, write each group's card name in data/cards/_unsorted/names.txt
   uv run python -m src.training.dataset_builder apply-names
   uv run python -m src.training.dataset_builder cards
   uv run python -m src.training.train_cards
   uv run python -m src.training.dataset_builder group-cards   # the model now sorts leftovers + greyed-out crops
   ```
   Greyed-out cards (not enough elixir) wait in `_unsorted/_greyed/` until a model exists: their faded art groups
   badly by look, and training already adds greyed-out copies of every card.
4. **Run**: `uv run python -m src.main data/raw_videos/game.mp4` writes
   `out/game.jsonl` (one state per analysed frame), `out/game_events.json` and `out/game_annotated.mp4`.
   Step through the annotated video with `uv run python -m src.visualization.replay_viewer out/game_annotated.mp4`.
5. **Units** (troops, buildings, spells, towers on the arena) and whose they are, from wty-yy's
   [Clash-Royale-Detection-Dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) (MIT, 6,939
   hand-labelled frames, 201 classes, each box flagged ours/theirs). Clone it to `data/detection/` (~640 MB), then:
   ```bash
   .venv/Scripts/python.exe -m src.training.units_dataset      # -> data/datasets/units (YOLO layout), data/datasets/sides (crops)
   .venv/Scripts/python.exe -m src.training.train_units        # -> models/units/best.pt (hours; resumable)
   .venv/Scripts/python.exe -m src.training.train_cards --data data/datasets/sides --out models/sides/best.pt --imgsz 48 --project runs/sides
   ```
   To label your own frames instead: `dataset_builder label-units` then `dataset_builder units`.
   On BlueStacks the dataset model misnames most troops (Knight as Ice Golem, Minions as Ice Golem). The bot's own
   matches label them: every play it makes is logged with its tile, and the troop stands still over its deploy
   clock for a second and a half before it walks.
   ```bash
   .venv/Scripts/python.exe -m recording.bluestacks_units --walk --weights models/units/best.pt --out data/datasets/units_bs   # play logs -> labelled frames (+ sheet.png to check by eye); a fresh folder
   .venv/Scripts/python.exe -m src.training.train_units --model models/units/best.pt --data data/datasets/units_bs/data.yaml --epochs 15 --keep last --project runs/units_bs --out models/units/bluestacks.pt --export ""
   .venv/Scripts/python.exe -m recording.units_check --weights models/units/best.pt models/units/bluestacks.pt   # on held-out matches: found / ours / name at our plays, theirs at their deploys; the clocks from --reference (the dataset model) for every weights
   .venv/Scripts/python.exe -m recording.bluestacks_units --sides --out data/datasets/units_bs   # side crops from that build: the troops walking off their clocks 1.5 s later, ours from our labels, theirs from their red clocks -> data/datasets/sides_bs
   ```
   `--walk` labels each troop at the first look after its clock went, walking, as the check and the live eyes see
   it; without it, over its clock, the labels look cleaner by eye but the detector reads worse (name 0.56 against
   0.65 on the same held-out frames). Train with the trainer's own optimizer (AdamW at 0.00005 here), as the shipped
   fine-tune was: `--lr0` switches to SGD, which did no better. `settings_bluestacks.yaml` points at
   `bluestacks.pt` (the last epoch: the trainer's own pick goes by the pseudo-labelled towers); the YouTube layouts
   keep the dataset model. The side model stays the dataset's: no
   side model fine-tuned on these frames has read both sides right 85% of the time yet (the check's `theirs` line;
   `docs/superpowers/plans/2026-09-30-their-troops.md`).

## What needs data

| Piece | Without trained models | Target |
| --- | --- | --- |
| Video reading, arena calibration, UI crops | works | |
| Elixir (OpenCV bar reading) | works, check the HSV range on your recording | < 0.5 error |
| Tower up/destroyed (patch comparison) | works | |
| Opponent's elixir (replays) | works | < 0.5 error |
| Hand + next card and card-played events, both players on replays | needs `models/cards/best.pt` | > 95% top-1 |
| Units, tracking, team, enemy plays, bridge/tower events, lane pressure | needs `models/units/best.pt` | > 0.85 mAP50 |
| Rule engine | runs on whatever the state holds | |

## Layout

`src/capture` video + frame extraction · `src/vision` UI regions, arena calibration, cards, elixir, units, towers ·
`src/tracking` ByteTrack + per-track memory (team, spawn, death) · `src/game` state, events, lane pressure ·
`src/advisor` rules · `src/visualization` overlay + replay viewer · `src/training` dataset tools + training.
All positions after the UI stage are arena-normalized: `x, y` in 0..1, `y = 0` enemy king, `y = 1` ours, river at 0.5.
