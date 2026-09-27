# Clash AI

Reconstructs Clash Royale game state from **recorded** gameplay video: hand, next card, elixir, units, towers,
lane pressure, events, recommendations. It only reads video files. It never touches a live client, sends input or
connects to an account.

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
5. **Units**, once cards work:
   ```bash
   uv run python -m src.capture.frame_extractor data/raw_videos --every 1.0
   uv run python -m src.training.dataset_builder label-units
   uv run python -m src.training.dataset_builder units
   uv run python -m src.training.train_units
   ```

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
