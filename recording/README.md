# Gameplay footage

Download no-facecam gameplay from YouTube, then cut each video into one MP4 per match for `src.main`.
Only files already on disk are read; nothing here touches the game.

## 1. Download

```bash
pip install -U "yt-dlp[default]"   # [default] adds yt-dlp-ejs, which solves YouTube's JavaScript challenge
yt-dlp -i --js-runtimes node --sleep-interval 3 --max-sleep-interval 8 -f "bv*" -S "res:720,vcodec:h264" \
  --restrict-filenames --download-archive data/youtube/archive.txt \
  -o "data/youtube/%(channel,uploader|unknown)s_%(id)s.%(ext)s" "https://www.youtube.com/@ryleycr1/videos"
```

Video only (the pipeline never uses audio), 720p class (frames are shrunk to 540 px wide anyway), H.264 where offered.
`archive.txt` makes re-runs skip finished videos; a stopped run resumes its `.part` file.
Without `--js-runtimes node` and yt-dlp-ejs, YouTube only serves a client that returns HTTP 403 after 10 MB.

## 2. Split

```bash
uv run python -m recording.split_matches --dry-run          # list the matches in every data/youtube video
uv run python -m recording.split_matches                    # -> data/matches/<video>_m01.mp4, _m02.mp4 ...
uv run python -m recording.split_matches path/to/video.mp4  # one file (phone recordings work too)
```

A frame counts as in a match when the card panel is on screen (elixir bar + the magenta cost drops on the cards).
A new match starts after 1.25 s without it (menus, VS, result screens, editor transitions) or where the opponent's
name, clan and trophies at the top change (edits that cut straight into the next match). Clips are stream copies:
they start on the first keyframe inside the match, so a few seconds of its start can be lost, never the previous
match gained.

Known limits:
- Landscape videos (game in a strip between overlays) are skipped.
- Chaos mode pauses every minute for a modifier pick, so its matches come out as ~1 min pieces.
- Replays: the opponent's cycling hand sits at the top and occasionally splits a match in two.
- A span longer than any match (5:20) gets a second look: it is split where the opponent's name changes most, even if
  weakly. Back-to-back matches against the same opponent can't be told apart that way and stay merged.
- A "longer than a match" line means two matches are still merged; check that video's matches by eye.

## 3. Check the framing once per channel

Every channel records on a different phone shape. Calibrate one clip per channel:

```bash
uv run python -m src.main data/matches/<clip>.mp4 --calibrate
```

Open `out/<clip>_calibration.png`: the boxes must sit on the hand, next card and elixir bar. If not, make a settings
file for that layout and pass it with `--config` (main README, step 2).

Tests: `uv run python -m recording.test_split_matches`
