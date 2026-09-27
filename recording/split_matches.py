"""Split long gameplay videos (YouTube compilations, back-to-back replays) into one MP4 per match.

    python -m recording.split_matches                        # data/youtube/* -> data/matches/<name>_m01.mp4 ...
    python -m recording.split_matches video.mp4 --dry-run   # only list the matches found

A frame is in a match when the card panel shows (elixir bar plus the magenta cost drops on the cards): menus, VS,
loading and result screens don't have it, and it looks the same in every arena. Matches split at gaps longer than
--long-gap seconds and wherever the opponent's name, clan and trophies (top of the screen) change, which catches edits
that cut straight into the next match. Cuts are ffmpeg stream copies that start on a keyframe inside the match, so a clip
never opens on the previous one. Portrait video only: landscape videos (game in a strip between overlays) are skipped.
"""
import argparse
import json
import os
import shutil
import subprocess
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.capture.frame_extractor import find_videos
from src.capture.video_reader import VideoReader
from src.config import SETTINGS_PATH, load_settings

# A new opponent changes both the grey levels and the edges (text shapes) of the top band, measured as the mean change
# between the 5 s before and after a point. Either alone misfires: the red glow at overtime changes the grey levels
# only, the opponent's cycling hand in replays mostly the edges. Tuned on one video from each of 29 channels
# (June-Sept 2026): no merged matches, 2 overtime splits, 95% of match time kept. ponytail: Chaos mode's
# per-minute modifier screens change the band too, so those matches come out as ~1 min pieces.
GREY_CHANGE, EDGE_CHANGE = 15.0, 40.0
# No match runs longer than 3:00 + 2:00 overtime + the end screen, so a longer span holds a change the test above
# missed (small opponent names on tall phones dilute it). It is split where the text edges on the left of the band
# (name, clan, trophies) change most, if by at least LONG_EDGE_CHANGE: edges ignore the overtime glow and the left side
# the timer. Real opponent changes scored 30-47 there, overtime starts in a same-opponent series ~15, so such a series
# stays merged (flagged) rather than cut at overtime. On 18 Ryley videos with merged clips: 23 too-long spans -> 5.
MAX_MATCH, LONG_EDGE_CHANGE = 320.0, 20.0


def match_hud_visible(frame, low, high):
    """The card panel is on screen: at least 8% of the rows in the bottom 20% are 4%+ elixir magenta. Measured
    10-100% during matches (elixir bar + card cost drops), under 3% on menus, VS and result screens, purple ones too."""
    h = frame.shape[0]
    rows = cv2.inRange(cv2.cvtColor(frame[round(0.8 * h):], cv2.COLOR_BGR2HSV), low, high).mean(axis=1) / 255
    return (rows >= 0.04).mean() >= 0.08


def banner(frame):
    """Grey thumbnail of the top 10% of the screen: opponent name, clan and trophies, fixed for the whole match."""
    grey = cv2.cvtColor(frame[:round(0.1 * frame.shape[0])], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (180, 33), interpolation=cv2.INTER_AREA).astype(np.float32)


def edges(img):
    return cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))


def peak(score, idx):
    """The strongest of the sorted positions idx: a clean change scores its max on a plateau centred on the change,
    so take the middle of the near-max run around it."""
    members = set(idx)
    i = idx[int(np.argmax(score[idx]))]
    lo = hi = i
    while lo - 1 in members and score[lo - 1] >= 0.9 * score[i]:
        lo -= 1
    while hi + 1 in members and score[hi + 1] >= 0.9 * score[i]:
        hi += 1
    return (lo + hi) // 2


def match_spans(samples, long_gap=1.25, min_len=45.0, window=10):
    """[(start, end)] seconds of each match.

    samples: [(t, in_match, banner)] in time order. In-match samples split where more than long_gap seconds separate
    them, and where the median banner over `window` samples before and after a point differs by more than
    GREY_CHANGE in grey levels and EDGE_CHANGE in edges. Medians ignore short overlays (emotes, editor pop-ups).
    Spans longer than MAX_MATCH are then split where the left-side edges change most; spans shorter than min_len are
    dropped.
    """
    t = np.array([s[0] for s in samples if s[1]])
    if not len(t):
        return []
    b = np.array([s[2] for s in samples if s[1]])
    eb = np.array([edges(x) for x in b])
    gaps = [0, *(np.flatnonzero(np.diff(t) > long_gap) + 1), len(t)]

    def change(x, i, lo, hi):
        return np.abs(np.median(x[max(lo, i - window):i], 0) - np.median(x[i:min(hi, i + window)], 0)).mean()

    left = eb[:, :, :round(0.6 * eb.shape[2])]
    score = np.zeros(len(t))  # 1 = both changes exactly at their threshold
    left_change = np.zeros(len(t))
    for lo, hi in zip(gaps, gaps[1:]):
        for i in range(lo + 1, hi):
            score[i] = min(change(b, i, lo, hi) / GREY_CHANGE, change(eb, i, lo, hi) / EDGE_CHANGE)
            left_change[i] = change(left, i, lo, hi)
    above = np.flatnonzero(score > 1)
    runs = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1) if len(above) else []
    bounds = sorted(set(gaps) | {peak(score, run.tolist()) for run in runs})

    todo, final = list(zip(bounds, bounds[1:])), []
    while todo:
        a, z = todo.pop()
        if z <= a:
            continue
        inner = [i for i in range(a + 1, z) if t[i] - t[a] >= min_len and t[z - 1] - t[i] >= min_len]
        if t[z - 1] - t[a] > MAX_MATCH and inner and left_change[inner].max() >= LONG_EDGE_CHANGE:
            i = peak(left_change, inner)
            todo += [(a, i), (i, z)]
        else:
            final.append((a, z))
    spans = sorted((float(t[a]), float(t[z - 1])) for a, z in final)
    return [(s, e) for s, e in spans if e - s >= min_len]


def find_matches(video, cfg, every=0.5, long_gap=1.25, min_len=45.0, progress=True):
    """[(start, end)] seconds of each match, or None for a landscape video."""
    low, high = (np.array(cfg["ui"][k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
    with VideoReader(video, cfg["video"]["process_width"]) as reader:
        if reader.cap.get(cv2.CAP_PROP_FRAME_WIDTH) > reader.cap.get(cv2.CAP_PROP_FRAME_HEIGHT):
            return None
        step = max(1, round(every * reader.fps))
        samples = [(t, match_hud_visible(f, low, high), banner(f))
                   for f, t in tqdm(reader.frames(step), total=reader.count(step), desc=f"scan {Path(video).name}",
                                    disable=not progress)]
    return match_spans(samples, long_gap, min_len, window=max(3, round(5 / every)))


def keyframes(video):
    """Sorted keyframe times (s) of the first video stream, from packet flags (no decoding). Counted from the stream's
    start like OpenCV and ffmpeg -ss do: raw packet times run ahead by the B-frame delay in some files."""
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=start_time:packet=pts_time,flags", "-of", "json", str(video)],
                                     capture_output=True, text=True, check=True).stdout)
    t0 = float(info["streams"][0].get("start_time", 0))
    return sorted(float(p["pts_time"]) - t0 for p in info["packets"] if "K" in p.get("flags", "") and "pts_time" in p)


def cut(video, start, end, out):
    """Stream-copy [start, end] s of video into out. start must be a keyframe time, or the copy begins earlier.

    The seek aims 0.5 s past the keyframe: with B-frames the demuxer indexes a keyframe up to a few frames later than
    ffprobe reports it, and aiming at it exactly lands on the keyframe before (5 s early on YouTube files). If another
    keyframe falls inside those 0.5 s the clip just starts there, still inside the match; the end is unchanged."""
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start + 0.5:.3f}", "-i", str(video),
                    "-t", f"{end - start - 0.5:.3f}", "-c", "copy", "-avoid_negative_ts", "make_zero", str(out)], check=True)


def clip_bounds(matches, i, keys, pad):
    """Where match i's clip starts and ends. It starts on the first keyframe inside the match: never earlier, as the
    previous match's result screen can sit right before it. It ends up to `pad` s late but a second clear of the next
    match, and 0.1 s early at a direct cut: finishing a stream copy mid-GOP pulls in a frame or two past the end."""
    start, end = matches[i]
    next_start = matches[i + 1][0] if i + 1 < len(matches) else np.inf
    return next((k for k in keys if start <= k < end), start), end + min(pad, max(-0.1, next_start - end - 1.0))


def mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def split_video(video, cfg, args, out):
    """Find and cut one video's matches. Returns (video name, report lines, finished). A failure is reported instead
    of raised, so one bad file doesn't stop a long batch, and is left for the next run."""
    try:
        matches = find_matches(video, cfg, args.every, args.long_gap, args.min_len, progress=args.jobs == 1)
        if matches is None:
            return video.name, [f"{video.name}: landscape, skipped (the game isn't full-frame)"], True
        keys = [] if args.dry_run else keyframes(video)
        lines = [f"{video.name}: {len(matches)} match(es)"]
        for i, (start, end) in enumerate(matches):
            dst = out / f"{video.stem}_m{i + 1:02d}.mp4"
            lines.append(f"  m{i + 1:02d}  {mmss(start)} - {mmss(end)}  ({end - start:.0f}s)" + ("" if args.dry_run else f"  -> {dst}"))
            if end - start > MAX_MATCH:
                lines.append("       [longer than a match: probably two merged]")
            if not args.dry_run:
                cut(video, *clip_bounds(matches, i, keys, args.pad), dst)
        return video.name, lines, True
    except Exception as e:  # noqa: BLE001 - report and move on
        return video.name, [f"{video.name}: FAILED, will retry next run ({type(e).__name__}: {e})"], False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", default="data/youtube", help="video file or folder")
    ap.add_argument("--out", default="data/matches")
    ap.add_argument("--config", default=SETTINGS_PATH)
    ap.add_argument("--every", type=float, default=0.5, help="seconds between checked frames")
    ap.add_argument("--long-gap", type=float, default=1.25,  # between sample spacings: float noise cannot flip it
                    help="no card panel for longer than this = new match")
    ap.add_argument("--min-len", type=float, default=45.0, help="shorter stretches are not matches")
    ap.add_argument("--pad", type=float, default=1.0, help="seconds kept after a match, at most halfway to the next")
    ap.add_argument("--dry-run", action="store_true", help="list matches, write nothing")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="videos processed in parallel")
    args = ap.parse_args()

    if not args.dry_run and not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not on PATH: winget install Gyan.FFmpeg, then open a new terminal")
    cfg = load_settings(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Videos already split are listed here, so re-runs only take new downloads. Delete a line to redo that video.
    done_file = out / "split_done.txt"
    done = set() if args.dry_run or not done_file.exists() else set(done_file.read_text(encoding="utf-8").splitlines())
    videos = [v for v in find_videos(args.src) if v.name not in done]
    if not videos:
        raise SystemExit(f"no new videos in {args.src}")
    with Pool(min(args.jobs, len(videos))) as pool:
        for name, lines, finished in pool.imap_unordered(partial(split_video, cfg=cfg, args=args, out=out), videos):
            print("\n".join(lines), flush=True)
            if finished and not args.dry_run:
                with open(done_file, "a", encoding="utf-8") as f:
                    f.write(name + "\n")


if __name__ == "__main__":
    main()
