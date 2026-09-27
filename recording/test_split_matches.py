"""Checks for split_matches on synthetic samples and a synthetic video. Run: python -m recording.test_split_matches"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from recording.split_matches import banner, clip_bounds, cut, find_matches, keyframes, match_spans, split_video
from src.capture.video_reader import VideoReader
from src.config import load_settings
from tests.test_smoke import H, W, synth_frame, write_video


def match_frame(name, bg, level):
    """In-match frame: opponent `name` on a `bg` grey banner at the top, cost drops on the hand cards, and a `level`
    grey block to tell clips apart."""
    f = synth_frame()
    f[4:92, 10:530] = bg
    cv2.putText(f, name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    cv2.putText(f, "clan 7120", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 200, 200), 3)
    f[400:440, 20:60] = level
    for x in (80, 190, 300, 410):
        f[880:930, x:x + 40] = (230, 50, 210)  # elixir magenta
    return f


ALPHA, BRAVO, CHARLIE = match_frame("ALPHA", 20, 60), match_frame("BRAVO", 70, 200), match_frame("CHARLIE", 120, 130)
A, B, C = banner(ALPHA), banner(BRAVO), banner(CHARLIE)


def test_match_spans():
    s = [(i / 2, i < 20 or 28 <= i < 48 or i >= 50, A) for i in range(70)]  # 0-10 s | 4 s gap | 14-24 | 1 s | 25-35
    s[50:70] = [(i / 2, True, B) for i in range(50, 70)]                     # 25-35 s is a new opponent: direct cut
    s[60:62] = [(i / 2, True, C) for i in range(60, 62)]                     # 1 s overlay over the banner: no cut
    assert match_spans(s, long_gap=3.0, min_len=0) == [(0.0, 9.5), (14.0, 23.5), (25.0, 34.5)]
    same = [(t, ok, A) for t, ok, _ in s]                                      # 1 s gap, same opponent: one match
    assert match_spans(same, long_gap=3.0, min_len=0) == [(0.0, 9.5), (14.0, 34.5)]
    assert match_spans(same, long_gap=3.0, min_len=12) == [(14.0, 34.5)]
    assert match_spans([], 3.0, 0) == [] and match_spans([(0, False, A)], 3.0, 0) == []


def test_long_span_split():
    W = (A + B) / 2  # a new opponent the strict test misses (small name on a tall screen): edge change 37 < 40
    s = [(i / 2, True, A if i < 400 else W) for i in range(800)]  # 400 s in one piece: longer than any match
    assert match_spans(s) == [(0.0, 199.5), (200.0, 399.5)]
    short = [(i / 2, True, A if i < 300 else W) for i in range(560)]  # 280 s could be one match: left alone
    assert match_spans(short) == [(0.0, 279.5)]


def test_split_recording():
    # 3 s menu | ALPHA 8 s | 0.5 s pop-up | ALPHA 4 s | 7 s menus | BRAVO 6.5 s | CHARLIE 6 s straight after | 2 s menu
    black, fps = np.zeros((H, W, 3), np.uint8), 10
    parts = [(black, 30), (ALPHA, 80), (black, 5), (ALPHA, 40), (black, 70), (BRAVO, 65), (CHARLIE, 60), (black, 20)]
    with tempfile.TemporaryDirectory() as d:
        raw, rec = Path(d) / "raw.mp4", Path(d) / "rec.mp4"
        write_video(raw, [f for frame, n in parts for f in [frame] * n], fps)
        # Fragmented H.264 with B-frames, like YouTube DASH downloads: keyframe times sit a frame off the seek index.
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-g", "12", "-bf", "2",
                        "-sc_threshold", "0", "-movflags", "frag_keyframe+empty_moov+default_base_moof", str(rec)], check=True)
        matches = find_matches(rec, load_settings(), min_len=3.0)
        assert np.allclose(matches, [(3.0, 15.0), (22.5, 28.5), (29.0, 34.5)], atol=0.1), matches
        keys = keyframes(rec)
        for i, level in enumerate((60, 200, 130)):
            out = Path(d) / f"m{i}.mp4"
            cut(rec, *clip_bounds(matches, i, keys, pad=1.0), out)
            with VideoReader(out) as r:
                seen = [int(f[420, 40].mean()) for f, _ in r.frames()]
            # Every frame is this match or menu black: the adjacent match never leaks in at a direct cut.
            assert all(abs(v - level) < 25 or v < 25 for v in seen), (i, sorted(set(seen)))
            assert sum(abs(v - level) < 25 for v in seen) >= 30, (i, len(seen))
        landscape = Path(d) / "wide.mp4"
        writer = cv2.VideoWriter(str(landscape), cv2.VideoWriter_fourcc(*"mp4v"), fps, (H, W))  # 960 x 540
        for _ in range(5):
            writer.write(np.zeros((W, H, 3), np.uint8))
        writer.release()
        assert find_matches(landscape, load_settings()) is None
        # Not marked done: once crop_game cuts it down to the game, the same file must still get split.
        args = argparse.Namespace(every=0.5, long_gap=1.25, min_len=45.0, jobs=2, dry_run=True, pad=1.0)
        assert split_video(landscape, load_settings(), args, Path(d))[2] is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
