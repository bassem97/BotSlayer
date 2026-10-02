"""TV Royale recordings (recording.tv_royale: data/replays/replay_*.mp4, 540x960) -> one clip per match,
data/tvroyale/tv_<recording>_mNN.mp4 (the tv_ prefix picks settings_TVRoyale.yaml).

    python -m recording.tv_split

A match is the stretch between the TV Royale list (its title) and a replay's result screen (its OK button), at least
MIN_LEN s long; the result screen is left out. recording.split_matches can't cut these: it looks for the elixir bar's
colour, which changes in double and triple elixir. A recording already cut (its first clip exists) is skipped."""
from pathlib import Path

import cv2
import numpy as np

from recording.tv_royale import OK_BOX, REFS, TITLE

OUT, SRC, MIN_LEN, FPS, EVERY = Path("data/tvroyale"), Path("data/replays"), 60.0, 10, 5
SCALE = 540 / 1440


def small(box):
    return tuple(slice(round(s.start * SCALE), round(s.stop * SCALE)) for s in box)


TITLE_S, OK_S = small(TITLE), small(OK_BOX)
REF_TITLE = cv2.resize(cv2.imread(str(REFS / "title.png")), (TITLE_S[1].stop - TITLE_S[1].start,
                                                              TITLE_S[0].stop - TITLE_S[0].start))
REF_OK = cv2.resize(cv2.imread(str(REFS / "ok.png")), (OK_S[1].stop - OK_S[1].start, OK_S[0].stop - OK_S[0].start))


def kind(f):
    """A 540x960 frame -> "list", "result" or "play"."""
    if np.abs(f[TITLE_S].astype(np.int16) - REF_TITLE).mean() < 16:
        return "list"
    return "result" if np.abs(f[OK_S].astype(np.int16) - REF_OK).mean() < 18 else "play"


def matches(kinds, fps=FPS, min_len=MIN_LEN):
    """The kind of every looked-at frame ({frame: kind}, in order) -> [(first, last)] frames of each match: a run of
    "play" frames ended by a "result" one, at least min_len s long."""
    out, start = [], None
    for i, k in kinds.items():
        if k == "play" and start is None:
            start = i
        elif k != "play" and start is not None:
            if k == "result" and (i - start) / fps >= min_len:
                out.append((start, i))
            start = None
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for rec in sorted(SRC.glob("replay_*.mp4")):
        name = rec.stem.removeprefix("replay_")
        if (OUT / f"tv_{name}_m01.mp4").exists():
            continue
        v, kinds, k = cv2.VideoCapture(str(rec)), {}, 0
        while True:
            ok, f = v.read()
            if not ok:
                break
            if k % EVERY == 0:
                kinds[k] = kind(cv2.resize(f, (540, 960)))
            k += 1
        segs = matches(kinds)
        for n, (s, e) in enumerate(segs, 1):
            w = cv2.VideoWriter(str(OUT / f"tv_{name}_m{n:02d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (540, 960))
            v.set(cv2.CAP_PROP_POS_FRAMES, s)
            for _ in range(e - s):
                ok, f = v.read()
                if not ok:
                    break
                w.write(cv2.resize(f, (540, 960)))
            w.release()
        total += len(segs)
        print(f"{rec.name}: {len(segs)} match(es)", flush=True)
    print("=== new clips:", total)


if __name__ == "__main__":
    main()
