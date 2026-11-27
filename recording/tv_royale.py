"""Watches TV Royale in BlueStacks by itself and records it: from the main menu it opens the menu (top right) and
TV Royale, then plays every match not yet watched, one by one, channel after channel, while the window is recorded.

    python -m recording.tv_royale                  # until every channel's list is done
    python -m recording.tv_royale --matches 20     # at most 20 matches
    python -m recording.tv_royale --channels 2     # Ultimate Champion, then (left arrow) Royal Champion

Recordings go to data/replays/replay_<time>.mp4 (540x960 at 10 fps, as the bot records), each match's list entry
(both players' decks) to data/replays/list_<time>.png. It taps only free buttons: the menu, TV Royale, Watch, a
replay's OK, the channel arrow, and scrolls the list. A match is skipped when the game tags it "Watched" or its decks
were seen this run. Stops on a screen it doesn't know (a screenshot is saved for a look). Then recording.tv_split
cuts the recordings into one clip per match (data/tvroyale)."""
import argparse
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from bot.loop import ADB, PERIOD
from bot.screen import WindowCapture

OUT = Path("data/replays")
REFS = Path(__file__).with_name("tv_refs")
DEV = "127.0.0.1:16384"  # MuMu instance 0; BlueStacks was 127.0.0.1:5555
# Boxes on the 1440x2560 screen.
TITLE = (slice(250, 350), slice(300, 1140))  # "TV Royale" (the banner under it names the channel)
OK_BOX, OK = (slice(2250, 2400), slice(540, 900)), (721, 2323)  # a replay's result screen: its OK button
MENU, TV_BUTTON = (1310, 272), (919, 566)  # the main menu's button (top right); TV Royale in its list
# The channel's name; its left arrow: once a list is all watched, the league below (Ultimate Champion's: Royal
# Champion, the user's choice). Left alone it went on down to Arena 1: --channels stops it.
BANNER, NEXT_CHANNEL = (slice(390, 540), slice(200, 1240)), (109, 439)
LIST_TOP = 580  # entries start under the banner
MATCH_MAX = 480  # s a match may take, overtime included


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def shot():
    png = subprocess.run([ADB, "-s", DEV, "exec-out", "screencap", "-p"], capture_output=True).stdout
    f = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
    return f if f is not None and f.shape[:2] == (2560, 1440) else None


def adb(*args):
    subprocess.run([ADB, "-s", DEV, "shell", "input", *map(str, args)])


def like(f, box, ref, most):
    return f is not None and np.abs(f[box].astype(np.int16) - ref).mean() < most


def buttons(f):
    """-> the green Watch buttons' centres (x, y), top to bottom."""
    green = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), (45, 150, 120), (75, 255, 255))
    _, _, stats, cent = cv2.connectedComponentsWithStats(green)
    return sorted(((int(cx), int(cy)) for (x, y, w, h, a), (cx, cy) in zip(stats[1:], cent[1:])
                   if 200 <= w <= 330 and 60 <= h <= 120 and cx > 1000), key=lambda b: b[1])


def watched(f, y):
    """The entry above a Watch button at row y carries the game's green "Watched" tag, or its top is cut off."""
    top = y - 560
    if top < LIST_TOP:
        return True
    hsv = cv2.cvtColor(f[top:top + 90, 560:900], cv2.COLOR_BGR2HSV)
    return int((cv2.inRange(hsv, (45, 120, 120), (75, 255, 255)) > 0).sum()) > 300


def deck(f, y):
    """The two decks above a Watch button at row y, small, to tell entries apart; None if cut by the banner."""
    top = y - 420
    return None if top < LIST_TOP else cv2.resize(f[top:y - 60, 80:1360], (128, 36)).astype(np.int16)


def record(stop):
    """The window to MP4 while anything moves; a new file after RESTART s of a still screen (between matches)."""
    cap, writer, still, prev, restart = WindowCapture(), None, None, None, 8.0
    while not stop.is_set():
        t0 = time.time()
        try:
            f = cap.grab()
        except ConnectionError:
            log("BlueStacks closed")
            stop.set()
            break
        if f is not None:
            f = cv2.resize(f, (540, 960))
            moving = prev is None or np.abs(f.astype(np.int16) - prev).mean() > 1.0
            prev = f
            if moving:
                if writer is None:
                    path = OUT / f"replay_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1 / PERIOD, (540, 960))
                still = None
            elif still is None:
                still = time.time()
            if writer is not None:
                writer.write(f)
                if still and time.time() - still > restart:
                    writer.release()
                    writer = None
        time.sleep(max(0.0, PERIOD - (time.time() - t0)))
    if writer is not None:
        writer.release()


def open_tv(title):
    """From the main menu (or TV Royale already open): the TV Royale list, or False."""
    for _ in range(3):
        if like(shot(), TITLE, title, 14):
            return True
        adb("tap", *MENU)
        time.sleep(3)
        adb("tap", *TV_BUTTON)
        time.sleep(4)
    return like(shot(), TITLE, title, 14)


def watch(n, title, ok, stop, most=99):
    seen, channels, i = [], [], 0
    while i < n and not stop.is_set():
        f = shot()
        if not like(f, TITLE, title, 14):
            if f is not None:
                cv2.imwrite(str(OUT / f"stuck_{datetime.now():%H%M%S}.png"), f)
            log("not on the TV Royale list: stopped, screenshot saved")
            return
        pick = next(((b, d) for b in buttons(f) if not watched(f, b[1]) and (d := deck(f, b[1])) is not None
                     and all(np.abs(d - s).mean() > 10 for s in seen)), None)
        if pick is None:  # everything on screen watched: scroll; nothing moved: the list's end, next channel
            adb("swipe", 720, 1900, 720, 1100, 1500)
            time.sleep(2)
            if np.abs(shot()[LIST_TOP:2300].astype(np.int16) - f[LIST_TOP:2300]).mean() < 3:
                channels.append(cv2.resize(f[BANNER], (104, 15)).astype(np.int16))
                if len(channels) >= most:
                    log(f"{most} channel(s) watched")
                    return
                adb("tap", *NEXT_CHANNEL)
                time.sleep(4)
                now = cv2.resize(shot()[BANNER], (104, 15)).astype(np.int16)
                if any(np.abs(now - c).mean() < 8 for c in channels):
                    log("every channel watched")
                    return
                cv2.imwrite(str(OUT / f"channel_{datetime.now():%H%M%S}.png"), shot()[BANNER])  # which league
                log("end of the list: next channel")
            continue
        (bx, by), d = pick
        seen.append(d)
        i += 1
        cv2.imwrite(str(OUT / f"list_{datetime.now():%Y%m%d_%H%M%S}.png"), f[by - 560:by + 80])
        adb("tap", bx, by)
        log(f"match {i}: Watch tapped")
        t0 = time.time()
        while time.time() - t0 < 20 and like(shot(), TITLE, title, 14):
            time.sleep(1)
        t0 = time.time()
        while time.time() - t0 < MATCH_MAX and not like(f := shot(), TITLE, title, 14) and not stop.is_set():
            if like(f, OK_BOX, ok, 15):
                time.sleep(2)
                adb("tap", *OK)
                time.sleep(3)
            time.sleep(3)
        if not like(shot(), TITLE, title, 14):
            log(f"match {i}: no list {MATCH_MAX} s after Watch: stopped")
            return
        log(f"match {i}: over after {time.time() - t0:.0f} s")
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=int, default=1000)
    ap.add_argument("--channels", type=int, default=99, help="stop after this many channels' lists")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([ADB, "connect", DEV], capture_output=True)
    title, ok = cv2.imread(str(REFS / "title.png")), cv2.imread(str(REFS / "ok.png"))
    if not open_tv(title):
        log("couldn't open TV Royale: start from the main menu")
        return
    stop = threading.Event()
    recorder = threading.Thread(target=record, args=(stop,), daemon=True)
    recorder.start()
    try:
        watch(args.matches, title, ok, stop, args.channels)
    finally:
        stop.set()
        recorder.join(timeout=5)
    log("=== done")


if __name__ == "__main__":
    main()
