"""Claim the Pass Royale's free rewards, then stop (the user, 2026-10-07: "only the free tier").

    python -m bot.pass_royale          # open the Pass Royale screen in the game first

Taps only a Claim button found in the free column (the left FREE share of the screen: the paid column has the green
Upgrade!, a purchase, and its rewards); while a claimed reward opens (off the Pass screen: told by its bottom OK) it
taps the bottom middle to see it through, at most REVEAL_TAPS times. With no Claim in sight it scrolls the free
column until one shows, down the tiers then back up (a direction ends when the list stops moving); both ways with
none -> done. Never taps anything else.
"""
import argparse
import time
from pathlib import Path

import cv2

from bot.eyes import find

TEMPLATES = Path(__file__).with_name("templates")
CLAIM = cv2.imread(str(TEMPLATES / "pass_claim.png"))
CLAIM_ALL = cv2.imread(str(TEMPLATES / "pass_claim_all.png"))  # the "Claim Rewards" bubble over the free column
OK = cv2.imread(str(TEMPLATES / "pass_ok.png"))  # the Pass screen's fixed bottom button (its header scrolls away)
FREE, FREE_BUBBLE = 0.36, 0.42  # frame-normalized x: the free column's right edge; its Claim Rewards bubble's
# Frame-normalized: where a reward's opening is tapped through. The bottom middle: on the Pass screen that is OK
# (it closes it); the middle is the paid column (a "Get Pass!" popup: 25 taps there once, 2026-10-07).
REVEAL = (0.5, 0.955)
REVEAL_TAPS, SWEEP = 80, 30  # taps at most per reward; swipes each way per sweep (the user: scroll till one)


def small(f):
    return cv2.resize(f, (540, round(f.shape[0] * 540 / f.shape[1])))


def on_pass(f):
    """The Pass Royale screen: its blue OK at the bottom middle."""
    g = small(f)
    return find(g[int(0.88 * g.shape[0]):, 150:390], OK) is not None


def claim_point(f):
    """A free Claim button's (or the Claim Rewards bubble's) frame-normalized centre, or None (looked for in the
    free column only)."""
    g = small(f)
    hit = find(g[:, :int(FREE * g.shape[1])], CLAIM)
    if hit is not None:
        return hit[0] * FREE, hit[1]
    hit = find(g[:, :int(FREE_BUBBLE * g.shape[1])], CLAIM_ALL)  # the user, 2026-10-07: "Claim Rewards" too
    return None if hit is None else (hit[0] * FREE_BUBBLE, hit[1])


def run(screen, hands, say=print, sleep=time.sleep):
    claimed = 0
    while True:
        f = screen.grab()
        if f is None or not on_pass(f):  # a popup (a sale: a price button) or another screen: never tapped
            return say(f"not on the Pass Royale screen: stopped ({claimed} claimed)")
        if (point := claim_point(f)) is not None:
            hands.press(point)
            claimed += 1
            say(f"claimed a free reward ({claimed})")
            sleep(2.0)
            for _ in range(REVEAL_TAPS):  # its opening, only right after a Claim: seen through at the bottom
                f = screen.grab()
                if f is not None and on_pass(f):
                    break
                hands.press(REVEAL)
                sleep(0.8)
            else:
                return say(f"not back on the Pass Royale screen after {REVEAL_TAPS} taps: stopped ({claimed} claimed)")
            sleep(1.0)
            continue
        found = False
        for direction in (1, -1):  # down the tiers, then back up
            for _ in range(SWEEP):
                before = small(f)
                swipe(hands, direction)
                sleep(1.2)
                f = screen.grab()
                if f is None or not on_pass(f):
                    return say(f"not on the Pass Royale screen: stopped ({claimed} claimed)")
                if claim_point(f) is not None:
                    found = True
                    break
                if cv2.absdiff(small(f), before).mean() < 1.0:
                    break  # the list's end: it no longer moves
            if found:
                break
        if not found:
            return say(f"nothing left to claim: done ({claimed} claimed)")


def swipe(hands, direction):
    """Scroll the free column: direction 1 shows the tiers further on, -1 the earlier ones."""
    x, y1 = hands._pixels((0.17, 0.75))
    _, y2 = hands._pixels((0.17, 0.4))
    a, b = (y1, y2) if direction == 1 else (y2, y1)
    hands.shell.run(f"input swipe {x} {a} {x} {b} 500")


def main():
    from bot.hands import ADB, AdbShell, Hands, connect, screen_size
    from bot.screen import WindowCapture
    from src.config import load_settings
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="127.0.0.1:16384")  # MuMu instance 0; BlueStacks was 127.0.0.1:5555
    ap.add_argument("--settings", default="src/config/settings_bluestacks.yaml")
    args = ap.parse_args()
    connect(args.device, ADB)
    hands = Hands(AdbShell(args.device, ADB), load_settings(args.settings), screen_size(args.device, ADB))
    screen = WindowCapture()
    if not on_pass(screen.grab()):
        return print("open the Pass Royale screen in the game first")
    run(screen, hands, say=lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True))


if __name__ == "__main__":
    main()
