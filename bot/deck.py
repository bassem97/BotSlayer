"""Our cards' levels, off the Cards tab's Battle Deck (the user, 2026-10-04: "take a look at the deck every time we
land on the main screen"; they upgrade cards between runs). bot.loop opens the tab from the main menu, reads it and
taps back to Battle; bot.brain.set_our_levels takes the levels."""
import cv2
import numpy as np

from bot.eyes import DIGITS, GLYPH, read_digit

CARDS_TAB, BATTLE_TAB = (0.26, 0.953), (0.5, 0.953)  # frame-normalized: the bottom bar's Cards and Battle icons
# The Battle Deck's 8 cards on a 540 x 960 frame: their columns' centres, and per row the art (top, bottom) and the
# "Level N" label's centre line. Measured on the live window (tests/deck_tab.jpg).
COLUMNS = (72, 203, 333, 464)
ROWS = ((240, 380, 362), (450, 590, 573))
ART_HALF = 55  # px: half an art crop's width, as the hand slots the card classifier reads
DIGIT_ROW = 2  # the row of eyes' DIGITS (tower HP, the same font) the label's digits read best against


def read_levels(frame, classify):
    """A frame of the Battle Deck -> {card: level} of the cards both named (`classify`: the card classifier's) and
    with a level read; {} on any other screen."""
    small, big = cv2.resize(frame, (540, 960)), cv2.resize(frame, (1440, 2560))
    spots = [(cx, top, bottom, label) for top, bottom, label in ROWS for cx in COLUMNS]
    names = classify([small[top:bottom, cx - ART_HALF:cx + ART_HALF] for cx, top, bottom, _ in spots])
    levels = {}
    for (name, _), (cx, _, _, label) in zip(names, spots):
        if name and (level := label_level(big, cx, label)):
            levels[name] = level
    return levels


def label_level(big, cx, label):
    """The number after "Level" on a card's label (a 1440 x 2560 frame; the label's centre at cx, label on 540 x 960)
    -> int, or None. The label's text is bright (blue on Commons, orange on Rares) with a dark outline: the "l" closing
    "Level" (tall and thin) anchors it, the digits follow it on its line."""
    s = 1440 / 540
    y, x = round(label * s), round(cx * s)
    patch = big[max(0, y - 30):y + 30, max(0, x - 130):x + 130]
    bright = (cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 2] >= 190).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    blobs = sorted((i for i in range(1, n) if 25 <= st[i][3] <= 50 and st[i][4] > 60), key=lambda i: st[i][0])
    ell = next((i for i in blobs if st[i][2] <= 14 and st[i][3] >= 32), None)
    if ell is None:
        return None
    after = [i for i in blobs if st[ell][0] + st[ell][2] < st[i][0] <= st[ell][0] + 110
             and abs(st[i][1] - st[ell][1]) <= 3 and abs(st[i][3] - st[ell][3]) <= 3]  # its line, its height
    digits = [read_digit(lab[st[i][1]:st[i][1] + st[i][3], st[i][0]:st[i][0] + st[i][2]] == i,
                         DIGITS[DIGIT_ROW * GLYPH:(DIGIT_ROW + 1) * GLYPH]) for i in after]
    if not digits or None in digits:
        return None
    return int("".join(map(str, digits))) or None
