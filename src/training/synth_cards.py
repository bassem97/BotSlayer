"""Hand-card crops made from RoyaleAPI card art, for cards no footage shows yet.

    python -m src.training.synth_cards "Goblin Hut=goblin-hut" "Barbarians (Evo)=barbarians-ev1" --n 150

The art (data/cards/_reference/cards-150/<key>.png) is cropped the way the hand shows it (fitted on Knight:
the hand slot covers art x 13-133, y 16-168) and an elixir drop cut from a real crop (any cost) is pasted on.
A third come out as the Battle Deck shows the card (bot.deck: art scaled 0.875 from art (12, 5.5), the drop at
the top left and the "Level N" label at the bottom, both taken from tests/deck_tab.jpg).
Writes data/cards/<Card>/synth_<k>.png; build_cards augments them like any crop.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ART = Path("data/cards/_reference/cards-150")
W, H = 92, 116
BOX = (13, 16, 133, 168)  # art pixels the hand slot shows


def drops(real_dir, n=60, seed=0):
    """(patch, mask) elixir drops cut from real coloured crops, any cost."""
    rng = np.random.default_rng(seed)
    files = [f for d in Path(real_dir).iterdir() if d.is_dir() and not d.name.startswith("_") and d.name != "empty"
             for f in sorted(d.glob("*.png"))[:3]]
    out = []
    for f in rng.permutation(files):
        c = cv2.resize(cv2.imread(str(f)), (W, H))
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 0] >= 135) & (hsv[..., 0] <= 170) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90)).astype(np.uint8)
        m[:H * 2 // 3] = 0  # the drop sits at the bottom centre
        m[:, :W // 4] = m[:, W * 3 // 4:] = 0
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        if not 150 < cv2.contourArea(hull) < 900:
            continue
        mask = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        out.append((c, cv2.dilate(mask, np.ones((3, 3), np.uint8))))
        if len(out) >= n:
            break
    return out


def deck_templates():
    """(crop, mask of the drop + level label) for the 8 cards of tests/deck_tab.jpg."""
    from bot.deck import ART_HALF, COLUMNS, ROWS
    f = cv2.resize(cv2.imread("tests/deck_tab.jpg"), (540, 960))
    out = []
    for c in (f[t:b, cx - ART_HALF:cx + ART_HALF] for t, b, _ in ROWS for cx in COLUMNS):
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        mask = np.zeros(c.shape[:2], np.uint8)
        mask[112:] = 255  # the level label
        drop = ((hsv[..., 0] >= 135) & (hsv[..., 0] <= 170) & (hsv[..., 1] > 90)).astype(np.uint8)
        drop[36:] = 0
        drop[:, 36:] = 0
        cnts, _ = cv2.findContours(drop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.fillConvexPoly(mask, cv2.convexHull(max(cnts, key=cv2.contourArea)), 255)
        out.append((c, cv2.dilate(mask, np.ones((3, 3), np.uint8))))
    return out


def synth_deck(art, template, rng):
    c, mask = template
    s = 0.875 * rng.uniform(0.97, 1.03)
    x0, y0 = 12 + rng.uniform(-2, 2), 5.5 + rng.uniform(-2, 2)
    img = cv2.warpAffine(art, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (c.shape[1], c.shape[0]),
                         borderMode=cv2.BORDER_REPLICATE)
    m = mask[..., None] / 255.0
    return (img * (1 - m) + c * m).astype(np.uint8)


def synth(art, drop, rng):
    x0, y0, x1, y1 = (v + int(rng.integers(-4, 5)) for v in BOX)
    a = art[max(0, y0):y1, max(0, x0):x1]
    img = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    patch, mask = drop
    m = (mask[..., None] / 255.0)
    return (img * (1 - m) + patch * m).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="<Card name>=<art key>")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--real", default="data/cards", help="crop folders to borrow elixir drops from")
    ap.add_argument("--out", default="data/cards")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pool, decks = drops(a.real), deck_templates()
    print(f"{len(pool)} elixir drops")
    for pair in a.pairs:
        name, key = pair.split("=")
        rgba = cv2.imread(str(ART / f"{key}.png"), cv2.IMREAD_UNCHANGED)
        alpha = rgba[..., 3:] / 255.0
        art = (rgba[..., :3] * alpha + np.array([110, 60, 30]) * (1 - alpha)).astype(np.uint8)  # panel blue behind
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for k in range(a.n):
            img = (synth_deck(art, decks[rng.integers(len(decks))], rng) if k % 3 == 2
                   else synth(art, pool[rng.integers(len(pool))], rng))
            cv2.imwrite(str(d / f"synth_{k:03d}.png"), img)
        print(f"{name}: {a.n} synthetic crops")


if __name__ == "__main__":
    main()
