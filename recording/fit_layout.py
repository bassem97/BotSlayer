"""Fit a settings file to a channel whose screen layout differs from a calibrated one.

    python -m recording.fit_layout BLITZ data/matches/BLITZ_*.mp4            # live battle -> src/config/settings_BLITZ.yaml
    python -m recording.fit_layout Stoph data/matches/Stoph_*.mp4 --replay   # replay: both hands, opponent's panel on top

Channels crop and scale the same phone screen differently. The block with the chat bubble and "Next:" (live) or the
next card and "Next:" (replays) looks the same everywhere, so it is found in the channel's frames at several scales.
Its scale and position map every box of the reference settings, and the arena, onto the channel; the arena is then
centred on the channel's river (found from the arena's shapes, not its colours). Replays fit the
opponent's panel on its own. Check the result with src.main --calibrate before trusting it.
"""
import argparse
import glob
import itertools
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.capture.video_reader import VideoReader
from src.config import load_settings
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import ArenaCalibration, crop, match_hud_visible

W = 540  # every frame is resized to this width, like the pipeline does
# Reference layouts: a settings file, a clip it was measured on, and the fixed-look blocks (frame-normalized boxes).
LIVE = {"settings": "src/config/settings_ryley.yaml", "clip": "data/matches/Ryley_-_Clash_Royale_Yufu8gJolkQ_m01.mp4",
        "bottom": [0.0, 0.835, 0.21, 0.935],  # chat bubble + "Next:": visible even where a video crops the panel bottom
        "anchor_clips": "data/matches/Ryley_-_Clash_Royale_Yufu8gJolkQ_m0[1-4].mp4"}  # drops need cards cycling: 4 clips
REPLAY = {"settings": "src/config/settings.yaml", "clip": "data/raw_videos/Screen_Recording_20250517_200135_Clash Royale.mp4",
          "bottom": [0.0, 0.885, 0.13, 0.965], "top": [0.0, 0.055, 0.13, 0.145],  # next card + "Next:", each panel
          "anchor_clips": "data/raw_videos/Screen_Recording_*.mp4"}
MIN_SCORE = 0.6  # typical good match 0.7-0.85


def frames(clips, per_clip=4):
    out = []
    for clip in clips:
        with VideoReader(clip, W) as r:
            for t in np.linspace(r.duration * 0.2, r.duration * 0.8, per_clip):
                r.seek(t=float(t))
                if (f := r.get_frame()) is not None:
                    out.append(f)
    return out


def grey(fs):
    return [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fs]


def block(fs, box):
    """Median of the box over frames: the fixed UI stays sharp, changing cards blur away."""
    h = fs[0].shape[0]
    x1, y1, x2, y2 = box
    return np.median(np.stack([f[round(y1 * h):round(y2 * h), round(x1 * W):round(x2 * W)] for f in fs
                               if f.shape[0] == h]), 0).astype(np.uint8)


def locate(fs, tpl, half, scales=np.arange(0.5, 1.61, 0.02)):
    """(scale, x, y, score) of tpl in the frames' bottom (half='bottom') or top half: median over the best frames."""
    hits = []
    for f in fs:
        h = f.shape[0]
        off = h // 2 if half == "bottom" else 0
        region = f[off:] if half == "bottom" else f[:h // 2]
        best = (-1.0, 0.0, 0, 0)
        for s in scales:
            t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] >= region.shape[0] or t.shape[1] >= region.shape[1]:
                continue
            _, v, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED))
            if v > best[0]:
                best = (v, s, x, y + off)
        hits.append(best)
    top = max(v for v, *_ in hits)
    good = np.array([(s, x, y) for v, s, x, y in hits if v >= top - 0.1])
    s, x, y = np.median(good, 0)
    return float(s), float(x), float(y), float(np.median([v for v, *_ in hits]))


def mapper(ref_fit, ch_fit, ref_h, ch_h):
    """Frame-normalized box in the reference -> the same box in the channel, clipped to the frame."""
    rs, rx, ry, _ = ref_fit
    cs, cx, cy, _ = ch_fit
    k = cs / rs

    def f(box):
        x1, y1, x2, y2 = box
        p = [(cx + k * (x * W - rx)) / W for x in (x1, x2)], [(cy + k * (y * ref_h - ry)) / ch_h for y in (y1, y2)]
        return [round(min(max(v, 0.0), 1.0), 3) for v in (p[0][0], p[1][0], p[0][1], p[1][1])]
    return f


def panel_boxes(ui):
    return ui["hand"] + [ui["next_card"], ui["elixir"]]


def shifted(boxes, k, dx, dy):
    """Scale the panel's boxes by k about the hand's centre, then move them by (dx, dy) (frame-normalized)."""
    hand = boxes[:4]
    cx, cy = (hand[0][0] + hand[3][2]) / 2, (min(b[1] for b in hand) + max(b[3] for b in hand)) / 2
    return [[round(cx + k * (x - cx) + dx, 3), round(cy + k * (y - cy) + dy, 3),
             round(cx + k * (x2 - cx) + dx, 3), round(cy + k * (y2 - cy) + dy, 3)] for x, y, x2, y2 in boxes]


def reads(boxes, color_frames, detector):
    """(cards read with confidence >= 0.6, summed confidence) over the frames' crops of these boxes."""
    crops = [c for f in color_frames for c in (crop(f, b) for b in boxes) if c.size]
    preds = detector.predict(crops)
    return sum(1 for label, conf in preds if label != "empty" and conf >= 0.6), sum(conf for _, conf in preds)


def refine(ui, color_frames, detector, steps=((0.02, "dy"), (0.02, "k"), (0.01, "dx"))):
    """Nudge a fitted panel to where the card model reads the most cards confidently.

    ponytail: coordinate descent over (dy, scale, dx), 3 rounds, +-4 steps each; a 2-D grid if it ever settles wrong.
    Starts from the template fit, so it can only settle near it."""
    p = [1.0, 0.0, 0.0]
    best = reads(shifted(panel_boxes(ui)[:5], *p), color_frames, detector)
    for _ in range(3):
        for step, axis in steps:
            i = {"k": 0, "dx": 1, "dy": 2}[axis]
            for d in (-4, -3, -2, -1, 1, 2, 3, 4):
                q = list(p)
                q[i] = p[i] + d * step
                if (r := reads(shifted(panel_boxes(ui)[:5], *q), color_frames, detector)) > best:
                    best, p = r, q
    new = shifted(panel_boxes(ui), *p)
    ui.update(hand=new[:4], next_card=new[4], elixir=new[5])
    return [round(v, 3) for v in p], best[0]


def longest_run(row):
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()) if row.any() else 0


def panel_anchors(frames_, low, high):
    """Where our card panel sits, from the magenta every channel's panel has: {"drops": x centres of the 4 hand cards'
    cost drops, "drop_y", "bar": (top, bottom) rows of the elixir bar, "h": frame height, "fit"}, in pixels; None if
    the frames show no bar or no row of 4 drops. Measured on the share of battle frames each pixel is magenta: the
    drops and the bar's left end are in nearly all of them, pink card art moves as the cards cycle. "fit" is the spread
    of the drops' spacing, size and height: a clean row of 4 scores < 0.05 (checked on 5 channels), card art > 0.2."""
    fs = [f for f in frames_ if match_hud_visible(f, low, high)]
    if not fs:
        return None
    freq = np.mean([cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), low, high) > 0 for f in fs], 0)
    h, w = freq.shape
    y0 = round(0.6 * h)
    rows = np.flatnonzero([longest_run(r) >= 0.1 * w for r in freq[y0:] > 0.5]) + y0  # a long magenta stretch
    if not len(rows):
        return None
    bar = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)[-1]
    top = max(0, int(bar[0]) - round(0.12 * h))
    best = None
    for ring in (0.35, 0.45, 0.55, 0.65):  # the drops' rings merge with card art or break up at some thresholds
        n, _, stats, centres = cv2.connectedComponentsWithStats((freq[top:bar[0]] > ring).astype(np.uint8))
        blobs = sorted((centres[i][0], centres[i][1] + top, stats[i][2]) for i in range(1, n)
                       if 0.02 * w <= stats[i][2] <= 0.08 * w)
        for four in itertools.combinations(blobs, 4):
            xs, ys, sizes = (np.array(v) for v in zip(*four))
            gaps = np.diff(xs)
            if gaps.min() < 0.1 * w:
                continue
            fit = gaps.std() / gaps.mean() + sizes.std() / sizes.mean() + ys.std() / gaps.mean()
            if best is None or fit < best["fit"]:
                best = {"drops": xs.tolist(), "drop_y": float(ys.mean()), "fit": float(fit)}
    return best and {**best, "bar": (int(bar[0]), int(bar[-1]) + 1), "h": h}


def anchored(ref, ch):
    """Frame-normalized box in the reference -> the channel: scaled by the drops' spacing and moved with the drops.
    bar=True places it within the channel's measured bar rows instead (the gap between cards and bar changed across
    game versions); clip=False lets the arena box run past the frame edge like the game does."""
    s = np.diff(ch["drops"]).mean() / np.diff(ref["drops"]).mean()
    rx, cx = np.mean(ref["drops"]), np.mean(ch["drops"])
    (r1, r2), (c1, c2) = ref["bar"], ch["bar"]

    def f(box, bar=False, clip=True):
        x1, y1, x2, y2 = box
        xs = [(cx + (x * W - rx) * s) / W for x in (x1, x2)]
        if bar:
            ys = [(c1 + (y * ref["h"] - r1) * (c2 - c1) / (r2 - r1)) / ch["h"] for y in (y1, y2)]
        else:
            ys = [(ch["drop_y"] + (y * ref["h"] - ref["drop_y"]) * s) / ch["h"] for y in (y1, y2)]
        return [round(float(min(max(v, 0.0), 1.0) if clip else v), 3) for v in (xs[0], ys[0], xs[1], ys[1])]
    return f


def fit_layout(clips, replay=False, detector=None):
    """-> (settings dict for the channel, {panel: match score}). With a card model, fitted panels are refined."""
    ref = REPLAY if replay else LIVE
    cfg = load_settings(ref["settings"])
    ch_color = frames(clips)
    ref_fs, ch_fs = grey(frames([ref["clip"]], 8)), grey(ch_color)
    ref_h, ch_h = ref_fs[0].shape[0], ch_fs[0].shape[0]
    scores, mappers, ref_ui = {}, {}, {team: dict(ui) for team, ui in cfg["ui"].items() if isinstance(ui, dict)}
    refining = detector is not None and detector.model is not None
    # Our panel's magenta (cost drops, elixir bar) places it more exactly than the text block: the text match put the
    # elixir box off the bar on 10 of 27 channels. Both sides need a clean row of 4 drops, else the text match is used.
    low, high = (np.array(cfg["ui"][k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
    ref_a = panel_anchors(frames(sorted(glob.glob(ref["anchor_clips"])), 12), low, high)
    ch_a = panel_anchors(frames(clips, 12), low, high)
    by_drops = ref_a is not None and ch_a is not None and max(ref_a["fit"], ch_a["fit"]) < 0.1
    ref_arena = list(cfg["arena"]["box"])

    def place(team, m, panel):
        ui = cfg["ui"][team]
        ui.update(hand=[m(b) for b in ref_ui[team]["hand"]], next_card=m(ref_ui[team]["next_card"]),
                  elixir=m(ref_ui[team]["elixir"]))
        if refining:
            scores[f"{panel}_nudge"], scores[f"{panel}_cards_read"] = refine(ui, ch_color, detector)

    panels = [(p, t) for p, t in (("bottom", "friendly"), ("top", "enemy")) if p in ref]
    for panel, team in panels:
        tpl = block(ref_fs, ref[panel])
        ref_fit, ch_fit = locate(ref_fs, tpl, panel), locate(ch_fs, tpl, panel)
        scores[panel] = round(ch_fit[3], 2)
        mappers[panel] = mapper(ref_fit, ch_fit, ref_h, ch_h)
        if team == "friendly" and by_drops:
            m, r = anchored(ref_a, ch_a), ref_ui[team]
            cfg["ui"][team].update(hand=[m(b) for b in r["hand"]], next_card=m(r["next_card"]),
                                   elixir=m(r["elixir"], bar=True))
            cfg["arena"]["box"] = m(ref_arena, clip=False)  # scales with the UI; its height is centred on the river below
            scores["drops_fit"] = round(ch_a["fit"], 3)
            if refining:
                scores[f"{panel}_cards_read"] = reads(panel_boxes(cfg["ui"][team])[:5], ch_color, detector)[0]
            continue
        place(team, mappers[panel], panel)
        if team == "friendly":  # the arena scales with the whole screen; its height is centred on the river below
            cfg["arena"]["box"] = mappers[panel](cfg["arena"]["box"])
    # Replays: a panel whose text block didn't match (another UI language, an overlay) reads almost no cards. Both
    # panels are the same screen, so place it with the other panel's fit and let refine() fix the leftover offset.
    if refining and len(panels) == 2:
        (pa, ta), (pb, tb) = panels
        for weak, team, strong in ((pa, ta, pb), (pb, tb, pa)):
            if scores[f"{weak}_cards_read"] < 0.25 * scores[f"{strong}_cards_read"]:
                place(team, mappers[strong], weak)
                scores[f"{weak}_placed_from"] = strong
    # The mapped box keeps the reference layout's offset from the river (up to 0.15 of the frame): centre it on this
    # channel's river, the median over clips so one clip landing on a tower row doesn't count. At run time the river
    # is only searched near this centre.
    rivers = [y for clip in clips if (y := ArenaCalibration(cfg["arena"]).find_river(frames([clip], 12), search=0.25))]
    if rivers:
        x1, y1, x2, y2 = cfg["arena"]["box"]
        shift = float(np.median(rivers)) - (y1 + y2) / 2
        cfg["arena"]["box"] = [x1, round(float(y1 + shift), 3), x2, round(float(y2 + shift), 3)]
        scores["river"] = round(float(np.median(rivers)), 3)
    return cfg, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="layout name: writes src/config/settings_<name>.yaml")
    ap.add_argument("clips", nargs="+", help="a few of the channel's match clips (globs are expanded)")
    ap.add_argument("--replay", action="store_true", help="replay layout (both hands) instead of live battle")
    ap.add_argument("--max-clips", type=int, default=4)
    ap.add_argument("--cards-model", default="models/cards/best.pt", help="refines the fit; '' skips refining")
    args = ap.parse_args()
    clips = sorted({c for pattern in args.clips for c in (glob.glob(pattern) or [pattern])})
    clips = clips[:: max(1, len(clips) // args.max_clips)][:args.max_clips]
    cfg, scores = fit_layout(clips, args.replay, CardDetector(args.cards_model) if args.cards_model else None)
    out = Path(f"src/config/settings_{args.name}.yaml")
    header = (f"# Fitted by recording.fit_layout from {len(clips)} clip(s) ({'replay' if args.replay else 'live'} reference);"
              f" match scores {scores}.\n# Check: python -m src.main <clip> --calibrate --config {out.as_posix()}\n")
    out.write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=120), encoding="utf-8")
    weak = [p for p in ("bottom", "top") if p in scores and scores[p] < MIN_SCORE]
    print(f"{out}: scores {scores}" + (f"  [weak match on {weak}: check the calibration image]" if weak else ""))


if __name__ == "__main__":
    main()
