"""Unit-detector dataset from data/detection (wty-yy's Clash-Royale-Detection-Dataset, MIT): every troop, building,
spell, tower and HUD element boxed on 6,939 frames at 568x896, 201 classes.

Its label lines carry 12 columns (class x y w h side + six unused); ultralytics wants five. The side (0 = the bottom
player, i.e. ours; 1 = the top) goes to sides.json keyed by frame stem. Images are hard-linked, not copied. Its own
train/val lists are kept (5,551 / 1,388 frames). Frame names restart at 00000 in every episode folder, so the stem is
video_episode_frame.

Side crops for a 2-class classifier (ours / theirs) go to data/datasets/sides/{train,val}/: every troop, building
and spell box (towers, bars, HUD and pads skipped), 48 px, so train_cards.py can train it unchanged.

    python -m src.training.units_dataset        # -> data/datasets/units/{images,labels}/{train,val}, data.yaml
    python -m src.training.train_units          # -> models/units/best.pt
    python -m src.training.train_cards --data data/datasets/sides --out models/sides/best.pt --imgsz 48
"""
import cv2
import json
import os
import re
from pathlib import Path

SRC = Path("data/detection/images/part2")
OUT = Path("data/datasets/units")
SIDES = Path("data/datasets/sides")
NOT_A_UNIT = set(range(0, 15)) | set(range(155, 202))  # towers, bars, clock, emote, text, elixir, selected, pads
SIDE_NAME = {0: "ours", 1: "theirs"}


def parse_label(text):
    """12-column lines -> ([yolo 5-column lines], [sides]); a line with a coordinate off [0, 1] is dropped, ultralytics
    would reject the whole file for it."""
    rows, sides = [], []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        xywh = [float(v) for v in p[1:5]]
        if not all(0.0 <= v <= 1.0 for v in xywh):
            continue
        rows.append(f"{int(p[0])} {p[1]} {p[2]} {p[3]} {p[4]}")
        sides.append(int(p[5]) if len(p) > 5 else -1)
    return rows, sides


def side_crops(img_path, rows, frame_sides, split, stem):
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    for i, (row, side) in enumerate(zip(rows, frame_sides)):
        c, x, y, bw, bh = row.split()
        if int(c) in NOT_A_UNIT or side not in SIDE_NAME:
            continue
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        crop = img[max(0, int(y - bh / 2)):int(y + bh / 2) + 1, max(0, int(x - bw / 2)):int(x + bw / 2) + 1]
        if crop.size == 0:
            continue
        cv2.imwrite(str(SIDES / split / SIDE_NAME[side] / f"{stem}_{i}.jpg"), cv2.resize(crop, (48, 48)))


def convert(split, sides):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for name in SIDE_NAME.values():
        (SIDES / split / name).mkdir(parents=True, exist_ok=True)
    frames = boxes = 0
    for line in (SRC / f"{split}_annotation.txt").read_text().splitlines():
        rel = line.strip().lstrip("./")
        if not rel:
            continue
        img = SRC / rel
        stem = rel.rsplit(".", 1)[0].replace("/", "_")
        if not img.exists() or not img.with_suffix(".txt").exists():
            continue
        dst = OUT / "images" / split / (stem + img.suffix)
        if not dst.exists():
            os.link(img, dst)
        rows, frame_sides = parse_label(img.with_suffix(".txt").read_text())
        (OUT / "labels" / split / (stem + ".txt")).write_text("\n".join(rows) + "\n")
        sides[stem] = frame_sides
        side_crops(img, rows, frame_sides, split, stem)
        frames += 1
        boxes += len(rows)
    return frames, boxes


def main():
    names = dict(re.findall(r"^\s+(\d+):\s*(.+?)\s*$", (SRC / "ClashRoyale_detection.yaml").read_text(encoding="utf-8"), re.M))
    sides = {}
    for split in ("train", "val"):
        print(split, "%d frames, %d boxes" % convert(split, sides))
    (OUT / "sides.json").write_text(json.dumps(sides))
    (OUT / "data.yaml").write_text(f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
                                    + "".join(f"  {i}: {names[i]}\n" for i in sorted(names, key=int)))
    print(len(names), "classes ->", OUT / "data.yaml")


if __name__ == "__main__":
    r, s = parse_label("5 0.79 0.16 0.16 0.03 1 0 0 0 0 0 0\n0 0.5 0.13 0.2 0.16 0 3 0 0 0 0 0\n7 1.2 0.5 0.1 0.1 1 0 0 0 0 0 0\n")
    assert r == ["5 0.79 0.16 0.16 0.03", "0 0.5 0.13 0.2 0.16"] and s == [1, 0], (r, s)
    main()
