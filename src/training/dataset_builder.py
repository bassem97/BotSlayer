"""Dataset tools.

  label-cards  videos -> hand/next-card crops (both players' on replays) in data/cards/_unsorted/, then group-cards
  group-cards  re-sort data/cards/_unsorted/: by the card model once one exists, else into look-alike group_* folders.
               Look at overview_*.png, write each group's card name in names.txt ("empty" for non-cards)
  apply-names  move the named groups into data/cards/<Card>/
  cards        data/cards/<Card>/*.png -> data/datasets/cards/{train,val}/<Card>/ (+ augmented train copies)
  label-units  draw boxes on data/frames/**/*.jpg -> YOLO labels in data/labels/
  units        data/frames + data/labels -> data/datasets/units/ + data.yaml

    python -m src.capture.frame_extractor data/raw_videos       # frames for label-units
    python -m src.training.dataset_builder label-cards data/raw_videos
    python -m src.training.dataset_builder cards
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.capture.frame_extractor import find_videos
from src.capture.video_reader import VideoReader
from src.config import SETTINGS_PATH, load_settings
from src.vision.card_detector import CardDetector
from src.vision.ui_regions import UIRegions

IMG_EXTS = {".png", ".jpg", ".jpeg"}


EMBED_MODEL = "yolo11n-cls.pt"  # ImageNet-pretrained: its features group card art without any training
GREY = "_greyed"  # greyed-out cards (elixir short) wait here for a model: their faded art groups badly
MISC = "_misc"  # groups too small to be worth naming


def label_cards(src, cfg, out="data/cards/_unsorted", every=0.25):
    """Cut hand/next-card crops out of the videos into out/_new/, then group everything in out/ for naming."""
    ui = UIRegions(cfg["ui"])
    new = Path(out) / "_new"
    new.mkdir(parents=True, exist_ok=True)
    n = 0
    for video in find_videos(src):
        with VideoReader(video, cfg["video"]["process_width"]) as reader:
            step = max(1, round(every * reader.fps))
            # One name per crop position: f1..f4 our slots, f5 our next card, e1..e5 the opponent's (replays).
            names = [f"{team[0]}{slot}" for team in ui.teams for slot in range(1, 6)]
            last = [None] * len(names)
            for frame, _ in tqdm(reader.frames(step), total=reader.count(step), desc=video.name):
                for i, c in enumerate(c for team in ui.teams for c in ui.get_card_regions(frame, team)):
                    if last[i] is not None and cv2.absdiff(c, last[i]).mean() < 3:
                        continue  # slot unchanged since the last sample: a duplicate adds nothing
                    last[i] = c
                    cv2.imwrite(str(new / f"{video.stem}_{reader.index:06d}_{names[i]}.png"), c)
                    n += 1
    print(f"{n} new crops")
    group_cards(cfg, out)


def _saturation(img):
    """Mean saturation of the card art (crop centre, away from the panel background)."""
    h, w = img.shape[:2]
    return cv2.cvtColor(img[h // 5:h * 4 // 5, w // 6:w * 5 // 6], cv2.COLOR_BGR2HSV)[..., 1].mean()


def _group(imgs, max_dist):
    """Average-linkage clusters of pretrained-CNN features -> one group id per image."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from ultralytics import YOLO

    if len(imgs) < 2:
        return np.ones(len(imgs), int)
    model = YOLO(EMBED_MODEL)
    E = np.stack([e.cpu().numpy() for i in range(0, len(imgs), 256)
                  for e in model.embed(imgs[i:i + 256], verbose=False)])
    E -= E.mean(0)  # drop what every crop shares (card frame, panel background) so the art decides
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    # ponytail: linkage needs O(n^2) memory, fine for ~15k ungrouped crops; micro-cluster first if it outgrows that
    return fcluster(linkage(E, "average", metric="cosine"), max_dist, "distance")


def group_cards(cfg, folder="data/cards/_unsorted", max_dist=0.4, min_size=5):
    """Re-sort every crop under `folder` for naming, from scratch each run.

    Card model confident -> <Card>/. Otherwise greyed-out -> _greyed/, and colored crops are grouped by look into
    group_000 (largest), group_001, ... Writes overview_*.png (samples per folder) and names.txt to fill in.
    """
    folder = Path(folder)
    files = sorted(folder.rglob("*.png"))
    if not files:
        raise SystemExit(f"no crops under {folder}: run label-cards first")
    imgs = [cv2.imread(str(f)) for f in files]
    detector, min_conf = CardDetector(cfg["models"]["cards"]), cfg["models"]["card_min_conf"]
    preds = [p for i in range(0, len(imgs), 256) for p in detector.predict(imgs[i:i + 256])]
    target, colored = {}, []
    for i, (label, conf) in enumerate(preds):
        if label and conf >= min_conf:
            target[i] = label
        elif _saturation(imgs[i]) < 45:
            target[i] = GREY
        else:
            colored.append(i)
    groups = _group([imgs[i] for i in colored], max_dist)
    rank = {g: r for r, g in enumerate(np.argsort(-np.bincount(groups)))}
    sizes = np.bincount(groups)
    for i, g in zip(colored, groups):
        target[i] = f"group_{rank[g]:03d}" if sizes[g] >= min_size else MISC

    for i, name in target.items():
        (folder / name).mkdir(exist_ok=True)
        if files[i].parent != folder / name:
            files[i].rename(folder / name / files[i].name)
    for d in sorted(folder.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    counts = {}
    for i, name in target.items():
        counts.setdefault(name, []).append(i)
    order = sorted((n for n in counts if not n.startswith("_")), key=lambda n: -len(counts[n]))
    _overview(folder, order, counts, imgs)
    lines = ["# <folder> = <card name>. See overview_*.png. Same name on several lines = merged.",
             "# 'empty' = not a card (background, loading screen, emote). Blank or 'skip' = leave it unsorted.",
             "# Then: python -m src.training.dataset_builder apply-names"]
    lines += [f"{n} = {'' if n.startswith('group_') else n}" for n in order]
    (folder / "names.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(order)} folders to name ({len(counts.get(GREY, []))} greyed crops wait in {GREY}/, "
          f"{len(counts.get(MISC, []))} in {MISC}/) -> {folder / 'names.txt'}")


def _overview(folder, order, members, imgs, per_sheet=30):
    for old in folder.glob("overview_*.png"):
        old.unlink()
    rng = np.random.default_rng(0)
    rows = []
    for name in order:
        ids = members[name]
        tiles = [cv2.resize(imgs[i], (50, 66)) for i in rng.choice(ids, size=min(10, len(ids)), replace=False)]
        tiles += [np.zeros((66, 50, 3), np.uint8)] * (10 - len(tiles))
        label = np.zeros((66, 150, 3), np.uint8)
        cv2.putText(label, name[:14], (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(label, f"{len(ids)} crops", (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([label] + tiles))
    for k in range(0, len(rows), per_sheet):
        cv2.imwrite(str(folder / f"overview_{k // per_sheet + 1}.png"), np.vstack(rows[k:k + per_sheet]))


def apply_names(folder="data/cards/_unsorted", dest="data/cards"):
    """Move every folder named in names.txt into dest/<card name>/ (merging folders given the same name)."""
    folder = Path(folder)
    moved = dupes = 0
    for line in (folder / "names.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0]
        if "=" not in line:
            continue
        src, name = (s.strip() for s in line.split("=", 1))
        if not name or name == "skip" or not (folder / src).is_dir():
            continue
        (Path(dest) / name).mkdir(parents=True, exist_ok=True)
        for f in (folder / src).glob("*.png"):
            if (Path(dest) / name / f.name).exists():  # the same crop from an earlier batch: already there
                dupes += 1
                continue
            f.rename(Path(dest) / name / f.name)
            moved += 1
        if not any((folder / src).iterdir()):
            (folder / src).rmdir()
    print(f"{moved} crops moved into {dest}/<card>/" + (f"; {dupes} already there, left in {folder}" if dupes else ""))


def augment(img, rng):
    """One random mix of what varies between recordings and devices."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:  # scaling: other device resolutions
        s = rng.uniform(0.5, 0.9)
        img = cv2.resize(cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s)))), (w, h))
    if rng.random() < 0.3:  # UI boxes never sit exactly on the card
        dx, dy = rng.integers(-(w // 20), w // 20 + 1), rng.integers(-(h // 20), h // 20 + 1)
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:  # UI variation: card greyed out while elixir is short
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = cv2.addWeighted(img, 0.3, gray, 0.7, 0)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-25, 25))  # brightness
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.5:  # compression artifacts
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 60))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def build_cards(src="data/cards", out="data/datasets/cards", val_frac=0.2, n_aug=4, seed=0, max_per_class=None):
    rng = np.random.default_rng(seed)
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    for class_dir in sorted(p for p in Path(src).iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
        if max_per_class and len(files) > max_per_class:  # evenly spread over the sorted clips, so every clip stays
            files = [files[round(i * len(files) / max_per_class)] for i in range(max_per_class)]
        if len(files) < 2:  # every class needs a train and a val image, or class indices disagree between splits
            print(f"skip {class_dir.name}: {len(files)} image(s), need 2+")
            continue
        # ponytail: split on sorted names (video, then frame) so near-identical neighbouring frames don't leak
        # into val. Split by whole recording once each card appears in several videos.
        cut = len(files) - max(1, round(len(files) * val_frac))
        for split, chunk in (("train", files[:cut]), ("val", files[cut:])):
            d = out / split / class_dir.name
            d.mkdir(parents=True, exist_ok=True)
            for f in chunk:
                img = cv2.imread(str(f))
                cv2.imwrite(str(d / f"{f.stem}.png"), img)
                for k in range(n_aug if split == "train" else 0):
                    cv2.imwrite(str(d / f"{f.stem}_aug{k}.png"), augment(img, rng))
        print(f"{class_dir.name}: {cut} train (+{cut * n_aug} aug), {len(files) - cut} val")


def label_units(classes, frames="data/frames", labels="data/labels"):
    labels = Path(labels)
    labels.mkdir(parents=True, exist_ok=True)
    todo = [f for f in sorted(Path(frames).rglob("*.jpg")) if not (labels / f"{f.stem}.txt").exists()]
    print(f"{len(todo)} unlabeled frames. Drag a box + ENTER for each unit, ESC when done with the frame.")
    print("Then press the class key per box: " + "  ".join(f"{i}={c}" for i, c in enumerate(classes))
          + "  (s = drop box, q = quit). No boxes: ENTER saves the frame as empty, s skips it, q quits.")
    for f in todo:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        rois = cv2.selectROIs("frame", img, showCrosshair=False)
        lines = []
        if len(rois) == 0:
            key = chr(cv2.waitKey(0) & 0xFF)
            if key == "q":
                break
            if key == "s":
                continue
        for x, y, bw, bh in rois:
            view = img.copy()
            cv2.rectangle(view, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.imshow("frame", view)
            key = chr(cv2.waitKey(0) & 0xFF)
            if key == "q":
                cv2.destroyAllWindows()
                return
            if key.isdigit() and int(key) < len(classes):
                lines.append(f"{key} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        (labels / f"{f.stem}.txt").write_text("\n".join(lines))
    cv2.destroyAllWindows()


def build_units(classes, frames="data/frames", labels="data/labels", out="data/datasets/units", val_frac=0.2):
    pairs = [(f, Path(labels) / f"{f.stem}.txt") for f in sorted(Path(frames).rglob("*.jpg"))]
    pairs = [(f, lbl) for f, lbl in pairs if lbl.exists()]
    if len(pairs) < 2:
        raise SystemExit(f"need 2+ labeled frames, found {len(pairs)}: run label-units first")
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    cut = len(pairs) - max(1, round(len(pairs) * val_frac))  # same leak-avoiding sorted split as cards
    for split, chunk in (("train", pairs[:cut]), ("val", pairs[cut:])):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for f, lbl in chunk:
            shutil.copy(f, out / "images" / split / f.name)
            shutil.copy(lbl, out / "labels" / split / lbl.name)
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "names": dict(enumerate(classes))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"{cut} train, {len(pairs) - cut} val -> {out / 'data.yaml'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["label-cards", "group-cards", "apply-names", "cards", "label-units", "units"])
    ap.add_argument("src", nargs="?", default="data/raw_videos", help="label-cards: video file or folder")
    ap.add_argument("--every", type=float, default=0.25, help="label-cards: seconds between samples")
    ap.add_argument("--max-dist", type=float, default=0.4,
                    help="group-cards: lower = smaller, purer groups; higher = fewer groups, more mixing")
    ap.add_argument("--aug", type=int, default=4, help="cards: augmented copies per train image")
    ap.add_argument("--max-per-class", type=int, help="cards: at most this many crops per card (evenly spread)")
    ap.add_argument("--config", default=SETTINGS_PATH, help="settings file for the videos' screen layout")
    ap.add_argument("--unsorted", default="data/cards/_unsorted",
                    help="label-cards/group-cards/apply-names: working folder (one per batch keeps its names.txt)")
    args = ap.parse_args()
    cfg = load_settings(args.config)
    classes = cfg["units"]["classes"]
    if args.command == "label-cards":
        label_cards(args.src, cfg, out=args.unsorted, every=args.every)
    elif args.command == "group-cards":
        group_cards(cfg, folder=args.unsorted, max_dist=args.max_dist)
    elif args.command == "apply-names":
        apply_names(folder=args.unsorted)
    elif args.command == "cards":
        build_cards(n_aug=args.aug, max_per_class=args.max_per_class)
    elif args.command == "label-units":
        label_units(classes)
    else:
        build_units(classes)


if __name__ == "__main__":
    main()
