"""Train the hand-card classifier (YOLO11 classification).

    python -m src.training.dataset_builder cards   # build data/datasets/cards first
    python -m src.training.train_cards --epochs 50

Writes models/cards/best.pt. Training log (results.csv), curves and the confusion matrix land in the run folder.
"""
import argparse
import shutil
from pathlib import Path

from rich import print
from ultralytics import YOLO

TARGET_TOP1 = 0.95


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/datasets/cards")
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--project", default="runs/cards")
    ap.add_argument("--out", default="models/cards/best.pt")
    ap.add_argument("--export", default="torchscript", help="export format after training; '' to skip")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, fliplr=0.0,  # art never mirrors
                project=str(Path(args.project).resolve()), name="train", exist_ok=True, plots=True)
    run_dir = Path(model.trainer.save_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model.trainer.best, args.out)

    top1 = model.trainer.metrics["metrics/accuracy_top1"]
    verdict = "[green]meets target" if top1 >= TARGET_TOP1 else "[red]below target"
    print(f"val top-1 accuracy {top1:.3f} (target {TARGET_TOP1}) {verdict}")
    print(f"model -> {args.out}\nlog, curves, confusion matrix -> {run_dir}")
    if args.export:
        print(f"exported -> {YOLO(args.out).export(format=args.export, imgsz=args.imgsz)}")


if __name__ == "__main__":
    main()
