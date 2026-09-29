"""Train the troop detector (YOLO11 detection).

    python -m src.training.dataset_builder units   # build data/datasets/units first
    python -m src.training.train_units --epochs 100

Writes models/units/best.pt. Training log (results.csv), PR curves and the confusion matrix land in the run folder.
"""
import argparse
import shutil
from pathlib import Path

from rich import print
from ultralytics import YOLO

TARGET_MAP50 = 0.85


def fine_tune(lr0):
    """Trainer options for a fine-tune at the learning rate lr0 (None: the trainer's own choice). Ultralytics'
    'optimizer=auto' ignores lr0 and picks its own rate, so a given rate names the optimizer too."""
    return {"lr0": lr0, "optimizer": "SGD"} if lr0 is not None else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/datasets/units/data.yaml")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960, help="frames are 540x960; full size keeps skeletons visible")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--project", default="runs/units")
    ap.add_argument("--out", default="models/units/best.pt")
    ap.add_argument("--export", default="torchscript", help="export format after training; '' to skip")
    ap.add_argument("--lr0", type=float, default=None, help="first learning rate (SGD); 0.002 to fine-tune given weights")
    ap.add_argument("--keep", choices=("best", "last"), default="best",
                    help="the epoch copied to --out: the trainer's best by its fitness, or the last")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                flipud=0.0,  # up/down flips would swap the two players' halves
                project=str(Path(args.project).resolve()), name="train", exist_ok=True, plots=True,
                **fine_tune(args.lr0))
    run_dir = Path(model.trainer.save_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model.trainer.last if args.keep == "last" else model.trainer.best, args.out)

    map50 = model.trainer.metrics["metrics/mAP50(B)"]
    verdict = "[green]meets target" if map50 >= TARGET_MAP50 else "[red]below target"
    print(f"val mAP50 {map50:.3f} (target {TARGET_MAP50}) {verdict}")
    print(f"model -> {args.out}\nlog, curves, confusion matrix -> {run_dir}")
    if args.export:
        print(f"exported -> {YOLO(args.out).export(format=args.export, imgsz=args.imgsz)}")


if __name__ == "__main__":
    main()
