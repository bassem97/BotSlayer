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
    ap.add_argument("--lr0", type=float, default=None, help="first learning rate; 0.002 to fine-tune given weights")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                flipud=0.0,  # up/down flips would swap the two players' halves
                project=str(Path(args.project).resolve()), name="train", exist_ok=True, plots=True,
                **({"lr0": args.lr0} if args.lr0 else {}))
    run_dir = Path(model.trainer.save_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model.trainer.best, args.out)

    map50 = model.trainer.metrics["metrics/mAP50(B)"]
    verdict = "[green]meets target" if map50 >= TARGET_MAP50 else "[red]below target"
    print(f"val mAP50 {map50:.3f} (target {TARGET_MAP50}) {verdict}")
    print(f"model -> {args.out}\nlog, curves, confusion matrix -> {run_dir}")
    if args.export:
        print(f"exported -> {YOLO(args.out).export(format=args.export, imgsz=args.imgsz)}")


if __name__ == "__main__":
    main()
