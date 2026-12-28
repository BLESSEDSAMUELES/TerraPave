#!/usr/bin/env python3
"""
Fine-tune a YOLO model on the prepared RDD2022 dataset and install the best weights.

Usage:
    python scripts/train.py --data datasets/rdd2022/data.yaml --epochs 100 --device 0
"""

import argparse
import shutil
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/rdd2022/data.yaml")
    parser.add_argument("--model", default="yolov8s.pt", help="Pretrained checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="e.g. 0, 0,1 or cpu")
    parser.add_argument("--project", default="runs/train", help="Directory that holds training runs")
    parser.add_argument("--name", default="rdd2022")
    parser.add_argument("--fraction", type=float, default=1.0, help="Share of training images to use")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from its last checkpoint, if there is one")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--install-to", default="models/best.pt",
                        help="Copy best weights here (empty string to skip)")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    # Absolute path: Ultralytics nests relative project paths under its own runs directory.
    project = Path(args.project).resolve()
    last = project / args.name / "weights" / "last.pt"
    if args.resume and last.exists():
        model = YOLO(str(last))
        # Ultralytics sets epoch to -1 once training has finished; such a run cannot be resumed.
        if model.ckpt.get("epoch", -1) >= 0:
            print(f"Resuming from {last}")
            model.train(resume=True)
        else:
            print(f"Training in {last.parent.parent} already finished")
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            fraction=args.fraction,
            project=str(project),
            name=args.name,
            seed=args.seed,
            deterministic=True,
            exist_ok=True,
        )

    best = last.with_name("best.pt")
    print(f"Best weights: {best}")
    if args.install_to:
        target = Path(args.install_to)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        print(f"Installed to {target}. Next: python scripts/evaluate.py --weights {target}")


if __name__ == "__main__":
    main()
