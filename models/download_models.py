#!/usr/bin/env python3
"""
Fetch the generic YOLOv8n checkpoint into models/ and optionally export it to ONNX.

Note: YOLOv8n is trained on COCO and cannot detect road defects. It only lets the pipeline
run end to end. Road-defect weights come from scripts/train.py (saved as models/best.pt).
"""

import argparse
import shutil
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent


def setup_models(export_onnx=False):
    from ultralytics import YOLO

    target = MODELS_DIR / "yolov8n.pt"
    model = YOLO(str(target) if target.exists() else "yolov8n.pt")
    if not target.exists() and Path(model.ckpt_path).exists():
        shutil.copy2(model.ckpt_path, target)
    print(f"[TerraPave] Baseline weights: {target}")

    if export_onnx:
        exported = Path(YOLO(str(target)).export(format="onnx"))
        print(f"[TerraPave] ONNX export: {exported}")

    print(
        "[TerraPave] Train road-defect weights with scripts/train.py; "
        f"they will be installed at {MODELS_DIR / 'best.pt'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", action="store_true", help="Also export the baseline model to ONNX")
    setup_models(parser.parse_args().onnx)
