#!/usr/bin/env python3
"""
Evaluate road-defect weights on the validation split and write a model card.

Produces reports/model_card.json and reports/MODEL_CARD.md with overall and per-class
precision, recall, mAP@50 and mAP@50-95, plus per-image latency measured by Ultralytics.
These are the only numbers the README should quote.

Usage:
    python scripts/evaluate.py --weights models/best.pt --data datasets/rdd2022/data.yaml
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path


def build_report(metrics, weights, data, imgsz, device):
    box = metrics.box
    names = metrics.names
    per_class = []
    for idx, cls in enumerate(metrics.ap_class_index):
        p, r, ap50, ap = box.class_result(idx)
        per_class.append(
            {
                "class": names[int(cls)],
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "map50": round(float(ap50), 4),
                "map50_95": round(float(ap), 4),
            }
        )
    return {
        "weights": str(weights),
        "data": str(data),
        "imgsz": imgsz,
        "device": str(device),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "latency_ms_per_image": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }


def to_markdown(report):
    o = report["overall"]
    lines = [
        "# TerraPave model card",
        "",
        f"- Weights: `{report['weights']}`",
        f"- Data: `{report['data']}` (validation split)",
        "- Caveat: this split also selected the best epoch, so scores are slightly optimistic. "
        "RDD2022's official test labels are not public.",
        f"- Image size: {report['imgsz']} | Device: {report['device']} | Evaluated: {report['evaluated_at']}",
        "",
        "| Class | Precision | Recall | mAP@50 | mAP@50-95 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    keys = ("precision", "recall", "map50", "map50_95")
    for c in report["per_class"]:
        lines.append(f"| {c['class']} | " + " | ".join(f"{c[k]:.3f}" for k in keys) + " |")
    lines.append("| **all** | " + " | ".join(f"**{o[k]:.3f}**" for k in keys) + " |")
    lat = report["latency_ms_per_image"]
    lines += ["", "Latency (ms/image): " + ", ".join(f"{k} {v}" for k, v in lat.items()), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--data", default="datasets/rdd2022/data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args(argv)

    import torch
    from ultralytics import YOLO

    device_name = args.device or "auto"
    if torch.cuda.is_available() and args.device != "cpu":
        device_name = torch.cuda.get_device_name(0)

    metrics = YOLO(args.weights).val(
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        split="val",
        project=str(Path("runs/val").resolve()),
        exist_ok=True,
    )
    report = build_report(metrics, args.weights, args.data, args.imgsz, device_name)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_card.json").write_text(json.dumps(report, indent=2))
    (out / "MODEL_CARD.md").write_text(to_markdown(report))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
