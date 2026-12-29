#!/usr/bin/env python3
"""
Build a demo GIF by running the trained detector on held-out RDD2022 validation photos.

Photos are sampled evenly from the labelled validation images, never by how well the model
does on them, so the GIF includes misses and false positives.

Usage:
    python scripts/make_demo_gif.py --weights models/best.pt --data datasets/rdd2022
"""

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terrapave import RoadDetector, draw_detections


def sample_images(dataset, count, exclude=()):
    """Pick `count` evenly spaced validation images that contain at least one labelled defect."""
    labels = [
        p
        for p in sorted((Path(dataset) / "labels" / "val").glob("*.txt"))
        if p.stat().st_size and not p.name.startswith(tuple(exclude))
    ]
    if not labels:
        raise FileNotFoundError(f"no labelled validation images under {dataset}")
    count = min(count, len(labels))
    picked = [labels[i * len(labels) // count] for i in range(count)]
    images = Path(dataset) / "images" / "val"
    return [next(images.glob(p.stem + ".*")) for p in picked]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--data", default="datasets/rdd2022", help="Prepared YOLO dataset directory")
    parser.add_argument("--out", default="assets/demo.gif")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=["United_States"],
        help="Countries to leave out (the US photos are copyrighted Google Street View images)",
    )
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--size", type=int, default=480, help="Width and height of the GIF")
    parser.add_argument("--ms", type=int, default=1200, help="Milliseconds per photo")
    args = parser.parse_args(argv)
    if not Path(args.weights).exists():
        parser.error(f"weights not found: {args.weights}")

    detector = RoadDetector(model_path=args.weights, conf_threshold=args.conf)
    if not detector.is_custom_model:
        parser.error(f"could not load {args.weights}")

    frames = []
    for path in sample_images(args.data, args.count, args.exclude):
        image = cv2.imread(str(path))
        result = detector.detect(image)
        annotated = draw_detections(image, result["detections"], result["road_quality"])
        scale = args.size / max(annotated.shape[:2])
        annotated = cv2.resize(annotated, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = Image.new("RGB", (args.size, args.size))
        photo = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        canvas.paste(photo, ((args.size - photo.width) // 2, (args.size - photo.height) // 2))
        frames.append(canvas.quantize(128))
        print(f"{path.name}: {len(result['detections'])} detections, PQI {result['road_quality']:.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=args.ms, loop=0, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
