#!/usr/bin/env python3
"""
Convert the RDD2022 road damage dataset (Pascal VOC XML) into a YOLO dataset.

Expected input (as extracted from the official RDD2022 release):
    <root>/<Country>/train/images/*.jpg
    <root>/<Country>/train/annotations/xmls/*.xml

Output:
    <out>/images/{train,val}/*.jpg
    <out>/labels/{train,val}/*.txt
    <out>/data.yaml
    <out>/stats.json

Only the four main damage types are kept (D00, D10, D20, D40); see terrapave/defects.py.
The train/val split is deterministic (hash of country + file stem), so re-running produces
the same split on any machine.

Usage:
    python scripts/prepare_rdd2022.py --root data/RDD2022 --out datasets/rdd2022
"""

import argparse
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terrapave.defects import DEFECT_CLASSES, RDD2022_CLASS_MAP

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def parse_voc(xml_path):
    """Return (width, height, [(class_name, xmin, ymin, xmax, ymax), ...]) for a VOC file."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = float(size.findtext("width", "0")) if size is not None else 0.0
    height = float(size.findtext("height", "0")) if size is not None else 0.0
    objects = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if box is None:
            continue
        coords = [float(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
        objects.append((name, *coords))
    return width, height, objects


def voc_to_yolo_lines(width, height, objects):
    """Convert VOC boxes to YOLO label lines, keeping only mapped classes and valid boxes."""
    lines, skipped = [], Counter()
    if width <= 0 or height <= 0:
        return lines, skipped
    for name, xmin, ymin, xmax, ymax in objects:
        target = RDD2022_CLASS_MAP.get(name)
        if target is None:
            skipped[name] += 1
            continue
        xmin, xmax = max(0.0, min(xmin, xmax)), min(width, max(xmin, xmax))
        ymin, ymax = max(0.0, min(ymin, ymax)), min(height, max(ymin, ymax))
        bw, bh = xmax - xmin, ymax - ymin
        if bw < 1 or bh < 1:
            skipped["degenerate_box"] += 1
            continue
        cls = DEFECT_CLASSES.index(target)
        cx, cy = (xmin + bw / 2) / width, (ymin + bh / 2) / height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}")
    return lines, skipped


def assign_split(key, val_fraction):
    digest = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if digest / 0xFFFFFFFF < val_fraction else "train"


def find_image(images_dir, stem):
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def convert(root, out, val_fraction=0.1, countries=None, drop_empty=False):
    root, out = Path(root), Path(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "images": Counter(),
        "boxes": Counter(),
        "skipped_labels": Counter(),
        "missing_images": 0,
        "empty_images": 0,
    }

    xml_files = sorted(root.glob("*/train/annotations/xmls/*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No RDD2022 annotations found under {root}/*/train/annotations/xmls")

    for xml_path in xml_files:
        country = xml_path.parents[3].name
        if countries and country not in countries:
            continue
        image_path = find_image(xml_path.parents[2] / "images", xml_path.stem)
        if image_path is None:
            stats["missing_images"] += 1
            continue

        width, height, objects = parse_voc(xml_path)
        lines, skipped = voc_to_yolo_lines(width, height, objects)
        stats["skipped_labels"].update(skipped)
        if not lines:
            stats["empty_images"] += 1
            if drop_empty:
                continue

        split = assign_split(f"{country}/{xml_path.stem}", val_fraction)
        name = f"{country}_{xml_path.stem}"
        shutil.copy2(image_path, out / "images" / split / f"{name}{image_path.suffix.lower()}")
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

        stats["images"][split] += 1
        for line in lines:
            stats["boxes"][DEFECT_CLASSES[int(line.split()[0])]] += 1

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(DEFECT_CLASSES))
    )
    serializable = {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()}
    (out / "stats.json").write_text(json.dumps(serializable, indent=2))
    return serializable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Extracted RDD2022 directory")
    parser.add_argument("--out", default="datasets/rdd2022", help="Output YOLO dataset directory")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--countries", nargs="*", help="Subset of countries, e.g. Japan India")
    parser.add_argument("--drop-empty", action="store_true", help="Skip images with no kept boxes")
    args = parser.parse_args(argv)

    stats = convert(args.root, args.out, args.val_fraction, args.countries, args.drop_empty)
    print(json.dumps(stats, indent=2))
    print(f"Dataset written to {args.out}/data.yaml")


if __name__ == "__main__":
    main()
