"""Tests for the RDD2022 VOC -> YOLO converter using a tiny generated fixture."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_rdd2022 as prep  # noqa: E402

VOC = """<annotation>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  {objects}
</annotation>"""
OBJ = "<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"


def make_sample(root, country, stem, objects):
    images = root / country / "train" / "images"
    xmls = root / country / "train" / "annotations" / "xmls"
    images.mkdir(parents=True, exist_ok=True)
    xmls.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(images / f"{stem}.jpg"), np.zeros((600, 600, 3), np.uint8))
    body = "".join(OBJ.format(n=n, a=a, b=b, c=c, d=d) for n, a, b, c, d in objects)
    (xmls / f"{stem}.xml").write_text(VOC.format(objects=body))


class TestPrepareRDD2022(unittest.TestCase):
    def test_voc_to_yolo_maps_and_filters(self):
        objects = [("D40", 0, 0, 300, 150), ("D43", 0, 0, 10, 10), ("D00", 50, 50, 50, 80)]
        lines, skipped = prep.voc_to_yolo_lines(600, 600, objects)
        self.assertEqual(lines, ["3 0.250000 0.125000 0.500000 0.250000"])
        self.assertEqual(skipped["D43"], 1)
        self.assertEqual(skipped["degenerate_box"], 1)

    def test_split_is_deterministic(self):
        self.assertEqual(prep.assign_split("Japan/x", 0.1), prep.assign_split("Japan/x", 0.1))

    def test_convert_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "RDD2022", Path(tmp) / "yolo"
            make_sample(root, "Japan", "Japan_000001", [("D20", 10, 10, 110, 60)])
            make_sample(root, "India", "India_000001", [("Repair", 10, 10, 50, 50)])
            stats = prep.convert(root, out, val_fraction=0.0)

            self.assertEqual(stats["images"], {"train": 2})
            self.assertEqual(stats["boxes"], {"alligator_crack": 1})
            self.assertEqual(stats["empty_images"], 1)
            label = (out / "labels" / "train" / "Japan_Japan_000001.txt").read_text().split()
            self.assertEqual(label[0], "2")
            self.assertIn("2: alligator_crack", (out / "data.yaml").read_text())

            only_japan = prep.convert(root, Path(tmp) / "jp", val_fraction=0.0,
                                      countries=["Japan"], drop_empty=True)
            self.assertEqual(only_japan["images"], {"train": 1})

    def test_missing_annotations_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                prep.convert(tmp, Path(tmp) / "out")


if __name__ == "__main__":
    unittest.main()
