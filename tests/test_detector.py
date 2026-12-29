"""Unit tests for RoadDetector (no real model weights are loaded)."""

import os
import unittest

import numpy as np

from terrapave import RoadDetector
from terrapave.defects import DEFECT_CLASSES
from tests.fakes import FakeYOLO


class TestRoadDetector(unittest.TestCase):
    def make(self, boxes=(), names=DEFECT_CLASSES, custom=True):
        detector = RoadDetector(model=FakeYOLO(names, boxes))
        detector.is_custom_model = custom
        return detector

    def test_validate_frame_rejects_bad_input(self):
        for bad in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.uint8)):
            with self.assertRaises(ValueError):
                RoadDetector.validate_frame(bad)

    def test_frame_passed_to_model_unchanged_bgr(self):
        detector = self.make()
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[..., 0] = 255  # pure blue in BGR
        detector.detect(frame)
        sent = detector.model.calls[0]
        self.assertTrue(np.array_equal(sent, frame), "frame must reach YOLO in BGR order")

    def test_blank_frame_is_pristine(self):
        res = self.make().detect(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(res["road_quality"], 1.0)
        self.assertEqual(res["detections"], [])

    def test_custom_model_defects_lower_quality(self):
        pothole = DEFECT_CLASSES.index("pothole")
        detector = self.make(boxes=[(100, 100, 250, 220, 0.9, pothole)])
        res = detector.detect(np.zeros((480, 640, 3), np.uint8))
        det = res["detections"][0]
        self.assertEqual(det["class_name"], "pothole")
        self.assertTrue(det["is_defect"])
        self.assertAlmostEqual(det["area_ratio"], 150 * 120 / (480 * 640), places=5)
        self.assertLess(res["road_quality"], 1.0)

    def test_coco_fallback_objects_do_not_affect_quality(self):
        # A car and a person seen by a generic COCO model must not count as road damage.
        detector = self.make(
            names=["person", "bicycle", "car"],
            custom=False,
            boxes=[(0, 0, 300, 300, 0.95, 2), (10, 10, 50, 120, 0.9, 0)],
        )
        res = detector.detect(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(len(res["detections"]), 2)
        self.assertFalse(any(d["is_defect"] for d in res["detections"]))
        self.assertEqual(res["road_quality"], 1.0)

    def test_quality_is_resolution_independent(self):
        pothole = DEFECT_CLASSES.index("pothole")
        small = self.make(boxes=[(64, 48, 192, 144, 0.8, pothole)])
        big = self.make(boxes=[(192, 144, 576, 432, 0.8, pothole)])  # same box, 3x resolution
        q_small = small.detect(np.zeros((480, 640, 3), np.uint8))["road_quality"]
        q_big = big.detect(np.zeros((1440, 1920, 3), np.uint8))["road_quality"]
        self.assertAlmostEqual(q_small, q_big, places=6)

    def test_history_is_bounded(self):
        detector = self.make()
        frame = np.zeros((32, 32, 3), np.uint8)
        for _ in range(RoadDetector.HISTORY_SIZE + 5):
            detector.detect(frame)
        self.assertEqual(len(detector.detection_history), RoadDetector.HISTORY_SIZE)

    def test_detection_summary_ignores_non_defects(self):
        detections = [
            {"class_name": "pothole", "confidence": 0.9, "is_defect": True},
            {"class_name": "alligator_crack", "confidence": 0.8, "is_defect": True},
            {"class_name": "car", "confidence": 0.99, "is_defect": False},
        ]
        summary, severity = RoadDetector.get_detection_summary(detections)
        self.assertEqual(summary, {"pothole": 1, "alligator_crack": 1, "car": 1})
        self.assertAlmostEqual(severity, 0.9 * 2.5 + 0.8 * 1.5)


@unittest.skipUnless(os.path.exists("yolov8n.pt"), "yolov8n.pt not available locally")
class TestRoadDetectorIntegration(unittest.TestCase):
    def test_fallback_model_runs(self):
        detector = RoadDetector(model_path="does/not/exist.pt")
        self.assertFalse(detector.is_custom_model)
        res = detector.detect(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(res["road_quality"], 1.0)


if __name__ == "__main__":
    unittest.main()
