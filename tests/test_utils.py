"""Unit tests for scoring, rendering and synthetic-data utilities."""

import unittest

import numpy as np

from terrapave import (
    SustainabilityAnalyzer,
    calculate_road_quality_score,
    create_sustainability_dashboard,
    draw_detections,
    generate_synthetic_road_frame,
)
from terrapave.defects import match_defect


class TestQualityScore(unittest.TestCase):
    def test_pristine(self):
        self.assertEqual(calculate_road_quality_score([]), 1.0)

    def test_defects_lower_score(self):
        detections = [
            {"class_name": "pothole", "confidence": 0.9, "area_ratio": 0.03},
            {"class_name": "alligator_crack", "confidence": 0.8, "area_ratio": 0.03},
        ]
        # area_scale = 1 at the reference ratio: 1 - (0.45*0.9 + 0.30*0.8)
        self.assertAlmostEqual(calculate_road_quality_score(detections), 1 - 0.405 - 0.24, places=6)

    def test_non_defects_ignored(self):
        detections = [{"class_name": "car", "confidence": 0.99, "area_ratio": 0.5}]
        self.assertEqual(calculate_road_quality_score(detections), 1.0)

    def test_explicit_is_defect_flag_wins(self):
        detections = [{"class_name": "pothole", "confidence": 0.99, "area_ratio": 0.1, "is_defect": False}]
        self.assertEqual(calculate_road_quality_score(detections), 1.0)

    def test_score_bounded(self):
        many = [{"class_name": "pothole", "confidence": 1.0, "area_ratio": 0.5}] * 20
        self.assertEqual(calculate_road_quality_score(many), 0.0)

    def test_legacy_pixel_area_supported(self):
        legacy = [{"class_name": "pothole", "confidence": 0.9, "area": 0.03 * 640 * 480}]
        modern = [{"class_name": "pothole", "confidence": 0.9, "area_ratio": 0.03}]
        self.assertAlmostEqual(calculate_road_quality_score(legacy), calculate_road_quality_score(modern))

    def test_match_defect_prefers_specific_class(self):
        self.assertEqual(match_defect("Alligator_Crack"), "alligator_crack")
        self.assertEqual(match_defect("hairline crack"), "crack")
        self.assertIsNone(match_defect("truck"))


class TestRendering(unittest.TestCase):
    def test_draw_detections(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        dets = [{"bbox": [100, 100, 200, 200], "confidence": 0.85, "class_name": "pothole", "area": 10000}]
        annotated = draw_detections(frame, dets, 0.65)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertTrue((annotated != 0).any())
        self.assertFalse(frame.any(), "input frame must not be modified")

    def test_quality_label_stays_inside_its_box(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for quality in (1.0, 0.75, 0.6, 0.1):
            annotated = draw_detections(frame, [], quality)
            white = (annotated[14:49, :440] == 255).all(axis=2)
            border = (annotated[30, :440] != 0).any(axis=1).nonzero()[0].max()
            self.assertLess(white.any(axis=0).nonzero()[0].max(), border - 2)

    def test_simulated_watermark(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        plain = draw_detections(frame, [], 1.0)
        marked = draw_detections(frame, [], 1.0, simulated=True)
        self.assertFalse(np.array_equal(plain[40:60, 460:640], marked[40:60, 460:640]))

    def test_dashboard(self):
        analyzer = SustainabilityAnalyzer()
        panel = create_sustainability_dashboard(analyzer, analyzer.calculate_route_efficiency(0.75, 10.0))
        self.assertEqual(panel.shape, (320, 720, 3))


class TestSynthetic(unittest.TestCase):
    def test_frame_shape(self):
        self.assertEqual(generate_synthetic_road_frame(15, 640, 480).shape, (480, 640, 3))

    def test_annotations_match_defect_cycle(self):
        _, none = generate_synthetic_road_frame(5, return_annotations=True)
        frame, some = generate_synthetic_road_frame(50, return_annotations=True)
        self.assertEqual(none, [])
        self.assertEqual(len(some), 1)
        x1, y1, x2, y2 = map(int, some[0]["bbox"])
        # The ground-truth box covers the dark pothole drawn on the asphalt.
        self.assertLess(frame[y1:y2, x1:x2].mean(), frame.mean())
        self.assertLess(calculate_road_quality_score(some), 1.0)


if __name__ == "__main__":
    unittest.main()
