"""Tests for model-card generation in scripts/evaluate.py (no model or dataset needed)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402


class _Box:
    mp, mr, map50, map = 0.6, 0.5, 0.55, 0.3
    _rows = {0: (0.7, 0.6, 0.65, 0.35), 1: (0.5, 0.4, 0.45, 0.25)}

    def class_result(self, i):
        return self._rows[i]


class TestEvaluateReport(unittest.TestCase):
    def test_report_and_markdown(self):
        metrics = SimpleNamespace(box=_Box(), names={0: "longitudinal_crack", 3: "pothole"},
                                  ap_class_index=[0, 3],
                                  speed={"preprocess": 0.51, "inference": 4.2, "postprocess": 1.0})
        report = evaluate.build_report(metrics, "models/best.pt", "data.yaml", 640, "cpu")
        self.assertEqual([c["class"] for c in report["per_class"]], ["longitudinal_crack", "pothole"])
        self.assertEqual(report["overall"]["map50"], 0.55)
        self.assertEqual(report["latency_ms_per_image"]["inference"], 4.2)
        md = evaluate.to_markdown(report)
        self.assertIn("| pothole | 0.500 | 0.400 | 0.450 | 0.250 |", md)


if __name__ == "__main__":
    unittest.main()
