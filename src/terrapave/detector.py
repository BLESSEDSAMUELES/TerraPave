"""
TerraPave road defect detector.

Wraps an Ultralytics YOLO model and turns its output into structured, resolution-independent
detections. Only detections whose class is a known road defect affect the quality score;
anything else (e.g. cars and people from a COCO fallback model) is reported but ignored.
"""

import logging
import os
from collections import deque
from collections.abc import Iterable
from typing import Any, Optional

import numpy as np

from .defects import match_defect
from .types import Detection, DetectionResult, Frame, FrameScore

logger = logging.getLogger(__name__)


class RoadDetector:
    FALLBACK_MODEL = "yolov8n.pt"
    HISTORY_SIZE = 30

    def __init__(
        self, model_path: Optional[str] = "models/best.pt", conf_threshold: float = 0.35, model: Any = None
    ) -> None:
        """
        Args:
            model_path (str): Path to trained road-defect YOLO weights.
            conf_threshold (float): Detection confidence threshold.
            model: Optional pre-built model object (anything callable like ``ultralytics.YOLO``
                with a ``names`` dict). Mainly useful for testing.
        """
        self.conf_threshold = conf_threshold
        self.model_path = model_path
        if model is not None:
            self.model, self.is_custom_model = model, True
        else:
            self.model, self.is_custom_model = self._load_model(model_path)
        self.class_names = self._resolve_class_names()
        self.detection_history: deque[FrameScore] = deque(maxlen=self.HISTORY_SIZE)

    def _load_model(self, model_path: Optional[str]) -> tuple[Any, bool]:
        """Load custom weights, falling back to the generic COCO YOLOv8n model."""
        from ultralytics import YOLO

        if model_path and os.path.exists(model_path):
            try:
                model = YOLO(model_path)
                logger.info("Loaded road defect model from '%s'", model_path)
                return model, True
            except Exception as exc:
                logger.warning("Failed to load '%s' (%s); falling back.", model_path, exc)

        logger.warning(
            "No road-defect weights at '%s'. Using generic COCO '%s': it cannot detect road "
            "defects, so road quality will stay at 1.0. Train one with scripts/train.py.",
            model_path,
            self.FALLBACK_MODEL,
        )
        return YOLO(self.FALLBACK_MODEL), False

    def _resolve_class_names(self) -> list[str]:
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            return [names[i] for i in sorted(names)]
        if isinstance(names, (list, tuple)):
            return list(names)
        return []

    @staticmethod
    def validate_frame(frame: Optional[Frame]) -> Frame:
        """Ensure the frame is a non-empty HxWx3 array. Frames are passed to YOLO as BGR."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame is empty or invalid.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected an HxWx3 BGR frame, got shape {frame.shape}.")
        return frame

    def detect(self, frame: Frame) -> DetectionResult:
        """
        Detect road defects in a BGR video frame.

        Returns:
            dict: ``detections`` (list), ``road_quality`` (float in [0, 1]), ``frame_shape``,
            ``is_custom_model``.
        """
        from .utils import calculate_road_quality_score

        self.validate_frame(frame)
        # Ultralytics expects numpy input in BGR order (as read by OpenCV); no conversion needed.
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        detections = self.parse_detections(results, frame.shape)
        road_quality = calculate_road_quality_score(detections)

        self.detection_history.append({"detections": detections, "road_quality": road_quality})

        return {
            "detections": detections,
            "road_quality": road_quality,
            "frame_shape": frame.shape,
            "is_custom_model": self.is_custom_model,
        }

    def parse_detections(self, results: Any, frame_shape: tuple[int, ...]) -> list[Detection]:
        """Convert YOLO results into detection dictionaries."""
        detections: list[Detection] = []
        if not results:
            return detections

        boxes_obj = results[0].boxes
        if boxes_obj is None or len(boxes_obj) == 0:
            return detections

        boxes = boxes_obj.xyxy.cpu().numpy()
        confidences = boxes_obj.conf.cpu().numpy()
        class_ids = boxes_obj.cls.cpu().numpy().astype(int)
        frame_area = float(frame_shape[0] * frame_shape[1]) or 1.0

        for box, conf, cid in zip(boxes, confidences, class_ids):
            cid = int(cid)
            cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            width = max(0.0, float(box[2] - box[0]))
            height = max(0.0, float(box[3] - box[1]))
            area = width * height
            detections.append(
                {
                    "bbox": [float(x) for x in box],
                    "confidence": float(conf),
                    "class_id": cid,
                    "class_name": str(cname),
                    "area": area,
                    "area_ratio": area / frame_area,
                    # A COCO fallback model never produces road defects, even if a label matches.
                    "is_defect": self.is_custom_model and match_defect(str(cname)) is not None,
                }
            )

        return detections

    @staticmethod
    def get_detection_summary(detections: Iterable[Detection]) -> tuple[dict[str, int], float]:
        """
        Count detections per class and compute an aggregate severity score over defects only.

        Returns:
            tuple: (counts by class name, total severity score)
        """
        summary: dict[str, int] = {}
        severity_score = 0.0
        for det in detections:
            cname = det["class_name"].lower()
            summary[cname] = summary.get(cname, 0) + 1
            if not det.get("is_defect", match_defect(cname) is not None):
                continue
            key = match_defect(cname)
            factor = 2.5 if key in ("pothole", "manhole_subsidence") else 1.5 if key and "crack" in key else 1.0
            severity_score += det["confidence"] * factor
        return summary, float(severity_score)
