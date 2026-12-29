"""
TerraPave Visualization, Quality Scoring, and Synthetic Testing Utilities
"""

from collections.abc import Iterable
from datetime import datetime
from typing import Literal, Union, overload

import cv2
import numpy as np

from .analyzer import SustainabilityAnalyzer
from .defects import class_color, match_defect, severity_weight
from .types import Detection, Frame, SegmentMetrics

# Reference defect size as a fraction of the frame (~10k px on a 640x480 frame).
REFERENCE_AREA_RATIO = 0.03
# Frame area assumed when a detection only carries a pixel ``area`` (legacy callers).
_LEGACY_FRAME_AREA = 640.0 * 480.0


def _is_defect(detection: Detection) -> bool:
    if "is_defect" in detection:
        return bool(detection["is_defect"])
    return match_defect(detection["class_name"]) is not None


def calculate_road_quality_score(detections: Iterable[Detection]) -> float:
    """
    Pavement Quality Index (PQI) in [0, 1] from detected defects (1.0 = no visible defects).

    Q = max(0, 1 - sum_i w_i * c_i * clip(sqrt(a_i / a_ref), 0.8, 1.5))

    where a_i is the box area as a fraction of the frame, so the score does not depend on
    camera resolution. Detections that are not road defects are ignored.
    """
    total_penalty = 0.0
    for det in detections:
        if not _is_defect(det):
            continue
        if "area_ratio" in det:
            area_ratio = float(det["area_ratio"])
        else:
            area_ratio = float(det.get("area", REFERENCE_AREA_RATIO * _LEGACY_FRAME_AREA)) / _LEGACY_FRAME_AREA
        area_scale = float(np.clip((area_ratio / REFERENCE_AREA_RATIO) ** 0.5, 0.8, 1.5))
        total_penalty += severity_weight(det["class_name"]) * float(det["confidence"]) * area_scale

    return float(np.clip(1.0 - total_penalty, 0.0, 1.0))


def draw_detections(
    frame: Frame, detections: Iterable[Detection], road_quality: float, simulated: bool = False
) -> Frame:
    """
    Render defect bounding boxes, labels, and quality HUD onto the video frame.

    Args:
        frame (numpy.ndarray): Input video frame.
        detections (list): List of detection dictionaries.
        road_quality (float): Road quality score (0-1).
        simulated (bool): Mark the frame as synthetic so it is never mistaken for real footage.

    Returns:
        numpy.ndarray: Annotated video frame.
    """
    annotated = frame.copy()
    h, w = frame.shape[:2]

    for d in detections:
        bbox = d["bbox"]
        conf = d["confidence"]
        color = class_color(d["class_name"], _is_defect(d))

        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Draw bounding box with corner accents
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        corner_len = min(15, (x2 - x1) // 3, (y2 - y1) // 3)
        if corner_len > 3:
            # Top-left
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, 4)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, 4)
            # Bottom-right
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, 4)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, 4)

        # Label tag
        label = f"{d['class_name']}: {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )

    # Top HUD Bar for Road Quality
    hud_color = (0, 220, 0) if road_quality >= 0.75 else (0, 180, 255) if road_quality >= 0.50 else (0, 0, 240)
    status_text = (
        "PRISTINE"
        if road_quality >= 0.85
        else "GOOD"
        if road_quality >= 0.70
        else "MODERATE"
        if road_quality >= 0.50
        else "DEGRADED"
    )
    hud_text = f"TerraPave PQI: {road_quality:.2f} ({status_text})"
    (text_width, _), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    hud_right = 30 + text_width
    cv2.rectangle(annotated, (10, 10), (hud_right, 52), (20, 20, 20), -1)
    cv2.rectangle(annotated, (10, 10), (hud_right, 52), hud_color, 2)
    cv2.putText(annotated, hud_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Wall-clock time of processing (no GPS integration yet).
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, timestamp, (w - 180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    if simulated:
        cv2.putText(
            annotated, "SIMULATED DATA", (w - 180, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2, cv2.LINE_AA
        )

    return annotated


def create_sustainability_dashboard(analyzer: SustainabilityAnalyzer, current_metrics: SegmentMetrics) -> Frame:
    """
    Render a sleek dark-themed telemetry dashboard with real-time eco metrics.

    Args:
        analyzer (SustainabilityAnalyzer): Analyzer instance with cumulative metrics.
        current_metrics (dict): Current segment efficiency metrics.

    Returns:
        numpy.ndarray: Rendered dashboard image panel.
    """
    panel = np.zeros((320, 720, 3), dtype=np.uint8)
    panel[:] = (24, 28, 34)  # Sleek dark slate background

    # Header
    cv2.rectangle(panel, (0, 0), (720, 48), (35, 42, 52), -1)
    cv2.putText(
        panel,
        "TERRAPAVE: ECO-SURFACE INTELLIGENCE DASHBOARD",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 235, 200),
        2,
        cv2.LINE_AA,
    )

    # Divider
    cv2.line(panel, (360, 55), (360, 305), (50, 60, 75), 1)

    # Column 1: Live Trip Impact
    cv2.putText(
        panel, "LIVE SEGMENT TELEMETRY", (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 200, 220), 1, cv2.LINE_AA
    )

    fuel_wasted = current_metrics.get("excess_fuel_wasted_liters", 0.0)
    co2_excess = current_metrics.get("excess_co2_kg", 0.0)
    quality = current_metrics.get("route_efficiency_score", 1.0)
    reroute = current_metrics.get("suggested_reroute", False)

    cv2.putText(
        panel,
        f"Fuel Consumption: {current_metrics.get('current_fuel_liters', 0.0):.2f} L",
        (25, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Excess Fuel Loss: {fuel_wasted:.3f} L",
        (25, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 165, 255) if fuel_wasted > 0 else (0, 220, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Excess Carbon Emission: {co2_excess:.3f} kg CO2",
        (25, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 120, 255) if co2_excess > 0 else (0, 220, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Pavement Quality: {quality:.2f} ({current_metrics.get('pavement_condition', 'N/A')})",
        (25, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    reroute_text = "ECO-REROUTE SUGGESTED" if reroute else "OPTIMAL ROUTE MAINTAINED"
    reroute_color = (0, 100, 255) if reroute else (0, 220, 100)
    cv2.rectangle(panel, (25, 235), (335, 275), (35, 42, 52), -1)
    cv2.rectangle(panel, (25, 235), (335, 275), reroute_color, 1)
    cv2.putText(panel, reroute_text, (35, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.45, reroute_color, 1, cv2.LINE_AA)

    # Column 2: Cumulative Fleet Impact
    cv2.putText(
        panel,
        "CUMULATIVE SUSTAINABILITY SAVINGS",
        (385, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 200, 220),
        1,
        cv2.LINE_AA,
    )

    cumulative = analyzer.get_sustainability_metrics()
    cv2.putText(
        panel,
        f"Total Fuel Prevented: {cumulative['total_fuel_saved_liters']:.2f} L",
        (385, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Total CO2 Prevented: {cumulative['total_co2_reduced_kg']:.2f} kg",
        (385, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Equiv Trees Planted: {cumulative['trees_equivalent']:.1f} trees/yr",
        (385, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (100, 255, 150),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Fleet Avg Road Quality: {cumulative['average_route_quality']:.2f}",
        (385, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Telemetry Frames Analyzed: {cumulative['samples_analyzed']}",
        (385, 235),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 175, 190),
        1,
        cv2.LINE_AA,
    )

    return panel


@overload
def generate_synthetic_road_frame(
    frame_index: int = ..., width: int = ..., height: int = ..., return_annotations: Literal[False] = ...
) -> Frame: ...
@overload
def generate_synthetic_road_frame(
    frame_index: int = ..., width: int = ..., height: int = ..., *, return_annotations: Literal[True]
) -> tuple[Frame, list[Detection]]: ...
def generate_synthetic_road_frame(
    frame_index: int = 0, width: int = 640, height: int = 480, return_annotations: bool = False
) -> Union[Frame, tuple[Frame, list[Detection]]]:
    """
    Generate a synthetic road frame with perspective lanes and a moving pothole.

    This is for UI development and pipeline smoke tests only; it is not a substitute for real
    footage or model evaluation.

    Args:
        frame_index (int): Time index for motion animation.
        width (int): Frame width.
        height (int): Frame height.
        return_annotations (bool): Also return ground-truth detections for the drawn defects.

    Returns:
        numpy.ndarray, or (numpy.ndarray, list) when ``return_annotations`` is True.
    """
    annotations: list[Detection] = []
    frame = np.ones((height, width, 3), dtype=np.uint8)
    # Asphalt gradient
    for y in range(height):
        asphalt_val = int(55 + (y / height) * 35)
        frame[y, :] = (asphalt_val, asphalt_val, asphalt_val)

    # Road perspective lanes
    horizon_y = int(height * 0.35)
    center_x = width // 2

    # Road edges
    left_edge_top = (center_x - 60, horizon_y)
    left_edge_bot = (40, height)
    right_edge_top = (center_x + 60, horizon_y)
    right_edge_bot = (width - 40, height)

    cv2.line(frame, left_edge_top, left_edge_bot, (220, 220, 220), 4)
    cv2.line(frame, right_edge_top, right_edge_bot, (220, 220, 220), 4)

    # Dashed center line with motion offset
    offset = (frame_index * 12) % 60
    for y in range(horizon_y + offset, height, 60):
        t1 = (y - horizon_y) / max(1, (height - horizon_y))
        t2 = min(1.0, (y + 30 - horizon_y) / max(1, (height - horizon_y)))
        x1 = int(center_x)
        x2 = int(center_x)
        cv2.line(frame, (x1, y), (x2, min(height, y + int(30 * t2))), (0, 215, 255), max(1, int(4 * t1)))

    # Add simulated moving defects periodically
    cycle = frame_index % 120
    if 20 <= cycle <= 80:
        t = (cycle - 20) / 60.0
        defect_y = int(horizon_y + t * (height - horizon_y - 60))
        defect_x = int(center_x + (50 * t))
        radius = int(12 + t * 24)

        # Draw dark crater (simulated pothole)
        cv2.circle(frame, (defect_x, defect_y), radius, (25, 25, 25), -1)
        cv2.ellipse(frame, (defect_x, defect_y), (radius, max(4, radius // 2)), 0, 0, 360, (15, 15, 15), -1)
        # Crack tentacles
        cv2.line(frame, (defect_x - radius, defect_y), (defect_x - radius - 15, defect_y + 10), (20, 20, 20), 2)
        cv2.line(frame, (defect_x + radius, defect_y), (defect_x + radius + 20, defect_y - 8), (20, 20, 20), 2)

        x1, y1 = max(0, defect_x - radius), max(0, defect_y - radius)
        x2, y2 = min(width - 1, defect_x + radius), min(height - 1, defect_y + radius)
        area = float((x2 - x1) * (y2 - y1))
        annotations.append(
            {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": 1.0,
                "class_id": 3,
                "class_name": "pothole",
                "area": area,
                "area_ratio": area / float(width * height),
                "is_defect": True,
            }
        )

    if return_annotations:
        return frame, annotations
    return frame
