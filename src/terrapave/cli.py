"""
TerraPave command-line demo: defect detection, pavement quality scoring and fuel/CO2 estimates
on a webcam, a video file, or a synthetic road simulation.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from typing import Optional

import cv2
import numpy as np

from .analyzer import SustainabilityAnalyzer
from .detector import RoadDetector
from .types import Frame, FrameScore, Route
from .utils import (
    calculate_road_quality_score,
    create_sustainability_dashboard,
    draw_detections,
    generate_synthetic_road_frame,
)

logger = logging.getLogger("terrapave")

# Placeholder alternatives for the [r] hotkey until real routing (OSRM/GraphHopper) is integrated.
DEMO_CURRENT_ROUTE = {"distance_km": 10.0, "time_minutes": 15.0}
DEMO_CANDIDATE_ROUTES: list[Route] = [
    {"name": "Route A (Smooth Highway)", "quality": 0.95, "distance_km": 11.2, "time_minutes": 14.0},
    {"name": "Route B (Standard Arterial)", "quality": 0.72, "distance_km": 9.8, "time_minutes": 15.5},
    {"name": "Route C (Short Degraded Road)", "quality": 0.42, "distance_km": 8.0, "time_minutes": 18.0},
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TerraPave: road defect detection & eco-routing demo")
    parser.add_argument("--source", default="0", help="'0' for webcam, a video file path, or 'synthetic'")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use the synthetic road simulation (ground-truth boxes, no model inference)",
    )
    parser.add_argument("--model", default="models/best.pt", help="Path to road-defect YOLO weights")
    parser.add_argument("--output", default=None, help="Save the annotated video (e.g. output.avi)")
    parser.add_argument("--no-dashboard", action="store_true", help="Hide the telemetry dashboard panel")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--infer-every", type=int, default=3, help="Run inference every N frames")
    parser.add_argument(
        "--segment-km", type=float, default=0.1, help="Distance attributed to each inference step for fuel estimates"
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--headless", action="store_true", help="Do not open GUI windows")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser


def print_route_suggestion(analyzer: SustainabilityAnalyzer, road_quality: float) -> None:
    suggestion = analyzer.suggest_alternative_route(
        road_quality,
        DEMO_CANDIDATE_ROUTES,
        current_distance_km=DEMO_CURRENT_ROUTE["distance_km"],
        current_time_minutes=DEMO_CURRENT_ROUTE["time_minutes"],
    )
    if not suggestion:
        return
    best = suggestion["best_route"]
    logger.info(
        "Eco-route (demo candidates): %s | %s | fuel saved %.3f L | CO2 saved %.3f kg | score %.2f",
        best["name"],
        best["recommendation"],
        best["estimated_fuel_saving_liters"],
        best["co2_saved_kg"],
        best["efficiency_score"],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="[%(name)s] %(levelname)s %(message)s"
    )

    use_synthetic = args.synthetic or args.source == "synthetic"
    cap = None
    if not use_synthetic:
        cap = cv2.VideoCapture(0 if args.source == "0" else args.source)
        if not cap.isOpened():
            logger.error("Could not open video source '%s'. Use --synthetic for the simulator.", args.source)
            return 1

    detector = None if use_synthetic else RoadDetector(model_path=args.model, conf_threshold=args.conf)
    analyzer = SustainabilityAnalyzer()

    frame_width, frame_height = 640, 480
    if cap is not None:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or frame_width
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or frame_height

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter.fourcc(*"XVID"), 20.0, (frame_width, frame_height))
        logger.info("Saving annotated video to '%s'", args.output)

    if use_synthetic:
        logger.info("Synthetic mode: detections are simulator ground truth, not model output.")
    logger.info("Controls: [q] quit  [d] toggle dashboard  [r] eco-route suggestion")

    show_dashboard = not args.no_dashboard
    results: FrameScore = {"detections": [], "road_quality": 1.0}
    metrics = analyzer.estimate_segment(1.0, args.segment_km)
    frame_count = 0
    start_time = time.time()

    try:
        while args.max_frames is None or frame_count < args.max_frames:
            frame_count += 1
            ran_inference = False

            if cap is None or detector is None:  # synthetic mode
                frame, truth = generate_synthetic_road_frame(
                    frame_count, frame_width, frame_height, return_annotations=True
                )
                results = {"detections": truth, "road_quality": calculate_road_quality_score(truth)}
                ran_inference = True
                time.sleep(0.03)
            else:
                ok, frame = cap.read()
                if not ok:
                    logger.info("Video stream ended.")
                    break
                if frame_count == 1 or frame_count % max(1, args.infer_every) == 0:
                    results = detector.detect(frame)
                    ran_inference = True

            if ran_inference:
                metrics = analyzer.calculate_route_efficiency(results["road_quality"], args.segment_km)

            annotated = draw_detections(frame, results["detections"], results["road_quality"], simulated=use_synthetic)
            fps = frame_count / max(0.001, time.time() - start_time)

            if frame_count % 30 == 0:
                summary, severity = RoadDetector.get_detection_summary(results["detections"])
                logger.info(
                    "frame %04d | %4.1f fps | PQI %.2f | %s | severity %.2f | excess fuel %.4f L",
                    frame_count,
                    fps,
                    results["road_quality"],
                    summary,
                    severity,
                    metrics["excess_fuel_wasted_liters"],
                )

            if writer is not None:
                writer.write(annotated)

            if args.headless:
                continue

            display: Frame = annotated
            if show_dashboard:
                panel = create_sustainability_dashboard(analyzer, metrics)
                display = np.vstack([annotated, cv2.resize(panel, (annotated.shape[1], 280))])
            cv2.putText(
                display,
                f"FPS: {fps:.1f}",
                (15, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("TerraPave", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_dashboard = not show_dashboard
            elif key == ord("r"):
                print_route_suggestion(analyzer, results["road_quality"])
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    logger.info("Trip summary: %s", analyzer.get_sustainability_metrics())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
