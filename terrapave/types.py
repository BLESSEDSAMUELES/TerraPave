"""Shapes of the data passed between the detector, analyzer, renderer and CLI."""

from typing import Any, TypedDict

import numpy.typing as npt

# An image as OpenCV uses it: height x width x 3, uint8, BGR channel order.
Frame = npt.NDArray[Any]
Color = tuple[int, int, int]


class _DetectionBase(TypedDict):
    class_name: str
    confidence: float


class Detection(_DetectionBase, total=False):
    """One detected object. RoadDetector fills in every key; hand-written ones may omit those below."""

    bbox: list[float]  # x1, y1, x2, y2 in pixels
    class_id: int
    area: float  # pixels
    area_ratio: float  # fraction of the frame
    is_defect: bool


class FrameScore(TypedDict):
    detections: list[Detection]
    road_quality: float


class DetectionResult(FrameScore):
    frame_shape: tuple[int, ...]
    is_custom_model: bool


class SegmentMetrics(TypedDict):
    distance_km: float
    current_fuel_liters: float
    optimal_fuel_liters: float
    excess_fuel_wasted_liters: float
    excess_co2_kg: float
    route_efficiency_score: float
    suggested_reroute: bool
    pavement_condition: str


class Route(TypedDict, total=False):
    """A candidate route. Missing values fall back to defaults in the analyzer."""

    name: str
    quality: float
    distance_km: float
    time_minutes: float


class ScoredRoute(Route):
    efficiency_score: float
    estimated_fuel_liters: float
    estimated_fuel_saving_liters: float
    co2_saved_kg: float
    recommendation: str


class RouteSuggestion(TypedDict):
    best_route: ScoredRoute
    all_routes: list[ScoredRoute]
    current_route_quality: float
    current_route_fuel_liters: float
    improvement_potential: float


class TripMetrics(TypedDict):
    total_fuel_wasted_liters: float
    total_fuel_saved_liters: float
    total_co2_reduced_kg: float
    average_route_quality: float
    trees_equivalent: float
    samples_analyzed: int
