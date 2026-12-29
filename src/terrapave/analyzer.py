"""
TerraPave Sustainability & Eco-Routing Analyzer
Calculates fuel consumption penalties, excess emissions, carbon reduction, and optimal route trade-offs.
"""

from collections import deque
from collections.abc import Sequence
from typing import Optional

import numpy as np

from .types import Route, RouteSuggestion, ScoredRoute, SegmentMetrics, TripMetrics


class SustainabilityAnalyzer:
    # Industry constants for standard passenger/light commercial vehicles
    DEFAULT_FUEL_CONSUMPTION_BASE = 8.0  # Liters per 100 km (at optimal speed on smooth asphalt)
    CO2_PER_LITER_GASOLINE = 2.31  # kg CO2 emitted per liter of gasoline combusted
    ANNUAL_TREE_CO2_ABSORPTION_KG = 21.77  # Average kg CO2 sequestered per mature urban tree/year

    def __init__(self, base_fuel_rate: float = DEFAULT_FUEL_CONSUMPTION_BASE) -> None:
        """
        Initialize the sustainability & fuel efficiency analyzer.

        Args:
            base_fuel_rate (float): Base vehicle fuel consumption in L/100km on perfect pavement.
        """
        self.base_fuel_rate = float(base_fuel_rate)
        self.fuel_wasted_history: deque[float] = deque(maxlen=200)
        self.fuel_saved_history: deque[float] = deque(maxlen=200)
        self.co2_reduced_history: deque[float] = deque(maxlen=200)
        self.route_quality_history: deque[float] = deque(maxlen=200)

    # Upper bound of the fuel penalty on the worst pavement (heuristic, not empirically calibrated).
    MAX_ROUGHNESS_FUEL_PENALTY = 0.35
    REROUTE_QUALITY_THRESHOLD = 0.70

    def estimate_segment(self, road_quality: float, distance_km: float = 10.0) -> SegmentMetrics:
        """
        Estimate fuel use and excess emissions for a segment. Pure: does not touch history.

        Model: fuel = (D / 100) * base_rate * (1 + k * (1 - Q)); excess is measured against the
        same distance on pristine pavement (Q = 1), so a pristine road wastes nothing.
        """
        quality = float(np.clip(road_quality, 0.0, 1.0))
        dist = max(0.01, float(distance_km))

        fuel_multiplier = 1.0 + (1.0 - quality) * self.MAX_ROUGHNESS_FUEL_PENALTY
        pristine_fuel = (dist / 100.0) * self.base_fuel_rate
        actual_fuel = pristine_fuel * fuel_multiplier
        excess_fuel = actual_fuel - pristine_fuel
        excess_co2_kg = excess_fuel * self.CO2_PER_LITER_GASOLINE

        return {
            "distance_km": round(dist, 3),
            "current_fuel_liters": round(actual_fuel, 4),
            "optimal_fuel_liters": round(pristine_fuel, 4),
            "excess_fuel_wasted_liters": round(excess_fuel, 4),
            "excess_co2_kg": round(excess_co2_kg, 4),
            "route_efficiency_score": round(quality, 3),
            "suggested_reroute": quality < self.REROUTE_QUALITY_THRESHOLD,
            "pavement_condition": (
                "Excellent"
                if quality > 0.85
                else "Good"
                if quality > 0.70
                else "Fair"
                if quality > 0.50
                else "Poor"
                if quality > 0.30
                else "Critical"
            ),
        }

    def calculate_route_efficiency(self, current_road_quality: float, distance_km: float = 10.0) -> SegmentMetrics:
        """
        Estimate a driven segment and record it in the trip history.

        Args:
            current_road_quality (float): Road quality score (0.0 to 1.0, 1.0 is pristine).
            distance_km (float): Segment distance in kilometers.
        """
        metrics = self.estimate_segment(current_road_quality, distance_km)
        self.fuel_wasted_history.append(metrics["excess_fuel_wasted_liters"])
        self.route_quality_history.append(metrics["route_efficiency_score"])
        return metrics

    def suggest_alternative_route(
        self,
        current_quality: float,
        available_routes: Sequence[Route],
        current_distance_km: float = 10.0,
        current_time_minutes: float = 15.0,
    ) -> Optional[RouteSuggestion]:
        """
        Rank candidate routes to the same destination against the current route.

        Fuel savings compare total fuel for each full route, so a longer smooth detour is only
        credited if it really burns less fuel. Candidate evaluation does not alter trip history.

        Args:
            current_quality (float): Quality of the current route (0-1).
            available_routes (list): Dicts with ``quality``, ``distance_km``, ``time_minutes``.
            current_distance_km (float): Length of the current route.
            current_time_minutes (float): Travel time of the current route.
        """
        if not available_routes:
            return None

        current = self.estimate_segment(current_quality, current_distance_km)
        current_fuel = current["current_fuel_liters"]
        ref_time = max(0.1, float(current_time_minutes))
        ref_dist = max(0.01, float(current_distance_km))

        scored_routes: list[ScoredRoute] = []
        for route in available_routes:
            quality = float(np.clip(route.get("quality", 0.5), 0.0, 1.0))
            dist = max(0.01, float(route.get("distance_km", ref_dist)))
            time_minutes = max(0.1, float(route.get("time_minutes", ref_time)))

            candidate_fuel = self.estimate_segment(quality, dist)["current_fuel_liters"]
            fuel_saving = max(0.0, current_fuel - candidate_fuel)
            co2_saving = fuel_saving * self.CO2_PER_LITER_GASOLINE

            # Composite: 55% pavement quality, 30% time and 15% distance relative to the current route.
            time_score = min(1.0, ref_time / time_minutes)
            dist_score = min(1.0, ref_dist / dist)
            efficiency_score = quality * 0.55 + time_score * 0.30 + dist_score * 0.15

            scored_routes.append(
                {
                    **route,
                    "efficiency_score": round(efficiency_score, 3),
                    "estimated_fuel_liters": round(candidate_fuel, 3),
                    "estimated_fuel_saving_liters": round(fuel_saving, 3),
                    "co2_saved_kg": round(co2_saving, 3),
                    "recommendation": (
                        "Highly Recommended"
                        if efficiency_score >= 0.80
                        else "Recommended"
                        if efficiency_score >= 0.65
                        else "Neutral"
                        if efficiency_score >= 0.50
                        else "Avoid"
                    ),
                }
            )

        scored_routes.sort(key=lambda r: r["efficiency_score"], reverse=True)
        best_route = scored_routes[0]

        if best_route["estimated_fuel_saving_liters"] > 0:
            self.fuel_saved_history.append(best_route["estimated_fuel_saving_liters"])
            self.co2_reduced_history.append(best_route["co2_saved_kg"])

        return {
            "best_route": best_route,
            "all_routes": scored_routes,
            "current_route_quality": round(float(current_quality), 3),
            "current_route_fuel_liters": current_fuel,
            "improvement_potential": round(float(best_route.get("quality", 0.5)) - float(current_quality), 3),
        }

    def get_sustainability_metrics(self) -> TripMetrics:
        """Get aggregate fleet and trip sustainability metrics."""
        total_wasted = float(sum(self.fuel_wasted_history)) if self.fuel_wasted_history else 0.0
        total_saved = float(sum(self.fuel_saved_history)) if self.fuel_saved_history else 0.0
        total_co2_reduced = float(sum(self.co2_reduced_history))
        avg_quality = float(np.mean(list(self.route_quality_history))) if self.route_quality_history else 1.0

        trees_equiv = total_co2_reduced / self.ANNUAL_TREE_CO2_ABSORPTION_KG

        return {
            "total_fuel_wasted_liters": round(total_wasted, 3),
            "total_fuel_saved_liters": round(total_saved, 3),
            "total_co2_reduced_kg": round(total_co2_reduced, 3),
            "average_route_quality": round(avg_quality, 3),
            "trees_equivalent": round(trees_equiv, 2),
            "samples_analyzed": len(self.route_quality_history),
        }
