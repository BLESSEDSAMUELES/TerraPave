"""Unit tests for SustainabilityAnalyzer."""

import unittest

from terrapave import SustainabilityAnalyzer


class TestSustainabilityAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = SustainabilityAnalyzer(base_fuel_rate=8.0)

    def test_pristine_road_wastes_nothing(self):
        m = self.analyzer.calculate_route_efficiency(1.0, 10.0)
        self.assertEqual(m["current_fuel_liters"], 0.8)
        self.assertEqual(m["optimal_fuel_liters"], 0.8)
        self.assertEqual(m["excess_fuel_wasted_liters"], 0.0)
        self.assertEqual(m["excess_co2_kg"], 0.0)
        self.assertFalse(m["suggested_reroute"])
        self.assertEqual(m["pavement_condition"], "Excellent")

    def test_degraded_road(self):
        m = self.analyzer.calculate_route_efficiency(0.2, 10.0)
        # multiplier 1 + 0.8 * 0.35 = 1.28 -> 1.024 L, excess 0.224 L
        self.assertAlmostEqual(m["current_fuel_liters"], 1.024, places=4)
        self.assertAlmostEqual(m["excess_fuel_wasted_liters"], 0.224, places=4)
        self.assertAlmostEqual(m["excess_co2_kg"], 0.224 * 2.31, places=3)
        self.assertTrue(m["suggested_reroute"])
        self.assertEqual(m["pavement_condition"], "Critical")

    def test_quality_is_clipped(self):
        self.assertEqual(self.analyzer.estimate_segment(1.7)["excess_fuel_wasted_liters"], 0.0)
        self.assertEqual(self.analyzer.estimate_segment(-1)["route_efficiency_score"], 0.0)

    def test_estimate_segment_does_not_record(self):
        self.analyzer.estimate_segment(0.3, 5.0)
        self.assertEqual(self.analyzer.get_sustainability_metrics()["samples_analyzed"], 0)

    def test_route_suggestion_uses_whole_route_fuel(self):
        candidates = [
            {"name": "Pristine Highway", "quality": 0.95, "distance_km": 10.0, "time_minutes": 12.0},
            {"name": "Broken Street", "quality": 0.30, "distance_km": 9.0, "time_minutes": 16.0},
        ]
        s = self.analyzer.suggest_alternative_route(0.30, candidates, current_distance_km=10.0,
                                                    current_time_minutes=15.0)
        self.assertEqual(s["best_route"]["name"], "Pristine Highway")
        expected_saving = self.analyzer.estimate_segment(0.30, 10.0)["current_fuel_liters"] - \
            self.analyzer.estimate_segment(0.95, 10.0)["current_fuel_liters"]
        self.assertAlmostEqual(s["best_route"]["estimated_fuel_saving_liters"], expected_saving, places=3)
        self.assertAlmostEqual(s["improvement_potential"], 0.65, places=3)

    def test_long_smooth_detour_is_not_credited_with_savings(self):
        detour = [{"name": "Detour", "quality": 1.0, "distance_km": 30.0, "time_minutes": 40.0}]
        s = self.analyzer.suggest_alternative_route(0.5, detour, current_distance_km=10.0)
        self.assertEqual(s["best_route"]["estimated_fuel_saving_liters"], 0.0)

    def test_route_suggestion_does_not_pollute_trip_history(self):
        candidates = [{"name": "A", "quality": 0.9, "distance_km": 10, "time_minutes": 15}]
        self.analyzer.suggest_alternative_route(0.4, candidates)
        stats = self.analyzer.get_sustainability_metrics()
        self.assertEqual(stats["samples_analyzed"], 0)
        self.assertEqual(stats["total_fuel_wasted_liters"], 0.0)
        self.assertGreater(stats["total_fuel_saved_liters"], 0.0)

    def test_empty_candidates(self):
        self.assertIsNone(self.analyzer.suggest_alternative_route(0.5, []))

    def test_cumulative_metrics(self):
        self.analyzer.calculate_route_efficiency(1.0, 10.0)
        self.analyzer.calculate_route_efficiency(0.5, 10.0)
        stats = self.analyzer.get_sustainability_metrics()
        self.assertEqual(stats["samples_analyzed"], 2)
        self.assertAlmostEqual(stats["total_fuel_wasted_liters"], 0.14, places=3)
        self.assertAlmostEqual(stats["average_route_quality"], 0.75, places=2)


if __name__ == "__main__":
    unittest.main()
