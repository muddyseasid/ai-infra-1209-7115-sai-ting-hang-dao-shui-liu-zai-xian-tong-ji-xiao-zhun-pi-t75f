"""Unit tests for scull_welford_norm Welford online hydrological normalization."""

from __future__ import annotations

import math
import unittest

from rowing_lane_rank.scull_welford_norm import (
    HydroFeatureError,
    HydroFeatureRow,
    ScullWelfordNormService,
    WelfordAccumulator,
)


class TestScullWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ScullWelfordNormService()

    def test_large_constant_offset_prevents_catastrophic_cancellation(self) -> None:
        rows = [
            HydroFeatureRow("S1", 100000.0 + 0.001, 100000.0 + 0.002, 0.12, 100.0),
            HydroFeatureRow("S2", 100000.0 + 0.002, 100000.0 + 0.004, 0.15, 120.0),
            HydroFeatureRow("S3", 100000.0 + 0.003, 100000.0 + 0.006, 0.18, 140.0),
        ]
        res = self.service.fit_transform(rows, eps=1e-8)
        flow_stat = res.feature_stats["flow_velocity_mps"]
        self.assertGreaterEqual(flow_stat.variance, 0.0)
        self.assertTrue(flow_stat.large_offset_detected)
        self.assertIn("LARGE_OFFSET_STABILIZED:flow_velocity_mps", res.diagnostics)
        for sample in res.samples:
            for val in sample.z_scores.values():
                self.assertTrue(math.isfinite(val))

    def test_constant_zero_variance_row_and_feature_no_zero_division(self) -> None:
        rows = [
            HydroFeatureRow("C1", 0.5, 3.0, 0.2, 150.0),
            HydroFeatureRow("C2", 0.5, 3.0, 0.2, 150.0),
            HydroFeatureRow("C3", 0.5, 3.0, 0.2, 150.0),
        ]
        res = self.service.fit_transform(rows, eps=1e-8)
        self.assertTrue(res.feature_stats["flow_velocity_mps"].is_constant)
        self.assertEqual(res.feature_stats["flow_velocity_mps"].variance, 0.0)
        self.assertAlmostEqual(res.feature_stats["flow_velocity_mps"].std_dev, math.sqrt(1e-8), places=12)
        for sample in res.samples:
            self.assertEqual(sample.z_scores["flow_velocity_mps"], 0.0)

        norm_matrix, summaries = self.service.normalize_matrix_rows([[42.0, 42.0, 42.0, 42.0]], eps=1e-8)
        self.assertTrue(summaries[0].is_constant)
        self.assertEqual(norm_matrix[0], [0.0, 0.0, 0.0, 0.0])

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        values = [0.35, 0.72, 1.15, 0.48, 0.91, 0.63, 1.42]
        full = WelfordAccumulator("flow_velocity_mps")
        left = WelfordAccumulator("flow_velocity_mps")
        right = WelfordAccumulator("flow_velocity_mps")
        for v in values:
            full.update(v)
        for v in values[:3]:
            left.update(v)
        for v in values[3:]:
            right.update(v)
        merged = left.merge(right)
        s_full = full.finalize()
        s_merged = merged.finalize()
        self.assertAlmostEqual(s_full.mean, s_merged.mean, places=12)
        self.assertAlmostEqual(s_full.variance, s_merged.variance, places=12)
        self.assertAlmostEqual(s_full.std_dev, s_merged.std_dev, places=12)

    def test_non_finite_values_sanitized_in_fit_transform(self) -> None:
        rows = [
            HydroFeatureRow("S1", float("nan"), 2.0, 0.1, 100.0),
            HydroFeatureRow("S2", 0.5, float("inf"), 0.2, 120.0),
        ]
        res = self.service.fit_transform(rows)
        self.assertEqual(res.sanitized_non_finite_count, 2)
        self.assertIn("NON_FINITE_SANITIZED:S1:flow_velocity_mps", res.diagnostics)
        for sample in res.samples:
            self.assertTrue(math.isfinite(sample.hydro_suitability))

    def test_transform_with_fixed_stats_prevents_leakage(self) -> None:
        train_rows = [
            HydroFeatureRow("T1", 0.4, 2.0, 0.1, 100.0),
            HydroFeatureRow("T2", 0.8, 4.0, 0.2, 200.0),
        ]
        stats = self.service.fit_stats(train_rows)
        test_rows = [HydroFeatureRow("E1", 0.6, 3.0, 0.15, 150.0)]
        res = self.service.transform_with_stats(test_rows, stats)
        self.assertAlmostEqual(res.samples[0].z_scores["flow_velocity_mps"], 0.0, places=12)

    def test_calmer_slot_receives_higher_hydro_suitability(self) -> None:
        rows = [
            HydroFeatureRow("CALM", 0.2, 1.5, 0.05, 80.0),
            HydroFeatureRow("ROUGH", 1.8, 7.5, 0.45, 320.0),
        ]
        res = self.service.fit_transform(rows)
        by_id = {s.slot_id: s for s in res.samples}
        self.assertGreater(by_id["CALM"].hydro_suitability, by_id["ROUGH"].hydro_suitability)

    def test_empty_input_and_invalid_eps_raise(self) -> None:
        with self.assertRaises(HydroFeatureError):
            self.service.fit_stats([])
        with self.assertRaises(HydroFeatureError):
            self.service.fit_stats([HydroFeatureRow("S1", 0.5, 2.0, 0.1, 100.0)], eps=0.0)


if __name__ == "__main__":
    unittest.main()
