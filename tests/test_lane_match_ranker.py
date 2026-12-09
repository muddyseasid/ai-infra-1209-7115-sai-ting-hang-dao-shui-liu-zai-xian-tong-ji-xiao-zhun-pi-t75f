"""Unit tests for lane_match_ranker calibrated Softmax, OOD rejection, and cache invalidation."""

from __future__ import annotations

import math
import unittest

from rowing_lane_rank.lane_match_ranker import (
    LaneFeatureInput,
    LaneMatchRankerService,
    RankerInputError,
    compute_expected_calibration_error,
    decimal_reference_softmax,
    stable_log_sum_exp,
    temperature_scaled_softmax,
)


def _sample_candidate(slot_id: str, wind: float = 2.5, wave: float = 0.15, logit: float | None = None) -> LaneFeatureInput:
    return LaneFeatureInput(
        slot_id=slot_id,
        lane_code=f"LANE-{slot_id}",
        shell_type="1x",
        assigned_shell_hint="1x",
        depth_margin_m=1.0,
        width_margin_m=2.0,
        hydro_suitability=0.82,
        dock_distance_m=120.0,
        smoothness_prior=0.90,
        crosswind_mps=wind,
        wave_height_m=wave,
        start_epoch_min=1000,
        end_epoch_min=1090,
        explicit_logit=logit,
    )


class TestLaneMatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = LaneMatchRankerService()

    def test_extreme_500_logits_softmax_stable_and_matches_decimal(self) -> None:
        logits = [500.0, 498.5, -500.0, 496.0]
        probs, lse = temperature_scaled_softmax(logits, temperature=1.0)
        ref = decimal_reference_softmax(logits, temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, r in zip(probs, ref):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - r), 1e-6)

    def test_extreme_negative_500_logits_no_underflow_nan(self) -> None:
        logits = [-500.0, -501.0, -503.0]
        probs, lse = temperature_scaled_softmax(logits, temperature=1.5)
        ref = decimal_reference_softmax(logits, temperature=1.5)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, r in zip(probs, ref):
            self.assertLess(abs(p - r), 1e-6)

    def test_free_energy_threshold_and_gale_weather_trigger_ood_rejection(self) -> None:
        gale_candidates = [
            _sample_candidate("G1", wind=19.0, wave=1.8),
            _sample_candidate("G2", wind=21.0, wave=2.1),
        ]
        res = self.ranker.rank(
            request_id="REQ-STORM",
            candidates=gale_candidates,
            config_hash="cfg-v1",
            temperature=1.25,
            free_energy_threshold=6.5,
            max_crosswind_limit=13.5,
            max_wave_limit=0.95,
        )
        self.assertEqual(res.status, "REJECTED_OOD")
        self.assertTrue(res.ood.is_ood)
        self.assertEqual(res.ranked_lanes, ())
        self.assertIn("FREE_ENERGY_EXCEEDED", res.ood.reasons)
        self.assertIn("ALL_LANES_WEATHER_OOD", res.ood.reasons)

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        overconfident_logits = [5.0, 4.5, 4.0, 3.8, -4.0, -4.5]
        labels = [1, 0, 1, 0, 0, 0]
        raw_probs = [1.0 / (1.0 + math.exp(-z)) for z in overconfident_logits]
        cal_probs = [1.0 / (1.0 + math.exp(-z / 3.5)) for z in overconfident_logits]
        raw_ece = compute_expected_calibration_error(raw_probs, labels, num_bins=5)
        cal_ece = compute_expected_calibration_error(cal_probs, labels, num_bins=5)
        self.assertLess(cal_ece.ece, raw_ece.ece)

    def test_config_hash_rotation_invalidates_ranker_cache(self) -> None:
        cands = [_sample_candidate("L1"), _sample_candidate("L2", wind=4.0, wave=0.2)]
        first = self.ranker.rank("REQ-CACHE", cands, config_hash="hash-v1")
        second = self.ranker.rank("REQ-CACHE", cands, config_hash="hash-v1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        purged = self.ranker.invalidate_policy_cache("hash-v2")
        self.assertEqual(purged, 1)
        third = self.ranker.rank("REQ-CACHE", cands, config_hash="hash-v2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(self.ranker.cache_stats()["active_config_hash"], "hash-v2")

    def test_stable_log_sum_exp_bounds(self) -> None:
        lse = stable_log_sum_exp([500.0, 500.0])
        self.assertAlmostEqual(lse, 500.0 + math.log(2.0), places=9)

    def test_invalid_temperature_or_empty_candidates_raise(self) -> None:
        with self.assertRaises(RankerInputError):
            temperature_scaled_softmax([1.0, 2.0], temperature=0.0)
        with self.assertRaises(RankerInputError):
            self.ranker.rank("REQ-EMPTY", [], config_hash="h1")


if __name__ == "__main__":
    unittest.main()
