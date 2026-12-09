"""Unit tests for shell_type_div_mix sliding diversification and quota conservation."""

from __future__ import annotations

import unittest

from rowing_lane_rank.shell_type_div_mix import (
    DiversityCandidate,
    DiversityError,
    ShellTypeDivMixService,
)


class TestShellTypeDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ShellTypeDivMixService()

    def test_largest_remainder_conserves_exact_total_lanes_across_odd_totals(self) -> None:
        weights = {"1x": 0.35, "2x": 0.25, "4x": 0.15, "4-": 0.10, "8+": 0.15}
        for total in (1, 3, 7, 10, 11, 17, 23):
            res = self.service.allocate_quotas_hamilton(total, weights)
            self.assertTrue(res.conservation_verified)
            self.assertEqual(sum(res.allocations.values()), total)

    def test_largest_remainder_matches_hamilton_tie_break(self) -> None:
        res = self.service.allocate_quotas_hamilton(
            total_available_lanes=5,
            shell_weights={"1x": 0.5, "2x": 0.25, "8+": 0.25},
        )
        # Exact: 2.5, 1.25, 1.25 -> floors 2, 1, 1 -> remainder 0.5 goes to 1x -> 3, 1, 1
        self.assertEqual(res.allocations, {"1x": 3, "2x": 1, "8+": 1})
        self.assertEqual(sum(res.allocations.values()), 5)

    def test_sliding_window_prevents_consecutive_heavy_eight_shells(self) -> None:
        cands = [
            DiversityCandidate("S1", "L1", "8+", 0.99),
            DiversityCandidate("S2", "L2", "8+", 0.96),
            DiversityCandidate("S3", "L3", "8+", 0.92),
            DiversityCandidate("S4", "L4", "1x", 0.85),
            DiversityCandidate("S5", "L5", "2x", 0.82),
            DiversityCandidate("S6", "L6", "4x", 0.80),
            DiversityCandidate("S7", "L7", "4-", 0.78),
        ]
        res = self.service.diversify(
            candidates=cands,
            window_size=3,
            shell_window_caps={"8+": 1, "1x": 2, "2x": 2, "4x": 2, "4-": 2},
        )
        ordered_shells = [c.shell_type for c in res.ordered_candidates]
        self.assertEqual(res.consecutive_heavy_pairs, 0)
        self.assertEqual(res.relaxed_slot_ids, ())
        for i in range(len(ordered_shells) - 2):
            window = ordered_shells[i : i + 3]
            self.assertLessEqual(window.count("8+"), 1)

    def test_controlled_relaxation_logged_when_supply_forces_cap_breach(self) -> None:
        cands = [
            DiversityCandidate("E1", "L1", "8+", 0.95),
            DiversityCandidate("E2", "L2", "8+", 0.90),
            DiversityCandidate("E3", "L3", "8+", 0.85),
        ]
        res = self.service.diversify(cands, window_size=3, shell_window_caps={"8+": 1})
        self.assertEqual(len(res.ordered_candidates), 3)
        self.assertGreater(len(res.relaxed_slot_ids), 0)

    def test_empty_candidates_returns_valid_quota_and_empty_schedule(self) -> None:
        res = self.service.diversify(
            [],
            total_available_lanes=6,
            shell_weights={"1x": 0.5, "8+": 0.5},
        )
        self.assertEqual(res.ordered_candidates, ())
        self.assertIsNotNone(res.quota_allocation)
        self.assertEqual(sum(res.quota_allocation.allocations.values()), 6)

    def test_zero_total_lanes_conservation(self) -> None:
        res = self.service.allocate_quotas_hamilton(0, {"1x": 0.6, "2x": 0.4})
        self.assertEqual(res.allocations, {"1x": 0, "2x": 0})
        self.assertTrue(res.conservation_verified)

    def test_invalid_weights_or_negative_lanes_raise(self) -> None:
        with self.assertRaises(DiversityError):
            self.service.allocate_quotas_hamilton(-1, {"1x": 1.0})
        with self.assertRaises(DiversityError):
            self.service.allocate_quotas_hamilton(4, {"1x": 0.0, "2x": 0.0})


if __name__ == "__main__":
    unittest.main()
