"""Unit tests for floodgate_rerank half-open window filtering and batch invariance."""

from __future__ import annotations

import unittest

from rowing_lane_rank.floodgate_rerank import (
    BatchRerankItem,
    FloodgateRerankError,
    FloodgateRerankService,
    RerankCandidate,
    merge_half_open_windows,
    overlaps_half_open,
    parse_floodgate_windows,
)


class TestFloodgateRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FloodgateRerankService()

    def test_half_open_boundary_touching_slots_are_not_blocked(self) -> None:
        raw_windows = [
            {
                "window_id": "FG-0900-1000",
                "start_time": "2026-12-06T09:00:00Z",
                "end_time": "2026-12-06T10:00:00Z",
            }
        ]
        windows, quarantined = parse_floodgate_windows(raw_windows)
        self.assertEqual(quarantined, ())
        win = windows[0]
        # [08:00, 09:00) touches start=09:00; [10:00, 11:00) touches end=10:00 -> neither overlaps
        self.assertFalse(overlaps_half_open(win.start_epoch_min - 60, win.start_epoch_min, win.start_epoch_min, win.end_epoch_min))
        self.assertFalse(overlaps_half_open(win.end_epoch_min, win.end_epoch_min + 60, win.start_epoch_min, win.end_epoch_min))
        # [09:30, 10:30) overlaps
        self.assertTrue(overlaps_half_open(win.start_epoch_min + 30, win.end_epoch_min + 30, win.start_epoch_min, win.end_epoch_min))

        cands = [
            RerankCandidate("BEFORE-EXACT", "L1", "1x", 0.90, win.start_epoch_min - 60, win.start_epoch_min),
            RerankCandidate("AFTER-EXACT", "L2", "2x", 0.85, win.end_epoch_min, win.end_epoch_min + 60),
            RerankCandidate("INSIDE-HIT", "L3", "8+", 0.95, win.start_epoch_min + 15, win.end_epoch_min - 15),
        ]
        res = self.service.rerank_single("REQ-BOUND", cands, windows, config_hash="h1")
        self.assertEqual({s.slot_id for s in res.reranked_slots}, {"BEFORE-EXACT", "AFTER-EXACT"})
        self.assertEqual([b.slot_id for b in res.blocked_slots], ["INSIDE-HIT"])

    def test_adjacent_floodgate_windows_merge_without_double_counting(self) -> None:
        windows, _ = parse_floodgate_windows(
            [
                {"window_id": "FG-1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"},
                {"window_id": "FG-2", "start_time": "2026-12-06T10:00:00Z", "end_time": "2026-12-06T11:00:00Z"},
            ]
        )
        spans, total_min = merge_half_open_windows(windows)
        self.assertEqual(len(spans), 1)
        self.assertEqual(total_min, 120)

    def test_malformed_inverted_windows_are_quarantined(self) -> None:
        windows, quarantined = parse_floodgate_windows(
            [
                {"window_id": "FG-BAD", "start_time": "2026-12-06T11:00:00Z", "end_time": "2026-12-06T10:00:00Z"},
                {"window_id": "FG-NAN", "start_time": "not-a-timestamp", "end_time": "2026-12-06T12:00:00Z"},
            ]
        )
        self.assertEqual(windows, ())
        self.assertEqual(len(quarantined), 2)

    def test_calm_proximity_decay_penalizes_slots_near_floodgate_boundary(self) -> None:
        windows, _ = parse_floodgate_windows(
            [{"window_id": "FG-1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"}]
        )
        end_m = windows[0].end_epoch_min
        near_slot = RerankCandidate("NEAR", "L1", "1x", 0.80, end_m + 5, end_m + 65)
        far_slot = RerankCandidate("FAR", "L2", "1x", 0.80, end_m + 90, end_m + 150)
        res = self.service.rerank_single("REQ-DECAY", [near_slot, far_slot], windows, calm_buffer_minutes=30)
        by_id = {s.slot_id: s for s in res.reranked_slots}
        self.assertLess(by_id["NEAR"].calm_decay_weight, 1.0)
        self.assertEqual(by_id["FAR"].calm_decay_weight, 1.0)
        self.assertGreater(by_id["FAR"].final_score, by_id["NEAR"].final_score)

    def test_batch_invariance_single_vs_mixed_length_padded_batch(self) -> None:
        windows, _ = parse_floodgate_windows(
            [{"window_id": "FG-1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"}]
        )
        end_m = windows[0].end_epoch_min
        short_cands = [
            RerankCandidate("A1", "L1", "1x", 0.78, end_m + 10, end_m + 70),
            RerankCandidate("A2", "L2", "2x", 0.64, end_m + 120, end_m + 180),
        ]
        long_cands = [
            RerankCandidate("B1", "L3", "8+", 0.95, end_m + 15, end_m + 75),
            RerankCandidate("B2", "L4", "4x", 0.88, end_m + 25, end_m + 85),
            RerankCandidate("B3", "L5", "1x", 0.51, end_m + 35, end_m + 95),
            RerankCandidate("B4", "L6", "2x", 0.42, end_m + 45, end_m + 105),
            RerankCandidate("B5", "L7", "4-", 0.39, end_m + 55, end_m + 115),
        ]
        single_res = self.service.rerank_single("REQ-SHORT", short_cands, windows, config_hash="h-batch")
        batch_res = self.service.rerank_batch(
            [
                BatchRerankItem("REQ-SHORT", tuple(short_cands)),
                BatchRerankItem("REQ-LONG", tuple(long_cands)),
            ],
            windows,
            config_hash="h-batch",
        )
        self.assertEqual(len(batch_res), 2)
        for s_item, b_item in zip(single_res.reranked_slots, batch_res[0].reranked_slots):
            self.assertEqual(s_item.slot_id, b_item.slot_id)
            self.assertLess(abs(s_item.final_score - b_item.final_score), 1e-6)

    def test_config_hash_rotation_invalidates_floodgate_schedule_cache(self) -> None:
        windows, _ = parse_floodgate_windows(
            [{"window_id": "FG-1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"}]
        )
        cands = [RerankCandidate("S1", "L1", "1x", 0.7, 29894700, 29894760)]
        r1 = self.service.rerank_single("R1", cands, windows, config_hash="hash-1")
        r2 = self.service.rerank_single("R1", cands, windows, config_hash="hash-1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        purged = self.service.invalidate_policy_cache("hash-2")
        self.assertEqual(purged, 1)
        r3 = self.service.rerank_single("R1", cands, windows, config_hash="hash-2")
        self.assertFalse(r3.cache_hit)

    def test_invalid_tau_raises_rerank_error(self) -> None:
        with self.assertRaises(FloodgateRerankError):
            self.service.rerank_single("R-BAD", [], [], calm_decay_tau_minutes=0.0)


if __name__ == "__main__":
    unittest.main()
