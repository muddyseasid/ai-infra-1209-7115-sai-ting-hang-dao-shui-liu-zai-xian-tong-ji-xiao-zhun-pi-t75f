"""Unit tests for regatta_lane_vault WAL optimistic locking and downstream cache broadcast."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from rowing_lane_rank.floodgate_rerank import FloodgateRerankService, RerankCandidate, parse_floodgate_windows
from rowing_lane_rank.lane_match_ranker import LaneFeatureInput, LaneMatchRankerService
from rowing_lane_rank.regatta_lane_vault import (
    PolicyValidationError,
    RegattaLaneVaultService,
    StalePolicyVersionError,
)
from rowing_lane_rank.rowing_rank_journal import RowingRankJournalService
from rowing_lane_rank.rowing_wal_db import RowingWalDatabase


def _base_policy() -> dict:
    return {
        "policy_key": "regatta_lane_rank_test",
        "temperature": 1.25,
        "free_energy_threshold": 6.5,
        "max_crosswind_limit_mps": 13.5,
        "max_wave_limit_m": 0.95,
        "welford_eps": 1e-8,
        "calm_decay_tau_minutes": 45.0,
        "calm_buffer_minutes": 30,
        "calm_penalty_amplitude": 0.35,
        "diversity_window_size": 3,
        "total_available_lanes": 10,
        "shell_quota_weights": {"1x": 0.4, "2x": 0.3, "8+": 0.3},
    }


class TestRegattaLaneVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "vault_test.sqlite3"
        self.db = RowingWalDatabase(self.db_path)
        self.ranker = LaneMatchRankerService()
        self.floodgate = FloodgateRerankService()
        self.journal = RowingRankJournalService(self.db)
        self.vault = RegattaLaneVaultService(
            db=self.db,
            ranker=self.ranker,
            floodgate=self.floodgate,
            journal=self.journal,
        )
        self.state = self.vault.bootstrap_if_empty(_base_policy())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_wal_mode_enabled_and_bootstrap_idempotent(self) -> None:
        self.assertEqual(self.state.wal_mode, "wal")
        self.assertEqual(self.state.active_version, 1)
        second = self.vault.bootstrap_if_empty(_base_policy())
        self.assertEqual(second.active_version, 1)
        self.assertEqual(second.config_hash, self.state.config_hash)

    def test_publish_increments_version_and_updates_config_hash(self) -> None:
        updated = _base_policy()
        updated["temperature"] = 1.6
        receipt = self.vault.publish_policy(updated, expected_version=1, actor="coach_a", reason="raise temp")
        self.assertEqual(receipt.previous_version, 1)
        self.assertEqual(receipt.active_version, 2)
        self.assertNotEqual(receipt.previous_hash, receipt.new_config_hash)

    def test_stale_expected_version_rejected_without_mutating_state(self) -> None:
        updated = _base_policy()
        updated["temperature"] = 1.4
        self.vault.publish_policy(updated, expected_version=1, actor="op1", reason="v2")
        before = self.vault.get_state()

        stale_payload = _base_policy()
        stale_payload["temperature"] = 2.5
        with self.assertRaises(StalePolicyVersionError):
            self.vault.publish_policy(stale_payload, expected_version=1, actor="op2", reason="stale overwrite")

        after = self.vault.get_state()
        self.assertEqual(after.active_version, before.active_version)
        self.assertEqual(after.config_hash, before.config_hash)

    def test_publish_broadcasts_invalidation_to_three_downstream_modules(self) -> None:
        cfg_v1 = self.state.config_hash
        # Warm all three downstream caches under v1
        self.ranker.rank(
            "REQ-WARM",
            [
                LaneFeatureInput(
                    "S1", "L1", "1x", "1x", 1.0, 1.5, 0.85, 100.0, 0.9, 2.0, 0.1, 100, 160
                )
            ],
            config_hash=cfg_v1,
        )
        windows, _ = parse_floodgate_windows(
            [{"window_id": "FG1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"}]
        )
        self.floodgate.rerank_single(
            "REQ-WARM",
            [RerankCandidate("S1", "L1", "1x", 0.8, 100, 160)],
            windows,
            config_hash=cfg_v1,
        )
        self.journal.verify_chain(config_hash=cfg_v1)

        self.assertEqual(self.ranker.cache_stats()["cached_entries"], 1)
        self.assertEqual(self.floodgate.cache_stats()["cached_schedules"], 1)
        self.assertEqual(self.journal.cache_stats()["cached_reports"], 1)

        next_policy = _base_policy()
        next_policy["calm_buffer_minutes"] = 45
        receipt = self.vault.publish_policy(next_policy, expected_version=1, actor="lead", reason="extend buffer")
        self.assertEqual(
            set(receipt.invalidated_modules),
            {"floodgate_rerank", "lane_match_ranker", "rowing_rank_journal"},
        )
        self.assertEqual(receipt.purged_cache_counts["lane_match_ranker"], 1)
        self.assertEqual(receipt.purged_cache_counts["floodgate_rerank"], 1)
        self.assertEqual(receipt.purged_cache_counts["rowing_rank_journal"], 1)
        self.assertEqual(self.ranker.cache_stats()["active_config_hash"], receipt.new_config_hash)
        self.assertEqual(self.floodgate.cache_stats()["active_config_hash"], receipt.new_config_hash)
        self.assertEqual(self.journal.cache_stats()["active_config_hash"], receipt.new_config_hash)

    def test_rollback_restores_prior_payload_and_advances_version_monotonically(self) -> None:
        v2 = _base_policy()
        v2["temperature"] = 2.0
        self.vault.publish_policy(v2, expected_version=1, actor="op", reason="v2")
        rb = self.vault.rollback_policy(target_version=1, expected_version=2, actor="op", reason="revert")
        self.assertEqual(rb.active_version, 3)
        state = self.vault.get_state()
        self.assertEqual(state.active_payload["temperature"], 1.25)
        self.assertEqual(state.active_payload["rolled_back_from_version"], 1)

    def test_stale_rollback_rejected(self) -> None:
        v2 = _base_policy()
        v2["temperature"] = 1.9
        self.vault.publish_policy(v2, expected_version=1)
        with self.assertRaises(StalePolicyVersionError):
            self.vault.rollback_policy(target_version=1, expected_version=1)

    def test_invalid_policy_bounds_rejected_without_committing(self) -> None:
        bad = _base_policy()
        bad["temperature"] = -1.0
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad, expected_version=1)
        self.assertEqual(self.vault.get_state().active_version, 1)


if __name__ == "__main__":
    unittest.main()
