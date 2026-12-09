"""Unit tests for rowing_rank_journal SHA-256 hash chain and atomic export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rowing_lane_rank.rowing_rank_journal import (
    GENESIS_HASH,
    JournalError,
    RowingRankJournalService,
)
from rowing_lane_rank.rowing_wal_db import RowingWalDatabase


class TestRowingRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "journal_test.sqlite3"
        self.db = RowingWalDatabase(self.db_path)
        self.journal = RowingRankJournalService(self.db)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_journal_verifies_at_genesis(self) -> None:
        report = self.journal.verify_chain(config_hash="cfg-1")
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 0)
        self.assertEqual(report.head_hash, GENESIS_HASH)

    def test_append_builds_valid_linked_sha256_chain(self) -> None:
        e1 = self.journal.append_decision("REQ-1", "SCHEDULED", "cfg-1", {"slot": "L1-0600"})
        e2 = self.journal.append_decision("REQ-2", "REJECTED_OOD", "cfg-1", {"reason": "STORM"})
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)

        report = self.journal.verify_chain(config_hash="cfg-1")
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 2)
        self.assertEqual(report.head_hash, e2.entry_hash)

    def test_tampering_with_payload_is_detected_by_verify_chain(self) -> None:
        self.journal.append_decision("REQ-1", "SCHEDULED", "cfg-1", {"slot": "L1-0600"})
        e2 = self.journal.append_decision("REQ-2", "SCHEDULED", "cfg-1", {"slot": "L2-0600"})

        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE journal_entries SET payload_json = ? WHERE seq = ?",
                ('{"slot":"TAMPERED"}', e2.seq),
            )
        self.journal.invalidate_policy_cache("cfg-1")
        report = self.journal.verify_chain(config_hash="cfg-1")
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, e2.seq)
        self.assertIn("ENTRY_HASH_TAMPERED", report.reason)

    def test_broken_prev_hash_link_detected(self) -> None:
        self.journal.append_decision("REQ-1", "SCHEDULED", "cfg-1", {"slot": "L1"})
        e2 = self.journal.append_decision("REQ-2", "SCHEDULED", "cfg-1", {"slot": "L2"})
        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE journal_entries SET prev_hash = ? WHERE seq = ?",
                ("f" * 64, e2.seq),
            )
        self.journal.invalidate_policy_cache("cfg-1")
        report = self.journal.verify_chain(config_hash="cfg-1")
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, e2.seq)
        self.assertIn("PREV_HASH_MISMATCH", report.reason)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        self.journal.append_decision("REQ-1", "SCHEDULED", "cfg-a", {"slot": "L1"})
        r1 = self.journal.verify_chain(config_hash="cfg-a")
        r2 = self.journal.verify_chain(config_hash="cfg-a")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        purged = self.journal.invalidate_policy_cache("cfg-b")
        self.assertEqual(purged, 1)
        r3 = self.journal.verify_chain(config_hash="cfg-b")
        self.assertFalse(r3.cache_hit)

    def test_atomic_json_export_writes_verified_file_without_leftover_tmp(self) -> None:
        self.journal.append_decision("REQ-EXP", "SCHEDULED", "cfg-1", {"slot": "L1-0600"})
        export_path = Path(self._tmp.name) / "exports" / "journal.json"
        receipt = self.journal.export_chain_atomic(export_path, config_hash="cfg-1")
        self.assertTrue(export_path.is_file())
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.total_entries, 1)
        loaded = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["entries"][0]["cox_request_id"], "REQ-EXP")
        leftover_tmps = list(export_path.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    def test_invalid_entry_inputs_raise_journal_error(self) -> None:
        with self.assertRaises(JournalError):
            self.journal.append_decision("", "SCHEDULED", "cfg-1", {})
        with self.assertRaises(JournalError):
            self.journal.append_decision("REQ-1", "SCHEDULED", "cfg-1", "not-a-dict")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
