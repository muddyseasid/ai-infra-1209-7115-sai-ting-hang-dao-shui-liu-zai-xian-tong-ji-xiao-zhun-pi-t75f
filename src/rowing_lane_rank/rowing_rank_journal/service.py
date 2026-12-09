"""SHA-256 hash-chain ledger with config_hash-bound cache and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

from rowing_lane_rank.rowing_wal_db import (
    RowingWalDatabase,
    atomic_write_json,
    canonical_json,
    utc_now_iso,
)

from .contracts import (
    JournalChainReport,
    JournalEntryRecord,
    JournalError,
    JournalExportReceipt,
)

GENESIS_HASH = "0" * 64


def compute_entry_hash(
    entry_id: str,
    prev_hash: str,
    config_hash: str,
    cox_request_id: str,
    decision_status: str,
    payload: dict[str, Any],
    created_at: str,
) -> str:
    """Compute canonical SHA-256 digest linking one dispatch voucher to its predecessor."""
    envelope = {
        "entry_id": entry_id,
        "prev_hash": prev_hash,
        "config_hash": config_hash,
        "cox_request_id": cox_request_id,
        "decision_status": decision_status,
        "payload": payload,
        "created_at": created_at,
    }
    return hashlib.sha256(canonical_json(envelope).encode("utf-8")).hexdigest()


class RowingRankJournalService:
    """Appends tamper-evident dispatch records, verifies chain integrity, and exports atomically."""

    def __init__(self, db: RowingWalDatabase) -> None:
        self.db = db
        self._active_config_hash: str = "bootstrap"
        self._chain_cache: dict[str, JournalChainReport] = {}
        self._invalidations: list[dict[str, str]] = []

    def invalidate_policy_cache(self, new_config_hash: str) -> int:
        """Invalidate cached journal summaries upon policy config_hash rotation."""
        purged = len(self._chain_cache)
        self._chain_cache.clear()
        old_hash = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidations.append({"old_hash": old_hash, "new_hash": new_config_hash})
        return purged

    def cache_stats(self) -> dict[str, Any]:
        """Return cache metrics and invalidation count."""
        return {
            "active_config_hash": self._active_config_hash,
            "cached_reports": len(self._chain_cache),
            "invalidation_events": len(self._invalidations),
        }

    def append_decision(
        self,
        cox_request_id: str,
        decision_status: str,
        config_hash: str,
        payload: dict[str, Any],
        entry_id: str | None = None,
    ) -> JournalEntryRecord:
        """Append one hash-chained dispatch voucher inside a BEGIN IMMEDIATE WAL transaction."""
        if not cox_request_id or not str(cox_request_id).strip():
            raise JournalError("cox_request_id must be non-empty")
        if not decision_status or not str(decision_status).strip():
            raise JournalError("decision_status must be non-empty")
        if not isinstance(payload, dict):
            raise JournalError("payload must be a JSON object")

        if config_hash != self._active_config_hash:
            self.invalidate_policy_cache(config_hash)

        voucher_id = entry_id or f"JRN-{uuid.uuid4().hex[:12].upper()}"
        created_at = utc_now_iso()
        payload_copy = json.loads(canonical_json(payload))

        with self.db.begin_immediate() as conn:
            last_row = conn.execute(
                "SELECT entry_hash FROM journal_entries ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last_row["entry_hash"]) if last_row is not None else GENESIS_HASH
            entry_hash = compute_entry_hash(
                entry_id=voucher_id,
                prev_hash=prev_hash,
                config_hash=config_hash,
                cox_request_id=str(cox_request_id),
                decision_status=str(decision_status),
                payload=payload_copy,
                created_at=created_at,
            )
            cursor = conn.execute(
                """
                INSERT INTO journal_entries
                (entry_id, config_hash, cox_request_id, decision_status, payload_json, prev_hash, entry_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voucher_id,
                    config_hash,
                    str(cox_request_id),
                    str(decision_status),
                    canonical_json(payload_copy),
                    prev_hash,
                    entry_hash,
                    created_at,
                ),
            )
            seq = int(cursor.lastrowid)

        self._chain_cache.clear()
        return JournalEntryRecord(
            seq=seq,
            entry_id=voucher_id,
            config_hash=config_hash,
            cox_request_id=str(cox_request_id),
            decision_status=str(decision_status),
            payload=payload_copy,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

    def verify_chain(self, config_hash: str | None = None) -> JournalChainReport:
        """Verify every link and SHA-256 digest in the dispatch ledger."""
        eff_hash = config_hash or self._active_config_hash
        if eff_hash != self._active_config_hash:
            self.invalidate_policy_cache(eff_hash)

        cached = self._chain_cache.get(eff_hash)
        if cached is not None:
            return JournalChainReport(
                valid=cached.valid,
                total_entries=cached.total_entries,
                head_hash=cached.head_hash,
                active_config_hash=eff_hash,
                broken_seq=cached.broken_seq,
                reason=cached.reason,
                cache_hit=True,
                entries=cached.entries,
            )

        conn = self.db.connect()
        try:
            rows = conn.execute(
                """
                SELECT seq, entry_id, config_hash, cox_request_id, decision_status,
                       payload_json, prev_hash, entry_hash, created_at
                FROM journal_entries
                ORDER BY seq ASC
                """
            ).fetchall()
        finally:
            conn.close()

        records: list[JournalEntryRecord] = []
        expected_prev = GENESIS_HASH
        broken_seq: int | None = None
        reason = "OK"

        for row in rows:
            seq = int(row["seq"])
            payload = json.loads(row["payload_json"])
            rec = JournalEntryRecord(
                seq=seq,
                entry_id=str(row["entry_id"]),
                config_hash=str(row["config_hash"]),
                cox_request_id=str(row["cox_request_id"]),
                decision_status=str(row["decision_status"]),
                payload=payload,
                prev_hash=str(row["prev_hash"]),
                entry_hash=str(row["entry_hash"]),
                created_at=str(row["created_at"]),
            )
            records.append(rec)

            if broken_seq is None:
                if rec.prev_hash != expected_prev:
                    broken_seq = seq
                    reason = f"PREV_HASH_MISMATCH at seq={seq}"
                else:
                    recomputed = compute_entry_hash(
                        entry_id=rec.entry_id,
                        prev_hash=rec.prev_hash,
                        config_hash=rec.config_hash,
                        cox_request_id=rec.cox_request_id,
                        decision_status=rec.decision_status,
                        payload=rec.payload,
                        created_at=rec.created_at,
                    )
                    if recomputed != rec.entry_hash:
                        broken_seq = seq
                        reason = f"ENTRY_HASH_TAMPERED at seq={seq}"
            expected_prev = rec.entry_hash

        head_hash = records[-1].entry_hash if records else GENESIS_HASH
        report = JournalChainReport(
            valid=(broken_seq is None),
            total_entries=len(records),
            head_hash=head_hash,
            active_config_hash=eff_hash,
            broken_seq=broken_seq,
            reason=reason,
            cache_hit=False,
            entries=tuple(records),
        )
        self._chain_cache[eff_hash] = report
        return report

    def export_chain_atomic(self, output_path: Path | str, config_hash: str | None = None) -> JournalExportReceipt:
        """Verify and export the full dispatch journal atomically via fsync + os.replace."""
        report = self.verify_chain(config_hash=config_hash)
        payload = {
            "exported_at": utc_now_iso(),
            "active_config_hash": report.active_config_hash,
            "chain_valid": report.valid,
            "total_entries": report.total_entries,
            "head_hash": report.head_hash,
            "broken_seq": report.broken_seq,
            "reason": report.reason,
            "entries": [entry.to_dict() for entry in report.entries],
        }
        target = atomic_write_json(output_path, payload)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return JournalExportReceipt(
            output_path=str(target),
            total_entries=report.total_entries,
            head_hash=report.head_hash,
            chain_valid=report.valid,
            export_sha256=digest,
        )
