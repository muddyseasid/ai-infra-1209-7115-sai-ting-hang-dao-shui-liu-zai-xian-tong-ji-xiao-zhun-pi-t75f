"""Data contracts for SHA-256 hash-chain dispatch journal and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class JournalError(ValueError):
    """Raised when journal entries or verification checks fail."""


@dataclass(frozen=True, slots=True)
class JournalEntryRecord:
    """Single immutable hash-chained rowing lane dispatch voucher."""

    seq: int
    entry_id: str
    config_hash: str
    cox_request_id: str
    decision_status: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize journal entry record."""
        return {
            "seq": self.seq,
            "entry_id": self.entry_id,
            "config_hash": self.config_hash,
            "cox_request_id": self.cox_request_id,
            "decision_status": self.decision_status,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class JournalChainReport:
    """Verification report across the entire hash-chained dispatch journal."""

    valid: bool
    total_entries: int
    head_hash: str
    active_config_hash: str
    broken_seq: int | None
    reason: str
    cache_hit: bool = False
    entries: tuple[JournalEntryRecord, ...] = field(default_factory=tuple)

    def to_dict(self, include_entries: bool = True) -> dict[str, Any]:
        """Serialize verification report."""
        data: dict[str, Any] = {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "head_hash": self.head_hash,
            "active_config_hash": self.active_config_hash,
            "broken_seq": self.broken_seq,
            "reason": self.reason,
            "cache_hit": self.cache_hit,
        }
        if include_entries:
            data["entries"] = [entry.to_dict() for entry in self.entries]
        return data


@dataclass(frozen=True, slots=True)
class JournalExportReceipt:
    """Receipt confirming atomic fsync + os.replace JSON export."""

    output_path: str
    total_entries: int
    head_hash: str
    chain_valid: bool
    export_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize export receipt."""
        return {
            "output_path": self.output_path,
            "total_entries": self.total_entries,
            "head_hash": self.head_hash,
            "chain_valid": self.chain_valid,
            "export_sha256": self.export_sha256,
        }
