"""Data contracts for versioned rowing lane policy storage and cache broadcast."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rowing_lane_rank.rowing_wal_db import DatabaseConflictError


class PolicyValidationError(ValueError):
    """Raised when a policy payload fails domain bounds validation."""


class StalePolicyVersionError(DatabaseConflictError):
    """Raised when expected_version does not match active_version in BEGIN IMMEDIATE."""


@dataclass(frozen=True, slots=True)
class PolicyVersionRecord:
    """Immutable snapshot of one published rowing lane ranking policy version."""

    version: int
    policy_key: str
    config_hash: str
    payload: dict[str, Any]
    actor: str
    reason: str
    created_at: str
    is_active: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy version record."""
        return {
            "version": self.version,
            "policy_key": self.policy_key,
            "config_hash": self.config_hash,
            "payload": dict(self.payload),
            "actor": self.actor,
            "reason": self.reason,
            "created_at": self.created_at,
            "is_active": self.is_active,
        }


@dataclass(frozen=True, slots=True)
class PolicyStateSnapshot:
    """Current active policy state alongside version history and WAL status."""

    active_version: int
    config_hash: str
    wal_mode: str
    active_payload: dict[str, Any]
    history: tuple[PolicyVersionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy governance snapshot."""
        return {
            "active_version": self.active_version,
            "config_hash": self.config_hash,
            "wal_mode": self.wal_mode,
            "active_payload": dict(self.active_payload),
            "history": [item.to_dict() for item in self.history],
        }


@dataclass(frozen=True, slots=True)
class PolicyPublishReceipt:
    """Confirmation of atomic policy commit and downstream cache invalidation."""

    operation: str
    previous_version: int
    active_version: int
    previous_hash: str
    new_config_hash: str
    invalidated_modules: tuple[str, ...] = field(default_factory=tuple)
    purged_cache_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize publish/rollback receipt."""
        return {
            "operation": self.operation,
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "previous_hash": self.previous_hash,
            "new_config_hash": self.new_config_hash,
            "invalidated_modules": list(self.invalidated_modules),
            "purged_cache_counts": dict(self.purged_cache_counts),
        }
