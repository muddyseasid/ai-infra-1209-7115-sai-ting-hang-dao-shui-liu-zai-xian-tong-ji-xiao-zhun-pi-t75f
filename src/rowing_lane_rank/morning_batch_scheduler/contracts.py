"""Data contracts for the morning-training mixed-batch lane scheduling subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class MorningBatchError(ValueError):
    """Raised when morning batch scheduling inputs or lifecycle transitions are invalid."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


# Batch cut-off reason codes (why the system decided to dispatch this batch now).
CUTOFF_BATCH_FULL = "BATCH_FULL"
CUTOFF_COST_CAP_REACHED = "COST_CAP_REACHED"
CUTOFF_MAX_WAIT_REACHED = "MAX_WAIT_REACHED"
CUTOFF_SHORT_BOOKING_PROTECTED = "SHORT_BOOKING_PROTECTED"
CUTOFF_FLUSH = "FLUSH"

# Defer reason code (why the system decided to keep waiting for more arrivals).
DEFER_WAITING_FOR_FILL = "WAITING_FOR_BATCH_FILL"

# Journal decision statuses emitted by the morning batch scheduler.
DECISION_DISPATCH = "BATCH_DISPATCHED"
DECISION_DEFERRED = "BATCH_DEFERRED"
DECISION_RERANKED = "RERANKED_ON_POLICY_ROTATION"

BATCH_JOURNAL_STATUSES = (DECISION_DISPATCH, DECISION_DEFERRED, DECISION_RERANKED)


@dataclass(frozen=True, slots=True)
class ScheduleTicket:
    """One queued morning-training lane scheduling request awaiting batch dispatch."""

    ticket_id: str
    raw_request: dict[str, Any]
    raw_candidates: tuple[dict[str, Any], ...] | None
    raw_floodgates: tuple[dict[str, Any], ...] | None
    enqueued_ms: float
    enqueue_seq: int
    candidate_cost: int
    booking_duration_min: int | None


@dataclass(frozen=True, slots=True)
class BatchingDecision:
    """Auditable record of one system-adjudicated batching timing decision."""

    batch_id: str
    action: str
    cutoff_reason: str
    ticket_ids: tuple[str, ...]
    queue_depth_before: int
    oldest_wait_ms: float
    short_booking_present: bool
    batch_total_cost: int
    config_hash: str
    policy_version: int
    shared_policy_snapshot: bool
    decided_at_ms: float
    journal_entry_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize batching decision."""
        return {
            "batch_id": self.batch_id,
            "action": self.action,
            "cutoff_reason": self.cutoff_reason,
            "ticket_ids": list(self.ticket_ids),
            "queue_depth_before": self.queue_depth_before,
            "oldest_wait_ms": self.oldest_wait_ms,
            "short_booking_present": self.short_booking_present,
            "batch_total_cost": self.batch_total_cost,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "shared_policy_snapshot": self.shared_policy_snapshot,
            "decided_at_ms": self.decided_at_ms,
            "journal_entry_id": self.journal_entry_id,
        }


@dataclass(frozen=True, slots=True)
class TicketOutcome:
    """Compact per-crew scheduling receipt retained from a dispatched batch."""

    ticket_id: str
    request_id: str
    status: str
    config_hash: str
    policy_version: int
    final_schedule: tuple[dict[str, Any], ...]
    journal_entry_id: str | None
    enqueued_ms: float
    started_ms: float
    finished_ms: float
    wait_ms: float
    rerank_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize compact ticket outcome."""
        return {
            "ticket_id": self.ticket_id,
            "request_id": self.request_id,
            "status": self.status,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "final_schedule": [dict(item) for item in self.final_schedule],
            "journal_entry_id": self.journal_entry_id,
            "enqueued_ms": self.enqueued_ms,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "wait_ms": self.wait_ms,
            "rerank_count": self.rerank_count,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class MorningBatchReport:
    """Result of one dispatch_ready pass over the morning-training queue."""

    decisions: tuple[BatchingDecision, ...]
    outcomes: tuple[TicketOutcome, ...]
    deferred_ticket_ids: tuple[str, ...]
    pending_dispatch_ids: tuple[str, ...]
    queue_depth_after: int
    reranked_on_rotation: int
    memory: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize morning batch dispatch report."""
        return {
            "decisions": [d.to_dict() for d in self.decisions],
            "outcomes": [o.to_dict() for o in self.outcomes],
            "deferred_ticket_ids": list(self.deferred_ticket_ids),
            "pending_dispatch_ids": list(self.pending_dispatch_ids),
            "queue_depth_after": self.queue_depth_after,
            "reranked_on_rotation": self.reranked_on_rotation,
            "memory": dict(self.memory) if self.memory else None,
        }
