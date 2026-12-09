"""Morning-training mixed-batch lane scheduler with adjudicated batching and batch invariance."""

from __future__ import annotations

from collections import deque
import threading
import time
import tracemalloc
from typing import Any, Callable, Sequence

from rowing_lane_rank.cox_pref_prep.service import parse_timestamp_utc_minutes
from rowing_lane_rank.regatta_lane_vault.contracts import PolicyStateSnapshot
from rowing_lane_rank.rowing_rank_journal.service import RowingRankJournalService

from .contracts import (
    BATCH_JOURNAL_STATUSES,
    CUTOFF_BATCH_FULL,
    CUTOFF_COST_CAP_REACHED,
    CUTOFF_FLUSH,
    CUTOFF_MAX_WAIT_REACHED,
    CUTOFF_SHORT_BOOKING_PROTECTED,
    DECISION_DEFERRED,
    DECISION_DISPATCH,
    DECISION_RERANKED,
    DEFER_WAITING_FOR_FILL,
    BatchingDecision,
    MorningBatchError,
    MorningBatchReport,
    ScheduleTicket,
    TicketOutcome,
)

# Policy payload keys governing batch adjudication (all versioned and rollback-able).
DEFAULT_BATCH_MAX_SIZE = 8
DEFAULT_BATCH_MAX_TOTAL_COST = 64
DEFAULT_BATCH_MAX_WAIT_MS = 250.0
DEFAULT_SHORT_BOOKING_MAX_WAIT_MS = 60.0
DEFAULT_SHORT_BOOKING_DURATION_MIN = 60
DEFAULT_MEMORY_GUARD_RATIO = 2.0

RankCallable = Callable[
    [dict[str, Any], Sequence[dict[str, Any]] | None, Sequence[dict[str, Any]] | None, PolicyStateSnapshot],
    dict[str, Any],
]


class _CutPlan:
    """Internal description of one adjudicated batch cut."""

    __slots__ = ("count", "reason", "total_cost")

    def __init__(self, count: int, reason: str, total_cost: int) -> None:
        self.count = count
        self.reason = reason
        self.total_cost = total_cost


class _PendingRecord:
    """Undispatched scheduling outcome retained for policy-rotation reranking."""

    __slots__ = ("ticket", "outcome")

    def __init__(self, ticket: ScheduleTicket, outcome: TicketOutcome) -> None:
        self.ticket = ticket
        self.outcome = outcome


class MorningBatchSchedulerService:
    """Adjudicates batching timing and dispatches mixed-shell morning-training queues.

    Every crew request is reduced independently through the full ranking pipeline so
    mixed batches (e.g. 8+ crews interleaved with 1x sculls) produce exactly the same
    per-crew scores and rankings as solo scheduling. Batching only shares the policy
    snapshot and compiled floodgate schedules, which saves compute without coupling
    per-request reductions. Undispatched schedules are re-ranked in place whenever the
    floodgate policy rotates, and every batching decision is journaled for replay.
    """

    def __init__(
        self,
        rank_callable: RankCallable,
        journal_service: RowingRankJournalService,
        policy_state_provider: Callable[[], PolicyStateSnapshot],
        default_cost_provider: Callable[[], int],
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._rank_callable = rank_callable
        self._journal = journal_service
        self._policy_state_provider = policy_state_provider
        self._default_cost_provider = default_cost_provider
        self._clock = clock or (lambda: time.monotonic() * 1000.0)
        self._lock = threading.RLock()
        self._queue: deque[ScheduleTicket] = deque()
        self._pending: dict[str, _PendingRecord] = {}
        self._ticket_seq = 0
        self._batch_seq = 0
        self._rerank_errors: deque[dict[str, str]] = deque(maxlen=64)

    # ------------------------------------------------------------------ enqueue
    def enqueue(
        self,
        raw_request: dict[str, Any],
        raw_candidates: Sequence[dict[str, Any]] | None = None,
        raw_floodgates: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Queue one morning-training scheduling request and return its ticket id."""
        if not isinstance(raw_request, dict) or not raw_request:
            raise MorningBatchError("INVALID_BATCH_REQUEST", "Each request must be a non-empty JSON object")
        if raw_candidates is not None and not isinstance(raw_candidates, (list, tuple)):
            raise MorningBatchError("INVALID_BATCH_REQUEST", "candidates must be a JSON array when provided")
        if raw_floodgates is not None and not isinstance(raw_floodgates, (list, tuple)):
            raise MorningBatchError("INVALID_BATCH_REQUEST", "floodgate_windows must be a JSON array when provided")

        duration_min: int | None = None
        try:
            start_min, _ = parse_timestamp_utc_minutes(raw_request.get("start_time"), "start_time")
            end_min, _ = parse_timestamp_utc_minutes(raw_request.get("end_time"), "end_time")
            if end_min > start_min:
                duration_min = end_min - start_min
        except Exception:
            duration_min = None

        if raw_candidates is not None:
            candidate_cost = max(1, len(raw_candidates))
        else:
            candidate_cost = max(1, int(self._default_cost_provider()))

        with self._lock:
            self._ticket_seq += 1
            ticket_id = f"MBT-{self._ticket_seq:04d}"
            self._queue.append(
                ScheduleTicket(
                    ticket_id=ticket_id,
                    raw_request=dict(raw_request),
                    raw_candidates=tuple(raw_candidates) if raw_candidates is not None else None,
                    raw_floodgates=tuple(raw_floodgates) if raw_floodgates is not None else None,
                    enqueued_ms=self._clock(),
                    enqueue_seq=self._ticket_seq,
                    candidate_cost=candidate_cost,
                    booking_duration_min=duration_min,
                )
            )
            return ticket_id

    # ------------------------------------------------------------- policy knobs
    @staticmethod
    def _batch_knobs(policy: dict[str, Any]) -> dict[str, float | int]:
        return {
            "max_size": int(policy.get("batch_max_size", DEFAULT_BATCH_MAX_SIZE)),
            "max_total_cost": int(policy.get("batch_max_total_cost", DEFAULT_BATCH_MAX_TOTAL_COST)),
            "max_wait_ms": float(policy.get("batch_max_wait_ms", DEFAULT_BATCH_MAX_WAIT_MS)),
            "short_wait_ms": float(policy.get("short_booking_max_wait_ms", DEFAULT_SHORT_BOOKING_MAX_WAIT_MS)),
            "short_duration_min": int(
                policy.get("short_booking_duration_minutes", DEFAULT_SHORT_BOOKING_DURATION_MIN)
            ),
        }

    @staticmethod
    def _is_short(ticket: ScheduleTicket, short_duration_min: int) -> bool:
        return ticket.booking_duration_min is not None and ticket.booking_duration_min <= short_duration_min

    # -------------------------------------------------------------- cut planner
    def _plan_cut_locked(self, knobs: dict[str, float | int], flush: bool) -> _CutPlan | None:
        """Adjudicate whether to cut a batch now, and where to cut it.

        Short bookings carry a tighter wait budget: once a queued short booking has
        waited past its budget, the batch is cut immediately after it so it is never
        stuck behind expensive long bookings. Long bookings are bounded by the shared
        max-wait budget, the batch size cap, and the total-cost cap.
        """
        if not self._queue:
            return None
        now = self._clock()
        max_size = int(knobs["max_size"])
        max_total_cost = int(knobs["max_total_cost"])
        short_wait = float(knobs["short_wait_ms"])
        long_wait = float(knobs["max_wait_ms"])
        short_dur = int(knobs["short_duration_min"])

        count = 0
        cost = 0
        for ticket in self._queue:
            if count > 0:
                if count >= max_size:
                    return _CutPlan(count, CUTOFF_BATCH_FULL, cost)
                if cost + ticket.candidate_cost > max_total_cost:
                    return _CutPlan(count, CUTOFF_COST_CAP_REACHED, cost)
            count += 1
            cost += ticket.candidate_cost
            if self._is_short(ticket, short_dur) and (now - ticket.enqueued_ms) >= short_wait:
                return _CutPlan(count, CUTOFF_SHORT_BOOKING_PROTECTED, cost)

        if flush:
            return _CutPlan(count, CUTOFF_FLUSH, cost)

        oldest = self._queue[0]
        oldest_budget = short_wait if self._is_short(oldest, short_dur) else long_wait
        if (now - oldest.enqueued_ms) >= oldest_budget:
            return _CutPlan(count, CUTOFF_MAX_WAIT_REACHED, cost)
        if count >= max_size:
            return _CutPlan(count, CUTOFF_BATCH_FULL, cost)
        return None

    # ----------------------------------------------------------------- dispatch
    def dispatch_ready(self, flush: bool = False, measure_memory: bool = False) -> MorningBatchReport:
        """Dispatch adjudicated batches from the queue, journaling every decision."""
        decisions: list[BatchingDecision] = []
        outcomes: list[TicketOutcome] = []
        deferred_ids: tuple[str, ...] = ()
        reranked = 0
        memory: dict[str, Any] | None = None

        started_tracing = False
        if measure_memory:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                started_tracing = True
            tracemalloc.reset_peak()
            _, peak_before = tracemalloc.get_traced_memory()
        try:
            with self._lock:
                while True:
                    state = self._policy_state_provider()
                    knobs = self._batch_knobs(state.active_payload)
                    plan = self._plan_cut_locked(knobs, flush)
                    if plan is None:
                        if self._queue:
                            deferred_ids = tuple(t.ticket_id for t in self._queue)
                            decisions.append(
                                self._journal_decision_locked(
                                    action=DECISION_DEFERRED,
                                    reason=DEFER_WAITING_FOR_FILL,
                                    tickets=tuple(self._queue),
                                    total_cost=sum(t.candidate_cost for t in self._queue),
                                    state=state,
                                )
                            )
                        break

                    batch_tickets = tuple(self._queue.popleft() for _ in range(plan.count))
                    decisions.append(
                        self._journal_decision_locked(
                            action=DECISION_DISPATCH,
                            reason=plan.reason,
                            tickets=batch_tickets,
                            total_cost=plan.total_cost,
                            state=state,
                        )
                    )
                    for ticket in batch_tickets:
                        outcome = self._run_ticket_locked(ticket, state)
                        outcomes.append(outcome)
                        self._pending[ticket.ticket_id] = _PendingRecord(ticket, outcome)

                    if not flush and not self._queue:
                        break

                # Close the mid-batch rotation race: anything still undispatched must
                # reflect the policy effective right now, even if it rotated while a
                # batch was running under a shared snapshot.
                effective_hash = self._policy_state_provider().config_hash
                reranked = self._rerank_pending_locked(effective_hash)
        finally:
            if measure_memory:
                current_after, peak_after = tracemalloc.get_traced_memory()
                if started_tracing:
                    tracemalloc.stop()
                memory = {
                    "batch_peak_bytes": int(peak_after),
                    "batch_current_bytes": int(current_after),
                    "peak_before_bytes": int(peak_before),
                }

        with self._lock:
            return MorningBatchReport(
                decisions=tuple(decisions),
                outcomes=tuple(outcomes),
                deferred_ticket_ids=deferred_ids,
                pending_dispatch_ids=tuple(self._pending.keys()),
                queue_depth_after=len(self._queue),
                reranked_on_rotation=reranked,
                memory=memory,
            )

    def _run_ticket_locked(self, ticket: ScheduleTicket, state: PolicyStateSnapshot) -> TicketOutcome:
        """Run one crew request independently through the full ranking pipeline."""
        started_ms = self._clock()
        error: str | None = None
        try:
            summary = self._rank_callable(
                ticket.raw_request,
                ticket.raw_candidates,
                ticket.raw_floodgates,
                state,
            )
            status = str(summary.get("status", "UNKNOWN"))
            request_id = str(summary.get("request_id") or ticket.ticket_id)
            raw_schedule = summary.get("final_schedule") or []
            schedule = tuple(
                {
                    "slot_id": str(item.get("slot_id")),
                    "score": float(item.get("score", 0.0)),
                    "rank": idx + 1,
                }
                for idx, item in enumerate(raw_schedule)
            )
            journal_entry = summary.get("journal_entry") or {}
            journal_entry_id = journal_entry.get("entry_id")
        except Exception as exc:  # keep one bad request from sinking the whole batch
            status = "ERROR"
            request_id = str(ticket.raw_request.get("request_id") or ticket.ticket_id)
            schedule = ()
            journal_entry_id = None
            error = f"{type(exc).__name__}: {exc}"
        finished_ms = self._clock()
        return TicketOutcome(
            ticket_id=ticket.ticket_id,
            request_id=request_id,
            status=status,
            config_hash=state.config_hash,
            policy_version=state.active_version,
            final_schedule=schedule,
            journal_entry_id=journal_entry_id,
            enqueued_ms=ticket.enqueued_ms,
            started_ms=started_ms,
            finished_ms=finished_ms,
            wait_ms=started_ms - ticket.enqueued_ms,
        )

    # ------------------------------------------------------------- rerank logic
    def invalidate_policy_cache(self, new_config_hash: str) -> int:
        """Vault listener: re-rank every undispatched schedule under the effective policy."""
        with self._lock:
            return self._rerank_pending_locked(new_config_hash)

    def _rerank_pending_locked(self, effective_config_hash: str) -> int:
        reranked = 0
        for ticket_id, record in list(self._pending.items()):
            previous = record.outcome
            if previous.config_hash == effective_config_hash:
                continue
            try:
                state = self._policy_state_provider()
                fresh = self._run_ticket_locked(record.ticket, state)
            except Exception as exc:  # never let rerank failure break publish/rollback
                self._rerank_errors.append(
                    {"ticket_id": ticket_id, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            updated = TicketOutcome(
                ticket_id=fresh.ticket_id,
                request_id=fresh.request_id,
                status=fresh.status,
                config_hash=fresh.config_hash,
                policy_version=fresh.policy_version,
                final_schedule=fresh.final_schedule,
                journal_entry_id=fresh.journal_entry_id,
                enqueued_ms=previous.enqueued_ms,
                started_ms=fresh.started_ms,
                finished_ms=fresh.finished_ms,
                wait_ms=previous.wait_ms,
                rerank_count=previous.rerank_count + 1,
                error=fresh.error,
            )
            self._pending[ticket_id] = _PendingRecord(record.ticket, updated)
            try:
                self._journal.append_decision(
                    cox_request_id=updated.request_id,
                    decision_status=DECISION_RERANKED,
                    config_hash=effective_config_hash,
                    payload={
                        "ticket_id": ticket_id,
                        "previous_config_hash": previous.config_hash,
                        "effective_config_hash": effective_config_hash,
                        "previous_status": previous.status,
                        "new_status": updated.status,
                        "new_schedule": [item["slot_id"] for item in updated.final_schedule],
                        "rerank_count": updated.rerank_count,
                    },
                )
            except Exception as exc:
                self._rerank_errors.append(
                    {"ticket_id": ticket_id, "error": f"journal: {type(exc).__name__}: {exc}"}
                )
            reranked += 1
        return reranked

    # ----------------------------------------------------------------- journal
    def _journal_decision_locked(
        self,
        action: str,
        reason: str,
        tickets: tuple[ScheduleTicket, ...],
        total_cost: int,
        state: PolicyStateSnapshot,
    ) -> BatchingDecision:
        self._batch_seq += 1
        batch_id = f"MBD-{self._batch_seq:04d}"
        now = self._clock()
        oldest_wait = (now - tickets[0].enqueued_ms) if tickets else 0.0
        short_dur = int(
            state.active_payload.get("short_booking_duration_minutes", DEFAULT_SHORT_BOOKING_DURATION_MIN)
        )
        entry_id: str | None = None
        try:
            entry = self._journal.append_decision(
                cox_request_id=batch_id,
                decision_status=action,
                config_hash=state.config_hash,
                payload={
                    "batch_id": batch_id,
                    "action": action,
                    "cutoff_reason": reason,
                    "ticket_ids": [t.ticket_id for t in tickets],
                    "request_ids": [str(t.raw_request.get("request_id") or t.ticket_id) for t in tickets],
                    "queue_depth_before": len(self._queue) + len(tickets),
                    "oldest_wait_ms": oldest_wait,
                    "short_booking_present": any(self._is_short(t, short_dur) for t in tickets),
                    "batch_total_cost": total_cost,
                    "shared_policy_snapshot": True,
                    "policy_version": state.active_version,
                    "decided_at_ms": now,
                },
            )
            entry_id = entry.entry_id
        except Exception as exc:
            self._rerank_errors.append({"batch_id": batch_id, "error": f"journal: {type(exc).__name__}: {exc}"})
        return BatchingDecision(
            batch_id=batch_id,
            action=action,
            cutoff_reason=reason,
            ticket_ids=tuple(t.ticket_id for t in tickets),
            queue_depth_before=len(self._queue) + len(tickets),
            oldest_wait_ms=oldest_wait,
            short_booking_present=any(self._is_short(t, short_dur) for t in tickets),
            batch_total_cost=total_cost,
            config_hash=state.config_hash,
            policy_version=state.active_version,
            shared_policy_snapshot=True,
            decided_at_ms=now,
            journal_entry_id=entry_id,
        )

    def replay_decisions(self) -> list[dict[str, Any]]:
        """Replay every batching decision from the hash-chained dispatch journal."""
        report = self._journal.verify_chain()
        replayed: list[dict[str, Any]] = []
        for entry in report.entries:
            if entry.decision_status in BATCH_JOURNAL_STATUSES:
                replayed.append(entry.to_dict())
        return replayed

    # ---------------------------------------------------------------- lifecycle
    def acknowledge(self, ticket_id: str) -> TicketOutcome:
        """Mark a pending schedule as dispatched; it is then exempt from reranking."""
        with self._lock:
            record = self._pending.pop(ticket_id, None)
            if record is None:
                raise MorningBatchError(
                    "UNKNOWN_TICKET",
                    f"Ticket {ticket_id!r} is not pending dispatch (unknown or already dispatched)",
                )
            return record.outcome

    def pending_outcomes(self) -> list[TicketOutcome]:
        """List compact outcomes still awaiting dispatch acknowledgement."""
        with self._lock:
            return [record.outcome for record in self._pending.values()]

    def queue_snapshot(self) -> dict[str, Any]:
        """Inspect queue depth, pending dispatch count, and rerank error tail."""
        with self._lock:
            now = self._clock()
            return {
                "queue_depth": len(self._queue),
                "queued_ticket_ids": [t.ticket_id for t in self._queue],
                "oldest_queued_wait_ms": (now - self._queue[0].enqueued_ms) if self._queue else 0.0,
                "pending_dispatch_ids": list(self._pending.keys()),
                "rerank_error_count": len(self._rerank_errors),
                "rerank_errors": list(self._rerank_errors),
            }
