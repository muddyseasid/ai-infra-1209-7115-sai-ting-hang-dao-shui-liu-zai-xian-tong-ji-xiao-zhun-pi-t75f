"""Tests for morning_batch_scheduler: batch invariance, adjudicated timing, rotation rerank, memory guard."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import tracemalloc
import unittest

from rowing_lane_rank.lane_coordinator import LaneCoordinator
from rowing_lane_rank.morning_batch_scheduler import (
    CUTOFF_BATCH_FULL,
    CUTOFF_COST_CAP_REACHED,
    CUTOFF_FLUSH,
    CUTOFF_MAX_WAIT_REACHED,
    CUTOFF_SHORT_BOOKING_PROTECTED,
    DECISION_DEFERRED,
    DECISION_DISPATCH,
    DECISION_RERANKED,
    DEFER_WAITING_FOR_FILL,
    MorningBatchError,
    MorningBatchSchedulerService,
)
from rowing_lane_rank.regatta_lane_vault import StalePolicyVersionError
from rowing_lane_rank.rowing_wal_db import load_json_file, project_root


def _slot(slot_id: str, start_min: int, end_min: int, **overrides) -> dict:
    base = {
        "slot_id": slot_id,
        "lane_code": f"LANE-{slot_id}",
        "zone": "Main-Course",
        "start_time": start_min,
        "end_time": end_min,
        "water_depth_m": 3.0,
        "lane_width_m": 6.0,
        "flow_velocity_mps": 0.5,
        "crosswind_mps": 2.0,
        "wave_height_m": 0.10,
        "dock_distance_m": 150.0,
        "smoothness_prior": 0.85,
        "supported_shells": ["1x", "2x", "4x", "4-", "8+"],
        "assigned_shell_hint": "1x",
    }
    base.update(overrides)
    return base


# Epoch-minute helpers anchored to 2026-12-06T06:00:00Z (29894700).
T0 = 29894700


def _mixed_candidates() -> list[dict]:
    return [
        _slot("C1", T0, T0 + 90, water_depth_m=2.8, flow_velocity_mps=0.42, crosswind_mps=2.1),
        _slot("C2", T0, T0 + 90, water_depth_m=2.6, flow_velocity_mps=0.48, crosswind_mps=2.6,
              assigned_shell_hint="8+"),
        _slot("C3", T0 + 90, T0 + 180, water_depth_m=3.1, flow_velocity_mps=0.61, crosswind_mps=3.4),
        _slot("C4", T0 + 180, T0 + 270, water_depth_m=3.0, flow_velocity_mps=1.15, crosswind_mps=4.8,
              wave_height_m=0.28),
        _slot("C5", T0 + 270, T0 + 360, water_depth_m=2.4, flow_velocity_mps=0.72, crosswind_mps=3.0),
    ]


def _request(req_id: str, shell: str, start_min: int, end_min: int, tier: str = "standard") -> dict:
    return {
        "request_id": req_id,
        "cox_name": f"Cox-{req_id}",
        "shell_type": shell,
        "tolerance_tier": tier,
        "start_time": start_min,
        "end_time": end_min,
    }


class FakeClock:
    def __init__(self, start_ms: float = 1_000.0) -> None:
        self.now = start_ms

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms


class MorningBatchTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "mb.sqlite3"
        self.coordinator = LaneCoordinator(db_path=self.db_path)
        self.scheduler = self.coordinator.morning_batch_service

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _solo_schedule(self, req: dict, cands: list[dict]) -> list[dict]:
        solo = self.coordinator.rank_pipeline(req, raw_candidates=cands, record_journal=False)
        return [
            {"slot_id": s["slot_id"], "score": s["score"], "rank": idx + 1}
            for idx, s in enumerate(solo.get("final_schedule", []))
        ]


class TestMixedShellBatchInvariance(MorningBatchTestBase):
    """Mixing 8+ crews into the morning batch must not perturb 1x scores or ranks."""

    def test_single_scull_scores_match_solo_when_eights_join_batch(self) -> None:
        cands = _mixed_candidates()
        req_1x = _request("SOLO-1X", "1x", T0, T0 + 360)
        req_8p = _request("HEAVY-8P", "8+", T0, T0 + 360, tier="regatta_pro")
        req_2x = _request("MID-2X", "2x", T0, T0 + 360)

        solo_1x = self._solo_schedule(req_1x, cands)
        solo_8p = self._solo_schedule(req_8p, cands)
        solo_2x = self._solo_schedule(req_2x, cands)

        for req, cand in ((req_1x, cands), (req_8p, cands), (req_2x, cands)):
            self.scheduler.enqueue(req, cand)
        report = self.scheduler.dispatch_ready(flush=True)
        self.assertEqual(len(report.outcomes), 3)

        by_request = {o.request_id: o for o in report.outcomes}
        for req_id, solo_sched in (("SOLO-1X", solo_1x), ("HEAVY-8P", solo_8p), ("MID-2X", solo_2x)):
            outcome = by_request[req_id]
            self.assertEqual(outcome.status, "SCHEDULED")
            batch_sched = [dict(item) for item in outcome.final_schedule]
            self.assertEqual([s["slot_id"] for s in batch_sched], [s["slot_id"] for s in solo_sched])
            self.assertEqual([s["rank"] for s in batch_sched], [s["rank"] for s in solo_sched])
            for b_item, s_item in zip(batch_sched, solo_sched):
                self.assertAlmostEqual(b_item["score"], s_item["score"], places=12)

    def test_out_of_order_enqueue_and_split_points_keep_invariance(self) -> None:
        cands = _mixed_candidates()
        reqs = [
            _request("ORD-1X-A", "1x", T0, T0 + 360),
            _request("ORD-8P-A", "8+", T0, T0 + 360),
            _request("ORD-4X-A", "4x", T0, T0 + 360),
            _request("ORD-1X-B", "1x", T0, T0 + 360),
            _request("ORD-2X-A", "2x", T0, T0 + 360),
        ]
        solo_map = {r["request_id"]: self._solo_schedule(r, cands) for r in reqs}

        def run_batch(order: list[int], max_size: int) -> dict[str, list[dict]]:
            tmp = tempfile.TemporaryDirectory()
            try:
                coord = LaneCoordinator(db_path=Path(tmp.name) / "split.sqlite3")
                policy = dict(coord.vault_service.get_state().active_payload)
                policy["batch_max_size"] = max_size
                coord.vault_service.publish_policy(policy, expected_version=1)
                sched = coord.morning_batch_service
                for idx in order:
                    sched.enqueue(reqs[idx], cands)
                report = sched.dispatch_ready(flush=True)
                return {o.request_id: [dict(i) for i in o.final_schedule] for o in report.outcomes}
            finally:
                tmp.cleanup()

        forward = run_batch([0, 1, 2, 3, 4], max_size=8)
        shuffled = run_batch([3, 0, 4, 1, 2], max_size=2)
        for req_id, solo_sched in solo_map.items():
            for variant in (forward, shuffled):
                got = variant[req_id]
                self.assertEqual([s["slot_id"] for s in got], [s["slot_id"] for s in solo_sched])
                for g_item, s_item in zip(got, solo_sched):
                    self.assertAlmostEqual(g_item["score"], s_item["score"], places=12)

    def test_shared_policy_snapshot_saves_compute(self) -> None:
        cands = _mixed_candidates()
        reqs = [_request(f"SNAP-{i}", "1x", T0, T0 + 360) for i in range(4)]
        calls = {"count": 0}
        original_get_state = self.coordinator.vault_service.get_state

        def counting_get_state():
            calls["count"] += 1
            return original_get_state()

        self.coordinator.vault_service.get_state = counting_get_state  # type: ignore[method-assign]
        try:
            for req in reqs:
                self.scheduler.enqueue(req, cands)
            report = self.scheduler.dispatch_ready(flush=True)
        finally:
            self.coordinator.vault_service.get_state = original_get_state  # type: ignore[method-assign]
        self.assertEqual(len(report.outcomes), 4)
        # One snapshot per batch cut plus one post-dispatch rotation check, not one per ticket.
        self.assertLessEqual(calls["count"], 3)
        for decision in report.decisions:
            if decision.action == DECISION_DISPATCH:
                self.assertTrue(decision.shared_policy_snapshot)


class TestAdjudicatedBatchingTiming(MorningBatchTestBase):
    """The system adjudicates when to cut a batch; short bookings never wait for long ones."""

    def _make_scheduler(self, clock: FakeClock, **knob_overrides) -> MorningBatchSchedulerService:
        coord = self.coordinator
        if knob_overrides:
            state = coord.vault_service.get_state()
            policy = dict(state.active_payload)
            policy.update(knob_overrides)
            coord.vault_service.publish_policy(policy, expected_version=state.active_version)
        return MorningBatchSchedulerService(
            rank_callable=coord._rank_pipeline_for_batch,
            journal_service=coord.journal_service,
            policy_state_provider=coord.vault_service.get_state,
            default_cost_provider=lambda: 5,
            clock=clock,
        )

    def test_short_booking_cut_ahead_of_clustered_long_bookings(self) -> None:
        clock = FakeClock()
        sched = self._make_scheduler(
            clock,
            batch_max_size=8,
            batch_max_total_cost=100,
            batch_max_wait_ms=10_000.0,
            short_booking_max_wait_ms=50.0,
            short_booking_duration_minutes=60,
        )
        long_req = _request("LONG-8P", "8+", T0, T0 + 480)  # 8h booking -> long
        short_req = _request("SHORT-1X", "1x", T0, T0 + 45)  # 45min booking -> short
        sched.enqueue(long_req, _mixed_candidates())
        sched.enqueue(_request("LONG-4X", "4x", T0, T0 + 480), _mixed_candidates())
        sched.enqueue(short_req, _mixed_candidates())
        clock.advance(75.0)  # short booking's 50ms budget is now exceeded behind the long tail

        report = sched.dispatch_ready(flush=False)
        dispatch_decisions = [d for d in report.decisions if d.action == DECISION_DISPATCH]
        self.assertGreaterEqual(len(dispatch_decisions), 1)
        first = dispatch_decisions[0]
        self.assertEqual(first.cutoff_reason, CUTOFF_SHORT_BOOKING_PROTECTED)
        self.assertTrue(first.short_booking_present)
        # The short booking is dispatched in the first cut instead of queueing behind the long tail.
        short_outcome = next(o for o in report.outcomes if o.request_id == "SHORT-1X")
        self.assertLess(short_outcome.wait_ms, 10_000.0)
        self.assertLessEqual(short_outcome.wait_ms, 75.0 + 1e-6)

    def test_defer_then_dispatch_on_wait_budget_and_replay(self) -> None:
        clock = FakeClock()
        sched = self._make_scheduler(
            clock,
            batch_max_size=8,
            batch_max_wait_ms=200.0,
            short_booking_max_wait_ms=60.0,
        )
        req = _request("DEFER-1X", "1x", T0, T0 + 360)
        sched.enqueue(req, _mixed_candidates())

        idle_report = sched.dispatch_ready(flush=False)
        self.assertEqual(idle_report.outcomes, ())
        self.assertEqual(len(idle_report.decisions), 1)
        defer = idle_report.decisions[0]
        self.assertEqual(defer.action, DECISION_DEFERRED)
        self.assertEqual(defer.cutoff_reason, DEFER_WAITING_FOR_FILL)
        self.assertEqual(idle_report.deferred_ticket_ids, ("MBT-0001",))

        clock.advance(250.0)  # exceed batch_max_wait_ms
        fired = sched.dispatch_ready(flush=False)
        fired_dispatch = [d for d in fired.decisions if d.action == DECISION_DISPATCH]
        self.assertEqual(len(fired_dispatch), 1)
        self.assertEqual(fired_dispatch[0].cutoff_reason, CUTOFF_MAX_WAIT_REACHED)
        self.assertEqual(len(fired.outcomes), 1)

        replayed = sched.replay_decisions()
        statuses = [entry["decision_status"] for entry in replayed]
        self.assertIn(DECISION_DEFERRED, statuses)
        self.assertIn(DECISION_DISPATCH, statuses)
        defer_entry = next(e for e in replayed if e["decision_status"] == DECISION_DEFERRED)
        self.assertEqual(defer_entry["payload"]["cutoff_reason"], DEFER_WAITING_FOR_FILL)
        self.assertEqual(defer_entry["payload"]["ticket_ids"], ["MBT-0001"])

    def test_size_and_cost_caps_cut_batches(self) -> None:
        clock = FakeClock()
        sched = self._make_scheduler(clock, batch_max_size=2, batch_max_total_cost=1000)
        for i in range(5):
            sched.enqueue(_request(f"SIZE-{i}", "1x", T0, T0 + 360), _mixed_candidates())
        report = sched.dispatch_ready(flush=True)
        reasons = [d.cutoff_reason for d in report.decisions if d.action == DECISION_DISPATCH]
        self.assertEqual(reasons, [CUTOFF_BATCH_FULL, CUTOFF_BATCH_FULL, CUTOFF_FLUSH])

        clock2 = FakeClock()
        sched2 = self._make_scheduler(clock2, batch_max_size=99, batch_max_total_cost=6)
        for i in range(3):
            sched2.enqueue(_request(f"COST-{i}", "1x", T0, T0 + 360), _mixed_candidates())
        report2 = sched2.dispatch_ready(flush=True)
        reasons2 = [d.cutoff_reason for d in report2.decisions if d.action == DECISION_DISPATCH]
        self.assertEqual(reasons2, [CUTOFF_COST_CAP_REACHED, CUTOFF_COST_CAP_REACHED, CUTOFF_FLUSH])
        sizes = [len(d.ticket_ids) for d in report2.decisions if d.action == DECISION_DISPATCH]
        self.assertEqual(sizes, [1, 1, 1])

    def test_acknowledge_lifecycle_and_unknown_ticket(self) -> None:
        req = _request("ACK-1X", "1x", T0, T0 + 360)
        ticket_id = self.scheduler.enqueue(req, _mixed_candidates())
        report = self.scheduler.dispatch_ready(flush=True)
        self.assertIn(ticket_id, report.pending_dispatch_ids)
        outcome = self.scheduler.acknowledge(ticket_id)
        self.assertEqual(outcome.ticket_id, ticket_id)
        self.assertEqual(self.scheduler.pending_outcomes(), [])
        with self.assertRaises(MorningBatchError) as ctx:
            self.scheduler.acknowledge(ticket_id)
        self.assertEqual(ctx.exception.code, "UNKNOWN_TICKET")


class TestPolicyRotationRerank(MorningBatchTestBase):
    """Undispatched schedules must be re-ranked under the effective policy after rotation."""

    def _new_policy_payload(self, **changes) -> dict:
        payload = dict(self.coordinator.vault_service.get_state().active_payload)
        payload.update(changes)
        return payload

    def test_pending_reranked_on_publish_and_rollback(self) -> None:
        cands = _mixed_candidates()
        req = _request("ROT-1X", "1x", T0, T0 + 360)
        ticket_id = self.scheduler.enqueue(req, cands)
        self.scheduler.dispatch_ready(flush=True)
        state_v1 = self.coordinator.vault_service.get_state()
        pending_before = {o.ticket_id: o for o in self.scheduler.pending_outcomes()}
        self.assertEqual(pending_before[ticket_id].config_hash, state_v1.config_hash)
        self.assertEqual(pending_before[ticket_id].rerank_count, 0)

        # Publish a new floodgate policy: pending (not yet dispatched) schedule re-ranks.
        receipt = self.coordinator.vault_service.publish_policy(
            self._new_policy_payload(calm_penalty_amplitude=0.9, calm_buffer_minutes=120),
            expected_version=1,
        )
        self.assertIn("morning_batch_scheduler", receipt.invalidated_modules)
        pending_mid = {o.ticket_id: o for o in self.scheduler.pending_outcomes()}
        self.assertEqual(pending_mid[ticket_id].config_hash, receipt.new_config_hash)
        self.assertEqual(pending_mid[ticket_id].rerank_count, 1)
        self.assertEqual(pending_mid[ticket_id].policy_version, 2)

        # Roll back to v1: pending schedule re-ranks again under the restored policy.
        rb_receipt = self.coordinator.vault_service.rollback_policy(target_version=1, expected_version=2)
        pending_after = {o.ticket_id: o for o in self.scheduler.pending_outcomes()}
        self.assertEqual(pending_after[ticket_id].config_hash, rb_receipt.new_config_hash)
        self.assertEqual(pending_after[ticket_id].rerank_count, 2)

        rerank_entries = [
            e for e in self.scheduler.replay_decisions() if e["decision_status"] == DECISION_RERANKED
        ]
        self.assertEqual(len(rerank_entries), 2)
        self.assertEqual(rerank_entries[0]["payload"]["ticket_id"], ticket_id)
        self.assertEqual(
            rerank_entries[0]["payload"]["previous_config_hash"], state_v1.config_hash
        )
        self.assertTrue(self.coordinator.journal_service.verify_chain().valid)

    def test_acknowledged_tickets_are_not_reranked(self) -> None:
        cands = _mixed_candidates()
        req_a = _request("ACKED-1X", "1x", T0, T0 + 360)
        req_b = _request("PENDING-2X", "2x", T0, T0 + 360)
        t_a = self.scheduler.enqueue(req_a, cands)
        t_b = self.scheduler.enqueue(req_b, cands)
        self.scheduler.dispatch_ready(flush=True)
        acked = self.scheduler.acknowledge(t_a)
        self.assertEqual(acked.rerank_count, 0)

        self.coordinator.vault_service.publish_policy(
            self._new_policy_payload(calm_penalty_amplitude=0.8), expected_version=1
        )
        remaining = {o.ticket_id: o for o in self.scheduler.pending_outcomes()}
        self.assertNotIn(t_a, remaining)
        self.assertEqual(remaining[t_b].rerank_count, 1)

    def test_concurrent_publish_rollback_and_dispatch_stay_consistent(self) -> None:
        cands = _mixed_candidates()
        errors: list[Exception] = []

        def publisher(rounds: int) -> None:
            try:
                for _ in range(rounds):
                    state = self.coordinator.vault_service.get_state()
                    payload = dict(state.active_payload)
                    payload["calm_penalty_amplitude"] = 0.4 + 0.01 * (state.active_version % 5)
                    try:
                        self.coordinator.vault_service.publish_policy(
                            payload, expected_version=state.active_version, actor="concurrent_test"
                        )
                    except StalePolicyVersionError:
                        continue
            except Exception as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)

        def rollbacker(rounds: int) -> None:
            try:
                for _ in range(rounds):
                    state = self.coordinator.vault_service.get_state()
                    try:
                        self.coordinator.vault_service.rollback_policy(
                            target_version=1,
                            expected_version=state.active_version,
                            actor="concurrent_test",
                        )
                    except StalePolicyVersionError:
                        continue
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def dispatcher(rounds: int) -> None:
            try:
                for i in range(rounds):
                    self.scheduler.enqueue(_request(f"CONC-{i}", "1x", T0, T0 + 360), cands)
                    self.scheduler.dispatch_ready(flush=True)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=publisher, args=(6,)),
            threading.Thread(target=rollbacker, args=(4,)),
            threading.Thread(target=dispatcher, args=(8,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertEqual(errors, [])

        final_hash = self.coordinator.vault_service.get_state().config_hash
        for outcome in self.scheduler.pending_outcomes():
            self.assertEqual(outcome.config_hash, final_hash)
        self.assertTrue(self.coordinator.journal_service.verify_chain().valid)


class TestMixedBatchMemoryGuard(MorningBatchTestBase):
    """Mixed-batch peak memory must stay within twice the per-crew solo peak."""

    def test_batch_peak_memory_within_twice_solo_peak(self) -> None:
        long_cands = _mixed_candidates() * 6  # 30 candidates -> expensive long bookings
        long_cands = [dict(c, slot_id=f"{c['slot_id']}-L{i}") for i, c in enumerate(long_cands)]
        short_cands = _mixed_candidates()[:3]

        tickets: list[tuple[dict, list[dict]]] = []
        for i in range(18):
            if i % 3 == 2:
                tickets.append((_request(f"MEM-LONG-{i}", "8+", T0, T0 + 480), long_cands))
            else:
                tickets.append((_request(f"MEM-SHORT-{i}", "1x", T0, T0 + 45), short_cands))

        # Warm up caches so measurements reflect steady-state allocation.
        for req, cand in tickets[:3]:
            self.coordinator.rank_pipeline(req, raw_candidates=cand, record_journal=False)

        # Like-for-like solo baseline: serial per-crew scheduling that also retains
        # every crew's compact schedule, mirroring what the batch must keep pending.
        tracemalloc.start()
        tracemalloc.reset_peak()
        solo_kept: list[dict] = []
        try:
            for req, cand in tickets:
                summary = self.coordinator.rank_pipeline(req, raw_candidates=cand, record_journal=False)
                solo_kept.append(
                    {
                        "request_id": summary["request_id"],
                        "schedule": [
                            {"slot_id": s["slot_id"], "score": s["score"]}
                            for s in summary.get("final_schedule", [])
                        ],
                    }
                )
            _, solo_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        del solo_kept

        for req, cand in tickets:
            self.scheduler.enqueue(req, cand)
        report = self.scheduler.dispatch_ready(flush=True, measure_memory=True)
        self.assertIsNotNone(report.memory)
        batch_peak = int(report.memory["batch_peak_bytes"])

        policy = self.coordinator.vault_service.get_state().active_payload
        guard = float(policy.get("batch_memory_guard_ratio", 2.0))
        self.assertEqual(guard, 2.0)
        ratio = batch_peak / solo_peak
        self.assertLessEqual(
            ratio,
            guard,
            f"mixed-batch peak {batch_peak}B exceeds {guard}x solo peak {solo_peak}B (ratio={ratio:.3f})",
        )

    def test_tracemalloc_guard_visible_in_report(self) -> None:
        req = _request("MEM-VIS", "1x", T0, T0 + 360)
        self.scheduler.enqueue(req, _mixed_candidates())
        report = self.scheduler.dispatch_ready(flush=True, measure_memory=True)
        self.assertIn("batch_peak_bytes", report.memory or {})
        self.assertGreater(report.memory["batch_peak_bytes"], 0)  # type: ignore[index]


class TestBatchJournalReplay(MorningBatchTestBase):
    def test_dispatch_decisions_replayable_and_chain_valid(self) -> None:
        cands = _mixed_candidates()
        for i in range(3):
            self.scheduler.enqueue(_request(f"REPLAY-{i}", "1x", T0, T0 + 360), cands)
        report = self.scheduler.dispatch_ready(flush=True)
        self.assertEqual(len(report.outcomes), 3)

        replayed = self.scheduler.replay_decisions()
        dispatched = [e for e in replayed if e["decision_status"] == DECISION_DISPATCH]
        self.assertGreaterEqual(len(dispatched), 1)
        first = dispatched[0]
        self.assertEqual(first["payload"]["cutoff_reason"], CUTOFF_FLUSH)
        self.assertEqual(len(first["payload"]["ticket_ids"]), 3)
        self.assertTrue(first["payload"]["shared_policy_snapshot"])
        self.assertEqual(first["config_hash"], self.coordinator.vault_service.get_state().config_hash)

        chain = self.coordinator.journal_service.verify_chain()
        self.assertTrue(chain.valid)
        self.assertGreaterEqual(chain.total_entries, 4)  # per-ticket vouchers + batch decision

    def test_journal_export_includes_batching_decisions(self) -> None:
        self.scheduler.enqueue(_request("EXP-1X", "1x", T0, T0 + 360), _mixed_candidates())
        self.scheduler.dispatch_ready(flush=True)
        out_file = Path(self._tmp.name) / "export.json"
        receipt = self.coordinator.journal_service.export_chain_atomic(out_file)
        self.assertTrue(receipt.chain_valid)
        exported = json.loads(out_file.read_text("utf-8"))
        statuses = {e["decision_status"] for e in exported["entries"]}
        self.assertIn(DECISION_DISPATCH, statuses)


class TestSeedCatalogEndToEnd(MorningBatchTestBase):
    """Morning batch over the repository seed catalog with floodgate windows active."""

    def test_seed_catalog_batch_matches_solo_and_journals(self) -> None:
        seed = load_json_file(project_root() / "configs" / "rowing_lane_seed.json")
        floodgates = seed.get("floodgate_windows", [])
        reqs = [
            _request("SEED-1X", "1x", T0, T0 + 540),
            _request("SEED-8P", "8+", T0, T0 + 540, tier="regatta_pro"),
            _request("SEED-4X", "4x", T0, T0 + 540),
        ]
        solo_map = {}
        for req in reqs:
            solo = self.coordinator.rank_pipeline(req, raw_floodgates=floodgates, record_journal=False)
            solo_map[req["request_id"]] = [
                {"slot_id": s["slot_id"], "score": s["score"]} for s in solo.get("final_schedule", [])
            ]

        for req in reqs:
            self.scheduler.enqueue(req, raw_floodgates=floodgates)
        report = self.scheduler.dispatch_ready(flush=True)
        self.assertEqual(len(report.outcomes), 3)
        for outcome in report.outcomes:
            solo_sched = solo_map[outcome.request_id]
            batch_sched = [dict(i) for i in outcome.final_schedule]
            self.assertEqual([s["slot_id"] for s in batch_sched], [s["slot_id"] for s in solo_sched])
            for b_item, s_item in zip(batch_sched, solo_sched):
                self.assertAlmostEqual(b_item["score"], s_item["score"], places=12)
        self.assertTrue(self.coordinator.journal_service.verify_chain().valid)


if __name__ == "__main__":
    unittest.main()
