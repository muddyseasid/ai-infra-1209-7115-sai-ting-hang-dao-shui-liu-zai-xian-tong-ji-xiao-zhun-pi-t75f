"""Command-line interface for rowing_lane_rank."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from rowing_lane_rank.lane_coordinator import LaneCoordinator
from rowing_lane_rank.rowing_wal_db import load_json_file, project_root


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, degraded, rank, policy, and eval commands."""
    parser = argparse.ArgumentParser(
        prog="python3 -m rowing_lane_rank.cli",
        description="Urban rowing base lane ranking, shell diversification, and floodgate control CLI",
    )
    parser.add_argument("--db", help="Path to SQLite WAL database")
    parser.add_argument("--policy", help="Path to policy JSON config")
    parser.add_argument("--seed", help="Path to lane & floodgate seed JSON config")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("demo", help="Run standard end-to-end rowing lane ranking demonstration")
    subparsers.add_parser("degraded", help="Run dirty-data, OOD, floodgate boundary, and batch invariance checks")

    rank_parser = subparsers.add_parser("rank", help="Rank lane candidates for a coxswain application JSON")
    rank_parser.add_argument("--input", help="Path to JSON containing application and optional candidates/floodgates")
    rank_parser.add_argument("--shell", default="1x", help="Shell type when no --input file is passed")
    rank_parser.add_argument("--request-id", default="CLI-COX-001", help="Request ID for inline ranking")

    policy_parser = subparsers.add_parser("policy", help="Inspect, publish, or roll back policy versions")
    policy_sub = policy_parser.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("state", help="Show active policy version, config_hash, and history")

    pub_parser = policy_sub.add_parser("publish", help="Publish a new policy version with optimistic lock")
    pub_parser.add_argument("--input", required=True, help="JSON file containing new policy payload")
    pub_parser.add_argument("--expected-version", type=int, required=True, help="Expected active version")
    pub_parser.add_argument("--actor", default="cli_operator", help="Operator name")
    pub_parser.add_argument("--reason", default="cli publish", help="Change reason")

    rb_parser = policy_sub.add_parser("rollback", help="Roll back to an earlier policy version")
    rb_parser.add_argument("--target-version", type=int, required=True, help="Target historical version")
    rb_parser.add_argument("--expected-version", type=int, required=True, help="Expected active version")
    rb_parser.add_argument("--actor", default="cli_operator", help="Operator name")
    rb_parser.add_argument("--reason", default="cli rollback", help="Rollback reason")

    eval_parser = subparsers.add_parser("eval", help="Run offline NDCG@k, MRR, and Shannon diversity evaluation")
    eval_parser.add_argument(
        "--input",
        default=str(project_root() / "sample_data" / "lane_eval_cases.json"),
        help="Path to evaluation cases JSON file",
    )
    eval_parser.add_argument("--k", type=int, default=None, help="Cutoff k for NDCG@k")

    mb_parser = subparsers.add_parser(
        "morning-batch",
        help="Run morning-training mixed-batch scheduling with solo invariance reconciliation",
    )
    mb_parser.add_argument("--requests", help="JSON file with a list of {application, candidates?, floodgate_windows?}")
    mb_parser.add_argument("--measure-memory", action="store_true", help="Trace mixed-batch peak memory during dispatch")

    bench_parser = subparsers.add_parser(
        "bench",
        help="Benchmark solo vs mixed-batch peak memory and tail wait under clustered bookings",
    )
    bench_parser.add_argument("--tickets", type=int, default=24, help="Number of mixed long/short bookings")

    return parser


def _morning_batch_demo_requests() -> list[dict[str, Any]]:
    """Built-in clustered morning-training bookings mixing 1x shorts and heavy 8+ longs."""
    return [
        {"request_id": "MB-1X-SHORT-01", "cox_name": "Chen Lu", "shell_type": "1x",
         "tolerance_tier": "standard", "start_time": "2026-12-06T06:00:00Z", "end_time": "2026-12-06T07:00:00Z"},
        {"request_id": "MB-8P-LONG-01", "cox_name": "Varsity Eight", "shell_type": "8+",
         "tolerance_tier": "regatta_pro", "start_time": "2026-12-06T06:00:00Z", "end_time": "2026-12-06T14:00:00Z"},
        {"request_id": "MB-1X-SHORT-02", "cox_name": "Su Yan", "shell_type": "1x",
         "tolerance_tier": "standard", "start_time": "2026-12-06T06:00:00Z", "end_time": "2026-12-06T07:00:00Z"},
        {"request_id": "MB-2X-MID-01", "cox_name": "Duo Team", "shell_type": "2x",
         "tolerance_tier": "standard", "start_time": "2026-12-06T06:00:00Z", "end_time": "2026-12-06T09:00:00Z"},
        {"request_id": "MB-4X-LONG-01", "cox_name": "Quad Crew", "shell_type": "4x",
         "tolerance_tier": "regatta_pro", "start_time": "2026-12-06T06:00:00Z", "end_time": "2026-12-06T15:00:00Z"},
        {"request_id": "MB-1X-SHORT-03", "cox_name": "Han Bo", "shell_type": "1x",
         "tolerance_tier": "calm_only", "start_time": "2026-12-06T07:30:00Z", "end_time": "2026-12-06T08:30:00Z"},
    ]


def _reconcile_vs_solo(
    coordinator: LaneCoordinator,
    raw_requests: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-run every batch ticket solo and reconcile scores and rankings."""
    max_diff = 0.0
    rank_order_match = True
    for req, outcome in zip(raw_requests, outcomes):
        solo = coordinator.rank_pipeline(req, record_journal=False)
        solo_sched = [(s["slot_id"], float(s["score"])) for s in solo.get("final_schedule", [])]
        batch_sched = [(s["slot_id"], float(s["score"])) for s in outcome.get("final_schedule", [])]
        if [sid for sid, _ in solo_sched] != [sid for sid, _ in batch_sched]:
            rank_order_match = False
        for (_, solo_score), (_, batch_score) in zip(solo_sched, batch_sched):
            max_diff = max(max_diff, abs(solo_score - batch_score))
    return {"max_score_diff_vs_solo": max_diff, "rank_order_match": rank_order_match}


def _bench_requests(coordinator: LaneCoordinator, count: int) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Generate clustered short (cheap) and long (expensive) bookings from seed slot templates."""
    seed_slots = coordinator.seed_catalog.get("lane_slots", [])
    requests: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for idx in range(count):
        is_long = idx % 3 == 2
        cand_count = 24 if is_long else 3
        cands = [
            dict(seed_slots[j % len(seed_slots)], slot_id=f"BENCH-{idx:03d}-{j:02d}")
            for j in range(cand_count)
        ]
        req = {
            "request_id": f"BENCH-{idx:03d}",
            "cox_name": "Bench Crew",
            "shell_type": "8+" if is_long else "1x",
            "tolerance_tier": "standard",
            "start_time": "2026-12-06T06:00:00Z",
            "end_time": "2026-12-06T14:00:00Z" if is_long else "2026-12-06T07:00:00Z",
        }
        requests.append((req, cands))
    return requests


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI command and return exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    coordinator = LaneCoordinator(db_path=args.db, policy_path=args.policy, seed_path=args.seed)

    try:
        if args.command == "demo":
            _print_json(coordinator.run_demo())
            return 0

        if args.command == "degraded":
            _print_json(coordinator.run_degraded_scenarios())
            return 0

        if args.command == "rank":
            if args.input:
                doc = load_json_file(Path(args.input))
                req = doc.get("application", doc)
                cands = doc.get("candidates")
                fgs = doc.get("floodgate_windows")
            else:
                req = {
                    "request_id": args.request_id,
                    "cox_name": "CLI Coxswain",
                    "shell_type": args.shell,
                    "tolerance_tier": "standard",
                    "start_time": "2026-12-06T06:00:00Z",
                    "end_time": "2026-12-06T15:00:00Z",
                }
                cands = None
                fgs = None
            _print_json(coordinator.rank_pipeline(req, raw_candidates=cands, raw_floodgates=fgs))
            return 0

        if args.command == "policy":
            if args.policy_action == "state":
                _print_json(coordinator.vault_service.get_state().to_dict())
                return 0
            if args.policy_action == "publish":
                payload = load_json_file(Path(args.input))
                receipt = coordinator.vault_service.publish_policy(
                    new_payload=payload,
                    expected_version=args.expected_version,
                    actor=args.actor,
                    reason=args.reason,
                )
                _print_json(receipt.to_dict())
                return 0
            if args.policy_action == "rollback":
                receipt = coordinator.vault_service.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                    actor=args.actor,
                    reason=args.reason,
                )
                _print_json(receipt.to_dict())
                return 0

        if args.command == "morning-batch":
            if args.requests:
                doc = load_json_file(Path(args.requests))
                entries = doc.get("requests", [])
                raw_requests = [entry.get("application", entry) for entry in entries]
            else:
                raw_requests = _morning_batch_demo_requests()
                entries = [{"application": req} for req in raw_requests]
            for entry, app in zip(entries, raw_requests):
                coordinator.morning_batch_service.enqueue(
                    raw_request=app,
                    raw_candidates=entry.get("candidates"),
                    raw_floodgates=entry.get("floodgate_windows"),
                )
            report = coordinator.morning_batch_service.dispatch_ready(
                flush=True,
                measure_memory=bool(args.measure_memory),
            )
            outcomes = [o.to_dict() for o in report.outcomes]
            reconciliation = _reconcile_vs_solo(coordinator, raw_requests, outcomes)
            _print_json(
                {
                    "mode": "morning-batch",
                    "decisions": [d.to_dict() for d in report.decisions],
                    "outcomes": outcomes,
                    "invariance_vs_solo": reconciliation,
                    "memory": report.memory,
                    "queue": coordinator.morning_batch_service.queue_snapshot(),
                    "replay": coordinator.morning_batch_service.replay_decisions(),
                    "journal_chain_valid": coordinator.journal_service.verify_chain().valid,
                }
            )
            return 0

        if args.command == "bench":
            requests = _bench_requests(coordinator, max(1, int(args.tickets)))
            # Warm up caches so measurements reflect steady-state allocations.
            for req, cands in requests:
                coordinator.rank_pipeline(req, raw_candidates=cands, record_journal=False)

            # Like-for-like solo baseline: serial per-crew scheduling that also
            # retains the compact schedule of every crew (as any deployment must).
            tracemalloc.start()
            tracemalloc.reset_peak()
            solo_start = time.perf_counter()
            solo_kept: list[dict[str, Any]] = []
            try:
                for req, cands in requests:
                    summary = coordinator.rank_pipeline(req, raw_candidates=cands, record_journal=False)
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
            solo_ms = (time.perf_counter() - solo_start) * 1000.0
            solo_peak = int(solo_peak)
            del solo_kept

            batch_start = time.perf_counter()
            for req, cands in requests:
                coordinator.morning_batch_service.enqueue(req, cands)
            report = coordinator.morning_batch_service.dispatch_ready(flush=True, measure_memory=True)
            batch_ms = (time.perf_counter() - batch_start) * 1000.0
            batch_peak = int((report.memory or {}).get("batch_peak_bytes", 0))

            guard_ratio = float(
                coordinator.vault_service.get_state().active_payload.get("batch_memory_guard_ratio", 2.0)
            )
            memory_ratio = (batch_peak / solo_peak) if solo_peak else 0.0
            tail_wait_ms = max((o.wait_ms for o in report.outcomes), default=0.0)
            _print_json(
                {
                    "mode": "bench",
                    "tickets": len(requests),
                    "solo": {
                        "peak_bytes": solo_peak,
                        "total_ms": solo_ms,
                    },
                    "batch": {
                        "peak_bytes": batch_peak,
                        "total_ms": batch_ms,
                        "tail_wait_ms": tail_wait_ms,
                        "decisions": [d.to_dict() for d in report.decisions],
                    },
                    "memory_ratio": memory_ratio,
                    "memory_guard_ratio": guard_ratio,
                    "memory_guard_pass": memory_ratio <= guard_ratio,
                }
            )
            return 0

        if args.command == "eval":
            eval_doc = load_json_file(Path(args.input))
            k = args.k if args.k is not None else int(eval_doc.get("k", 3))
            report = coordinator.eval_service.evaluate_suite(eval_doc.get("cases", []), k=k)
            _print_json(report.to_dict())
            return 0
    except Exception as exc:
        _print_json({"error": str(exc), "error_type": type(exc).__name__})
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
