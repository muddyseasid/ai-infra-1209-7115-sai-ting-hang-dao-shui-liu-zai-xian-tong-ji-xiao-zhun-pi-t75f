"""Command-line interface for rowing_lane_rank."""

from __future__ import annotations

import argparse
import json
import sys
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

    return parser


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
