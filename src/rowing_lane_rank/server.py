"""Standard-library ThreadingHTTPServer exposing rowing_lane_rank JSON API routes."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from typing import Any
from urllib.parse import urlparse

from rowing_lane_rank.cox_pref_prep import CoxApplicationError
from rowing_lane_rank.floodgate_rerank import (
    BatchRerankItem,
    FloodgateRerankError,
    RerankCandidate,
    parse_floodgate_windows,
)
from rowing_lane_rank.lane_coordinator import LaneCoordinator
from rowing_lane_rank.lane_match_ranker import RankerInputError
from rowing_lane_rank.lane_ranking_eval import EvalError
from rowing_lane_rank.morning_batch_scheduler import MorningBatchError
from rowing_lane_rank.regatta_lane_vault import PolicyValidationError, StalePolicyVersionError
from rowing_lane_rank.rowing_rank_journal import JournalError
from rowing_lane_rank.rowing_wal_db import StorageValidationError
from rowing_lane_rank.scull_welford_norm import HydroFeatureError
from rowing_lane_rank.shell_type_div_mix import DiversityCandidate, DiversityError

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service readiness and active policy hash"},
    {"method": "GET", "path": "/routes", "description": "Available HTTP JSON endpoints"},
    {"method": "POST", "path": "/api/lane/rank", "description": "End-to-end lane slot ranking and scheduling"},
    {"method": "POST", "path": "/api/lane/diversify", "description": "Sliding-window shell mixing and quota conservation"},
    {"method": "POST", "path": "/api/lane/flood-filter", "description": "Half-open floodgate filtering and calm decay rerank"},
    {"method": "POST", "path": "/api/lane/morning-batch", "description": "Morning-training mixed-batch enqueue and adjudicated dispatch"},
    {"method": "GET", "path": "/api/lane/morning-batch/decisions", "description": "Replay journaled batching timing decisions"},
    {"method": "POST", "path": "/api/lane/morning-batch/ack", "description": "Acknowledge dispatch of a pending scheduled ticket"},
    {"method": "GET", "path": "/api/policy/state", "description": "Active policy version, config_hash, and history"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Optimistic-locked policy publish and cache broadcast"},
    {"method": "POST", "path": "/api/policy/rollback", "description": "Optimistic-locked policy rollback and cache broadcast"},
    {"method": "POST", "path": "/api/eval/ranking", "description": "Offline NDCG@k, MRR, and shell Shannon diversity"},
    {"method": "GET", "path": "/api/journal/chain", "description": "Verify and inspect SHA-256 dispatch journal chain"},
]


class BadRequestError(ValueError):
    """Raised on malformed JSON bodies or invalid HTTP request parameters."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _parse_candidate_for_rerank(raw: dict[str, Any]) -> RerankCandidate:
    if not isinstance(raw, dict):
        raise BadRequestError("INVALID_CANDIDATE", "Each candidate must be an object")
    slot_id = str(raw.get("slot_id") or "").strip()
    if not slot_id:
        raise BadRequestError("MISSING_SLOT_ID", "Candidate slot_id is required")
    return RerankCandidate(
        slot_id=slot_id,
        lane_code=str(raw.get("lane_code") or slot_id),
        shell_type=str(raw.get("shell_type") or "1x"),
        base_score=float(raw["base_score"]),
        start_epoch_min=int(raw["start_epoch_min"]),
        end_epoch_min=int(raw["end_epoch_min"]),
        is_valid=bool(raw.get("is_valid", True)),
    )


def create_handler_class(coordinator: LaneCoordinator) -> type[BaseHTTPRequestHandler]:
    """Bind a ThreadingHTTPRequestHandler subclass to a LaneCoordinator instance."""

    class RowingLaneHttpHandler(BaseHTTPRequestHandler):
        server_version = "RowingLaneRank/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_object(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise BadRequestError("MISSING_CONTENT_LENGTH", "Content-Length header is required")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("INVALID_CONTENT_LENGTH", "Content-Length must be an integer") from exc
            if length <= 0:
                raise BadRequestError("EMPTY_BODY", "Request JSON body must be non-empty")
            raw_bytes = self.rfile.read(length)
            try:
                decoded = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequestError("INVALID_JSON", f"Malformed JSON payload: {exc}") from exc
            if not isinstance(decoded, dict):
                raise BadRequestError("JSON_OBJECT_REQUIRED", "Request body must be a JSON object")
            return decoded

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/healthz":
                    state = coordinator.vault_service.get_state()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "service": "rowing_lane_rank",
                            "active_version": state.active_version,
                            "config_hash": state.config_hash,
                            "wal_mode": state.wal_mode,
                        },
                    )
                    return

                if path == "/routes":
                    self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
                    return

                if path == "/api/policy/state":
                    state = coordinator.vault_service.get_state()
                    self._send_json(HTTPStatus.OK, state.to_dict())
                    return

                if path == "/api/journal/chain":
                    cfg_hash = coordinator.vault_service.get_state().config_hash
                    report = coordinator.journal_service.verify_chain(config_hash=cfg_hash)
                    self._send_json(HTTPStatus.OK, report.to_dict(include_entries=True))
                    return

                if path == "/api/lane/morning-batch/decisions":
                    chain = coordinator.journal_service.verify_chain()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "chain_valid": chain.valid,
                            "decisions": coordinator.morning_batch_service.replay_decisions(),
                            "queue": coordinator.morning_batch_service.queue_snapshot(),
                        },
                    )
                    return

                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Unknown GET route: {path}", "code": "UNKNOWN_ROUTE"},
                )
            except Exception as exc:
                self._handle_exception(exc)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_object()

                if path == "/api/lane/rank":
                    req = body.get("application", body)
                    if not isinstance(req, dict):
                        raise BadRequestError("INVALID_APPLICATION", "application must be a JSON object")
                    cands = body.get("candidates")
                    if cands is not None and not isinstance(cands, list):
                        raise BadRequestError("INVALID_CANDIDATES", "candidates must be a JSON array")
                    fgs = body.get("floodgate_windows")
                    if fgs is not None and not isinstance(fgs, list):
                        raise BadRequestError("INVALID_FLOODGATE_WINDOWS", "floodgate_windows must be a JSON array")
                    record_journal = bool(body.get("record_journal", True))
                    result = coordinator.rank_pipeline(
                        raw_request=req,
                        raw_candidates=cands,
                        raw_floodgates=fgs,
                        record_journal=record_journal,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/lane/diversify":
                    raw_cands = body.get("candidates")
                    if not isinstance(raw_cands, list):
                        raise BadRequestError("INVALID_CANDIDATES", "candidates list is required")
                    div_cands: list[DiversityCandidate] = []
                    for item in raw_cands:
                        if not isinstance(item, dict) or not item.get("slot_id"):
                            raise BadRequestError("INVALID_CANDIDATE", "Each candidate requires slot_id")
                        div_cands.append(
                            DiversityCandidate(
                                slot_id=str(item["slot_id"]),
                                lane_code=str(item.get("lane_code") or item["slot_id"]),
                                shell_type=str(item["shell_type"]),
                                score=float(item["score"]),
                                start_epoch_min=int(item.get("start_epoch_min", 0)),
                                end_epoch_min=int(item.get("end_epoch_min", 60)),
                            )
                        )
                    policy = coordinator.vault_service.get_state().active_payload
                    res = coordinator.diversity_service.diversify(
                        candidates=div_cands,
                        window_size=int(body.get("window_size", policy.get("diversity_window_size", 3))),
                        shell_window_caps=body.get("shell_window_caps", policy.get("shell_window_caps")),
                        total_available_lanes=body.get("total_available_lanes"),
                        shell_weights=body.get("shell_quota_weights"),
                    )
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return

                if path == "/api/lane/flood-filter":
                    raw_windows = body.get("floodgate_windows")
                    if not isinstance(raw_windows, list):
                        raise BadRequestError("INVALID_FLOODGATE_WINDOWS", "floodgate_windows list is required")
                    windows, quarantined = parse_floodgate_windows(raw_windows)
                    policy_state = coordinator.vault_service.get_state()
                    policy = policy_state.active_payload
                    cfg_hash = policy_state.config_hash
                    buf = int(body.get("calm_buffer_minutes", policy.get("calm_buffer_minutes", 30)))
                    tau = float(body.get("calm_decay_tau_minutes", policy.get("calm_decay_tau_minutes", 45.0)))
                    amp = float(body.get("calm_penalty_amplitude", policy.get("calm_penalty_amplitude", 0.35)))

                    if "batch" in body:
                        raw_batch = body["batch"]
                        if not isinstance(raw_batch, list):
                            raise BadRequestError("INVALID_BATCH", "batch must be a list of request objects")
                        items = []
                        for row in raw_batch:
                            if not isinstance(row, dict) or not row.get("request_id"):
                                raise BadRequestError("INVALID_BATCH_ITEM", "Each batch item requires request_id")
                            raw_cands = row.get("candidates")
                            if not isinstance(raw_cands, list):
                                raise BadRequestError("INVALID_CANDIDATES", "Each batch item requires candidates list")
                            items.append(
                                BatchRerankItem(
                                    request_id=str(row["request_id"]),
                                    candidates=tuple(_parse_candidate_for_rerank(c) for c in raw_cands),
                                )
                            )
                        batch_res = coordinator.floodgate_service.rerank_batch(
                            batch_items=items,
                            windows=windows,
                            config_hash=cfg_hash,
                            calm_buffer_minutes=buf,
                            calm_decay_tau_minutes=tau,
                            calm_penalty_amplitude=amp,
                            quarantined_windows=quarantined,
                        )
                        self._send_json(HTTPStatus.OK, {"results": [r.to_dict() for r in batch_res]})
                        return

                    req_id = str(body.get("request_id") or "").strip()
                    if not req_id:
                        raise BadRequestError("MISSING_REQUEST_ID", "request_id is required")
                    raw_cands = body.get("candidates")
                    if not isinstance(raw_cands, list):
                        raise BadRequestError("INVALID_CANDIDATES", "candidates list is required")
                    parsed_cands = [_parse_candidate_for_rerank(c) for c in raw_cands]
                    single_res = coordinator.floodgate_service.rerank_single(
                        request_id=req_id,
                        candidates=parsed_cands,
                        windows=windows,
                        config_hash=cfg_hash,
                        calm_buffer_minutes=buf,
                        calm_decay_tau_minutes=tau,
                        calm_penalty_amplitude=amp,
                        quarantined_windows=quarantined,
                    )
                    self._send_json(HTTPStatus.OK, single_res.to_dict())
                    return

                if path == "/api/lane/morning-batch":
                    raw_requests = body.get("requests")
                    if not isinstance(raw_requests, list) or not raw_requests:
                        raise BadRequestError("INVALID_BATCH_REQUESTS", "requests must be a non-empty JSON array")
                    for row in raw_requests:
                        if not isinstance(row, dict):
                            raise BadRequestError("INVALID_BATCH_REQUESTS", "Each request entry must be an object")
                        app = row.get("application", row)
                        if not isinstance(app, dict):
                            raise BadRequestError("INVALID_APPLICATION", "Each application must be a JSON object")
                        coordinator.morning_batch_service.enqueue(
                            raw_request=app,
                            raw_candidates=row.get("candidates"),
                            raw_floodgates=row.get("floodgate_windows"),
                        )
                    report = coordinator.morning_batch_service.dispatch_ready(
                        flush=bool(body.get("flush", True)),
                        measure_memory=bool(body.get("measure_memory", False)),
                    )
                    self._send_json(HTTPStatus.OK, report.to_dict())
                    return

                if path == "/api/lane/morning-batch/ack":
                    ticket_id = str(body.get("ticket_id") or "").strip()
                    if not ticket_id:
                        raise BadRequestError("MISSING_TICKET_ID", "ticket_id is required")
                    outcome = coordinator.morning_batch_service.acknowledge(ticket_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "acknowledged": outcome.to_dict(),
                            "queue": coordinator.morning_batch_service.queue_snapshot(),
                        },
                    )
                    return

                if path == "/api/policy/publish":
                    if "payload" not in body or "expected_version" not in body:
                        raise BadRequestError("MISSING_POLICY_FIELDS", "payload and expected_version are required")
                    receipt = coordinator.vault_service.publish_policy(
                        new_payload=body["payload"],
                        expected_version=body["expected_version"],
                        actor=str(body.get("actor") or "http_operator"),
                        reason=str(body.get("reason") or "http publish"),
                    )
                    self._send_json(HTTPStatus.OK, receipt.to_dict())
                    return

                if path == "/api/policy/rollback":
                    if "target_version" not in body or "expected_version" not in body:
                        raise BadRequestError(
                            "MISSING_ROLLBACK_FIELDS",
                            "target_version and expected_version are required",
                        )
                    receipt = coordinator.vault_service.rollback_policy(
                        target_version=body["target_version"],
                        expected_version=body["expected_version"],
                        actor=str(body.get("actor") or "http_operator"),
                        reason=str(body.get("reason") or "http rollback"),
                    )
                    self._send_json(HTTPStatus.OK, receipt.to_dict())
                    return

                if path == "/api/eval/ranking":
                    if "cases" not in body:
                        raise BadRequestError("MISSING_EVAL_CASES", "cases field is required")
                    k = body.get("k", 3)
                    report = coordinator.eval_service.evaluate_suite(body["cases"], k=k)
                    self._send_json(HTTPStatus.OK, report.to_dict())
                    return

                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Unknown POST route: {path}", "code": "UNKNOWN_ROUTE"},
                )
            except Exception as exc:
                self._handle_exception(exc)

        def _handle_exception(self, exc: Exception) -> None:
            if isinstance(exc, StalePolicyVersionError):
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": str(exc), "code": "STALE_POLICY_VERSION"},
                )
                return
            if isinstance(
                exc,
                (
                    BadRequestError,
                    CoxApplicationError,
                    HydroFeatureError,
                    RankerInputError,
                    DiversityError,
                    FloodgateRerankError,
                    PolicyValidationError,
                    EvalError,
                    JournalError,
                    StorageValidationError,
                    MorningBatchError,
                    KeyError,
                    TypeError,
                    ValueError,
                ),
            ):
                code = getattr(exc, "code", type(exc).__name__.upper())
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "code": code},
                )
                return
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": str(exc), "code": "INTERNAL_ERROR"},
            )

    return RowingLaneHttpHandler


def build_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: LaneCoordinator | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    coord = coordinator or LaneCoordinator()
    handler_cls = create_handler_class(coord)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    """Start the HTTP server blocking until interrupted."""
    parser = argparse.ArgumentParser(description="Rowing Lane Rank HTTP JSON Server")
    parser.add_argument("--host", default=os.environ.get("ROWING_LANE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ROWING_LANE_PORT", "8000")))
    parser.add_argument("--db", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--seed", default=None)
    args = parser.parse_args(argv)

    coord = LaneCoordinator(db_path=args.db, policy_path=args.policy, seed_path=args.seed)
    server = build_server(host=args.host, port=args.port, coordinator=coord)
    print(f"rowing_lane_rank HTTP server listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
