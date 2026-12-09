"""End-to-end integration tests covering coordinator, CLI commands, and HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rowing_lane_rank.cli import main as cli_main
from rowing_lane_rank.lane_coordinator import LaneCoordinator
from rowing_lane_rank.rowing_wal_db import project_root
from rowing_lane_rank.server import build_server


class TestEndToEndRowingLaneRank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e.sqlite3"
        self.coordinator = LaneCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_coordinator_demo_and_degraded_pipelines_succeed(self) -> None:
        demo_out = self.coordinator.run_demo()
        self.assertEqual(demo_out["schedule"]["status"], "SCHEDULED")
        self.assertTrue(demo_out["journal_chain"]["valid"])
        self.assertGreaterEqual(len(demo_out["schedule"]["final_schedule"]), 1)

        degraded_out = self.coordinator.run_degraded_scenarios()
        self.assertEqual(degraded_out["ood_rejection_status"], "REJECTED_OOD")
        self.assertLess(degraded_out["extreme_logits_max_decimal_diff"], 1e-6)
        self.assertLess(degraded_out["batch_invariance_max_diff"], 1e-6)
        self.assertTrue(degraded_out["journal_chain_valid"])

    def test_cli_demo_degraded_eval_and_policy_commands(self) -> None:
        self.assertEqual(cli_main(["--db", str(self.db_path), "demo"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "degraded"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "eval"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "policy", "state"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "morning-batch"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "bench", "--tickets", "6"]), 0)

        new_policy_file = Path(self._tmp.name) / "next_policy.json"
        policy_data = json.loads((project_root() / "configs" / "regatta_rank_policy.json").read_text("utf-8"))
        policy_data["temperature"] = 1.45
        new_policy_file.write_text(json.dumps(policy_data), encoding="utf-8")

        self.assertEqual(
            cli_main(
                [
                    "--db",
                    str(self.db_path),
                    "policy",
                    "publish",
                    "--input",
                    str(new_policy_file),
                    "--expected-version",
                    "1",
                ]
            ),
            0,
        )
        self.assertEqual(
            cli_main(
                [
                    "--db",
                    str(self.db_path),
                    "policy",
                    "rollback",
                    "--target-version",
                    "1",
                    "--expected-version",
                    "2",
                ]
            ),
            0,
        )

    def _http_call(self, base_url: str, method: str, path: str, body: dict | str | None = None) -> tuple[int, dict]:
        data = None
        headers = {}
        if body is not None:
            raw = body if isinstance(body, str) else json.dumps(body)
            data = raw.encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_server_routes_happy_paths_and_error_responses(self) -> None:
        server = build_server(host="127.0.0.1", port=0, coordinator=self.coordinator)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, health = self._http_call(base_url, "GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status, routes = self._http_call(base_url, "GET", "/routes")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            status, rank_res = self._http_call(
                base_url,
                "POST",
                "/api/lane/rank",
                {
                    "request_id": "HTTP-COX-1",
                    "shell_type": "1x",
                    "start_time": "2026-12-06T06:00:00Z",
                    "end_time": "2026-12-06T15:00:00Z",
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(rank_res["status"], "SCHEDULED")

            status, div_res = self._http_call(
                base_url,
                "POST",
                "/api/lane/diversify",
                {
                    "candidates": [
                        {"slot_id": "D1", "shell_type": "8+", "score": 0.95},
                        {"slot_id": "D2", "shell_type": "8+", "score": 0.90},
                        {"slot_id": "D3", "shell_type": "1x", "score": 0.85},
                    ],
                    "window_size": 3,
                    "total_available_lanes": 6,
                    "shell_quota_weights": {"1x": 0.5, "8+": 0.5},
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(div_res["consecutive_heavy_pairs"], 0)

            status, fg_res = self._http_call(
                base_url,
                "POST",
                "/api/lane/flood-filter",
                {
                    "request_id": "HTTP-FG-1",
                    "floodgate_windows": [
                        {"window_id": "FG-1", "start_time": "2026-12-06T09:00:00Z", "end_time": "2026-12-06T10:00:00Z"}
                    ],
                    "candidates": [
                        {
                            "slot_id": "S-SAFE",
                            "shell_type": "1x",
                            "base_score": 0.8,
                            "start_epoch_min": 29894760,
                            "end_epoch_min": 29894820,
                        }
                    ],
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(len(fg_res["reranked_slots"]), 1)

            status, p_state = self._http_call(base_url, "GET", "/api/policy/state")
            self.assertEqual(status, 200)
            new_payload = dict(p_state["active_payload"])
            new_payload["temperature"] = 1.8

            status, pub_res = self._http_call(
                base_url,
                "POST",
                "/api/policy/publish",
                {"payload": new_payload, "expected_version": 1, "actor": "http_test"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(pub_res["active_version"], 2)

            # Stale expected_version returns 409 JSON
            status, stale_err = self._http_call(
                base_url,
                "POST",
                "/api/policy/publish",
                {"payload": new_payload, "expected_version": 1},
            )
            self.assertEqual(status, 409)
            self.assertEqual(stale_err["code"], "STALE_POLICY_VERSION")

            status, rb_res = self._http_call(
                base_url,
                "POST",
                "/api/policy/rollback",
                {"target_version": 1, "expected_version": 2},
            )
            self.assertEqual(status, 200)
            self.assertEqual(rb_res["active_version"], 3)

            status, eval_res = self._http_call(
                base_url,
                "POST",
                "/api/eval/ranking",
                {
                    "k": 2,
                    "cases": [
                        {
                            "query_id": "Q1",
                            "ranked_slot_ids": ["L1", "L2"],
                            "ranked_shell_types": ["1x", "2x"],
                            "relevance_labels": {"L1": 2.0},
                        }
                    ],
                },
            )
            self.assertEqual(status, 200)
            self.assertAlmostEqual(eval_res["mean_ndcg_at_k"], 1.0, places=6)

            status, j_res = self._http_call(base_url, "GET", "/api/journal/chain")
            self.assertEqual(status, 200)
            self.assertTrue(j_res["valid"])

            # Malformed JSON -> HTTP 400 JSON
            status, bad_json = self._http_call(base_url, "POST", "/api/lane/rank", "{invalid json")
            self.assertEqual(status, 400)
            self.assertEqual(bad_json["code"], "INVALID_JSON")

            # Unknown route -> HTTP 400 JSON
            status, bad_route = self._http_call(base_url, "GET", "/api/unknown")
            self.assertEqual(status, 400)
            self.assertEqual(bad_route["code"], "UNKNOWN_ROUTE")
        finally:
            server.shutdown()
            server.server_close()

    def test_http_bad_payload_returns_400_json(self) -> None:
        server = build_server(host="127.0.0.1", port=0, coordinator=self.coordinator)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, err = self._http_call(
                base_url,
                "POST",
                "/api/lane/rank",
                {"request_id": "BAD-SHELL", "shell_type": "submarine", "start_time": "bad"},
            )
            self.assertEqual(status, 400)
            self.assertIn("error", err)

            status, err2 = self._http_call(base_url, "POST", "/api/eval/ranking", {"cases": [], "k": 0})
            self.assertEqual(status, 400)
            self.assertIn("error", err2)
        finally:
            server.shutdown()
            server.server_close()

    def test_journal_atomic_export_integration(self) -> None:
        self.coordinator.rank_pipeline(
            {
                "request_id": "EXP-COX-1",
                "shell_type": "2x",
                "start_time": "2026-12-06T06:00:00Z",
                "end_time": "2026-12-06T12:00:00Z",
            }
        )
        out_file = Path(self._tmp.name) / "journal_export.json"
        receipt = self.coordinator.journal_service.export_chain_atomic(out_file)
        self.assertTrue(receipt.chain_valid)
        self.assertTrue(out_file.is_file())

    def test_http_morning_batch_routes_and_rotation_rerank(self) -> None:
        server = build_server(host="127.0.0.1", port=0, coordinator=self.coordinator)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, mb_res = self._http_call(
                base_url,
                "POST",
                "/api/lane/morning-batch",
                {
                    "requests": [
                        {
                            "application": {
                                "request_id": "HTTP-MB-1X",
                                "shell_type": "1x",
                                "start_time": "2026-12-06T06:00:00Z",
                                "end_time": "2026-12-06T07:00:00Z",
                            }
                        },
                        {
                            "application": {
                                "request_id": "HTTP-MB-8P",
                                "shell_type": "8+",
                                "start_time": "2026-12-06T06:00:00Z",
                                "end_time": "2026-12-06T14:00:00Z",
                            }
                        },
                    ],
                    "flush": True,
                    "measure_memory": True,
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(len(mb_res["outcomes"]), 2)
            self.assertGreater(mb_res["memory"]["batch_peak_bytes"], 0)
            self.assertEqual(mb_res["decisions"][0]["action"], "BATCH_DISPATCHED")
            ticket_id = mb_res["outcomes"][0]["ticket_id"]

            # Batch invariance over HTTP: the 1x outcome matches a solo /api/lane/rank call.
            status, solo_res = self._http_call(
                base_url,
                "POST",
                "/api/lane/rank",
                {
                    "request_id": "HTTP-MB-1X",
                    "shell_type": "1x",
                    "start_time": "2026-12-06T06:00:00Z",
                    "end_time": "2026-12-06T07:00:00Z",
                },
            )
            self.assertEqual(status, 200)
            solo_slots = [s["slot_id"] for s in solo_res["final_schedule"]]
            batch_slots = [s["slot_id"] for s in mb_res["outcomes"][0]["final_schedule"]]
            self.assertEqual(batch_slots, solo_slots)

            status, decisions = self._http_call(base_url, "GET", "/api/lane/morning-batch/decisions")
            self.assertEqual(status, 200)
            self.assertTrue(decisions["chain_valid"])
            self.assertGreaterEqual(len(decisions["decisions"]), 1)

            # Policy rotation re-ranks the still-pending ticket under the effective policy.
            status, p_state = self._http_call(base_url, "GET", "/api/policy/state")
            new_payload = dict(p_state["active_payload"])
            new_payload["calm_penalty_amplitude"] = 0.9
            status, pub_res = self._http_call(
                base_url,
                "POST",
                "/api/policy/publish",
                {"payload": new_payload, "expected_version": p_state["active_version"]},
            )
            self.assertEqual(status, 200)
            self.assertIn("morning_batch_scheduler", pub_res["invalidated_modules"])

            status, ack_res = self._http_call(
                base_url, "POST", "/api/lane/morning-batch/ack", {"ticket_id": ticket_id}
            )
            self.assertEqual(status, 200)
            self.assertEqual(ack_res["acknowledged"]["rerank_count"], 1)
            self.assertEqual(ack_res["acknowledged"]["config_hash"], pub_res["new_config_hash"])

            # Double acknowledge is a structured 400.
            status, ack_err = self._http_call(
                base_url, "POST", "/api/lane/morning-batch/ack", {"ticket_id": ticket_id}
            )
            self.assertEqual(status, 400)
            self.assertEqual(ack_err["code"], "UNKNOWN_TICKET")

            # Malformed batch body -> HTTP 400 JSON
            status, bad_batch = self._http_call(base_url, "POST", "/api/lane/morning-batch", {"requests": []})
            self.assertEqual(status, 400)
            self.assertEqual(bad_batch["code"], "INVALID_BATCH_REQUESTS")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
