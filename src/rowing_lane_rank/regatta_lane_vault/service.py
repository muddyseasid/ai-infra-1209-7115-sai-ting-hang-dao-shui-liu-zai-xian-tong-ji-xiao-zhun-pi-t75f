"""SQLite WAL optimistic-lock policy vault with three-module cache invalidation."""

from __future__ import annotations

import json
import math
from typing import Any, Callable

from rowing_lane_rank.floodgate_rerank.service import FloodgateRerankService
from rowing_lane_rank.lane_match_ranker.service import LaneMatchRankerService
from rowing_lane_rank.rowing_rank_journal.service import RowingRankJournalService
from rowing_lane_rank.rowing_wal_db import (
    RowingWalDatabase,
    canonical_json,
    compute_config_hash,
    utc_now_iso,
)

from .contracts import (
    PolicyPublishReceipt,
    PolicyStateSnapshot,
    PolicyValidationError,
    PolicyVersionRecord,
    StalePolicyVersionError,
)


class RegattaLaneVaultService:
    """Manages versioned shell quotas & floodgate parameters under WAL optimistic locking."""

    def __init__(
        self,
        db: RowingWalDatabase,
        ranker: LaneMatchRankerService | None = None,
        floodgate: FloodgateRerankService | None = None,
        journal: RowingRankJournalService | None = None,
    ) -> None:
        self.db = db
        self._listeners: dict[str, Callable[[str], int]] = {}
        if ranker is not None:
            self._listeners["lane_match_ranker"] = ranker.invalidate_policy_cache
        if floodgate is not None:
            self._listeners["floodgate_rerank"] = floodgate.invalidate_policy_cache
        if journal is not None:
            self._listeners["rowing_rank_journal"] = journal.invalidate_policy_cache

    def register_invalidation_target(self, module_name: str, callback: Callable[[str], int]) -> None:
        """Register an additional downstream module cache invalidation handler."""
        self._listeners[module_name] = callback

    def validate_policy_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate domain parameters before committing a policy version."""
        if not isinstance(payload, dict):
            raise PolicyValidationError("Policy payload must be a JSON object")

        cleaned = dict(payload)
        temp = float(cleaned.get("temperature", 1.25))
        if not math.isfinite(temp) or temp <= 0.0:
            raise PolicyValidationError(f"temperature must be positive, got {temp!r}")
        cleaned["temperature"] = temp

        eps = float(cleaned.get("welford_eps", 1e-8))
        if not math.isfinite(eps) or eps <= 0.0:
            raise PolicyValidationError(f"welford_eps must be positive, got {eps!r}")
        cleaned["welford_eps"] = eps

        tau = float(cleaned.get("calm_decay_tau_minutes", 45.0))
        if not math.isfinite(tau) or tau <= 0.0:
            raise PolicyValidationError(f"calm_decay_tau_minutes must be positive, got {tau!r}")
        cleaned["calm_decay_tau_minutes"] = tau

        buf = cleaned.get("calm_buffer_minutes", 30)
        if isinstance(buf, bool) or not isinstance(buf, int) or buf < 0:
            raise PolicyValidationError(f"calm_buffer_minutes must be non-negative int, got {buf!r}")

        amp = float(cleaned.get("calm_penalty_amplitude", 0.35))
        if not math.isfinite(amp) or not (0.0 <= amp <= 1.0):
            raise PolicyValidationError(f"calm_penalty_amplitude must be in [0, 1], got {amp!r}")
        cleaned["calm_penalty_amplitude"] = amp

        win_size = cleaned.get("diversity_window_size", 3)
        if isinstance(win_size, bool) or not isinstance(win_size, int) or win_size < 1:
            raise PolicyValidationError(f"diversity_window_size must be >= 1, got {win_size!r}")

        total_lanes = cleaned.get("total_available_lanes", 10)
        if isinstance(total_lanes, bool) or not isinstance(total_lanes, int) or total_lanes < 0:
            raise PolicyValidationError(f"total_available_lanes must be >= 0, got {total_lanes!r}")

        batch_max_size = cleaned.get("batch_max_size", 8)
        if isinstance(batch_max_size, bool) or not isinstance(batch_max_size, int) or batch_max_size < 1:
            raise PolicyValidationError(f"batch_max_size must be a positive integer, got {batch_max_size!r}")

        batch_max_cost = cleaned.get("batch_max_total_cost", 64)
        if isinstance(batch_max_cost, bool) or not isinstance(batch_max_cost, int) or batch_max_cost < 1:
            raise PolicyValidationError(f"batch_max_total_cost must be a positive integer, got {batch_max_cost!r}")

        batch_max_wait = float(cleaned.get("batch_max_wait_ms", 250.0))
        if not math.isfinite(batch_max_wait) or batch_max_wait < 0.0:
            raise PolicyValidationError(f"batch_max_wait_ms must be non-negative, got {batch_max_wait!r}")
        cleaned["batch_max_wait_ms"] = batch_max_wait

        short_wait = float(cleaned.get("short_booking_max_wait_ms", 60.0))
        if not math.isfinite(short_wait) or short_wait < 0.0:
            raise PolicyValidationError(f"short_booking_max_wait_ms must be non-negative, got {short_wait!r}")
        cleaned["short_booking_max_wait_ms"] = short_wait

        short_dur = cleaned.get("short_booking_duration_minutes", 60)
        if isinstance(short_dur, bool) or not isinstance(short_dur, int) or short_dur < 1:
            raise PolicyValidationError(f"short_booking_duration_minutes must be a positive integer, got {short_dur!r}")

        guard_ratio = float(cleaned.get("batch_memory_guard_ratio", 2.0))
        if not math.isfinite(guard_ratio) or guard_ratio < 1.0:
            raise PolicyValidationError(f"batch_memory_guard_ratio must be >= 1.0, got {guard_ratio!r}")
        cleaned["batch_memory_guard_ratio"] = guard_ratio

        weights = cleaned.get("shell_quota_weights") or {}
        if not isinstance(weights, dict) or not weights:
            raise PolicyValidationError("shell_quota_weights must be a non-empty mapping")
        weight_sum = 0.0
        for shell, val in weights.items():
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise PolicyValidationError(f"Invalid quota weight for {shell}: {val!r}")
            weight_sum += fv
        if weight_sum <= 0.0:
            raise PolicyValidationError("shell_quota_weights must have positive total weight")

        cleaned.setdefault("policy_key", "regatta_lane_rank_default")
        cleaned.setdefault("free_energy_threshold", 6.5)
        cleaned.setdefault("max_crosswind_limit_mps", 13.5)
        cleaned.setdefault("max_wave_limit_m", 0.95)
        return cleaned

    def _broadcast_invalidation(self, new_config_hash: str) -> dict[str, int]:
        purged: dict[str, int] = {}
        for mod_name in sorted(self._listeners):
            purged[mod_name] = int(self._listeners[mod_name](new_config_hash))
        return purged

    def bootstrap_if_empty(
        self,
        initial_payload: dict[str, Any],
        actor: str = "system_bootstrap",
        reason: str = "initial seed policy",
    ) -> PolicyStateSnapshot:
        """Insert initial policy version 1 when the SQLite vault has no active head."""
        validated = self.validate_policy_payload(initial_payload)
        payload_copy = dict(validated)
        payload_copy["version"] = 1
        cfg_hash = compute_config_hash(payload_copy)
        now = utc_now_iso()

        with self.db.begin_immediate() as conn:
            existing = conn.execute("SELECT active_version FROM policy_active_head WHERE singleton_id = 1").fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO policy_versions
                    (version, policy_key, config_hash, payload_json, actor, reason, created_at, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        1,
                        str(payload_copy["policy_key"]),
                        cfg_hash,
                        canonical_json(payload_copy),
                        actor,
                        reason,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO policy_active_head (singleton_id, active_version, config_hash, updated_at)
                    VALUES (1, 1, ?, ?)
                    """,
                    (cfg_hash, now),
                )
        self._broadcast_invalidation(self.get_state().config_hash)
        return self.get_state()

    def get_state(self) -> PolicyStateSnapshot:
        """Read current active policy version, config_hash, WAL mode, and version history."""
        conn = self.db.connect()
        try:
            head = conn.execute(
                "SELECT active_version, config_hash FROM policy_active_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise PolicyValidationError("Policy vault is empty; bootstrap_if_empty must be run first")
            rows = conn.execute(
                """
                SELECT version, policy_key, config_hash, payload_json, actor, reason, created_at, is_active
                FROM policy_versions
                ORDER BY version DESC
                """
            ).fetchall()
        finally:
            conn.close()

        history: list[PolicyVersionRecord] = []
        active_payload: dict[str, Any] = {}
        for row in rows:
            payload = json.loads(row["payload_json"])
            is_act = bool(row["is_active"])
            if is_act:
                active_payload = payload
            history.append(
                PolicyVersionRecord(
                    version=int(row["version"]),
                    policy_key=str(row["policy_key"]),
                    config_hash=str(row["config_hash"]),
                    payload=payload,
                    actor=str(row["actor"]),
                    reason=str(row["reason"]),
                    created_at=str(row["created_at"]),
                    is_active=is_act,
                )
            )
        return PolicyStateSnapshot(
            active_version=int(head["active_version"]),
            config_hash=str(head["config_hash"]),
            wal_mode=self.db.wal_mode(),
            active_payload=active_payload,
            history=tuple(history),
        )

    def publish_policy(
        self,
        new_payload: dict[str, Any],
        expected_version: int,
        actor: str = "regatta_operator",
        reason: str = "policy update",
    ) -> PolicyPublishReceipt:
        """Atomically publish a new policy version under BEGIN IMMEDIATE optimistic locking."""
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
            raise PolicyValidationError("expected_version must be a positive integer")
        validated = self.validate_policy_payload(new_payload)
        now = utc_now_iso()

        with self.db.begin_immediate() as conn:
            head = conn.execute(
                "SELECT active_version, config_hash FROM policy_active_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise PolicyValidationError("Cannot publish before policy vault bootstrap")
            active_ver = int(head["active_version"])
            prev_hash = str(head["config_hash"])
            if expected_version != active_ver:
                raise StalePolicyVersionError(
                    f"Stale expected_version={expected_version}; current active_version={active_ver}"
                )

            max_row = conn.execute("SELECT MAX(version) AS mv FROM policy_versions").fetchone()
            next_version = int(max_row["mv"] or active_ver) + 1
            stored_payload = dict(validated)
            stored_payload["version"] = next_version
            new_hash = compute_config_hash(stored_payload)

            conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1")
            conn.execute(
                """
                INSERT INTO policy_versions
                (version, policy_key, config_hash, payload_json, actor, reason, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    next_version,
                    str(stored_payload["policy_key"]),
                    new_hash,
                    canonical_json(stored_payload),
                    actor,
                    reason,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE policy_active_head
                SET active_version = ?, config_hash = ?, updated_at = ?
                WHERE singleton_id = 1
                """,
                (next_version, new_hash, now),
            )

        purged = self._broadcast_invalidation(new_hash)
        return PolicyPublishReceipt(
            operation="publish",
            previous_version=active_ver,
            active_version=next_version,
            previous_hash=prev_hash,
            new_config_hash=new_hash,
            invalidated_modules=tuple(sorted(purged.keys())),
            purged_cache_counts=purged,
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "regatta_operator",
        reason: str = "rollback policy",
    ) -> PolicyPublishReceipt:
        """Roll back to an earlier policy version while monotonically advancing version ID."""
        if isinstance(target_version, bool) or not isinstance(target_version, int) or target_version < 1:
            raise PolicyValidationError("target_version must be a positive integer")
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
            raise PolicyValidationError("expected_version must be a positive integer")

        now = utc_now_iso()
        with self.db.begin_immediate() as conn:
            head = conn.execute(
                "SELECT active_version, config_hash FROM policy_active_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                raise PolicyValidationError("Cannot rollback before policy vault bootstrap")
            active_ver = int(head["active_version"])
            prev_hash = str(head["config_hash"])
            if expected_version != active_ver:
                raise StalePolicyVersionError(
                    f"Stale expected_version={expected_version}; current active_version={active_ver}"
                )

            target_row = conn.execute(
                "SELECT policy_key, payload_json FROM policy_versions WHERE version = ?",
                (target_version,),
            ).fetchone()
            if target_row is None:
                raise PolicyValidationError(f"Target version {target_version} does not exist")

            restored_payload = json.loads(target_row["payload_json"])
            max_row = conn.execute("SELECT MAX(version) AS mv FROM policy_versions").fetchone()
            next_version = int(max_row["mv"] or active_ver) + 1
            restored_payload["version"] = next_version
            restored_payload["rolled_back_from_version"] = target_version
            new_hash = compute_config_hash(restored_payload)

            conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1")
            conn.execute(
                """
                INSERT INTO policy_versions
                (version, policy_key, config_hash, payload_json, actor, reason, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    next_version,
                    str(target_row["policy_key"]),
                    new_hash,
                    canonical_json(restored_payload),
                    actor,
                    f"{reason} (target=v{target_version})",
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE policy_active_head
                SET active_version = ?, config_hash = ?, updated_at = ?
                WHERE singleton_id = 1
                """,
                (next_version, new_hash, now),
            )

        purged = self._broadcast_invalidation(new_hash)
        return PolicyPublishReceipt(
            operation="rollback",
            previous_version=active_ver,
            active_version=next_version,
            previous_hash=prev_hash,
            new_config_hash=new_hash,
            invalidated_modules=tuple(sorted(purged.keys())),
            purged_cache_counts=purged,
        )
