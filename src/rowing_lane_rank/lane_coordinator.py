"""Top-level pipeline coordinator integrating all 8 rowing lane ranking subsystems."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from rowing_lane_rank.cox_pref_prep import CoxPrefPrepService
from rowing_lane_rank.floodgate_rerank import (
    BatchRerankItem,
    FloodgateRerankService,
    RerankCandidate,
    parse_floodgate_windows,
)
from rowing_lane_rank.lane_match_ranker import (
    LaneFeatureInput,
    LaneMatchRankerService,
    decimal_reference_softmax,
    temperature_scaled_softmax,
)
from rowing_lane_rank.lane_ranking_eval import LaneRankingEvalService
from rowing_lane_rank.morning_batch_scheduler import MorningBatchSchedulerService
from rowing_lane_rank.regatta_lane_vault import RegattaLaneVaultService
from rowing_lane_rank.regatta_lane_vault.contracts import PolicyStateSnapshot
from rowing_lane_rank.rowing_rank_journal import RowingRankJournalService
from rowing_lane_rank.rowing_wal_db import (
    RowingWalDatabase,
    default_db_path,
    default_policy_path,
    default_seed_path,
    load_json_file,
    project_root,
)
from rowing_lane_rank.scull_welford_norm import HydroFeatureRow, ScullWelfordNormService
from rowing_lane_rank.shell_type_div_mix import DiversityCandidate, ShellTypeDivMixService


class LaneCoordinator:
    """Coordinates coxswain preparation, hydrology norm, fine ranking, floodgate, diversification, and audit."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        policy_path: Path | str | None = None,
        seed_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.policy_path = Path(policy_path) if policy_path else default_policy_path()
        self.seed_path = Path(seed_path) if seed_path else default_seed_path()

        self.db = RowingWalDatabase(self.db_path)
        self.prep_service = CoxPrefPrepService()
        self.norm_service = ScullWelfordNormService()
        self.ranker_service = LaneMatchRankerService()
        self.diversity_service = ShellTypeDivMixService()
        self.floodgate_service = FloodgateRerankService()
        self.journal_service = RowingRankJournalService(self.db)
        self.vault_service = RegattaLaneVaultService(
            db=self.db,
            ranker=self.ranker_service,
            floodgate=self.floodgate_service,
            journal=self.journal_service,
        )
        self.eval_service = LaneRankingEvalService()
        self.morning_batch_service = MorningBatchSchedulerService(
            rank_callable=self._rank_pipeline_for_batch,
            journal_service=self.journal_service,
            policy_state_provider=self.vault_service.get_state,
            default_cost_provider=lambda: max(1, len(self.seed_catalog.get("lane_slots", []))),
        )
        self.vault_service.register_invalidation_target(
            "morning_batch_scheduler",
            self.morning_batch_service.invalidate_policy_cache,
        )

        seed_policy = load_json_file(self.policy_path)
        self.vault_service.bootstrap_if_empty(seed_policy)
        self.seed_catalog = load_json_file(self.seed_path)

    def rank_pipeline(
        self,
        raw_request: dict[str, Any],
        raw_candidates: Sequence[dict[str, Any]] | None = None,
        raw_floodgates: Sequence[dict[str, Any]] | None = None,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Execute end-to-end lane ranking, floodgate control, shell diversification, and journal logging."""
        return self._execute_rank_pipeline(
            raw_request=raw_request,
            raw_candidates=raw_candidates,
            raw_floodgates=raw_floodgates,
            record_journal=record_journal,
            policy_state=None,
        )

    def _rank_pipeline_for_batch(
        self,
        raw_request: dict[str, Any],
        raw_candidates: Sequence[dict[str, Any]] | None,
        raw_floodgates: Sequence[dict[str, Any]] | None,
        policy_state: PolicyStateSnapshot,
    ) -> dict[str, Any]:
        """Batch entry point sharing one policy snapshot across every crew in the batch."""
        return self._execute_rank_pipeline(
            raw_request=raw_request,
            raw_candidates=raw_candidates,
            raw_floodgates=raw_floodgates,
            record_journal=True,
            policy_state=policy_state,
        )

    def _execute_rank_pipeline(
        self,
        raw_request: dict[str, Any],
        raw_candidates: Sequence[dict[str, Any]] | None = None,
        raw_floodgates: Sequence[dict[str, Any]] | None = None,
        record_journal: bool = True,
        policy_state: PolicyStateSnapshot | None = None,
    ) -> dict[str, Any]:
        """Run the per-request ranking pipeline; batch callers pass a shared policy snapshot."""
        if policy_state is None:
            policy_state = self.vault_service.get_state()
        policy = policy_state.active_payload
        cfg_hash = policy_state.config_hash

        candidates_input = list(
            raw_candidates if raw_candidates is not None else self.seed_catalog.get("lane_slots", [])
        )
        floodgate_input = list(
            raw_floodgates if raw_floodgates is not None else self.seed_catalog.get("floodgate_windows", [])
        )

        prep_res = self.prep_service.prepare(raw_request, candidates_input)
        app = prep_res.application
        windows, quarantined_windows = parse_floodgate_windows(floodgate_input)

        if not prep_res.eligible_candidates:
            summary = {
                "request_id": app.request_id,
                "status": "NO_ELIGIBLE_CANDIDATES",
                "policy_version": policy_state.active_version,
                "config_hash": cfg_hash,
                "preparation": prep_res.to_dict(),
                "final_schedule": [],
                "blocked_by_floodgate": [],
                "quarantined_windows": list(quarantined_windows),
            }
            if record_journal:
                entry = self.journal_service.append_decision(
                    cox_request_id=app.request_id,
                    decision_status="NO_ELIGIBLE_CANDIDATES",
                    config_hash=cfg_hash,
                    payload={"rejected_count": len(prep_res.rejected_candidates)},
                )
                summary["journal_entry"] = entry.to_dict()
            return summary

        hydro_rows = [
            HydroFeatureRow(
                slot_id=c.slot_id,
                flow_velocity_mps=c.flow_velocity_mps,
                crosswind_mps=c.crosswind_mps,
                wave_height_m=c.wave_height_m,
                dock_distance_m=c.dock_distance_m,
            )
            for c in prep_res.eligible_candidates
        ]
        norm_res = self.norm_service.fit_transform(
            hydro_rows,
            eps=float(policy.get("welford_eps", 1e-8)),
        )
        suitability_by_slot = {s.slot_id: s.hydro_suitability for s in norm_res.samples}

        rank_inputs = [
            LaneFeatureInput(
                slot_id=c.slot_id,
                lane_code=c.lane_code,
                shell_type=app.shell_type,
                assigned_shell_hint=c.assigned_shell_hint,
                depth_margin_m=c.water_depth_m - app.min_depth_m,
                width_margin_m=c.lane_width_m - app.min_width_m,
                hydro_suitability=suitability_by_slot[c.slot_id],
                dock_distance_m=c.dock_distance_m,
                smoothness_prior=c.smoothness_prior,
                crosswind_mps=c.crosswind_mps,
                wave_height_m=c.wave_height_m,
                start_epoch_min=c.start_epoch_min,
                end_epoch_min=c.end_epoch_min,
            )
            for c in prep_res.eligible_candidates
        ]

        rank_res = self.ranker_service.rank(
            request_id=app.request_id,
            candidates=rank_inputs,
            config_hash=cfg_hash,
            temperature=float(policy.get("temperature", 1.25)),
            free_energy_threshold=float(policy.get("free_energy_threshold", 6.5)),
            max_crosswind_limit=float(policy.get("max_crosswind_limit_mps", 13.5)),
            max_wave_limit=float(policy.get("max_wave_limit_m", 0.95)),
            scoring_weights=policy.get("scoring_weights"),
            requested_max_wind=app.max_crosswind_mps,
            requested_max_wave=app.max_wave_height_m,
        )

        if rank_res.status == "REJECTED_OOD":
            summary = {
                "request_id": app.request_id,
                "status": "REJECTED_OOD",
                "policy_version": policy_state.active_version,
                "config_hash": cfg_hash,
                "preparation": prep_res.to_dict(),
                "hydro_norm": norm_res.to_dict(),
                "ranking": rank_res.to_dict(),
                "final_schedule": [],
                "quarantined_windows": list(quarantined_windows),
            }
            if record_journal:
                entry = self.journal_service.append_decision(
                    cox_request_id=app.request_id,
                    decision_status="REJECTED_OOD",
                    config_hash=cfg_hash,
                    payload={"free_energy": rank_res.ood.free_energy, "reasons": list(rank_res.ood.reasons)},
                )
                summary["journal_entry"] = entry.to_dict()
            return summary

        rerank_inputs = [
            RerankCandidate(
                slot_id=item.slot_id,
                lane_code=item.lane_code,
                shell_type=item.assigned_shell_hint,
                base_score=item.calibrated_prob,
                start_epoch_min=item.start_epoch_min,
                end_epoch_min=item.end_epoch_min,
            )
            for item in rank_res.ranked_lanes
        ]
        flood_res = self.floodgate_service.rerank_single(
            request_id=app.request_id,
            candidates=rerank_inputs,
            windows=windows,
            config_hash=cfg_hash,
            calm_buffer_minutes=int(policy.get("calm_buffer_minutes", 30)),
            calm_decay_tau_minutes=float(policy.get("calm_decay_tau_minutes", 45.0)),
            calm_penalty_amplitude=float(policy.get("calm_penalty_amplitude", 0.35)),
            quarantined_windows=quarantined_windows,
        )

        div_inputs = [
            DiversityCandidate(
                slot_id=slot.slot_id,
                lane_code=slot.lane_code,
                shell_type=slot.shell_type,
                score=slot.final_score,
                start_epoch_min=slot.start_epoch_min,
                end_epoch_min=slot.end_epoch_min,
            )
            for slot in flood_res.reranked_slots
        ]
        div_res = self.diversity_service.diversify(
            candidates=div_inputs,
            window_size=int(policy.get("diversity_window_size", 3)),
            shell_window_caps=policy.get("shell_window_caps"),
            total_available_lanes=int(policy.get("total_available_lanes", 10)),
            shell_weights=policy.get("shell_quota_weights"),
        )

        final_status = "SCHEDULED" if div_res.ordered_candidates else "ALL_BLOCKED_BY_FLOODGATE"
        summary = {
            "request_id": app.request_id,
            "status": final_status,
            "policy_version": policy_state.active_version,
            "config_hash": cfg_hash,
            "preparation": prep_res.to_dict(),
            "hydro_norm": norm_res.to_dict(),
            "ranking": rank_res.to_dict(),
            "floodgate": flood_res.to_dict(),
            "diversification": div_res.to_dict(),
            "final_schedule": [item.to_dict() for item in div_res.ordered_candidates],
        }
        if record_journal:
            entry = self.journal_service.append_decision(
                cox_request_id=app.request_id,
                decision_status=final_status,
                config_hash=cfg_hash,
                payload={
                    "scheduled_slots": [item.slot_id for item in div_res.ordered_candidates],
                    "blocked_slots": [b.slot_id for b in flood_res.blocked_slots],
                    "consecutive_heavy_pairs": div_res.consecutive_heavy_pairs,
                },
            )
            summary["journal_entry"] = entry.to_dict()
        return summary

    def run_demo(self) -> dict[str, Any]:
        """Run a full standard demonstration using seed lane slots and sample requests."""
        request_1x = {
            "request_id": "DEMO-COX-1X-01",
            "cox_name": "Lin Wei",
            "shell_type": "1x",
            "tolerance_tier": "standard",
            "start_time": "2026-12-06T06:00:00Z",
            "end_time": "2026-12-06T15:00:00Z",
        }
        schedule_result = self.rank_pipeline(request_1x)
        eval_data = load_json_file(project_root() / "sample_data" / "lane_eval_cases.json")
        eval_report = self.eval_service.evaluate_suite(
            eval_data.get("cases", []),
            k=int(eval_data.get("k", 3)),
        )
        chain_report = self.journal_service.verify_chain(config_hash=schedule_result["config_hash"])
        return {
            "mode": "demo",
            "schedule": schedule_result,
            "eval": eval_report.to_dict(),
            "journal_chain": chain_report.to_dict(include_entries=False),
            "policy_state": {
                "active_version": self.vault_service.get_state().active_version,
                "config_hash": self.vault_service.get_state().config_hash,
                "wal_mode": self.vault_service.get_state().wal_mode,
            },
        }

    def run_degraded_scenarios(self) -> dict[str, Any]:
        """Execute degraded/dirty boundary scenarios across all subsystems and report diagnostics."""
        dirty_data = load_json_file(project_root() / "sample_data" / "cox_candidates_dirty.json")
        dirty_fg = load_json_file(project_root() / "sample_data" / "floodgate_windows_dirty.json")
        eval_data = load_json_file(project_root() / "sample_data" / "lane_eval_cases.json")

        apps = dirty_data.get("applications", [])
        dirty_slots = dirty_data.get("dirty_candidates", [])
        fg_windows = dirty_fg.get("floodgate_windows", [])

        # 1. Welford large offset & zero-variance row stabilization
        norm_out = self.rank_pipeline(apps[0], raw_candidates=dirty_slots, raw_floodgates=fg_windows)

        # 2. Extreme logits stability vs 70-digit Decimal reference
        extreme_logits = [500.0, 498.5, -500.0, 495.0]
        probs, _ = temperature_scaled_softmax(extreme_logits, temperature=1.0)
        ref_probs = decimal_reference_softmax(extreme_logits, temperature=1.0)
        max_softmax_diff = max(abs(a - b) for a, b in zip(probs, ref_probs))

        # 3. OOD extreme gale application
        ood_out = self.rank_pipeline(apps[2], raw_candidates=dirty_slots, raw_floodgates=fg_windows)

        # 4. Batch invariance comparison (single vs mixed-length padded batch)
        parsed_windows, quarantined = parse_floodgate_windows(fg_windows)
        cand_a = [
            RerankCandidate("S1", "LANE-01", "1x", 0.72, 29894760, 29894820),
            RerankCandidate("S2", "LANE-02", "8+", 0.65, 29894880, 29894940),
        ]
        cand_b = [
            RerankCandidate("S3", "LANE-03", "2x", 0.81, 29894700, 29894760),
            RerankCandidate("S4", "LANE-04", "4x", 0.54, 29894940, 29895000),
            RerankCandidate("S5", "LANE-05", "1x", 0.43, 29895000, 29895060),
        ]
        single_a = self.floodgate_service.rerank_single("REQ-A", cand_a, parsed_windows)
        batch_out = self.floodgate_service.rerank_batch(
            [BatchRerankItem("REQ-A", tuple(cand_a)), BatchRerankItem("REQ-B", tuple(cand_b))],
            parsed_windows,
        )
        batch_diff = max(
            abs(x.final_score - y.final_score)
            for x, y in zip(single_a.reranked_slots, batch_out[0].reranked_slots)
        )

        # 5. Empty-positive & all-negative evaluation buckets
        eval_report = self.eval_service.evaluate_suite(
            eval_data.get("cases", []),
            k=int(eval_data.get("k", 3)),
        )

        return {
            "mode": "degraded",
            "welford_large_offset_diagnostics": norm_out.get("hydro_norm", {}).get("diagnostics", []),
            "extreme_logits_max_decimal_diff": max_softmax_diff,
            "ood_rejection_status": ood_out.get("status"),
            "ood_reasons": ood_out.get("ranking", {}).get("ood", {}).get("reasons", []),
            "quarantined_floodgate_windows": list(quarantined),
            "batch_invariance_max_diff": batch_diff,
            "eval_bucket_counts": eval_report.bucket_counts,
            "journal_chain_valid": self.journal_service.verify_chain().valid,
        }
