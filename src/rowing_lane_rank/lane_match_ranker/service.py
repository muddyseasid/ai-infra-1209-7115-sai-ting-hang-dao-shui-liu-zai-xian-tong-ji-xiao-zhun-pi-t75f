"""Calibrated LogSumExp lane ranker with free-energy OOD gate and config_hash cache."""

from __future__ import annotations

from decimal import Decimal, getcontext
import hashlib
import json
import math
from typing import Any, Sequence

from .contracts import (
    CalibrationMetrics,
    LaneFeatureInput,
    LaneRankResponse,
    OodAssessment,
    RankedLaneDecision,
    RankerInputError,
)


def stable_log_sum_exp(values: Sequence[float]) -> float:
    """Compute LogSumExp(values) by shifting with local maximum to avoid overflow/underflow."""
    if not values:
        raise RankerInputError("LogSumExp requires a non-empty sequence of logits")
    cleaned = [float(v) for v in values]
    if any(not math.isfinite(v) for v in cleaned):
        raise RankerInputError("LogSumExp inputs must be finite")
    local_max = max(cleaned)
    shifted_sum = sum(math.exp(v - local_max) for v in cleaned)
    return local_max + math.log(shifted_sum)


def temperature_scaled_softmax(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[list[float], float]:
    """Compute temperature-scaled Softmax probabilities and LogSumExp via max-shift."""
    if not logits:
        raise RankerInputError("Softmax requires at least one logit")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise RankerInputError(f"Temperature must be finite and positive, got {temperature!r}")

    scaled = [float(z) / temperature for z in logits]
    if any(not math.isfinite(v) for v in scaled):
        raise RankerInputError("Scaled logits contain non-finite values")
    local_max = max(scaled)
    exps = [math.exp(v - local_max) for v in scaled]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    lse = local_max + math.log(denom)
    return probs, lse


def decimal_reference_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """High-precision Decimal reference Softmax for numerical parity verification."""
    if not logits:
        raise RankerInputError("Reference Softmax requires at least one logit")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise RankerInputError(f"Temperature must be finite and positive, got {temperature!r}")

    ctx = getcontext().copy()
    ctx.prec = 70
    temp_dec = ctx.create_decimal(str(temperature))
    scaled = [ctx.divide(ctx.create_decimal(str(z)), temp_dec) for z in logits]
    local_max = max(scaled)
    exps = [ctx.exp(ctx.subtract(v, local_max)) for v in scaled]
    denom = sum(exps, Decimal(0))
    return [float(ctx.divide(e, denom)) for e in exps]


def compute_expected_calibration_error(
    confidences: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> CalibrationMetrics:
    """Compute Expected Calibration Error (ECE) and Brier score across probability bins."""
    if len(confidences) != len(labels) or not confidences:
        raise RankerInputError("confidences and labels must be non-empty and equal length")
    if num_bins <= 0:
        raise RankerInputError("num_bins must be positive")

    n = len(confidences)
    ece = 0.0
    brier = 0.0
    for bin_idx in range(num_bins):
        low = bin_idx / num_bins
        high = (bin_idx + 1) / num_bins
        indices = [
            i for i, p in enumerate(confidences)
            if (low <= p <= high if bin_idx == num_bins - 1 else low <= p < high)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(float(labels[i]) for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    for p, y in zip(confidences, labels):
        brier += (float(p) - float(y)) ** 2
    brier /= n
    return CalibrationMetrics(ece=ece, brier_score=brier, bin_count=num_bins, sample_count=n)


class LaneMatchRankerService:
    """Fine lane ranker with temperature scaling, OOD rejection, and config_hash caching."""

    DEFAULT_WEIGHTS: dict[str, float] = {
        "depth_margin": 1.15,
        "width_margin": 0.85,
        "hydro_suitability": 1.65,
        "dock_proximity": 0.60,
        "lane_smoothness": 0.90,
    }

    def __init__(self) -> None:
        self._active_config_hash: str = "bootstrap"
        self._cache: dict[tuple[str, str], LaneRankResponse] = {}
        self._invalidations: list[dict[str, str]] = []

    def invalidate_policy_cache(self, new_config_hash: str) -> int:
        """Purge cached ranking outputs whenever policy config_hash rotates."""
        purged = len(self._cache)
        self._cache.clear()
        old_hash = self._active_config_hash
        self._active_config_hash = new_config_hash
        self._invalidations.append({"old_hash": old_hash, "new_hash": new_config_hash})
        return purged

    def cache_stats(self) -> dict[str, Any]:
        """Expose cache provenance and invalidation counter for verification."""
        return {
            "active_config_hash": self._active_config_hash,
            "cached_entries": len(self._cache),
            "invalidation_events": len(self._invalidations),
        }

    def compute_candidate_logit(
        self,
        item: LaneFeatureInput,
        weights: dict[str, float] | None = None,
        max_crosswind_limit: float = 13.5,
        max_wave_limit: float = 0.95,
    ) -> float:
        """Derive a physical ranking logit from clearance, hydro suitability, and weather margin."""
        if item.explicit_logit is not None:
            if not math.isfinite(item.explicit_logit):
                raise RankerInputError(f"Non-finite explicit_logit on {item.slot_id}")
            return float(item.explicit_logit)

        w = weights or self.DEFAULT_WEIGHTS
        depth_term = min(2.0, max(-4.0, item.depth_margin_m))
        width_term = min(2.5, max(-4.0, item.width_margin_m))
        dock_score = 1.0 / (1.0 + max(0.0, item.dock_distance_m) / 180.0)

        # Penalize crosswind or wave height exceeding safe regatta limits sharply so free energy spikes.
        wind_excess = max(0.0, item.crosswind_mps - max_crosswind_limit)
        wave_excess = max(0.0, item.wave_height_m - max_wave_limit)
        weather_penalty = 3.2 * wind_excess + 14.0 * wave_excess

        logit = (
            w.get("depth_margin", 1.15) * depth_term
            + w.get("width_margin", 0.85) * width_term
            + w.get("hydro_suitability", 1.65) * (item.hydro_suitability * 2.0 - 1.0)
            + w.get("dock_proximity", 0.60) * dock_score
            + w.get("lane_smoothness", 0.90) * item.smoothness_prior
            - weather_penalty
        )
        return logit

    def assess_ood(
        self,
        logits: Sequence[float],
        temperature: float,
        free_energy_threshold: float,
        candidates: Sequence[LaneFeatureInput],
        max_crosswind_limit: float,
        max_wave_limit: float,
        requested_max_wind: float | None = None,
        requested_max_wave: float | None = None,
    ) -> tuple[OodAssessment, float]:
        """Evaluate Helmholtz free energy E = -T * LSE(logits / T) and extreme weather bounds."""
        scaled = [float(z) / temperature for z in logits]
        lse = stable_log_sum_exp(scaled)
        free_energy = -temperature * lse
        reasons: list[str] = []

        if free_energy > free_energy_threshold:
            reasons.append("FREE_ENERGY_EXCEEDED")
        if requested_max_wind is not None and requested_max_wind > max_crosswind_limit:
            reasons.append("REQUEST_CROSSWIND_OOD")
        if requested_max_wave is not None and requested_max_wave > max_wave_limit:
            reasons.append("REQUEST_WAVE_OOD")
        if candidates and all(
            c.crosswind_mps > max_crosswind_limit or c.wave_height_m > max_wave_limit
            for c in candidates
        ):
            reasons.append("ALL_LANES_WEATHER_OOD")

        return (
            OodAssessment(
                is_ood=bool(reasons),
                free_energy=free_energy,
                threshold=free_energy_threshold,
                reasons=tuple(reasons),
            ),
            lse,
        )

    def _make_cache_key(
        self,
        request_id: str,
        candidates: Sequence[LaneFeatureInput],
        temperature: float,
        free_energy_threshold: float,
        requested_max_wind: float | None,
        requested_max_wave: float | None,
    ) -> str:
        fingerprint = {
            "request_id": request_id,
            "temperature": temperature,
            "free_energy_threshold": free_energy_threshold,
            "requested_max_wind": requested_max_wind,
            "requested_max_wave": requested_max_wave,
            "candidates": [c.to_dict() for c in candidates],
        }
        raw = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def rank(
        self,
        request_id: str,
        candidates: Sequence[LaneFeatureInput],
        config_hash: str,
        temperature: float = 1.25,
        free_energy_threshold: float = 6.5,
        max_crosswind_limit: float = 13.5,
        max_wave_limit: float = 0.95,
        scoring_weights: dict[str, float] | None = None,
        requested_max_wind: float | None = None,
        requested_max_wave: float | None = None,
    ) -> LaneRankResponse:
        """Rank candidate lanes with calibrated Softmax, OOD rejection, and config_hash cache."""
        if not candidates:
            raise RankerInputError("Cannot rank empty candidate list")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise RankerInputError(f"Invalid temperature: {temperature!r}")

        if config_hash != self._active_config_hash:
            self.invalidate_policy_cache(config_hash)

        sig = self._make_cache_key(
            request_id,
            candidates,
            temperature,
            free_energy_threshold,
            requested_max_wind,
            requested_max_wave,
        )
        cache_tuple = (config_hash, sig)
        cached = self._cache.get(cache_tuple)
        if cached is not None:
            return LaneRankResponse(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                status=cached.status,
                temperature=cached.temperature,
                log_sum_exp=cached.log_sum_exp,
                ood=cached.ood,
                ranked_lanes=cached.ranked_lanes,
                cache_hit=True,
            )

        logits = [
            self.compute_candidate_logit(
                c,
                weights=scoring_weights,
                max_crosswind_limit=max_crosswind_limit,
                max_wave_limit=max_wave_limit,
            )
            for c in candidates
        ]
        probs, lse = temperature_scaled_softmax(logits, temperature=temperature)
        ood, _ = self.assess_ood(
            logits=logits,
            temperature=temperature,
            free_energy_threshold=free_energy_threshold,
            candidates=candidates,
            max_crosswind_limit=max_crosswind_limit,
            max_wave_limit=max_wave_limit,
            requested_max_wind=requested_max_wind,
            requested_max_wave=requested_max_wave,
        )

        if ood.is_ood:
            response = LaneRankResponse(
                request_id=request_id,
                config_hash=config_hash,
                status="REJECTED_OOD",
                temperature=temperature,
                log_sum_exp=lse,
                ood=ood,
                ranked_lanes=(),
                cache_hit=False,
            )
            self._cache[cache_tuple] = response
            return response

        ordered = sorted(
            zip(candidates, logits, probs),
            key=lambda item: (-item[2], -item[1], item[0].slot_id),
        )
        ranked_items = tuple(
            RankedLaneDecision(
                slot_id=cand.slot_id,
                lane_code=cand.lane_code,
                shell_type=cand.shell_type,
                assigned_shell_hint=cand.assigned_shell_hint,
                raw_logit=logit,
                calibrated_prob=prob,
                rank_position=idx + 1,
                start_epoch_min=cand.start_epoch_min,
                end_epoch_min=cand.end_epoch_min,
            )
            for idx, (cand, logit, prob) in enumerate(ordered)
        )
        response = LaneRankResponse(
            request_id=request_id,
            config_hash=config_hash,
            status="RANKED",
            temperature=temperature,
            log_sum_exp=lse,
            ood=ood,
            ranked_lanes=ranked_items,
            cache_hit=False,
        )
        self._cache[cache_tuple] = response
        return response
