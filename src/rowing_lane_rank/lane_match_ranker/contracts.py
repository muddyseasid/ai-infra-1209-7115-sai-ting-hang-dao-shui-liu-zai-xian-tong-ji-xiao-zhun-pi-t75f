"""Data contracts for lane fine ranking, probability calibration, and OOD rejection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class RankerInputError(ValueError):
    """Raised when ranking inputs or temperature hyperparameters are invalid."""


@dataclass(frozen=True, slots=True)
class LaneFeatureInput:
    """Feature bundle consumed by the fine lane ranker for one candidate slot."""

    slot_id: str
    lane_code: str
    shell_type: str
    assigned_shell_hint: str
    depth_margin_m: float
    width_margin_m: float
    hydro_suitability: float
    dock_distance_m: float
    smoothness_prior: float
    crosswind_mps: float
    wave_height_m: float
    start_epoch_min: int
    end_epoch_min: int
    explicit_logit: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize input features."""
        return {
            "slot_id": self.slot_id,
            "lane_code": self.lane_code,
            "shell_type": self.shell_type,
            "assigned_shell_hint": self.assigned_shell_hint,
            "depth_margin_m": self.depth_margin_m,
            "width_margin_m": self.width_margin_m,
            "hydro_suitability": self.hydro_suitability,
            "dock_distance_m": self.dock_distance_m,
            "smoothness_prior": self.smoothness_prior,
            "crosswind_mps": self.crosswind_mps,
            "wave_height_m": self.wave_height_m,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
            "explicit_logit": self.explicit_logit,
        }


@dataclass(frozen=True, slots=True)
class RankedLaneDecision:
    """Single scored lane candidate after calibrated Softmax."""

    slot_id: str
    lane_code: str
    shell_type: str
    assigned_shell_hint: str
    raw_logit: float
    calibrated_prob: float
    rank_position: int
    start_epoch_min: int
    end_epoch_min: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked decision."""
        return {
            "slot_id": self.slot_id,
            "lane_code": self.lane_code,
            "shell_type": self.shell_type,
            "assigned_shell_hint": self.assigned_shell_hint,
            "raw_logit": self.raw_logit,
            "calibrated_prob": self.calibrated_prob,
            "rank_position": self.rank_position,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
        }


@dataclass(frozen=True, slots=True)
class OodAssessment:
    """Helmholtz free-energy and weather envelope OOD gate decision."""

    is_ood: bool
    free_energy: float
    threshold: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize OOD assessment."""
        return {
            "is_ood": self.is_ood,
            "free_energy": self.free_energy,
            "threshold": self.threshold,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    """Calibration quality metrics (ECE and Brier score)."""

    ece: float
    brier_score: float
    bin_count: int
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration summary."""
        return {
            "ece": self.ece,
            "brier_score": self.brier_score,
            "bin_count": self.bin_count,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True, slots=True)
class LaneRankResponse:
    """Full fine-ranking outcome including OOD gate status and cache provenance."""

    request_id: str
    config_hash: str
    status: str
    temperature: float
    log_sum_exp: float
    ood: OodAssessment
    ranked_lanes: tuple[RankedLaneDecision, ...]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize fine-ranking response."""
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "status": self.status,
            "temperature": self.temperature,
            "log_sum_exp": self.log_sum_exp,
            "ood": self.ood.to_dict(),
            "ranked_lanes": [item.to_dict() for item in self.ranked_lanes],
            "cache_hit": self.cache_hit,
        }
