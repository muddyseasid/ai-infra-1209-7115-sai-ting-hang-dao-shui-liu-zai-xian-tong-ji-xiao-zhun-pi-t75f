"""Data contracts and domain catalogs for coxswain lane request preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CoxApplicationError(ValueError):
    """Raised when a coxswain lane application violates structural invariants."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ShellSpec:
    """Physical lane clearance and weather baseline for a rowing shell class."""

    code: str
    display_name: str
    crew_seats: int
    min_width_m: float
    min_depth_m: float
    default_max_crosswind_mps: float
    default_max_wave_m: float
    wake_impact_weight: float


SHELL_CATALOG: dict[str, ShellSpec] = {
    "1x": ShellSpec("1x", "Single Scull", 1, 2.8, 1.4, 6.5, 0.28, 0.25),
    "2x": ShellSpec("2x", "Double Scull", 2, 3.4, 1.6, 7.5, 0.35, 0.40),
    "4x": ShellSpec("4x", "Quadruple Scull", 4, 4.2, 1.8, 8.5, 0.42, 0.70),
    "4-": ShellSpec("4-", "Coxless Four", 4, 4.2, 1.8, 8.5, 0.42, 0.75),
    "8+": ShellSpec("8+", "Coxed Eight", 8, 5.5, 2.2, 9.5, 0.50, 1.00),
}

TOLERANCE_TIERS: dict[str, dict[str, float]] = {
    "calm_only": {"wind_multiplier": 0.75, "wave_multiplier": 0.75},
    "standard": {"wind_multiplier": 1.00, "wave_multiplier": 1.00},
    "regatta_pro": {"wind_multiplier": 1.20, "wave_multiplier": 1.15},
}


@dataclass(frozen=True, slots=True)
class PrepDiagnostic:
    """Structured diagnostic event emitted during candidate or request parsing."""

    item_id: str
    code: str
    message: str
    severity: str = "INFO"


@dataclass(frozen=True, slots=True)
class CoxApplication:
    """Validated and normalized coxswain lane booking application."""

    request_id: str
    cox_name: str
    shell_type: str
    tolerance_tier: str
    min_depth_m: float
    min_width_m: float
    start_epoch_min: int
    end_epoch_min: int
    start_iso: str
    end_iso: str
    max_crosswind_mps: float
    max_wave_height_m: float
    wake_impact_weight: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized application fields."""
        return {
            "request_id": self.request_id,
            "cox_name": self.cox_name,
            "shell_type": self.shell_type,
            "tolerance_tier": self.tolerance_tier,
            "min_depth_m": self.min_depth_m,
            "min_width_m": self.min_width_m,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "max_crosswind_mps": self.max_crosswind_mps,
            "max_wave_height_m": self.max_wave_height_m,
            "wake_impact_weight": self.wake_impact_weight,
        }


@dataclass(frozen=True, slots=True)
class LaneSlotCandidate:
    """Normalized physical lane and time-slot candidate."""

    slot_id: str
    lane_code: str
    zone: str
    start_epoch_min: int
    end_epoch_min: int
    start_iso: str
    end_iso: str
    water_depth_m: float
    lane_width_m: float
    flow_velocity_mps: float
    crosswind_mps: float
    wave_height_m: float
    dock_distance_m: float
    smoothness_prior: float
    supported_shells: tuple[str, ...]
    assigned_shell_hint: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized candidate fields."""
        return {
            "slot_id": self.slot_id,
            "lane_code": self.lane_code,
            "zone": self.zone,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "water_depth_m": self.water_depth_m,
            "lane_width_m": self.lane_width_m,
            "flow_velocity_mps": self.flow_velocity_mps,
            "crosswind_mps": self.crosswind_mps,
            "wave_height_m": self.wave_height_m,
            "dock_distance_m": self.dock_distance_m,
            "smoothness_prior": self.smoothness_prior,
            "supported_shells": list(self.supported_shells),
            "assigned_shell_hint": self.assigned_shell_hint,
        }


@dataclass(frozen=True, slots=True)
class CoxPrepResult:
    """Prepared application along with eligible and disqualified lane candidates."""

    application: CoxApplication
    eligible_candidates: tuple[LaneSlotCandidate, ...]
    rejected_candidates: tuple[PrepDiagnostic, ...] = field(default_factory=tuple)
    warnings: tuple[PrepDiagnostic, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Convert preparation outcome to a JSON-serializable summary."""
        return {
            "application": self.application.to_dict(),
            "eligible_count": len(self.eligible_candidates),
            "rejected_count": len(self.rejected_candidates),
            "eligible_candidates": [c.to_dict() for c in self.eligible_candidates],
            "rejected_candidates": [
                {"item_id": d.item_id, "code": d.code, "message": d.message, "severity": d.severity}
                for d in self.rejected_candidates
            ],
            "warnings": [
                {"item_id": d.item_id, "code": d.code, "message": d.message, "severity": d.severity}
                for d in self.warnings
            ],
        }
