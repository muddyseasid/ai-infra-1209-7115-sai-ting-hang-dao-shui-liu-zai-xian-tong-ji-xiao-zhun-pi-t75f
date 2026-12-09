"""Data contracts for hydrological Welford normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HYDRO_FEATURES: tuple[str, ...] = (
    "flow_velocity_mps",
    "crosswind_mps",
    "wave_height_m",
    "dock_distance_m",
)


class HydroFeatureError(ValueError):
    """Raised when hydrological feature vectors are empty or malformed."""


@dataclass(frozen=True, slots=True)
class HydroFeatureRow:
    """Raw hydrological & berth metrics for a single rowing lane candidate."""

    slot_id: str
    flow_velocity_mps: float
    crosswind_mps: float
    wave_height_m: float
    dock_distance_m: float

    def feature_map(self) -> dict[str, float]:
        """Return named mapping of numerical features."""
        return {
            "flow_velocity_mps": self.flow_velocity_mps,
            "crosswind_mps": self.crosswind_mps,
            "wave_height_m": self.wave_height_m,
            "dock_distance_m": self.dock_distance_m,
        }


@dataclass(frozen=True, slots=True)
class WelfordRunningStat:
    """Immutable snapshot of a single-pass Welford accumulator."""

    count: int
    mean: float
    m2: float
    min_value: float
    max_value: float


@dataclass(frozen=True, slots=True)
class FeatureStatSummary:
    """Finalized Welford mean, variance, standard deviation, and stability flags."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_dev: float
    min_value: float
    max_value: float
    is_constant: bool
    large_offset_detected: bool
    eps: float

    def to_dict(self) -> dict[str, Any]:
        """Convert feature summary to JSON-compatible dict."""
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "is_constant": self.is_constant,
            "large_offset_detected": self.large_offset_detected,
            "eps": self.eps,
        }


@dataclass(frozen=True, slots=True)
class NormalizedHydroSample:
    """Standardized hydrological z-scores and composite suitability index."""

    slot_id: str
    z_scores: dict[str, float]
    hydro_suitability: float
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Convert normalized sample to JSON-compatible dict."""
        return {
            "slot_id": self.slot_id,
            "z_scores": dict(self.z_scores),
            "hydro_suitability": self.hydro_suitability,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True, slots=True)
class HydroNormBatchResult:
    """Output of Welford hydrological standardization across a lane candidate batch."""

    feature_stats: dict[str, FeatureStatSummary]
    samples: tuple[NormalizedHydroSample, ...]
    sanitized_non_finite_count: int
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch normalization outputs."""
        return {
            "feature_stats": {k: v.to_dict() for k, v in self.feature_stats.items()},
            "samples": [s.to_dict() for s in self.samples],
            "sanitized_non_finite_count": self.sanitized_non_finite_count,
            "diagnostics": list(self.diagnostics),
        }
