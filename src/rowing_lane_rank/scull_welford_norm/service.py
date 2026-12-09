"""Welford single-pass online standardization for hydrological rowing features."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import (
    HYDRO_FEATURES,
    FeatureStatSummary,
    HydroFeatureError,
    HydroFeatureRow,
    HydroNormBatchResult,
    NormalizedHydroSample,
    WelfordRunningStat,
)


class WelfordAccumulator:
    """Single-pass Welford online mean/variance accumulator with parallel merge support."""

    def __init__(self, feature_name: str) -> None:
        self.feature_name = feature_name
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = math.inf
        self.max_value = -math.inf

    def update(self, value: float) -> None:
        """Incorporate one finite observation using Welford's recurrence."""
        if not math.isfinite(value):
            raise HydroFeatureError(f"Non-finite observation for {self.feature_name}: {value!r}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def merge(self, other: WelfordAccumulator) -> WelfordAccumulator:
        """Combine two accumulators using Chan's parallel Welford update."""
        if self.feature_name != other.feature_name:
            raise HydroFeatureError(
                f"Cannot merge distinct features {self.feature_name} and {other.feature_name}"
            )
        if other.count == 0:
            return self.clone()
        if self.count == 0:
            return other.clone()

        combined = WelfordAccumulator(self.feature_name)
        total = self.count + other.count
        delta = other.mean - self.mean
        combined.count = total
        combined.mean = self.mean + delta * (other.count / total)
        combined.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        combined.min_value = min(self.min_value, other.min_value)
        combined.max_value = max(self.max_value, other.max_value)
        return combined

    def clone(self) -> WelfordAccumulator:
        """Create an independent copy of this accumulator."""
        copy = WelfordAccumulator(self.feature_name)
        copy.count = self.count
        copy.mean = self.mean
        copy.m2 = self.m2
        copy.min_value = self.min_value
        copy.max_value = self.max_value
        return copy

    def snapshot(self) -> WelfordRunningStat:
        """Return an immutable snapshot of internal state."""
        return WelfordRunningStat(
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            min_value=self.min_value,
            max_value=self.max_value,
        )

    def finalize(self, eps: float = 1e-8) -> FeatureStatSummary:
        """Compute non-negative variance and stabilized standard deviation sqrt(var + eps)."""
        if self.count == 0:
            raise HydroFeatureError(f"Cannot finalize empty WelfordAccumulator for {self.feature_name}")
        if eps <= 0.0 or not math.isfinite(eps):
            raise HydroFeatureError(f"Epsilon must be finite and positive, got {eps!r}")

        # Guard against tiny floating-point rounding below zero.
        raw_var = max(0.0, self.m2 / self.count)
        std_dev = math.sqrt(raw_var + eps)
        is_constant = (self.max_value - self.min_value) <= 1e-12
        large_offset = abs(self.mean) >= 1000.0
        return FeatureStatSummary(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            variance=raw_var,
            std_dev=std_dev,
            min_value=self.min_value,
            max_value=self.max_value,
            is_constant=is_constant,
            large_offset_detected=large_offset,
            eps=eps,
        )


class ScullWelfordNormService:
    """Normalizes lane hydrology and berth distance vectors using Welford reduction."""

    DEFAULT_WEIGHTS: dict[str, float] = {
        "flow_velocity_mps": 0.40,
        "crosswind_mps": 0.35,
        "wave_height_m": 0.20,
        "dock_distance_m": 0.05,
    }

    def _sanitize_rows(
        self,
        rows: Iterable[HydroFeatureRow],
    ) -> tuple[list[HydroFeatureRow], int, list[str]]:
        sanitized: list[HydroFeatureRow] = []
        non_finite_count = 0
        notes: list[str] = []
        for row in rows:
            values = row.feature_map()
            cleaned: dict[str, float] = {}
            for key, val in values.items():
                if math.isfinite(val):
                    cleaned[key] = float(val)
                else:
                    non_finite_count += 1
                    cleaned[key] = 0.0
                    notes.append(f"NON_FINITE_SANITIZED:{row.slot_id}:{key}")
            sanitized.append(
                HydroFeatureRow(
                    slot_id=row.slot_id,
                    flow_velocity_mps=cleaned["flow_velocity_mps"],
                    crosswind_mps=cleaned["crosswind_mps"],
                    wave_height_m=cleaned["wave_height_m"],
                    dock_distance_m=cleaned["dock_distance_m"],
                )
            )
        return sanitized, non_finite_count, notes

    def fit_stats(self, rows: Sequence[HydroFeatureRow], eps: float = 1e-8) -> dict[str, FeatureStatSummary]:
        """Compute Welford feature summaries across a collection of hydrological rows."""
        if not rows:
            raise HydroFeatureError("At least one HydroFeatureRow is required to fit Welford statistics")
        accumulators = {name: WelfordAccumulator(name) for name in HYDRO_FEATURES}
        for row in rows:
            fmap = row.feature_map()
            for name in HYDRO_FEATURES:
                accumulators[name].update(fmap[name])
        return {name: acc.finalize(eps=eps) for name, acc in accumulators.items()}

    def normalize_matrix_rows(
        self,
        matrix: Sequence[Sequence[float]],
        eps: float = 1e-8,
    ) -> tuple[list[list[float]], list[FeatureStatSummary]]:
        """Row-wise Welford standardization for arbitrary numeric feature rows (handles constant rows)."""
        if eps <= 0.0 or not math.isfinite(eps):
            raise HydroFeatureError(f"eps must be positive and finite, got {eps!r}")
        normalized_rows: list[list[float]] = []
        summaries: list[FeatureStatSummary] = []
        for idx, vec in enumerate(matrix):
            if not vec:
                raise HydroFeatureError(f"Empty feature vector at row {idx}")
            acc = WelfordAccumulator(f"row_{idx}")
            for val in vec:
                if not math.isfinite(val):
                    raise HydroFeatureError(f"Non-finite element in row {idx}: {val!r}")
                acc.update(float(val))
            summary = acc.finalize(eps=eps)
            summaries.append(summary)
            normalized_rows.append([(float(x) - summary.mean) / summary.std_dev for x in vec])
        return normalized_rows, summaries

    def transform_with_stats(
        self,
        rows: Sequence[HydroFeatureRow],
        stats: dict[str, FeatureStatSummary],
        sanitized_non_finite_count: int = 0,
        prior_notes: Sequence[str] = (),
    ) -> HydroNormBatchResult:
        """Transform hydrological rows against fixed Welford statistics."""
        if not rows:
            raise HydroFeatureError("Cannot normalize empty candidate row sequence")
        for feat in HYDRO_FEATURES:
            if feat not in stats:
                raise HydroFeatureError(f"Missing feature statistics for {feat}")

        batch_notes = list(prior_notes)
        for feat, summary in stats.items():
            if summary.is_constant:
                batch_notes.append(f"ZERO_VARIANCE_FEATURE:{feat}")
            if summary.large_offset_detected:
                batch_notes.append(f"LARGE_OFFSET_STABILIZED:{feat}")

        samples: list[NormalizedHydroSample] = []
        for row in rows:
            fmap = row.feature_map()
            z_scores: dict[str, float] = {}
            sample_notes: list[str] = []
            penalty = 0.0
            for feat in HYDRO_FEATURES:
                summary = stats[feat]
                z = (fmap[feat] - summary.mean) / summary.std_dev
                if not math.isfinite(z):
                    raise HydroFeatureError(f"Produced non-finite z-score for {row.slot_id}.{feat}")
                z_scores[feat] = z
                if summary.is_constant:
                    sample_notes.append(f"CONST_ROW_STABILIZED:{feat}")
                penalty += self.DEFAULT_WEIGHTS[feat] * max(0.0, z)
            # Suitability mapped smoothly into (0, 1], peaking when z <= 0 (calmer than mean).
            suitability = 1.0 / (1.0 + math.exp(penalty - 1.0))
            samples.append(
                NormalizedHydroSample(
                    slot_id=row.slot_id,
                    z_scores=z_scores,
                    hydro_suitability=suitability,
                    diagnostics=tuple(sample_notes),
                )
            )

        return HydroNormBatchResult(
            feature_stats=dict(stats),
            samples=tuple(samples),
            sanitized_non_finite_count=sanitized_non_finite_count,
            diagnostics=tuple(dict.fromkeys(batch_notes)),
        )

    def fit_transform(self, rows: Sequence[HydroFeatureRow], eps: float = 1e-8) -> HydroNormBatchResult:
        """Sanitize, fit Welford statistics in a single pass, and standardize all rows."""
        sanitized_rows, non_finite_count, notes = self._sanitize_rows(rows)
        stats = self.fit_stats(sanitized_rows, eps=eps)
        return self.transform_with_stats(
            sanitized_rows,
            stats,
            sanitized_non_finite_count=non_finite_count,
            prior_notes=notes,
        )
