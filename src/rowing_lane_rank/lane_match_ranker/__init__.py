"""Calibrated lane match ranking, stable LogSumExp Softmax, and OOD gate."""

from __future__ import annotations

from .contracts import (
    CalibrationMetrics,
    LaneFeatureInput,
    LaneRankResponse,
    OodAssessment,
    RankedLaneDecision,
    RankerInputError,
)
from .service import (
    LaneMatchRankerService,
    compute_expected_calibration_error,
    decimal_reference_softmax,
    stable_log_sum_exp,
    temperature_scaled_softmax,
)

__all__ = [
    "RankerInputError",
    "LaneFeatureInput",
    "RankedLaneDecision",
    "OodAssessment",
    "CalibrationMetrics",
    "LaneRankResponse",
    "stable_log_sum_exp",
    "temperature_scaled_softmax",
    "decimal_reference_softmax",
    "compute_expected_calibration_error",
    "LaneMatchRankerService",
]
