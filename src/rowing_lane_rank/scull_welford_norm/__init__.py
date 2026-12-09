"""Hydrological feature Welford standardization facade."""

from __future__ import annotations

from .contracts import (
    HYDRO_FEATURES,
    FeatureStatSummary,
    HydroFeatureError,
    HydroFeatureRow,
    HydroNormBatchResult,
    NormalizedHydroSample,
    WelfordRunningStat,
)
from .service import ScullWelfordNormService, WelfordAccumulator

__all__ = [
    "HYDRO_FEATURES",
    "HydroFeatureError",
    "HydroFeatureRow",
    "WelfordRunningStat",
    "FeatureStatSummary",
    "NormalizedHydroSample",
    "HydroNormBatchResult",
    "WelfordAccumulator",
    "ScullWelfordNormService",
]
