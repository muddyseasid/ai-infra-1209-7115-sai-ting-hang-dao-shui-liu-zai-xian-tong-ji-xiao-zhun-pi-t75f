"""Coxswain application parsing and lane candidate preparation facade."""

from __future__ import annotations

from .contracts import (
    SHELL_CATALOG,
    TOLERANCE_TIERS,
    CoxApplication,
    CoxApplicationError,
    CoxPrepResult,
    LaneSlotCandidate,
    PrepDiagnostic,
    ShellSpec,
)
from .service import CoxPrefPrepService, normalize_shell_type, parse_timestamp_utc_minutes

__all__ = [
    "SHELL_CATALOG",
    "TOLERANCE_TIERS",
    "ShellSpec",
    "PrepDiagnostic",
    "CoxApplication",
    "LaneSlotCandidate",
    "CoxPrepResult",
    "CoxApplicationError",
    "CoxPrefPrepService",
    "normalize_shell_type",
    "parse_timestamp_utc_minutes",
]
