"""Sliding-window shell diversification and Largest Remainder quota conservation."""

from __future__ import annotations

from .contracts import (
    DiversifiedScheduleResult,
    DiversityCandidate,
    DiversityError,
    QuotaAllocationResult,
)
from .service import ShellTypeDivMixService

__all__ = [
    "DiversityError",
    "DiversityCandidate",
    "QuotaAllocationResult",
    "DiversifiedScheduleResult",
    "ShellTypeDivMixService",
]
