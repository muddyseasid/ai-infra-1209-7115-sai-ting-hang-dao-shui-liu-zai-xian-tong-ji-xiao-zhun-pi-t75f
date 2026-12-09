"""Data contracts for rowing shell sliding diversification and quota allocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DiversityError(ValueError):
    """Raised when quota conservation inputs or window constraints are invalid."""


@dataclass(frozen=True, slots=True)
class DiversityCandidate:
    """Candidate lane item entering shell-type sliding diversification."""

    slot_id: str
    lane_code: str
    shell_type: str
    score: float
    start_epoch_min: int = 0
    end_epoch_min: int = 60

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate item."""
        return {
            "slot_id": self.slot_id,
            "lane_code": self.lane_code,
            "shell_type": self.shell_type,
            "score": self.score,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
        }


@dataclass(frozen=True, slots=True)
class QuotaAllocationResult:
    """Exact integer shell-type lane quotas computed via Largest Remainder method."""

    total_available_lanes: int
    allocations: dict[str, int]
    remainders: dict[str, float]
    conservation_verified: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize quota allocation result."""
        return {
            "total_available_lanes": self.total_available_lanes,
            "allocations": dict(self.allocations),
            "remainders": dict(self.remainders),
            "conservation_verified": self.conservation_verified,
        }


@dataclass(frozen=True, slots=True)
class DiversifiedScheduleResult:
    """Ordered schedule after sliding-window shell mixing and quota balancing."""

    ordered_candidates: tuple[DiversityCandidate, ...]
    window_size: int
    shell_window_caps: dict[str, int]
    quota_allocation: QuotaAllocationResult | None
    relaxed_slot_ids: tuple[str, ...] = field(default_factory=tuple)
    consecutive_heavy_pairs: int = 0
    shell_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diversified ranking schedule."""
        return {
            "ordered_candidates": [c.to_dict() for c in self.ordered_candidates],
            "window_size": self.window_size,
            "shell_window_caps": dict(self.shell_window_caps),
            "quota_allocation": self.quota_allocation.to_dict() if self.quota_allocation else None,
            "relaxed_slot_ids": list(self.relaxed_slot_ids),
            "consecutive_heavy_pairs": self.consecutive_heavy_pairs,
            "shell_counts": dict(self.shell_counts),
        }
