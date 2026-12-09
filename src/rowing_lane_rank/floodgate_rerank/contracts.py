"""Data contracts for half-open floodgate discharge control and batch-invariant reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class FloodgateRerankError(ValueError):
    """Raised when floodgate windows or batch rerank inputs are invalid."""


@dataclass(frozen=True, slots=True)
class FloodgateWindow:
    """Strict half-open floodgate discharge control window [start_epoch_min, end_epoch_min)."""

    window_id: str
    gate_name: str
    start_epoch_min: int
    end_epoch_min: int
    start_iso: str
    end_iso: str
    discharge_cms: float
    severity: str = "MODERATE"

    def to_dict(self) -> dict[str, Any]:
        """Serialize floodgate window."""
        return {
            "window_id": self.window_id,
            "gate_name": self.gate_name,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "discharge_cms": self.discharge_cms,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """Candidate slot entering floodgate safety filtering and calm-water decay reranking."""

    slot_id: str
    lane_code: str
    shell_type: str
    base_score: float
    start_epoch_min: int
    end_epoch_min: int
    is_valid: bool = True


@dataclass(frozen=True, slots=True)
class RerankedSlot:
    """Surviving slot weighted by calm-water proximity decay."""

    slot_id: str
    lane_code: str
    shell_type: str
    base_score: float
    calm_decay_weight: float
    final_score: float
    nearest_gate_gap_min: int | None
    start_epoch_min: int
    end_epoch_min: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize reranked slot."""
        return {
            "slot_id": self.slot_id,
            "lane_code": self.lane_code,
            "shell_type": self.shell_type,
            "base_score": self.base_score,
            "calm_decay_weight": self.calm_decay_weight,
            "final_score": self.final_score,
            "nearest_gate_gap_min": self.nearest_gate_gap_min,
            "start_epoch_min": self.start_epoch_min,
            "end_epoch_min": self.end_epoch_min,
        }


@dataclass(frozen=True, slots=True)
class FloodgateReject:
    """Slot blocked by a half-open floodgate discharge window."""

    slot_id: str
    window_id: str
    reason_code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize blocked slot reason."""
        return {
            "slot_id": self.slot_id,
            "window_id": self.window_id,
            "reason_code": self.reason_code,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class FloodgateRerankResult:
    """Reranking outcome with half-open floodgate rejections and calm-decay telemetry."""

    request_id: str
    config_hash: str
    reranked_slots: tuple[RerankedSlot, ...]
    blocked_slots: tuple[FloodgateReject, ...]
    total_blocked_minutes: int
    quarantined_windows: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize floodgate rerank result."""
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "reranked_slots": [s.to_dict() for s in self.reranked_slots],
            "blocked_slots": [b.to_dict() for b in self.blocked_slots],
            "total_blocked_minutes": self.total_blocked_minutes,
            "quarantined_windows": list(self.quarantined_windows),
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True, slots=True)
class BatchRerankItem:
    """Single request element inside a mixed-length padded rerank batch."""

    request_id: str
    candidates: tuple[RerankCandidate, ...]
