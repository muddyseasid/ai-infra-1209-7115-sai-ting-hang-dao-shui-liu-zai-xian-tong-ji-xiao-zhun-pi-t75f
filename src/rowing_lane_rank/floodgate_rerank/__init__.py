"""Half-open floodgate window filtering, calm proximity decay, and batch-invariant reranking."""

from __future__ import annotations

from .contracts import (
    BatchRerankItem,
    FloodgateReject,
    FloodgateRerankError,
    FloodgateRerankResult,
    FloodgateWindow,
    RerankCandidate,
    RerankedSlot,
)
from .service import (
    FloodgateRerankService,
    merge_half_open_windows,
    overlaps_half_open,
    parse_floodgate_windows,
)

__all__ = [
    "FloodgateRerankError",
    "FloodgateWindow",
    "RerankCandidate",
    "RerankedSlot",
    "FloodgateReject",
    "FloodgateRerankResult",
    "BatchRerankItem",
    "overlaps_half_open",
    "parse_floodgate_windows",
    "merge_half_open_windows",
    "FloodgateRerankService",
]
