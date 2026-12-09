"""Data contracts for offline lane ranking quality and shell diversity evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

BUCKET_EVALUATED = "EVALUATED"
BUCKET_EMPTY_RELEVANT = "EMPTY_RELEVANT_SET"
BUCKET_EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"
BUCKET_ALL_NEGATIVE = "ALL_NEGATIVE_BUCKET"


class EvalError(ValueError):
    """Raised when evaluation query configurations are malformed."""


@dataclass(frozen=True, slots=True)
class EvalCaseInput:
    """Single query evaluation input containing ranked slots, shell types, and relevance grades."""

    query_id: str
    ranked_slot_ids: tuple[str, ...]
    ranked_shell_types: tuple[str, ...]
    relevance_labels: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class EvalCaseMetrics:
    """Per-query ranking and shell diversity measurements with explicit bucket status."""

    query_id: str
    bucket: str
    ndcg_at_k: float | None
    mrr: float | None
    shannon_entropy: float
    normalized_evenness: float
    positive_ground_truth_count: int
    prediction_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize case metrics."""
        return {
            "query_id": self.query_id,
            "bucket": self.bucket,
            "ndcg_at_k": self.ndcg_at_k,
            "mrr": self.mrr,
            "shannon_entropy": self.shannon_entropy,
            "normalized_evenness": self.normalized_evenness,
            "positive_ground_truth_count": self.positive_ground_truth_count,
            "prediction_count": self.prediction_count,
        }


@dataclass(frozen=True, slots=True)
class EvalSuiteReport:
    """Aggregated evaluation report across queries with zero-division-safe bucket counts."""

    k: int
    total_queries: int
    evaluated_queries: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_shannon_entropy: float
    mean_normalized_evenness: float
    bucket_counts: dict[str, int] = field(default_factory=dict)
    cases: tuple[EvalCaseMetrics, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation suite report."""
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "evaluated_queries": self.evaluated_queries,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "mean_mrr": self.mean_mrr,
            "mean_shannon_entropy": self.mean_shannon_entropy,
            "mean_normalized_evenness": self.mean_normalized_evenness,
            "bucket_counts": dict(self.bucket_counts),
            "cases": [c.to_dict() for c in self.cases],
        }
