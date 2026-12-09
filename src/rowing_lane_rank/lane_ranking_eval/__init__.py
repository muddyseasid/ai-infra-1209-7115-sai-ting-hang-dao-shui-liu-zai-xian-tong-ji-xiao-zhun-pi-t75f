"""Offline ranking evaluation (NDCG@k, MRR, Shannon diversity) with safe empty-positive buckets."""

from __future__ import annotations

from .contracts import (
    BUCKET_ALL_NEGATIVE,
    BUCKET_EMPTY_PREDICTIONS,
    BUCKET_EMPTY_RELEVANT,
    BUCKET_EVALUATED,
    EvalCaseInput,
    EvalCaseMetrics,
    EvalError,
    EvalSuiteReport,
)
from .service import (
    LaneRankingEvalService,
    compute_mrr,
    compute_ndcg_at_k,
    compute_shannon_diversity,
)

__all__ = [
    "BUCKET_EVALUATED",
    "BUCKET_EMPTY_RELEVANT",
    "BUCKET_EMPTY_PREDICTIONS",
    "BUCKET_ALL_NEGATIVE",
    "EvalError",
    "EvalCaseInput",
    "EvalCaseMetrics",
    "EvalSuiteReport",
    "compute_ndcg_at_k",
    "compute_mrr",
    "compute_shannon_diversity",
    "LaneRankingEvalService",
]
