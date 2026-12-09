"""Offline evaluator for NDCG@k, MRR, and shell Shannon diversity with empty-positive safety."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Mapping, Sequence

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


def compute_ndcg_at_k(
    ranked_slot_ids: Sequence[str],
    relevance_labels: Mapping[str, float],
    k: int,
) -> float | None:
    """Compute NDCG@k, returning None when ground truth contains no positive relevance."""
    if k <= 0:
        raise EvalError(f"k must be positive, got {k}")
    positives = sorted((float(v) for v in relevance_labels.values() if float(v) > 0.0), reverse=True)
    if not positives:
        return None
    if not ranked_slot_ids:
        return 0.0

    idcg = sum((2.0 ** rel - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(positives[:k]))
    if idcg <= 0.0:
        return None

    dcg = 0.0
    for idx, slot_id in enumerate(ranked_slot_ids[:k]):
        rel = max(0.0, float(relevance_labels.get(slot_id, 0.0)))
        if rel > 0.0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 2.0)
    return dcg / idcg


def compute_mrr(
    ranked_slot_ids: Sequence[str],
    relevance_labels: Mapping[str, float],
) -> float | None:
    """Compute Mean Reciprocal Rank, returning None when ground truth has zero positives."""
    has_positive = any(float(v) > 0.0 for v in relevance_labels.values())
    if not has_positive:
        return None
    for idx, slot_id in enumerate(ranked_slot_ids, start=1):
        if float(relevance_labels.get(slot_id, 0.0)) > 0.0:
            return 1.0 / float(idx)
    return 0.0


def compute_shannon_diversity(shell_types: Sequence[str]) -> tuple[float, float]:
    """Compute Shannon diversity entropy H = -sum(p ln p) and normalized evenness H / ln(S)."""
    if not shell_types:
        return 0.0, 0.0
    counts = Counter(shell_types)
    total = len(shell_types)
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / total
        if p > 0.0:
            entropy -= p * math.log(p)
    unique_shells = len(counts)
    evenness = entropy / math.log(unique_shells) if unique_shells > 1 else 0.0
    return entropy, evenness


class LaneRankingEvalService:
    """Evaluates ranked lane recommendations across relevance and shell-diversity metrics."""

    def parse_case(self, raw_case: Mapping[str, Any]) -> EvalCaseInput:
        """Validate and parse one evaluation query dict."""
        if not isinstance(raw_case, Mapping):
            raise EvalError("Evaluation case must be a mapping")
        query_id = str(raw_case.get("query_id") or "").strip()
        if not query_id:
            raise EvalError("Evaluation case query_id is required")

        raw_slots = raw_case.get("ranked_slot_ids")
        if raw_slots is None or not isinstance(raw_slots, list):
            raise EvalError(f"Case {query_id} ranked_slot_ids must be a list")
        raw_shells = raw_case.get("ranked_shell_types")
        if raw_shells is None:
            raw_shells = ["1x"] * len(raw_slots)
        if not isinstance(raw_shells, list) or len(raw_shells) != len(raw_slots):
            raise EvalError(f"Case {query_id} ranked_shell_types length must match ranked_slot_ids")

        raw_rel = raw_case.get("relevance_labels")
        if raw_rel is None or not isinstance(raw_rel, Mapping):
            raise EvalError(f"Case {query_id} relevance_labels must be a mapping")
        rel_map: dict[str, float] = {}
        for slot, val in raw_rel.items():
            fval = float(val)
            if not math.isfinite(fval):
                raise EvalError(f"Non-finite relevance label for {query_id}.{slot}")
            rel_map[str(slot)] = fval

        return EvalCaseInput(
            query_id=query_id,
            ranked_slot_ids=tuple(str(s) for s in raw_slots),
            ranked_shell_types=tuple(str(s) for s in raw_shells),
            relevance_labels=rel_map,
        )

    def evaluate_case(self, case: EvalCaseInput, k: int = 3) -> EvalCaseMetrics:
        """Evaluate a single query case and assign its explicit diagnostic bucket."""
        pos_count = sum(1 for v in case.relevance_labels.values() if v > 0.0)
        pred_count = len(case.ranked_slot_ids)
        entropy, evenness = compute_shannon_diversity(case.ranked_shell_types)

        if pos_count == 0:
            return EvalCaseMetrics(
                query_id=case.query_id,
                bucket=BUCKET_EMPTY_RELEVANT,
                ndcg_at_k=None,
                mrr=None,
                shannon_entropy=entropy,
                normalized_evenness=evenness,
                positive_ground_truth_count=0,
                prediction_count=pred_count,
            )

        if pred_count == 0:
            return EvalCaseMetrics(
                query_id=case.query_id,
                bucket=BUCKET_EMPTY_PREDICTIONS,
                ndcg_at_k=0.0,
                mrr=0.0,
                shannon_entropy=0.0,
                normalized_evenness=0.0,
                positive_ground_truth_count=pos_count,
                prediction_count=0,
            )

        ndcg = compute_ndcg_at_k(case.ranked_slot_ids, case.relevance_labels, k=k)
        mrr = compute_mrr(case.ranked_slot_ids, case.relevance_labels)
        pred_hits = sum(1 for sid in case.ranked_slot_ids if case.relevance_labels.get(sid, 0.0) > 0.0)
        bucket = BUCKET_EVALUATED if pred_hits > 0 else BUCKET_ALL_NEGATIVE

        return EvalCaseMetrics(
            query_id=case.query_id,
            bucket=bucket,
            ndcg_at_k=ndcg,
            mrr=mrr,
            shannon_entropy=entropy,
            normalized_evenness=evenness,
            positive_ground_truth_count=pos_count,
            prediction_count=pred_count,
        )

    def evaluate_suite(self, raw_cases: Sequence[Mapping[str, Any]], k: int = 3) -> EvalSuiteReport:
        """Evaluate a suite of ranking cases without division-by-zero on empty/negative buckets."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise EvalError(f"k must be a positive integer, got {k!r}")
        if not isinstance(raw_cases, Sequence) or isinstance(raw_cases, (str, bytes)):
            raise EvalError("cases must be a list of case objects")

        parsed = [self.parse_case(item) for item in raw_cases]
        results = [self.evaluate_case(case, k=k) for case in parsed]

        buckets: Counter[str] = Counter(res.bucket for res in results)
        ndcg_vals = [res.ndcg_at_k for res in results if res.ndcg_at_k is not None]
        mrr_vals = [res.mrr for res in results if res.mrr is not None]

        mean_ndcg = sum(ndcg_vals) / len(ndcg_vals) if ndcg_vals else 0.0
        mean_mrr = sum(mrr_vals) / len(mrr_vals) if mrr_vals else 0.0
        mean_entropy = sum(r.shannon_entropy for r in results) / len(results) if results else 0.0
        mean_evenness = sum(r.normalized_evenness for r in results) / len(results) if results else 0.0

        return EvalSuiteReport(
            k=k,
            total_queries=len(results),
            evaluated_queries=len(ndcg_vals),
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_shannon_entropy=mean_entropy,
            mean_normalized_evenness=mean_evenness,
            bucket_counts=dict(sorted(buckets.items())),
            cases=tuple(results),
        )
