"""Unit tests for lane_ranking_eval offline ranking and diversity metrics."""

from __future__ import annotations

import math
import unittest

from rowing_lane_rank.lane_ranking_eval import (
    BUCKET_ALL_NEGATIVE,
    BUCKET_EMPTY_PREDICTIONS,
    BUCKET_EMPTY_RELEVANT,
    BUCKET_EVALUATED,
    EvalError,
    LaneRankingEvalService,
    compute_mrr,
    compute_ndcg_at_k,
    compute_shannon_diversity,
)


class TestLaneRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = LaneRankingEvalService()

    def test_perfect_ranking_yields_ndcg_and_mrr_one(self) -> None:
        ndcg = compute_ndcg_at_k(["A", "B", "C"], {"A": 3.0, "B": 2.0, "C": 1.0}, k=3)
        mrr = compute_mrr(["A", "B", "C"], {"A": 3.0, "B": 2.0, "C": 1.0})
        self.assertAlmostEqual(ndcg or 0.0, 1.0, places=12)
        self.assertAlmostEqual(mrr or 0.0, 1.0, places=12)

    def test_empty_relevant_set_returns_none_without_zero_division(self) -> None:
        self.assertIsNone(compute_ndcg_at_k(["A", "B"], {"A": 0.0, "B": 0.0}, k=2))
        self.assertIsNone(compute_mrr(["A", "B"], {"A": 0.0, "B": 0.0}))

        report = self.service.evaluate_suite(
            [
                {
                    "query_id": "Q-NO-POS",
                    "ranked_slot_ids": ["A", "B"],
                    "ranked_shell_types": ["1x", "2x"],
                    "relevance_labels": {"A": 0.0, "B": 0.0},
                }
            ],
            k=2,
        )
        self.assertEqual(report.evaluated_queries, 0)
        self.assertEqual(report.mean_ndcg_at_k, 0.0)
        self.assertEqual(report.bucket_counts.get(BUCKET_EMPTY_RELEVANT), 1)

    def test_all_negative_predictions_bucketed_safely(self) -> None:
        report = self.service.evaluate_suite(
            [
                {
                    "query_id": "Q-ALL-NEG",
                    "ranked_slot_ids": ["X", "Y"],
                    "ranked_shell_types": ["8+", "8+"],
                    "relevance_labels": {"Z": 2.0, "X": 0.0, "Y": 0.0},
                }
            ],
            k=2,
        )
        self.assertEqual(report.bucket_counts.get(BUCKET_ALL_NEGATIVE), 1)
        self.assertEqual(report.cases[0].ndcg_at_k, 0.0)
        self.assertEqual(report.cases[0].mrr, 0.0)

    def test_empty_predictions_bucketed_safely(self) -> None:
        report = self.service.evaluate_suite(
            [
                {
                    "query_id": "Q-EMPTY-PRED",
                    "ranked_slot_ids": [],
                    "ranked_shell_types": [],
                    "relevance_labels": {"L1": 3.0},
                }
            ],
            k=3,
        )
        self.assertEqual(report.bucket_counts.get(BUCKET_EMPTY_PREDICTIONS), 1)
        self.assertEqual(report.cases[0].ndcg_at_k, 0.0)
        self.assertEqual(report.cases[0].shannon_entropy, 0.0)

    def test_shannon_diversity_uniform_vs_monoculture(self) -> None:
        h_mono, e_mono = compute_shannon_diversity(["8+", "8+", "8+", "8+"])
        self.assertEqual(h_mono, 0.0)
        self.assertEqual(e_mono, 0.0)

        h_uni, e_uni = compute_shannon_diversity(["1x", "2x", "4x", "8+"])
        self.assertAlmostEqual(h_uni, math.log(4), places=12)
        self.assertAlmostEqual(e_uni, 1.0, places=12)

    def test_mixed_suite_excludes_empty_relevant_from_evaluated_denominator(self) -> None:
        report = self.service.evaluate_suite(
            [
                {
                    "query_id": "Q1",
                    "ranked_slot_ids": ["A", "B"],
                    "ranked_shell_types": ["1x", "2x"],
                    "relevance_labels": {"A": 2.0, "B": 0.0},
                },
                {
                    "query_id": "Q2",
                    "ranked_slot_ids": ["A"],
                    "ranked_shell_types": ["1x"],
                    "relevance_labels": {"A": 0.0},
                },
            ],
            k=2,
        )
        self.assertEqual(report.total_queries, 2)
        self.assertEqual(report.evaluated_queries, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=12)
        self.assertEqual(report.bucket_counts[BUCKET_EVALUATED], 1)
        self.assertEqual(report.bucket_counts[BUCKET_EMPTY_RELEVANT], 1)

    def test_invalid_k_or_mismatched_shell_lengths_raise(self) -> None:
        with self.assertRaises(EvalError):
            self.service.evaluate_suite([], k=0)
        with self.assertRaises(EvalError):
            self.service.evaluate_suite(
                [
                    {
                        "query_id": "Q-BAD",
                        "ranked_slot_ids": ["A", "B"],
                        "ranked_shell_types": ["1x"],
                        "relevance_labels": {"A": 1.0},
                    }
                ],
                k=2,
            )


if __name__ == "__main__":
    unittest.main()
