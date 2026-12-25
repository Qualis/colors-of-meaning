from typing import Dict, List, Tuple

import pytest
from hypothesis import example, given

from colors_of_meaning.infrastructure.evaluation.sklearn_metrics_calculator import (
    SklearnMetricsCalculator,
)
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from tests.colors_of_meaning.property_strategies import (
    RankedResults,
    RetrievalCase,
    recall_depths,
    retrieval_cases,
)

NDCG_ROUNDING_BOUND = 1e-13
MRR_SUMMATION_ORDER_BOUND = 1e-12


def _sample(text: str, label: int) -> EvaluationSample:
    return EvaluationSample(text=text, label=label, split="test")


def _labelled(label: int) -> EvaluationSample:
    return _sample(f"label {label}", label)


NO_RESULTS_CASES = [(_labelled(0), [])]
RELEVANT_THIRD_CASES = [(_labelled(0), [(_labelled(1), 0.1), (_labelled(1), 0.2), (_labelled(0), 0.3)])]
TIED_DISTANCE_CASES = [
    (_labelled(0), [(_labelled(1), 0.5), (_labelled(0), 0.5)]),
    (_labelled(1), [(_labelled(1), 0.1), (_labelled(1), 0.1), (_labelled(0), 0.1)]),
]
PERFECT_RANKING_CASES = [
    (_labelled(2), [(_labelled(2), 0.1), (_labelled(2), 0.2), (_labelled(2), 0.3), (_labelled(3), 0.4)]),
]


def _queries_and_results(cases: List[RetrievalCase]) -> Tuple[List[EvaluationSample], List[RankedResults]]:
    return [query for query, _ in cases], [results for _, results in cases]


def _has_relevant_result_in_top_k(case: RetrievalCase, k: int) -> bool:
    query, results = case
    return query.label in [sample.label for sample, _ in results[:k]]


def _share_of_queries_with_a_relevant_result_in_top_k(cases: List[RetrievalCase], k: int) -> float:
    return sum(1 for case in cases if _has_relevant_result_in_top_k(case, k)) / len(cases)


def _independently_counted_recall_at_k(cases: List[RetrievalCase], k_values: List[int]) -> Dict[int, float]:
    return {k: _share_of_queries_with_a_relevant_result_in_top_k(cases, k) for k in k_values}


def _reciprocal_rank_of_the_first_relevant_result(case: RetrievalCase) -> float:
    query, results = case
    relevant_positions = [position for position, (sample, _) in enumerate(results) if sample.label == query.label]
    return 1.0 / (relevant_positions[0] + 1) if relevant_positions else 0.0


def _independently_averaged_reciprocal_rank(cases: List[RetrievalCase]) -> float:
    return sum(_reciprocal_rank_of_the_first_relevant_result(case) for case in cases) / len(cases)


class TestSklearnMetricsCalculator:
    @pytest.fixture
    def calculator(self) -> SklearnMetricsCalculator:
        return SklearnMetricsCalculator()

    def test_should_calculate_perfect_accuracy(self, calculator: SklearnMetricsCalculator) -> None:
        y_true = [0, 1, 2, 0, 1]
        y_pred = [0, 1, 2, 0, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred)

        assert result.accuracy == 1.0

    def test_should_calculate_zero_accuracy(self, calculator: SklearnMetricsCalculator) -> None:
        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred)

        assert result.accuracy == 0.0

    def test_should_calculate_macro_f1_score(self, calculator: SklearnMetricsCalculator) -> None:
        y_true = [0, 1, 2, 0, 1]
        y_pred = [0, 1, 2, 0, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred)

        assert result.macro_f1 == 1.0

    def test_should_include_bits_per_token_when_provided(self, calculator: SklearnMetricsCalculator) -> None:
        y_true = [0, 1]
        y_pred = [0, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred, bits_per_token=12.0)

        assert result.bits_per_token == 12.0

    def test_should_have_none_bits_per_token_when_not_provided(self, calculator: SklearnMetricsCalculator) -> None:
        y_true = [0, 1]
        y_pred = [0, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred)

        assert result.bits_per_token is None

    def test_should_compute_recall_at_k_for_single_relevant_label(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_labels = [5]
        retrieved_labels = [3, 5, 7, 9]

        recall = calculator.compute_recall_at_k(relevant_labels, retrieved_labels)

        assert recall == 1.0

    def test_should_compute_zero_recall_when_relevant_not_in_retrieved(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        relevant_labels = [5]
        retrieved_labels = [1, 2, 3, 4]

        recall = calculator.compute_recall_at_k(relevant_labels, retrieved_labels)

        assert recall == 0.0

    def test_should_return_zero_recall_for_empty_relevant_labels(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_labels = []
        retrieved_labels = [1, 2, 3]

        recall = calculator.compute_recall_at_k(relevant_labels, retrieved_labels)

        assert recall == 0.0

    def test_should_compute_reciprocal_rank_for_first_position(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_label = 5
        retrieved_labels = [5, 3, 7, 9]

        rr = calculator.compute_reciprocal_rank(relevant_label, retrieved_labels)

        assert rr == 1.0

    def test_should_compute_reciprocal_rank_for_second_position(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_label = 5
        retrieved_labels = [3, 5, 7, 9]

        rr = calculator.compute_reciprocal_rank(relevant_label, retrieved_labels)

        assert rr == 0.5

    def test_should_compute_reciprocal_rank_for_third_position(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_label = 5
        retrieved_labels = [3, 7, 5, 9]

        rr = calculator.compute_reciprocal_rank(relevant_label, retrieved_labels)

        assert rr == pytest.approx(1.0 / 3.0)

    def test_should_return_zero_reciprocal_rank_when_not_found(self, calculator: SklearnMetricsCalculator) -> None:
        relevant_label = 5
        retrieved_labels = [1, 2, 3, 4]

        rr = calculator.compute_reciprocal_rank(relevant_label, retrieved_labels)

        assert rr == 0.0

    def test_should_calculate_retrieval_metrics_with_queries(self, calculator: SklearnMetricsCalculator) -> None:
        queries = [
            EvaluationSample(text="query1", label=0, split="test"),
            EvaluationSample(text="query2", label=1, split="test"),
        ]
        search_results = [
            [(EvaluationSample(text="result1", label=0, split="test"), 0.1)],
            [(EvaluationSample(text="result2", label=1, split="test"), 0.2)],
        ]
        k_values = [1, 5]

        result = calculator.calculate_retrieval_metrics(queries, search_results, k_values)

        assert result.mrr == 1.0

    def test_should_calculate_zero_mrr_when_no_relevant_results(self, calculator: SklearnMetricsCalculator) -> None:
        queries = [
            EvaluationSample(text="query1", label=0, split="test"),
        ]
        search_results = [
            [(EvaluationSample(text="result1", label=1, split="test"), 0.1)],
        ]
        k_values = [1]

        result = calculator.calculate_retrieval_metrics(queries, search_results, k_values)

        assert result.mrr == 0.0

    def test_should_report_recall_for_every_requested_k_when_several_k_values_are_given(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [
            EvaluationSample(text="query1", label=0, split="test"),
        ]
        search_results = [
            [
                (EvaluationSample(text="result1", label=0, split="test"), 0.1),
                (EvaluationSample(text="result2", label=1, split="test"), 0.2),
            ],
        ]
        k_values = [1, 2, 5]

        result = calculator.calculate_retrieval_metrics(queries, search_results, k_values)

        assert result.recall_at_k == {1: 1.0, 2: 1.0, 5: 1.0}

    def test_should_average_the_per_class_f1_scores_when_one_class_is_never_predicted(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        result = calculator.calculate_classification_metrics([0, 0, 0, 1], [0, 0, 0, 0])

        assert result.macro_f1 == pytest.approx(3.0 / 7.0, abs=1e-12)

    def test_should_score_zero_macro_f1_when_no_prediction_is_correct(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]

        result = calculator.calculate_classification_metrics(y_true, y_pred)

        assert result.macro_f1 == 0.0

    def test_should_leave_recall_and_mrr_empty_when_classification_metrics_are_calculated(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        result = calculator.calculate_classification_metrics([0, 1, 2], [0, 1, 2])

        assert (result.recall_at_k, result.mrr) == ({}, 0.0)

    def test_should_return_the_share_of_relevant_labels_retrieved_when_several_labels_are_relevant(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        recall = calculator.compute_recall_at_k([1, 2], [1, 3])

        assert recall == 0.5

    def test_should_report_zero_recall_at_every_k_when_there_are_no_queries(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        result = calculator.calculate_retrieval_metrics([], [], [1, 5])

        assert result.recall_at_k == {1: 0.0, 5: 0.0}

    def test_should_report_zero_mrr_when_there_are_no_queries(self, calculator: SklearnMetricsCalculator) -> None:
        result = calculator.calculate_retrieval_metrics([], [], [1])

        assert result.mrr == 0.0

    def test_should_leave_accuracy_and_macro_f1_at_zero_when_retrieval_metrics_are_calculated(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries, search_results = _queries_and_results(PERFECT_RANKING_CASES)

        result = calculator.calculate_retrieval_metrics(queries, search_results, [1])

        assert (result.accuracy, result.macro_f1) == (0.0, 0.0)

    def test_should_include_bits_per_token_in_retrieval_metrics_when_provided(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries, search_results = _queries_and_results(PERFECT_RANKING_CASES)

        result = calculator.calculate_retrieval_metrics(queries, search_results, [1], bits_per_token=12.0)

        assert result.bits_per_token == 12.0

    def test_should_raise_value_error_when_retrieval_metrics_are_given_a_query_without_results(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [_labelled(0), _labelled(1)]
        search_results = [[(_labelled(0), 0.1), (_labelled(1), 0.2)]]

        with pytest.raises(ValueError, match=r"zip\(\)"):
            calculator.calculate_retrieval_metrics(queries, search_results, [1])

    def test_should_raise_value_error_when_ndcg_is_given_results_without_a_query(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [_labelled(0)]
        search_results = [
            [(_labelled(0), 0.1), (_labelled(1), 0.2)],
            [(_labelled(1), 0.1), (_labelled(0), 0.2)],
        ]

        with pytest.raises(ValueError, match=r"zip\(\)"):
            calculator.calculate_ndcg_at_k(queries, search_results, [2])

    def test_should_compute_perfect_ndcg_when_relevant_is_ranked_first(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [_sample("q", 0)]
        search_results = [[(_sample("r0", 0), 0.1), (_sample("r1", 1), 0.2)]]

        ndcg = calculator.calculate_ndcg_at_k(queries, search_results, [2])

        assert ndcg[2] == 1.0

    def test_should_penalise_ndcg_when_relevant_is_ranked_second(self, calculator: SklearnMetricsCalculator) -> None:
        queries = [_sample("q", 0)]
        search_results = [[(_sample("r0", 1), 0.1), (_sample("r1", 0), 0.2)]]

        ndcg = calculator.calculate_ndcg_at_k(queries, search_results, [2])

        assert ndcg[2] == pytest.approx(0.63093, abs=1e-4)

    def test_should_cut_the_ranking_at_k_when_the_relevant_result_is_ranked_below_k(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [_sample("q", 0)]
        search_results = [[(_sample("r0", 1), 0.1), (_sample("r1", 1), 0.2), (_sample("r2", 0), 0.3)]]

        ndcg = calculator.calculate_ndcg_at_k(queries, search_results, [2, 3])

        assert ndcg == pytest.approx({2: 0.0, 3: 0.5}, abs=1e-12)

    def test_should_return_zero_ndcg_when_rankings_have_fewer_than_two_documents(
        self, calculator: SklearnMetricsCalculator
    ) -> None:
        queries = [_sample("q", 0)]
        search_results = [[(_sample("r0", 0), 0.1)]]

        ndcg = calculator.calculate_ndcg_at_k(queries, search_results, [1])

        assert ndcg[1] == 0.0

    def test_should_return_zero_ndcg_when_there_are_no_queries(self, calculator: SklearnMetricsCalculator) -> None:
        ndcg = calculator.calculate_ndcg_at_k([], [], [5])

        assert ndcg[5] == 0.0


class TestRetrievalMetricProperties:
    @given(retrieval_cases, recall_depths)
    @example(cases=NO_RESULTS_CASES, k_values=[1, 10])
    @example(cases=RELEVANT_THIRD_CASES, k_values=[1, 2, 3, 10])
    @example(cases=TIED_DISTANCE_CASES, k_values=[1, 2])
    def test_should_equal_the_share_of_queries_with_a_relevant_result_in_the_top_k(
        self, cases: List[RetrievalCase], k_values: List[int]
    ) -> None:
        queries, results = _queries_and_results(cases)

        metrics = SklearnMetricsCalculator().calculate_retrieval_metrics(queries, results, k_values)

        assert metrics.recall_at_k == _independently_counted_recall_at_k(cases, k_values)

    @given(retrieval_cases, recall_depths)
    @example(cases=RELEVANT_THIRD_CASES, k_values=[1, 2, 3, 10])
    def test_should_never_lose_recall_when_k_grows(self, cases: List[RetrievalCase], k_values: List[int]) -> None:
        queries, results = _queries_and_results(cases)

        recall_at_k = SklearnMetricsCalculator().calculate_retrieval_metrics(queries, results, k_values).recall_at_k

        in_depth_order = [recall_at_k[k] for k in sorted(k_values)]
        assert in_depth_order == sorted(in_depth_order)

    @given(retrieval_cases)
    @example(cases=NO_RESULTS_CASES)
    @example(cases=RELEVANT_THIRD_CASES)
    @example(cases=TIED_DISTANCE_CASES)
    @example(cases=PERFECT_RANKING_CASES)
    def test_should_average_the_reciprocal_rank_of_each_querys_first_relevant_result(
        self, cases: List[RetrievalCase]
    ) -> None:
        queries, results = _queries_and_results(cases)

        mrr = SklearnMetricsCalculator().calculate_retrieval_metrics(queries, results, [1]).mrr

        assert mrr == pytest.approx(_independently_averaged_reciprocal_rank(cases), abs=MRR_SUMMATION_ORDER_BOUND)

    @given(retrieval_cases, recall_depths)
    @example(cases=PERFECT_RANKING_CASES, k_values=[1, 2, 3, 4, 10])
    @example(cases=TIED_DISTANCE_CASES, k_values=[1, 2, 3])
    @example(cases=NO_RESULTS_CASES, k_values=[1])
    def test_should_keep_every_ndcg_at_k_within_the_unit_interval(
        self, cases: List[RetrievalCase], k_values: List[int]
    ) -> None:
        queries, results = _queries_and_results(cases)

        ndcg_at_k = SklearnMetricsCalculator().calculate_ndcg_at_k(queries, results, k_values)

        assert 0.0 <= min(ndcg_at_k.values()) and max(ndcg_at_k.values()) <= 1.0 + NDCG_ROUNDING_BOUND
