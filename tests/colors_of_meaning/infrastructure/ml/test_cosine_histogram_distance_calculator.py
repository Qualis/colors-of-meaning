from typing import List, Tuple

import numpy as np
import pytest

from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
    PreparedCosineReferences,
    PreparedCosineSearch,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument

DEFAULT_SMOOTHING_EPSILON = 1e-8
CLOSED_FORM_PRECISION = 64 * float(np.finfo(np.float64).eps)
SWAMPING_SMOOTHING_EPSILON = 1e100
MATRIX_BINS = 16
HUGE_SMOOTHING_EPSILON = 1e160
MISMATCHED_BINS_MESSAGE = "Documents must have the same number of bins"


def _disjoint_documents() -> Tuple[ColoredDocument, ColoredDocument]:
    first = ColoredDocument(histogram=np.array([1.0, 0.0], dtype=np.float64))
    second = ColoredDocument(histogram=np.array([0.0, 1.0], dtype=np.float64))
    return first, second


def _smoothed_disjoint_cosine_similarity(smoothing_epsilon: float) -> float:
    shared_mass = 2 * smoothing_epsilon * (1 + smoothing_epsilon)
    squared_norm = (1 + smoothing_epsilon) ** 2 + smoothing_epsilon**2
    return shared_mass / squared_norm


class TestCosineHistogramDistanceCalculator:
    def test_should_return_zero_distance_for_identical_histograms(self) -> None:
        calculator = CosineHistogramDistanceCalculator()
        histogram = np.array([0.5, 0.5], dtype=np.float64)
        doc1 = ColoredDocument(histogram=histogram.copy())
        doc2 = ColoredDocument(histogram=histogram.copy())

        distance = calculator.compute_distance(doc1, doc2)

        assert distance < 1e-10

    def test_should_return_the_smoothed_cosine_distance_when_histograms_share_no_colour(self) -> None:
        calculator = CosineHistogramDistanceCalculator()

        distance = calculator.compute_distance(*_disjoint_documents())

        assert distance == pytest.approx(
            1.0 - _smoothed_disjoint_cosine_similarity(DEFAULT_SMOOTHING_EPSILON), abs=CLOSED_FORM_PRECISION
        )

    def test_should_return_zero_when_the_smoothing_swamps_the_histograms(self) -> None:
        calculator = CosineHistogramDistanceCalculator(smoothing_epsilon=SWAMPING_SMOOTHING_EPSILON)

        distance = calculator.compute_distance(*_disjoint_documents())

        assert distance == 0.0

    def test_should_raise_error_when_bins_mismatch(self) -> None:
        calculator = CosineHistogramDistanceCalculator()
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.33, 0.33, 0.34], dtype=np.float64))

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            calculator.compute_distance(doc1, doc2)

    def test_should_return_metric_name(self) -> None:
        calculator = CosineHistogramDistanceCalculator()

        name = calculator.metric_name()

        assert name == "cosine"


def _documents(rows) -> List[ColoredDocument]:
    return [ColoredDocument(histogram=np.asarray(row, dtype=np.float64)) for row in rows]


def _sparse_documents(seed: int, count: int) -> List[ColoredDocument]:
    generator = np.random.default_rng(seed)
    rows = np.where(generator.random((count, MATRIX_BINS)) < 0.3, generator.random((count, MATRIX_BINS)), 0.0)
    rows[:, 0] += 0.01
    return _documents(rows / rows.sum(axis=1, keepdims=True))


def _histogram(**masses: float) -> np.ndarray:
    histogram = np.zeros(MATRIX_BINS, dtype=np.float64)
    for bin_name, mass in masses.items():
        histogram[int(bin_name.removeprefix("bin"))] = mass
    return histogram


def _per_pair_matrix(
    calculator: CosineHistogramDistanceCalculator, queries: List[ColoredDocument], references: List[ColoredDocument]
) -> np.ndarray:
    return np.array([[calculator.compute_distance(query, reference) for reference in references] for query in queries])


def _agrees_with_per_pair(queries: List[ColoredDocument], references: List[ColoredDocument]) -> bool:
    calculator = CosineHistogramDistanceCalculator()
    matrix = calculator.compute_distance_matrix(queries, references)
    return bool(np.allclose(matrix, _per_pair_matrix(calculator, queries, references), rtol=1e-9, atol=1e-12))


class TestVectorisedCosineMatrix:
    def test_should_agree_with_the_per_pair_distance_when_documents_are_sparse(self) -> None:
        assert _agrees_with_per_pair(_sparse_documents(seed=1, count=6), _sparse_documents(seed=2, count=9))

    def test_should_agree_with_the_per_pair_distance_when_documents_are_identical(self) -> None:
        documents = _sparse_documents(seed=3, count=5)

        assert _agrees_with_per_pair(documents, documents)

    def test_should_return_the_smoothed_cosine_distance_when_documents_share_no_colour(self) -> None:
        first, second = _disjoint_documents()

        matrix = CosineHistogramDistanceCalculator().compute_distance_matrix([first], [second])

        assert matrix[0, 0] == pytest.approx(
            1.0 - _smoothed_disjoint_cosine_similarity(DEFAULT_SMOOTHING_EPSILON), abs=CLOSED_FORM_PRECISION
        )

    def test_should_return_an_empty_matrix_when_there_are_no_queries(self) -> None:
        matrix = CosineHistogramDistanceCalculator().compute_distance_matrix([], _sparse_documents(seed=4, count=3))

        assert matrix.shape == (0, 3)

    def test_should_return_an_empty_matrix_when_there_are_no_references(self) -> None:
        matrix = CosineHistogramDistanceCalculator().compute_distance_matrix(_sparse_documents(seed=5, count=2), [])

        assert matrix.shape == (2, 0)

    def test_should_give_exactly_equal_distances_when_one_hot_references_sit_on_equally_weighted_query_colours(
        self,
    ) -> None:
        query = _documents([_histogram(bin0=0.5, bin7=0.5)])
        references = _documents([_histogram(bin0=1.0), _histogram(bin7=1.0)])

        row = CosineHistogramDistanceCalculator().compute_distance_matrix(query, references)[0]

        assert row[0] == row[1]

    def test_should_give_exactly_equal_distances_when_references_hold_the_query_colours_in_swapped_proportions(
        self,
    ) -> None:
        query = _documents([_histogram(bin0=0.5, bin8=0.5)])
        references = _documents([_histogram(bin0=0.25, bin8=0.75), _histogram(bin0=0.75, bin8=0.25)])

        row = CosineHistogramDistanceCalculator().compute_distance_matrix(query, references)[0]

        assert row[0] == row[1]

    def test_should_never_return_a_negative_distance_when_documents_are_identical(self) -> None:
        documents = _sparse_documents(seed=3, count=5)

        matrix = CosineHistogramDistanceCalculator().compute_distance_matrix(documents, documents)

        assert matrix.min() >= 0.0

    def test_should_agree_with_the_per_pair_distance_when_the_smoothing_constant_would_overflow_its_square(
        self,
    ) -> None:
        calculator = CosineHistogramDistanceCalculator(smoothing_epsilon=HUGE_SMOOTHING_EPSILON)
        queries, references = _sparse_documents(seed=6, count=3), _sparse_documents(seed=7, count=4)

        matrix = calculator.compute_distance_matrix(queries, references)

        assert np.allclose(matrix, _per_pair_matrix(calculator, queries, references), rtol=1e-9, atol=1e-12)

    def test_should_reject_references_of_mixed_bin_counts_when_computing_a_matrix(self) -> None:
        references = _documents([[0.5, 0.5], [0.25, 0.25, 0.5]])

        with pytest.raises(ValueError, match=MISMATCHED_BINS_MESSAGE):
            CosineHistogramDistanceCalculator().compute_distance_matrix(_documents([[0.5, 0.5]]), references)

    def test_should_reject_a_query_with_another_bin_count_when_computing_a_matrix(self) -> None:
        with pytest.raises(ValueError, match=MISMATCHED_BINS_MESSAGE):
            CosineHistogramDistanceCalculator().compute_distance_matrix(
                _documents([[0.25, 0.25, 0.5]]), _documents([[0.5, 0.5]])
            )


class TestPreparedCosineSearch:
    def test_should_prepare_a_cosine_search_when_indexing_references(self) -> None:
        search = CosineHistogramDistanceCalculator().index_references(_sparse_documents(seed=6, count=3))

        assert isinstance(search, PreparedCosineSearch)

    def test_should_reproduce_each_matrix_row_bit_for_bit_when_scoring_a_query(self) -> None:
        calculator = CosineHistogramDistanceCalculator()
        queries, references = _sparse_documents(seed=7, count=6), _sparse_documents(seed=8, count=25)
        prepared = PreparedCosineReferences(references, calculator.smoothing_epsilon)

        rows = np.array([prepared.distances_to(query) for query in queries])

        assert np.array_equal(rows, calculator.compute_distance_matrix(queries, references))

    def test_should_reject_a_query_with_another_bin_count_when_searching(self) -> None:
        search = CosineHistogramDistanceCalculator().index_references(_documents([[0.5, 0.5]]))

        with pytest.raises(ValueError, match=MISMATCHED_BINS_MESSAGE):
            search.nearest(ColoredDocument(histogram=np.array([0.25, 0.25, 0.5])), k=1)

    def test_should_reject_references_of_mixed_bin_counts_when_indexing(self) -> None:
        with pytest.raises(ValueError, match=MISMATCHED_BINS_MESSAGE):
            CosineHistogramDistanceCalculator().index_references(_documents([[0.5, 0.5], [0.25, 0.25, 0.5]]))
