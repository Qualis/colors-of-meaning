import math
import time
from typing import List

import numpy as np
import pytest
from hypothesis import assume, example, given
from scipy.spatial.distance import jensenshannon  # type: ignore

from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import (
    QUERY_CHUNK_SIZE,
    JensenShannonDistanceCalculator,
    PreparedJensenShannonSearch,
    SmoothedHistogramBatch,
    _smoothed_support_values,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from tests.colors_of_meaning.property_strategies import (
    colored_document_batches,
    colored_documents,
    histogram_smoothing_epsilons,
)

BENCHMARK_BINS = 4096
BENCHMARK_QUERIES = 60
BENCHMARK_REFERENCES = 400
MINIMUM_BENCHMARK_SPEEDUP = 20.0
UNSMOOTHED_DISJOINT_DISTANCE = 0.8325546112
DEFAULT_SMOOTHED_DISJOINT_DISTANCE = 0.8325544945
TEN_DECIMAL_REFERENCE_TOLERANCE = 1e-10
PROPERTY_BINS = 16
MAXIMUM_PROPERTY_BATCH = 4
ROOT_LOG_TWO = math.sqrt(math.log(2.0))
FLOAT64_EPSILON = float(np.finfo(np.float64).eps)
ROUNDINGS_PER_BIN = 4
DIVERGENCE_ROUNDING_BOUND = ROUNDINGS_PER_BIN * PROPERTY_BINS * FLOAT64_EPSILON
NEAR_IDENTICAL_BIN_MASS = 0.06268364348677767
ONE_ULP_LIGHTER_BIN_MASS = 0.06268364348677766
SHARED_NEAR_IDENTICAL_TAIL = [0.059745347698334964] + [NEAR_IDENTICAL_BIN_MASS] * (PROPERTY_BINS - 2)
ONE_ULP_APART_FIRST = ColoredDocument(histogram=np.array([NEAR_IDENTICAL_BIN_MASS, *SHARED_NEAR_IDENTICAL_TAIL]))
ONE_ULP_APART_SECOND = ColoredDocument(histogram=np.array([ONE_ULP_LIGHTER_BIN_MASS, *SHARED_NEAR_IDENTICAL_TAIL]))
COLORED_DOCUMENT_ABSOLUTE_SUM_TOLERANCE = 1e-6
MASS_OFFSET = 0.95 * COLORED_DOCUMENT_ABSOLUTE_SUM_TOLERANCE
LIGHT_MASS = 1.0 - MASS_OFFSET
HEAVY_MASS = 1.0 + MASS_OFFSET
HALF_MASS_SMOOTHING_EPSILON = 0.5 / PROPERTY_BINS


def _documents(histograms) -> List[ColoredDocument]:
    return [ColoredDocument(histogram=np.asarray(row, dtype=np.float64)) for row in histograms]


def _per_pair_matrix(
    calculator: JensenShannonDistanceCalculator,
    queries: List[ColoredDocument],
    references: List[ColoredDocument],
) -> np.ndarray:
    return np.array([[calculator.compute_distance(query, reference) for reference in references] for query in queries])


def _one_hot(bin_index: int, num_bins: int = 8) -> np.ndarray:
    histogram = np.zeros(num_bins, dtype=np.float64)
    histogram[bin_index] = 1.0
    return histogram


FIRST_COLOUR_ONLY = ColoredDocument(histogram=_one_hot(0, PROPERTY_BINS))
SECOND_COLOUR_ONLY = ColoredDocument(histogram=_one_hot(1, PROPERTY_BINS))


def _evenly_spread(first_bin: int, stop_bin: int) -> ColoredDocument:
    histogram = np.zeros(PROPERTY_BINS, dtype=np.float64)
    histogram[first_bin:stop_bin] = 1.0 / (stop_bin - first_bin)
    return ColoredDocument(histogram=histogram)


EARLY_COLOURS = _evenly_spread(0, 6)
LATE_COLOURS = _evenly_spread(3, 9)


def _normalised_rows(seed: int, count: int, num_bins: int = 8, density: float = 1.0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    rows = generator.random((count, num_bins))
    if density < 1.0:
        rows = np.where(generator.random((count, num_bins)) < density, rows, 0.0)
        rows[:, 0] = 1.0
    return rows / rows.sum(axis=1, keepdims=True)


def _batch_matches_per_pair(calculator: JensenShannonDistanceCalculator, query_rows, reference_rows) -> bool:
    queries, references = _documents(query_rows), _documents(reference_rows)
    matrix = calculator.compute_distance_matrix(queries, references)
    return bool(np.allclose(matrix, _per_pair_matrix(calculator, queries, references), rtol=1e-9, atol=1e-12))


def _one_hot_corpus(count: int, seed: int) -> List[ColoredDocument]:
    generator = np.random.default_rng(seed)
    bins = generator.integers(0, BENCHMARK_BINS, count)
    return _documents([_one_hot(int(index), BENCHMARK_BINS) for index in bins])


def _elapsed_seconds(action) -> float:
    started_at = time.perf_counter()
    action()
    return time.perf_counter() - started_at


def _scipy_distance_of_smoothed_histograms(
    first: ColoredDocument, second: ColoredDocument, smoothing_epsilon: float
) -> float:
    smoothed_first = first.histogram + smoothing_epsilon
    smoothed_second = second.histogram + smoothing_epsilon
    with np.errstate(invalid="ignore"):
        return float(jensenshannon(smoothed_first / smoothed_first.sum(), smoothed_second / smoothed_second.sum()))


def _largest_squared_gap_between_batch_and_pairs(
    calculator: JensenShannonDistanceCalculator, queries: List[ColoredDocument], references: List[ColoredDocument]
) -> float:
    batched = calculator.compute_distance_matrix(queries, references)
    pairwise = _per_pair_matrix(calculator, queries, references)
    return float(np.max(np.abs(np.square(batched) - np.square(pairwise))))


def _with_mass(documents: List[ColoredDocument], mass: float) -> List[ColoredDocument]:
    return [ColoredDocument(histogram=document.histogram * mass) for document in documents]


class TestJensenShannonDistanceCalculator:
    def test_should_compute_distance_between_documents(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64))

        distance = calculator.compute_distance(doc1, doc2)

        assert isinstance(distance, float)
        assert distance >= 0

    def test_should_return_metric_name(self) -> None:
        calculator = JensenShannonDistanceCalculator()

        name = calculator.metric_name()

        assert name == "jensen_shannon"

    def test_should_raise_error_when_bins_mismatch(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.33, 0.33, 0.34], dtype=np.float64))

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            calculator.compute_distance(doc1, doc2)

    def test_should_use_smoothing_epsilon(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-6)
        doc1 = ColoredDocument(histogram=np.array([1.0, 0.0], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.0, 1.0], dtype=np.float64))

        distance = calculator.compute_distance(doc1, doc2)

        assert isinstance(distance, float)
        assert distance > 0

    def test_should_return_zero_distance_for_identical_documents(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        histogram = np.array([0.5, 0.5], dtype=np.float64)
        doc1 = ColoredDocument(histogram=histogram.copy())
        doc2 = ColoredDocument(histogram=histogram.copy())

        distance = calculator.compute_distance(doc1, doc2)

        assert distance < 1e-10

    def test_should_return_root_log_two_when_unsmoothed_documents_share_no_colour(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=0.0)

        distance = calculator.compute_distance(*_documents([[1.0, 0.0], [0.0, 1.0]]))

        assert distance == pytest.approx(UNSMOOTHED_DISJOINT_DISTANCE, abs=TEN_DECIMAL_REFERENCE_TOLERANCE)

    def test_should_return_the_smoothed_reference_distance_when_default_smoothing_separates_disjoint_documents(
        self,
    ) -> None:
        calculator = JensenShannonDistanceCalculator()

        distance = calculator.compute_distance(*_documents([[1.0, 0.0], [0.0, 1.0]]))

        assert distance == pytest.approx(DEFAULT_SMOOTHED_DISJOINT_DISTANCE, abs=TEN_DECIMAL_REFERENCE_TOLERANCE)

    def test_should_return_zero_when_documents_differ_by_one_ulp_in_a_bin(self) -> None:
        calculator = JensenShannonDistanceCalculator()

        distance = calculator.compute_distance(ONE_ULP_APART_FIRST, ONE_ULP_APART_SECOND)

        assert distance == 0.0


class TestComputeDistanceMatrix:
    def test_should_match_the_per_pair_distance_when_documents_are_one_hot(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)

        assert _batch_matches_per_pair(
            calculator, [_one_hot(index) for index in (0, 3, 7)], [_one_hot(index) for index in (3, 5, 7, 0)]
        )

    def test_should_match_the_per_pair_distance_when_documents_are_dense(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)

        assert _batch_matches_per_pair(calculator, _normalised_rows(1, 5), _normalised_rows(2, 4))

    def test_should_match_the_per_pair_distance_when_supports_partially_overlap(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)

        assert _batch_matches_per_pair(
            calculator, _normalised_rows(3, 5, density=0.4), _normalised_rows(4, 4, density=0.4)
        )

    def test_should_match_the_per_pair_distance_when_supports_are_disjoint(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        queries = np.array([[0.6, 0.4, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]], dtype=np.float64)
        references = np.array([[0.0, 0.0, 0.3, 0.7], [0.0, 0.0, 0.9, 0.1]], dtype=np.float64)

        assert _batch_matches_per_pair(calculator, queries, references)

    def test_should_match_the_per_pair_distance_when_total_mass_differs_between_documents(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)

        assert _batch_matches_per_pair(
            calculator, _normalised_rows(5, 4) * (1.0 + 4e-7), _normalised_rows(6, 3) * (1.0 - 4e-7)
        )

    def test_should_match_the_per_pair_distance_when_smoothing_is_disabled(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=0.0)

        assert _batch_matches_per_pair(
            calculator, _normalised_rows(7, 4, density=0.4), _normalised_rows(8, 3, density=0.4)
        )

    def test_should_match_the_per_pair_distance_for_arbitrary_random_histograms(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        densities = [1.0, 0.6, 0.25, 0.1]

        assert all(
            _batch_matches_per_pair(
                calculator,
                _normalised_rows(seed, 4, num_bins=32, density=density),
                _normalised_rows(seed + 100, 5, num_bins=32, density=density),
            )
            for seed, density in enumerate(densities)
        )

    def test_should_return_exactly_zero_when_a_document_is_compared_with_itself(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        documents = _documents(np.vstack([_one_hot(2), _normalised_rows(9, 1)[0]]))

        matrix = calculator.compute_distance_matrix(documents, documents)

        assert np.array_equal(matrix.diagonal(), np.zeros(len(documents)))

    def test_should_give_every_disjoint_one_hot_pair_the_identical_distance(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        queries = _documents([_one_hot(index, BENCHMARK_BINS) for index in (0, 11, 4095)])
        references = _documents([_one_hot(index, BENCHMARK_BINS) for index in (7, 512, 4094)])

        matrix = calculator.compute_distance_matrix(queries, references)

        assert len(np.unique(matrix)) == 1

    def test_should_return_the_same_distance_when_one_hot_documents_are_relabelled(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        original = _documents([_one_hot(11, BENCHMARK_BINS)]), _documents([_one_hot(2043, BENCHMARK_BINS)])
        relabelled = _documents([_one_hot(1500, BENCHMARK_BINS)]), _documents([_one_hot(37, BENCHMARK_BINS)])

        assert calculator.compute_distance_matrix(*original) == calculator.compute_distance_matrix(*relabelled)

    def test_should_barely_move_when_arbitrary_documents_are_relabelled_by_the_same_permutation(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        rows = _normalised_rows(21, 2, num_bins=BENCHMARK_BINS, density=0.01)
        permutation = np.random.default_rng(3).permutation(BENCHMARK_BINS)

        original = calculator.compute_distance_matrix(_documents([rows[0]]), _documents([rows[1]]))
        relabelled = calculator.compute_distance_matrix(
            _documents([rows[0][permutation]]), _documents([rows[1][permutation]])
        )

        assert abs(original[0, 0] - relabelled[0, 0]) <= np.spacing(original[0, 0])

    def test_should_raise_error_when_bins_mismatch_across_the_batch(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        queries = _documents([[0.5, 0.5]])
        references = _documents([[0.33, 0.33, 0.34]])

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            calculator.compute_distance_matrix(queries, references)

    def test_should_return_an_empty_matrix_when_there_are_no_queries(self) -> None:
        calculator = JensenShannonDistanceCalculator()

        assert calculator.compute_distance_matrix([], _documents([_one_hot(1)])).shape == (0, 1)

    def test_should_return_an_empty_matrix_when_there_are_no_references(self) -> None:
        calculator = JensenShannonDistanceCalculator()

        assert calculator.compute_distance_matrix(_documents([_one_hot(1)]), []).shape == (1, 0)

    def test_should_return_root_log_two_in_the_matrix_when_unsmoothed_documents_share_no_colour(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=0.0)

        matrix = calculator.compute_distance_matrix(_documents([[1.0, 0.0]]), _documents([[0.0, 1.0]]))

        assert matrix[0, 0] == pytest.approx(UNSMOOTHED_DISJOINT_DISTANCE, abs=TEN_DECIMAL_REFERENCE_TOLERANCE)

    def test_should_return_the_smoothed_reference_distance_in_the_matrix_when_default_smoothing_separates_documents(
        self,
    ) -> None:
        calculator = JensenShannonDistanceCalculator()

        matrix = calculator.compute_distance_matrix(_documents([[1.0, 0.0]]), _documents([[0.0, 1.0]]))

        assert matrix[0, 0] == pytest.approx(DEFAULT_SMOOTHED_DISJOINT_DISTANCE, abs=TEN_DECIMAL_REFERENCE_TOLERANCE)


def _rows_against_a_prepared_batch(
    calculator: JensenShannonDistanceCalculator, queries: List[ColoredDocument], references: List[ColoredDocument]
) -> np.ndarray:
    reference_batch = SmoothedHistogramBatch(references, calculator.smoothing_epsilon)
    return np.array([calculator.distances_to_prepared(query, reference_batch) for query in queries])


def _sparse_documents(seed: int, count: int) -> List[ColoredDocument]:
    return _documents(_normalised_rows(seed, count, num_bins=PROPERTY_BINS, density=0.3))


class TestPreparedJensenShannonSearch:
    def test_should_prepare_a_jensen_shannon_search_when_indexing_references(self) -> None:
        search = JensenShannonDistanceCalculator().index_references(_sparse_documents(seed=5, count=3))

        assert isinstance(search, PreparedJensenShannonSearch)

    def test_should_reproduce_each_matrix_row_bit_for_bit_when_the_queries_fit_in_one_chunk(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        queries, references = _sparse_documents(seed=6, count=7), _sparse_documents(seed=7, count=30)

        rows = _rows_against_a_prepared_batch(calculator, queries, references)

        assert np.array_equal(rows, calculator.compute_distance_matrix(queries, references))

    def test_should_reproduce_each_matrix_row_bit_for_bit_when_the_queries_span_several_chunks(self) -> None:
        calculator = JensenShannonDistanceCalculator()
        queries = _sparse_documents(seed=8, count=QUERY_CHUNK_SIZE + 88)
        references = _sparse_documents(seed=9, count=30)

        rows = _rows_against_a_prepared_batch(calculator, queries, references)

        assert np.array_equal(rows, calculator.compute_distance_matrix(queries, references))

    def test_should_reject_a_query_with_another_bin_count_when_searching(self) -> None:
        search = JensenShannonDistanceCalculator().index_references(_documents([_one_hot(1)]))

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            search.nearest(ColoredDocument(histogram=np.array([0.5, 0.5])), k=1)

    def test_should_reject_references_of_mixed_bin_counts_when_indexing(self) -> None:
        references = _documents([[0.5, 0.5]]) + _documents([_one_hot(1)])

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            JensenShannonDistanceCalculator().index_references(references)


class TestSmoothedSupportValues:
    def test_should_raise_value_error_when_smoothed_support_values_are_given_fewer_supports_than_histograms(
        self,
    ) -> None:
        histograms = [_one_hot(0), _one_hot(1)]
        supports = [np.array([0], dtype=np.int64)]
        totals = np.ones(2, dtype=np.float64)

        with pytest.raises(ValueError, match=r"zip\(\)"):
            _smoothed_support_values(histograms, supports, totals, 0.0)


@pytest.mark.benchmark
class TestBatchedDistanceBenchmark:
    def test_should_beat_the_per_pair_baseline_by_a_wide_margin_on_one_hot_documents(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        queries = _one_hot_corpus(BENCHMARK_QUERIES, seed=11)
        references = _one_hot_corpus(BENCHMARK_REFERENCES, seed=12)

        baseline = _elapsed_seconds(lambda: _per_pair_matrix(calculator, queries, references))
        batched = _elapsed_seconds(lambda: calculator.compute_distance_matrix(queries, references))

        assert baseline / batched > MINIMUM_BENCHMARK_SPEEDUP

    def test_should_agree_with_the_per_pair_baseline_on_the_benchmark_workload(self) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=1e-8)
        queries = _one_hot_corpus(BENCHMARK_QUERIES, seed=11)
        references = _one_hot_corpus(BENCHMARK_REFERENCES, seed=12)

        matrix = calculator.compute_distance_matrix(queries, references)

        assert np.allclose(matrix, _per_pair_matrix(calculator, queries, references), rtol=1e-9, atol=1e-12)


class TestJensenShannonDistanceProperties:
    @given(colored_documents(PROPERTY_BINS), colored_documents(PROPERTY_BINS))
    @example(first=ONE_ULP_APART_FIRST, second=ONE_ULP_APART_SECOND)
    @example(first=FIRST_COLOUR_ONLY, second=SECOND_COLOUR_ONLY)
    def test_should_stay_between_zero_and_root_log_two_when_any_two_documents_are_compared(
        self, first: ColoredDocument, second: ColoredDocument
    ) -> None:
        distance = JensenShannonDistanceCalculator().compute_distance(first, second)

        assert 0.0 <= distance <= ROOT_LOG_TWO + DIVERGENCE_ROUNDING_BOUND

    @given(colored_documents(PROPERTY_BINS), colored_documents(PROPERTY_BINS))
    @example(first=ONE_ULP_APART_FIRST, second=ONE_ULP_APART_SECOND)
    def test_should_measure_the_same_distance_when_the_documents_are_swapped(
        self, first: ColoredDocument, second: ColoredDocument
    ) -> None:
        calculator = JensenShannonDistanceCalculator()

        assert calculator.compute_distance(first, second) == calculator.compute_distance(second, first)

    @given(colored_documents(PROPERTY_BINS))
    @example(document=FIRST_COLOUR_ONLY)
    @example(document=ONE_ULP_APART_FIRST)
    def test_should_return_exactly_zero_when_a_document_is_compared_with_an_equal_copy(
        self, document: ColoredDocument
    ) -> None:
        equal_copy = ColoredDocument(histogram=document.histogram.copy())

        assert JensenShannonDistanceCalculator().compute_distance(document, equal_copy) == 0.0

    @given(
        colored_document_batches(PROPERTY_BINS, MAXIMUM_PROPERTY_BATCH),
        colored_document_batches(PROPERTY_BINS, MAXIMUM_PROPERTY_BATCH),
    )
    @example(queries=[ONE_ULP_APART_FIRST], references=[ONE_ULP_APART_SECOND])
    def test_should_match_the_pairwise_distances_when_documents_are_compared_in_a_batch(
        self, queries: List[ColoredDocument], references: List[ColoredDocument]
    ) -> None:
        gap = _largest_squared_gap_between_batch_and_pairs(JensenShannonDistanceCalculator(), queries, references)

        assert gap <= 2 * DIVERGENCE_ROUNDING_BOUND

    @given(
        colored_document_batches(PROPERTY_BINS, MAXIMUM_PROPERTY_BATCH),
        colored_document_batches(PROPERTY_BINS, MAXIMUM_PROPERTY_BATCH),
    )
    @example(queries=[EARLY_COLOURS], references=[LATE_COLOURS])
    @example(queries=[EARLY_COLOURS], references=[EARLY_COLOURS])
    def test_should_match_the_pairwise_distances_when_heavily_smoothed_documents_carry_different_mass(
        self, queries: List[ColoredDocument], references: List[ColoredDocument]
    ) -> None:
        calculator = JensenShannonDistanceCalculator(smoothing_epsilon=HALF_MASS_SMOOTHING_EPSILON)
        light_queries, heavy_references = _with_mass(queries, LIGHT_MASS), _with_mass(references, HEAVY_MASS)

        gap = _largest_squared_gap_between_batch_and_pairs(calculator, light_queries, heavy_references)

        assert gap <= 2 * DIVERGENCE_ROUNDING_BOUND

    @given(colored_documents(PROPERTY_BINS), colored_documents(PROPERTY_BINS), histogram_smoothing_epsilons)
    @example(first=FIRST_COLOUR_ONLY, second=SECOND_COLOUR_ONLY, smoothing_epsilon=0.0)
    def test_should_return_scipys_distance_bit_for_bit_when_scipy_returns_a_number(
        self, first: ColoredDocument, second: ColoredDocument, smoothing_epsilon: float
    ) -> None:
        reference = _scipy_distance_of_smoothed_histograms(first, second, smoothing_epsilon)
        assume(not math.isnan(reference))

        distance = JensenShannonDistanceCalculator(smoothing_epsilon=smoothing_epsilon).compute_distance(first, second)

        assert distance == reference
