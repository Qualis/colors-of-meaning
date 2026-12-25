import logging
from typing import Tuple
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import example, given
from threadpoolctl import threadpool_limits

from colors_of_meaning.infrastructure.ml.pq_compression_baseline import (
    PQCompressionBaseline,
)
from colors_of_meaning.domain.service.compression_baseline import CompressedResult
from colors_of_meaning.shared.synesthetic_config import TrainingConfig
from tests.colors_of_meaning.property_strategies import (
    PQ_MAXIMUM_ALIGNED_SUBSPACES,
    aligned_product_quantization_cases,
    product_quantization_cases,
)

FLOAT64_EPSILON = float(np.finfo(np.float64).eps)
FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
DUPLICATED_ERROR_RELATIVE_TOLERANCE = 2 * (PQ_MAXIMUM_ALIGNED_SUBSPACES + 1) * FLOAT64_EPSILON
SMALLEST_ROWS_EXAMPLE = np.arange(1.0, 6.0, dtype=np.float32).reshape(5, 1)
BELOW_FLOAT32_RESOLUTION = 2.0**-30
TWO_ROW_PATTERNS = np.array([[1.0, 2.0, 3.0, 4.0], [3.0, 1.0, 4.0, 2.0]], dtype=np.float32)

PQCase = Tuple[np.ndarray, int, int]


def _standard_normal_embeddings(seed: int, rows: int, dimensions: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, dimensions)).astype(np.float32)


def _alternating_two_row_patterns(rows: int) -> np.ndarray:
    return TWO_ROW_PATTERNS[np.arange(rows) % len(TWO_ROW_PATTERNS)]


def _only_last_two_columns_varying(rows: int, dimensions: int) -> np.ndarray:
    embeddings = np.zeros((rows, dimensions), dtype=np.float32)
    embeddings[:, -2] = np.arange(rows)
    embeddings[:, -1] = -np.arange(rows)
    return embeddings


def _ceil_log2_bits(num_centroids: int) -> int:
    return (max(num_centroids, 2) - 1).bit_length()


def _compress_on_one_thread(baseline: PQCompressionBaseline, embeddings: np.ndarray) -> CompressedResult:
    with threadpool_limits(limits=1, user_api="openmp"):
        return baseline.compress(embeddings)


class TestPQCompressionBaseline:
    def test_should_compress_embeddings(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)
        embeddings = _standard_normal_embeddings(seed=1, rows=20, dimensions=16)

        result = baseline.compress(embeddings)

        assert isinstance(result, CompressedResult)

    def test_should_achieve_compression(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)
        embeddings = _standard_normal_embeddings(seed=2, rows=20, dimensions=16)

        result = baseline.compress(embeddings)

        assert result.compression_ratio > 1.0

    def test_should_have_positive_reconstruction_error(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=4)
        embeddings = _standard_normal_embeddings(seed=3, rows=20, dimensions=16)

        result = baseline.compress(embeddings)

        assert result.reconstruction_error is not None and result.reconstruction_error > 0.0

    def test_should_compute_correct_original_size(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)
        embeddings = _standard_normal_embeddings(seed=4, rows=10, dimensions=16)

        result = baseline.compress(embeddings)

        assert result.original_size_bits == 10 * 16 * 32

    def test_should_return_correct_name(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=48, num_centroids=256)

        assert baseline.name() == "pq_m48_k256"

    def test_should_use_48_subspaces_of_256_centroids_when_built_with_defaults(self) -> None:
        baseline = PQCompressionBaseline()

        assert baseline.name() == "pq_m48_k256"

    def test_should_score_with_the_default_training_seed_when_no_seed_is_given(self) -> None:
        embeddings = _standard_normal_embeddings(seed=11, rows=20, dimensions=16)
        seeded = PQCompressionBaseline(num_subspaces=4, num_centroids=8, seed=TrainingConfig().seed)

        result = _compress_on_one_thread(PQCompressionBaseline(num_subspaces=4, num_centroids=8), embeddings)

        assert result == _compress_on_one_thread(seeded, embeddings)

    def test_should_reconstruct_held_out_rows_up_to_float32_rounding_when_they_repeat_training_rows(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=2, num_centroids=2)

        result = _compress_on_one_thread(baseline, _alternating_two_row_patterns(rows=10))

        assert result.reconstruction_error == pytest.approx(0.0, abs=FLOAT32_EPSILON)

    def test_should_score_float64_embeddings_as_their_float32_storage_when_compressing(self) -> None:
        stored = _standard_normal_embeddings(seed=12, rows=20, dimensions=16)
        finer_than_storage = stored.astype(np.float64) * (1.0 + BELOW_FLOAT32_RESOLUTION)
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)

        result = _compress_on_one_thread(baseline, finer_than_storage)

        assert result == _compress_on_one_thread(baseline, stored)

    def test_should_compress_when_five_rows_leave_a_one_row_holdout(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=2, num_centroids=4)
        embeddings = _standard_normal_embeddings(seed=5, rows=5, dimensions=4)

        result = baseline.compress(embeddings)

        assert result.compressed_size_bits == 5 * 2 * 2

    def test_should_count_one_code_per_dimension_when_subspaces_exceed_dimensions(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=20, num_centroids=4)
        embeddings = _standard_normal_embeddings(seed=6, rows=10, dimensions=8)

        result = baseline.compress(embeddings)

        assert result.compressed_size_bits == 10 * 8 * 2

    def test_should_spend_eight_bits_per_code_when_two_hundred_centroids_are_requested(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=200)
        embeddings = _standard_normal_embeddings(seed=7, rows=10, dimensions=16)

        result = baseline.compress(embeddings)

        assert result.compressed_size_bits == 10 * 4 * 8

    def test_should_report_error_when_only_the_remainder_columns_vary(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=1)

        result = baseline.compress(_only_last_two_columns_varying(rows=10, dimensions=10))

        assert result.reconstruction_error is not None and result.reconstruction_error > 0.0

    @pytest.mark.parametrize("rows", [1, 2, 3, 4])
    def test_should_raise_naming_the_holdout_when_fewer_than_five_rows_are_given(self, rows: int) -> None:
        baseline = PQCompressionBaseline(num_subspaces=2, num_centroids=2)

        with pytest.raises(ValueError, match=f"holds out 20% of the rows .* at least 5 rows; got {rows}"):
            baseline.compress(_standard_normal_embeddings(seed=8, rows=rows, dimensions=4))

    @pytest.mark.parametrize("shape", [(0, 16), (5, 0)])
    def test_should_raise_when_embeddings_are_empty(self, shape: Tuple[int, int]) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)

        with pytest.raises(ValueError, match=r"PQ cannot compress empty embeddings, got shape"):
            baseline.compress(np.zeros(shape, dtype=np.float32))

    def test_should_split_rows_into_disjoint_train_and_holdout(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8, seed=11)

        train_indices, holdout_indices = baseline._train_holdout_split(20)

        assert len(holdout_indices) == 4
        assert set(train_indices.tolist()).isdisjoint(holdout_indices.tolist())

    def test_should_split_deterministically_when_seed_is_fixed(self) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8, seed=13)

        first_train, first_holdout = baseline._train_holdout_split(20)
        second_train, second_holdout = baseline._train_holdout_split(20)

        assert np.array_equal(first_train, second_train)
        assert np.array_equal(first_holdout, second_holdout)

    def test_should_fit_on_train_rows_and_predict_on_holdout_rows_when_compressing(self) -> None:
        fit_row_counts = []
        predict_row_counts = []

        class _RecordingKMeans:
            def __init__(self, **kwargs: object) -> None:
                self.cluster_centers_ = np.zeros((1, 1), dtype=np.float32)

            def fit(self, train_subspace: np.ndarray) -> "_RecordingKMeans":
                fit_row_counts.append(train_subspace.shape[0])
                self.cluster_centers_ = np.zeros((1, train_subspace.shape[1]), dtype=np.float32)
                return self

            def predict(self, holdout_subspace: np.ndarray) -> np.ndarray:
                predict_row_counts.append(holdout_subspace.shape[0])
                return np.zeros(holdout_subspace.shape[0], dtype=int)

        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8, seed=17)
        embeddings = _standard_normal_embeddings(seed=9, rows=10, dimensions=16)

        with patch(
            "colors_of_meaning.infrastructure.ml.pq_compression_baseline.MiniBatchKMeans",
            _RecordingKMeans,
        ):
            baseline.compress(embeddings)

        assert set(fit_row_counts) == {8}
        assert set(predict_row_counts) == {2}

    def test_should_emit_split_log_when_compressing(self, caplog: pytest.LogCaptureFixture) -> None:
        baseline = PQCompressionBaseline(num_subspaces=4, num_centroids=8)
        embeddings = _standard_normal_embeddings(seed=10, rows=20, dimensions=16)

        with caplog.at_level(logging.INFO, logger="colors_of_meaning.infrastructure.ml.pq_compression_baseline"):
            baseline.compress(embeddings)

        assert len(caplog.records) == 1


class TestPQCompressionProperties:
    @given(product_quantization_cases())
    @example(case=(SMALLEST_ROWS_EXAMPLE, 1, 1))
    @example(case=(SMALLEST_ROWS_EXAMPLE, 3, 200))
    def test_should_cost_ceil_log2_centroid_bits_for_each_row_and_effective_subspace_when_compressing(
        self, case: PQCase
    ) -> None:
        embeddings, num_subspaces, num_centroids = case
        rows, dimensions = embeddings.shape

        result = _compress_on_one_thread(
            PQCompressionBaseline(num_subspaces=num_subspaces, num_centroids=num_centroids), embeddings
        )

        assert result.compressed_size_bits == rows * min(num_subspaces, dimensions) * _ceil_log2_bits(num_centroids)

    @given(aligned_product_quantization_cases())
    @example(case=(SMALLEST_ROWS_EXAMPLE, 1, 2))
    def test_should_keep_the_per_component_error_when_columns_are_duplicated_with_twice_the_subspaces(
        self, case: PQCase
    ) -> None:
        embeddings, num_subspaces, num_centroids = case
        original = PQCompressionBaseline(num_subspaces=num_subspaces, num_centroids=num_centroids)
        duplicated = PQCompressionBaseline(num_subspaces=2 * num_subspaces, num_centroids=num_centroids)

        duplicated_error = _compress_on_one_thread(duplicated, np.hstack([embeddings, embeddings])).reconstruction_error

        assert duplicated_error == pytest.approx(
            _compress_on_one_thread(original, embeddings).reconstruction_error,
            rel=DUPLICATED_ERROR_RELATIVE_TOLERANCE,
            abs=0.0,
        )
