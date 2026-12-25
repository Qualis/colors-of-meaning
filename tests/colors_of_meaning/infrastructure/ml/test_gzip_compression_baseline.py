import gzip
from typing import Tuple

import numpy as np
import pytest

from colors_of_meaning.infrastructure.ml.gzip_compression_baseline import (
    GzipCompressionBaseline,
)
from colors_of_meaning.domain.service.compression_baseline import CompressedResult


def _standard_normal_embeddings(seed: int, rows: int, dimensions: int = 384) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, dimensions)).astype(np.float32)


class TestGzipCompressionBaseline:
    def test_should_compress_embeddings(self) -> None:
        baseline = GzipCompressionBaseline()
        embeddings = _standard_normal_embeddings(seed=1, rows=10)

        result = baseline.compress(embeddings)

        assert isinstance(result, CompressedResult)

    def test_should_achieve_compression(self) -> None:
        baseline = GzipCompressionBaseline()
        embeddings = _standard_normal_embeddings(seed=2, rows=10)

        result = baseline.compress(embeddings)

        assert result.compressed_size_bits < result.original_size_bits

    def test_should_have_zero_reconstruction_error(self) -> None:
        baseline = GzipCompressionBaseline()
        embeddings = _standard_normal_embeddings(seed=3, rows=10)

        result = baseline.compress(embeddings)

        assert result.reconstruction_error == 0.0

    def test_should_compute_correct_original_size(self) -> None:
        baseline = GzipCompressionBaseline()
        embeddings = _standard_normal_embeddings(seed=4, rows=5)

        result = baseline.compress(embeddings)

        assert result.original_size_bits == 5 * 384 * 32

    def test_should_report_eight_bits_for_every_gzip_byte_when_compressing(self) -> None:
        baseline = GzipCompressionBaseline()
        embeddings = _standard_normal_embeddings(seed=5, rows=4, dimensions=8)

        result = baseline.compress(embeddings)

        assert result.compressed_size_bits == 8 * len(gzip.compress(embeddings.tobytes()))

    @pytest.mark.parametrize("shape", [(0, 384), (5, 0)])
    def test_should_raise_when_embeddings_are_empty(self, shape: Tuple[int, int]) -> None:
        baseline = GzipCompressionBaseline()

        with pytest.raises(ValueError, match=r"gzip cannot compress empty embeddings, got shape"):
            baseline.compress(np.zeros(shape, dtype=np.float32))

    def test_should_return_correct_name(self) -> None:
        baseline = GzipCompressionBaseline()

        assert baseline.name() == "gzip"
