import math
from typing import List
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.compression_baseline import CompressedResult
from colors_of_meaning.infrastructure.ml.color_vq_compression_baseline import (
    ColorVqCompressionBaseline,
)

MEAN_DELTA_E_RELATIVE_TOLERANCE = 64 * float(np.finfo(np.float64).eps)


def _sample_lab_colors(count: int, seed: int = 0) -> List[LabColor]:
    rng = np.random.default_rng(seed)
    return [
        LabColor(
            l=float(rng.uniform(0, 100)),
            a=float(rng.uniform(-128, 127)),
            b=float(rng.uniform(-128, 127)),
        )
        for _ in range(count)
    ]


def _mapper_returning(colors: List[LabColor]) -> Mock:
    color_mapper = create_autospec(ColorMapper, instance=True)
    color_mapper.embed_batch_to_lab.return_value = colors
    return color_mapper


def _standard_normal_embeddings(seed: int, rows: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, 8)).astype(np.float32)


def _mean_distance_to_nearest_palette_colour(colors: List[LabColor], codebook: ColorCodebook) -> float:
    nearest = [min(math.dist(color.to_tuple(), entry.to_tuple()) for entry in codebook.colors) for color in colors]
    return sum(nearest) / len(nearest)


class TestColorVqCompressionBaseline:
    def test_should_return_compressed_result_when_compressing_embeddings(self) -> None:
        colors = _sample_lab_colors(count=12, seed=4)
        baseline = ColorVqCompressionBaseline(
            codebook=ColorCodebook.create_uniform_grid(bins_per_dimension=2),
            color_mapper=_mapper_returning(colors),
        )

        result = baseline.compress(_standard_normal_embeddings(seed=1, rows=12))

        assert isinstance(result, CompressedResult)

    def test_should_report_the_mean_distance_to_the_nearest_palette_colour_when_compressing(self) -> None:
        colors = _sample_lab_colors(count=12, seed=5)
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        baseline = ColorVqCompressionBaseline(codebook=codebook, color_mapper=_mapper_returning(colors))

        result = baseline.compress(_standard_normal_embeddings(seed=2, rows=12))

        assert result.reconstruction_error == pytest.approx(
            _mean_distance_to_nearest_palette_colour(colors, codebook), rel=MEAN_DELTA_E_RELATIVE_TOLERANCE
        )

    def test_should_map_embeddings_through_color_mapper_when_compressing(self) -> None:
        colors = _sample_lab_colors(count=6, seed=6)
        color_mapper = _mapper_returning(colors)
        baseline = ColorVqCompressionBaseline(
            codebook=ColorCodebook.create_uniform_grid(bins_per_dimension=2),
            color_mapper=color_mapper,
        )
        embeddings = _standard_normal_embeddings(seed=3, rows=6)

        baseline.compress(embeddings)

        color_mapper.embed_batch_to_lab.assert_called_once_with(embeddings)

    def test_should_return_color_vq_name(self) -> None:
        baseline = ColorVqCompressionBaseline(
            codebook=ColorCodebook.create_uniform_grid(bins_per_dimension=2),
            color_mapper=create_autospec(ColorMapper, instance=True),
        )

        assert baseline.name() == "color_vq"
