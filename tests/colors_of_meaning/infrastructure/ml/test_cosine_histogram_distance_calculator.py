from typing import Tuple

import numpy as np
import pytest

from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument

DEFAULT_SMOOTHING_EPSILON = 1e-8
CLOSED_FORM_PRECISION = 64 * float(np.finfo(np.float64).eps)
SWAMPING_SMOOTHING_EPSILON = 1e100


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
