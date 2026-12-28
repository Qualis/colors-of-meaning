from typing import get_args

import numpy as np
import ot
import pytest
from scipy.spatial.distance import cosine, jensenshannon  # type: ignore

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import (
    create_distance_calculator,
    distance_metric_named,
)
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import (
    JensenShannonDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    WassersteinDistanceCalculator,
)
from colors_of_meaning.shared.synesthetic_config import DistanceConfig, DistanceMetric

CODEBOOK = ColorCodebook(
    colors=[
        LabColor(l=50.0, a=0.0, b=0.0),
        LabColor(l=50.0, a=2.0, b=0.0),
        LabColor(l=50.0, a=0.0, b=3.0),
        LabColor(l=53.0, a=1.0, b=1.0),
    ],
    num_bins=4,
)
SOURCE_HISTOGRAM = np.array([0.6, 0.0, 0.4, 0.0])
TARGET_HISTOGRAM = np.array([0.0, 0.5, 0.0, 0.5])
CONFIGURED_SINKHORN_REGULARISATION = 5.0
SPEC_DEFAULT_SINKHORN_REGULARISATION = 1.0
LARGE_SMOOTHING_EPSILON = 0.05
SOLVER_TOLERANCE = 1e-6
EXPECTED_CALCULATOR_CLASSES = {
    "wasserstein": WassersteinDistanceCalculator,
    "sinkhorn": WassersteinDistanceCalculator,
    "jensen_shannon": JensenShannonDistanceCalculator,
    "cosine": CosineHistogramDistanceCalculator,
}
UNKNOWN_DISTANCE_MESSAGE = "Unknown distance: exact. Supported: wasserstein, sinkhorn, jensen_shannon, cosine"


def _palette_cost() -> np.ndarray:
    coordinates = np.array([color.to_tuple() for color in CODEBOOK.colors], dtype=np.float64)
    return np.asarray(ot.dist(coordinates, coordinates, metric="euclidean"), dtype=np.float64)


def _distance_between_documents(calculator: DistanceCalculator) -> float:
    return calculator.compute_distance(
        ColoredDocument(histogram=SOURCE_HISTOGRAM), ColoredDocument(histogram=TARGET_HISTOGRAM)
    )


def _inline_sinkhorn(regularisation: float) -> float:
    source_colours, target_colours = np.flatnonzero(SOURCE_HISTOGRAM), np.flatnonzero(TARGET_HISTOGRAM)
    support_cost = _palette_cost()[np.ix_(source_colours, target_colours)]
    return float(
        ot.sinkhorn2(
            SOURCE_HISTOGRAM[source_colours],
            TARGET_HISTOGRAM[target_colours],
            support_cost,
            regularisation,
            method="sinkhorn_log",
        )
    )


def _smoothed(histogram: np.ndarray, epsilon: float) -> np.ndarray:
    shifted = histogram + epsilon
    return shifted / shifted.sum()


class TestCreateDistanceCalculator:
    @pytest.mark.parametrize("metric", list(EXPECTED_CALCULATOR_CLASSES))
    def test_should_build_the_calculator_class_of_the_named_distance(self, metric: DistanceMetric) -> None:
        calculator = create_distance_calculator(metric, CODEBOOK, DistanceConfig())

        assert type(calculator) is EXPECTED_CALCULATOR_CLASSES[metric]

    @pytest.mark.parametrize("metric", get_args(DistanceMetric))
    def test_should_name_the_calculator_after_the_requested_distance(self, metric: DistanceMetric) -> None:
        calculator = create_distance_calculator(metric, CODEBOOK, DistanceConfig(sinkhorn_reg=0.5))

        assert calculator.metric_name() == metric

    def test_should_cover_every_name_of_the_vocabulary_when_listing_the_expected_classes(self) -> None:
        assert set(EXPECTED_CALCULATOR_CLASSES) == set(get_args(DistanceMetric))

    def test_should_compute_exact_earth_mover_when_wasserstein_is_asked_for_with_a_positive_sinkhorn_reg(
        self,
    ) -> None:
        calculator = create_distance_calculator(
            "wasserstein", CODEBOOK, DistanceConfig(sinkhorn_reg=CONFIGURED_SINKHORN_REGULARISATION)
        )

        expected = float(ot.emd2(SOURCE_HISTOGRAM, TARGET_HISTOGRAM, _palette_cost()))
        assert _distance_between_documents(calculator) == pytest.approx(expected, abs=SOLVER_TOLERANCE)

    def test_should_regularise_with_the_configured_value_when_sinkhorn_is_asked_for(self) -> None:
        calculator = create_distance_calculator(
            "sinkhorn", CODEBOOK, DistanceConfig(sinkhorn_reg=CONFIGURED_SINKHORN_REGULARISATION)
        )

        expected = _inline_sinkhorn(CONFIGURED_SINKHORN_REGULARISATION)
        assert _distance_between_documents(calculator) == pytest.approx(expected, abs=SOLVER_TOLERANCE)

    def test_should_regularise_with_the_default_value_when_sinkhorn_is_asked_for_without_a_sinkhorn_reg(
        self,
    ) -> None:
        calculator = create_distance_calculator("sinkhorn", CODEBOOK, DistanceConfig(sinkhorn_reg=None))

        expected = _inline_sinkhorn(SPEC_DEFAULT_SINKHORN_REGULARISATION)
        assert _distance_between_documents(calculator) == pytest.approx(expected, abs=SOLVER_TOLERANCE)

    def test_should_smooth_with_the_configured_epsilon_when_jensen_shannon_is_asked_for(self) -> None:
        calculator = create_distance_calculator(
            "jensen_shannon", CODEBOOK, DistanceConfig(smoothing_epsilon=LARGE_SMOOTHING_EPSILON)
        )

        expected = float(
            jensenshannon(
                _smoothed(SOURCE_HISTOGRAM, LARGE_SMOOTHING_EPSILON),
                _smoothed(TARGET_HISTOGRAM, LARGE_SMOOTHING_EPSILON),
            )
        )
        assert _distance_between_documents(calculator) == pytest.approx(expected, abs=SOLVER_TOLERANCE)

    def test_should_smooth_with_the_configured_epsilon_when_cosine_is_asked_for(self) -> None:
        calculator = create_distance_calculator(
            "cosine", CODEBOOK, DistanceConfig(smoothing_epsilon=LARGE_SMOOTHING_EPSILON)
        )

        expected = float(
            cosine(
                _smoothed(SOURCE_HISTOGRAM, LARGE_SMOOTHING_EPSILON),
                _smoothed(TARGET_HISTOGRAM, LARGE_SMOOTHING_EPSILON),
            )
        )
        assert _distance_between_documents(calculator) == pytest.approx(expected, abs=SOLVER_TOLERANCE)

    def test_should_name_the_supported_distances_when_the_distance_is_unknown(self) -> None:
        with pytest.raises(ValueError) as raised:
            create_distance_calculator("exact", CODEBOOK, DistanceConfig())  # type: ignore[arg-type]

        assert str(raised.value) == UNKNOWN_DISTANCE_MESSAGE


class TestDistanceMetricNamed:
    @pytest.mark.parametrize("name", get_args(DistanceMetric))
    def test_should_return_the_vocabulary_name_when_the_name_is_known(self, name: str) -> None:
        assert distance_metric_named(name) == name

    def test_should_name_the_supported_distances_when_the_name_is_unknown(self) -> None:
        with pytest.raises(ValueError) as raised:
            distance_metric_named("exact")

        assert str(raised.value) == UNKNOWN_DISTANCE_MESSAGE
