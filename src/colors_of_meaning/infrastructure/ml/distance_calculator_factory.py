from typing import Callable, Mapping, get_args

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import (
    JensenShannonDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    SINKHORN_SHORTLIST_SIZE as SINKHORN_SHORTLIST_SIZE,
    WassersteinDistanceCalculator,
)
from colors_of_meaning.shared.synesthetic_config import DistanceConfig, DistanceMetric

DEFAULT_SINKHORN_REGULARISATION = 1.0

DistanceBuilder = Callable[[ColorCodebook, DistanceConfig], DistanceCalculator]


def _exact_earth_mover(codebook: ColorCodebook, distance_config: DistanceConfig) -> DistanceCalculator:
    return WassersteinDistanceCalculator(codebook=codebook)


def _sinkhorn_regularisation(distance_config: DistanceConfig) -> float:
    if distance_config.sinkhorn_reg is None:
        return DEFAULT_SINKHORN_REGULARISATION
    return distance_config.sinkhorn_reg


def _entropic_earth_mover(codebook: ColorCodebook, distance_config: DistanceConfig) -> DistanceCalculator:
    return WassersteinDistanceCalculator(codebook=codebook, sinkhorn_reg=_sinkhorn_regularisation(distance_config))


def _jensen_shannon(codebook: ColorCodebook, distance_config: DistanceConfig) -> DistanceCalculator:
    return JensenShannonDistanceCalculator(smoothing_epsilon=distance_config.smoothing_epsilon)


def _cosine(codebook: ColorCodebook, distance_config: DistanceConfig) -> DistanceCalculator:
    return CosineHistogramDistanceCalculator(smoothing_epsilon=distance_config.smoothing_epsilon)


DISTANCE_BUILDERS: Mapping[DistanceMetric, DistanceBuilder] = {
    "wasserstein": _exact_earth_mover,
    "sinkhorn": _entropic_earth_mover,
    "jensen_shannon": _jensen_shannon,
    "cosine": _cosine,
}


def distance_metric_named(name: str) -> DistanceMetric:
    for metric in DISTANCE_BUILDERS:
        if metric == name:
            return metric
    raise ValueError(f"Unknown distance: {name}. Supported: {', '.join(get_args(DistanceMetric))}")


def create_distance_calculator(
    metric: DistanceMetric, codebook: ColorCodebook, distance_config: DistanceConfig
) -> DistanceCalculator:
    return DISTANCE_BUILDERS[distance_metric_named(metric)](codebook, distance_config)
