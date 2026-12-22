from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import numpy.typing as npt
from scipy.stats import pointbiserialr, spearmanr  # type: ignore
from sklearn.metrics import adjusted_mutual_info_score  # type: ignore

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.interpretability_report import (
    CHROMA_AXIS,
    HUE_AXIS,
    LIGHTNESS_AXIS,
    AxisAssociation,
    AxisSpread,
    ConfidenceInterval,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.interpretability_evaluator import AxisAssociationEstimator

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
DEFAULT_HUE_BINS = 16
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_SEED = 42
UNTRAINED_PERCENTILE = 97.5
INTERVAL_PERCENTILES = (2.5, 97.5)
SPREAD_PERCENTILES = (5.0, 95.0)
AMI_STATISTIC = "AMI"
POINT_BISERIAL_STATISTIC = "point-biserial"
SPEARMAN_STATISTIC = "Spearman"


def _is_constant(values: npt.NDArray) -> bool:
    return bool(np.unique(values).size < 2)


def _bounded(value: float) -> float:
    if np.isnan(value):
        return 0.0
    return max(-1.0, min(1.0, float(value)))


def _adjusted_mutual_information(values: npt.NDArray, signal: FloatArray) -> float:
    return _bounded(adjusted_mutual_info_score(signal, values))


def _point_biserial(values: npt.NDArray, signal: FloatArray) -> float:
    upper_class = np.asarray(signal == np.max(signal), dtype=np.int64)
    return _bounded(pointbiserialr(upper_class, values).statistic)


def _spearman(values: npt.NDArray, signal: FloatArray) -> float:
    return _bounded(spearmanr(values, signal).statistic)


_STATISTICS: Dict[str, Callable[[npt.NDArray, FloatArray], float]] = {
    AMI_STATISTIC: _adjusted_mutual_information,
    POINT_BISERIAL_STATISTIC: _point_biserial,
    SPEARMAN_STATISTIC: _spearman,
}


def _bias_corrected_interval(samples: Sequence[float], estimate: float) -> ConfidenceInterval:
    shift = float(np.mean(samples)) - estimate
    low, high = (float(np.percentile(samples, percentile)) - shift for percentile in INTERVAL_PERCENTILES)
    return ConfidenceInterval(low, high)


class SklearnInterpretabilityEvaluator(AxisAssociationEstimator):
    def __init__(
        self,
        num_hue_bins: int = DEFAULT_HUE_BINS,
        bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if num_hue_bins < 1:
            raise ValueError(f"num_hue_bins must be positive, got {num_hue_bins}")
        if bootstrap_resamples < 1:
            raise ValueError(f"bootstrap_resamples must be positive, got {bootstrap_resamples}")
        self._num_hue_bins = num_hue_bins
        self._bootstrap_resamples = bootstrap_resamples
        self._seed = seed
        self._axis_readers: Dict[str, Callable[[FloatArray], npt.NDArray]] = {
            HUE_AXIS: self._hue_bins,
            LIGHTNESS_AXIS: self._lightness,
            CHROMA_AXIS: self._chroma,
        }

    def score(self, axis: str, colours: Sequence[LabColor], signal_values: Sequence[float]) -> float:
        signal = np.asarray(signal_values, dtype=np.float64)
        return self._associate(self._statistic_for(axis, signal), self._axis_values(axis, colours), signal)

    def estimate(self, request: AssociationRequest) -> AxisAssociation:
        signal = np.asarray(request.signal_values, dtype=np.float64)
        statistic = self._statistic_for(request.axis, signal)
        values = self._axis_values(request.axis, request.colours)
        score = self._associate(statistic, values, signal)
        reference_values, reference = self._strongest_label_free(request, statistic, signal)
        score_samples, difference_samples = self._resample(statistic, values, reference_values, signal)
        return AxisAssociation(
            axis=request.axis,
            signal=request.signal,
            dataset=request.dataset,
            statistic=statistic,
            score=score,
            interval=_bias_corrected_interval(score_samples, score),
            untrained_upper=self._untrained_upper(request, statistic, signal),
            label_free_reference=reference,
            reference_difference_interval=_bias_corrected_interval(difference_samples, score - reference),
            full_embedding_reference=self._associate(
                statistic, np.asarray(request.full_embedding_prediction, dtype=np.float64), signal
            ),
        )

    def spread(self, axis: str, dataset: str, colours: Sequence[LabColor]) -> AxisSpread:
        if axis == HUE_AXIS:
            raise ValueError("The hue axis is circular and has no linear spread")
        values = self._axis_values(axis, colours)
        fifth, ninety_fifth = (float(np.percentile(values, percentile)) for percentile in SPREAD_PERCENTILES)
        return AxisSpread(
            axis=axis,
            dataset=dataset,
            standard_deviation=float(np.std(values)),
            fifth_percentile=fifth,
            ninety_fifth_percentile=ninety_fifth,
        )

    def occupied_hue_bins(self, colours: Sequence[LabColor]) -> int:
        return int(np.unique(self._axis_values(HUE_AXIS, colours)).size)

    def hue_bin_count(self) -> int:
        return self._num_hue_bins

    def _untrained_upper(self, request: AssociationRequest, statistic: str, signal: FloatArray) -> float:
        scores = [
            abs(self._associate(statistic, self._axis_values(request.axis, colours), signal))
            for colours in request.untrained_colours
        ]
        return float(np.percentile(scores, UNTRAINED_PERCENTILE))

    def _strongest_label_free(
        self, request: AssociationRequest, statistic: str, signal: FloatArray
    ) -> Tuple[npt.NDArray, float]:
        candidates = [self._axis_values(request.axis, colours) for colours in request.label_free_colours]
        strengths = [abs(self._associate(statistic, values, signal)) for values in candidates]
        strongest = int(np.argmax(strengths))
        return candidates[strongest], strengths[strongest]

    def _resample(
        self, statistic: str, values: npt.NDArray, reference_values: npt.NDArray, signal: FloatArray
    ) -> Tuple[List[float], List[float]]:
        generator = np.random.default_rng(self._seed)
        scores: List[float] = []
        differences: List[float] = []
        for _ in range(self._bootstrap_resamples):
            indices = generator.integers(0, len(signal), len(signal))
            score = self._associate(statistic, values[indices], signal[indices])
            scores.append(score)
            differences.append(score - abs(self._associate(statistic, reference_values[indices], signal[indices])))
        return scores, differences

    def _statistic_for(self, axis: str, signal: FloatArray) -> str:
        if axis == HUE_AXIS:
            return AMI_STATISTIC
        if np.unique(signal).size == 2:
            return POINT_BISERIAL_STATISTIC
        return SPEARMAN_STATISTIC

    @staticmethod
    def _associate(statistic: str, values: npt.NDArray, signal: FloatArray) -> float:
        if _is_constant(values) or _is_constant(signal):
            return 0.0
        return _STATISTICS[statistic](values, signal)

    def _axis_values(self, axis: str, colours: Sequence[LabColor]) -> npt.NDArray:
        return self._axis_readers[axis](self._lab_coordinates(colours))

    def _hue_bins(self, coordinates: FloatArray) -> IntArray:
        angles = np.arctan2(coordinates[:, 2], coordinates[:, 1])
        raw_bins = np.floor((angles + np.pi) / (2.0 * np.pi) * self._num_hue_bins).astype(np.int64)
        return np.minimum(raw_bins, self._num_hue_bins - 1)

    @staticmethod
    def _lightness(coordinates: FloatArray) -> FloatArray:
        return coordinates[:, 0]

    @staticmethod
    def _chroma(coordinates: FloatArray) -> FloatArray:
        return np.hypot(coordinates[:, 1], coordinates[:, 2])

    @staticmethod
    def _lab_coordinates(colours: Sequence[LabColor]) -> FloatArray:
        return np.array([colour.to_tuple() for colour in colours], dtype=np.float64).reshape(-1, 3)
