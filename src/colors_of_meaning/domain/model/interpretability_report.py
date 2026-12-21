import math
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

HUE_AXIS = "hue"
LIGHTNESS_AXIS = "lightness"
CHROMA_AXIS = "chroma"
INTERPRETABLE_AXES: Tuple[str, ...] = (HUE_AXIS, LIGHTNESS_AXIS, CHROMA_AXIS)

TOPIC_SIGNAL = "topic"
SENTIMENT_SIGNAL = "sentiment"
CONCRETENESS_SIGNAL = "concreteness"
PLACEHOLDER_CONCRETENESS_SIGNAL = "placeholder concreteness"
LENGTH_SIGNAL = "length"
DOCUMENT_SIGNALS: Tuple[str, ...] = (
    TOPIC_SIGNAL,
    SENTIMENT_SIGNAL,
    CONCRETENESS_SIGNAL,
    PLACEHOLDER_CONCRETENESS_SIGNAL,
    LENGTH_SIGNAL,
)
SPECIFICITY_RIVALS: Tuple[str, ...] = (SENTIMENT_SIGNAL, CONCRETENESS_SIGNAL, LENGTH_SIGNAL)


def _require_known(kind: str, value: str, known: Sequence[str]) -> None:
    if value not in known:
        raise ValueError(f"Unknown {kind} {value!r}; expected one of {list(known)}")


def _require_association(name: str, value: float) -> None:
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between -1 and 1, got {value}")


def _require_magnitude(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def _rivals_of(claimed_signal: str) -> Tuple[str, ...]:
    return tuple(signal for signal in SPECIFICITY_RIVALS if signal != claimed_signal)


def _require_every_rival(claimed_signal: str, associations: Mapping[str, float]) -> None:
    missing = [signal for signal in (claimed_signal, *_rivals_of(claimed_signal)) if signal not in associations]
    if missing:
        raise ValueError(f"Specificity needs an association for every rival; missing {missing}")


@dataclass(frozen=True)
class ConfidenceInterval:
    low: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError(f"Interval bounds must be finite, got [{self.low}, {self.high}]")
        if self.low > self.high:
            raise ValueError(f"Interval low {self.low} exceeds high {self.high}")


@dataclass(frozen=True)
class AxisAssociation:
    axis: str
    signal: str
    dataset: str
    statistic: str
    score: float
    interval: ConfidenceInterval
    untrained_upper: float
    label_free_reference: float
    reference_difference_interval: ConfidenceInterval
    full_embedding_reference: float

    def __post_init__(self) -> None:
        _require_known("axis", self.axis, INTERPRETABLE_AXES)
        _require_known("signal", self.signal, DOCUMENT_SIGNALS)
        _require_association("score", self.score)
        _require_association("full_embedding_reference", self.full_embedding_reference)
        _require_magnitude("untrained_upper", self.untrained_upper)
        _require_magnitude("label_free_reference", self.label_free_reference)

    @property
    def reference_difference(self) -> float:
        return self.score - self.label_free_reference

    @property
    def above_untrained_networks(self) -> bool:
        return self.interval.low > self.untrained_upper

    @property
    def beyond_label_free_reference(self) -> bool:
        return self.reference_difference_interval.low > 0.0


@dataclass(frozen=True)
class AxisSpecificity:
    axis: str
    dataset: str
    claimed_signal: str
    associations: Mapping[str, float]

    def __post_init__(self) -> None:
        _require_known("axis", self.axis, INTERPRETABLE_AXES)
        _require_every_rival(self.claimed_signal, self.associations)
        for signal, value in self.associations.items():
            _require_association(signal, value)

    @property
    def is_specific(self) -> bool:
        claimed = abs(self.associations[self.claimed_signal])
        return all(claimed > abs(self.associations[rival]) for rival in _rivals_of(self.claimed_signal))


@dataclass(frozen=True)
class AxisSpread:
    axis: str
    dataset: str
    standard_deviation: float
    fifth_percentile: float
    ninety_fifth_percentile: float

    def __post_init__(self) -> None:
        _require_known("axis", self.axis, INTERPRETABLE_AXES)
        if self.standard_deviation < 0.0:
            raise ValueError(f"standard_deviation must be non-negative, got {self.standard_deviation}")
        if self.fifth_percentile > self.ninety_fifth_percentile:
            raise ValueError("The fifth percentile cannot exceed the ninety-fifth percentile")


@dataclass(frozen=True)
class InterpretabilityReport:
    claimed: Tuple[AxisAssociation, ...]
    diagnostics: Tuple[AxisAssociation, ...]
    specificity: Tuple[AxisSpecificity, ...]
    spreads: Tuple[AxisSpread, ...]
    occupied_hue_bins: int
    hue_bin_count: int

    def __post_init__(self) -> None:
        if not self.claimed:
            raise ValueError("A report needs at least one claimed row")
        if not 0 <= self.occupied_hue_bins <= self.hue_bin_count:
            raise ValueError(f"Occupied hue bins {self.occupied_hue_bins} must lie in [0, {self.hue_bin_count}]")

    def specificity_for(self, axis: str) -> AxisSpecificity:
        for specificity in self.specificity:
            if specificity.axis == axis:
                return specificity
        raise KeyError(f"No specificity was measured for the {axis} axis")

    def spread_for(self, axis: str) -> AxisSpread:
        for spread in self.spreads:
            if spread.axis == axis:
                return spread
        raise KeyError(f"No spread was measured for the {axis} axis")
