import math
from typing import List, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import pointbiserialr, spearmanr  # type: ignore
from sklearn.metrics import adjusted_mutual_info_score  # type: ignore

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.interpretability_report import (
    CHROMA_AXIS,
    CONCRETENESS_SIGNAL,
    HUE_AXIS,
    LIGHTNESS_AXIS,
    SENTIMENT_SIGNAL,
    TOPIC_SIGNAL,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_evaluator import (
    SklearnInterpretabilityEvaluator,
    _bounded,
)

RESAMPLES = 40
SEED = 7
DOCUMENTS = 60
HUE_BIN_WIDTH = 2 * math.pi / 16


def _colours(lightness: Sequence[float], a_axis: Sequence[float], b_axis: Sequence[float]) -> List[LabColor]:
    return [
        LabColor.from_unclamped(float(light), float(a), float(b))
        for light, a, b in zip(lightness, a_axis, b_axis, strict=True)
    ]


def _hue_colours(angles: npt.NDArray, radius: float = 30.0) -> List[LabColor]:
    return _colours(np.full(len(angles), 50.0), radius * np.cos(angles), radius * np.sin(angles))


def _sentiment_data() -> Tuple[npt.NDArray, npt.NDArray]:
    generator = np.random.default_rng(3)
    labels = np.array([index % 2 for index in range(DOCUMENTS)], dtype=np.float64)
    lightness = 40.0 + 10.0 * labels + generator.normal(0.0, 4.0, DOCUMENTS)
    return labels, lightness


def _lightness_colours(lightness: npt.NDArray) -> List[LabColor]:
    return _colours(lightness, np.full(len(lightness), 5.0), np.full(len(lightness), 5.0))


def _noise_colours(seed: int) -> List[LabColor]:
    generator = np.random.default_rng(seed)
    return _colours(
        generator.uniform(30, 70, DOCUMENTS), generator.normal(0, 20, DOCUMENTS), generator.normal(0, 20, DOCUMENTS)
    )


def _request(
    colours: List[LabColor],
    signal: npt.NDArray,
    label_free: Sequence[List[LabColor]],
    axis: str = LIGHTNESS_AXIS,
    signal_name: str = SENTIMENT_SIGNAL,
    untrained: Sequence[List[LabColor]] = (),
    prediction: Sequence[float] = (),
) -> AssociationRequest:
    return AssociationRequest(
        axis=axis,
        signal=signal_name,
        dataset="IMDB",
        colours=colours,
        signal_values=list(signal),
        untrained_colours=list(untrained) or [_noise_colours(seed) for seed in range(5)],
        label_free_colours=list(label_free),
        full_embedding_prediction=list(prediction) or list(signal),
    )


def _point_biserial(values: npt.NDArray, labels: npt.NDArray) -> float:
    if np.unique(values).size < 2 or np.unique(labels).size < 2:
        return 0.0
    return float(pointbiserialr(labels, values).statistic)


def _reference_bootstrap(
    structured: npt.NDArray, reference: npt.NDArray, labels: npt.NDArray
) -> Tuple[List[float], List[float]]:
    generator = np.random.default_rng(SEED)
    scores, differences = [], []
    for _ in range(RESAMPLES):
        indices = generator.integers(0, len(labels), len(labels))
        score = _point_biserial(structured[indices], labels[indices])
        scores.append(score)
        differences.append(score - abs(_point_biserial(reference[indices], labels[indices])))
    return scores, differences


def _bias_corrected(samples: List[float], estimate: float) -> Tuple[float, float]:
    shift = float(np.mean(samples)) - estimate
    return float(np.percentile(samples, 2.5)) - shift, float(np.percentile(samples, 97.5)) - shift


def _estimator() -> SklearnInterpretabilityEvaluator:
    return SklearnInterpretabilityEvaluator(num_hue_bins=16, bootstrap_resamples=RESAMPLES, seed=SEED)


def _sentiment_request_parts() -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    labels, lightness = _sentiment_data()
    generator = np.random.default_rng(11)
    weak_reference = 50.0 + 2.0 * labels + generator.normal(0.0, 6.0, DOCUMENTS)
    return labels, lightness, weak_reference


class TestSklearnInterpretabilityEvaluatorScores:
    def test_should_use_point_biserial_when_lightness_meets_a_binary_signal(self) -> None:
        labels, lightness = _sentiment_data()

        score = _estimator().score(LIGHTNESS_AXIS, _lightness_colours(lightness), list(labels))

        assert score == pytest.approx(float(pointbiserialr(labels, lightness).statistic), abs=1e-12)

    def test_should_use_spearman_when_chroma_meets_a_continuous_signal(self) -> None:
        generator = np.random.default_rng(5)
        a_axis, b_axis = generator.normal(0, 10, DOCUMENTS), generator.normal(0, 10, DOCUMENTS)
        concreteness = np.hypot(a_axis, b_axis) + generator.normal(0, 3, DOCUMENTS)

        score = _estimator().score(CHROMA_AXIS, _colours(np.full(DOCUMENTS, 50.0), a_axis, b_axis), list(concreteness))

        assert score == pytest.approx(float(spearmanr(np.hypot(a_axis, b_axis), concreteness).statistic), abs=1e-12)

    def test_should_use_adjusted_mutual_information_when_hue_meets_a_categorical_signal(self) -> None:
        topics = np.array([index % 4 for index in range(DOCUMENTS)], dtype=np.float64)
        assigned = (topics + (np.arange(DOCUMENTS) < 12)) % 4
        angles = -math.pi + (assigned * 4 + 1.5) * (2 * math.pi / 16)
        expected_bins = (assigned * 4 + 1).astype(np.int64)

        score = _estimator().score(HUE_AXIS, _hue_colours(angles), list(topics))

        assert score == pytest.approx(float(adjusted_mutual_info_score(topics, expected_bins)), abs=1e-12)

    def test_should_score_a_perfect_topic_partition_as_one_when_each_topic_fills_one_hue_bin(self) -> None:
        topics = np.array([index % 4 for index in range(DOCUMENTS)], dtype=np.float64)
        angles = -math.pi + (topics * 4 + 0.5) * (2 * math.pi / 16)

        assert _estimator().score(HUE_AXIS, _hue_colours(angles), list(topics)) == pytest.approx(1.0)

    def test_should_score_zero_when_the_signal_is_constant(self) -> None:
        _, lightness = _sentiment_data()

        assert _estimator().score(LIGHTNESS_AXIS, _lightness_colours(lightness), [1.0] * DOCUMENTS) == 0.0

    def test_should_score_zero_when_the_axis_is_constant(self) -> None:
        labels, _ = _sentiment_data()

        assert _estimator().score(LIGHTNESS_AXIS, _lightness_colours(np.full(DOCUMENTS, 50.0)), list(labels)) == 0.0

    def test_should_score_zero_when_hue_occupies_one_bin(self) -> None:
        topics = np.array([index % 4 for index in range(DOCUMENTS)], dtype=np.float64)

        assert _estimator().score(HUE_AXIS, _hue_colours(np.full(DOCUMENTS, 0.3)), list(topics)) == 0.0

    def test_should_raise_when_the_axis_is_unknown(self) -> None:
        with pytest.raises(KeyError):
            _estimator().score("saturation", [LabColor(50, 1, 1)], [1.0])


class TestBoundedAssociation:
    def test_should_score_zero_when_the_statistic_is_undefined(self) -> None:
        assert _bounded(float("nan")) == 0.0

    def test_should_clamp_to_one_when_rounding_overshoots(self) -> None:
        assert _bounded(1.0000000002) == 1.0


class TestSklearnInterpretabilityEvaluatorHueBins:
    def test_should_share_the_last_bin_when_hue_reaches_the_negative_a_axis(self) -> None:
        just_below_pi = math.pi - 0.01
        colours = _colours([50.0, 50.0], [-30.0, 30.0 * math.cos(just_below_pi)], [0.0, 30.0 * math.sin(just_below_pi)])

        assert _estimator().occupied_hue_bins(colours) == 1

    def test_should_split_two_hues_when_they_straddle_a_bin_edge(self) -> None:
        edge = -math.pi + 5 * HUE_BIN_WIDTH

        assert _estimator().occupied_hue_bins(_hue_colours(np.array([edge - 0.01, edge + 0.01]))) == 2

    def test_should_share_a_bin_when_two_hues_sit_just_inside_its_edges(self) -> None:
        edge = -math.pi + 5 * HUE_BIN_WIDTH

        assert _estimator().occupied_hue_bins(_hue_colours(np.array([edge + 0.01, edge + HUE_BIN_WIDTH - 0.01]))) == 1

    def test_should_count_each_bin_once_when_several_colours_share_it(self) -> None:
        angles = np.array([-3.0, -1.0, 0.1, 0.12, 2.0])

        assert _estimator().occupied_hue_bins(_hue_colours(angles)) == 4

    def test_should_report_the_configured_bin_count_when_asked_for_hue_bins(self) -> None:
        assert SklearnInterpretabilityEvaluator(num_hue_bins=12).hue_bin_count() == 12


class TestSklearnInterpretabilityEvaluatorEstimate:
    def test_should_report_the_full_sample_score_when_estimating(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()

        association = _estimator().estimate(_request(_lightness_colours(lightness), labels, [_lightness_colours(weak)]))

        assert association.score == pytest.approx(_point_biserial(lightness, labels), abs=1e-12)

    def test_should_report_the_97_5th_percentile_when_summarising_untrained_scores(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        untrained = [_noise_colours(seed) for seed in range(9)]
        untrained_scores = [abs(_estimator().score(LIGHTNESS_AXIS, colours, list(labels))) for colours in untrained]

        association = _estimator().estimate(
            _request(_lightness_colours(lightness), labels, [_lightness_colours(weak)], untrained=untrained)
        )

        assert association.untrained_upper == pytest.approx(float(np.percentile(untrained_scores, 97.5)), abs=1e-12)

    def test_should_keep_the_stronger_projection_when_two_label_free_projections_are_given(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        strong = 45.0 + 8.0 * labels

        association = _estimator().estimate(
            _request(_lightness_colours(lightness), labels, [_lightness_colours(weak), _lightness_colours(strong)])
        )

        assert association.label_free_reference == pytest.approx(abs(_point_biserial(strong, labels)), abs=1e-12)

    def test_should_keep_the_stronger_projection_when_it_is_given_first(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        strong = 45.0 + 8.0 * labels

        association = _estimator().estimate(
            _request(_lightness_colours(lightness), labels, [_lightness_colours(strong), _lightness_colours(weak)])
        )

        assert association.label_free_reference == pytest.approx(abs(_point_biserial(strong, labels)), abs=1e-12)

    def test_should_keep_the_stronger_projection_when_its_sign_is_reversed(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        strong = 45.0 + 8.0 * labels

        association = _estimator().estimate(
            _request(
                _lightness_colours(lightness), labels, [_lightness_colours(weak), _lightness_colours(100.0 - strong)]
            )
        )

        assert association.label_free_reference == pytest.approx(abs(_point_biserial(strong, labels)), abs=1e-12)

    def test_should_take_the_label_free_reference_as_an_absolute_value_when_its_sign_is_reversed(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()

        association = _estimator().estimate(
            _request(_lightness_colours(lightness), labels, [_lightness_colours(100.0 - weak)])
        )

        assert association.label_free_reference == pytest.approx(abs(_point_biserial(weak, labels)), abs=1e-12)

    def test_should_bias_correct_the_score_interval_when_resampling_with_a_seed(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        scores, _ = _reference_bootstrap(lightness, weak, labels)

        association = _estimator().estimate(_request(_lightness_colours(lightness), labels, [_lightness_colours(weak)]))

        expected = _bias_corrected(scores, _point_biserial(lightness, labels))
        assert (association.interval.low, association.interval.high) == pytest.approx(expected, abs=1e-12)

    def test_should_difference_paired_resamples_when_the_score_is_positive(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        _, differences = _reference_bootstrap(lightness, weak, labels)
        estimate = _point_biserial(lightness, labels) - abs(_point_biserial(weak, labels))

        association = _estimator().estimate(_request(_lightness_colours(lightness), labels, [_lightness_colours(weak)]))

        expected = _bias_corrected(differences, estimate)
        interval = association.reference_difference_interval
        assert (interval.low, interval.high) == pytest.approx(expected, abs=1e-12)

    def test_should_difference_signed_resamples_when_the_score_straddles_zero(self) -> None:
        labels, _, weak = _sentiment_request_parts()
        unrelated = 50.0 + np.random.default_rng(23).normal(0.0, 5.0, DOCUMENTS)
        _, differences = _reference_bootstrap(unrelated, weak, labels)
        estimate = _point_biserial(unrelated, labels) - abs(_point_biserial(weak, labels))

        association = _estimator().estimate(_request(_lightness_colours(unrelated), labels, [_lightness_colours(weak)]))

        expected = _bias_corrected(differences, estimate)
        interval = association.reference_difference_interval
        assert (interval.low, interval.high) == pytest.approx(expected, abs=1e-12)

    def test_should_keep_the_difference_negative_when_the_score_is_reversed(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()

        association = _estimator().estimate(
            _request(_lightness_colours(100.0 - lightness), labels, [_lightness_colours(weak)])
        )

        assert association.reference_difference_interval.high < 0.0

    def test_should_return_identical_intervals_when_estimating_twice_on_one_instance(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        estimator = _estimator()
        request = _request(_lightness_colours(lightness), labels, [_lightness_colours(weak)])

        first, second = estimator.estimate(request), estimator.estimate(request)

        assert first.interval == second.interval

    def test_should_score_the_full_embedding_prediction_when_the_signal_is_binary(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        prediction = 0.2 + 0.6 * labels + np.linspace(-0.1, 0.1, DOCUMENTS)

        association = _estimator().estimate(
            _request(_lightness_colours(lightness), labels, [_lightness_colours(weak)], prediction=list(prediction))
        )

        assert association.full_embedding_reference == pytest.approx(_point_biserial(prediction, labels), abs=1e-12)

    def test_should_score_the_full_embedding_prediction_with_ami_when_the_signal_is_categorical(self) -> None:
        topics = np.array([index % 3 for index in range(DOCUMENTS)], dtype=np.float64)
        predicted = topics.copy()
        predicted[:6] = (predicted[:6] + 1) % 3
        angles = -math.pi + (topics * 5 + 0.5) * (2 * math.pi / 16)

        association = _estimator().estimate(
            _request(
                _hue_colours(angles),
                topics,
                [_hue_colours(np.linspace(-3, 3, DOCUMENTS))],
                axis=HUE_AXIS,
                signal_name=TOPIC_SIGNAL,
                prediction=list(predicted),
            )
        )

        assert association.full_embedding_reference == pytest.approx(
            float(adjusted_mutual_info_score(topics, predicted)), abs=1e-12
        )

    def test_should_name_point_biserial_when_the_signal_is_binary(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()

        association = _estimator().estimate(_request(_lightness_colours(lightness), labels, [_lightness_colours(weak)]))

        assert association.statistic == "point-biserial"

    def test_should_name_spearman_when_the_signal_is_continuous(self) -> None:
        labels, lightness, weak = _sentiment_request_parts()
        concreteness = labels + np.linspace(0.0, 0.5, DOCUMENTS)

        association = _estimator().estimate(
            _request(
                _lightness_colours(lightness),
                concreteness,
                [_lightness_colours(weak)],
                signal_name=CONCRETENESS_SIGNAL,
            )
        )

        assert association.statistic == "Spearman"

    def test_should_name_adjusted_mutual_information_when_the_axis_is_hue(self) -> None:
        topics = np.array([index % 3 for index in range(DOCUMENTS)], dtype=np.float64)

        association = _estimator().estimate(
            _request(
                _hue_colours(np.linspace(-3, 3, DOCUMENTS)),
                topics,
                [_hue_colours(np.linspace(-2, 2, DOCUMENTS))],
                axis=HUE_AXIS,
                signal_name=TOPIC_SIGNAL,
            )
        )

        assert association.statistic == "AMI"


class TestSklearnInterpretabilityEvaluatorSpread:
    def test_should_measure_deviation_and_percentiles_when_spreading_lightness(self) -> None:
        _, lightness = _sentiment_data()

        spread = _estimator().spread(LIGHTNESS_AXIS, "IMDB", _lightness_colours(lightness))

        assert (spread.standard_deviation, spread.fifth_percentile, spread.ninety_fifth_percentile) == pytest.approx(
            (float(np.std(lightness)), float(np.percentile(lightness, 5)), float(np.percentile(lightness, 95)))
        )

    def test_should_measure_distance_from_the_neutral_axis_when_spreading_chroma(self) -> None:
        spread = _estimator().spread(CHROMA_AXIS, "IMDB", _colours([50.0, 50.0], [3.0, 6.0], [4.0, 8.0]))

        assert spread.standard_deviation == pytest.approx(2.5)

    def test_should_raise_when_a_spread_is_requested_for_hue(self) -> None:
        with pytest.raises(ValueError, match="hue"):
            _estimator().spread(HUE_AXIS, "IMDB", _colours([50.0], [3.0], [4.0]))


class TestSklearnInterpretabilityEvaluatorConstruction:
    def test_should_raise_when_the_hue_bin_count_is_zero(self) -> None:
        with pytest.raises(ValueError, match="num_hue_bins"):
            SklearnInterpretabilityEvaluator(num_hue_bins=0)

    def test_should_raise_when_the_resample_count_is_zero(self) -> None:
        with pytest.raises(ValueError, match="bootstrap_resamples"):
            SklearnInterpretabilityEvaluator(bootstrap_resamples=0)
