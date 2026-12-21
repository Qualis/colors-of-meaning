from typing import Tuple

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr  # type: ignore
from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore

from colors_of_meaning.domain.service.interpretability_references import (
    BINARY_SIGNAL,
    CATEGORICAL_SIGNAL,
    CONTINUOUS_SIGNAL,
)
from colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_references import (
    SklearnInterpretabilityReferences,
)

FEATURES = 8


def _embeddings(count: int, seed: int) -> npt.NDArray:
    generator = np.random.default_rng(seed)
    scales = np.array([6.0, 3.0, 1.5] + [0.1] * (FEATURES - 3))
    return generator.uniform(-1.0, 1.0, (count, FEATURES)) * scales


def _split() -> Tuple[npt.NDArray, npt.NDArray]:
    return _embeddings(300, 1), _embeddings(120, 2)


def _channel(colours: list, index: int) -> npt.NDArray:
    return np.array([colour.to_tuple()[index] for colour in colours])


def _rank_agreement(first: npt.NDArray, second: npt.NDArray) -> float:
    return abs(float(spearmanr(first, second).statistic))


def _train_signal(train: npt.NDArray) -> npt.NDArray:
    return (train[:, 0] + 0.5 * train[:, 1] > 0).astype(np.float64)


class TestSklearnInterpretabilityReferencesProjections:
    def test_should_return_two_full_projections_when_projecting_without_labels(self) -> None:
        train, test = _split()

        projections = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert [len(projection) for projection in projections] == [120, 120]

    def test_should_read_lightness_from_the_first_component_when_in_variance_order(self) -> None:
        train, test = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(variance_order, 0), test[:, 0]) > 0.99

    def test_should_read_lightness_from_the_third_component_when_the_top_two_carry_hue(self) -> None:
        train, test = _split()

        _, top_two_hue = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(top_two_hue, 0), test[:, 2]) > 0.99

    def test_should_read_the_a_axis_from_the_first_component_when_the_top_two_carry_hue(self) -> None:
        train, test = _split()

        _, top_two_hue = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(top_two_hue, 1), test[:, 0]) > 0.99

    def test_should_read_the_b_axis_from_the_second_component_when_the_top_two_carry_hue(self) -> None:
        train, test = _split()

        _, top_two_hue = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(top_two_hue, 2), test[:, 1]) > 0.99

    def test_should_read_the_a_axis_from_the_second_component_when_in_variance_order(self) -> None:
        train, test = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(variance_order, 1), test[:, 1]) > 0.99

    def test_should_read_the_b_axis_from_the_third_component_when_in_variance_order(self) -> None:
        train, test = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, test)

        assert _rank_agreement(_channel(variance_order, 2), test[:, 2]) > 0.99

    def test_should_divide_by_the_training_deviation_when_the_projected_set_is_wider(self) -> None:
        train, _ = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, 2.0 * train)

        assert float(np.std(_channel(variance_order, 0))) == pytest.approx(25.0)

    def test_should_scale_lightness_to_twelve_and_a_half_when_projecting_training_data(self) -> None:
        train, _ = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, train)

        assert float(np.std(_channel(variance_order, 0))) == pytest.approx(12.5)

    def test_should_scale_the_b_axis_to_twenty_five_when_projecting_training_data(self) -> None:
        train, _ = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, train)

        assert float(np.std(_channel(variance_order, 2))) == pytest.approx(25.0)

    def test_should_centre_lightness_on_fifty_when_projecting_training_data(self) -> None:
        train, _ = _split()

        variance_order, _ = SklearnInterpretabilityReferences().label_free_projections(train, train)

        assert float(np.mean(_channel(variance_order, 0))) == pytest.approx(50.0)


class TestSklearnInterpretabilityReferencesPredictions:
    def test_should_predict_the_upper_class_probability_when_the_signal_is_binary(self) -> None:
        train, test = _split()
        signal = _train_signal(train)
        expected = LogisticRegression(max_iter=2000).fit(train, signal).predict_proba(test)[:, 1]

        prediction = SklearnInterpretabilityReferences().full_embedding_prediction(
            train, list(signal), test, BINARY_SIGNAL
        )

        assert prediction == pytest.approx(list(expected))

    def test_should_predict_a_ridge_regression_when_the_signal_is_continuous(self) -> None:
        train, test = _split()
        signal = train[:, 0] - train[:, 2]
        expected = Ridge(alpha=1.0).fit(train, signal).predict(test)

        prediction = SklearnInterpretabilityReferences().full_embedding_prediction(
            train, list(signal), test, CONTINUOUS_SIGNAL
        )

        assert prediction == pytest.approx(list(expected))

    def test_should_predict_a_class_when_the_signal_is_categorical(self) -> None:
        train, test = _split()
        signal = np.digitize(train[:, 0], [-2.0, 2.0]).astype(np.float64)
        expected = LogisticRegression(max_iter=2000).fit(train, signal).predict(test)

        prediction = SklearnInterpretabilityReferences().full_embedding_prediction(
            train, list(signal), test, CATEGORICAL_SIGNAL
        )

        assert prediction == list(expected)

    def test_should_raise_when_the_signal_kind_is_unknown(self) -> None:
        train, test = _split()

        with pytest.raises(ValueError, match="ordinal"):
            SklearnInterpretabilityReferences().full_embedding_prediction(train, [0.0] * 300, test, "ordinal")
