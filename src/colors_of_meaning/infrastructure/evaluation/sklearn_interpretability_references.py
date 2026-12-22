from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import numpy.typing as npt
from sklearn.decomposition import PCA  # type: ignore
from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore

from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.interpretability_references import (
    BINARY_SIGNAL,
    CATEGORICAL_SIGNAL,
    CONTINUOUS_SIGNAL,
    InterpretabilityReferences,
)

DEFAULT_SEED = 42
LABEL_FREE_COMPONENTS = 3
VARIANCE_ORDER = (0, 1, 2)
TOP_TWO_COMPONENTS_AS_HUE = (2, 0, 1)
NEUTRAL_LIGHTNESS = 50.0
LIGHTNESS_PER_DEVIATION = 12.5
OPPONENT_PER_DEVIATION = 25.0
LOGISTIC_ITERATIONS = 2000
RIDGE_PENALTY = 1.0

Predictor = Callable[[npt.NDArray, npt.NDArray, npt.NDArray], npt.NDArray]


def _upper_class_probability(train: npt.NDArray, signal: npt.NDArray, embeddings: npt.NDArray) -> npt.NDArray:
    return np.asarray(
        LogisticRegression(max_iter=LOGISTIC_ITERATIONS).fit(train, signal).predict_proba(embeddings)[:, 1]
    )


def _ridge_prediction(train: npt.NDArray, signal: npt.NDArray, embeddings: npt.NDArray) -> npt.NDArray:
    return np.asarray(Ridge(alpha=RIDGE_PENALTY).fit(train, signal).predict(embeddings))


def _predicted_class(train: npt.NDArray, signal: npt.NDArray, embeddings: npt.NDArray) -> npt.NDArray:
    return np.asarray(LogisticRegression(max_iter=LOGISTIC_ITERATIONS).fit(train, signal).predict(embeddings))


_PREDICTORS: Dict[str, Predictor] = {
    BINARY_SIGNAL: _upper_class_probability,
    CONTINUOUS_SIGNAL: _ridge_prediction,
    CATEGORICAL_SIGNAL: _predicted_class,
}


class SklearnInterpretabilityReferences(InterpretabilityReferences):
    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self._seed = seed

    def label_free_projections(self, train_embeddings: npt.NDArray, embeddings: npt.NDArray) -> List[List[LabColor]]:
        analysis = PCA(n_components=LABEL_FREE_COMPONENTS, random_state=self._seed).fit(train_embeddings)
        training_deviation = analysis.transform(train_embeddings).std(axis=0)
        standardised = analysis.transform(embeddings) / training_deviation
        return [self._colours(standardised, order) for order in (VARIANCE_ORDER, TOP_TWO_COMPONENTS_AS_HUE)]

    def full_embedding_prediction(
        self,
        train_embeddings: npt.NDArray,
        train_signal: Sequence[float],
        embeddings: npt.NDArray,
        kind: str,
    ) -> List[float]:
        if kind not in _PREDICTORS:
            raise ValueError(f"Unknown signal kind {kind!r}; expected one of {sorted(_PREDICTORS)}")
        prediction = _PREDICTORS[kind](train_embeddings, np.asarray(train_signal, dtype=np.float64), embeddings)
        return [float(value) for value in prediction]

    @staticmethod
    def _colours(standardised: npt.NDArray, order: Tuple[int, int, int]) -> List[LabColor]:
        lightness, a_axis, b_axis = order
        return [
            LabColor.from_unclamped(
                NEUTRAL_LIGHTNESS + LIGHTNESS_PER_DEVIATION * row[lightness],
                OPPONENT_PER_DEVIATION * row[a_axis],
                OPPONENT_PER_DEVIATION * row[b_axis],
            )
            for row in standardised
        ]
