from typing import List, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.interpretability_references import (
    BINARY_SIGNAL,
    CATEGORICAL_SIGNAL,
    CONTINUOUS_SIGNAL,
    SIGNAL_KINDS,
    InterpretabilityReferences,
)


class _StubReferences(InterpretabilityReferences):
    def label_free_projections(self, train_embeddings: npt.NDArray, embeddings: npt.NDArray) -> List[List[LabColor]]:
        return [[LabColor(50, 0, 0) for _ in embeddings]]

    def full_embedding_prediction(
        self, train_embeddings: npt.NDArray, train_signal: Sequence[float], embeddings: npt.NDArray, kind: str
    ) -> List[float]:
        return [0.0 for _ in embeddings]


class TestInterpretabilityReferences:
    def test_should_refuse_instantiation_when_the_references_are_abstract(self) -> None:
        with pytest.raises(TypeError):
            InterpretabilityReferences()  # type: ignore[abstract]

    def test_should_project_every_document_when_the_references_are_concrete(self) -> None:
        projections = _StubReferences().label_free_projections(np.zeros((2, 3)), np.zeros((4, 3)))

        assert len(projections[0]) == 4

    def test_should_name_binary_continuous_and_categorical_when_listing_signal_kinds(self) -> None:
        assert SIGNAL_KINDS == (BINARY_SIGNAL, CONTINUOUS_SIGNAL, CATEGORICAL_SIGNAL)
