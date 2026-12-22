from abc import ABC, abstractmethod
from typing import List, Sequence

import numpy.typing as npt

from colors_of_meaning.domain.model.lab_color import LabColor

BINARY_SIGNAL = "binary"
CONTINUOUS_SIGNAL = "continuous"
CATEGORICAL_SIGNAL = "categorical"
SIGNAL_KINDS = (BINARY_SIGNAL, CONTINUOUS_SIGNAL, CATEGORICAL_SIGNAL)


class InterpretabilityReferences(ABC):
    @abstractmethod
    def label_free_projections(self, train_embeddings: npt.NDArray, embeddings: npt.NDArray) -> List[List[LabColor]]:
        raise NotImplementedError

    @abstractmethod
    def full_embedding_prediction(
        self,
        train_embeddings: npt.NDArray,
        train_signal: Sequence[float],
        embeddings: npt.NDArray,
        kind: str,
    ) -> List[float]:
        raise NotImplementedError
