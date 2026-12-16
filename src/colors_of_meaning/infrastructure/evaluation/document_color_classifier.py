import math
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import numpy.typing as npt

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DISTANCE_TIE_TOLERANCE,
    DocumentColorRetrievalCore,
)


class DocumentColorClassifier(Classifier):
    def __init__(self, core: DocumentColorRetrievalCore, k: int = 5) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.core = core
        self.k = k
        self._reference_labels: Optional[npt.NDArray[np.int64]] = None

    def fit(self, samples: List[EvaluationSample]) -> None:
        self.core.fit(samples)
        self._reference_labels = np.array([sample.label for sample in samples], dtype=np.int64)

    def predict(self, samples: List[EvaluationSample]) -> List[int]:
        if self._reference_labels is None:
            raise RuntimeError("Classifier must be fitted before prediction")
        reference_labels = self._reference_labels
        query_coordinates = self.core.coordinates_of([sample.text for sample in samples])
        return [
            winning_label(row, reference_labels, self.k)
            for chunk in self.core.distances_to_references(query_coordinates)
            for row in chunk
        ]

    def representation_bits_per_document(self) -> float:
        return self.core.representation_bits_per_document()


def winning_label(distances: npt.NDArray[np.float64], labels: npt.NDArray[np.int64], k: int) -> int:
    voter_distances = _voter_distances_by_label(distances, labels, k)
    return min(
        voter_distances,
        key=lambda label: (-len(voter_distances[label]), math.fsum(voter_distances[label]), label),
    )


def _voter_distances_by_label(
    distances: npt.NDArray[np.float64], labels: npt.NDArray[np.int64], k: int
) -> Dict[int, List[float]]:
    cut_off_index = min(k, len(distances)) - 1
    kth_distance = np.partition(distances, cut_off_index)[cut_off_index]
    voter_distances: Dict[int, List[float]] = defaultdict(list)
    for voter in np.flatnonzero(distances <= kth_distance + DISTANCE_TIE_TOLERANCE):
        voter_distances[int(labels[voter])].append(float(distances[voter]))
    return voter_distances
