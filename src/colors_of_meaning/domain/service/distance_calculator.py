from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from colors_of_meaning.domain.model.colored_document import ColoredDocument

RankedReferences = List[Tuple[int, float]]


def nearest_by_distance_then_index(
    distances: npt.NDArray[np.float64],
    k: int,
    reference_indices: Optional[npt.NDArray[np.int64]] = None,
) -> RankedReferences:
    indices = np.arange(len(distances)) if reference_indices is None else np.asarray(reference_indices)
    order = np.lexsort((indices, distances))[: max(k, 0)]
    return [(int(indices[position]), float(distances[position])) for position in order]


class NearestReferenceSearch(ABC):
    @abstractmethod
    def nearest(self, query: ColoredDocument, k: int) -> RankedReferences:
        raise NotImplementedError


class DistanceCalculator(ABC):
    @abstractmethod
    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        raise NotImplementedError

    @abstractmethod
    def metric_name(self) -> str:
        raise NotImplementedError

    def compute_distance_matrix(
        self, queries: List[ColoredDocument], references: List[ColoredDocument]
    ) -> npt.NDArray[np.float64]:
        distances = np.empty((len(queries), len(references)), dtype=np.float64)
        for row, query in enumerate(queries):
            for column, reference in enumerate(references):
                distances[row, column] = self.compute_distance(query, reference)
        return distances

    def index_references(self, references: List[ColoredDocument]) -> NearestReferenceSearch:
        return ExhaustiveNearestReferenceSearch(self, references)


class ExhaustiveNearestReferenceSearch(NearestReferenceSearch):
    def __init__(self, distance_calculator: DistanceCalculator, references: List[ColoredDocument]) -> None:
        self.distance_calculator = distance_calculator
        self.references = list(references)

    def nearest(self, query: ColoredDocument, k: int) -> RankedReferences:
        if k <= 0:
            return []
        distances = self.distance_calculator.compute_distance_matrix([query], self.references)[0]
        return nearest_by_distance_then_index(distances, k)
