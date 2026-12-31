import math
from typing import List, Optional

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array  # type: ignore
from scipy.spatial.distance import cosine  # type: ignore

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import (
    DistanceCalculator,
    NearestReferenceSearch,
    RankedReferences,
    nearest_by_distance_then_index,
)

FloatArray = npt.NDArray[np.float64]

MISMATCHED_BINS_MESSAGE = "Documents must have the same number of bins"
MAXIMUM_COSINE_DISTANCE = 2.0


def _shared_bin_count(documents: List[ColoredDocument]) -> int:
    bin_counts = {document.num_bins for document in documents}
    if len(bin_counts) > 1:
        raise ValueError(MISMATCHED_BINS_MESSAGE)
    return bin_counts.pop()


def _sparse_rows(histograms: List[FloatArray], num_bins: int) -> csr_array:
    supports = [np.flatnonzero(histogram) for histogram in histograms]
    row_starts = np.concatenate([[0], np.cumsum([len(support) for support in supports])])
    values = np.concatenate([histogram[support] for histogram, support in zip(histograms, supports, strict=True)])
    return csr_array((values, np.concatenate(supports), row_starts), shape=(len(histograms), num_bins))


class PreparedCosineReferences:
    def __init__(self, references: List[ColoredDocument], smoothing_epsilon: float) -> None:
        self.num_bins = _shared_bin_count(references)
        self.overflow_safe_scale = max(1.0, smoothing_epsilon)
        self.scaled_smoothing_epsilon = smoothing_epsilon / self.overflow_safe_scale
        histograms = [reference.histogram / self.overflow_safe_scale for reference in references]
        self.histograms = _sparse_rows(histograms, self.num_bins)
        self.masses = np.array([histogram.sum() for histogram in histograms])
        self.smoothed_norms = np.array([self._smoothed_norm(histogram) for histogram in histograms])

    def distances_to(self, query: ColoredDocument) -> FloatArray:
        if query.num_bins != self.num_bins:
            raise ValueError(MISMATCHED_BINS_MESSAGE)
        query_histogram = query.histogram / self.overflow_safe_scale
        smoothed_dot_products = (
            self.histograms @ query_histogram
            + self.scaled_smoothing_epsilon * (query_histogram.sum() + self.masses)
            + self.num_bins * self.scaled_smoothing_epsilon * self.scaled_smoothing_epsilon
        )
        similarities = smoothed_dot_products / (self._smoothed_norm(query_histogram) * self.smoothed_norms)
        return np.asarray(np.clip(1.0 - similarities, 0.0, MAXIMUM_COSINE_DISTANCE), dtype=np.float64)

    def _smoothed_norm(self, histogram: FloatArray) -> float:
        smoothed_squared_norm = (
            float(histogram @ histogram)
            + 2.0 * self.scaled_smoothing_epsilon * float(histogram.sum())
            + len(histogram) * self.scaled_smoothing_epsilon * self.scaled_smoothing_epsilon
        )
        return math.sqrt(smoothed_squared_norm)


class CosineHistogramDistanceCalculator(DistanceCalculator):
    def __init__(self, smoothing_epsilon: float = 1e-8) -> None:
        self.smoothing_epsilon = smoothing_epsilon

    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        if doc1.num_bins != doc2.num_bins:
            raise ValueError(MISMATCHED_BINS_MESSAGE)

        hist1_smoothed = doc1.histogram + self.smoothing_epsilon
        hist2_smoothed = doc2.histogram + self.smoothing_epsilon

        hist1_normalized = hist1_smoothed / hist1_smoothed.sum()
        hist2_normalized = hist2_smoothed / hist2_smoothed.sum()

        distance = cosine(hist1_normalized, hist2_normalized)

        return float(distance)

    def compute_distance_matrix(self, queries: List[ColoredDocument], references: List[ColoredDocument]) -> FloatArray:
        distances = np.empty((len(queries), len(references)), dtype=np.float64)
        if not queries or not references:
            return distances
        prepared = PreparedCosineReferences(references, self.smoothing_epsilon)
        for row, query in enumerate(queries):
            distances[row] = prepared.distances_to(query)
        return distances

    def index_references(self, references: List[ColoredDocument]) -> NearestReferenceSearch:
        prepared_references = PreparedCosineReferences(references, self.smoothing_epsilon) if references else None
        return PreparedCosineSearch(prepared_references)

    def metric_name(self) -> str:
        return "cosine"


class PreparedCosineSearch(NearestReferenceSearch):
    def __init__(self, prepared_references: Optional[PreparedCosineReferences]) -> None:
        self.prepared_references = prepared_references

    def nearest(self, query: ColoredDocument, k: int) -> RankedReferences:
        if k <= 0 or self.prepared_references is None:
            return []
        return nearest_by_distance_then_index(self.prepared_references.distances_to(query), k)
