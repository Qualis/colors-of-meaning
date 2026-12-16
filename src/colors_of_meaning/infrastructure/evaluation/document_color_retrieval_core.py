import math
from typing import Iterator, List, Optional

import numpy as np
import numpy.typing as npt

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)

DISTANCE_TIE_TOLERANCE = 1e-9
LAB_COMPONENT_BITS = 32
LAB_COMPONENTS = 3


class DocumentColorRetrievalCore:
    def __init__(
        self,
        embedding_adapter: SentenceEmbeddingAdapter,
        color_mapper: ColorMapper,
        codebook: Optional[ColorCodebook] = None,
        query_chunk_size: int = 512,
    ) -> None:
        if query_chunk_size <= 0:
            raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")
        self.embedding_adapter = embedding_adapter
        self.color_mapper = color_mapper
        self.codebook = codebook
        self.query_chunk_size = query_chunk_size
        self.reference_samples: List[EvaluationSample] = []
        self.stored_representation: Optional[npt.NDArray] = None
        self._reference_coordinates: Optional[npt.NDArray[np.float64]] = None
        self._palette_coordinates: Optional[npt.NDArray[np.float64]] = (
            None if codebook is None else np.array([color.to_tuple() for color in codebook.colors], dtype=np.float64)
        )

    def fit(self, samples: List[EvaluationSample]) -> None:
        if not samples:
            raise ValueError("Document colour controls need at least one reference")
        self.reference_samples = list(samples)
        self.stored_representation = self._stored_form([sample.text for sample in samples])
        self._reference_coordinates = self._coordinates_from_stored(self.stored_representation)

    def coordinates_of(self, texts: List[str]) -> npt.NDArray[np.float64]:
        if not texts:
            return np.empty((0, LAB_COMPONENTS), dtype=np.float64)
        return self._coordinates_from_stored(self._stored_form(texts))

    def distances_to_references(self, query_coordinates: npt.NDArray[np.float64]) -> Iterator[npt.NDArray[np.float64]]:
        references = self._fitted_reference_coordinates()
        return (
            _euclidean_distances(query_coordinates[start : start + self.query_chunk_size], references)
            for start in range(0, len(query_coordinates), self.query_chunk_size)
        )

    def representation_bits_per_document(self) -> float:
        self._fitted_reference_coordinates()
        if self.codebook is None:
            return float(LAB_COMPONENTS * LAB_COMPONENT_BITS)
        return math.log2(self.codebook.num_bins)

    def _stored_form(self, texts: List[str]) -> npt.NDArray:
        embeddings = self.embedding_adapter.encode_batch(texts, batch_size=32, show_progress=False)
        colors = self.color_mapper.embed_batch_to_lab(embeddings)
        if self.codebook is None:
            return np.array([color.to_tuple() for color in colors], dtype=np.float32)
        return self.codebook.quantize_batch(colors)

    def _coordinates_from_stored(self, stored: npt.NDArray) -> npt.NDArray[np.float64]:
        if self._palette_coordinates is None:
            return stored.astype(np.float64)
        return np.asarray(self._palette_coordinates[stored], dtype=np.float64)

    def _fitted_reference_coordinates(self) -> npt.NDArray[np.float64]:
        if self._reference_coordinates is None:
            raise RuntimeError("Document colour core must be fitted before measuring distances")
        return self._reference_coordinates


def _euclidean_distances(
    queries: npt.NDArray[np.float64], references: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.asarray(np.linalg.norm(queries[:, None, :] - references[None, :, :], axis=2), dtype=np.float64)
