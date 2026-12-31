import heapq
import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.distance_calculator import (
    DistanceCalculator,
    NearestReferenceSearch,
    RankedReferences,
)
from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)

HistogramKey = Tuple[int, bytes, bytes]


def _histogram_key(document: ColoredDocument) -> HistogramKey:
    used_colours = np.flatnonzero(document.histogram)
    return document.num_bins, used_colours.tobytes(), document.histogram[used_colours].tobytes()


def _members_of_each_distinct_histogram(documents: List[ColoredDocument]) -> List[List[int]]:
    members_by_key: Dict[HistogramKey, List[int]] = {}
    for index, document in enumerate(documents):
        members_by_key.setdefault(_histogram_key(document), []).append(index)
    return list(members_by_key.values())


class ColorHistogramRetrievalCore:
    def __init__(
        self,
        embedding_adapter: SentenceEmbeddingAdapter,
        encode_use_case: EncodeDocumentUseCase,
        distance_calculator: DistanceCalculator,
    ) -> None:
        self.embedding_adapter = embedding_adapter
        self.encode_use_case = encode_use_case
        self.distance_calculator = distance_calculator
        self.training_samples: List[EvaluationSample] = []
        self.training_docs: List[ColoredDocument] = []
        self.distinct_histogram_members: List[List[int]] = []
        self.index: Optional[NearestReferenceSearch] = None
        self.histogram_dim: Optional[int] = None

    def fit(self, samples: List[EvaluationSample]) -> None:
        if not samples:
            raise ValueError("Colour histogram retrieval needs at least one training sample")
        self.training_samples = list(samples)
        self.training_docs = [
            self.encode_use_case.execute(
                self.embedding_adapter.encode_document_sentences(sample.text), document_id=f"train_{idx}"
            )
            for idx, sample in enumerate(self.training_samples)
        ]
        self.distinct_histogram_members = _members_of_each_distinct_histogram(self.training_docs)
        distinct_documents = [self.training_docs[members[0]] for members in self.distinct_histogram_members]
        self.index = self.distance_calculator.index_references(distinct_documents)
        self.histogram_dim = self.training_docs[0].num_bins
        self._log_fit()

    def representation_bits_per_document(self) -> float:
        if self.index is None or self.histogram_dim is None:
            raise RuntimeError("Retrieval core must be fitted before reporting its representation size")
        mean_codes = float(np.mean([len(document.color_sequence or []) for document in self.training_docs]))
        return math.log2(self.histogram_dim) * mean_codes

    def rank(self, query: EvaluationSample, k: int, document_id: str) -> RankedReferences:
        if k <= 0:
            return []

        query_doc = self.encode_use_case.execute(
            self.embedding_adapter.encode_document_sentences(query.text), document_id=document_id
        )
        nearest_groups = self.index.nearest(query_doc, k)  # type: ignore[union-attr]
        return self._nearest_members(nearest_groups, k)

    def _nearest_members(self, nearest_groups: RankedReferences, k: int) -> RankedReferences:
        candidates = (
            (distance, member)
            for group, distance in nearest_groups
            for member in self.distinct_histogram_members[group][:k]
        )
        return [(member, distance) for distance, member in heapq.nsmallest(k, candidates)]

    def _log_fit(self) -> None:
        logger.info(
            "Indexed colour histograms for exact nearest-neighbour search",
            extra={
                "correlation_id": current_correlation_id(),
                "metric": self.distance_calculator.metric_name(),
                "training_documents": len(self.training_docs),
                "distinct_histograms": len(self.distinct_histogram_members),
            },
        )
