from typing import List
from collections import Counter

from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core import (
    ColorHistogramRetrievalCore,
)


class ColorHistogramClassifier(Classifier):
    def __init__(
        self,
        embedding_adapter: SentenceEmbeddingAdapter,
        encode_use_case: EncodeDocumentUseCase,
        distance_calculator: DistanceCalculator,
        k: int = 5,
        num_candidates: int = 100,
        M: int = 16,  # noqa: N803
        ef_construction: int = 200,
        ef: int = 50,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        self.core = ColorHistogramRetrievalCore(
            embedding_adapter,
            encode_use_case,
            distance_calculator,
            num_candidates=num_candidates,
            M=M,
            ef_construction=ef_construction,
            ef=ef,
        )
        self.k = k

    def fit(self, samples: List[EvaluationSample]) -> None:
        self.core.fit(samples)

    def predict(self, samples: List[EvaluationSample]) -> List[int]:
        if self.core.index is None:
            raise RuntimeError("Classifier must be fitted before prediction")

        return [self._predict_one(sample, idx) for idx, sample in enumerate(samples)]

    def representation_bits_per_document(self) -> float:
        return self.core.representation_bits_per_document()

    def _predict_one(self, sample: EvaluationSample, idx: int) -> int:
        ranked = self.core.rank(sample, self.k, document_id=f"test_{idx}")
        neighbor_labels = [self.core.training_samples[index].label for index, _ in ranked]
        return self._majority_vote(neighbor_labels)

    def _majority_vote(self, labels: List[int]) -> int:
        if not labels:
            raise ValueError("cannot take a majority vote over no neighbours")
        counter = Counter(labels)
        return counter.most_common(1)[0][0]
