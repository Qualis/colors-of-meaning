from typing import Any, Dict, List, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)
from colors_of_meaning.infrastructure.evaluation.document_color_retriever import DocumentColorRetriever


class _CoordinateColorMapper(ColorMapper):
    def embed_to_lab(self, embedding: npt.NDArray) -> LabColor:
        return self.embed_batch_to_lab(np.asarray(embedding).reshape(1, -1))[0]

    def embed_batch_to_lab(self, embeddings: npt.NDArray) -> List[LabColor]:
        return [LabColor(l=float(row[0]), a=float(row[1]), b=float(row[2])) for row in np.asarray(embeddings)]

    def train(self, embeddings: npt.NDArray, epochs: int, learning_rate: float) -> None:
        return None

    def epoch_checkpoints(self) -> List[Any]:
        return []

    def restore_checkpoint(self, checkpoint: Any) -> None:
        return None

    def save_weights(self, path: str) -> None:
        return None

    def load_weights(self, path: str) -> None:
        return None


class _LookupEmbeddingAdapter:
    def __init__(self, vectors: Dict[str, Sequence[float]]) -> None:
        self.vectors = vectors

    def encode_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> npt.NDArray:
        return np.array([self.vectors[text] for text in texts], dtype=np.float64)


TWIN_TEXTS = [f"twin-{index:02d}" for index in range(20)]
VECTORS: Dict[str, Sequence[float]] = {
    "far": [90.0, 0.0, 0.0],
    "near": [11.0, 0.0, 0.0],
    "query": [10.0, 0.0, 0.0],
    **{text: [20.0, 0.0, 0.0] for text in TWIN_TEXTS},
}
REFERENCE_TEXTS = ["far", *TWIN_TEXTS[:10], "near", *TWIN_TEXTS[10:]]
REFERENCES = [EvaluationSample(text=text, label=index, split="train") for index, text in enumerate(REFERENCE_TEXTS)]
QUERY = EvaluationSample(text="query", label=0, split="test")


def _fitted_retriever() -> DocumentColorRetriever:
    core = DocumentColorRetrievalCore(_LookupEmbeddingAdapter(VECTORS), _CoordinateColorMapper())  # type: ignore[arg-type]
    retriever = DocumentColorRetriever(core)
    retriever.fit(REFERENCES)
    return retriever


def _texts(results: List[Any]) -> List[str]:
    return [sample.text for sample, _ in results]


class TestDocumentColorRetriever:
    def test_should_rank_references_by_increasing_colour_distance_when_searching(self) -> None:
        assert _texts(_fitted_retriever().search(QUERY, k=2)) == ["near", "twin-00"]

    def test_should_return_the_colour_distance_of_each_result_when_searching(self) -> None:
        assert [distance for _, distance in _fitted_retriever().search(QUERY, k=2)] == [1.0, 10.0]

    def test_should_keep_reference_order_for_equal_distances_when_searching(self) -> None:
        assert _texts(_fitted_retriever().search(QUERY, k=21))[1:] == TWIN_TEXTS

    def test_should_cap_the_results_at_the_reference_count_when_k_exceeds_it(self) -> None:
        assert len(_fitted_retriever().search(QUERY, k=100)) == 22

    def test_should_return_no_results_when_k_is_not_positive(self) -> None:
        assert _fitted_retriever().search(QUERY, k=-1) == []

    def test_should_raise_when_searching_before_fit(self) -> None:
        core = DocumentColorRetrievalCore(_LookupEmbeddingAdapter(VECTORS), _CoordinateColorMapper())  # type: ignore[arg-type]

        with pytest.raises(RuntimeError, match="must be fitted"):
            DocumentColorRetriever(core).search(QUERY, k=1)
