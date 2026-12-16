from typing import Any, Dict, List, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.evaluation.document_color_classifier import (
    DocumentColorClassifier,
    winning_label,
)
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)

REFERENCE_PERMUTATION = [3, 0, 5, 1, 4, 2]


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


VECTORS: Dict[str, Sequence[float]] = {
    "ref-a": [10.0, 0.0, 0.0],
    "ref-b": [12.0, 1.0, 0.0],
    "ref-c": [50.0, 30.0, -30.0],
    "ref-d": [52.0, 31.0, -29.0],
    "ref-e": [90.0, -60.0, 60.0],
    "ref-f": [88.0, -61.0, 59.0],
    "query-near-a": [11.0, 0.0, 0.0],
    "query-near-c": [51.0, 30.0, -30.0],
    "query-near-e": [89.0, -60.0, 60.0],
    "query-between": [30.0, 15.0, -15.0],
}
REFERENCES = [
    EvaluationSample(text="ref-a", label=0, split="train"),
    EvaluationSample(text="ref-b", label=0, split="train"),
    EvaluationSample(text="ref-c", label=1, split="train"),
    EvaluationSample(text="ref-d", label=2, split="train"),
    EvaluationSample(text="ref-e", label=2, split="train"),
    EvaluationSample(text="ref-f", label=1, split="train"),
]
QUERIES = [
    EvaluationSample(text=text, label=0, split="test")
    for text in ["query-near-a", "query-near-c", "query-near-e", "query-between"]
]


SHARED_CODE_VECTORS: Dict[str, Sequence[float]] = {
    "shared-1": [33.0, -43.0, 42.0],
    "shared-2": [34.0, -42.0, 43.0],
    "shared-3": [32.0, -44.0, 41.0],
    "shared-4": [33.5, -43.5, 42.5],
    "shared-5": [32.5, -42.5, 41.5],
    "elsewhere": [90.0, 100.0, -100.0],
    "query-shared": [33.2, -43.1, 42.2],
}
SHARED_CODE_REFERENCES = [
    EvaluationSample(text=text, label=label, split="train")
    for text, label in [
        ("shared-1", 1),
        ("shared-2", 1),
        ("shared-3", 0),
        ("shared-4", 0),
        ("shared-5", 0),
        ("elsewhere", 2),
    ]
]
SHARED_CODE_QUERIES = [EvaluationSample(text="query-shared", label=0, split="test")]


def _classifier(k: int = 1) -> DocumentColorClassifier:
    core = DocumentColorRetrievalCore(_LookupEmbeddingAdapter(VECTORS), _CoordinateColorMapper())  # type: ignore[arg-type]
    return DocumentColorClassifier(core, k=k)


def _code_predictions(references: List[EvaluationSample], k: int) -> List[int]:
    core = DocumentColorRetrievalCore(
        _LookupEmbeddingAdapter(SHARED_CODE_VECTORS),  # type: ignore[arg-type]
        _CoordinateColorMapper(),
        codebook=ColorCodebook.create_uniform_grid(bins_per_dimension=4),
    )
    classifier = DocumentColorClassifier(core, k=k)
    classifier.fit(references)
    return classifier.predict(SHARED_CODE_QUERIES)


def _predictions(references: List[EvaluationSample], k: int) -> List[int]:
    classifier = _classifier(k)
    classifier.fit(references)
    return classifier.predict(QUERIES)


def _vote(distances: Sequence[float], labels: Sequence[int], k: int) -> int:
    return winning_label(np.array(distances, dtype=np.float64), np.array(labels, dtype=np.int64), k)


class TestWinningLabel:
    def test_should_choose_the_nearest_label_when_k_is_one(self) -> None:
        assert _vote([0.5, 3.0, 4.0], [2, 1, 1], k=1) == 2

    def test_should_count_every_reference_tied_at_the_kth_distance_when_more_than_k_tie(self) -> None:
        assert _vote([0.0] * 6, [1, 1, 1, 0, 0, 0], k=5) == 0

    def test_should_count_references_as_tied_when_they_lie_within_the_tie_tolerance(self) -> None:
        assert _vote([1.0, 1.0 + 5e-10, 1.0 + 5e-10, 2.0], [1, 0, 0, 1], k=1) == 0

    def test_should_not_count_references_as_tied_when_they_lie_beyond_the_tie_tolerance(self) -> None:
        assert _vote([1.0, 1.0 + 1e-6, 1.0 + 1e-6, 2.0], [1, 0, 0, 1], k=1) == 1

    def test_should_break_a_vote_tie_by_the_smaller_summed_distance_when_labels_have_equal_voters(self) -> None:
        assert _vote([1.0, 2.0], [1, 0], k=2) == 1

    def test_should_compare_summed_not_nearest_distances_when_breaking_a_vote_tie(self) -> None:
        assert _vote([0.1, 0.9, 0.4, 0.5], [1, 1, 0, 0], k=4) == 0

    def test_should_break_a_vote_and_distance_tie_by_the_lower_label_when_both_are_equal(self) -> None:
        assert _vote([1.0, 1.0], [3, 2], k=2) == 2

    def test_should_let_every_reference_vote_when_there_are_fewer_than_k(self) -> None:
        assert _vote([1.0, 2.0, 3.0], [0, 1, 1], k=5) == 1

    def test_should_sum_voter_distances_identically_when_the_reference_order_is_reversed(self) -> None:
        forward = _vote([0.1, 0.2, 0.3, 0.3, 0.2, 0.1], [0, 0, 0, 1, 1, 1], k=6)
        backward = _vote([0.3, 0.2, 0.1, 0.1, 0.2, 0.3], [0, 0, 0, 1, 1, 1], k=6)

        assert (forward, backward) == (0, 0)


class TestDocumentColorClassifier:
    def test_should_predict_the_label_of_the_nearest_document_colour_when_k_is_one(self) -> None:
        assert _predictions(REFERENCES, k=1) == [0, 1, 2, 0]

    def test_should_predict_identically_when_the_references_are_permuted(self) -> None:
        permuted = [REFERENCES[index] for index in REFERENCE_PERMUTATION]

        assert _predictions(permuted, k=3) == _predictions(REFERENCES, k=3)

    def test_should_predict_identically_when_the_references_are_reversed(self) -> None:
        assert _predictions(list(reversed(REFERENCES)), k=3) == _predictions(REFERENCES, k=3)

    def test_should_resolve_three_way_label_ties_by_summed_distance_when_k_is_three(self) -> None:
        assert _predictions(REFERENCES, k=3) == [0, 1, 2, 0]

    def test_should_let_every_reference_sharing_the_kth_code_vote_when_storing_codes(self) -> None:
        assert _code_predictions(SHARED_CODE_REFERENCES, k=2) == [0]

    def test_should_predict_identically_when_references_sharing_codes_are_reversed(self) -> None:
        reversed_references = list(reversed(SHARED_CODE_REFERENCES))

        assert _code_predictions(reversed_references, k=2) == _code_predictions(SHARED_CODE_REFERENCES, k=2)

    def test_should_return_no_predictions_when_there_are_no_queries(self) -> None:
        classifier = _classifier()
        classifier.fit(REFERENCES)

        assert classifier.predict([]) == []

    def test_should_raise_when_predicting_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            _classifier().predict(QUERIES)

    def test_should_report_the_core_representation_size_when_fitted(self) -> None:
        classifier = _classifier()
        classifier.fit(REFERENCES)

        assert classifier.representation_bits_per_document() == 96.0

    def test_should_raise_when_k_is_not_positive(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            _classifier(k=0)
