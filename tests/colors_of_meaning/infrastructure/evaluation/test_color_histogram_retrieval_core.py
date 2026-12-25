import numpy as np
import pytest
from unittest.mock import Mock, create_autospec, patch

from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core import (
    ColorHistogramRetrievalCore,
)
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator


def _core(distance_side_effect: list | None = None) -> ColorHistogramRetrievalCore:
    embedding_adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedding_adapter.encode_document_sentences.return_value = np.array([[0.1, 0.2, 0.3]])
    encode_use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    encode_use_case.execute.return_value = ColoredDocument(
        histogram=np.array([0.25, 0.25, 0.25, 0.25]), document_id="doc"
    )
    distance_calculator = create_autospec(DistanceCalculator, instance=True)
    if distance_side_effect is None:
        distance_calculator.compute_distance.return_value = 0.5
    else:
        distance_calculator.compute_distance.side_effect = distance_side_effect
    return ColorHistogramRetrievalCore(embedding_adapter, encode_use_case, distance_calculator, num_candidates=100)


def _train_samples() -> list:
    return [EvaluationSample(text=f"train {index}", label=index % 2, split="train") for index in range(4)]


def _query() -> EvaluationSample:
    return EvaluationSample(text="query", label=0, split="test")


class TestColorHistogramRetrievalCore:
    @patch("hnswlib.Index")
    def test_should_rank_candidates_in_non_decreasing_distance_order(self, mock_index_class: Mock) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.array([[0.1, 0.2, 0.3, 0.4]]))
        core = _core(distance_side_effect=[0.4, 0.1, 0.3, 0.2])
        core.fit(_train_samples())

        ranked = core.rank(_query(), k=4, document_id="query")

        assert [distance for _, distance in ranked] == [0.1, 0.2, 0.3, 0.4]

    @patch("hnswlib.Index")
    def test_should_return_training_indices_ordered_by_distance(self, mock_index_class: Mock) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.array([[0.1, 0.2, 0.3, 0.4]]))
        core = _core(distance_side_effect=[0.4, 0.1, 0.3, 0.2])
        core.fit(_train_samples())

        ranked = core.rank(_query(), k=4, document_id="query")

        assert [index for index, _ in ranked] == [1, 3, 2, 0]

    @patch("hnswlib.Index")
    def test_should_truncate_ranking_to_k(self, mock_index_class: Mock) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.array([[0.1, 0.2, 0.3, 0.4]]))
        core = _core(distance_side_effect=[0.4, 0.1, 0.3, 0.2])
        core.fit(_train_samples())

        ranked = core.rank(_query(), k=2, document_id="query")

        assert len(ranked) == 2

    def test_should_return_empty_ranking_when_k_is_not_positive(self) -> None:
        core = _core()

        assert core.rank(_query(), k=0, document_id="query") == []

    def test_should_reject_fitting_when_there_are_no_training_samples(self) -> None:
        with pytest.raises(ValueError, match="Colour histogram retrieval needs at least one training sample"):
            _core().fit([])


def _documents_of_unequal_code_counts(bins: int) -> list:
    histogram = np.full(bins, 1.0 / bins)
    return [
        ColoredDocument(histogram=histogram, color_sequence=[5]),
        ColoredDocument(histogram=histogram, color_sequence=[1, 2, 3]),
        ColoredDocument(histogram=histogram, color_sequence=[7]),
        ColoredDocument(histogram=histogram, color_sequence=[4, 4, 9, 9, 1]),
    ]


def _core_of_unequal_code_count_documents() -> ColorHistogramRetrievalCore:
    embedding_adapter = Mock()
    embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]
    encode_use_case = Mock()
    encode_use_case.execute.side_effect = _documents_of_unequal_code_counts(64)
    return ColorHistogramRetrievalCore(embedding_adapter, encode_use_case, Mock(), num_candidates=100)


class TestColorHistogramRetrievalCoreRepresentationSize:
    @patch("hnswlib.Index")
    def test_should_report_bits_per_code_times_mean_codes_per_document_when_fitted(
        self, mock_index_class: Mock
    ) -> None:
        core = _core_of_unequal_code_count_documents()
        core.fit(_train_samples())

        assert core.representation_bits_per_document() == 15.0

    def test_should_raise_when_reporting_size_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            _core().representation_bits_per_document()
