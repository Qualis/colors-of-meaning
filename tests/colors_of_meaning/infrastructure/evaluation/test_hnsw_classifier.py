from typing import List, Tuple

import pytest
import numpy as np
from unittest.mock import Mock, create_autospec, patch

from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.hnsw_classifier import HNSWClassifier
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample

TRAINING_EMBEDDINGS = [
    [0.1, 0.2, 0.3, 0.4],
    [0.5, 0.6, 0.7, 0.8],
    [0.2, 0.3, 0.4, 0.5],
    [0.6, 0.7, 0.8, 0.9],
]
TRAINING_TEXTS = ["cat on mat", "dog in park", "cats are pets", "dogs play ball"]


def _embedding_adapter() -> Mock:
    adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    adapter.encode_batch.return_value = TRAINING_EMBEDDINGS
    return adapter


def _training_samples() -> List[EvaluationSample]:
    return [
        EvaluationSample(text=text, label=label, split="train")
        for text, label in zip(TRAINING_TEXTS, [0, 1, 0, 1], strict=True)
    ]


def _fit_with_mocked_index(mock_index_class: Mock, k: int = 3) -> Tuple[HNSWClassifier, Mock, Mock]:
    mock_index = Mock()
    mock_index_class.return_value = mock_index
    adapter = _embedding_adapter()
    classifier = HNSWClassifier(embedding_adapter=adapter, M=16, ef_construction=200, k=k, ef=50)
    classifier.fit(_training_samples())
    return classifier, mock_index, adapter


def _predict_with_neighbours(mock_index_class: Mock, neighbours: List[List[int]]) -> List[int]:
    classifier, mock_index, adapter = _fit_with_mocked_index(mock_index_class)
    mock_index.knn_query.return_value = (np.array(neighbours), np.zeros((len(neighbours), len(neighbours[0]))))
    adapter.encode_batch.return_value = [[0.15, 0.25, 0.35, 0.45]] * len(neighbours)
    return classifier.predict([EvaluationSample(text=f"query {row}", label=0, split="test") for row in neighbours])


class TestHNSWClassifier:
    @pytest.fixture
    def mock_embedding_adapter(self) -> Mock:
        return _embedding_adapter()

    @pytest.fixture
    def classifier(self, mock_embedding_adapter: Mock) -> HNSWClassifier:
        return HNSWClassifier(embedding_adapter=mock_embedding_adapter, M=16, ef_construction=200, k=3, ef=50)

    @pytest.fixture
    def train_samples(self) -> list:
        return _training_samples()

    @patch("hnswlib.Index")
    def test_should_build_an_l2_index_of_the_embedding_dimension_when_fitting(self, mock_index_class: Mock) -> None:
        _fit_with_mocked_index(mock_index_class)

        mock_index_class.assert_called_once_with(space="l2", dim=4)

    @patch("hnswlib.Index")
    def test_should_size_the_index_for_every_training_row_when_fitting(self, mock_index_class: Mock) -> None:
        _classifier, mock_index, _adapter = _fit_with_mocked_index(mock_index_class)

        mock_index.init_index.assert_called_once_with(max_elements=4, ef_construction=200, M=16, random_seed=100)

    @patch("hnswlib.Index")
    def test_should_add_each_training_row_under_its_position_when_fitting(self, mock_index_class: Mock) -> None:
        _classifier, mock_index, _adapter = _fit_with_mocked_index(mock_index_class)

        assert [added.args[1].tolist() for added in mock_index.add_items.call_args_list] == [[0, 1, 2, 3]]
        np.testing.assert_array_equal(
            mock_index.add_items.call_args.args[0], np.array(TRAINING_EMBEDDINGS, dtype=np.float32)
        )

    @patch("hnswlib.Index")
    def test_should_search_with_the_configured_ef_when_it_exceeds_k(self, mock_index_class: Mock) -> None:
        _classifier, mock_index, _adapter = _fit_with_mocked_index(mock_index_class)

        mock_index.set_ef.assert_called_once_with(50)

    @patch("hnswlib.Index")
    def test_should_keep_the_labels_and_dimension_of_the_encoded_training_texts_when_fitting(
        self, mock_index_class: Mock
    ) -> None:
        classifier, _mock_index, adapter = _fit_with_mocked_index(mock_index_class)

        adapter.encode_batch.assert_called_once_with(TRAINING_TEXTS, batch_size=32, show_progress=False)
        assert (classifier.training_labels, classifier.dimension) == ([0, 1, 0, 1], 4)

    @patch("hnswlib.Index")
    def test_should_set_ef_at_least_k_when_ef_below_k(
        self, mock_index_class: Mock, train_samples: list, mock_embedding_adapter: Mock
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        classifier = HNSWClassifier(embedding_adapter=mock_embedding_adapter, k=5, ef=2)

        classifier.fit(train_samples)

        mock_index.set_ef.assert_called_once_with(5)

    @patch("hnswlib.Index")
    def test_should_pin_single_thread_when_building_index(
        self, mock_index_class: Mock, classifier: HNSWClassifier, train_samples: list, mock_embedding_adapter: Mock
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index

        classifier.fit(train_samples)

        mock_index.set_num_threads.assert_called_once_with(1)

    @patch("hnswlib.Index")
    def test_should_predict_the_majority_label_of_the_neighbours_when_one_sample_is_queried(
        self, mock_index_class: Mock
    ) -> None:
        predictions = _predict_with_neighbours(mock_index_class, [[1, 0, 2]])

        assert predictions == [0]

    def test_should_raise_error_when_predicting_before_fit(self, classifier: HNSWClassifier) -> None:
        test_samples = [EvaluationSample(text="test text", label=0, split="test")]

        with pytest.raises(RuntimeError, match="must be fitted before prediction"):
            classifier.predict(test_samples)

    @patch("hnswlib.Index")
    def test_should_predict_each_sample_from_its_own_neighbours_when_several_samples_are_queried(
        self, mock_index_class: Mock
    ) -> None:
        predictions = _predict_with_neighbours(mock_index_class, [[1, 0, 2], [0, 1, 3]])

        assert predictions == [0, 1]

    @patch("hnswlib.Index")
    def test_should_return_list_of_integers(
        self, mock_index_class: Mock, classifier: HNSWClassifier, train_samples: list, mock_embedding_adapter: Mock
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[1, 3, 0]]), np.array([[0.1, 0.2, 0.3]]))

        classifier.fit(train_samples)

        mock_embedding_adapter.encode_batch.return_value = [[0.1, 0.2, 0.3, 0.4]]
        test_samples = [EvaluationSample(text="test", label=0, split="test")]

        predictions = classifier.predict(test_samples)

        assert isinstance(predictions[0], int)

    @patch("hnswlib.Index")
    def test_should_use_k_nearest_neighbors(
        self, mock_index_class: Mock, classifier: HNSWClassifier, train_samples: list, mock_embedding_adapter: Mock
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 2, 1]]), np.array([[0.1, 0.2, 0.3]]))

        classifier.fit(train_samples)

        mock_embedding_adapter.encode_batch.return_value = [[0.1, 0.2, 0.3, 0.4]]
        test_samples = [EvaluationSample(text="test", label=0, split="test")]

        classifier.predict(test_samples)

        call_args = mock_index.knn_query.call_args
        assert call_args[1]["k"] == 3

    @patch("hnswlib.Index")
    def test_should_query_only_the_training_rows_when_k_exceeds_them(self, mock_index_class: Mock) -> None:
        classifier, mock_index, adapter = _fit_with_mocked_index(mock_index_class, k=5)
        mock_index.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.zeros((1, 4)))
        adapter.encode_batch.return_value = [[0.1, 0.2, 0.3, 0.4]]

        classifier.predict([EvaluationSample(text="test", label=0, split="test")])

        assert [queried.kwargs for queried in mock_index.knn_query.call_args_list] == [{"k": 4}]

    def test_should_reject_k_when_k_is_below_one(self, mock_embedding_adapter: Mock) -> None:
        with pytest.raises(ValueError, match="k must be positive, got 0"):
            HNSWClassifier(embedding_adapter=mock_embedding_adapter, k=0)

    def test_should_reject_fitting_when_there_are_no_training_samples(self, mock_embedding_adapter: Mock) -> None:
        mock_embedding_adapter.encode_batch.return_value = np.empty((0, 4), dtype=np.float32)
        classifier = HNSWClassifier(embedding_adapter=mock_embedding_adapter)

        with pytest.raises(ValueError, match="HNSW classifier needs at least one training sample"):
            classifier.fit([])

    def test_should_refuse_a_majority_vote_when_there_are_no_neighbours(self, mock_embedding_adapter: Mock) -> None:
        classifier = HNSWClassifier(embedding_adapter=mock_embedding_adapter)

        with pytest.raises(ValueError, match="no neighbours"):
            classifier._majority_vote([])

    def test_should_handle_majority_vote_with_single_label(self, mock_embedding_adapter: Mock) -> None:
        classifier = HNSWClassifier(embedding_adapter=mock_embedding_adapter)
        result = classifier._majority_vote([1])
        assert result == 1

    def test_should_give_a_tied_vote_to_the_label_met_first_when_two_labels_tie(
        self, mock_embedding_adapter: Mock
    ) -> None:
        classifier = HNSWClassifier(embedding_adapter=mock_embedding_adapter)

        result = classifier._majority_vote([1, 0])

        assert result == 1

    @patch("hnswlib.Index")
    def test_should_encode_samples_correctly(
        self, mock_index_class: Mock, classifier: HNSWClassifier, train_samples: list, mock_embedding_adapter: Mock
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="test1", label=0, split="test"),
            EvaluationSample(text="test2", label=1, split="test"),
        ]
        result = classifier._encode_samples(test_samples)

        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32


class TestHNSWClassifierRepresentationSize:
    @patch("hnswlib.Index")
    def test_should_report_thirty_two_bits_per_dimension_when_fitted(self, mock_index_class: Mock) -> None:
        adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
        adapter.encode_batch.return_value = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
        classifier = HNSWClassifier(embedding_adapter=adapter, k=1)
        classifier.fit(
            [
                EvaluationSample(text="cat on mat", label=0, split="train"),
                EvaluationSample(text="dog in park", label=1, split="train"),
            ]
        )

        assert classifier.representation_bits_per_document() == 128.0

    def test_should_raise_when_reporting_size_before_fit(self) -> None:
        classifier = HNSWClassifier(embedding_adapter=create_autospec(SentenceEmbeddingAdapter, instance=True))

        with pytest.raises(RuntimeError, match="must be fitted"):
            classifier.representation_bits_per_document()
