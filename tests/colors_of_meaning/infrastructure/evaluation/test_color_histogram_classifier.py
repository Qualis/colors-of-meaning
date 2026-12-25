from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from unittest.mock import Mock, call, create_autospec, patch

from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core import (
    ColorHistogramRetrievalCore,
)
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator
from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor


class _StructurePreservingColorMapper(ColorMapper):
    def embed_to_lab(self, embedding: npt.NDArray) -> LabColor:
        return self.embed_batch_to_lab(np.asarray(embedding).reshape(1, -1))[0]

    def embed_batch_to_lab(self, embeddings: npt.NDArray) -> List[LabColor]:
        rows = np.asarray(embeddings, dtype=np.float64)
        return [
            LabColor(
                l=float(np.clip(50.0 + 4.0 * row[2], 0.0, 100.0)),
                a=float(np.clip(30.0 * (row[0] - row[1]), -127.0, 127.0)),
                b=float(np.clip(30.0 * (row[1] - row[0]), -127.0, 127.0)),
            )
            for row in rows
        ]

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


def _class_separated_dataset() -> Tuple[List[EvaluationSample], List[EvaluationSample], Dict[str, npt.NDArray]]:
    rng = np.random.default_rng(123)
    dimension = 16
    class_zero_axis = np.zeros(dimension, dtype=np.float32)
    class_zero_axis[0] = 4.0
    class_one_axis = np.zeros(dimension, dtype=np.float32)
    class_one_axis[1] = 4.0

    embedding_by_text: Dict[str, npt.NDArray] = {}
    train_samples: List[EvaluationSample] = []
    test_samples: List[EvaluationSample] = []
    for label, axis in [(0, class_zero_axis), (1, class_one_axis)]:
        for index in range(6):
            text = f"train_{label}_{index}"
            embedding_by_text[text] = (axis + rng.standard_normal(dimension).astype(np.float32) * 0.1).reshape(
                1, dimension
            )
            train_samples.append(EvaluationSample(text=text, label=label, split="train"))
        for index in range(3):
            text = f"test_{label}_{index}"
            embedding_by_text[text] = (axis + rng.standard_normal(dimension).astype(np.float32) * 0.1).reshape(
                1, dimension
            )
            test_samples.append(EvaluationSample(text=text, label=label, split="test"))
    return train_samples, test_samples, embedding_by_text


def _uniform_document(sentence_embeddings: npt.NDArray, document_id: str) -> ColoredDocument:
    return ColoredDocument(histogram=np.full(4, 0.25), document_id=document_id)


def _compared_document_ids(distance_calculator: Mock) -> List[Tuple[Optional[str], Optional[str]]]:
    return [
        (query.document_id, reference.document_id)
        for query, reference in (compared.args for compared in distance_calculator.compute_distance.call_args_list)
    ]


class TestColorHistogramClassifier:
    @pytest.fixture
    def mock_embedding_adapter(self) -> Mock:
        adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
        adapter.encode_document_sentences.return_value = np.array([[0.1, 0.2, 0.3]])
        return adapter

    @pytest.fixture
    def mock_encode_use_case(self) -> Mock:
        use_case = create_autospec(EncodeDocumentUseCase, instance=True)
        use_case.execute.side_effect = _uniform_document
        return use_case

    @pytest.fixture
    def mock_distance_calculator(self) -> Mock:
        calculator = create_autospec(DistanceCalculator, instance=True)
        calculator.compute_distance.return_value = 0.5
        return calculator

    @pytest.fixture
    def classifier(
        self,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: Mock,
    ) -> ColorHistogramClassifier:
        return ColorHistogramClassifier(
            embedding_adapter=mock_embedding_adapter,
            encode_use_case=mock_encode_use_case,
            distance_calculator=mock_distance_calculator,
            k=3,
        )

    @pytest.fixture
    def train_samples(self) -> list:
        return [
            EvaluationSample(text="the cat sat on the mat", label=0, split="train"),
            EvaluationSample(text="the dog ran in the park", label=1, split="train"),
            EvaluationSample(text="cats and dogs are pets", label=0, split="train"),
            EvaluationSample(text="dogs like to run and play", label=1, split="train"),
        ]

    @patch("hnswlib.Index")
    def test_should_keep_every_training_sample_and_its_document_when_fitting(
        self, mock_index_class: Mock, classifier: ColorHistogramClassifier, train_samples: list
    ) -> None:
        classifier.fit(train_samples)

        assert classifier.core.training_samples == train_samples
        assert [document.document_id for document in classifier.core.training_docs] == [
            "train_0",
            "train_1",
            "train_2",
            "train_3",
        ]

    @patch("hnswlib.Index")
    def test_should_encode_the_sentences_of_each_training_text_when_fitting(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
    ) -> None:
        classifier.fit(train_samples)

        assert mock_embedding_adapter.encode_document_sentences.call_args_list == [
            call(sample.text) for sample in train_samples
        ]

    @patch("hnswlib.Index")
    def test_should_add_one_histogram_row_per_training_document_when_fitting(
        self, mock_index_class: Mock, classifier: ColorHistogramClassifier, train_samples: list
    ) -> None:
        mock_index = mock_index_class.return_value

        classifier.fit(train_samples)

        assert [added.args[1].tolist() for added in mock_index.add_items.call_args_list] == [[0, 1, 2, 3]]
        np.testing.assert_array_equal(mock_index.add_items.call_args.args[0], np.full((4, 4), 0.25, dtype=np.float32))

    @patch("hnswlib.Index")
    def test_should_build_hnsw_index_with_cosine_space_when_fitting(
        self, mock_index_class: Mock, classifier: ColorHistogramClassifier, train_samples: list
    ) -> None:
        classifier.fit(train_samples)

        mock_index_class.assert_called_once_with(space="cosine", dim=4)
        mock_index_class.return_value.init_index.assert_called_once_with(
            max_elements=4, ef_construction=200, M=16, random_seed=100
        )

    @patch("hnswlib.Index")
    def test_should_set_ef_to_100_when_fitting(
        self, mock_index_class: Mock, classifier: ColorHistogramClassifier, train_samples: list
    ) -> None:
        classifier.fit(train_samples)

        mock_index_class.return_value.set_ef.assert_called_once_with(100)

    @patch("hnswlib.Index")
    def test_should_set_ef_at_least_num_candidates_when_fitting(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]

        classifier.fit(train_samples)

        assert mock_index.set_ef.call_args[0][0] >= classifier.core.num_candidates

    @patch("hnswlib.Index")
    def test_should_pin_single_thread_when_building_index(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]

        classifier.fit(train_samples)

        mock_index.set_num_threads.assert_called_once_with(1)

    @patch("hnswlib.Index")
    def test_should_predict_labels_using_two_phase_retrieval(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
        mock_distance_calculator: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 2, 1, 3]]), np.array([[0.1, 0.2, 0.3, 0.4]]))
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]
        mock_distance_calculator.compute_distance.side_effect = [0.1, 0.3, 0.2, 0.4]

        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="the cat is sleeping", label=0, split="test"),
        ]
        predictions = classifier.predict(test_samples)

        assert len(predictions) == 1
        assert predictions[0] == 0

    @patch("hnswlib.Index")
    def test_should_rerank_every_shortlisted_training_document_against_the_query_when_predicting(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_distance_calculator: Mock,
    ) -> None:
        mock_index_class.return_value.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.zeros((1, 4)))
        classifier.fit(train_samples)

        classifier.predict([EvaluationSample(text="test", label=0, split="test")])

        assert _compared_document_ids(mock_distance_calculator) == [
            ("test_0", "train_0"),
            ("test_0", "train_1"),
            ("test_0", "train_2"),
            ("test_0", "train_3"),
        ]

    def test_should_raise_error_when_predicting_before_fit(self, classifier: ColorHistogramClassifier) -> None:
        test_samples = [
            EvaluationSample(text="test text", label=0, split="test"),
        ]

        with pytest.raises(RuntimeError, match="must be fitted before prediction"):
            classifier.predict(test_samples)

    @patch("hnswlib.Index")
    def test_should_predict_multiple_samples(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
        mock_distance_calculator: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 2, 1]]), np.array([[0.1, 0.2, 0.3]]))
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]

        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="cats are great", label=0, split="test"),
            EvaluationSample(text="dogs are fun", label=1, split="test"),
        ]
        predictions = classifier.predict(test_samples)

        assert len(predictions) == 2

    @patch("hnswlib.Index")
    def test_should_return_list_of_integers(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[1, 3, 0]]), np.array([[0.1, 0.2, 0.3]]))
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]

        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="test", label=0, split="test"),
        ]
        predictions = classifier.predict(test_samples)

        assert isinstance(predictions[0], int)

    @patch("hnswlib.Index")
    def test_should_use_k_nearest_from_reranked_candidates(
        self,
        mock_index_class: Mock,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
        mock_distance_calculator: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.array([[0.1, 0.2, 0.3, 0.4]]))
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]
        mock_distance_calculator.compute_distance.side_effect = [0.9, 0.1, 0.5, 0.2]

        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="cats", label=0, split="test"),
        ]
        predictions = classifier.predict(test_samples)

        assert predictions[0] == 1

    @patch("hnswlib.Index")
    def test_should_give_the_vote_to_the_nearest_neighbours_label_when_two_labels_tie(
        self,
        mock_index_class: Mock,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: Mock,
        train_samples: list,
    ) -> None:
        mock_index_class.return_value.knn_query.return_value = (np.array([[0, 1, 2, 3]]), np.zeros((1, 4)))
        mock_distance_calculator.compute_distance.side_effect = [0.2, 0.1, 0.3, 0.4]
        classifier = ColorHistogramClassifier(
            embedding_adapter=mock_embedding_adapter,
            encode_use_case=mock_encode_use_case,
            distance_calculator=mock_distance_calculator,
            k=2,
        )
        classifier.fit(train_samples)

        predictions = classifier.predict([EvaluationSample(text="test", label=0, split="test")])

        assert predictions == [1]

    def test_should_reject_k_when_k_is_below_one(
        self,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: Mock,
    ) -> None:
        with pytest.raises(ValueError, match="k must be positive, got 0"):
            ColorHistogramClassifier(
                embedding_adapter=mock_embedding_adapter,
                encode_use_case=mock_encode_use_case,
                distance_calculator=mock_distance_calculator,
                k=0,
            )

    @patch("hnswlib.Index")
    def test_should_handle_fewer_training_samples_than_num_candidates(
        self,
        mock_index_class: Mock,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: Mock,
    ) -> None:
        mock_index = Mock()
        mock_index_class.return_value = mock_index
        mock_index.knn_query.return_value = (np.array([[0]]), np.array([[0.1]]))
        mock_embedding_adapter.encode_document_sentences.return_value = [[0.1, 0.2, 0.3]]

        classifier = ColorHistogramClassifier(
            embedding_adapter=mock_embedding_adapter,
            encode_use_case=mock_encode_use_case,
            distance_calculator=mock_distance_calculator,
            k=3,
            num_candidates=100,
        )

        train_samples = [
            EvaluationSample(text="train", label=1, split="train"),
        ]
        classifier.fit(train_samples)

        test_samples = [EvaluationSample(text="test", label=0, split="test")]
        classifier.predict(test_samples)

        call_args = mock_index.knn_query.call_args
        assert call_args[1]["k"] == 1

    def test_should_refuse_a_majority_vote_when_there_are_no_neighbours(
        self, classifier: ColorHistogramClassifier
    ) -> None:
        with pytest.raises(ValueError, match="no neighbours"):
            classifier._majority_vote([])

    def test_should_return_the_neighbours_label_when_a_single_neighbour_votes(
        self, classifier: ColorHistogramClassifier
    ) -> None:
        result = classifier._majority_vote([1])

        assert result == 1

    def test_should_give_a_tied_vote_to_the_label_met_first_when_two_labels_tie(
        self, classifier: ColorHistogramClassifier
    ) -> None:
        result = classifier._majority_vote([1, 0])

        assert result == 1

    def test_should_reject_fitting_when_there_are_no_training_samples(
        self, classifier: ColorHistogramClassifier
    ) -> None:
        with pytest.raises(ValueError, match="needs at least one training sample"):
            classifier.fit([])

    def test_should_classify_above_chance_when_pipeline_maps_separable_classes(self) -> None:
        train_samples, test_samples, embedding_by_text = _class_separated_dataset()
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        quantized_mapper = QuantizedColorMapper(color_mapper=_StructurePreservingColorMapper(), codebook=codebook)
        encode_use_case = EncodeDocumentUseCase(quantized_mapper=quantized_mapper)
        distance_calculator = WassersteinDistanceCalculator(codebook=codebook)
        adapter = Mock()
        adapter.encode_document_sentences.side_effect = lambda text: embedding_by_text[text]
        classifier = ColorHistogramClassifier(
            embedding_adapter=adapter,
            encode_use_case=encode_use_case,
            distance_calculator=distance_calculator,
            k=3,
        )

        classifier.fit(train_samples)
        predictions = classifier.predict(test_samples)

        accuracy = sum(
            int(prediction == sample.label) for prediction, sample in zip(predictions, test_samples, strict=True)
        ) / len(test_samples)
        assert accuracy >= 0.8, f"color pipeline accuracy {accuracy} below floor 0.8 (chance 0.5)"

    def test_should_delegate_to_a_shared_retrieval_core(
        self,
        classifier: ColorHistogramClassifier,
    ) -> None:
        assert isinstance(classifier.core, ColorHistogramRetrievalCore)

    def test_should_report_the_core_representation_size_when_asked(self, classifier: ColorHistogramClassifier) -> None:
        classifier.core = Mock()
        classifier.core.representation_bits_per_document.return_value = 25.1

        assert classifier.representation_bits_per_document() == 25.1

    def test_should_raise_when_reporting_size_before_fit(self, classifier: ColorHistogramClassifier) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            classifier.representation_bits_per_document()
