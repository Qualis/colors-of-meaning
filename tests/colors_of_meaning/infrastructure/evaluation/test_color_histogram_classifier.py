from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from unittest.mock import Mock, call, create_autospec

from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core import (
    ColorHistogramRetrievalCore,
)
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.validation_accuracy_checkpoint_selector import (
    ValidationAccuracyCheckpointSelector,
)
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator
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


TRAINING_DOCUMENT_BINS = 4


def _one_colour_per_training_document(sentence_embeddings: npt.NDArray, document_id: str) -> ColoredDocument:
    histogram = np.full(TRAINING_DOCUMENT_BINS, 1.0 / TRAINING_DOCUMENT_BINS)
    if document_id.startswith("train_"):
        histogram = np.eye(TRAINING_DOCUMENT_BINS)[int(document_id.removeprefix("train_"))]
    return ColoredDocument(histogram=histogram, document_id=document_id)


class _DistanceByTrainingDocument(DistanceCalculator):
    def __init__(self) -> None:
        self.distances: Dict[Optional[str], float] = {}
        self.compared: List[Tuple[Optional[str], Optional[str]]] = []

    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        self.compared.append((doc1.document_id, doc2.document_id))
        return self.distances.get(doc2.document_id, 0.5)

    def metric_name(self) -> str:
        return "distance_by_training_document"


def _distances_to_training_documents(*distances: float) -> Dict[Optional[str], float]:
    return {f"train_{index}": distance for index, distance in enumerate(distances)}


SELECTOR_CODEBOOK = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
SELECTOR_TRAINING_COLOURS = [[0], [1], [0, 1], [7], [6, 7], [0], [3], [3, 4], [1], [6]]
SELECTOR_TRAINING_LABELS = [0, 0, 0, 1, 1, 0, 2, 2, 0, 1]
SELECTOR_QUERY_COLOURS = [[0], [1, 7], [3], [5], [2, 6], [4], [0, 7], [1, 6]]
SELECTOR_K = 3


def _colours_document(colours: List[int], document_id: str) -> ColoredDocument:
    return ColoredDocument.from_color_sequence(colours, SELECTOR_CODEBOOK.num_bins, document_id)


def _colour_texts_classifier(distance_calculator: DistanceCalculator) -> ColorHistogramClassifier:
    embedding_adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedding_adapter.encode_document_sentences.side_effect = lambda text: np.array([[float(c) for c in text.split()]])
    encode_use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    encode_use_case.execute.side_effect = lambda embeddings, document_id: _colours_document(
        [int(colour) for colour in embeddings[0]], document_id
    )
    return ColorHistogramClassifier(embedding_adapter, encode_use_case, distance_calculator, k=SELECTOR_K)


def _colour_text(colours: List[int], label: int, split: str) -> EvaluationSample:
    return EvaluationSample(text=" ".join(str(colour) for colour in colours), label=label, split=split)


def _classifier_predictions(distance_calculator: DistanceCalculator) -> List[int]:
    classifier = _colour_texts_classifier(distance_calculator)
    classifier.fit(
        [
            _colour_text(colours, label, "train")
            for colours, label in zip(SELECTOR_TRAINING_COLOURS, SELECTOR_TRAINING_LABELS, strict=True)
        ]
    )
    return classifier.predict([_colour_text(colours, 0, "test") for colours in SELECTOR_QUERY_COLOURS])


def _selector_predictions(distance_calculator: DistanceCalculator) -> List[int]:
    selector = ValidationAccuracyCheckpointSelector(
        encode_use_case=create_autospec(EncodeDocumentUseCase, instance=True),
        distance_calculator=distance_calculator,
        train_embeddings=np.empty((0, 1)),
        train_labels=np.array(SELECTOR_TRAINING_LABELS),
        validation_embeddings=np.empty((0, 1)),
        validation_labels=np.empty(0),
        k=SELECTOR_K,
    )
    training = [_colours_document(colours, f"train_{i}") for i, colours in enumerate(SELECTOR_TRAINING_COLOURS)]
    queries = [_colours_document(colours, f"test_{i}") for i, colours in enumerate(SELECTOR_QUERY_COLOURS)]
    return selector._predict_all(queries, training)


class TestColorHistogramClassifier:
    @pytest.fixture
    def mock_embedding_adapter(self) -> Mock:
        adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
        adapter.encode_document_sentences.return_value = np.array([[0.1, 0.2, 0.3]])
        return adapter

    @pytest.fixture
    def mock_encode_use_case(self) -> Mock:
        use_case = create_autospec(EncodeDocumentUseCase, instance=True)
        use_case.execute.side_effect = _one_colour_per_training_document
        return use_case

    @pytest.fixture
    def mock_distance_calculator(self) -> _DistanceByTrainingDocument:
        return _DistanceByTrainingDocument()

    @pytest.fixture
    def classifier(
        self,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: _DistanceByTrainingDocument,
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

    def test_should_keep_every_training_sample_and_its_document_when_fitting(
        self, classifier: ColorHistogramClassifier, train_samples: list
    ) -> None:
        classifier.fit(train_samples)

        assert classifier.core.training_samples == train_samples
        assert [document.document_id for document in classifier.core.training_docs] == [
            "train_0",
            "train_1",
            "train_2",
            "train_3",
        ]

    def test_should_encode_the_sentences_of_each_training_text_when_fitting(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_embedding_adapter: Mock,
    ) -> None:
        classifier.fit(train_samples)

        assert mock_embedding_adapter.encode_document_sentences.call_args_list == [
            call(sample.text) for sample in train_samples
        ]

    def test_should_predict_the_label_of_the_nearest_training_documents(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_distance_calculator: _DistanceByTrainingDocument,
    ) -> None:
        mock_distance_calculator.distances = _distances_to_training_documents(0.1, 0.3, 0.2, 0.4)
        classifier.fit(train_samples)

        predictions = classifier.predict([EvaluationSample(text="the cat is sleeping", label=0, split="test")])

        assert predictions == [0]

    def test_should_score_every_training_document_against_the_query_when_predicting(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_distance_calculator: _DistanceByTrainingDocument,
    ) -> None:
        classifier.fit(train_samples)

        classifier.predict([EvaluationSample(text="test", label=0, split="test")])

        assert mock_distance_calculator.compared == [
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

    def test_should_predict_multiple_samples(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
    ) -> None:
        classifier.fit(train_samples)

        test_samples = [
            EvaluationSample(text="cats are great", label=0, split="test"),
            EvaluationSample(text="dogs are fun", label=1, split="test"),
        ]
        predictions = classifier.predict(test_samples)

        assert len(predictions) == 2

    def test_should_return_list_of_integers(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
    ) -> None:
        classifier.fit(train_samples)

        predictions = classifier.predict([EvaluationSample(text="test", label=0, split="test")])

        assert isinstance(predictions[0], int)

    def test_should_vote_with_the_k_nearest_training_documents(
        self,
        classifier: ColorHistogramClassifier,
        train_samples: list,
        mock_distance_calculator: _DistanceByTrainingDocument,
    ) -> None:
        mock_distance_calculator.distances = _distances_to_training_documents(0.9, 0.1, 0.5, 0.2)
        classifier.fit(train_samples)

        predictions = classifier.predict([EvaluationSample(text="cats", label=0, split="test")])

        assert predictions == [1]

    def test_should_give_the_vote_to_the_nearest_neighbours_label_when_two_labels_tie(
        self,
        mock_embedding_adapter: Mock,
        mock_encode_use_case: Mock,
        mock_distance_calculator: _DistanceByTrainingDocument,
        train_samples: list,
    ) -> None:
        mock_distance_calculator.distances = _distances_to_training_documents(0.2, 0.1, 0.3, 0.4)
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
        mock_distance_calculator: _DistanceByTrainingDocument,
    ) -> None:
        with pytest.raises(ValueError, match="k must be positive, got 0"):
            ColorHistogramClassifier(
                embedding_adapter=mock_embedding_adapter,
                encode_use_case=mock_encode_use_case,
                distance_calculator=mock_distance_calculator,
                k=0,
            )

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

    @pytest.mark.parametrize(
        "distance_calculator",
        [
            WassersteinDistanceCalculator(codebook=SELECTOR_CODEBOOK),
            JensenShannonDistanceCalculator(),
            CosineHistogramDistanceCalculator(),
        ],
        ids=lambda calculator: calculator.metric_name(),
    )
    def test_should_predict_what_the_checkpoint_selector_predicts_when_given_the_same_documents(
        self, distance_calculator: DistanceCalculator
    ) -> None:
        assert _classifier_predictions(distance_calculator) == _selector_predictions(distance_calculator)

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
