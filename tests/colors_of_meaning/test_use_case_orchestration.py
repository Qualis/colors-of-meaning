from typing import Dict, List, Tuple
from unittest.mock import ANY, Mock, create_autospec

import numpy as np
import pytest

from colors_of_meaning.application.use_case.compare_documents_use_case import (
    CompareDocumentsUseCase,
)
from colors_of_meaning.application.use_case.compress_document_use_case import (
    CompressDocumentUseCase,
)
from colors_of_meaning.application.use_case.compression_comparison_use_case import (
    CompressionComparisonUseCase,
)
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.application.use_case.train_color_mapping_use_case import (
    TrainColorMappingUseCase,
)
from colors_of_meaning.application.use_case.visualize_codebook_use_case import (
    VisualizeCodebookUseCase,
)
from colors_of_meaning.application.use_case.visualize_documents_use_case import (
    VisualizeDocumentsUseCase,
)
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.domain.service.compression_baseline import CompressedResult, CompressionBaseline
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.domain.service.figure_renderer import FigureRenderer

GREY_RAMP_STEP = 25.0
GREY_RAMP = ColorCodebook(
    colors=[LabColor(l=GREY_RAMP_STEP * index, a=0.0, b=0.0) for index in range(4)],
    num_bins=4,
)


def _greys(*bins: int) -> List[LabColor]:
    return [LabColor(l=GREY_RAMP_STEP * bin_index, a=0.0, b=0.0) for bin_index in bins]


def _grey_ramp_mapper_returning(*batches: List[LabColor]) -> QuantizedColorMapper:
    color_mapper = create_autospec(ColorMapper, instance=True)
    color_mapper.embed_batch_to_lab.side_effect = list(batches)
    return QuantizedColorMapper(color_mapper, GREY_RAMP)


def _distance_calculator_reading(distances: Dict[Tuple[str, str], float]) -> DistanceCalculator:
    calculator = create_autospec(DistanceCalculator, instance=True)
    calculator.compute_distance.side_effect = lambda doc1, doc2: distances[(doc1.document_id, doc2.document_id)]
    return calculator


def _baseline_reporting(name: str, compressed_size_bits: int) -> CompressionBaseline:
    baseline = create_autospec(CompressionBaseline, instance=True)
    baseline.name.return_value = name
    baseline.compress.return_value = CompressedResult(
        compressed_size_bits=compressed_size_bits, original_size_bits=1000
    )
    return baseline


class TestEncodeDocumentOrchestration:
    def test_should_return_colored_document_type(self) -> None:
        mock_mapper = Mock()
        mock_mapper.embed_batch_to_bins.return_value = [0, 1, 2]
        mock_mapper.codebook.num_bins = 8
        use_case = EncodeDocumentUseCase(mock_mapper)

        result = use_case.execute(np.zeros((3, 8)), document_id="doc_0")

        assert isinstance(result, ColoredDocument)

    def test_should_preserve_document_id(self) -> None:
        mock_mapper = Mock()
        mock_mapper.embed_batch_to_bins.return_value = [0, 1]
        mock_mapper.codebook.num_bins = 4
        use_case = EncodeDocumentUseCase(mock_mapper)

        result = use_case.execute(np.zeros((2, 8)), document_id="my_doc")

        assert result.document_id == "my_doc"

    def test_should_give_each_bin_its_share_of_the_sentences_when_encoding(self) -> None:
        use_case = EncodeDocumentUseCase(_grey_ramp_mapper_returning(_greys(0, 1, 0)))

        result = use_case.execute(np.zeros((3, 8)), document_id="doc_0")

        np.testing.assert_array_equal(result.histogram, np.array([2.0, 1.0, 0.0, 0.0]) / 3.0)

    def test_should_reject_mismatched_lengths_when_encoding_a_batch(self) -> None:
        use_case = EncodeDocumentUseCase(_grey_ramp_mapper_returning())

        with pytest.raises(ValueError, match="Mismatch"):
            use_case.execute_batch(
                [np.zeros((2, 8))],
                ["id_1", "id_2"],
            )

    def test_should_encode_each_document_under_its_own_id_when_encoding_a_batch(self) -> None:
        use_case = EncodeDocumentUseCase(_grey_ramp_mapper_returning(_greys(0, 1), _greys(2, 2)))

        results = use_case.execute_batch(
            [np.zeros((2, 8)), np.zeros((2, 8))],
            ["doc_a", "doc_b"],
        )

        assert [(document.document_id, document.color_sequence) for document in results] == [
            ("doc_a", [0, 1]),
            ("doc_b", [2, 2]),
        ]


class TestEvaluateOrchestration:
    def test_should_return_evaluation_result(self) -> None:
        mock_classifier = Mock()
        mock_classifier.representation_bits_per_document.return_value = None
        mock_metrics = Mock()
        mock_dataset = Mock()

        train_samples = [
            EvaluationSample(text="train text", label=0, split="train"),
        ]
        test_samples = [
            EvaluationSample(text="test text", label=0, split="test"),
        ]
        mock_dataset.get_samples.side_effect = [train_samples, test_samples]
        mock_classifier.predict.return_value = [0]
        expected_result = EvaluationResult(accuracy=1.0, macro_f1=1.0, recall_at_k={1: 1.0}, mrr=1.0)
        mock_metrics.calculate_classification_metrics.return_value = expected_result

        use_case = EvaluateUseCase(mock_classifier, mock_metrics, mock_dataset)
        result = use_case.execute()

        assert isinstance(result, EvaluationResult)

    def test_should_call_fit_before_predict(self) -> None:
        mock_classifier = Mock()
        mock_classifier.representation_bits_per_document.return_value = None
        mock_metrics = Mock()
        mock_dataset = Mock()

        call_order: List[str] = []
        mock_classifier.fit.side_effect = lambda x: call_order.append("fit")
        mock_classifier.predict.side_effect = lambda x: (
            call_order.append("predict"),
            [0],
        )[1]

        train_samples = [
            EvaluationSample(text="train text", label=0, split="train"),
        ]
        test_samples = [
            EvaluationSample(text="test text", label=0, split="test"),
        ]
        mock_dataset.get_samples.side_effect = [train_samples, test_samples]
        mock_metrics.calculate_classification_metrics.return_value = EvaluationResult(
            accuracy=1.0, macro_f1=1.0, recall_at_k={1: 1.0}, mrr=1.0
        )

        use_case = EvaluateUseCase(mock_classifier, mock_metrics, mock_dataset)
        use_case.execute()

        assert call_order == ["fit", "predict"]

    def test_should_pass_max_samples_to_dataset(self) -> None:
        mock_classifier = Mock()
        mock_classifier.representation_bits_per_document.return_value = None
        mock_metrics = Mock()
        mock_dataset = Mock()

        mock_dataset.get_samples.return_value = []
        mock_classifier.predict.return_value = []
        mock_metrics.calculate_classification_metrics.return_value = EvaluationResult(
            accuracy=0.0, macro_f1=0.0, recall_at_k={}, mrr=0.0
        )

        use_case = EvaluateUseCase(mock_classifier, mock_metrics, mock_dataset)
        use_case.execute(max_samples=50)

        mock_dataset.get_samples.assert_any_call(split="train", max_samples=50, seed=None)
        mock_dataset.get_samples.assert_any_call(split="test", max_samples=50, seed=None)


class TestCompareDocumentsOrchestration:
    def test_should_return_float_distance(self) -> None:
        mock_calculator = Mock()
        mock_calculator.compute_distance.return_value = 0.5
        doc1 = ColoredDocument.from_color_sequence([0, 1], num_bins=4)
        doc2 = ColoredDocument.from_color_sequence([1, 2], num_bins=4)

        use_case = CompareDocumentsUseCase(mock_calculator)
        result = use_case.execute(doc1, doc2)

        assert isinstance(result, float)

    def test_should_compare_each_unordered_pair_once_when_comparing_pairwise(self) -> None:
        calculator = _distance_calculator_reading({("d0", "d1"): 0.1, ("d0", "d2"): 0.2, ("d1", "d2"): 0.3})
        documents = [ColoredDocument.from_color_sequence([0], num_bins=4, document_id=f"d{i}") for i in range(3)]

        use_case = CompareDocumentsUseCase(calculator)
        results = use_case.execute_pairwise(documents)

        assert results == [("d0", "d1", 0.1), ("d0", "d2", 0.2), ("d1", "d2", 0.3)]

    def test_should_return_the_k_nearest_in_ascending_distance_when_the_corpus_is_larger_than_k(self) -> None:
        corpus_distances = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 1.0]
        calculator = _distance_calculator_reading(
            {("query", f"c{index}"): distance for index, distance in enumerate(corpus_distances)}
        )
        query = ColoredDocument.from_color_sequence([0], num_bins=4, document_id="query")
        corpus = [ColoredDocument.from_color_sequence([i % 4], num_bins=4, document_id=f"c{i}") for i in range(10)]

        use_case = CompareDocumentsUseCase(calculator)
        results = use_case.find_nearest_neighbors(query, corpus, k=3)

        assert results == [("c1", 0.1), ("c5", 0.2), ("c3", 0.3)]


class TestCompressDocumentOrchestration:
    def test_should_return_compressed_result_when_compressing_colors(self) -> None:
        colors = [
            LabColor(l=10.0, a=0.0, b=0.0),
            LabColor(l=50.0, a=20.0, b=-20.0),
            LabColor(l=90.0, a=-30.0, b=40.0),
        ]
        use_case = CompressDocumentUseCase(ColorCodebook.create_uniform_grid(bins_per_dimension=2))

        result = use_case.execute(colors)

        assert isinstance(result, CompressedResult)

    def test_should_reject_empty_colors(self) -> None:
        use_case = CompressDocumentUseCase(ColorCodebook.create_uniform_grid(bins_per_dimension=2))

        with pytest.raises(ValueError, match="colors must not be empty"):
            use_case.execute([])


class TestTrainColorMappingOrchestration:
    @staticmethod
    def _build_mapper() -> Mock:
        mock_mapper = Mock()
        mock_mapper.epoch_checkpoints.return_value = ["ckpt0"]
        mock_mapper.embed_batch_to_lab.return_value = [Mock(), Mock()]
        return mock_mapper

    @staticmethod
    def _build_evaluator() -> Mock:
        mock_evaluator = Mock()
        mock_evaluator.evaluate.return_value = -0.5
        return mock_evaluator

    def test_should_call_train_on_color_mapper(self) -> None:
        mock_mapper = self._build_mapper()

        use_case = TrainColorMappingUseCase(mock_mapper, self._build_evaluator(), Mock())
        embeddings = np.zeros((10, 8))
        use_case.execute(
            embeddings=embeddings,
            evaluation_embeddings=embeddings,
            epochs=5,
            learning_rate=0.001,
            bins_per_dimension=2,
            model_name="test_model",
            codebook_name="test_codebook",
        )

        mock_mapper.train.assert_called_once_with(embeddings=embeddings, epochs=5, learning_rate=0.001)

    def test_should_save_model_weights(self) -> None:
        mock_mapper = self._build_mapper()

        use_case = TrainColorMappingUseCase(mock_mapper, self._build_evaluator(), Mock())
        use_case.execute(
            embeddings=np.zeros((10, 8)),
            evaluation_embeddings=np.zeros((10, 8)),
            epochs=1,
            learning_rate=0.001,
            bins_per_dimension=2,
            model_name="my_model",
            codebook_name="my_codebook",
        )

        mock_mapper.save_weights.assert_called_once_with("my_model")

    def test_should_save_codebook_to_repository(self) -> None:
        mock_repo = Mock()

        use_case = TrainColorMappingUseCase(self._build_mapper(), self._build_evaluator(), mock_repo)
        use_case.execute(
            embeddings=np.zeros((10, 8)),
            evaluation_embeddings=np.zeros((10, 8)),
            epochs=1,
            learning_rate=0.001,
            bins_per_dimension=2,
            model_name="my_model",
            codebook_name="my_codebook",
        )

        assert mock_repo.save.call_args[0][0].num_bins == 8


class TestVisualizeCodebookOrchestration:
    def test_should_load_codebook_then_render(self) -> None:
        mock_repo = Mock()
        mock_renderer = Mock()
        mock_codebook = Mock()
        mock_repo.load.return_value = mock_codebook

        use_case = VisualizeCodebookUseCase(mock_repo, mock_renderer)
        use_case.execute("my_codebook", "/output/palette.png")

        mock_repo.load.assert_called_once_with("my_codebook")
        mock_renderer.render_codebook_palette.assert_called_once_with(mock_codebook, "/output/palette.png")

    def test_should_raise_when_codebook_missing(self) -> None:
        mock_repo = Mock()
        mock_renderer = Mock()
        mock_repo.load.return_value = None

        use_case = VisualizeCodebookUseCase(mock_repo, mock_renderer)

        with pytest.raises(FileNotFoundError, match="Codebook not found"):
            use_case.execute("missing", "/output/palette.png")


class TestVisualizeDocumentsOrchestration:
    def test_should_pass_documents_labels_names_path_and_default_sample_count_when_rendering_histograms(
        self,
    ) -> None:
        renderer = create_autospec(FigureRenderer, instance=True)
        documents = [ColoredDocument.from_color_sequence([0, 1], num_bins=4, document_id="d0")]

        use_case = VisualizeDocumentsUseCase(renderer)
        use_case.execute_histograms(documents, [0], ["class_a"], "/output/hist.png")

        renderer.render_document_histograms.assert_called_once_with(documents, [0], ["class_a"], "/output/hist.png", 2)

    def test_should_pass_documents_labels_names_and_path_when_rendering_the_projection(self) -> None:
        renderer = create_autospec(FigureRenderer, instance=True)
        documents = [
            ColoredDocument.from_color_sequence([0, 1], num_bins=4, document_id="d0"),
            ColoredDocument.from_color_sequence([2, 3], num_bins=4, document_id="d1"),
        ]

        use_case = VisualizeDocumentsUseCase(renderer)
        use_case.execute_projection(documents, [0, 1], ["class_a", "class_b"], "/output/tsne.png")

        renderer.render_tsne_projection.assert_called_once_with(
            documents, [0, 1], ["class_a", "class_b"], "/output/tsne.png"
        )

    def test_should_pass_true_labels_before_predictions_when_rendering_the_confusion_matrix(self) -> None:
        renderer = create_autospec(FigureRenderer, instance=True)

        use_case = VisualizeDocumentsUseCase(renderer)
        use_case.execute_confusion_matrix([0, 1, 0], [0, 1, 1], ["a", "b"], "/output/cm.png")

        renderer.render_confusion_matrix.assert_called_once_with([0, 1, 0], [0, 1, 1], ["a", "b"], "/output/cm.png")


class TestCompressionComparisonOrchestration:
    def test_should_report_the_baseline_sizes_ratio_and_bits_per_sentence_when_comparing(self) -> None:
        use_case = CompressionComparisonUseCase(baselines=[_baseline_reporting("gzip", 500)])

        results = use_case.execute(np.random.default_rng(0).standard_normal((10, 8)).astype(np.float32))

        assert results == [
            {
                "method": "gzip",
                "compressed_size_bits": 500,
                "original_size_bits": 1000,
                "compression_ratio": 2.0,
                "bits_per_token": 50.0,
                "reconstruction_error": None,
            }
        ]

    def test_should_compress_the_same_embeddings_with_every_baseline_when_comparing(self) -> None:
        first_baseline = _baseline_reporting("b1", 500)
        second_baseline = _baseline_reporting("b2", 200)

        use_case = CompressionComparisonUseCase(baselines=[first_baseline, second_baseline])
        embeddings = np.random.default_rng(2).standard_normal((5, 8)).astype(np.float32)
        use_case.execute(embeddings)

        first_baseline.compress.assert_called_once_with(embeddings)
        second_baseline.compress.assert_called_once_with(embeddings)


class TestQueryByPaletteOrchestration:
    def test_should_return_list_of_matches(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = [("doc_1", 0.5)]

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        use_case = QueryByPaletteUseCase(mock_compare, codebook)

        results = use_case.execute(
            palette=[(LabColor(l=50, a=0, b=0), 1.0)],
            corpus_docs=[],
            k=5,
        )

        assert isinstance(results, list)

    def test_should_delegate_the_corpus_and_k_with_the_palette_histogram_when_querying(self) -> None:
        compare_use_case = create_autospec(CompareDocumentsUseCase, instance=True)
        compare_use_case.find_nearest_neighbors.return_value = []
        corpus = [ColoredDocument.from_color_sequence([0], num_bins=8, document_id="c0")]

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        use_case = QueryByPaletteUseCase(compare_use_case, codebook)

        use_case.execute(
            palette=[(LabColor(l=10, a=-100, b=100), 3.0), (LabColor(l=90, a=100, b=-100), 1.0)],
            corpus_docs=corpus,
            k=3,
        )

        compare_use_case.find_nearest_neighbors.assert_called_once_with(query_doc=ANY, corpus_docs=corpus, k=3)
        query_histogram = compare_use_case.find_nearest_neighbors.call_args.kwargs["query_doc"].histogram
        assert query_histogram.tolist() == [0.0, 0.75, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0]
