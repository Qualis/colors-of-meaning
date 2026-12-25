import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence
from unittest.mock import create_autospec

import numpy as np
import numpy.typing as npt
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from colors_of_meaning.application.use_case.compare_documents_use_case import (
    CompareDocumentsUseCase,
)
from colors_of_meaning.application.use_case.compress_document_use_case import (
    CompressDocumentUseCase,
)
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.application.use_case.rate_distortion_sweep_use_case import (
    RateDistortionSweepUseCase,
)
from colors_of_meaning.application.use_case.train_color_mapping_use_case import (
    TrainColorMappingUseCase,
)
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import ColorHistogramClassifier
from colors_of_meaning.infrastructure.evaluation.color_histogram_retriever import ColorHistogramRetriever
from colors_of_meaning.infrastructure.evaluation.hnsw_classifier import HNSWClassifier
from colors_of_meaning.infrastructure.evaluation.structure_preservation_evaluator import (
    SpearmanStructurePreservationEvaluator,
)
from colors_of_meaning.infrastructure.ml.color_vq_compression_baseline import (
    ColorVqCompressionBaseline,
)
from colors_of_meaning.infrastructure.ml.gzip_compression_baseline import (
    GzipCompressionBaseline,
)
from colors_of_meaning.infrastructure.ml.pq_compression_baseline import (
    PQCompressionBaseline,
)
from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import PyTorchColorMapper
from colors_of_meaning.infrastructure.ml.structured_pytorch_color_mapper import (
    StructuredPyTorchColorMapper,
)
from colors_of_meaning.infrastructure.ml.supervised_pytorch_color_mapper import (
    SupervisedPyTorchColorMapper,
)
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    WassersteinDistanceCalculator,
)
from colors_of_meaning.infrastructure.persistence.in_memory.in_memory_color_codebook_repository import (
    InMemoryColorCodebookRepository,
)
from colors_of_meaning.interface.api.controller.query_controller import create_query_controller


@pytest.fixture
def small_color_mapper() -> PyTorchColorMapper:
    return PyTorchColorMapper(
        input_dim=8,
        hidden_dim_1=16,
        hidden_dim_2=8,
        dropout_rate=0.0,
        device="cpu",
    )


@pytest.fixture
def small_codebook() -> ColorCodebook:
    return ColorCodebook.create_uniform_grid(bins_per_dimension=2)


@pytest.fixture
def quantized_mapper(
    small_color_mapper: PyTorchColorMapper,
    small_codebook: ColorCodebook,
) -> QuantizedColorMapper:
    return QuantizedColorMapper(small_color_mapper, small_codebook)


@pytest.fixture
def encode_use_case(quantized_mapper: QuantizedColorMapper) -> EncodeDocumentUseCase:
    return EncodeDocumentUseCase(quantized_mapper)


@pytest.fixture
def synthetic_embeddings() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal((5, 8)).astype(np.float32)


@pytest.mark.integration
class TestEncodePipeline:
    def test_should_encode_synthetic_embeddings_to_colored_document(
        self,
        encode_use_case: EncodeDocumentUseCase,
        synthetic_embeddings: np.ndarray,
    ) -> None:
        document = encode_use_case.execute(synthetic_embeddings, document_id="doc_0")

        assert document.document_id == "doc_0"

    def test_should_give_each_palette_colour_the_share_of_sentences_nearest_to_it_when_encoding(
        self,
        small_color_mapper: PyTorchColorMapper,
        synthetic_embeddings: np.ndarray,
    ) -> None:
        codebook = ColorCodebook.create_uniform_grid()
        encode_use_case = EncodeDocumentUseCase(QuantizedColorMapper(small_color_mapper, codebook))
        nearest_bins = [
            min(range(codebook.num_bins), key=lambda index: math.dist(coordinates, codebook.colors[index].to_tuple()))
            for coordinates in small_color_mapper.embed_batch_to_coordinates(synthetic_embeddings)
        ]

        document = encode_use_case.execute(synthetic_embeddings, document_id="doc_0")

        np.testing.assert_array_equal(
            document.histogram, np.bincount(nearest_bins, minlength=codebook.num_bins) / len(nearest_bins)
        )

    def test_should_produce_histogram_matching_codebook_size(
        self,
        encode_use_case: EncodeDocumentUseCase,
        synthetic_embeddings: np.ndarray,
        small_codebook: ColorCodebook,
    ) -> None:
        document = encode_use_case.execute(synthetic_embeddings, document_id="doc_0")

        assert document.num_bins == small_codebook.num_bins

    def test_should_preserve_color_sequence(
        self,
        encode_use_case: EncodeDocumentUseCase,
        synthetic_embeddings: np.ndarray,
    ) -> None:
        document = encode_use_case.execute(synthetic_embeddings, document_id="doc_0")

        assert document.color_sequence is not None
        assert len(document.color_sequence) == len(synthetic_embeddings)

    def test_should_encode_batch_of_documents(
        self,
        encode_use_case: EncodeDocumentUseCase,
    ) -> None:
        rng = np.random.default_rng(42)
        embeddings_list = [
            rng.standard_normal((3, 8)).astype(np.float32),
            rng.standard_normal((4, 8)).astype(np.float32),
        ]

        documents = encode_use_case.execute_batch(embeddings_list, ["doc_a", "doc_b"])

        assert len(documents) == 2


@pytest.mark.integration
class TestEncodeCompressPipeline:
    def test_should_report_positive_compression_ratio(
        self,
        quantized_mapper: QuantizedColorMapper,
        small_codebook: ColorCodebook,
        synthetic_embeddings: np.ndarray,
    ) -> None:
        colors = quantized_mapper.color_mapper.embed_batch_to_lab(synthetic_embeddings)
        compress_use_case = CompressDocumentUseCase(small_codebook)

        result = compress_use_case.execute(colors)

        assert result.compression_ratio > 0

    def test_should_report_reconstruction_error_for_continuous_colors(
        self,
        quantized_mapper: QuantizedColorMapper,
        small_codebook: ColorCodebook,
        synthetic_embeddings: np.ndarray,
    ) -> None:
        colors = quantized_mapper.color_mapper.embed_batch_to_lab(synthetic_embeddings)
        compress_use_case = CompressDocumentUseCase(small_codebook)

        result = compress_use_case.execute(colors)

        assert result.reconstruction_error is not None

    def test_should_compute_original_size_from_compressed_colors(
        self,
        quantized_mapper: QuantizedColorMapper,
        small_codebook: ColorCodebook,
    ) -> None:
        rng = np.random.default_rng(42)
        colors = quantized_mapper.color_mapper.embed_batch_to_lab(rng.standard_normal((20, 8)).astype(np.float32))
        compress_use_case = CompressDocumentUseCase(small_codebook)

        result = compress_use_case.execute(colors)

        assert result.original_size_bits == 20 * 3 * 32


@pytest.mark.integration
class TestEncodeComparePipeline:
    def test_should_compute_distance_between_encoded_documents(
        self,
        encode_use_case: EncodeDocumentUseCase,
        small_codebook: ColorCodebook,
    ) -> None:
        rng = np.random.default_rng(42)
        doc1 = encode_use_case.execute(rng.standard_normal((5, 8)).astype(np.float32), document_id="doc_0")
        doc2 = encode_use_case.execute(rng.standard_normal((5, 8)).astype(np.float32), document_id="doc_1")
        compare_use_case = CompareDocumentsUseCase(WassersteinDistanceCalculator(codebook=small_codebook))

        distance = compare_use_case.execute(doc1, doc2)

        assert isinstance(distance, float)

    def test_should_return_zero_distance_for_identical_documents(
        self,
        encode_use_case: EncodeDocumentUseCase,
        synthetic_embeddings: np.ndarray,
        small_codebook: ColorCodebook,
    ) -> None:
        document = encode_use_case.execute(synthetic_embeddings, document_id="doc_0")
        compare_use_case = CompareDocumentsUseCase(WassersteinDistanceCalculator(codebook=small_codebook))

        distance = compare_use_case.execute(document, document)

        assert distance == 0.0

    def test_should_compute_pairwise_distances(
        self,
        encode_use_case: EncodeDocumentUseCase,
        small_codebook: ColorCodebook,
    ) -> None:
        rng = np.random.default_rng(42)
        documents = [
            encode_use_case.execute(
                rng.standard_normal((5, 8)).astype(np.float32),
                document_id=f"doc_{i}",
            )
            for i in range(3)
        ]
        compare_use_case = CompareDocumentsUseCase(WassersteinDistanceCalculator(codebook=small_codebook))

        pairs = compare_use_case.execute_pairwise(documents)

        assert len(pairs) == 3

    def test_should_find_nearest_neighbors(
        self,
        encode_use_case: EncodeDocumentUseCase,
        small_codebook: ColorCodebook,
    ) -> None:
        rng = np.random.default_rng(42)
        query = encode_use_case.execute(rng.standard_normal((5, 8)).astype(np.float32), document_id="query")
        corpus = [
            encode_use_case.execute(
                rng.standard_normal((5, 8)).astype(np.float32),
                document_id=f"corpus_{i}",
            )
            for i in range(5)
        ]
        compare_use_case = CompareDocumentsUseCase(WassersteinDistanceCalculator(codebook=small_codebook))

        neighbors = compare_use_case.find_nearest_neighbors(query, corpus, k=2)

        assert len(neighbors) == 2


@pytest.mark.integration
class TestTrainEncodePipeline:
    def test_should_train_model_then_encode_documents(
        self,
        small_codebook: ColorCodebook,
        tmp_path: str,
    ) -> None:
        mapper = PyTorchColorMapper(input_dim=8, hidden_dim_1=16, hidden_dim_2=8, dropout_rate=0.0, device="cpu")
        rng = np.random.default_rng(42)
        train_embeddings = rng.standard_normal((20, 8)).astype(np.float32)

        mapper.train(train_embeddings, epochs=2, learning_rate=0.001)

        quantized = QuantizedColorMapper(mapper, small_codebook)
        encode_use_case = EncodeDocumentUseCase(quantized)
        test_embeddings = rng.standard_normal((3, 8)).astype(np.float32)
        document = encode_use_case.execute(test_embeddings, document_id="test_doc")

        assert document.document_id == "test_doc"


@pytest.mark.integration
class TestFullPipeline:
    def test_should_encode_compress_and_compare(
        self,
        encode_use_case: EncodeDocumentUseCase,
        quantized_mapper: QuantizedColorMapper,
        small_codebook: ColorCodebook,
    ) -> None:
        rng = np.random.default_rng(42)
        documents = [
            encode_use_case.execute(
                rng.standard_normal((5, 8)).astype(np.float32),
                document_id=f"full_{i}",
            )
            for i in range(3)
        ]

        colors = quantized_mapper.color_mapper.embed_batch_to_lab(rng.standard_normal((5, 8)).astype(np.float32))
        compressed = CompressDocumentUseCase(small_codebook).execute(colors)

        compare_use_case = CompareDocumentsUseCase(WassersteinDistanceCalculator(codebook=small_codebook))
        pairs = compare_use_case.execute_pairwise(documents)

        assert compressed.compression_ratio > 0
        assert len(pairs) == 3


@pytest.mark.integration
class TestRateDistortionSweepPipeline:
    def _baseline_factory(self, color_mapper: PyTorchColorMapper):  # type: ignore[no-untyped-def]
        def build(method: str, budget: int):  # type: ignore[no-untyped-def]
            if method == "color_vq":
                codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=budget)
                return ColorVqCompressionBaseline(codebook=codebook, color_mapper=color_mapper)
            if method == "pq":
                return PQCompressionBaseline(num_subspaces=int(round(math.log2(budget))), num_centroids=8, seed=42)
            return GzipCompressionBaseline() if budget == 2 else None

        return build

    def _sweep(self) -> tuple:
        mapper = PyTorchColorMapper(input_dim=8, hidden_dim_1=16, hidden_dim_2=8, dropout_rate=0.0, device="cpu")
        rng = np.random.default_rng(7)
        embeddings = rng.standard_normal((40, 8)).astype(np.float32)
        use_case = RateDistortionSweepUseCase(self._baseline_factory(mapper))
        return use_case, embeddings

    def test_should_record_a_point_for_every_color_budget(self) -> None:
        use_case, embeddings = self._sweep()

        frontier = use_case.execute(embeddings, budgets=[2, 4, 8, 16], methods=["color_vq"])

        assert [point.bits_per_token for point in frontier.points] == [3.0, 6.0, 9.0, 12.0]

    def test_should_match_color_vq_and_pq_at_each_budget(self) -> None:
        use_case, embeddings = self._sweep()

        frontier = use_case.execute(embeddings, budgets=[2, 4, 8, 16], methods=["color_vq", "gzip", "pq"])

        assert all(
            {point.method for point in frontier.at_budget(bits)} == {"color_vq", "pq"} for bits in [3.0, 6.0, 9.0, 12.0]
        )

    def test_should_produce_identical_points_on_repeated_runs(self) -> None:
        use_case, embeddings = self._sweep()

        first = use_case.execute(embeddings, budgets=[2, 4, 8, 16], methods=["color_vq", "gzip", "pq"])
        second = use_case.execute(embeddings, budgets=[2, 4, 8, 16], methods=["color_vq", "gzip", "pq"])

        assert first.points == second.points


class _FixedVectorEmbeddingAdapter(SentenceEmbeddingAdapter):
    def __init__(self, vectors: Dict[str, Sequence[float]]) -> None:
        super().__init__()
        self.vectors = vectors

    def encode_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> npt.NDArray:
        return np.array([self.vectors[text] for text in texts], dtype=np.float32)


def _lab_colours_of_the_first_three_coordinates(embeddings: npt.NDArray) -> List[LabColor]:
    return [LabColor(l=float(row[0]), a=float(row[1]), b=float(row[2])) for row in np.asarray(embeddings)]


def _lab_coordinate_color_mapper() -> ColorMapper:
    color_mapper = create_autospec(ColorMapper, instance=True)
    color_mapper.embed_batch_to_lab.side_effect = _lab_colours_of_the_first_three_coordinates
    return color_mapper


def _labelled_samples(labelled_texts: List[tuple], split: str) -> List[EvaluationSample]:
    return [EvaluationSample(text=text, label=label, split=split) for text, label in labelled_texts]


def _real_hnsw_predictions(
    k: int, training: List[tuple], queries: List[str], vectors: Dict[str, Sequence[float]]
) -> List[int]:
    classifier = HNSWClassifier(_FixedVectorEmbeddingAdapter(vectors), k=k)
    classifier.fit(_labelled_samples(training, "train"))
    return classifier.predict(_labelled_samples([(query, 0) for query in queries], "test"))


def _lightness_codebook(lightnesses: List[float]) -> ColorCodebook:
    return ColorCodebook(colors=[LabColor(l=value, a=0.0, b=0.0) for value in lightnesses], num_bins=len(lightnesses))


def _lightness_encoder(lightnesses: List[float]) -> EncodeDocumentUseCase:
    return EncodeDocumentUseCase(QuantizedColorMapper(_lab_coordinate_color_mapper(), _lightness_codebook(lightnesses)))


def _lightness_distances(lightnesses: List[float]) -> WassersteinDistanceCalculator:
    return WassersteinDistanceCalculator(codebook=_lightness_codebook(lightnesses))


GREY_LEVELS = [20.0, 50.0, 80.0]
GREY_SENTENCES = {"dark.": [20.0, 0.0, 0.0], "mid.": [50.0, 0.0, 0.0], "light.": [80.0, 0.0, 0.0]}
BLACK_AND_WHITE = [0.0, 100.0]
BLACK_AND_WHITE_SENTENCES = {"black.": [0.0, 0.0, 0.0], "white.": [100.0, 0.0, 0.0]}


def _black_and_white_document(white_sentences: int) -> str:
    return " ".join(["black."] * (5 - white_sentences) + ["white."] * white_sentences)


@pytest.mark.integration
class TestRealHnswlib:
    def test_should_vote_over_every_training_row_when_k_exceeds_the_training_rows(self) -> None:
        vectors = {"three": [0.0, 0.0], "four": [1.0, 0.0], "four again": [2.0, 0.0], "query": [0.0, 0.0]}

        predictions = _real_hnsw_predictions(5, [("three", 3), ("four", 4), ("four again", 4)], ["query"], vectors)

        assert predictions == [4]

    def test_should_predict_the_majority_of_k_neighbours_when_it_differs_from_the_nearest_label(self) -> None:
        vectors = {
            "a": [0.0, 0.0],
            "b": [0.15, 0.0],
            "c": [0.2, 0.0],
            "d": [5.0, 0.0],
            "e": [6.0, 0.0],
            "query": [0.05, 0.0],
        }
        training = [("a", 1), ("b", 0), ("c", 0), ("d", 2), ("e", 2)]

        predictions = _real_hnsw_predictions(3, training, ["query"], vectors)

        assert predictions == [0]

    def test_should_attach_each_training_row_to_its_own_label_when_k_is_one(self) -> None:
        vectors = {
            "first": [0.0, 0.0],
            "second": [10.0, 0.0],
            "third": [20.0, 0.0],
            "near first": [0.1, 0.0],
            "near second": [10.1, 0.0],
            "near third": [20.1, 0.0],
        }
        training = [("first", 0), ("second", 1), ("third", 2)]

        predictions = _real_hnsw_predictions(1, training, ["near first", "near second", "near third"], vectors)

        assert predictions == [0, 1, 2]

    def test_should_attach_each_colour_index_row_to_its_own_label_when_one_candidate_is_shortlisted(self) -> None:
        classifier = ColorHistogramClassifier(
            _FixedVectorEmbeddingAdapter(GREY_SENTENCES),
            _lightness_encoder(GREY_LEVELS),
            _lightness_distances(GREY_LEVELS),
            k=1,
            num_candidates=1,
        )
        classifier.fit(_labelled_samples([("dark.", 0), ("mid.", 1), ("light.", 2)], "train"))

        predictions = classifier.predict(
            _labelled_samples(
                [("dark. dark. dark. mid.", 0), ("mid. mid. mid. light.", 1), ("light. light. light. dark.", 2)],
                "test",
            )
        )

        assert predictions == [0, 1, 2]

    def test_should_shortlist_at_least_k_candidates_when_k_exceeds_the_candidate_count(self) -> None:
        retriever = ColorHistogramRetriever(
            _FixedVectorEmbeddingAdapter(BLACK_AND_WHITE_SENTENCES),
            _lightness_encoder(BLACK_AND_WHITE),
            _lightness_distances(BLACK_AND_WHITE),
            num_candidates=2,
        )
        retriever.fit(_labelled_samples([(_black_and_white_document(white), white) for white in range(6)], "train"))

        results = retriever.search(EvaluationSample(text="black.", label=0, split="test"), k=4)

        assert [sample.label for sample, _ in results] == [0, 1, 2, 3]
        assert [distance for _, distance in results] == pytest.approx([0.0, 20.0, 40.0, 60.0], abs=1e-9)


TRAINING_ROWS = 12
TRAINING_DIMENSIONS = 8
FINAL_PROJECTOR_LAYER_WEIGHT = "network.6.weight"


def _training_embeddings() -> npt.NDArray:
    return np.random.default_rng(7).standard_normal((TRAINING_ROWS, TRAINING_DIMENSIONS)).astype(np.float32)


def _unconstrained_mapper(seed: int = 7) -> PyTorchColorMapper:
    return PyTorchColorMapper(input_dim=TRAINING_DIMENSIONS, hidden_dim_1=16, hidden_dim_2=8, device="cpu", seed=seed)


def _supervised_mapper() -> SupervisedPyTorchColorMapper:
    mapper = SupervisedPyTorchColorMapper(
        input_dim=TRAINING_DIMENSIONS, hidden_dim_1=16, hidden_dim_2=8, device="cpu", num_classes=2, seed=7
    )
    mapper.set_training_labels(np.arange(TRAINING_ROWS) % 2)
    return mapper


def _structured_mapper() -> StructuredPyTorchColorMapper:
    return StructuredPyTorchColorMapper(
        input_dim=TRAINING_DIMENSIONS, hidden_dim_1=16, hidden_dim_2=8, device="cpu", num_clusters=3, seed=7
    )


def _every_weight_is_finite(mapper: Any) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in mapper.network.parameters())


def _collapsed(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    collapsed = {key: value.clone() for key, value in state.items()}
    collapsed[FINAL_PROJECTOR_LAYER_WEIGHT].zero_()
    return collapsed


class _MapperWithACollapsedFirstCheckpoint(PyTorchColorMapper):
    def epoch_checkpoints(self) -> List[Any]:
        trained = super().epoch_checkpoints()
        return [_collapsed(trained[0])] + trained


def _train_through_the_use_case(mapper: ColorMapper, model_path: Path) -> float:
    use_case = TrainColorMappingUseCase(
        color_mapper=mapper,
        structure_preservation_evaluator=SpearmanStructurePreservationEvaluator(),
        codebook_repository=InMemoryColorCodebookRepository(),
    )
    embeddings = _training_embeddings()
    return use_case.execute(
        embeddings=embeddings,
        evaluation_embeddings=embeddings,
        epochs=2,
        learning_rate=0.01,
        bins_per_dimension=2,
        model_name=str(model_path),
        codebook_name="codebook",
    )


def _distinct_colours(mapper: PyTorchColorMapper, embeddings: npt.NDArray) -> int:
    return len({color.to_tuple() for color in mapper.embed_batch_to_lab(embeddings)})


@pytest.mark.integration
@pytest.mark.usefixtures("isolated_torch_rng")
class TestRealTraining:
    @pytest.mark.parametrize(
        "build_mapper",
        [_unconstrained_mapper, _supervised_mapper, _structured_mapper],
        ids=["unconstrained", "supervised", "structured"],
    )
    def test_should_record_two_checkpoints_with_finite_weights_when_trained_for_two_epochs(
        self, build_mapper: Callable[[], Any]
    ) -> None:
        mapper = build_mapper()

        mapper.train(_training_embeddings(), epochs=2, learning_rate=0.01)

        assert (len(mapper.epoch_checkpoints()), _every_weight_is_finite(mapper)) == (2, True)

    def test_should_skip_a_collapsed_checkpoint_when_choosing_the_best_structure_score(self, tmp_path: Path) -> None:
        mapper = _MapperWithACollapsedFirstCheckpoint(
            input_dim=TRAINING_DIMENSIONS, hidden_dim_1=16, hidden_dim_2=8, device="cpu", seed=7
        )

        best_score = _train_through_the_use_case(mapper, tmp_path / "projector.pth")

        assert math.isfinite(best_score)
        assert _distinct_colours(mapper, _training_embeddings()) > 1

    def test_should_reload_the_saved_weights_into_a_mapper_that_maps_inputs_to_the_same_colours(
        self, tmp_path: Path
    ) -> None:
        trained = _unconstrained_mapper()
        _train_through_the_use_case(trained, tmp_path / "projector.pth")
        reloaded = _unconstrained_mapper(seed=8)

        reloaded.load_weights(str(tmp_path / "projector.pth"))

        probe = np.random.default_rng(8).standard_normal((5, TRAINING_DIMENSIONS)).astype(np.float32)
        expected = np.array([color.to_tuple() for color in trained.embed_batch_to_lab(probe)])
        actual = np.array([color.to_tuple() for color in reloaded.embed_batch_to_lab(probe)])
        assert actual == pytest.approx(expected, abs=1e-6)


GRID_BINS_PER_DIMENSION = 4
OPPONENT_AXIS_SPAN = 255.0
OPPONENT_GRID_STEP = 85.0
LIGHTNESS_SPAN = 100.0
EARTH_MOVER_ROUNDING_TOLERANCE = 1e-9
GRID_ORIGIN_BIN = 0
GRID_B_MIDDLE_BIN = 2
GRID_B_MAXIMUM_BIN = 3
GRID_A_MAXIMUM_BIN = 12
GRID_LIGHT_B_MAXIMUM_BIN = 51
WEIGHTED_PALETTE = [{"l": 10, "a": -100, "b": 100, "weight": 3.0}, {"l": 10, "a": -100, "b": -100, "weight": 1.0}]
GRID_CORPUS_MASSES: Dict[str, Dict[int, float]] = {
    "origin": {GRID_ORIGIN_BIN: 1.0},
    "a_maximum": {GRID_A_MAXIMUM_BIN: 1.0},
    "b_middle": {GRID_B_MIDDLE_BIN: 1.0},
    "palette_twin": {GRID_B_MAXIMUM_BIN: 0.75, GRID_ORIGIN_BIN: 0.25},
    "light_b_maximum": {GRID_LIGHT_B_MAXIMUM_BIN: 1.0},
    "b_maximum": {GRID_B_MAXIMUM_BIN: 1.0},
}
GRID_CORPUS_RANKING = ["palette_twin", "b_maximum", "b_middle", "light_b_maximum", "origin", "a_maximum"]
GRID_CORPUS_DISTANCES = [
    0.0,
    0.25 * OPPONENT_AXIS_SPAN,
    0.75 * OPPONENT_GRID_STEP + 0.25 * 2 * OPPONENT_GRID_STEP,
    0.75 * LIGHTNESS_SPAN + 0.25 * math.hypot(LIGHTNESS_SPAN, OPPONENT_AXIS_SPAN),
    0.75 * OPPONENT_AXIS_SPAN,
    0.75 * math.hypot(OPPONENT_AXIS_SPAN, OPPONENT_AXIS_SPAN) + 0.25 * OPPONENT_AXIS_SPAN,
]


def _grid_document(document_id: str, masses: Dict[int, float]) -> ColoredDocument:
    histogram = np.zeros(GRID_BINS_PER_DIMENSION**3, dtype=np.float64)
    histogram[list(masses)] = list(masses.values())
    return ColoredDocument(histogram=histogram, document_id=document_id)


def _grid_palette_client() -> TestClient:
    codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=GRID_BINS_PER_DIMENSION)
    distance_calculator = WassersteinDistanceCalculator(codebook=codebook)
    use_case = QueryByPaletteUseCase(CompareDocumentsUseCase(distance_calculator), codebook)
    corpus = [_grid_document(document_id, masses) for document_id, masses in GRID_CORPUS_MASSES.items()]
    application = FastAPI()
    application.include_router(create_query_controller(use_case, corpus))
    return TestClient(application)


def _palette_matches(k: int) -> List[Dict[str, object]]:
    response = _grid_palette_client().post("/query/palette", json={"colors": WEIGHTED_PALETTE, "k": k})
    return list(response.json()["matches"])


@pytest.mark.integration
class TestRealPaletteQuery:
    def test_should_rank_the_nearest_documents_first_when_a_weighted_palette_is_queried(self) -> None:
        assert [match["document_id"] for match in _palette_matches(k=3)] == GRID_CORPUS_RANKING[:3]

    def test_should_answer_the_exact_earth_mover_distances_when_a_weighted_palette_is_queried(self) -> None:
        distances = [match["distance"] for match in _palette_matches(k=len(GRID_CORPUS_MASSES))]

        assert distances == pytest.approx(GRID_CORPUS_DISTANCES, abs=EARTH_MOVER_ROUNDING_TOLERANCE)

    def test_should_return_every_document_when_k_exceeds_the_corpus_size(self) -> None:
        assert [match["document_id"] for match in _palette_matches(k=10)] == GRID_CORPUS_RANKING
