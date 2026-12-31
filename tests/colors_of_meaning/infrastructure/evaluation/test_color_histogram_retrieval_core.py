import logging
from typing import Callable, List, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from unittest.mock import Mock, create_autospec

from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import ColorHistogramClassifier
from colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core import (
    ColorHistogramRetrievalCore,
)
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator
from colors_of_meaning.shared.correlation_id import correlation_id_scope

TRAP_CODEBOOK = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
ISLAND_COLOUR = 0
ISLAND_SIZE = 200
OUTLIER_COLOURS = [1, 2, 3, 4, 5]
OUTLIER_COPIES = 3
NEAR_DUPLICATE_CODEBOOK = ColorCodebook.create_uniform_grid(bins_per_dimension=8)
DOMINANT_COLOUR_SENTENCES = 3
FIRST_UNIQUE_MINOR_COLOUR = 6
PROPERTY_CODEBOOK = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
MAXIMUM_PROPERTY_CORPUS = 40
MAXIMUM_SENTENCES = 3
MINIMUM_DISTINCT_DOCUMENTS = 2
MAXIMUM_DISTINCT_DOCUMENTS = 6
FIT_EVENT = "Indexed colour histograms for exact nearest-neighbour search"
FIT_CORRELATION_ID = "colour-index-fit"
CORE_LOGGER = "colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core"
LOGGED_FIT_FIELDS = ("correlation_id", "metric", "training_documents", "distinct_histograms")

Ranking = List[Tuple[int, float]]
ColourEncoder = Callable[[npt.NDArray[np.float64], str], ColoredDocument]
RankingCase = Tuple[List[List[int]], List[int], int]


def _core() -> ColorHistogramRetrievalCore:
    embedding_adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedding_adapter.encode_document_sentences.return_value = np.array([[0.1, 0.2, 0.3]])
    encode_use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    encode_use_case.execute.return_value = ColoredDocument(
        histogram=np.array([0.25, 0.25, 0.25, 0.25]), document_id="doc"
    )
    distance_calculator = create_autospec(DistanceCalculator, instance=True)
    return ColorHistogramRetrievalCore(embedding_adapter, encode_use_case, distance_calculator)


def _sentence_colours(text: str) -> npt.NDArray[np.float64]:
    return np.array([[float(colour) for colour in text.split()]])


def _document_of_colours(num_bins: int) -> ColourEncoder:
    def encode(sentence_embeddings: npt.NDArray[np.float64], document_id: str) -> ColoredDocument:
        return ColoredDocument.from_color_sequence([int(c) for c in sentence_embeddings[0]], num_bins, document_id)

    return encode


def _colour_stubs(num_bins: int) -> Tuple[SentenceEmbeddingAdapter, EncodeDocumentUseCase]:
    embedding_adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedding_adapter.encode_document_sentences.side_effect = _sentence_colours
    encode_use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    encode_use_case.execute.side_effect = _document_of_colours(num_bins)
    return embedding_adapter, encode_use_case


def _core_over_colour_texts(num_bins: int, distance_calculator: DistanceCalculator) -> ColorHistogramRetrievalCore:
    embedding_adapter, encode_use_case = _colour_stubs(num_bins)
    return ColorHistogramRetrievalCore(embedding_adapter, encode_use_case, distance_calculator)


def _colour_sample(colours: List[int], label: int = 0, split: str = "train") -> EvaluationSample:
    return EvaluationSample(text=" ".join(str(colour) for colour in colours), label=label, split=split)


def _fitted_core_over_trap_codebook(corpus: List[List[int]]) -> ColorHistogramRetrievalCore:
    core = _core_over_colour_texts(TRAP_CODEBOOK.num_bins, WassersteinDistanceCalculator(codebook=TRAP_CODEBOOK))
    core.fit([_colour_sample(colours) for colours in corpus])
    return core


def _outliers_then_a_duplicate_island() -> List[EvaluationSample]:
    outliers = [_colour_sample([colour], label=1) for colour in OUTLIER_COLOURS]
    return outliers + [_colour_sample([ISLAND_COLOUR], label=0)] * ISLAND_SIZE


def _outlier_groups_then_a_duplicate_island() -> List[EvaluationSample]:
    outliers = [_colour_sample([colour], label=1) for colour in OUTLIER_COLOURS for _ in range(OUTLIER_COPIES)]
    return outliers + [_colour_sample([ISLAND_COLOUR], label=0)] * ISLAND_SIZE


def _outliers_then_an_island_of_distinct_near_duplicates() -> List[EvaluationSample]:
    outliers = [_colour_sample([colour], label=1) for colour in OUTLIER_COLOURS]
    island = [
        _colour_sample([ISLAND_COLOUR] * DOMINANT_COLOUR_SENTENCES + [FIRST_UNIQUE_MINOR_COLOUR + member])
        for member in range(ISLAND_SIZE)
    ]
    return outliers + island


def _nearest_training_index(core: ColorHistogramRetrievalCore, colour: int) -> int:
    return core.rank(_colour_sample([colour], split="test"), k=1, document_id="query")[0][0]


def _exact_ranking(corpus: List[List[int]], query: List[int], k: int, calculator: DistanceCalculator) -> Ranking:
    query_document = ColoredDocument.from_color_sequence(query, PROPERTY_CODEBOOK.num_bins)
    documents = [ColoredDocument.from_color_sequence(c, PROPERTY_CODEBOOK.num_bins) for c in corpus]
    distances = calculator.compute_distance_matrix([query_document], documents)[0]
    order = np.lexsort((np.arange(len(corpus)), distances))[: max(k, 0)]
    return [(int(index), float(distances[index])) for index in order]


def _core_ranking(corpus: List[List[int]], query: List[int], k: int, calculator: DistanceCalculator) -> Ranking:
    core = _core_over_colour_texts(PROPERTY_CODEBOOK.num_bins, calculator)
    core.fit([_colour_sample(colours) for colours in corpus])
    return core.rank(_colour_sample(query, split="test"), k=k, document_id="query")


def _is_fit_event(record: logging.LogRecord) -> bool:
    return (record.name, record.getMessage(), record.levelno) == (CORE_LOGGER, FIT_EVENT, logging.INFO)


def _logged_fit_events(records: List[logging.LogRecord]) -> List[dict]:
    return [{field: vars(record)[field] for field in LOGGED_FIT_FIELDS} for record in filter(_is_fit_event, records)]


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
    return ColorHistogramRetrievalCore(
        embedding_adapter, encode_use_case, WassersteinDistanceCalculator(codebook=TRAP_CODEBOOK)
    )


def _train_samples() -> list:
    return [EvaluationSample(text=f"train {index}", label=index % 2, split="train") for index in range(4)]


def _documents_sharing_one_colour_across_bin_counts() -> List[ColoredDocument]:
    return [
        ColoredDocument.from_color_sequence([0], PROPERTY_CODEBOOK.num_bins, "eight_colours"),
        ColoredDocument.from_color_sequence([0], TRAP_CODEBOOK.num_bins, "sixty_four_colours"),
    ]


def _core_over_documents(documents: List[ColoredDocument]) -> ColorHistogramRetrievalCore:
    embedding_adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedding_adapter.encode_document_sentences.return_value = np.array([[0.0]])
    encode_use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    encode_use_case.execute.side_effect = documents
    return ColorHistogramRetrievalCore(embedding_adapter, encode_use_case, JensenShannonDistanceCalculator())


ALONG_THE_BLUE_YELLOW_AXIS = [[3], [1], [2], [0]]


class TestColorHistogramRetrievalCore:
    def test_should_rank_training_documents_in_non_decreasing_distance_order(self) -> None:
        core = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS)

        ranked = core.rank(_colour_sample([0], split="test"), k=4, document_id="query")

        assert [distance for _, distance in ranked] == sorted(distance for _, distance in ranked)

    def test_should_return_training_indices_ordered_by_distance(self) -> None:
        core = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS)

        ranked = core.rank(_colour_sample([0], split="test"), k=4, document_id="query")

        assert [index for index, _ in ranked] == [3, 1, 2, 0]

    def test_should_truncate_ranking_to_k(self) -> None:
        core = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS)

        ranked = core.rank(_colour_sample([0], split="test"), k=2, document_id="query")

        assert len(ranked) == 2

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_return_empty_ranking_when_k_is_not_positive(self, k: int) -> None:
        core = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS)

        assert core.rank(_colour_sample([0], split="test"), k=k, document_id="query") == []

    def test_should_reject_fitting_when_there_are_no_training_samples(self) -> None:
        with pytest.raises(ValueError, match="Colour histogram retrieval needs at least one training sample"):
            _core().fit([])

    def test_should_rank_identically_when_fitted_twice_on_the_same_samples(self) -> None:
        first = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS * 3)
        second = _fitted_core_over_trap_codebook(ALONG_THE_BLUE_YELLOW_AXIS * 3)
        query = _colour_sample([1, 2], split="test")

        assert first.rank(query, k=12, document_id="query") == second.rank(query, k=12, document_id="query")

    def test_should_log_one_fit_event_naming_the_metric_and_the_histogram_counts(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=CORE_LOGGER), correlation_id_scope(FIT_CORRELATION_ID):
            _fitted_core_over_trap_codebook([[0], [1], [0], [2], [1]])

        assert _logged_fit_events(caplog.records) == [
            {
                "correlation_id": FIT_CORRELATION_ID,
                "metric": "wasserstein",
                "training_documents": 5,
                "distinct_histograms": 3,
            }
        ]


class TestColorHistogramRetrievalCoreDuplicateIsland:
    def test_should_rank_the_training_document_of_the_query_colour_first_when_a_duplicate_island_outnumbers_it(
        self,
    ) -> None:
        core = _core_over_colour_texts(TRAP_CODEBOOK.num_bins, WassersteinDistanceCalculator(codebook=TRAP_CODEBOOK))
        core.fit(_outliers_then_a_duplicate_island())

        nearest = [_nearest_training_index(core, colour) for colour in OUTLIER_COLOURS]

        assert nearest == [0, 1, 2, 3, 4]

    def test_should_rank_the_training_document_of_the_query_colour_first_when_distinct_near_duplicates_form_the_island(
        self,
    ) -> None:
        core = _core_over_colour_texts(
            NEAR_DUPLICATE_CODEBOOK.num_bins, WassersteinDistanceCalculator(codebook=NEAR_DUPLICATE_CODEBOOK)
        )
        core.fit(_outliers_then_an_island_of_distinct_near_duplicates())

        nearest = [_nearest_training_index(core, colour) for colour in OUTLIER_COLOURS]

        assert nearest == [0, 1, 2, 3, 4]

    def test_should_vote_for_the_query_colour_label_when_a_duplicate_island_of_another_label_outnumbers_it(
        self,
    ) -> None:
        embedding_adapter, encode_use_case = _colour_stubs(TRAP_CODEBOOK.num_bins)
        classifier = ColorHistogramClassifier(
            embedding_adapter, encode_use_case, JensenShannonDistanceCalculator(), k=OUTLIER_COPIES
        )
        classifier.fit(_outlier_groups_then_a_duplicate_island())

        predictions = classifier.predict([_colour_sample([colour], split="test") for colour in OUTLIER_COLOURS])

        assert predictions == [1] * len(OUTLIER_COLOURS)


property_colours = st.integers(min_value=0, max_value=PROPERTY_CODEBOOK.num_bins - 1)
property_documents = st.lists(property_colours, min_size=1, max_size=MAXIMUM_SENTENCES)
PROPERTY_DISTANCES = {
    "wasserstein": WassersteinDistanceCalculator(codebook=PROPERTY_CODEBOOK),
    "jensen_shannon": JensenShannonDistanceCalculator(),
    "cosine": CosineHistogramDistanceCalculator(),
}


@st.composite
def ranking_cases(draw: st.DrawFn) -> RankingCase:
    distinct_documents = draw(
        st.lists(property_documents, min_size=MINIMUM_DISTINCT_DOCUMENTS, max_size=MAXIMUM_DISTINCT_DOCUMENTS)
    )
    repeats = st.sampled_from(distinct_documents)
    corpus = draw(st.lists(repeats, min_size=2 * len(distinct_documents), max_size=MAXIMUM_PROPERTY_CORPUS))
    query = draw(st.one_of(repeats, property_documents))
    k = draw(st.integers(min_value=1, max_value=len(corpus) + 2))
    return corpus, query, k


class TestColorHistogramRetrievalCoreRankingProperties:
    @pytest.mark.parametrize("distance", PROPERTY_DISTANCES, ids=list(PROPERTY_DISTANCES))
    @given(case=ranking_cases())
    def test_should_rank_like_an_exhaustive_search_by_distance_when_documents_repeat_and_tie(
        self, distance: str, case: RankingCase
    ) -> None:
        corpus, query, k = case
        calculator = PROPERTY_DISTANCES[distance]

        assert _core_ranking(corpus, query, k, calculator) == _exact_ranking(corpus, query, k, calculator)

    @pytest.mark.parametrize(
        "corpus",
        [
            [[0]] * 6,
            [[0], [1], [2], [3], [4], [5]],
            [[2], [0], [2], [1, 3], [0], [2], [1, 3]],
            [[0, 2], [0, 0, 2], [0, 2, 2], [0, 2], [0, 0, 2]],
        ],
        ids=["all_duplicates", "all_distinct", "mixed", "same_colours_in_different_proportions"],
    )
    def test_should_rank_like_an_exhaustive_search_whether_or_not_histograms_repeat(
        self, corpus: List[List[int]]
    ) -> None:
        calculator = WassersteinDistanceCalculator(codebook=PROPERTY_CODEBOOK)

        assert _core_ranking(corpus, [0, 2], 5, calculator) == _exact_ranking(corpus, [0, 2], 5, calculator)


class TestColorHistogramRetrievalCoreBinCounts:
    def test_should_keep_documents_of_different_bin_counts_apart_when_they_share_colours_and_masses(self) -> None:
        core = _core_over_documents(_documents_sharing_one_colour_across_bin_counts())

        with pytest.raises(ValueError, match="Documents must have the same number of bins"):
            core.fit([_colour_sample([0]), _colour_sample([0])])


class TestColorHistogramRetrievalCoreRepresentationSize:
    def test_should_report_bits_per_code_times_mean_codes_per_document_when_fitted(self) -> None:
        core = _core_of_unequal_code_count_documents()
        core.fit(_train_samples())

        assert core.representation_bits_per_document() == 15.0

    def test_should_raise_when_reporting_size_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="must be fitted"):
            _core().representation_bits_per_document()
