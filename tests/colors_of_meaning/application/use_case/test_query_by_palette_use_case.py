import contextvars
import logging
import math
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from hypothesis import example, given
from unittest.mock import Mock, create_autospec

from colors_of_meaning.shared.correlation_id import bind_correlation_id

from colors_of_meaning.application.use_case.compare_documents_use_case import CompareDocumentsUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from tests.colors_of_meaning.property_strategies import (
    MAXIMUM_PALETTE_SIZE,
    MAXIMUM_PALETTE_WEIGHT,
    MINIMUM_PALETTE_WEIGHT,
    codebooks,
    weighted_palettes,
)

Palette = List[Tuple[LabColor, float]]

EIGHT_COLOUR_GRID = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
BIN_0_COLOUR = LabColor(l=10, a=-100, b=-100)
BIN_1_COLOUR = LabColor(l=10, a=-100, b=100)
BIN_2_COLOUR = LabColor(l=10, a=100, b=-100)
BIN_3_COLOUR = LabColor(l=10, a=100, b=100)
UNIFORM_EIGHT_BIN_HISTOGRAM = [0.125] * 8
UNIT_ROUNDOFF = sys.float_info.epsilon / 2
ROUNDINGS_PER_WEIGHT_SHARE = 3 * MAXIMUM_PALETTE_SIZE + 4
SHARE_RELATIVE_TOLERANCE = ROUNDINGS_PER_WEIGHT_SHARE * UNIT_ROUNDOFF
LARGEST_FLOAT = sys.float_info.max
RAZOR_EDGE_LARGE_WEIGHT = LARGEST_FLOAT - math.ulp(LARGEST_FLOAT)
RAZOR_EDGE_SMALL_WEIGHT = 0.7 * math.ulp(LARGEST_FLOAT)
RAZOR_EDGE_PALETTE = [
    (BIN_1_COLOUR, RAZOR_EDGE_SMALL_WEIGHT),
    (BIN_2_COLOUR, RAZOR_EDGE_SMALL_WEIGHT),
    (BIN_0_COLOUR, RAZOR_EDGE_LARGE_WEIGHT),
]
MATCH_CORPUS = [
    ColoredDocument(histogram=np.eye(8)[0], document_id="bin_0"),
    ColoredDocument(histogram=np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), document_id="bins_0_and_1"),
    ColoredDocument(histogram=np.full(8, 0.125), document_id="uniform"),
]
SMALLEST_SUBNORMAL_WEIGHT = math.ulp(0.0)
BIN_1_SHARES_BY_DOCUMENT = {
    "bin_1_share_1": 1.0,
    "bin_1_share_0.125": 0.125,
    "bin_1_share_0.75": 0.75,
    "bin_1_share_0": 0.0,
    "bin_1_share_0.5": 0.5,
    "bin_1_share_0.25": 0.25,
}
SIX_DOCUMENT_CORPUS = [
    ColoredDocument(histogram=np.array([1.0 - share, share, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), document_id=document_id)
    for document_id, share in BIN_1_SHARES_BY_DOCUMENT.items()
]
FIVE_NEAREST_TO_BIN_0 = [
    ("bin_1_share_0", 0.0),
    ("bin_1_share_0.125", 0.25),
    ("bin_1_share_0.25", 0.5),
    ("bin_1_share_0.5", 1.0),
    ("bin_1_share_0.75", 1.5),
]


def _query_histogram(palette: Palette, codebook: ColorCodebook = EIGHT_COLOUR_GRID) -> List[float]:
    compare_use_case = create_autospec(CompareDocumentsUseCase, instance=True)
    compare_use_case.find_nearest_neighbors.return_value = []
    QueryByPaletteUseCase(compare_use_case, codebook).execute(palette=palette, corpus_docs=[], k=1)
    return compare_use_case.find_nearest_neighbors.call_args.kwargs["query_doc"].histogram.tolist()


def _l1_distance(first: ColoredDocument, second: ColoredDocument) -> float:
    return float(np.abs(first.histogram - second.histogram).sum())


def _l1_query_use_case() -> QueryByPaletteUseCase:
    distance_calculator = create_autospec(DistanceCalculator, instance=True)
    distance_calculator.compute_distance.side_effect = _l1_distance
    return QueryByPaletteUseCase(CompareDocumentsUseCase(distance_calculator), EIGHT_COLOUR_GRID)


def _matches(palette: Palette) -> List[Tuple[str, float]]:
    return _l1_query_use_case().execute(palette=palette, corpus_docs=MATCH_CORPUS, k=len(MATCH_CORPUS))


def _bin_weight(codebook: ColorCodebook, palette: Palette, bin_index: int) -> float:
    return math.fsum(weight for color, weight in palette if codebook.quantize(color) == bin_index)


def _weight_shares(codebook: ColorCodebook, palette: Palette) -> List[float]:
    total_weight = math.fsum(weight for _, weight in palette)
    return [_bin_weight(codebook, palette, bin_index) / total_weight for bin_index in range(codebook.num_bins)]


def _histogram_accumulated_in_palette_order(codebook: ColorCodebook, palette: Palette) -> List[float]:
    histogram = np.zeros(codebook.num_bins, dtype=np.float64)
    for color, weight in palette:
        histogram[codebook.quantize(color)] += weight
    return (histogram / histogram.sum()).tolist()


def _razor_edge_histogram() -> List[float]:
    small_share = RAZOR_EDGE_SMALL_WEIGHT / RAZOR_EDGE_LARGE_WEIGHT
    total = 1.0 + 2.0 * small_share
    return [1.0 / total, small_share / total, small_share / total, 0.0, 0.0, 0.0, 0.0, 0.0]


class TestQueryByPaletteUseCase:
    def test_should_query_by_palette(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = [("doc_1", 0.5)]

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

        use_case = QueryByPaletteUseCase(
            compare_use_case=mock_compare,
            codebook=codebook,
        )

        palette = [(LabColor(l=50, a=0, b=0), 1.0)]
        corpus = [ColoredDocument(histogram=np.ones(8, dtype=np.float64) / 8, document_id="doc_1")]

        results = use_case.execute(palette=palette, corpus_docs=corpus, k=1)

        assert len(results) == 1

    def test_should_pass_palette_document_corpus_and_k_to_the_comparison_when_querying(self) -> None:
        compare_use_case = create_autospec(CompareDocumentsUseCase, instance=True)
        compare_use_case.find_nearest_neighbors.return_value = []
        corpus = [ColoredDocument(histogram=np.full(8, 0.125), document_id="doc_1")]
        use_case = QueryByPaletteUseCase(compare_use_case, EIGHT_COLOUR_GRID)

        use_case.execute(palette=[(BIN_2_COLOUR, 1.0)], corpus_docs=corpus, k=5)

        compare_use_case.find_nearest_neighbors.assert_called_once_with(
            query_doc=ColoredDocument(histogram=np.eye(8)[2], document_id="palette_query"),
            corpus_docs=corpus,
            k=5,
        )

    def test_should_create_document_with_palette_query_id(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = []

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

        use_case = QueryByPaletteUseCase(
            compare_use_case=mock_compare,
            codebook=codebook,
        )

        palette = [(LabColor(l=50, a=0, b=0), 1.0)]
        use_case.execute(palette=palette, corpus_docs=[], k=5)

        call_args = mock_compare.find_nearest_neighbors.call_args
        query_doc = call_args.kwargs.get("query_doc") or call_args[1].get("query_doc") or call_args[0][0]

        assert query_doc.document_id == "palette_query"

    def test_should_return_the_five_nearest_matches_when_k_is_not_given(self) -> None:
        matches = _l1_query_use_case().execute(palette=[(BIN_0_COLOUR, 1.0)], corpus_docs=SIX_DOCUMENT_CORPUS)

        assert matches == FIVE_NEAREST_TO_BIN_0


class TestPaletteWeights:
    def test_should_put_each_bins_share_of_the_weight_in_that_bin_when_palette_is_weighted(self) -> None:
        histogram = _query_histogram([(BIN_0_COLOUR, 3.0), (BIN_1_COLOUR, 1.0)])

        assert histogram == [0.75, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    @pytest.mark.parametrize(
        ("palette", "expected"),
        [
            pytest.param(
                [(BIN_2_COLOUR, SMALLEST_SUBNORMAL_WEIGHT)],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                id="lone-smallest-weight",
            ),
            pytest.param(
                [(BIN_0_COLOUR, SMALLEST_SUBNORMAL_WEIGHT), (BIN_1_COLOUR, 3 * SMALLEST_SUBNORMAL_WEIGHT)],
                [0.25, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                id="one-to-three",
            ),
        ],
    )
    def test_should_give_each_bin_its_share_of_the_total_weight_when_weights_are_subnormal(
        self, palette: Palette, expected: List[float]
    ) -> None:
        assert _query_histogram(palette) == expected

    @pytest.mark.parametrize(
        "palette",
        [
            pytest.param([(BIN_0_COLOUR, 0.0)], id="zero"),
            pytest.param([(BIN_0_COLOUR, -1.0), (BIN_1_COLOUR, -1.0)], id="negative"),
            pytest.param([(BIN_0_COLOUR, -1e308), (BIN_1_COLOUR, -1e308)], id="negative-overflow-across-bins"),
            pytest.param([(BIN_0_COLOUR, -1e308), (BIN_0_COLOUR, -1e308)], id="negative-overflow-in-one-bin"),
            pytest.param(
                [(BIN_0_COLOUR, 1e308), (BIN_1_COLOUR, 1e308), (BIN_2_COLOUR, -1e308), (BIN_3_COLOUR, -1e308)],
                id="opposite-overflows",
            ),
        ],
    )
    def test_should_fall_back_to_a_uniform_histogram_when_weights_do_not_sum_above_zero(self, palette: Palette) -> None:
        assert _query_histogram(palette) == UNIFORM_EIGHT_BIN_HISTOGRAM

    @pytest.mark.parametrize("weight", [math.nan, math.inf, -math.inf])
    def test_should_reject_the_palette_when_a_weight_is_not_finite(self, weight: float) -> None:
        use_case = QueryByPaletteUseCase(create_autospec(CompareDocumentsUseCase, instance=True), EIGHT_COLOUR_GRID)

        with pytest.raises(ValueError, match=rf"palette weight 1 must be finite, got {weight}"):
            use_case.execute(palette=[(BIN_0_COLOUR, 1.0), (BIN_1_COLOUR, weight)], corpus_docs=[], k=1)

    @pytest.mark.parametrize(
        ("overflowing", "rescaled"),
        [
            pytest.param(
                [(BIN_0_COLOUR, 1e308), (BIN_1_COLOUR, 1e308)],
                [(BIN_0_COLOUR, 1.0), (BIN_1_COLOUR, 1.0)],
                id="across-bins",
            ),
            pytest.param(
                [(BIN_0_COLOUR, 1e308), (BIN_0_COLOUR, 1e308)],
                [(BIN_0_COLOUR, 1.0), (BIN_0_COLOUR, 1.0)],
                id="in-one-bin",
            ),
            pytest.param(
                [(BIN_0_COLOUR, 1.0), (BIN_1_COLOUR, 1e308), (BIN_2_COLOUR, 1e308)],
                [(BIN_0_COLOUR, 1e-308), (BIN_1_COLOUR, 1.0), (BIN_2_COLOUR, 1.0)],
                id="mixed-magnitudes",
            ),
        ],
    )
    def test_should_answer_as_for_the_weights_over_their_largest_magnitude_when_weights_overflow_the_total(
        self, overflowing: Palette, rescaled: Palette
    ) -> None:
        assert _matches(overflowing) == _matches(rescaled)

    def test_should_answer_when_only_the_histogram_total_overflows(self) -> None:
        histogram = _query_histogram(RAZOR_EDGE_PALETTE)

        assert histogram == pytest.approx(_razor_edge_histogram(), rel=SHARE_RELATIVE_TOLERANCE, abs=0.0)


class TestPaletteQueryProperties:
    @given(codebooks, weighted_palettes)
    @example(EIGHT_COLOUR_GRID, [(BIN_0_COLOUR, MINIMUM_PALETTE_WEIGHT), (BIN_1_COLOUR, MAXIMUM_PALETTE_WEIGHT)])
    @example(EIGHT_COLOUR_GRID, [(BIN_0_COLOUR, 1.0), (BIN_2_COLOUR, 2.0), (BIN_0_COLOUR, 3.0)])
    def test_should_give_each_bin_its_share_of_the_total_weight_when_any_palette_is_queried(
        self, codebook: ColorCodebook, palette: Palette
    ) -> None:
        expected = _weight_shares(codebook, palette)

        assert _query_histogram(palette, codebook) == pytest.approx(expected, rel=SHARE_RELATIVE_TOLERANCE, abs=0.0)

    @given(codebooks, weighted_palettes)
    @example(EIGHT_COLOUR_GRID, [(BIN_0_COLOUR, MAXIMUM_PALETTE_WEIGHT), (BIN_1_COLOUR, MINIMUM_PALETTE_WEIGHT)])
    def test_should_keep_every_bit_of_the_unscaled_answer_when_finite_weights_do_not_overflow(
        self, codebook: ColorCodebook, palette: Palette
    ) -> None:
        expected = _histogram_accumulated_in_palette_order(codebook, palette)

        assert _query_histogram(palette, codebook) == expected


AUDIT_MESSAGE = "Palette query served"


def _audit_records(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == AUDIT_MESSAGE]


def _served_query(caplog: pytest.LogCaptureFixture) -> Dict[str, Any]:
    mock_compare = Mock()
    mock_compare.find_nearest_neighbors.return_value = [("doc_1", 0.5), ("doc_2", 0.7)]
    use_case = QueryByPaletteUseCase(
        compare_use_case=mock_compare, codebook=ColorCodebook.create_uniform_grid(bins_per_dimension=2)
    )
    palette = [(LabColor(l=50, a=0, b=0), 1.0), (LabColor(l=20, a=10, b=-5), 2.0), (LabColor(l=80, a=0, b=0), 1.0)]
    bind_correlation_id("query-1")
    with caplog.at_level(logging.INFO, logger="colors_of_meaning.application.use_case.query_by_palette_use_case"):
        use_case.execute(palette=palette, corpus_docs=[], k=4)
    return vars(_audit_records(caplog)[0])


class TestPaletteQueryAuditEvent:
    def test_should_log_one_audit_event_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        contextvars.Context().run(_served_query, caplog)

        assert len(_audit_records(caplog)) == 1

    def test_should_log_at_info_level_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        assert contextvars.Context().run(_served_query, caplog)["levelno"] == logging.INFO

    def test_should_record_palette_size_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        assert contextvars.Context().run(_served_query, caplog)["palette_size"] == 3

    def test_should_record_requested_k_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        assert contextvars.Context().run(_served_query, caplog)["k"] == 4

    def test_should_record_match_count_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        assert contextvars.Context().run(_served_query, caplog)["match_count"] == 2

    def test_should_record_bound_correlation_id_when_query_is_served(self, caplog: pytest.LogCaptureFixture) -> None:
        assert contextvars.Context().run(_served_query, caplog)["correlation_id"] == "query-1"
