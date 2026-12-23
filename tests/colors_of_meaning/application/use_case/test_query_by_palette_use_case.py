import contextvars
import logging
from typing import Any, Dict, List

import numpy as np
import pytest
from unittest.mock import Mock

from colors_of_meaning.shared.correlation_id import bind_correlation_id

from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument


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

    def test_should_delegate_to_compare_use_case(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = []

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

        use_case = QueryByPaletteUseCase(
            compare_use_case=mock_compare,
            codebook=codebook,
        )

        palette = [(LabColor(l=50, a=0, b=0), 1.0)]
        corpus = []

        use_case.execute(palette=palette, corpus_docs=corpus, k=5)

        mock_compare.find_nearest_neighbors.assert_called_once()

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

    def test_should_create_normalized_histogram(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = []

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

        use_case = QueryByPaletteUseCase(
            compare_use_case=mock_compare,
            codebook=codebook,
        )

        palette = [
            (LabColor(l=50, a=0, b=0), 2.0),
            (LabColor(l=25, a=-64, b=-64), 1.0),
        ]
        doc = use_case._palette_to_document(palette)

        assert np.isclose(doc.histogram.sum(), 1.0)

    def test_should_handle_empty_weights_with_uniform_distribution(self) -> None:
        mock_compare = Mock()
        mock_compare.find_nearest_neighbors.return_value = []

        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

        use_case = QueryByPaletteUseCase(
            compare_use_case=mock_compare,
            codebook=codebook,
        )

        palette = [(LabColor(l=50, a=0, b=0), 0.0)]
        doc = use_case._palette_to_document(palette)

        assert np.isclose(doc.histogram.sum(), 1.0)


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
