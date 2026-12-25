from unittest.mock import Mock, create_autospec
import numpy as np
import pytest

from colors_of_meaning.application.use_case.compare_documents_use_case import CompareDocumentsUseCase
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator


def _distance_calculator(*distances: float) -> DistanceCalculator:
    distance_calculator = create_autospec(DistanceCalculator, instance=True)
    distance_calculator.compute_distance.side_effect = list(distances)
    return distance_calculator


class TestCompareDocumentsUseCase:
    def test_should_compute_distance_between_documents(self) -> None:
        mock_distance_calculator = Mock()
        mock_distance_calculator.compute_distance.return_value = 0.5

        use_case = CompareDocumentsUseCase(mock_distance_calculator)
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64))

        distance = use_case.execute(doc1, doc2)

        assert distance == 0.5
        mock_distance_calculator.compute_distance.assert_called_once_with(doc1, doc2)

    def test_should_label_every_pair_with_its_ids_and_distance_when_comparing_pairwise(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.1, 0.2, 0.3))
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="doc1")
        doc2 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="doc2")
        doc3 = ColoredDocument(histogram=np.array([0.4, 0.6], dtype=np.float64), document_id="doc3")

        results = use_case.execute_pairwise([doc1, doc2, doc3])

        assert results == [("doc1", "doc2", 0.1), ("doc1", "doc3", 0.2), ("doc2", "doc3", 0.3)]

    def test_should_compute_pairwise_distances_with_default_ids(self) -> None:
        mock_distance_calculator = Mock()
        mock_distance_calculator.compute_distance.return_value = 0.1

        use_case = CompareDocumentsUseCase(mock_distance_calculator)
        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        doc2 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64))

        results = use_case.execute_pairwise([doc1, doc2])

        assert len(results) == 1
        assert results[0] == ("doc_0", "doc_1", 0.1)

    def test_should_return_the_k_nearest_in_order_of_distance_when_finding_neighbors(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.5, 0.1, 0.3))
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        doc1 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="doc1")
        doc2 = ColoredDocument(histogram=np.array([0.4, 0.6], dtype=np.float64), document_id="doc2")
        doc3 = ColoredDocument(histogram=np.array([0.6, 0.4], dtype=np.float64), document_id="doc3")

        neighbors = use_case.find_nearest_neighbors(query_doc, [doc1, doc2, doc3], k=2)

        assert neighbors == [("doc2", 0.1), ("doc3", 0.3)]

    def test_should_skip_the_query_document_when_it_is_in_the_corpus(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.5))
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        doc2 = ColoredDocument(histogram=np.array([0.4, 0.6], dtype=np.float64), document_id="doc2")

        neighbors = use_case.find_nearest_neighbors(query_doc, [query_doc, doc2], k=5)

        assert neighbors == [("doc2", 0.5)]

    def test_should_keep_a_different_document_when_it_shares_the_query_id(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.2, 0.5))
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        namesake = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="query")
        doc2 = ColoredDocument(histogram=np.array([0.4, 0.6], dtype=np.float64), document_id="doc2")

        neighbors = use_case.find_nearest_neighbors(query_doc, [namesake, doc2], k=5)

        assert neighbors == [("query", 0.2), ("doc2", 0.5)]

    def test_should_keep_a_copy_of_the_query_when_it_is_a_different_object(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.0))
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        twin = ColoredDocument(histogram=query_doc.histogram.copy(), document_id="query")

        neighbors = use_case.find_nearest_neighbors(query_doc, [query_doc, twin], k=5)

        assert neighbors == [("query", 0.0)]

    def test_should_compare_id_less_documents_when_the_query_has_no_id(self) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator(0.4))
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        unnamed = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64))

        neighbors = use_case.find_nearest_neighbors(query_doc, [unnamed], k=1)

        assert neighbors == [("unknown", 0.4)]

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_reject_k_when_it_is_below_one(self, k: int) -> None:
        use_case = CompareDocumentsUseCase(_distance_calculator())
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        doc1 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="doc1")

        with pytest.raises(ValueError, match=f"k must be at least 1, got {k}"):
            use_case.find_nearest_neighbors(query_doc, [doc1], k=k)

    def test_should_handle_missing_document_id(self) -> None:
        mock_distance_calculator = Mock()
        mock_distance_calculator.compute_distance.return_value = 0.5

        use_case = CompareDocumentsUseCase(mock_distance_calculator)
        query_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="query")
        doc1 = ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64))

        neighbors = use_case.find_nearest_neighbors(query_doc, [doc1], k=1)

        assert len(neighbors) == 1
        assert neighbors[0][0] == "unknown"
