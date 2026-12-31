import numpy as np
import pytest

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import (
    DistanceCalculator,
    ExhaustiveNearestReferenceSearch,
    nearest_by_distance_then_index,
)


class FirstBinGapDistanceCalculator(DistanceCalculator):
    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        return float(abs(doc1.histogram[0] - doc2.histogram[0]))

    def metric_name(self) -> str:
        return "first_bin_gap"


def _document(leading_mass: float) -> ColoredDocument:
    return ColoredDocument(histogram=np.array([leading_mass, 1.0 - leading_mass], dtype=np.float64))


def _queries() -> list:
    return [_document(0.1), _document(0.5)]


def _references() -> list:
    return [_document(0.2), _document(0.4), _document(0.9)]


class TestComputeDistanceMatrix:
    def test_should_return_a_query_by_reference_matrix_when_documents_are_given(self) -> None:
        matrix = FirstBinGapDistanceCalculator().compute_distance_matrix(_queries(), _references())

        assert matrix.shape == (2, 3)

    def test_should_match_the_per_pair_distance_in_every_cell_when_using_the_default(self) -> None:
        calculator = FirstBinGapDistanceCalculator()
        queries, references = _queries(), _references()

        matrix = calculator.compute_distance_matrix(queries, references)

        expected = [[calculator.compute_distance(query, reference) for reference in references] for query in queries]
        assert np.array_equal(matrix, np.array(expected))

    def test_should_return_an_empty_matrix_when_there_are_no_queries(self) -> None:
        matrix = FirstBinGapDistanceCalculator().compute_distance_matrix([], _references())

        assert matrix.shape == (0, 3)

    def test_should_return_an_empty_matrix_when_there_are_no_references(self) -> None:
        matrix = FirstBinGapDistanceCalculator().compute_distance_matrix(_queries(), [])

        assert matrix.shape == (2, 0)


def _distances(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


class TestNearestByDistanceThenIndex:
    def test_should_order_references_by_ascending_distance(self) -> None:
        ranked = nearest_by_distance_then_index(_distances(0.3, 0.1, 0.2), k=3)

        assert ranked == [(1, 0.1), (2, 0.2), (0, 0.3)]

    def test_should_put_the_lower_index_first_when_distances_tie(self) -> None:
        ranked = nearest_by_distance_then_index(_distances(0.5, 0.1, 0.5, 0.1), k=4)

        assert ranked == [(1, 0.1), (3, 0.1), (0, 0.5), (2, 0.5)]

    def test_should_return_every_reference_when_k_exceeds_their_number(self) -> None:
        ranked = nearest_by_distance_then_index(_distances(0.3, 0.1, 0.2), k=5)

        assert len(ranked) == 3

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_return_nothing_when_k_is_not_positive(self, k: int) -> None:
        assert nearest_by_distance_then_index(_distances(0.3, 0.1, 0.2), k=k) == []

    def test_should_report_the_given_reference_indices_when_they_are_supplied(self) -> None:
        ranked = nearest_by_distance_then_index(_distances(0.3, 0.1), k=2, reference_indices=np.array([7, 4]))

        assert ranked == [(4, 0.1), (7, 0.3)]

    def test_should_break_a_tie_by_reference_index_rather_than_position_when_indices_are_supplied(self) -> None:
        ranked = nearest_by_distance_then_index(_distances(0.2, 0.1, 0.1), k=3, reference_indices=np.array([5, 9, 2]))

        assert ranked == [(2, 0.1), (9, 0.1), (5, 0.2)]


def _references_tied_around_one_half() -> list:
    return [_document(0.25), _document(0.75), _document(0.25), _document(1.0)]


class TestIndexReferences:
    def test_should_return_an_exhaustive_search_when_the_calculator_has_no_search_of_its_own(self) -> None:
        search = FirstBinGapDistanceCalculator().index_references(_references())

        assert isinstance(search, ExhaustiveNearestReferenceSearch)

    def test_should_rank_like_a_stable_sort_of_the_distance_matrix_row_when_searching(self) -> None:
        calculator = FirstBinGapDistanceCalculator()
        query, references = _document(0.5), _references_tied_around_one_half()
        row = calculator.compute_distance_matrix([query], references)[0]

        ranked = calculator.index_references(references).nearest(query, k=3)

        expected = [(int(index), float(row[index])) for index in np.argsort(row, kind="stable")[:3]]
        assert ranked == expected

    def test_should_keep_reference_order_among_equal_distances_when_searching(self) -> None:
        ranked = (
            FirstBinGapDistanceCalculator()
            .index_references(_references_tied_around_one_half())
            .nearest(_document(0.5), k=3)
        )

        assert ranked == [(0, 0.25), (1, 0.25), (2, 0.25)]

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_find_nothing_when_k_is_not_positive(self, k: int) -> None:
        search = FirstBinGapDistanceCalculator().index_references(_references())

        assert search.nearest(_document(0.5), k=k) == []

    def test_should_find_nothing_when_there_are_no_references(self) -> None:
        search = FirstBinGapDistanceCalculator().index_references([])

        assert search.nearest(_document(0.5), k=1) == []
