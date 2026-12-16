import itertools
from fractions import Fraction
from typing import Iterator, List, Sequence, Tuple

import pytest

from colors_of_meaning.domain.model.chance_floor import ChanceFloor

QUERY_LABELS = [0, 0, 1, 2]
DEPTHS = [1, 3, 10]


def _reference_label_sets() -> Iterator[Tuple[int, ...]]:
    for size in range(1, 7):
        for label_count in (2, 3):
            yield from itertools.combinations_with_replacement(range(label_count), size)


def _first_hit_rank(ordering: Sequence[int], query_label: int, depth: int) -> int:
    hits = [rank for rank, label in enumerate(ordering[:depth], start=1) if label == query_label]
    return hits[0] if hits else 0


def _reciprocal_rank(ordering: Sequence[int], query_label: int, depth: int) -> Fraction:
    rank = _first_hit_rank(ordering, query_label, depth)
    return Fraction(1, rank) if rank else Fraction(0)


def _hit(ordering: Sequence[int], query_label: int, k: int) -> Fraction:
    return Fraction(int(query_label in ordering[:k]))


def _orderings(reference_labels: Sequence[int]) -> List[Tuple[int, ...]]:
    return list(itertools.permutations(reference_labels))


def _enumerated_mrr(reference_labels: Sequence[int], depth: int) -> Fraction:
    orderings = _orderings(reference_labels)
    total = sum(
        (_reciprocal_rank(ordering, label, depth) for ordering in orderings for label in QUERY_LABELS), Fraction(0)
    )
    return total / (len(orderings) * len(QUERY_LABELS))


def _enumerated_hit_rate(reference_labels: Sequence[int], k: int) -> Fraction:
    orderings = _orderings(reference_labels)
    total = sum((_hit(ordering, label, k) for ordering in orderings for label in QUERY_LABELS), Fraction(0))
    return total / (len(orderings) * len(QUERY_LABELS))


def _mrr_error(reference_labels: Sequence[int], depth: int) -> float:
    floor = ChanceFloor.from_labels(reference_labels, QUERY_LABELS, [depth])
    return abs(floor.mrr - float(_enumerated_mrr(reference_labels, depth)))


def _recall_error(reference_labels: Sequence[int], k: int) -> float:
    floor = ChanceFloor.from_labels(reference_labels, QUERY_LABELS, [k])
    return abs(floor.recall_at_k[k] - float(_enumerated_hit_rate(reference_labels, k)))


class TestChanceFloorAccuracy:
    def test_should_return_one_over_the_label_count_when_every_query_label_occurs(self) -> None:
        floor = ChanceFloor.from_labels([0, 0, 1, 2], [0, 1], [1])

        assert floor.accuracy == pytest.approx(1 / 3, abs=1e-15)

    def test_should_count_only_occurring_query_labels_when_a_query_label_is_absent(self) -> None:
        floor = ChanceFloor.from_labels([0, 1], [0, 5], [1])

        assert floor.accuracy == 0.25

    def test_should_weight_each_query_label_by_its_query_count_when_scoring_accuracy(self) -> None:
        floor = ChanceFloor.from_labels([0, 1], [0, 0, 5], [1])

        assert floor.accuracy == pytest.approx(1 / 3, abs=1e-15)

    def test_should_score_the_most_frequent_reference_label_when_guessing_the_majority_class(self) -> None:
        floor = ChanceFloor.from_labels([0, 1, 1], [0, 1, 1], [1])

        assert floor.majority_class_accuracy == pytest.approx(2 / 3, abs=1e-15)

    def test_should_pick_the_lowest_label_when_reference_counts_tie(self) -> None:
        floor = ChanceFloor.from_labels([2, 2, 1, 1], [1, 2, 2], [1])

        assert floor.majority_class_accuracy == pytest.approx(1 / 3, abs=1e-15)


class TestChanceFloorRanking:
    def test_should_return_the_share_of_same_class_references_when_k_is_one(self) -> None:
        floor = ChanceFloor.from_labels([0, 0, 1, 1], [0], [1])

        assert floor.recall_at_k[1] == 0.5

    def test_should_return_the_hand_computed_mrr_when_truncated_at_depth_two(self) -> None:
        floor = ChanceFloor.from_labels([0, 0, 1, 1], [0], [1, 2])

        assert floor.mrr == pytest.approx(2 / 3, abs=1e-15)

    def test_should_match_exhaustive_enumeration_of_mrr_when_references_are_small(self) -> None:
        errors = [_mrr_error(labels, depth) for labels in _reference_label_sets() for depth in DEPTHS]

        assert max(errors) < 1e-12

    def test_should_match_exhaustive_enumeration_of_recall_when_references_are_small(self) -> None:
        errors = [_recall_error(labels, k) for labels in _reference_label_sets() for k in (1, 2, 3, 10)]

        assert max(errors) < 1e-12

    def test_should_cap_the_cut_off_at_the_reference_count_when_k_exceeds_it(self) -> None:
        floor = ChanceFloor.from_labels([0, 1], [0], [5])

        assert floor.recall_at_k[5] == 1.0

    def test_should_report_zero_recall_when_the_query_label_is_absent(self) -> None:
        floor = ChanceFloor.from_labels([0, 1], [7], [1, 2])

        assert floor.recall_at_k == {1: 0.0, 2: 0.0}

    def test_should_report_zero_mrr_when_the_query_label_is_absent(self) -> None:
        floor = ChanceFloor.from_labels([0, 1], [7], [1, 2])

        assert floor.mrr == 0.0


class TestChanceFloorValidation:
    def test_should_raise_when_there_are_no_references(self) -> None:
        with pytest.raises(ValueError, match="reference_labels must not be empty"):
            ChanceFloor.from_labels([], [0], [1])

    def test_should_raise_when_there_are_no_queries(self) -> None:
        with pytest.raises(ValueError, match="query_labels must not be empty"):
            ChanceFloor.from_labels([0], [], [1])

    def test_should_raise_when_k_values_is_empty(self) -> None:
        with pytest.raises(ValueError, match="k_values must not be empty"):
            ChanceFloor.from_labels([0], [0], [])

    def test_should_raise_when_a_k_value_is_not_positive(self) -> None:
        with pytest.raises(ValueError, match="k_values must be positive"):
            ChanceFloor.from_labels([0], [0], [1, 0])
