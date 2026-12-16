from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Dict, Sequence


@dataclass(frozen=True)
class ChanceFloor:
    accuracy: float
    majority_class_accuracy: float
    mrr: float
    recall_at_k: Dict[int, float]

    @classmethod
    def from_labels(
        cls,
        reference_labels: Sequence[int],
        query_labels: Sequence[int],
        k_values: Sequence[int],
    ) -> "ChanceFloor":
        _validate(reference_labels, query_labels, k_values)
        reference_counts = Counter(reference_labels)
        query_counts = Counter(query_labels)
        return cls(
            accuracy=float(_uniform_guess_accuracy(reference_counts, query_counts)),
            majority_class_accuracy=float(_majority_guess_accuracy(reference_counts, query_counts)),
            mrr=float(_mean_reciprocal_rank(reference_counts, query_counts, max(k_values))),
            recall_at_k={k: float(_mean_hit_probability(reference_counts, query_counts, k)) for k in k_values},
        )


def _validate(reference_labels: Sequence[int], query_labels: Sequence[int], k_values: Sequence[int]) -> None:
    if not reference_labels:
        raise ValueError("reference_labels must not be empty")
    if not query_labels:
        raise ValueError("query_labels must not be empty")
    _validate_k_values(k_values)


def _validate_k_values(k_values: Sequence[int]) -> None:
    if not k_values:
        raise ValueError("k_values must not be empty")
    if min(k_values) <= 0:
        raise ValueError(f"k_values must be positive, got {list(k_values)}")


def _uniform_guess_accuracy(reference_counts: Counter[int], query_counts: Counter[int]) -> Fraction:
    occurring_queries = sum(count for label, count in query_counts.items() if label in reference_counts)
    return Fraction(occurring_queries, query_counts.total() * len(reference_counts))


def _majority_guess_accuracy(reference_counts: Counter[int], query_counts: Counter[int]) -> Fraction:
    return Fraction(query_counts[_majority_label(reference_counts)], query_counts.total())


def _majority_label(reference_counts: Counter[int]) -> int:
    highest_count = max(reference_counts.values())
    return min(label for label, count in reference_counts.items() if count == highest_count)


def _mean_hit_probability(reference_counts: Counter[int], query_counts: Counter[int], k: int) -> Fraction:
    reference_size = reference_counts.total()
    weighted = sum(
        (count * _hit_probability(reference_size, reference_counts[label], k) for label, count in query_counts.items()),
        Fraction(0),
    )
    return weighted / query_counts.total()


def _mean_reciprocal_rank(reference_counts: Counter[int], query_counts: Counter[int], depth: int) -> Fraction:
    reference_size = reference_counts.total()
    weighted = sum(
        (
            count * _reciprocal_rank_expectation(reference_size, reference_counts[label], depth)
            for label, count in query_counts.items()
        ),
        Fraction(0),
    )
    return weighted / query_counts.total()


def _hit_probability(reference_size: int, relevant_count: int, k: int) -> Fraction:
    cut_off = min(k, reference_size)
    return 1 - Fraction(comb(reference_size - relevant_count, cut_off), comb(reference_size, cut_off))


def _reciprocal_rank_expectation(reference_size: int, relevant_count: int, depth: int) -> Fraction:
    expectation = Fraction(0)
    no_hit_yet = Fraction(1)
    for rank in range(1, min(depth, reference_size) + 1):
        remaining = reference_size - rank + 1
        expectation += no_hit_yet * Fraction(relevant_count, remaining) / rank
        no_hit_yet *= Fraction(remaining - relevant_count, remaining)
    return expectation
