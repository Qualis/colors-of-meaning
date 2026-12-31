from typing import List, Tuple

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import (
    JensenShannonDistanceCalculator,
)
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    WassersteinDistanceCalculator,
)
from tests.colors_of_meaning.property_strategies import colored_documents

CODEBOOK = ColorCodebook.create_uniform_grid(bins_per_dimension=2)


def _calculators() -> List[DistanceCalculator]:
    return [
        JensenShannonDistanceCalculator(smoothing_epsilon=1e-8),
        CosineHistogramDistanceCalculator(smoothing_epsilon=1e-8),
        WassersteinDistanceCalculator(codebook=CODEBOOK),
    ]


def _documents(seed: int, count: int) -> List[ColoredDocument]:
    generator = np.random.default_rng(seed)
    histograms = generator.random((count, CODEBOOK.num_bins))
    return [ColoredDocument(histogram=row / row.sum()) for row in histograms]


def _per_pair_matrix(
    calculator: DistanceCalculator, queries: List[ColoredDocument], references: List[ColoredDocument]
) -> np.ndarray:
    return np.array([[calculator.compute_distance(query, reference) for reference in references] for query in queries])


@pytest.mark.parametrize("calculator", _calculators(), ids=lambda item: item.metric_name())
class TestBatchMatchesPerPairForEveryCalculator:
    def test_should_reproduce_the_per_pair_distances_when_computing_a_matrix(
        self, calculator: DistanceCalculator
    ) -> None:
        queries, references = _documents(seed=1, count=4), _documents(seed=2, count=5)

        matrix = calculator.compute_distance_matrix(queries, references)

        assert np.allclose(matrix, _per_pair_matrix(calculator, queries, references), rtol=1e-9, atol=1e-12)


MAXIMUM_DISTINCT_REFERENCES = 4
MAXIMUM_REFERENCES = 10
SINKHORN_REGULARISATION = 1.0


def _ranking_calculators() -> List[DistanceCalculator]:
    return [*_calculators(), WassersteinDistanceCalculator(CODEBOOK, sinkhorn_reg=SINKHORN_REGULARISATION)]


def _stable_ranking(calculator: DistanceCalculator, query: ColoredDocument, references: List[ColoredDocument], k: int):
    row = calculator.compute_distance_matrix([query], references)[0]
    return [(int(index), float(row[index])) for index in np.argsort(row, kind="stable")[: max(k, 0)]]


def _references_with_duplicates() -> List[ColoredDocument]:
    distinct = _documents(seed=3, count=3)
    return [distinct[0], distinct[1], distinct[0], distinct[2], distinct[1], distinct[0]]


@st.composite
def _corpora_with_duplicates(draw: st.DrawFn) -> Tuple[List[ColoredDocument], ColoredDocument, int]:
    distinct = draw(st.lists(colored_documents(CODEBOOK.num_bins), min_size=1, max_size=MAXIMUM_DISTINCT_REFERENCES))
    picks = st.integers(min_value=0, max_value=len(distinct) - 1)
    references = [distinct[pick] for pick in draw(st.lists(picks, min_size=1, max_size=MAXIMUM_REFERENCES))]
    query = draw(st.one_of(st.sampled_from(distinct), colored_documents(CODEBOOK.num_bins)))
    return references, query, draw(st.integers(min_value=-1, max_value=len(references) + 2))


@pytest.mark.parametrize("calculator", _ranking_calculators(), ids=lambda item: item.metric_name())
class TestNearestReferencesFollowTheDistanceMatrix:
    @pytest.mark.parametrize("k", range(-1, 9))
    def test_should_return_the_first_k_of_a_stable_sort_of_the_matrix_row_when_references_repeat(
        self, calculator: DistanceCalculator, k: int
    ) -> None:
        references, query = _references_with_duplicates(), _documents(seed=4, count=1)[0]

        ranked = calculator.index_references(references).nearest(query, k)

        assert ranked == _stable_ranking(calculator, query, references, k)

    @pytest.mark.parametrize("k", [-1, 0, 1, 3])
    def test_should_find_nothing_when_there_are_no_references(self, calculator: DistanceCalculator, k: int) -> None:
        assert calculator.index_references([]).nearest(_documents(seed=5, count=1)[0], k) == []


@pytest.mark.parametrize("calculator", _calculators(), ids=lambda item: item.metric_name())
class TestNearestReferencesFollowTheDistanceMatrixForAnyCorpus:
    @given(case=_corpora_with_duplicates())
    def test_should_return_the_first_k_of_a_stable_sort_of_the_matrix_row_for_any_corpus(
        self, calculator: DistanceCalculator, case: Tuple[List[ColoredDocument], ColoredDocument, int]
    ) -> None:
        references, query, k = case

        assert calculator.index_references(references).nearest(query, k) == _stable_ranking(
            calculator, query, references, k
        )
