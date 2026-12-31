import math
import time
from typing import Callable, Dict, List, Sequence, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import ot
import pytest
from hypothesis import example, given
from scipy.stats import wasserstein_distance  # type: ignore

from colors_of_meaning.infrastructure.ml import wasserstein_distance_calculator as wasserstein_module
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    BOUND_TOLERANCE,
    SINKHORN_SHORTLIST_SIZE,
    LowerBoundedEarthMoverSearch,
    SinkhornShortlistSearch,
    WassersteinDistanceCalculator,
)
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.shared.correlation_id import correlation_id_scope
from tests.colors_of_meaning.property_strategies import (
    codebook_with_two_distinct_bins,
    colored_documents,
    earth_mover_search_cases,
)

PERCEPTUALLY_CLOSE_DELTA_E = np.sqrt(5.0)
PERCEPTUALLY_DISTANT_DELTA_E = np.sqrt(21600.0)
EQUIVALENCE_TOLERANCE = 1e-9
DOMAIN_MASS_OFFSET = 9e-6
CONVERGED_SINKHORN_REGULARISATION = 10.0
FEW_COLOUR_SENTENCE_COUNTS = (1, 3, 30, 300)
SCATTERED_SENTENCE_COUNTS = (30, 300)
PAIRS_PER_SENTENCE_COUNT = 3
SCATTERED_PALETTE_SIZE = 64
SCATTERED_PALETTE_SEED = 0
SCATTERED_DOCUMENT_SEED = 100
IDENTICAL_DOCUMENT_SEED = 200
IDENTICAL_DOCUMENT_SENTENCES = 300
GRID_DOCUMENT_SEED = 7
BENCHMARK_DOCUMENT_SEED = 11
BENCHMARK_SENTENCE_COUNTS = (1, 3)
BENCHMARK_PAIRS_PER_SENTENCE_COUNT = 6
USED_COLOUR_TIMING_REPEATS = 3
MINIMUM_BENCHMARK_SPEEDUP = 20.0
EIGHT_COLOUR_GRID_BINS_PER_DIMENSION = 2
EIGHT_COLOUR_PALETTE_COORDINATE_SHAPE = (8, 3)
FLOAT64_EPSILON = float(np.finfo(np.float64).eps)
LAB_BOX_DIAGONAL = math.dist((0.0, -128.0, -128.0), (100.0, 127.0, 127.0))
SWAPPED_TRANSPORT_PRECISION = 2 * SCATTERED_PALETTE_SIZE * LAB_BOX_DIAGONAL * FLOAT64_EPSILON
EXPANDED_GROUND_COST_PRECISION = 1e-5
SUB_UNIT_SINKHORN_REGULARISATION = 0.5
POT_SINKHORN_STOP_THRESHOLD = 1e-9
SUB_UNIT_SINKHORN_PRECISION = 2 * POT_SINKHORN_STOP_THRESHOLD * LAB_BOX_DIAGONAL
KERNEL_UNDERFLOW_REGULARISATION = 0.1
LOGGED_CORRELATION_ID = "wasserstein-construction"
EXTREME_CORNER_CODEBOOK = ColorCodebook(
    colors=[
        LabColor(l=100.0, a=127.0, b=127.0),
        LabColor(l=100.0, a=127.0, b=127.0),
        LabColor(l=0.0, a=-128.0, b=-128.0),
    ],
    num_bins=3,
)
SHRUNK_NEAR_COINCIDENT_CODEBOOK = ColorCodebook(
    colors=[LabColor(l=59.138671875, a=25.0, b=0.0), LabColor(l=59.13873509442303, a=25.0, b=0.0)],
    num_bins=2,
)
DUPLICATED_COLOUR_CODEBOOK = ColorCodebook(
    colors=[LabColor(l=90.67747021056464, a=123.91954995893457, b=-116.04921389661116)] * 2,
    num_bins=2,
)
SINGLE_PRECISION_NEAR_COINCIDENT_CODEBOOK = ColorCodebook(
    colors=[
        LabColor(*np.array(color.to_tuple(), dtype=np.float32)) for color in SHRUNK_NEAR_COINCIDENT_CODEBOOK.colors
    ],
    num_bins=2,
)

DocumentPair = Tuple[ColoredDocument, ColoredDocument]


def _three_color_codebook() -> ColorCodebook:
    near_origin = LabColor(l=50.0, a=0.0, b=0.0)
    near_neighbour = LabColor(l=50.0, a=2.0, b=1.0)
    far_corner = LabColor(l=10.0, a=100.0, b=-100.0)
    return ColorCodebook(colors=[near_origin, near_neighbour, far_corner], num_bins=3)


def _scattered_palette(seed: int) -> ColorCodebook:
    generator = np.random.default_rng(seed)
    coordinates = generator.uniform(
        low=[0.0, -128.0, -128.0], high=[100.0, 127.0, 127.0], size=(SCATTERED_PALETTE_SIZE, 3)
    )
    return ColorCodebook(colors=[LabColor(*row.tolist()) for row in coordinates], num_bins=SCATTERED_PALETTE_SIZE)


def _document(histogram_values: list) -> ColoredDocument:
    return ColoredDocument(histogram=np.array(histogram_values, dtype=np.float64))


def _sparse_document(mass_by_colour: Dict[int, float], num_bins: int) -> ColoredDocument:
    histogram = np.zeros(num_bins, dtype=np.float64)
    histogram[list(mass_by_colour)] = list(mass_by_colour.values())
    return ColoredDocument(histogram=histogram)


def _random_document(generator: np.random.Generator, sentences: int, num_bins: int) -> ColoredDocument:
    return ColoredDocument.from_color_sequence(generator.integers(0, num_bins, sentences).tolist(), num_bins)


def _random_pairs(
    seed: int, sentence_counts: Sequence[int], num_bins: int, pairs_per_count: int = PAIRS_PER_SENTENCE_COUNT
) -> List[DocumentPair]:
    generator = np.random.default_rng(seed)
    return [
        (_random_document(generator, sentences, num_bins), _random_document(generator, sentences, num_bins))
        for sentences in sentence_counts
        for _ in range(pairs_per_count)
    ]


def _full_palette_cost(codebook: ColorCodebook) -> np.ndarray:
    coordinates = np.array([[color.l, color.a, color.b] for color in codebook.colors], dtype=np.float64)
    return np.asarray(ot.dist(coordinates, coordinates, metric="euclidean"), dtype=np.float64)


def _full_palette_transport(full_cost: np.ndarray, source: ColoredDocument, target: ColoredDocument) -> float:
    return float(ot.emd2(source.histogram, target.histogram, full_cost))


def _full_support_sinkhorn(
    codebook: ColorCodebook, source: ColoredDocument, target: ColoredDocument, regularisation: float
) -> float:
    full_cost = _full_palette_cost(codebook)
    with np.errstate(divide="ignore"):
        regularised_distance = ot.sinkhorn2(
            source.histogram, target.histogram, full_cost, regularisation, method="sinkhorn_log"
        )
    return float(regularised_distance)


def _largest_gap_from_full_palette_transport(codebook: ColorCodebook, pairs: List[DocumentPair]) -> float:
    calculator = WassersteinDistanceCalculator(codebook=codebook)
    full_cost = _full_palette_cost(codebook)
    gaps = [abs(calculator.compute_distance(*pair) - _full_palette_transport(full_cost, *pair)) for pair in pairs]
    return max(gaps)


def _single_colour_document(bin_index: int, codebook: ColorCodebook) -> ColoredDocument:
    return ColoredDocument.from_color_sequence([bin_index], codebook.num_bins)


def _lab_distance(first: LabColor, second: LabColor) -> float:
    return math.dist(first.to_tuple(), second.to_tuple())


def _cost_shape_passed_to(solver_spy: MagicMock) -> Tuple[int, ...]:
    return tuple(solver_spy.call_args.args[2].shape)


def _elapsed_seconds(action: Callable[[], object]) -> float:
    started_at = time.perf_counter()
    action()
    return time.perf_counter() - started_at


def _fastest_elapsed_seconds(action: Callable[[], object], repeats: int) -> float:
    return min(_elapsed_seconds(action) for _ in range(repeats))


class TestWassersteinDistanceCalculator:
    def test_should_return_wasserstein_when_metric_name_is_requested(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())

        assert calculator.metric_name() == "wasserstein"

    def test_should_return_sinkhorn_when_metric_name_is_requested_from_an_entropic_calculator(self) -> None:
        calculator = WassersteinDistanceCalculator(
            codebook=_three_color_codebook(), sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION
        )

        assert calculator.metric_name() == "sinkhorn"

    def test_should_yield_small_distance_when_mass_moves_between_perceptually_close_colors(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())

        distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 1.0, 0.0]))

        assert distance == pytest.approx(PERCEPTUALLY_CLOSE_DELTA_E, abs=1e-6)

    def test_should_yield_larger_distance_when_mass_moves_between_perceptually_distant_colors(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())

        close_distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 1.0, 0.0]))
        distant_distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 0.0, 1.0]))

        assert distant_distance > close_distance

    def test_should_return_zero_when_histograms_are_identical(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())
        histogram = [0.2, 0.3, 0.5]

        distance = calculator.compute_distance(_document(histogram), _document(histogram))

        assert distance == pytest.approx(0.0, abs=1e-9)

    def test_should_raise_value_error_when_first_document_bins_do_not_match_codebook(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())

        with pytest.raises(ValueError):
            calculator.compute_distance(_document([0.5, 0.5]), _document([0.2, 0.3, 0.5]))

    def test_should_raise_value_error_when_second_document_bins_do_not_match_codebook(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())

        with pytest.raises(ValueError):
            calculator.compute_distance(_document([0.2, 0.3, 0.5]), _document([0.5, 0.5]))

    def test_should_use_exact_emd_over_euclidean_ground_cost_when_sinkhorn_reg_is_none(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook(), sinkhorn_reg=None)

        distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 0.0, 1.0]))

        assert distance == pytest.approx(PERCEPTUALLY_DISTANT_DELTA_E, abs=1e-6)

    def test_should_equal_the_exact_distance_when_sinkhorn_regularisation_is_zero(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook(), sinkhorn_reg=0.0)

        distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 1.0, 0.0]))

        assert distance == pytest.approx(PERCEPTUALLY_CLOSE_DELTA_E, abs=EQUIVALENCE_TOLERANCE)

    def test_should_use_sinkhorn_when_sinkhorn_reg_is_set(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook(), sinkhorn_reg=1.0)

        close_distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 1.0, 0.0]))
        distant_distance = calculator.compute_distance(_document([1.0, 0.0, 0.0]), _document([0.0, 0.0, 1.0]))

        assert np.isfinite(distant_distance) and distant_distance >= 0 and distant_distance > close_distance

    def test_should_compute_no_cost_matrix_when_constructed(self) -> None:
        with patch.object(wasserstein_module.ot, "dist", wraps=ot.dist) as cost_matrix_spy:
            WassersteinDistanceCalculator(codebook=_three_color_codebook())

        assert cost_matrix_spy.call_count == 0

    def test_should_pass_only_used_colours_to_the_transport_solver_when_documents_are_sparse(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=8)
        calculator = WassersteinDistanceCalculator(codebook=codebook)
        source = _sparse_document({3: 0.5, 200: 0.5}, codebook.num_bins)
        target = _sparse_document({3: 0.2, 64: 0.3, 511: 0.5}, codebook.num_bins)

        with patch.object(wasserstein_module.ot, "emd2", wraps=ot.emd2) as transport_spy:
            calculator.compute_distance(source, target)

        assert _cost_shape_passed_to(transport_spy) == (2, 3)

    def test_should_pass_only_used_colours_to_the_entropic_solver_when_regularised(self) -> None:
        calculator = WassersteinDistanceCalculator(
            codebook=_three_color_codebook(), sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION
        )

        with patch.object(wasserstein_module.ot, "sinkhorn2", wraps=ot.sinkhorn2) as entropic_spy:
            calculator.compute_distance(_document([0.5, 0.5, 0.0]), _document([0.0, 0.3, 0.7]))

        assert _cost_shape_passed_to(entropic_spy) == (2, 2)

    def test_should_compare_documents_when_masses_differ_within_domain_tolerance(self) -> None:
        calculator = WassersteinDistanceCalculator(codebook=_three_color_codebook())
        lighter = _document([0.5, 0.5 - DOMAIN_MASS_OFFSET, 0.0])
        heavier = _document([0.0, 0.3, 0.7 + DOMAIN_MASS_OFFSET])

        distance = calculator.compute_distance(lighter, heavier)

        assert np.isfinite(distance)

    def test_should_match_full_palette_transport_when_documents_use_few_colours(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=8)
        pairs = _random_pairs(GRID_DOCUMENT_SEED, FEW_COLOUR_SENTENCE_COUNTS, codebook.num_bins)

        assert _largest_gap_from_full_palette_transport(codebook, pairs) <= EQUIVALENCE_TOLERANCE

    def test_should_match_full_palette_transport_when_palette_is_scattered(self) -> None:
        codebook = _scattered_palette(SCATTERED_PALETTE_SEED)
        pairs = _random_pairs(SCATTERED_DOCUMENT_SEED, SCATTERED_SENTENCE_COUNTS, codebook.num_bins)

        assert _largest_gap_from_full_palette_transport(codebook, pairs) <= EQUIVALENCE_TOLERANCE

    def test_should_return_exactly_zero_when_documents_are_identical_on_a_scattered_palette(self) -> None:
        codebook = _scattered_palette(SCATTERED_PALETTE_SEED)
        calculator = WassersteinDistanceCalculator(codebook=codebook)
        generator = np.random.default_rng(IDENTICAL_DOCUMENT_SEED)
        document = _random_document(generator, IDENTICAL_DOCUMENT_SENTENCES, codebook.num_bins)

        assert calculator.compute_distance(document, document) == 0.0

    def test_should_match_full_support_sinkhorn_when_regularisation_converges(self) -> None:
        codebook = _three_color_codebook()
        calculator = WassersteinDistanceCalculator(codebook=codebook, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)
        source = _document([0.5, 0.5, 0.0])
        target = _document([0.0, 0.3, 0.7])

        distance = calculator.compute_distance(source, target)

        assert distance == pytest.approx(
            _full_support_sinkhorn(codebook, source, target, CONVERGED_SINKHORN_REGULARISATION),
            abs=EQUIVALENCE_TOLERANCE,
        )

    def test_should_match_full_support_sinkhorn_when_regularisation_is_below_one(self) -> None:
        codebook = _three_color_codebook()
        calculator = WassersteinDistanceCalculator(codebook=codebook, sinkhorn_reg=SUB_UNIT_SINKHORN_REGULARISATION)
        source = _document([0.5, 0.5, 0.0])
        target = _document([0.0, 0.3, 0.7])

        distance = calculator.compute_distance(source, target)

        assert distance == pytest.approx(
            _full_support_sinkhorn(codebook, source, target, SUB_UNIT_SINKHORN_REGULARISATION),
            abs=SUB_UNIT_SINKHORN_PRECISION,
        )

    def test_should_equal_the_colour_difference_when_the_entropic_kernel_underflows(self) -> None:
        codebook = _three_color_codebook()
        calculator = WassersteinDistanceCalculator(codebook=codebook, sinkhorn_reg=KERNEL_UNDERFLOW_REGULARISATION)

        distance = calculator.compute_distance(
            _single_colour_document(0, codebook), _single_colour_document(2, codebook)
        )

        assert distance == pytest.approx(PERCEPTUALLY_DISTANT_DELTA_E, abs=EXPANDED_GROUND_COST_PRECISION)

    def test_should_equal_the_colour_difference_when_palette_coordinates_are_single_precision(self) -> None:
        codebook = SINGLE_PRECISION_NEAR_COINCIDENT_CODEBOOK
        calculator = WassersteinDistanceCalculator(codebook)

        distance = calculator.compute_distance(
            _single_colour_document(0, codebook), _single_colour_document(1, codebook)
        )

        assert distance == pytest.approx(
            _lab_distance(codebook.colors[0], codebook.colors[1]), abs=EXPANDED_GROUND_COST_PRECISION
        )

    def test_should_log_the_sinkhorn_transport_strategy_when_regularised(self) -> None:
        with patch.object(wasserstein_module, "logger") as mock_logger:
            WassersteinDistanceCalculator(
                codebook=_three_color_codebook(), sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION
            )

        assert mock_logger.info.call_args.kwargs["extra"].get("transport_strategy") == "sinkhorn"

    def test_should_log_the_calculator_configuration_once_when_constructed(self) -> None:
        with patch.object(wasserstein_module, "logger") as mock_logger, correlation_id_scope(LOGGED_CORRELATION_ID):
            WassersteinDistanceCalculator(codebook=_three_color_codebook())

        mock_logger.info.assert_called_once_with(
            "Initialised perceptual Wasserstein distance calculator",
            extra={
                "correlation_id": LOGGED_CORRELATION_ID,
                "codebook_size": 3,
                "palette_coordinates_shape": (3, 3),
                "transport_strategy": "exact",
            },
        )

    def test_should_log_palette_coordinates_shape_when_constructed(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=EIGHT_COLOUR_GRID_BINS_PER_DIMENSION)

        with patch.object(wasserstein_module, "logger") as mock_logger:
            WassersteinDistanceCalculator(codebook=codebook)

        assert (
            mock_logger.info.call_args.kwargs["extra"].get("palette_coordinates_shape")
            == EIGHT_COLOUR_PALETTE_COORDINATE_SHAPE
        )

    def test_should_compute_distance_for_full_size_codebook_without_warning(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=16)
        calculator = WassersteinDistanceCalculator(codebook=codebook)
        source = np.zeros(codebook.num_bins, dtype=np.float64)
        source[0] = 1.0
        target = np.zeros(codebook.num_bins, dtype=np.float64)
        target[-1] = 1.0

        distance = calculator.compute_distance(ColoredDocument(histogram=source), ColoredDocument(histogram=target))

        assert np.isfinite(distance) and distance > 0


@pytest.mark.benchmark
class TestUsedColourTransportBenchmark:
    def test_should_outpace_full_palette_transport_when_documents_use_one_or_three_colours(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=16)
        calculator = WassersteinDistanceCalculator(codebook=codebook)
        full_cost = _full_palette_cost(codebook)
        pairs = _random_pairs(
            BENCHMARK_DOCUMENT_SEED, BENCHMARK_SENTENCE_COUNTS, codebook.num_bins, BENCHMARK_PAIRS_PER_SENTENCE_COUNT
        )

        full_palette_seconds = _elapsed_seconds(lambda: [_full_palette_transport(full_cost, *pair) for pair in pairs])
        used_colour_seconds = _fastest_elapsed_seconds(
            lambda: [calculator.compute_distance(*pair) for pair in pairs], USED_COLOUR_TIMING_REPEATS
        )

        assert full_palette_seconds / used_colour_seconds >= MINIMUM_BENCHMARK_SPEEDUP


class TestWassersteinDistanceProperties:
    @given(colored_documents(SCATTERED_PALETTE_SIZE), colored_documents(SCATTERED_PALETTE_SIZE))
    @example(
        first=ColoredDocument(histogram=np.full(SCATTERED_PALETTE_SIZE, 1.0 / SCATTERED_PALETTE_SIZE)),
        second=_sparse_document({0: 1.0}, SCATTERED_PALETTE_SIZE),
    )
    def test_should_measure_the_same_distance_when_the_documents_are_swapped(
        self, first: ColoredDocument, second: ColoredDocument
    ) -> None:
        calculator = WassersteinDistanceCalculator(_scattered_palette(SCATTERED_PALETTE_SEED))

        assert calculator.compute_distance(first, second) == pytest.approx(
            calculator.compute_distance(second, first), abs=SWAPPED_TRANSPORT_PRECISION
        )

    @given(colored_documents(SCATTERED_PALETTE_SIZE))
    @example(document=_sparse_document({0: 1.0}, SCATTERED_PALETTE_SIZE))
    def test_should_return_exactly_zero_when_a_document_is_compared_with_an_equal_copy(
        self, document: ColoredDocument
    ) -> None:
        calculator = WassersteinDistanceCalculator(_scattered_palette(SCATTERED_PALETTE_SEED))

        assert calculator.compute_distance(document, ColoredDocument(histogram=document.histogram.copy())) == 0.0

    @given(codebook_with_two_distinct_bins())
    @example(case=(SHRUNK_NEAR_COINCIDENT_CODEBOOK, 0, 1))
    @example(case=(DUPLICATED_COLOUR_CODEBOOK, 0, 1))
    @example(case=(EXTREME_CORNER_CODEBOOK, 0, 1))
    @example(case=(EXTREME_CORNER_CODEBOOK, 1, 2))
    @example(case=(EXTREME_CORNER_CODEBOOK, 2, 2))
    def test_should_equal_the_colour_difference_when_both_documents_hold_a_single_colour(
        self, case: Tuple[ColorCodebook, int, int]
    ) -> None:
        codebook, source_bin, target_bin = case
        calculator = WassersteinDistanceCalculator(codebook)

        distance = calculator.compute_distance(
            _single_colour_document(source_bin, codebook), _single_colour_document(target_bin, codebook)
        )

        assert distance == pytest.approx(
            _lab_distance(codebook.colors[source_bin], codebook.colors[target_bin]), abs=EXPANDED_GROUND_COST_PRECISION
        )


SIXTEEN_STEP_GRID = ColorCodebook.create_uniform_grid(bins_per_dimension=16)
SIXTEEN_STEP_GRID_SPACING = 17.0
EIGHT_STEP_GRID = ColorCodebook.create_uniform_grid(bins_per_dimension=8)
SHORTLIST_CORPUS_SIZE = 150
SHORTLIST_CORPUS_SEED = 3
SearchCase = Tuple[ColorCodebook, ColoredDocument, List[ColoredDocument]]
NEAR_COINCIDENT_ONE_HOT_CASE: SearchCase = (
    EXTREME_CORNER_CODEBOOK,
    _single_colour_document(0, EXTREME_CORNER_CODEBOOK),
    [_single_colour_document(1, EXTREME_CORNER_CODEBOOK), _single_colour_document(2, EXTREME_CORNER_CODEBOOK)],
)
SHRUNK_NEAR_COINCIDENT_CASE: SearchCase = (
    SHRUNK_NEAR_COINCIDENT_CODEBOOK,
    _single_colour_document(0, SHRUNK_NEAR_COINCIDENT_CODEBOOK),
    [_single_colour_document(1, SHRUNK_NEAR_COINCIDENT_CODEBOOK)],
)


def _grid_document(*bins: int, codebook: ColorCodebook = SIXTEEN_STEP_GRID) -> ColoredDocument:
    return ColoredDocument.from_color_sequence(list(bins), codebook.num_bins)


def _exhaustive_ranking(
    calculator: WassersteinDistanceCalculator, query: ColoredDocument, references: List[ColoredDocument], k: int
) -> List[Tuple[int, float]]:
    row = calculator.compute_distance_matrix([query], references)[0]
    return [(int(index), float(row[index])) for index in np.argsort(row, kind="stable")[: max(k, 0)]]


def _bound_excess(case: SearchCase) -> float:
    codebook, query, references = case
    calculator = WassersteinDistanceCalculator(codebook)
    bounds = LowerBoundedEarthMoverSearch(calculator, references).lower_bounds(calculator.support_of(query))
    distances = calculator.compute_distance_matrix([query], references)[0]
    return float(np.max(bounds - distances))


def _grid_neighbours_with_ties() -> List[ColoredDocument]:
    centre = 4 * 256 + 8 * 16 + 8
    return [
        _grid_document(centre + 16),
        _grid_document(centre + 1),
        _grid_document(centre - 16),
        _grid_document(centre),
        _grid_document(centre + 1),
        _grid_document(centre - 1),
        _grid_document(centre + 3 * 256),
    ]


def _two_colour_neighbours_with_ties() -> List[ColoredDocument]:
    centre = 4 * 256 + 8 * 16 + 8
    return [
        _grid_document(centre + 16, centre),
        _grid_document(centre + 1, centre - 1),
        _grid_document(centre - 16, centre),
        _grid_document(centre, centre + 1),
        _grid_document(centre + 1, centre - 1),
        _grid_document(centre - 1, centre + 256),
        _grid_document(centre + 3 * 256, centre),
    ]


def _per_axis_earth_mover_norm(
    calculator: WassersteinDistanceCalculator, query: ColoredDocument, reference: ColoredDocument
) -> float:
    palette = calculator.palette_coordinates()
    (query_colours, query_mass), (reference_colours, reference_mass) = (
        calculator.support_of(query),
        calculator.support_of(reference),
    )
    per_axis = [
        wasserstein_distance(palette[query_colours, axis], palette[reference_colours, axis], query_mass, reference_mass)
        for axis in range(3)
    ]
    return float(np.linalg.norm(per_axis))


def _transported_colours(distance_spy: MagicMock) -> set:
    return {int(call.args[1][0][0]) for call in distance_spy.call_args_list if len(call.args) == 2}


def _shortlist_corpus() -> List[ColoredDocument]:
    bins = np.random.default_rng(SHORTLIST_CORPUS_SEED).choice(EIGHT_STEP_GRID.num_bins, SHORTLIST_CORPUS_SIZE, False)
    return [_grid_document(int(colour), codebook=EIGHT_STEP_GRID) for colour in bins]


class TestDistanceBetweenSupports:
    @given(colored_documents(SCATTERED_PALETTE_SIZE), colored_documents(SCATTERED_PALETTE_SIZE))
    def test_should_measure_exactly_what_compute_distance_measures_when_given_the_used_colours(
        self, first: ColoredDocument, second: ColoredDocument
    ) -> None:
        calculator = WassersteinDistanceCalculator(_scattered_palette(SCATTERED_PALETTE_SEED))

        distance = calculator.distance_between_supports(calculator.support_of(first), calculator.support_of(second))

        assert distance == calculator.compute_distance(first, second)

    def test_should_reject_a_document_from_another_codebook_when_reading_its_support(self) -> None:
        calculator = WassersteinDistanceCalculator(_three_color_codebook())

        with pytest.raises(ValueError, match="Documents must share the calculator's codebook size"):
            calculator.support_of(_document([0.5, 0.5]))


class TestEarthMoverLowerBounds:
    @given(case=earth_mover_search_cases())
    @example(case=NEAR_COINCIDENT_ONE_HOT_CASE)
    @example(case=SHRUNK_NEAR_COINCIDENT_CASE)
    def test_should_never_exceed_the_earth_mover_distance_by_more_than_the_tolerance(self, case: SearchCase) -> None:
        assert _bound_excess(case) <= BOUND_TOLERANCE

    def test_should_bound_by_the_axis_marginals_when_they_are_the_tighter_bound(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        search = LowerBoundedEarthMoverSearch(calculator, [_grid_document(2, 4)])

        bounds = search.lower_bounds(calculator.support_of(_grid_document(0, 2)))

        assert bounds[0] == pytest.approx(2 * SIXTEEN_STEP_GRID_SPACING, abs=BOUND_TOLERANCE)

    def test_should_bound_by_the_norm_of_the_per_axis_earth_mover_distances_when_they_exceed_the_centroid_gap(
        self,
    ) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        query, reference = _grid_document(1146, 1177), _grid_document(648, 1159)

        bounds = LowerBoundedEarthMoverSearch(calculator, [reference]).lower_bounds(calculator.support_of(query))

        assert bounds[0] == pytest.approx(_per_axis_earth_mover_norm(calculator, query, reference), abs=1e-9)

    def test_should_bound_by_the_relaxed_distance_when_it_is_the_tighter_bound(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        search = LowerBoundedEarthMoverSearch(calculator, [_grid_document(1, 16)])

        bounds = search.lower_bounds(calculator.support_of(_grid_document(0, 17)))

        assert bounds[0] == pytest.approx(SIXTEEN_STEP_GRID_SPACING, abs=BOUND_TOLERANCE)

    def test_should_take_the_costlier_side_of_the_relaxed_distance_when_its_sides_differ(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        search = LowerBoundedEarthMoverSearch(calculator, [_grid_document(16)])

        bounds = search.lower_bounds(calculator.support_of(_grid_document(0, 1)))

        assert bounds[0] == pytest.approx(SIXTEEN_STEP_GRID_SPACING * (1 + math.sqrt(2)) / 2, abs=BOUND_TOLERANCE)


class TestLowerBoundedEarthMoverSearch:
    def test_should_search_by_lower_bounds_when_indexing_references_for_exact_transport(self) -> None:
        search = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID).index_references(_grid_neighbours_with_ties())

        assert isinstance(search, LowerBoundedEarthMoverSearch)

    @pytest.mark.parametrize("k", range(1, 9))
    def test_should_rank_exactly_like_an_exhaustive_search_when_distances_tie_at_the_kth_place(self, k: int) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        query, references = _grid_document(4 * 256 + 8 * 16 + 8), _grid_neighbours_with_ties()

        ranked = calculator.index_references(references).nearest(query, k)

        assert ranked == _exhaustive_ranking(calculator, query, references, k)

    def test_should_rank_the_earlier_reference_first_when_a_later_one_ties_its_distance_with_a_lower_bound(
        self,
    ) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        query, references = _grid_document(906, 1433), [_grid_document(936, 1400), _grid_document(888, 1401)]

        ranked = calculator.index_references(references).nearest(query, 1)

        assert ranked == _exhaustive_ranking(calculator, query, references, 1)

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_find_nothing_when_k_is_not_positive(self, k: int) -> None:
        search = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID).index_references(_grid_neighbours_with_ties())

        assert search.nearest(_grid_document(0), k) == []

    def test_should_find_nothing_when_there_are_no_references(self) -> None:
        search = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID).index_references([])

        assert search.nearest(_grid_document(0), 3) == []

    def test_should_stop_at_the_first_reference_whose_bound_exceeds_the_kth_distance(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        far_corner = [_grid_document(SIXTEEN_STEP_GRID.num_bins - 1)] * 5
        search = calculator.index_references([*far_corner, _grid_document(0), _grid_document(1)])

        with patch.object(calculator, "distance_between_supports", wraps=calculator.distance_between_supports) as spy:
            search.nearest(_grid_document(0), 2)

        assert spy.call_count == 2

    def test_should_still_score_a_reference_whose_bound_ties_the_kth_distance(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)
        far_corner = [_grid_document(SIXTEEN_STEP_GRID.num_bins - 1)] * 5
        search = calculator.index_references([*far_corner, _grid_document(0), _grid_document(1), _grid_document(1)])

        with patch.object(calculator, "distance_between_supports", wraps=calculator.distance_between_supports) as spy:
            search.nearest(_grid_document(0), 2)

        assert spy.call_count == 3

    def test_should_reject_a_query_from_another_codebook(self) -> None:
        search = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID).index_references(_grid_neighbours_with_ties())

        with pytest.raises(ValueError, match="Documents must share the calculator's codebook size"):
            search.nearest(_document([0.5, 0.5]), 1)

    def test_should_reject_references_from_another_codebook_when_indexing(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID)

        with pytest.raises(ValueError, match="Documents must share the calculator's codebook size"):
            calculator.index_references([_grid_document(0), _document([0.5, 0.5])])


class TestSinkhornShortlistSearch:
    def test_should_shortlist_by_exact_transport_when_indexing_references_under_regularisation(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)

        assert isinstance(calculator.index_references(_grid_neighbours_with_ties()), SinkhornShortlistSearch)

    @pytest.mark.parametrize("k", [0, -1])
    def test_should_find_nothing_without_running_the_exact_search_when_k_is_not_positive(self, k: int) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)
        search = calculator.index_references(_grid_neighbours_with_ties())

        with patch.object(calculator, "distance_between_supports", wraps=calculator.distance_between_supports) as spy:
            ranked = search.nearest(_grid_document(0), k)

        assert (ranked, spy.call_count) == ([], 0)

    def test_should_find_nothing_when_there_are_no_references(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)

        assert calculator.index_references([]).nearest(_grid_document(0), 3) == []

    @pytest.mark.parametrize("k", range(1, 9))
    def test_should_rank_like_an_exhaustive_sinkhorn_search_when_every_reference_fits_the_shortlist(
        self, k: int
    ) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)
        query, references = (
            _grid_document(4 * 256 + 8 * 16 + 8, 4 * 256 + 8 * 16 + 9),
            _two_colour_neighbours_with_ties(),
        )

        ranked = calculator.index_references(references).nearest(query, k)

        assert ranked == _exhaustive_ranking(calculator, query, references, k)

    def test_should_score_only_the_exact_earth_mover_shortlist_when_references_outnumber_it(self) -> None:
        calculator = WassersteinDistanceCalculator(EIGHT_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)
        references, query = _shortlist_corpus(), _grid_document(0, codebook=EIGHT_STEP_GRID)
        exact_shortlist = (
            WassersteinDistanceCalculator(EIGHT_STEP_GRID)
            .index_references(references)
            .nearest(query, SINKHORN_SHORTLIST_SIZE)
        )
        search = calculator.index_references(references)

        with patch.object(calculator, "distance_between_supports", wraps=calculator.distance_between_supports) as spy:
            search.nearest(query, 5)

        assert _transported_colours(spy) == {
            int(np.flatnonzero(references[index].histogram)[0]) for index, _ in exact_shortlist
        }

    def test_should_reject_a_query_from_another_codebook(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)
        search = calculator.index_references(_grid_neighbours_with_ties())

        with pytest.raises(ValueError, match="Documents must share the calculator's codebook size"):
            search.nearest(_document([0.5, 0.5]), 1)

    def test_should_reject_references_from_another_codebook_when_indexing(self) -> None:
        calculator = WassersteinDistanceCalculator(SIXTEEN_STEP_GRID, sinkhorn_reg=CONVERGED_SINKHORN_REGULARISATION)

        with pytest.raises(ValueError, match="Documents must share the calculator's codebook size"):
            calculator.index_references([_grid_document(0), _document([0.5, 0.5])])
