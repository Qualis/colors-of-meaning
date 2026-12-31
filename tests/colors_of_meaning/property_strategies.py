import math
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.rate_distortion_point import RateDistortionPoint
from colors_of_meaning.shared.lab_utils import delta_e, lab_to_rgb, rgb_to_lab

MAXIMUM_PALETTE_SIZE = 12
MINIMUM_PALETTE_WEIGHT = 1.0e-6
MAXIMUM_PALETTE_WEIGHT = 1.0e6
MAXIMUM_COLOR_LIST_LENGTH = 32
MAXIMUM_SEQUENCE_LENGTH = 200
MAXIMUM_SEQUENCE_BINS = 64
MINIMUM_PALETTE_SEPARATION = 2.0
EMBEDDING_MAGNITUDE = 1.0e3
MAXIMUM_FRONTIER_SIZE = 12
COARSE_FRONTIER_LEVELS = 4
RATE_DISTORTION_METHODS = ("color_vq", "pq")

eight_bit_channels = st.integers(min_value=0, max_value=255)
srgb_triples = st.tuples(eight_bit_channels, eight_bit_channels, eight_bit_channels)
lightnesses = st.floats(min_value=0.0, max_value=100.0)
opponent_axis_values = st.floats(min_value=-128.0, max_value=127.0)
lab_colors = st.builds(LabColor, l=lightnesses, a=opponent_axis_values, b=opponent_axis_values)
finite_coordinates = st.floats(allow_nan=False, allow_infinity=False)
non_finite_coordinates = st.sampled_from((math.nan, math.inf, -math.inf))
coarse_frontier_values = st.integers(min_value=0, max_value=COARSE_FRONTIER_LEVELS).map(float)
rate_distortion_points = st.builds(
    RateDistortionPoint,
    method=st.sampled_from(RATE_DISTORTION_METHODS),
    bits_per_token=coarse_frontier_values,
    reconstruction_error=coarse_frontier_values,
)
rate_distortion_point_lists = st.lists(rate_distortion_points, max_size=MAXIMUM_FRONTIER_SIZE)
bin_masses = st.floats(min_value=0.0, max_value=1.0, allow_subnormal=False)
palettes = st.lists(lab_colors, min_size=1, max_size=MAXIMUM_PALETTE_SIZE)
palette_weights = st.floats(
    min_value=MINIMUM_PALETTE_WEIGHT,
    max_value=MAXIMUM_PALETTE_WEIGHT,
    allow_subnormal=False,
)
weighted_palettes = st.lists(st.tuples(lab_colors, palette_weights), min_size=1, max_size=MAXIMUM_PALETTE_SIZE)
lab_color_lists = st.lists(lab_colors, min_size=1, max_size=MAXIMUM_COLOR_LIST_LENGTH)
embedding_values = st.floats(
    min_value=-EMBEDDING_MAGNITUDE,
    max_value=EMBEDDING_MAGNITUDE,
    allow_subnormal=False,
    width=32,
)


def _carries_mass(weights: npt.NDArray[np.float64]) -> bool:
    return bool(weights.sum() > 0.0)


def _normalised(weights: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return weights / weights.sum()


def histograms(num_bins: int) -> st.SearchStrategy[npt.NDArray[np.float64]]:
    return arrays(np.float64, num_bins, elements=bin_masses).filter(_carries_mass).map(_normalised)


def colored_documents(num_bins: int) -> st.SearchStrategy[ColoredDocument]:
    return histograms(num_bins).map(lambda histogram: ColoredDocument(histogram=histogram))


def colored_document_batches(num_bins: int, max_size: int) -> st.SearchStrategy[List[ColoredDocument]]:
    return st.lists(colored_documents(num_bins), min_size=1, max_size=max_size)


histogram_smoothing_epsilons = st.sampled_from([0.0, 1e-8, 1e-6])


def _codebook_of(colors: List[LabColor]) -> ColorCodebook:
    return ColorCodebook(colors=colors, num_bins=len(colors))


codebooks = palettes.map(_codebook_of)
multicolour_codebooks = st.lists(lab_colors, min_size=2, max_size=MAXIMUM_PALETTE_SIZE).map(_codebook_of)


@st.composite
def codebook_with_two_distinct_bins(draw: st.DrawFn) -> Tuple[ColorCodebook, int, int]:
    codebook = draw(multicolour_codebooks)
    source_bin = draw(st.integers(min_value=0, max_value=codebook.num_bins - 1))
    offset = draw(st.integers(min_value=1, max_value=codebook.num_bins - 1))
    return codebook, source_bin, (source_bin + offset) % codebook.num_bins


@st.composite
def color_sequences(draw: st.DrawFn) -> Tuple[int, List[int]]:
    num_bins = draw(st.integers(min_value=1, max_value=MAXIMUM_SEQUENCE_BINS))
    bins = st.integers(min_value=0, max_value=num_bins - 1)
    sequence = draw(st.lists(bins, min_size=1, max_size=MAXIMUM_SEQUENCE_LENGTH))
    return num_bins, sequence


@st.composite
def coordinate_triples_with_a_non_finite_component(draw: st.DrawFn) -> Tuple[float, float, float]:
    coordinates = [draw(finite_coordinates), draw(finite_coordinates), draw(finite_coordinates)]
    coordinates[draw(st.integers(min_value=0, max_value=2))] = draw(non_finite_coordinates)
    return coordinates[0], coordinates[1], coordinates[2]


def _well_separated(colors: List[LabColor]) -> List[LabColor]:
    kept: List[LabColor] = []
    for color in colors:
        if all(delta_e(color, other) > MINIMUM_PALETTE_SEPARATION for other in kept):
            kept.append(color)
    return kept


def _in_gamut_colors(triples: List[Tuple[int, int, int]]) -> List[LabColor]:
    return [rgb_to_lab(*triple) for triple in triples]


separated_in_gamut_palettes = (
    st.lists(srgb_triples, min_size=1, max_size=MAXIMUM_PALETTE_SIZE).map(_in_gamut_colors).map(_well_separated)
)

MAXIMUM_SCORE_LENGTH = 40
PAGE_WHITE_RGB = (255, 255, 255)

Score = Tuple[List[LabColor], List[int]]


@st.composite
def separated_in_gamut_scores(draw: st.DrawFn) -> Score:
    palette = draw(separated_in_gamut_palettes)
    bins = st.integers(min_value=0, max_value=len(palette) - 1)
    return palette, draw(st.lists(bins, min_size=1, max_size=MAXIMUM_SCORE_LENGTH))


def _ends_off_the_page_white(score: Score) -> bool:
    palette, sequence = score
    return lab_to_rgb(palette[sequence[-1]]) != PAGE_WHITE_RGB


separated_in_gamut_scores_ending_off_the_page_white = separated_in_gamut_scores().filter(_ends_off_the_page_white)

utf8_texts = st.text(alphabet=st.characters(codec="utf-8"))
line_breaks = st.sampled_from(["\r\n", "\r", "\n"])
texts_with_line_breaks = st.lists(st.one_of(utf8_texts, line_breaks)).map("".join)


PQ_MINIMUM_ROWS = 5
PQ_MAXIMUM_ROWS = 10
PQ_MAXIMUM_DIMENSIONS = 4
PQ_MAXIMUM_SUBSPACES = 6
PQ_MAXIMUM_ALIGNED_SUBSPACES = 2
PQ_MAXIMUM_SUBSPACE_DIMENSIONS = 2
PQ_MAXIMUM_CENTROIDS = 300
PQ_MAXIMUM_ALIGNED_CENTROIDS = 8

pq_row_counts = st.integers(min_value=PQ_MINIMUM_ROWS, max_value=PQ_MAXIMUM_ROWS)


def distinct_embedding_arrays(rows: int, dimensions: int) -> st.SearchStrategy[npt.NDArray[np.float32]]:
    return arrays(np.float32, (rows, dimensions), elements=embedding_values, unique=True)


@st.composite
def product_quantization_cases(draw: st.DrawFn) -> Tuple[npt.NDArray[np.float32], int, int]:
    dimensions = draw(st.integers(min_value=1, max_value=PQ_MAXIMUM_DIMENSIONS))
    num_subspaces = draw(st.integers(min_value=1, max_value=PQ_MAXIMUM_SUBSPACES))
    num_centroids = draw(st.integers(min_value=1, max_value=PQ_MAXIMUM_CENTROIDS))
    return draw(distinct_embedding_arrays(draw(pq_row_counts), dimensions)), num_subspaces, num_centroids


@st.composite
def aligned_product_quantization_cases(draw: st.DrawFn) -> Tuple[npt.NDArray[np.float32], int, int]:
    num_subspaces = draw(st.integers(min_value=1, max_value=PQ_MAXIMUM_ALIGNED_SUBSPACES))
    subspace_dimensions = draw(st.integers(min_value=1, max_value=PQ_MAXIMUM_SUBSPACE_DIMENSIONS))
    num_centroids = draw(st.integers(min_value=2, max_value=PQ_MAXIMUM_ALIGNED_CENTROIDS))
    embeddings = draw(distinct_embedding_arrays(draw(pq_row_counts), num_subspaces * subspace_dimensions))
    return embeddings, num_subspaces, num_centroids


RETRIEVAL_LABEL_COUNT = 4
MAXIMUM_RETRIEVAL_QUERIES = 6
MAXIMUM_RETRIEVED_RESULTS = 8
MAXIMUM_RECALL_DEPTH = 10
MAXIMUM_RECALL_DEPTHS = 4
MAXIMUM_RETRIEVAL_DISTANCE = 10.0

RankedResults = List[Tuple[EvaluationSample, float]]
RetrievalCase = Tuple[EvaluationSample, RankedResults]

retrieval_labels = st.integers(min_value=0, max_value=RETRIEVAL_LABEL_COUNT - 1)
retrieval_distances = st.floats(min_value=0.0, max_value=MAXIMUM_RETRIEVAL_DISTANCE, allow_subnormal=False)


def _evaluation_sample(label: int) -> EvaluationSample:
    return EvaluationSample(text=f"label {label}", label=label, split="test")


def _ranked_by_distance(labelled_distances: List[Tuple[int, float]]) -> RankedResults:
    return [
        (_evaluation_sample(label), distance)
        for label, distance in sorted(labelled_distances, key=lambda labelled: labelled[1])
    ]


ranked_results = st.lists(st.tuples(retrieval_labels, retrieval_distances), max_size=MAXIMUM_RETRIEVED_RESULTS).map(
    _ranked_by_distance
)
retrieval_cases = st.lists(
    st.tuples(retrieval_labels.map(_evaluation_sample), ranked_results),
    min_size=1,
    max_size=MAXIMUM_RETRIEVAL_QUERIES,
)
recall_depths = st.lists(
    st.integers(min_value=1, max_value=MAXIMUM_RECALL_DEPTH),
    min_size=1,
    max_size=MAXIMUM_RECALL_DEPTHS,
    unique=True,
).map(sorted)


LAB_EXTREMES = ((0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0))
MINIMUM_NEAR_COINCIDENT_OFFSET = 2e-6
MAXIMUM_NEAR_COINCIDENT_OFFSET = 8e-6
MAXIMUM_SEARCH_REFERENCES = 5

near_coincident_offsets = st.floats(min_value=MINIMUM_NEAR_COINCIDENT_OFFSET, max_value=MAXIMUM_NEAR_COINCIDENT_OFFSET)


def _moved_inwards(coordinate: float, extremes: Tuple[float, float], offset: float) -> float:
    lowest, highest = extremes
    return coordinate + offset if coordinate == lowest else coordinate - offset


@st.composite
def near_coincident_extreme_colour_pairs(draw: st.DrawFn) -> List[LabColor]:
    corner = [draw(st.sampled_from(extremes)) for extremes in LAB_EXTREMES]
    moved_axis = draw(st.integers(min_value=0, max_value=len(LAB_EXTREMES) - 1))
    neighbour = list(corner)
    neighbour[moved_axis] = _moved_inwards(corner[moved_axis], LAB_EXTREMES[moved_axis], draw(near_coincident_offsets))
    return [LabColor(*corner), LabColor(*neighbour)]


@st.composite
def palettes_with_near_coincident_extremes(draw: st.DrawFn) -> ColorCodebook:
    colors = [*draw(near_coincident_extreme_colour_pairs()), *draw(st.lists(lab_colors, max_size=MAXIMUM_PALETTE_SIZE))]
    return _codebook_of(draw(st.permutations(colors)))


@st.composite
def earth_mover_search_cases(draw: st.DrawFn) -> Tuple[ColorCodebook, ColoredDocument, List[ColoredDocument]]:
    codebook = draw(st.one_of(palettes_with_near_coincident_extremes(), codebooks))
    documents = colored_documents(codebook.num_bins)
    references = draw(st.lists(documents, min_size=1, max_size=MAXIMUM_SEARCH_REFERENCES))
    return codebook, draw(documents), references
