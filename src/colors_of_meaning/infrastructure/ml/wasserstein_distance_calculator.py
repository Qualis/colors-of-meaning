import bisect
import logging
from typing import Callable, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import ot  # type: ignore

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import (
    DistanceCalculator,
    NearestReferenceSearch,
    RankedReferences,
    nearest_by_distance_then_index,
)
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
ColourIndices = npt.NDArray[np.intp]
Histogram = FloatArray
TransportCost = Callable[[FloatArray, FloatArray, FloatArray], float]
Support = Tuple[ColourIndices, FloatArray]

BOUND_TOLERANCE = 1e-4
SINKHORN_SHORTLIST_SIZE = 100
LAB_AXES = 3


def _used_colours_and_mass(histogram: Histogram) -> Tuple[ColourIndices, FloatArray]:
    used_colours = np.flatnonzero(histogram)
    used_mass = histogram[used_colours].astype(np.float64)
    return used_colours, used_mass / used_mass.sum()


def exact_earth_mover_distance(source_mass: FloatArray, target_mass: FloatArray, ground_cost: FloatArray) -> float:
    return float(ot.emd2(source_mass, target_mass, ground_cost))


class WassersteinDistanceCalculator(DistanceCalculator):
    def __init__(self, codebook: ColorCodebook, sinkhorn_reg: Optional[float] = None) -> None:
        self._codebook_size = codebook.num_bins
        self._sinkhorn_reg = sinkhorn_reg
        self._uses_entropic_regularisation = sinkhorn_reg is not None and sinkhorn_reg > 0
        self._palette_coordinates: FloatArray = np.array(
            [[color.l, color.a, color.b] for color in codebook.colors], dtype=np.float64
        )
        self._transport_cost: TransportCost = (
            self._entropic_earth_mover_distance if self._uses_entropic_regularisation else exact_earth_mover_distance
        )
        self._log_construction()

    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        self._reject_documents_from_other_codebook(doc1, doc2)
        return self.distance_between_supports(
            _used_colours_and_mass(doc1.histogram), _used_colours_and_mass(doc2.histogram)
        )

    def distance_between_supports(
        self, source: Support, target: Support, transport: Optional[TransportCost] = None
    ) -> float:
        ground_cost = self._ground_cost_between(source[0], target[0])
        transport_cost = self._transport_cost if transport is None else transport
        return transport_cost(source[1], target[1], ground_cost)

    def support_of(self, document: ColoredDocument) -> Support:
        self._reject_documents_from_other_codebook(document, document)
        return _used_colours_and_mass(document.histogram)

    def palette_coordinates(self) -> FloatArray:
        return self._palette_coordinates

    def ground_cost_to_every_colour(self, source_colours: ColourIndices) -> FloatArray:
        return self._ground_cost_between(source_colours, np.arange(self._codebook_size))

    def index_references(self, references: List[ColoredDocument]) -> NearestReferenceSearch:
        if not references:
            return super().index_references(references)
        if self._uses_entropic_regularisation:
            return SinkhornShortlistSearch(self, references)
        return LowerBoundedEarthMoverSearch(self, references)

    def metric_name(self) -> str:
        return "sinkhorn" if self._uses_entropic_regularisation else "wasserstein"

    def _reject_documents_from_other_codebook(self, doc1: ColoredDocument, doc2: ColoredDocument) -> None:
        if doc1.num_bins != self._codebook_size or doc2.num_bins != self._codebook_size:
            raise ValueError("Documents must share the calculator's codebook size")

    def _ground_cost_between(self, source_colours: ColourIndices, target_colours: ColourIndices) -> FloatArray:
        ground_cost = np.asarray(
            ot.dist(
                self._palette_coordinates[source_colours],
                self._palette_coordinates[target_colours],
                metric="euclidean",
            ),
            dtype=np.float64,
        )
        ground_cost[source_colours[:, None] == target_colours[None, :]] = 0.0
        return ground_cost

    def _entropic_earth_mover_distance(
        self, source_mass: FloatArray, target_mass: FloatArray, ground_cost: FloatArray
    ) -> float:
        regularised_distance = ot.sinkhorn2(
            source_mass, target_mass, ground_cost, self._sinkhorn_reg, method="sinkhorn_log"
        )
        return float(regularised_distance)

    def _log_construction(self) -> None:
        strategy = "sinkhorn" if self._uses_entropic_regularisation else "exact"
        logger.info(
            "Initialised perceptual Wasserstein distance calculator",
            extra={
                "correlation_id": current_correlation_id(),
                "codebook_size": self._codebook_size,
                "palette_coordinates_shape": self._palette_coordinates.shape,
                "transport_strategy": strategy,
            },
        )


class _RaggedSupports:
    def __init__(self, supports: List[Support]) -> None:
        sizes = np.array([len(colours) for colours, _ in supports], dtype=np.intp)
        self.size = len(supports)
        self.starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.intp)
        self.owners = np.repeat(np.arange(self.size, dtype=np.intp), sizes)
        self.colours = np.concatenate([colours for colours, _ in supports]).astype(np.intp)
        self.mass = np.concatenate([mass for _, mass in supports])


class _AxisMarginals:
    def __init__(self, coordinates: FloatArray, references: _RaggedSupports) -> None:
        self.levels = np.unique(coordinates)
        self.level_of_colour = np.searchsorted(self.levels, coordinates).astype(np.int64)
        self.level_count = np.int64(len(self.levels))
        reference_levels = self.level_of_colour[references.colours]
        order = np.lexsort((reference_levels, references.owners))
        self.reference_keys = references.owners[order].astype(np.int64) * self.level_count + reference_levels[order]
        self.reference_signed_mass = -references.mass[order]
        self.reference_count = references.size

    def one_dimensional_distances(self, query_support: Support) -> FloatArray:
        query_colours, query_mass = query_support
        query_levels = self.level_of_colour[query_colours]
        order = np.argsort(query_levels, kind="stable")
        owners = np.arange(self.reference_count, dtype=np.int64)[:, None]
        query_keys = (owners * self.level_count + query_levels[order][None, :]).ravel()
        keys = np.concatenate((self.reference_keys, query_keys))
        signed_mass = np.concatenate((self.reference_signed_mass, np.tile(query_mass[order], self.reference_count)))
        merged = np.argsort(keys, kind="stable")
        return self._integrated_cdf_gaps(keys[merged], signed_mass[merged])

    def _integrated_cdf_gaps(self, keys: npt.NDArray[np.int64], signed_mass: FloatArray) -> FloatArray:
        owners = keys // self.level_count
        coordinates = self.levels[keys % self.level_count]
        cumulative = np.cumsum(signed_mass)
        first_of_owner = np.flatnonzero(np.diff(owners, prepend=-1))
        carried = np.concatenate(([0.0], cumulative[first_of_owner[1:] - 1]))
        within_owner = cumulative - np.repeat(carried, np.diff(np.append(first_of_owner, len(keys))))
        same_owner_next = owners[1:] == owners[:-1]
        gaps = np.where(same_owner_next, coordinates[1:] - coordinates[:-1], 0.0)
        contributions = np.abs(within_owner[:-1]) * gaps
        return np.asarray(
            np.bincount(owners[:-1], weights=contributions, minlength=self.reference_count), dtype=np.float64
        )


class LowerBoundedEarthMoverSearch(NearestReferenceSearch):
    def __init__(self, calculator: WassersteinDistanceCalculator, references: List[ColoredDocument]) -> None:
        self.calculator = calculator
        self.supports = [calculator.support_of(reference) for reference in references]
        self.ragged = _RaggedSupports(self.supports)
        palette = calculator.palette_coordinates()
        self.axes = [_AxisMarginals(palette[:, axis], self.ragged) for axis in range(LAB_AXES)]

    def nearest(self, query: ColoredDocument, k: int) -> RankedReferences:
        if k <= 0:
            return []
        query_support = self.calculator.support_of(query)
        bounds = self.lower_bounds(query_support)
        closest: List[Tuple[float, int]] = []
        for reference in np.argsort(bounds, kind="stable"):
            if _holds_k_closer_than(closest, k, float(bounds[reference])):
                break
            distance = self.calculator.distance_between_supports(
                query_support, self.supports[reference], exact_earth_mover_distance
            )
            bisect.insort(closest, (distance, int(reference)))
            del closest[k:]
        return [(reference, distance) for distance, reference in closest]

    def lower_bounds(self, query_support: Support) -> FloatArray:
        return np.maximum(self._axis_marginal_bounds(query_support), self._relaxed_bounds(query_support))

    def _axis_marginal_bounds(self, query_support: Support) -> FloatArray:
        squared = sum(axis.one_dimensional_distances(query_support) ** 2 for axis in self.axes)
        return np.sqrt(np.asarray(squared, dtype=np.float64))

    def _relaxed_bounds(self, query_support: Support) -> FloatArray:
        query_colours, query_mass = query_support
        cost_to_palette = self.calculator.ground_cost_to_every_colour(query_colours)
        nearest_query_colour_cost = cost_to_palette.min(axis=0)[self.ragged.colours]
        reference_side = np.add.reduceat(self.ragged.mass * nearest_query_colour_cost, self.ragged.starts)
        cheapest_reference_colour = np.stack(
            [np.minimum.reduceat(costs[self.ragged.colours], self.ragged.starts) for costs in cost_to_palette]
        )
        query_side = query_mass @ cheapest_reference_colour
        return np.asarray(np.maximum(reference_side, query_side), dtype=np.float64)


def _holds_k_closer_than(closest: List[Tuple[float, int]], k: int, bound: float) -> bool:
    return len(closest) >= k and bound > closest[k - 1][0] + BOUND_TOLERANCE


class SinkhornShortlistSearch(NearestReferenceSearch):
    def __init__(self, calculator: WassersteinDistanceCalculator, references: List[ColoredDocument]) -> None:
        self.calculator = calculator
        self.exact_search = LowerBoundedEarthMoverSearch(calculator, references)

    def nearest(self, query: ColoredDocument, k: int) -> RankedReferences:
        if k <= 0:
            return []
        shortlist = self.exact_search.nearest(query, max(k, SINKHORN_SHORTLIST_SIZE))
        query_support = self.calculator.support_of(query)
        indices = np.array([index for index, _ in shortlist], dtype=np.int64)
        distances = np.array(
            [
                self.calculator.distance_between_supports(query_support, self.exact_search.supports[index])
                for index in indices
            ],
            dtype=np.float64,
        )
        return nearest_by_distance_then_index(distances, k, indices)
