import logging
from typing import Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
import ot  # type: ignore

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
ColourIndices = npt.NDArray[np.intp]
Histogram = FloatArray
TransportCost = Callable[[FloatArray, FloatArray, FloatArray], float]


def _used_colours_and_mass(histogram: Histogram) -> Tuple[ColourIndices, FloatArray]:
    used_colours = np.flatnonzero(histogram)
    used_mass = histogram[used_colours].astype(np.float64)
    return used_colours, used_mass / used_mass.sum()


class WassersteinDistanceCalculator(DistanceCalculator):
    def __init__(self, codebook: ColorCodebook, sinkhorn_reg: Optional[float] = None) -> None:
        self._codebook_size = codebook.num_bins
        self._sinkhorn_reg = sinkhorn_reg
        self._uses_entropic_regularisation = sinkhorn_reg is not None and sinkhorn_reg > 0
        self._palette_coordinates: FloatArray = np.array(
            [[color.l, color.a, color.b] for color in codebook.colors], dtype=np.float64
        )
        self._transport_cost: TransportCost = (
            self._entropic_earth_mover_distance
            if self._uses_entropic_regularisation
            else self._exact_earth_mover_distance
        )
        self._log_construction()

    def compute_distance(self, doc1: ColoredDocument, doc2: ColoredDocument) -> float:
        self._reject_documents_from_other_codebook(doc1, doc2)
        source_colours, source_mass = _used_colours_and_mass(doc1.histogram)
        target_colours, target_mass = _used_colours_and_mass(doc2.histogram)
        ground_cost = self._ground_cost_between(source_colours, target_colours)
        return self._transport_cost(source_mass, target_mass, ground_cost)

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

    def _exact_earth_mover_distance(
        self, source_mass: FloatArray, target_mass: FloatArray, ground_cost: FloatArray
    ) -> float:
        return float(ot.emd2(source_mass, target_mass, ground_cost))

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
