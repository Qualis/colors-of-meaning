import logging
import math
from typing import List, Tuple

import numpy as np
import numpy.typing as npt

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.application.use_case.compare_documents_use_case import (
    CompareDocumentsUseCase,
)
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)

Palette = List[Tuple[LabColor, float]]


class QueryByPaletteUseCase:
    def __init__(
        self,
        compare_use_case: CompareDocumentsUseCase,
        codebook: ColorCodebook,
    ) -> None:
        self.compare_use_case = compare_use_case
        self.codebook = codebook

    def execute(
        self,
        palette: Palette,
        corpus_docs: List[ColoredDocument],
        k: int = 5,
    ) -> List[Tuple[str, float]]:
        query_doc = self._palette_to_document(palette)
        matches = self.compare_use_case.find_nearest_neighbors(
            query_doc=query_doc,
            corpus_docs=corpus_docs,
            k=k,
        )
        logger.info(
            "Palette query served",
            extra={
                "correlation_id": current_correlation_id(),
                "palette_size": len(palette),
                "k": k,
                "match_count": len(matches),
            },
        )
        return matches

    def _accumulate_weights(self, palette: Palette, weight_scale: float) -> npt.NDArray[np.float64]:
        histogram = np.zeros(self.codebook.num_bins, dtype=np.float64)

        for color, weight in palette:
            bin_index = self.codebook.quantize(color)
            histogram[bin_index] += weight / weight_scale

        return histogram

    def _palette_to_document(self, palette: Palette) -> ColoredDocument:
        _require_finite_weights(palette)
        with np.errstate(over="ignore", invalid="ignore"):
            histogram = self._accumulate_weights(palette, weight_scale=1.0)
            total_overflows = not np.isfinite(histogram.sum())
        if total_overflows:
            histogram = self._accumulate_weights(palette, weight_scale=_largest_weight_magnitude(palette))

        total = histogram.sum()
        if total > 0:
            histogram = histogram / total
        else:
            histogram = np.ones(self.codebook.num_bins, dtype=np.float64) / self.codebook.num_bins

        return ColoredDocument(
            histogram=histogram,
            document_id="palette_query",
        )


def _require_finite_weights(palette: Palette) -> None:
    for position, (_, weight) in enumerate(palette):
        if not math.isfinite(weight):
            raise ValueError(f"palette weight {position} must be finite, got {weight}")


def _largest_weight_magnitude(palette: Palette) -> float:
    return max(abs(weight) for _, weight in palette)
