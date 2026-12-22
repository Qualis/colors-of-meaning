from dataclasses import dataclass
from typing import Sequence, Set

from colors_of_meaning.domain.model.lab_color import LabColor


@dataclass(frozen=True)
class AssociationRequest:
    axis: str
    signal: str
    dataset: str
    colours: Sequence[LabColor]
    signal_values: Sequence[float]
    untrained_colours: Sequence[Sequence[LabColor]]
    label_free_colours: Sequence[Sequence[LabColor]]
    full_embedding_prediction: Sequence[float]

    def __post_init__(self) -> None:
        if not self.colours:
            raise ValueError("An association needs at least one document")
        if not self.untrained_colours:
            raise ValueError("An association needs at least one untrained network")
        if not self.label_free_colours:
            raise ValueError("An association needs at least one label-free projection")
        if self._lengths() != {self.document_count}:
            raise ValueError(f"Every input must have length {self.document_count}, got {sorted(self._lengths())}")

    @property
    def document_count(self) -> int:
        return len(self.colours)

    def _lengths(self) -> Set[int]:
        colour_sets = [*self.untrained_colours, *self.label_free_colours]
        return {len(self.signal_values), len(self.full_embedding_prediction), *(len(c) for c in colour_sets)}
