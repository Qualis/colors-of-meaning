from abc import ABC, abstractmethod
from typing import Sequence

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.interpretability_report import AxisAssociation, AxisSpread
from colors_of_meaning.domain.model.lab_color import LabColor


class AxisAssociationEstimator(ABC):
    @abstractmethod
    def score(self, axis: str, colours: Sequence[LabColor], signal_values: Sequence[float]) -> float:
        raise NotImplementedError

    @abstractmethod
    def estimate(self, request: AssociationRequest) -> AxisAssociation:
        raise NotImplementedError

    @abstractmethod
    def spread(self, axis: str, dataset: str, colours: Sequence[LabColor]) -> AxisSpread:
        raise NotImplementedError

    @abstractmethod
    def occupied_hue_bins(self, colours: Sequence[LabColor]) -> int:
        raise NotImplementedError

    @abstractmethod
    def hue_bin_count(self) -> int:
        raise NotImplementedError
