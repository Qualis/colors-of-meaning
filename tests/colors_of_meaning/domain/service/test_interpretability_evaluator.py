from typing import Sequence

import pytest

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.interpretability_report import (
    LIGHTNESS_AXIS,
    AxisAssociation,
    AxisSpread,
    ConfidenceInterval,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.interpretability_evaluator import AxisAssociationEstimator


class _StubEstimator(AxisAssociationEstimator):
    def score(self, axis: str, colours: Sequence[LabColor], signal_values: Sequence[float]) -> float:
        return 0.5

    def estimate(self, request: AssociationRequest) -> AxisAssociation:
        interval = ConfidenceInterval(0.4, 0.6)
        return AxisAssociation(
            axis=request.axis,
            signal=request.signal,
            dataset=request.dataset,
            statistic="stub",
            score=0.5,
            interval=interval,
            untrained_upper=0.1,
            label_free_reference=0.2,
            reference_difference_interval=interval,
            full_embedding_reference=0.7,
        )

    def spread(self, axis: str, dataset: str, colours: Sequence[LabColor]) -> AxisSpread:
        return AxisSpread(axis, dataset, 1.0, 0.0, 2.0)

    def occupied_hue_bins(self, colours: Sequence[LabColor]) -> int:
        return 1

    def hue_bin_count(self) -> int:
        return 16


class TestAxisAssociationEstimator:
    def test_should_refuse_instantiation_when_the_estimator_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            AxisAssociationEstimator()  # type: ignore[abstract]

    def test_should_score_an_axis_when_an_estimator_is_concrete(self) -> None:
        assert _StubEstimator().score(LIGHTNESS_AXIS, [LabColor(50, 0, 0)], [1.0]) == 0.5

    def test_should_report_the_hue_bin_count_when_an_estimator_is_concrete(self) -> None:
        assert _StubEstimator().hue_bin_count() == 16
