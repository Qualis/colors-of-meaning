from typing import List

import pytest
from assertpy import assert_that

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.interpretability_report import LIGHTNESS_AXIS, SENTIMENT_SIGNAL
from colors_of_meaning.domain.model.lab_color import LabColor


def _colours(count: int = 3) -> List[LabColor]:
    return [LabColor(40.0 + index, 1.0, 2.0) for index in range(count)]


def _request(**overrides: object) -> AssociationRequest:
    fields = {
        "axis": LIGHTNESS_AXIS,
        "signal": SENTIMENT_SIGNAL,
        "dataset": "IMDB",
        "colours": _colours(),
        "signal_values": [0.0, 1.0, 1.0],
        "untrained_colours": [_colours(), _colours()],
        "label_free_colours": [_colours()],
        "full_embedding_prediction": [0.1, 0.8, 0.7],
    }
    fields.update(overrides)
    return AssociationRequest(**fields)  # type: ignore[arg-type]


class TestAssociationRequest:
    def test_should_count_documents_when_lengths_match(self) -> None:
        assert_that(_request().document_count).is_equal_to(3)

    def test_should_reject_a_request_when_it_has_no_documents(self) -> None:
        with pytest.raises(ValueError, match="document"):
            _request(
                colours=[],
                signal_values=[],
                untrained_colours=[[]],
                label_free_colours=[[]],
                full_embedding_prediction=[],
            )

    def test_should_reject_a_request_when_the_signal_values_differ_in_length(self) -> None:
        with pytest.raises(ValueError, match="length"):
            _request(signal_values=[0.0, 1.0])

    def test_should_reject_a_request_when_the_full_embedding_prediction_differs_in_length(self) -> None:
        with pytest.raises(ValueError, match="length"):
            _request(full_embedding_prediction=[0.5])

    def test_should_reject_a_request_when_an_untrained_colour_set_differs_in_length(self) -> None:
        with pytest.raises(ValueError, match="length"):
            _request(untrained_colours=[_colours(), _colours(2)])

    def test_should_reject_a_request_when_a_label_free_colour_set_differs_in_length(self) -> None:
        with pytest.raises(ValueError, match="length"):
            _request(label_free_colours=[_colours(4)])

    def test_should_reject_a_request_when_it_has_no_untrained_networks(self) -> None:
        with pytest.raises(ValueError, match="untrained"):
            _request(untrained_colours=[])

    def test_should_reject_a_request_when_it_has_no_label_free_projections(self) -> None:
        with pytest.raises(ValueError, match="label-free"):
            _request(label_free_colours=[])
