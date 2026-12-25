import math
from typing import List, Tuple

import numpy as np
import pytest
from assertpy import assert_that
from hypothesis import example, given

from colors_of_meaning.domain.model.lab_color import LabColor
from tests.colors_of_meaning.property_strategies import (
    coordinate_triples_with_a_non_finite_component,
    finite_coordinates,
)

LAB_LOWER_BOUNDS = (0.0, -128.0, -128.0)
LAB_UPPER_BOUNDS = (100.0, 127.0, 127.0)
AXIS_NAMES = ("L", "a", "b")
NON_FINITE_VALUES = (math.nan, math.inf, -math.inf)
IN_RANGE_COORDINATES = (50.0, 0.0, 0.0)

JUST_OUTSIDE_THE_RANGE = [
    pytest.param((-0.001, 0.0, 0.0), "L must be in", id="L-below-0"),
    pytest.param((100.001, 0.0, 0.0), "L must be in", id="L-above-100"),
    pytest.param((50.0, -128.001, 0.0), "a must be in", id="a-below-minus-128"),
    pytest.param((50.0, 127.001, 0.0), "a must be in", id="a-above-127"),
    pytest.param((50.0, 0.0, -128.001), "b must be in", id="b-below-minus-128"),
    pytest.param((50.0, 0.0, 127.001), "b must be in", id="b-above-127"),
]


def _with_coordinate(axis: int, value: float) -> Tuple[float, float, float]:
    coordinates: List[float] = list(IN_RANGE_COORDINATES)
    coordinates[axis] = value
    return coordinates[0], coordinates[1], coordinates[2]


NON_FINITE_CASES = [
    pytest.param(_with_coordinate(axis, value), f"{name} must be finite", id=f"{name}-{value}")
    for axis, name in enumerate(AXIS_NAMES)
    for value in NON_FINITE_VALUES
]


def _clipped_to_the_lab_ranges(coordinates: Tuple[float, float, float]) -> Tuple[float, ...]:
    return tuple(np.clip(coordinates, LAB_LOWER_BOUNDS, LAB_UPPER_BOUNDS).tolist())


class TestLabColor:
    def test_should_keep_each_coordinate_when_created_with_valid_values(self) -> None:
        color = LabColor(l=50.0, a=10.0, b=-20.0)

        assert_that((color.l, color.a, color.b)).is_equal_to((50.0, 10.0, -20.0))

    def test_should_raise_error_when_l_is_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="L must be in"):
            LabColor(l=150.0, a=0.0, b=0.0)

    def test_should_raise_error_when_a_is_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="a must be in"):
            LabColor(l=50.0, a=200.0, b=0.0)

    def test_should_raise_error_when_b_is_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="b must be in"):
            LabColor(l=50.0, a=0.0, b=-200.0)

    @pytest.mark.parametrize("coordinates, message", JUST_OUTSIDE_THE_RANGE)
    def test_should_reject_the_colour_when_a_coordinate_is_just_outside_its_range(
        self, coordinates: Tuple[float, float, float], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            LabColor(*coordinates)

    @pytest.mark.parametrize("corner", [LAB_LOWER_BOUNDS, LAB_UPPER_BOUNDS], ids=["lower-corner", "upper-corner"])
    def test_should_accept_the_colour_when_every_coordinate_is_at_a_bound(
        self, corner: Tuple[float, float, float]
    ) -> None:
        assert_that(LabColor(*corner).to_tuple()).is_equal_to(corner)

    def test_should_convert_to_tuple(self) -> None:
        color = LabColor(l=50.0, a=10.0, b=-20.0)

        result = color.to_tuple()

        assert result == (50.0, 10.0, -20.0)

    def test_should_assign_each_tuple_entry_to_its_axis_when_created_from_a_tuple(self) -> None:
        result = LabColor.from_tuple((50.0, 10.0, -20.0))

        assert_that((result.l, result.a, result.b)).is_equal_to((50.0, 10.0, -20.0))

    def test_should_build_clamped_color_from_out_of_range_values_without_raising(self) -> None:
        color = LabColor.from_unclamped(150.0, 200.0, -200.0)

        assert color.to_tuple() == (100.0, 127.0, -128.0)

    @pytest.mark.parametrize("coordinates, message", NON_FINITE_CASES)
    def test_should_reject_the_unclamped_coordinates_when_one_is_not_finite(
        self, coordinates: Tuple[float, float, float], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            LabColor.from_unclamped(*coordinates)

    def test_should_name_the_first_non_finite_axis_when_several_unclamped_coordinates_are_not_finite(self) -> None:
        with pytest.raises(ValueError, match="^L must be finite, got inf$"):
            LabColor.from_unclamped(math.inf, math.nan, 0.0)


class TestLabColorFromUnclampedProperties:
    @given(finite_coordinates, finite_coordinates, finite_coordinates)
    @example(-0.0, -128.0, 127.0)
    @example(-0.0, -0.0, -0.0)
    @example(1e308, -1e308, 0.0)
    def test_should_clip_each_coordinate_to_its_range_when_every_coordinate_is_finite(
        self, lightness: float, a_axis: float, b_axis: float
    ) -> None:
        expected = _clipped_to_the_lab_ranges((lightness, a_axis, b_axis))

        assert LabColor.from_unclamped(lightness, a_axis, b_axis).to_tuple() == expected

    @given(coordinate_triples_with_a_non_finite_component())
    @example((math.nan, 0.0, 0.0))
    @example((0.0, math.inf, 0.0))
    @example((0.0, 0.0, -math.inf))
    def test_should_reject_the_coordinates_when_any_unclamped_coordinate_is_not_finite(
        self, coordinates: Tuple[float, float, float]
    ) -> None:
        with pytest.raises(ValueError, match="must be finite"):
            LabColor.from_unclamped(*coordinates)
