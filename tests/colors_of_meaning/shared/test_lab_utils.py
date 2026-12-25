import math
from typing import Tuple

import numpy as np
import pytest
from hypothesis import example, given

from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.shared.lab_utils import (
    _gamma_compress,
    _gamma_expand,
    _lab_f,
    _lab_f_inv,
    delta_e,
    lab_to_rgb,
    rgb_to_lab,
)
from tests.colors_of_meaning.property_strategies import eight_bit_channels, lab_colors, srgb_triples

REFERENCE_TOLERANCE = 1e-3
DELTA_E_REFERENCE_TOLERANCE = 1e-12
HALF_RGB_STEP_ROUND_TRIP_BOUND = 0.58
NEUTRAL_CHROMA_TOLERANCE = 1e-4
EUCLIDEAN_RELATIVE_TOLERANCE = 1e-15
SQUARE_UNDERFLOW_TOLERANCE = 1e-150
SHRUNK_SUBNORMAL_OFFSET = 2.225073858507e-311
TRIANGLE_TOLERANCE = 1e-9
SRGB_SEGMENT_RELATIVE_TOLERANCE = 1e-12
CIE_DELTA = 6.0 / 29.0
CIE_KNOT = CIE_DELTA**3

D65_SRGB_TO_LAB_REFERENCES = [
    pytest.param((255, 0, 0), (53.2408, 80.0925, 67.2032), id="red"),
    pytest.param((0, 255, 0), (87.7347, -86.1827, 83.1793), id="green"),
    pytest.param((0, 0, 255), (32.2970, 79.1875, -107.8602), id="blue"),
    pytest.param((255, 255, 255), (100.0, 0.0, 0.0), id="white"),
    pytest.param((0, 0, 0), (0.0, 0.0, 0.0), id="black"),
    pytest.param((128, 128, 128), (53.5850, 0.0, 0.0), id="grey-128-mid-tone-gamma"),
    pytest.param((200, 100, 50), (53.6295, 36.3058, 45.3795), id="chromatic-mid-tone-gamma"),
    pytest.param((100, 100, 100), (42.3746, 0.0, 0.0), id="grey-100-companding-threshold"),
    pytest.param((40, 40, 40), (16.1144, 0.0, 0.0), id="grey-40-lab-f-threshold"),
]

D65_LAB_TO_SRGB_REFERENCES = [
    pytest.param((53.5850, 0.0, 0.0), (128, 128, 128), id="grey-128"),
    pytest.param((53.2408, 80.0925, 67.2032), (255, 0, 0), id="red"),
    pytest.param((5.0, 0.0, 0.0), (17, 17, 17), id="dark-grey-lab-f-inverse-slope"),
    pytest.param((50.0, 0.0, 0.0), (119, 119, 119), id="mid-grey"),
    pytest.param((100.0, 0.0, 0.0), (255, 255, 255), id="white"),
    pytest.param((0.0, 0.0, 0.0), (0, 0, 0), id="black"),
]

OUT_OF_GAMUT_AXIS_BOUNDS = [
    pytest.param((448, 0, 255), "a", 127.0, id="a-above-range"),
    pytest.param((0, 510, 192), "a", -128.0, id="a-below-range"),
    pytest.param((510, 383, 0), "b", 127.0, id="b-above-range"),
    pytest.param((0, 0, 383), "b", -128.0, id="b-below-range"),
]


def _chroma(color: LabColor) -> float:
    return math.hypot(color.a, color.b)


def _largest_component_difference(first: LabColor, second: LabColor) -> float:
    return float(np.max(np.abs(np.subtract(first.to_tuple(), second.to_tuple()))))


class TestRgbToLab:
    @pytest.mark.parametrize("rgb, expected_lab", D65_SRGB_TO_LAB_REFERENCES)
    def test_should_match_the_d65_srgb_reference_when_an_8_bit_colour_is_converted_to_lab(
        self, rgb: Tuple[int, int, int], expected_lab: Tuple[float, float, float]
    ) -> None:
        assert rgb_to_lab(*rgb).to_tuple() == pytest.approx(expected_lab, abs=REFERENCE_TOLERANCE)

    @pytest.mark.parametrize("rgb, axis, bound", OUT_OF_GAMUT_AXIS_BOUNDS)
    def test_should_clamp_the_axis_to_the_lab_range_when_the_channel_values_lie_beyond_the_8_bit_gamut(
        self, rgb: Tuple[int, int, int], axis: str, bound: float
    ) -> None:
        assert getattr(rgb_to_lab(*rgb), axis) == bound


class TestLabToRgb:
    @pytest.mark.parametrize("lab, expected_rgb", D65_LAB_TO_SRGB_REFERENCES)
    def test_should_match_the_d65_srgb_reference_when_a_lab_colour_is_converted_to_8_bit_rgb(
        self, lab: Tuple[float, float, float], expected_rgb: Tuple[int, int, int]
    ) -> None:
        assert lab_to_rgb(LabColor(*lab)) == expected_rgb

    def test_should_stay_within_half_an_rgb_step_when_a_lab_colour_round_trips_through_8_bit_srgb(self) -> None:
        original = LabColor(l=50.0, a=20.0, b=-30.0)

        converted = rgb_to_lab(*lab_to_rgb(original))

        assert _largest_component_difference(original, converted) < HALF_RGB_STEP_ROUND_TRIP_BOUND


class TestDeltaE:
    def test_should_measure_13_when_the_colours_differ_by_a_3_4_12_step(self) -> None:
        result = delta_e(LabColor(l=50.0, a=0.0, b=0.0), LabColor(l=53.0, a=4.0, b=12.0))

        assert result == pytest.approx(13.0, abs=DELTA_E_REFERENCE_TOLERANCE)

    def test_should_measure_the_cie76_distance_when_the_colours_differ_on_every_axis(self) -> None:
        result = delta_e(LabColor(l=50.0, a=0.0, b=0.0), LabColor(l=60.0, a=10.0, b=-20.0))

        assert result == pytest.approx(24.49489742783178, abs=DELTA_E_REFERENCE_TOLERANCE)

    def test_should_return_zero_for_identical_colors(self) -> None:
        lab1 = LabColor(l=50.0, a=0.0, b=0.0)
        lab2 = LabColor(l=50.0, a=0.0, b=0.0)

        result = delta_e(lab1, lab2)

        assert result == 0.0


class TestGammaFunctions:
    def test_should_gamma_expand_small_value(self) -> None:
        result = _gamma_expand(0.03)

        assert result < 0.03

    def test_should_gamma_expand_large_value(self) -> None:
        result = _gamma_expand(0.5)

        assert result > 0

    def test_should_divide_by_12_92_when_the_encoded_value_sits_on_the_0_04045_threshold(self) -> None:
        assert _gamma_expand(0.04045) == pytest.approx(0.04045 / 12.92, rel=SRGB_SEGMENT_RELATIVE_TOLERANCE)

    def test_should_gamma_compress_small_value(self) -> None:
        result = _gamma_compress(0.001)

        assert result > 0.001

    def test_should_gamma_compress_large_value(self) -> None:
        result = _gamma_compress(0.5)

        assert result > 0

    def test_should_multiply_by_12_92_when_the_linear_value_sits_on_the_0_0031308_threshold(self) -> None:
        assert _gamma_compress(0.0031308) == pytest.approx(12.92 * 0.0031308, rel=SRGB_SEGMENT_RELATIVE_TOLERANCE)


class TestLabFFunctions:
    def test_should_compute_lab_f_for_large_value(self) -> None:
        result = _lab_f(0.5)

        assert result > 0

    def test_should_compute_lab_f_for_small_value(self) -> None:
        result = _lab_f(0.001)

        assert result > 0

    def test_should_meet_the_cube_root_segment_exactly_when_t_sits_on_the_cie_knot(self) -> None:
        assert _lab_f(CIE_KNOT) == CIE_DELTA

    def test_should_compute_lab_f_inv_for_large_value(self) -> None:
        result = _lab_f_inv(0.5)

        assert result > 0

    def test_should_compute_lab_f_inv_for_small_value(self) -> None:
        result = _lab_f_inv(0.1)

        assert result < 0

    def test_should_round_trip_lab_f_functions(self) -> None:
        original = 0.3
        result = _lab_f_inv(_lab_f(original))

        assert abs(result - original) < 0.01


class TestLabConversionProperties:
    @given(srgb_triples)
    @example((0, 0, 0))
    @example((255, 255, 255))
    @example((255, 0, 0))
    @example((0, 255, 0))
    @example((0, 0, 255))
    def test_should_recover_the_8_bit_colour_when_it_round_trips_through_lab(self, rgb: Tuple[int, int, int]) -> None:
        assert lab_to_rgb(rgb_to_lab(*rgb)) == rgb

    @given(eight_bit_channels)
    @example(0)
    @example(128)
    @example(255)
    def test_should_carry_no_chroma_when_the_srgb_colour_is_a_neutral_grey(self, level: int) -> None:
        assert _chroma(rgb_to_lab(level, level, level)) < NEUTRAL_CHROMA_TOLERANCE

    @given(eight_bit_channels, eight_bit_channels)
    @example(0, 1)
    @example(10, 11)
    @example(254, 255)
    def test_should_order_lightness_like_the_grey_levels_when_two_neutral_greys_are_compared(
        self, first: int, second: int
    ) -> None:
        darker_first = rgb_to_lab(first, first, first).l < rgb_to_lab(second, second, second).l

        assert darker_first == (first < second)


class TestDeltaEProperties:
    @given(lab_colors, lab_colors)
    @example(LabColor(l=0.0, a=0.0, b=0.0), LabColor(l=0.0, a=0.0, b=SHRUNK_SUBNORMAL_OFFSET))
    def test_should_equal_the_euclidean_distance_when_lab_coordinates_are_compared(
        self, first: LabColor, second: LabColor
    ) -> None:
        assert delta_e(first, second) == pytest.approx(
            math.dist(first.to_tuple(), second.to_tuple()),
            rel=EUCLIDEAN_RELATIVE_TOLERANCE,
            abs=SQUARE_UNDERFLOW_TOLERANCE,
        )

    @given(lab_colors, lab_colors)
    def test_should_measure_the_same_distance_when_the_colours_are_swapped(
        self, first: LabColor, second: LabColor
    ) -> None:
        assert delta_e(first, second) == delta_e(second, first)

    @given(lab_colors)
    def test_should_measure_zero_when_a_colour_is_compared_with_itself(self, color: LabColor) -> None:
        assert delta_e(color, color) == 0.0

    @given(lab_colors, lab_colors, lab_colors)
    def test_should_not_exceed_the_two_leg_distance_when_a_third_colour_is_visited(
        self, start: LabColor, waypoint: LabColor, end: LabColor
    ) -> None:
        assert delta_e(start, end) <= delta_e(start, waypoint) + delta_e(waypoint, end) + TRIANGLE_TOLERANCE
