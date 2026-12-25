from typing import List

import pytest
from assertpy import assert_that
from hypothesis import example, given

from colors_of_meaning.domain.model.rate_distortion_point import (
    RateDistortionFrontier,
    RateDistortionPoint,
)
from tests.colors_of_meaning.property_strategies import rate_distortion_point_lists


def _is_no_worse_and_somewhere_better(candidate: RateDistortionPoint, other: RateDistortionPoint) -> bool:
    candidate_costs = (candidate.bits_per_token, candidate.reconstruction_error)
    other_costs = (other.bits_per_token, other.reconstruction_error)
    no_worse = all(mine <= theirs for mine, theirs in zip(candidate_costs, other_costs, strict=True))
    return candidate.method == other.method and no_worse and candidate_costs != other_costs


def _dominated_by_any(point: RateDistortionPoint, points: List[RateDistortionPoint]) -> bool:
    return any(_is_no_worse_and_somewhere_better(other, point) for other in points)


def _undominated(points: List[RateDistortionPoint]) -> List[RateDistortionPoint]:
    return [point for point in points if not _dominated_by_any(point, points)]


class TestRateDistortionPoint:
    def test_should_carry_method_when_constructed(self) -> None:
        point = RateDistortionPoint("color_vq", 12.0, 3.5)

        assert_that(point.method).is_equal_to("color_vq")

    def test_should_carry_bits_per_token_when_constructed(self) -> None:
        point = RateDistortionPoint("color_vq", 12.0, 3.5)

        assert_that(point.bits_per_token).is_equal_to(12.0)

    def test_should_carry_reconstruction_error_when_constructed(self) -> None:
        point = RateDistortionPoint("color_vq", 12.0, 3.5)

        assert_that(point.reconstruction_error).is_equal_to(3.5)

    def test_should_default_accuracy_to_none_when_not_provided(self) -> None:
        point = RateDistortionPoint("gzip", 50.0, 0.0)

        assert_that(point.accuracy).is_none()

    def test_should_carry_accuracy_when_provided(self) -> None:
        point = RateDistortionPoint("color_vq", 12.0, 3.5, 0.81)

        assert_that(point.accuracy).is_equal_to(0.81)

    def test_should_reject_negative_bits_per_token(self) -> None:
        with pytest.raises(ValueError, match="bits_per_token"):
            RateDistortionPoint("color_vq", -1.0, 3.5)

    def test_should_reject_negative_reconstruction_error(self) -> None:
        with pytest.raises(ValueError, match="reconstruction_error"):
            RateDistortionPoint("color_vq", 12.0, -0.1)

    def test_should_reject_accuracy_above_one(self) -> None:
        with pytest.raises(ValueError, match="accuracy"):
            RateDistortionPoint("color_vq", 12.0, 3.5, 1.5)

    def test_should_reject_accuracy_below_zero(self) -> None:
        with pytest.raises(ValueError, match="accuracy"):
            RateDistortionPoint("color_vq", 12.0, 3.5, -0.1)


class TestRateDistortionPointDominance:
    def test_should_dominate_point_with_more_bits_and_more_error(self) -> None:
        cheaper = RateDistortionPoint("color_vq", 6.0, 2.0)
        worse = RateDistortionPoint("color_vq", 12.0, 4.0)

        assert_that(cheaper.dominates(worse)).is_true()

    def test_should_not_dominate_point_that_is_cheaper_on_bits(self) -> None:
        more_bits = RateDistortionPoint("color_vq", 12.0, 1.0)
        fewer_bits = RateDistortionPoint("color_vq", 6.0, 4.0)

        assert_that(more_bits.dominates(fewer_bits)).is_false()

    def test_should_not_dominate_identical_point(self) -> None:
        point = RateDistortionPoint("color_vq", 6.0, 2.0)
        twin = RateDistortionPoint("color_vq", 6.0, 2.0)

        assert_that(point.dominates(twin)).is_false()

    def test_should_dominate_when_the_bits_tie_and_the_error_is_lower(self) -> None:
        lower_error = RateDistortionPoint("color_vq", 6.0, 2.0)
        higher_error = RateDistortionPoint("color_vq", 6.0, 4.0)

        assert_that(lower_error.dominates(higher_error)).is_true()

    def test_should_dominate_when_the_error_ties_and_the_bits_are_fewer(self) -> None:
        fewer_bits = RateDistortionPoint("color_vq", 3.0, 0.0)
        more_bits = RateDistortionPoint("color_vq", 6.0, 0.0)

        assert_that(fewer_bits.dominates(more_bits)).is_true()


class TestRateDistortionFrontier:
    def test_should_keep_non_dominated_points_in_envelope(self) -> None:
        cheaper = RateDistortionPoint("color_vq", 6.0, 4.0)
        better = RateDistortionPoint("color_vq", 12.0, 1.0)
        frontier = RateDistortionFrontier([cheaper, better])

        assert_that(frontier.pareto_envelope()).contains(cheaper, better)

    def test_should_drop_dominated_points_from_envelope(self) -> None:
        cheaper = RateDistortionPoint("color_vq", 6.0, 2.0)
        dominated = RateDistortionPoint("color_vq", 12.0, 4.0)
        frontier = RateDistortionFrontier([cheaper, dominated])

        assert_that(frontier.pareto_envelope()).does_not_contain(dominated)

    def test_should_keep_only_the_lower_error_point_when_two_points_tie_on_bits(self) -> None:
        lower_error = RateDistortionPoint("color_vq", 6.0, 2.0)
        higher_error = RateDistortionPoint("color_vq", 6.0, 4.0)
        frontier = RateDistortionFrontier([higher_error, lower_error])

        assert_that(frontier.pareto_envelope()).is_equal_to([lower_error])

    def test_should_not_let_a_different_metric_method_dominate_across_codecs(self) -> None:
        color = RateDistortionPoint("color_vq", 12.0, 6.8)
        product_lower_error = RateDistortionPoint("pq", 12.0, 0.002)
        frontier = RateDistortionFrontier([color, product_lower_error])

        assert_that(frontier.pareto_envelope()).contains(color)

    def test_should_return_matched_points_for_two_methods_at_budget(self) -> None:
        color = RateDistortionPoint("color_vq", 12.0, 3.5)
        product = RateDistortionPoint("pq", 12.0, 0.002)
        gzip = RateDistortionPoint("gzip", 48.0, 0.0)
        frontier = RateDistortionFrontier([color, product, gzip])

        assert_that(frontier.at_budget(12.0)).is_equal_to([color, product])

    def test_should_return_empty_when_no_point_matches_budget(self) -> None:
        frontier = RateDistortionFrontier([RateDistortionPoint("color_vq", 12.0, 3.5)])

        assert_that(frontier.at_budget(6.0)).is_empty()


class TestRateDistortionFrontierProperties:
    @given(rate_distortion_point_lists)
    @example([RateDistortionPoint("color_vq", 6.0, 4.0), RateDistortionPoint("color_vq", 6.0, 2.0)])
    def test_should_hold_no_point_that_another_point_of_its_method_dominates_when_the_envelope_is_taken(
        self, points: List[RateDistortionPoint]
    ) -> None:
        envelope = RateDistortionFrontier(points).pareto_envelope()

        assert [point for point in envelope if _dominated_by_any(point, points)] == []

    @given(rate_distortion_point_lists)
    @example([RateDistortionPoint("color_vq", 6.0, 2.0), RateDistortionPoint("pq", 6.0, 4.0)])
    def test_should_keep_every_undominated_point_in_order_when_the_envelope_is_taken(
        self, points: List[RateDistortionPoint]
    ) -> None:
        assert RateDistortionFrontier(points).pareto_envelope() == _undominated(points)
