from typing import Dict

import pytest
from assertpy import assert_that

from colors_of_meaning.domain.model.interpretability_report import (
    CHROMA_AXIS,
    CONCRETENESS_SIGNAL,
    HUE_AXIS,
    LENGTH_SIGNAL,
    LIGHTNESS_AXIS,
    PLACEHOLDER_CONCRETENESS_SIGNAL,
    SENTIMENT_SIGNAL,
    SPECIFICITY_RIVALS,
    TOPIC_SIGNAL,
    AxisAssociation,
    AxisSpecificity,
    AxisSpread,
    ConfidenceInterval,
    InterpretabilityReport,
)


DEFAULT_INTERVAL = ConfidenceInterval(0.58, 0.62)
DEFAULT_DIFFERENCE_INTERVAL = ConfidenceInterval(0.35, 0.45)


def _association(
    score: float = 0.6,
    interval: ConfidenceInterval = DEFAULT_INTERVAL,
    untrained_upper: float = 0.15,
    label_free_reference: float = 0.2,
    difference_interval: ConfidenceInterval = DEFAULT_DIFFERENCE_INTERVAL,
    axis: str = LIGHTNESS_AXIS,
    signal: str = SENTIMENT_SIGNAL,
) -> AxisAssociation:
    return AxisAssociation(
        axis=axis,
        signal=signal,
        dataset="IMDB",
        statistic="point-biserial",
        score=score,
        interval=interval,
        untrained_upper=untrained_upper,
        label_free_reference=label_free_reference,
        reference_difference_interval=difference_interval,
        full_embedding_reference=0.65,
    )


def _associations(**overrides: float) -> Dict[str, float]:
    values = {
        SENTIMENT_SIGNAL: 0.6,
        CONCRETENESS_SIGNAL: -0.01,
        PLACEHOLDER_CONCRETENESS_SIGNAL: -0.05,
        LENGTH_SIGNAL: -0.08,
    }
    values.update({key.replace("_", " "): value for key, value in overrides.items()})
    return values


def _specificity(claimed: str = SENTIMENT_SIGNAL, **overrides: float) -> AxisSpecificity:
    return AxisSpecificity(
        axis=LIGHTNESS_AXIS, dataset="IMDB", claimed_signal=claimed, associations=_associations(**overrides)
    )


def _spread(axis: str = LIGHTNESS_AXIS) -> AxisSpread:
    return AxisSpread(
        axis=axis, dataset="IMDB", standard_deviation=7.0, fifth_percentile=36.6, ninety_fifth_percentile=58.8
    )


def _report(**overrides: object) -> InterpretabilityReport:
    fields: Dict[str, object] = {
        "claimed": (_association(),),
        "diagnostics": (_association(axis=HUE_AXIS, score=0.15),),
        "specificity": (_specificity(),),
        "spreads": (_spread(),),
        "occupied_hue_bins": 14,
        "hue_bin_count": 16,
    }
    fields.update(overrides)
    return InterpretabilityReport(**fields)  # type: ignore[arg-type]


class TestConfidenceInterval:
    def test_should_keep_its_bounds_when_low_is_below_high(self) -> None:
        assert_that(ConfidenceInterval(0.1, 0.3).high).is_equal_to(0.3)

    def test_should_accept_a_degenerate_interval_when_bounds_are_equal(self) -> None:
        assert_that(ConfidenceInterval(0.2, 0.2).low).is_equal_to(0.2)

    def test_should_reject_bounds_when_low_exceeds_high(self) -> None:
        with pytest.raises(ValueError, match="low"):
            ConfidenceInterval(0.4, 0.3)

    def test_should_reject_bounds_when_a_bound_is_not_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            ConfidenceInterval(0.1, float("nan"))


class TestAxisAssociation:
    def test_should_be_above_untrained_networks_when_interval_low_exceeds_the_untrained_upper(self) -> None:
        association = _association(interval=ConfidenceInterval(0.16, 0.2), untrained_upper=0.15)

        assert_that(association.above_untrained_networks).is_true()

    def test_should_not_be_above_untrained_networks_when_interval_low_equals_the_untrained_upper(self) -> None:
        association = _association(interval=ConfidenceInterval(0.15, 0.2), untrained_upper=0.15)

        assert_that(association.above_untrained_networks).is_false()

    def test_should_not_be_above_untrained_networks_when_interval_low_is_below_the_untrained_upper(self) -> None:
        association = _association(interval=ConfidenceInterval(0.14, 0.2), untrained_upper=0.15)

        assert_that(association.above_untrained_networks).is_false()

    def test_should_not_be_above_untrained_networks_when_a_strong_score_has_the_wrong_sign(self) -> None:
        association = _association(score=-0.6, interval=ConfidenceInterval(-0.62, -0.58), untrained_upper=0.15)

        assert_that(association.above_untrained_networks).is_false()

    def test_should_be_beyond_the_label_free_reference_when_difference_interval_is_above_zero(self) -> None:
        association = _association(difference_interval=ConfidenceInterval(0.001, 0.1))

        assert_that(association.beyond_label_free_reference).is_true()

    def test_should_not_be_beyond_the_label_free_reference_when_difference_interval_touches_zero(self) -> None:
        association = _association(difference_interval=ConfidenceInterval(0.0, 0.1))

        assert_that(association.beyond_label_free_reference).is_false()

    def test_should_not_be_beyond_the_label_free_reference_when_difference_interval_straddles_zero(self) -> None:
        association = _association(difference_interval=ConfidenceInterval(-0.01, 0.1))

        assert_that(association.beyond_label_free_reference).is_false()

    def test_should_subtract_the_label_free_reference_from_the_signed_score_when_differencing(self) -> None:
        association = _association(score=-0.1, label_free_reference=0.2)

        assert_that(association.reference_difference).is_close_to(-0.3, 1e-12)

    def test_should_reject_an_association_when_its_axis_is_unknown(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            _association(axis="saturation")

    def test_should_reject_an_association_when_its_signal_is_unknown(self) -> None:
        with pytest.raises(ValueError, match="signal"):
            _association(signal="mood")

    def test_should_reject_an_association_when_its_score_exceeds_one(self) -> None:
        with pytest.raises(ValueError, match="score"):
            _association(score=1.2)

    def test_should_reject_an_association_when_the_untrained_upper_is_negative(self) -> None:
        with pytest.raises(ValueError, match="untrained_upper"):
            _association(untrained_upper=-0.01)

    def test_should_reject_an_association_when_the_label_free_reference_is_negative(self) -> None:
        with pytest.raises(ValueError, match="label_free_reference"):
            _association(label_free_reference=-0.01)

    def test_should_keep_the_topic_signal_when_it_is_scored_on_hue(self) -> None:
        assert_that(_association(axis=HUE_AXIS, signal=TOPIC_SIGNAL).signal).is_equal_to(TOPIC_SIGNAL)


class TestAxisSpecificity:
    def test_should_be_specific_when_the_claimed_signal_has_the_largest_absolute_association(self) -> None:
        assert_that(_specificity().is_specific).is_true()

    def test_should_not_be_specific_when_a_rival_has_a_larger_absolute_association(self) -> None:
        assert_that(_specificity(length=-0.7).is_specific).is_false()

    def test_should_not_be_specific_when_a_rival_ties_the_claimed_signal(self) -> None:
        assert_that(_specificity(concreteness=0.6).is_specific).is_false()

    def test_should_ignore_the_placeholder_when_it_exceeds_the_claimed_signal(self) -> None:
        assert_that(_specificity(placeholder_concreteness=0.9).is_specific).is_true()

    def test_should_compare_magnitudes_when_the_claimed_association_is_negative(self) -> None:
        specificity = _specificity(claimed=CONCRETENESS_SIGNAL, concreteness=-0.7)

        assert_that(specificity.is_specific).is_true()

    def test_should_keep_signed_associations_when_constructed(self) -> None:
        assert_that(_specificity().associations[LENGTH_SIGNAL]).is_equal_to(-0.08)

    def test_should_reject_specificity_when_the_claimed_signal_is_missing(self) -> None:
        with pytest.raises(ValueError, match="topic"):
            _specificity(claimed=TOPIC_SIGNAL)

    def test_should_reject_specificity_when_a_rival_is_missing(self) -> None:
        associations = {SENTIMENT_SIGNAL: 0.6, CONCRETENESS_SIGNAL: 0.1}

        with pytest.raises(ValueError, match="length"):
            AxisSpecificity(
                axis=LIGHTNESS_AXIS, dataset="IMDB", claimed_signal=SENTIMENT_SIGNAL, associations=associations
            )

    def test_should_reject_specificity_when_an_association_exceeds_one(self) -> None:
        with pytest.raises(ValueError, match="length"):
            _specificity(length=-1.5)

    def test_should_reject_specificity_when_its_axis_is_unknown(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            AxisSpecificity(axis="value", dataset="IMDB", claimed_signal=SENTIMENT_SIGNAL, associations=_associations())

    def test_should_name_sentiment_concreteness_and_length_when_listing_the_rivals(self) -> None:
        assert_that(SPECIFICITY_RIVALS).is_equal_to((SENTIMENT_SIGNAL, CONCRETENESS_SIGNAL, LENGTH_SIGNAL))


class TestAxisSpread:
    def test_should_keep_its_standard_deviation_when_constructed(self) -> None:
        assert_that(_spread().standard_deviation).is_equal_to(7.0)

    def test_should_reject_a_spread_when_its_standard_deviation_is_negative(self) -> None:
        with pytest.raises(ValueError, match="standard_deviation"):
            AxisSpread(
                axis=CHROMA_AXIS,
                dataset="IMDB",
                standard_deviation=-1.0,
                fifth_percentile=1.0,
                ninety_fifth_percentile=2.0,
            )

    def test_should_reject_a_spread_when_the_fifth_percentile_exceeds_the_ninety_fifth(self) -> None:
        with pytest.raises(ValueError, match="percentile"):
            AxisSpread(
                axis=CHROMA_AXIS,
                dataset="IMDB",
                standard_deviation=1.0,
                fifth_percentile=3.0,
                ninety_fifth_percentile=2.0,
            )

    def test_should_reject_a_spread_when_its_axis_is_unknown(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            _spread(axis="tone")


class TestInterpretabilityReport:
    def test_should_find_the_specificity_of_an_axis_when_it_was_measured(self) -> None:
        assert_that(_report().specificity_for(LIGHTNESS_AXIS).claimed_signal).is_equal_to(SENTIMENT_SIGNAL)

    def test_should_raise_when_the_specificity_of_an_axis_was_not_measured(self) -> None:
        with pytest.raises(KeyError, match="chroma"):
            _report().specificity_for(CHROMA_AXIS)

    def test_should_find_the_spread_of_an_axis_when_it_was_measured(self) -> None:
        assert_that(_report().spread_for(LIGHTNESS_AXIS).standard_deviation).is_equal_to(7.0)

    def test_should_raise_when_the_spread_of_an_axis_was_not_measured(self) -> None:
        with pytest.raises(KeyError, match="chroma"):
            _report().spread_for(CHROMA_AXIS)

    def test_should_reject_a_report_when_more_hue_bins_are_occupied_than_exist(self) -> None:
        with pytest.raises(ValueError, match="hue bins"):
            _report(occupied_hue_bins=17)

    def test_should_reject_a_report_when_the_occupied_hue_bin_count_is_negative(self) -> None:
        with pytest.raises(ValueError, match="hue bins"):
            _report(occupied_hue_bins=-1)

    def test_should_reject_a_report_when_it_has_no_claimed_rows(self) -> None:
        with pytest.raises(ValueError, match="claimed"):
            _report(claimed=())
