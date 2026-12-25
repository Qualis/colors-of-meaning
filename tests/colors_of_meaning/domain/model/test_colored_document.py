import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest
from assertpy import assert_that
from hypothesis import example, given

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from tests.colors_of_meaning.property_strategies import color_sequences

NORMALIZATION_TOLERANCE = 1e-12
SLIGHTLY_HEAVY_TOTAL = 1.0000008
ABSOLUTE_SUM_TOLERANCE = 1e-6
NUMPY_DEFAULT_RELATIVE_TOLERANCE = 1e-5
NORMALIZED_SUM_TOLERANCE = ABSOLUTE_SUM_TOLERANCE + NUMPY_DEFAULT_RELATIVE_TOLERANCE


def _document(
    histogram: Sequence[float] = (0.25, 0.75),
    color_sequence: Sequence[int] = (0, 1, 1, 1),
    document_id: Optional[str] = "doc",
) -> ColoredDocument:
    return ColoredDocument(
        histogram=np.array(histogram, dtype=np.float64),
        color_sequence=list(color_sequence),
        document_id=document_id,
    )


class TestColoredDocument:
    def test_should_keep_the_histogram_when_it_is_normalized(self) -> None:
        histogram = np.array([0.5, 0.3, 0.2], dtype=np.float64)

        doc = ColoredDocument(histogram=histogram)

        assert doc.num_bins == 3
        np.testing.assert_array_equal(doc.histogram, [0.5, 0.3, 0.2])

    def test_should_raise_error_when_histogram_is_not_normalized(self) -> None:
        histogram = np.array([1.0, 2.0, 3.0], dtype=np.float64)

        with pytest.raises(ValueError, match="histogram must be normalized"):
            ColoredDocument(histogram=histogram)

    def test_should_keep_the_histogram_when_its_sum_is_off_by_just_under_the_normalized_sum_tolerance(self) -> None:
        histogram = np.array([0.5, 0.5 + 0.95 * NORMALIZED_SUM_TOLERANCE], dtype=np.float64)

        np.testing.assert_array_equal(ColoredDocument(histogram=histogram).histogram, histogram)

    def test_should_raise_error_when_histogram_sum_is_off_by_just_over_the_normalized_sum_tolerance(self) -> None:
        histogram = np.array([0.5, 0.5 + 1.05 * NORMALIZED_SUM_TOLERANCE], dtype=np.float64)

        with pytest.raises(ValueError, match="histogram must be normalized"):
            ColoredDocument(histogram=histogram)

    def test_should_raise_error_when_histogram_has_negative_values(self) -> None:
        histogram = np.array([0.5, -0.3, 0.8], dtype=np.float64)
        histogram = histogram / histogram.sum()

        with pytest.raises(ValueError, match="histogram values must be non-negative"):
            ColoredDocument(histogram=histogram)

    def test_should_give_each_bin_its_share_of_the_sequence_when_created_from_a_color_sequence(self) -> None:
        doc = ColoredDocument.from_color_sequence([0, 1, 1, 2, 0], num_bins=3)

        np.testing.assert_allclose(doc.histogram, [2.0 / 5.0, 2.0 / 5.0, 1.0 / 5.0])

    def test_should_leave_unused_bins_at_positive_zero_when_created_from_a_color_sequence(self) -> None:
        document = ColoredDocument.from_color_sequence([2, 2, 0], num_bins=4)

        assert not np.signbit(document.histogram).any()

    def test_should_divide_each_bin_by_the_total_when_normalizing_a_histogram(self) -> None:
        histogram = np.array([0.2, 0.3, 0.5000008], dtype=np.float64)
        doc = ColoredDocument(histogram=histogram)

        normalized = doc.normalize()

        np.testing.assert_allclose(
            normalized.histogram,
            [0.2 / SLIGHTLY_HEAVY_TOTAL, 0.3 / SLIGHTLY_HEAVY_TOTAL, 0.5000008 / SLIGHTLY_HEAVY_TOTAL],
            rtol=NORMALIZATION_TOLERANCE,
        )

    def test_should_raise_error_when_histogram_is_not_array(self) -> None:
        with pytest.raises(TypeError, match="histogram must be a numpy array"):
            ColoredDocument(histogram=[0.5, 0.5])  # type: ignore

    def test_should_raise_error_when_histogram_is_not_1d(self) -> None:
        histogram = np.array([[0.5, 0.5]], dtype=np.float64)

        with pytest.raises(ValueError, match="histogram must be 1D"):
            ColoredDocument(histogram=histogram)

    def test_should_normalize_zero_histogram(self) -> None:
        histogram = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        histogram = histogram / histogram.sum()
        doc = ColoredDocument(histogram=histogram)

        normalized = doc.normalize()

        assert np.allclose(normalized.histogram, doc.histogram)

    def test_should_raise_error_when_color_sequence_is_empty(self) -> None:
        with pytest.raises(ValueError, match="color_sequence cannot be empty"):
            ColoredDocument.from_color_sequence([], num_bins=3)

    def test_should_raise_error_when_color_bin_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="color_bin .* out of range"):
            ColoredDocument.from_color_sequence([0, 1, 5], num_bins=3)

    def test_should_raise_error_when_color_bin_is_negative(self) -> None:
        with pytest.raises(ValueError, match=r"color_bin -1 out of range \[0, 3\)"):
            ColoredDocument.from_color_sequence([-1, 0], num_bins=3)

    def test_should_raise_error_when_color_bin_equals_num_bins(self) -> None:
        with pytest.raises(ValueError, match=r"color_bin 3 out of range \[0, 3\)"):
            ColoredDocument.from_color_sequence([0, 3], num_bins=3)

    def test_should_create_from_color_sequence_with_document_id(self) -> None:
        color_sequence = [0, 1, 1]
        doc_id = "test_doc"

        doc = ColoredDocument.from_color_sequence(color_sequence, num_bins=2, document_id=doc_id)

        assert doc.document_id == doc_id
        assert doc.color_sequence == color_sequence

    def test_should_preserve_color_sequence_in_normalize(self) -> None:
        color_sequence = [0, 1, 1]
        histogram = np.array([0.33, 0.67], dtype=np.float64)
        doc_id = "test_doc"
        doc = ColoredDocument(histogram=histogram, color_sequence=color_sequence, document_id=doc_id)

        normalized = doc.normalize()

        assert normalized.color_sequence == color_sequence
        assert normalized.document_id == doc_id


class TestColoredDocumentEquality:
    def test_should_equal_a_separately_built_document_when_histogram_sequence_and_id_are_equal(self) -> None:
        assert_that(_document()).is_equal_to(_document())

    def test_should_differ_when_the_histograms_differ(self) -> None:
        assert_that(_document(histogram=(0.5, 0.5))).is_not_equal_to(_document())

    def test_should_differ_when_the_histograms_differ_by_one_ulp(self) -> None:
        one_ulp_heavier = _document(histogram=(math.nextafter(0.5, 1.0), 0.5))

        assert_that(one_ulp_heavier).is_not_equal_to(_document(histogram=(0.5, 0.5)))

    def test_should_equal_when_the_histograms_differ_only_in_the_sign_of_a_zero(self) -> None:
        assert_that(_document(histogram=(-0.0, 1.0))).is_equal_to(_document(histogram=(0.0, 1.0)))

    def test_should_differ_when_the_histograms_have_different_lengths(self) -> None:
        assert_that(_document(histogram=(0.25, 0.25, 0.5))).is_not_equal_to(_document())

    def test_should_differ_when_the_document_ids_differ(self) -> None:
        assert_that(_document(document_id="other")).is_not_equal_to(_document())

    def test_should_differ_when_the_color_sequences_differ(self) -> None:
        assert_that(_document(color_sequence=(1, 0, 1, 1))).is_not_equal_to(_document())

    def test_should_not_equal_an_object_of_another_type(self) -> None:
        assert_that(_document() == "doc").is_false()

    def test_should_hash_equal_when_documents_are_equal(self) -> None:
        assert_that(hash(_document())).is_equal_to(hash(_document()))

    def test_should_hash_equal_when_the_histograms_differ_only_in_the_sign_of_a_zero(self) -> None:
        assert_that(hash(_document(histogram=(-0.0, 1.0)))).is_equal_to(hash(_document(histogram=(0.0, 1.0))))

    def test_should_hash_differently_when_the_histograms_differ(self) -> None:
        assert_that(hash(_document(histogram=(0.5, 0.5)))).is_not_equal_to(hash(_document()))

    def test_should_keep_one_entry_when_equal_documents_are_put_in_a_set(self) -> None:
        assert_that({_document(), _document()}).is_length(1)


class TestColoredDocumentSequenceProperties:
    @given(color_sequences())
    @example((1, [0]))
    @example((3, [2, 2, 0]))
    def test_should_give_each_bin_its_share_of_the_sequence_when_built_from_colour_bins(
        self, case: Tuple[int, List[int]]
    ) -> None:
        num_bins, sequence = case

        document = ColoredDocument.from_color_sequence(sequence, num_bins=num_bins)

        np.testing.assert_array_equal(document.histogram, np.bincount(sequence, minlength=num_bins) / len(sequence))
