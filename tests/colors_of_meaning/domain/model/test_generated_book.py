from typing import List

import numpy as np
import pytest
from assertpy import assert_that

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.generated_book import (
    GeneratedBook,
    GeneratedChapter,
    GenerationMetadata,
    TokenUsage,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.narrative_arc import ArcPoint, NarrativeArc, NarrativeBeat


def _arc(beat_count: int) -> NarrativeArc:
    points = [
        ArcPoint(
            beat=NarrativeBeat(index=index, title=f"Beat {index}", text="prose"),
            colour=LabColor(l=50.0, a=0.0, b=0.0),
            histogram=ColoredDocument(histogram=np.array([1.0]), document_id=f"beat_{index}"),
        )
        for index in range(beat_count)
    ]
    return NarrativeArc(
        points=points,
        drift_series=[0.0] * (beat_count - 1),
        coherence_series=[0.0] * beat_count,
    )


def _chapters(beat_count: int) -> List[GeneratedChapter]:
    return [
        GeneratedChapter(brief=BeatBrief(index=index, title=f"Beat {index}", synopsis="s"), prose="text")
        for index in range(beat_count)
    ]


def _metadata() -> GenerationMetadata:
    return GenerationMetadata(total_tokens=TokenUsage(1, 2), total_retries=0, flagged_beat_indices=[])


def _specification() -> BookSpecification:
    return BookSpecification(summary="A town.", num_beats=2, words_per_beat=200)


class TestTokenUsage:
    def test_should_sum_input_and_output(self) -> None:
        usage = TokenUsage(input_tokens=10, output_tokens=25)

        assert_that(usage.total_tokens).is_equal_to(35)

    def test_should_reject_negative_input_tokens(self) -> None:
        with pytest.raises(ValueError):
            TokenUsage(input_tokens=-1, output_tokens=0)

    def test_should_reject_negative_output_tokens(self) -> None:
        with pytest.raises(ValueError):
            TokenUsage(input_tokens=0, output_tokens=-1)

    def test_should_count_no_cache_tokens_when_only_input_and_output_are_given(self) -> None:
        usage = TokenUsage(input_tokens=10, output_tokens=20)

        assert_that((usage.cache_creation_input_tokens, usage.cache_read_input_tokens)).is_equal_to((0, 0))

    @pytest.mark.parametrize("field_name", ["cache_creation_input_tokens", "cache_read_input_tokens"])
    def test_should_reject_a_negative_cache_count_by_name(self, field_name: str) -> None:
        with pytest.raises(ValueError, match=f"{field_name} must be non-negative, got -1"):
            TokenUsage(input_tokens=0, output_tokens=0, **{field_name: -1})

    def test_should_include_cache_writes_and_reads_in_the_total_input(self) -> None:
        usage = TokenUsage(
            input_tokens=10, output_tokens=20, cache_creation_input_tokens=30, cache_read_input_tokens=40
        )

        assert_that(usage.total_input_tokens).is_equal_to(80)

    def test_should_include_cache_tokens_in_the_total(self) -> None:
        usage = TokenUsage(
            input_tokens=10, output_tokens=20, cache_creation_input_tokens=30, cache_read_input_tokens=40
        )

        assert_that(usage.total_tokens).is_equal_to(100)

    def test_should_add_every_count_when_two_usages_are_added(self) -> None:
        total = TokenUsage(1, 2, 3, 4) + TokenUsage(10, 20, 30, 40)

        assert_that(total).is_equal_to(TokenUsage(11, 22, 33, 44))

    def test_should_subtract_every_count_when_an_earlier_usage_is_subtracted(self) -> None:
        difference = TokenUsage(11, 22, 33, 44) - TokenUsage(1, 2, 3, 4)

        assert_that(difference).is_equal_to(TokenUsage(10, 20, 30, 40))


class TestGeneratedChapter:
    def test_should_store_prose_when_present(self) -> None:
        chapter = GeneratedChapter(brief=BeatBrief(index=0, title="Opening", synopsis="s"), prose="Once upon a time.")

        assert_that(chapter.prose).is_equal_to("Once upon a time.")

    def test_should_reject_blank_prose(self) -> None:
        with pytest.raises(ValueError):
            GeneratedChapter(brief=BeatBrief(index=0, title="Opening", synopsis="s"), prose="   ")


class TestGenerationMetadata:
    def test_should_store_flagged_indices(self) -> None:
        metadata = GenerationMetadata(total_tokens=TokenUsage(1, 1), total_retries=2, flagged_beat_indices=[3])

        assert_that(metadata.flagged_beat_indices).is_equal_to([3])

    def test_should_reject_negative_retries(self) -> None:
        with pytest.raises(ValueError):
            GenerationMetadata(total_tokens=TokenUsage(1, 1), total_retries=-1, flagged_beat_indices=[])


class TestGeneratedBook:
    def test_should_report_chapter_count(self) -> None:
        book = GeneratedBook(specification=_specification(), chapters=_chapters(2), arc=_arc(2), metadata=_metadata())

        assert_that(book.chapter_count).is_equal_to(2)

    def test_should_reject_empty_chapters(self) -> None:
        with pytest.raises(ValueError):
            GeneratedBook(specification=_specification(), chapters=[], arc=_arc(2), metadata=_metadata())

    def test_should_reject_chapter_arc_length_mismatch(self) -> None:
        with pytest.raises(ValueError):
            GeneratedBook(specification=_specification(), chapters=_chapters(3), arc=_arc(2), metadata=_metadata())
