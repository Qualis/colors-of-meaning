from typing import List, Optional, Sequence

from assertpy import assert_that

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.generated_book import GeneratedChapter, TokenUsage
from colors_of_meaning.domain.service.text_generator import GenerationError, TextGenerator


class _StubTextGenerator(TextGenerator):
    def generate_outline(self, specification: BookSpecification) -> List[BeatBrief]:
        return [BeatBrief(index=0, title="Opening", synopsis="A calm morning.")]

    def generate_beat_prose(
        self, brief: BeatBrief, preceding_chapters: Sequence[GeneratedChapter], corrective_note: Optional[str] = None
    ) -> str:
        return f"Prose after {len(preceding_chapters)} chapters."

    def consumed_tokens(self) -> TokenUsage:
        return TokenUsage(input_tokens=5, output_tokens=7)


class TestTextGenerator:
    def test_should_generate_outline_through_the_port(self) -> None:
        generator = _StubTextGenerator()

        outline = generator.generate_outline(BookSpecification(summary="A town.", num_beats=1, words_per_beat=100))

        assert_that(outline[0].title).is_equal_to("Opening")

    def test_should_generate_prose_through_the_port(self) -> None:
        generator = _StubTextGenerator()

        earlier = GeneratedChapter(brief=BeatBrief(index=0, title="Opening", synopsis="s"), prose="Opening prose.")

        prose = generator.generate_beat_prose(BeatBrief(index=1, title="Turn", synopsis="s"), (earlier,))

        assert_that(prose).is_equal_to("Prose after 1 chapters.")

    def test_should_report_consumed_tokens_through_the_port(self) -> None:
        generator = _StubTextGenerator()

        assert_that(generator.consumed_tokens().total_tokens).is_equal_to(12)


class TestGenerationError:
    def test_should_be_an_exception(self) -> None:
        assert_that(issubclass(GenerationError, Exception)).is_true()

    def test_should_have_no_stop_reason_when_none_is_given(self) -> None:
        assert_that(GenerationError("failed").stop_reason).is_none()

    def test_should_have_no_request_id_when_none_is_given(self) -> None:
        assert_that(GenerationError("failed").request_id).is_none()

    def test_should_keep_the_stop_reason_and_request_id_when_both_are_given(self) -> None:
        error = GenerationError("failed", stop_reason="max_tokens", request_id="req_1")

        assert_that((error.stop_reason, error.request_id)).is_equal_to(("max_tokens", "req_1"))

    def test_should_collapse_whitespace_in_the_message_to_single_spaces(self) -> None:
        assert_that(str(GenerationError("chapter 4\n  failed:\tHTTP 502 "))).is_equal_to("chapter 4 failed: HTTP 502")
