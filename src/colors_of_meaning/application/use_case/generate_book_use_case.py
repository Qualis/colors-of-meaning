import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from colors_of_meaning.application.use_case.analyze_narrative_arc_use_case import (
    AnalyzeNarrativeArcUseCase,
)
from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.generated_book import (
    GeneratedBook,
    GeneratedChapter,
    GenerationFailure,
    GenerationMetadata,
    TokenUsage,
)
from colors_of_meaning.domain.model.narrative_arc import NarrativeBeat
from colors_of_meaning.domain.service.text_generator import GenerationError, TextGenerator
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _BeatOutcome:
    beat: NarrativeBeat
    coherence: float
    retries: int
    flagged: bool


@dataclass
class _ChapterAccumulator:
    chapters: List[GeneratedChapter]
    beats: List[NarrativeBeat]
    flagged_indices: List[int]
    total_retries: int
    failure: Optional[GenerationFailure] = None


_Draft = Tuple[NarrativeBeat, float]


class GenerateBookUseCase:
    def __init__(
        self,
        text_generator: TextGenerator,
        narrative_arc_analyzer: AnalyzeNarrativeArcUseCase,
        drift_threshold: float,
        retry_budget: int,
    ) -> None:
        self._text_generator = text_generator
        self._narrative_arc_analyzer = narrative_arc_analyzer
        self._drift_threshold = drift_threshold
        self._retry_budget = retry_budget

    def execute(self, specification: BookSpecification) -> GeneratedBook:
        correlation_id = current_correlation_id()
        outline = self._planned_outline(specification, correlation_id)
        self._log_outline(correlation_id, len(outline))
        accumulator = self._write_chapters(outline, correlation_id)
        arc = self._narrative_arc_analyzer.execute(accumulator.beats)
        metadata = GenerationMetadata(
            total_tokens=self._text_generator.consumed_tokens(),
            total_retries=accumulator.total_retries,
            flagged_beat_indices=accumulator.flagged_indices,
            failure=accumulator.failure,
        )
        book = GeneratedBook(
            specification=specification,
            chapters=accumulator.chapters,
            arc=arc,
            metadata=metadata,
        )
        self._log_summary(correlation_id, book)
        return book

    def _planned_outline(self, specification: BookSpecification, correlation_id: str) -> List[BeatBrief]:
        try:
            outline = self._text_generator.generate_outline(specification)
            _require_outline_matches(outline, specification)
        except GenerationError as error:
            self._log_failure(correlation_id, None, error, chapters_accepted=0)
            raise
        return outline

    def _write_chapters(self, outline: List[BeatBrief], correlation_id: str) -> _ChapterAccumulator:
        accumulator = _ChapterAccumulator(chapters=[], beats=[], flagged_indices=[], total_retries=0)
        for brief in outline:
            try:
                outcome = self._generate_beat(brief, accumulator.beats, tuple(accumulator.chapters), correlation_id)
            except GenerationError as error:
                accumulator.failure = self._stop_at(brief, error, len(accumulator.chapters), correlation_id)
                break
            self._record_beat(accumulator, brief, outcome)
        return accumulator

    def _stop_at(
        self, brief: BeatBrief, error: GenerationError, chapters_accepted: int, correlation_id: str
    ) -> GenerationFailure:
        self._log_failure(correlation_id, brief.index, error, chapters_accepted)
        if chapters_accepted == 0:
            raise error
        return GenerationFailure(
            beat_index=brief.index, reason=str(error), stop_reason=error.stop_reason, request_id=error.request_id
        )

    @staticmethod
    def _record_beat(accumulator: _ChapterAccumulator, brief: BeatBrief, outcome: _BeatOutcome) -> None:
        accumulator.beats.append(outcome.beat)
        accumulator.chapters.append(GeneratedChapter(brief=brief, prose=outcome.beat.text))
        accumulator.total_retries += outcome.retries
        if outcome.flagged:
            accumulator.flagged_indices.append(brief.index)

    def _generate_beat(
        self,
        brief: BeatBrief,
        prior_beats: List[NarrativeBeat],
        preceding_chapters: Tuple[GeneratedChapter, ...],
        correlation_id: str,
    ) -> _BeatOutcome:
        tokens_before = self._text_generator.consumed_tokens()
        first_draft = self._draft(brief, prior_beats, preceding_chapters, None)
        best, attempt = self._retry_drift(brief, prior_beats, preceding_chapters, first_draft, correlation_id)
        outcome = self._finalize(best, attempt)
        self._log_beat(correlation_id, brief.index, tokens_before, outcome)
        return outcome

    def _retry_drift(
        self,
        brief: BeatBrief,
        prior_beats: List[NarrativeBeat],
        preceding_chapters: Tuple[GeneratedChapter, ...],
        first_draft: _Draft,
        correlation_id: str,
    ) -> Tuple[_Draft, int]:
        best = first_draft
        coherence = first_draft[1]
        attempt = 0
        while coherence > self._drift_threshold and attempt < self._retry_budget:
            attempt += 1
            try:
                beat, coherence = self._draft(brief, prior_beats, preceding_chapters, self._corrective_note(coherence))
            except GenerationError as error:
                self._log_retry_failure(correlation_id, brief.index, error)
                break
            best = _lower_coherence(best, beat, coherence)
        return best, attempt

    def _draft(
        self,
        brief: BeatBrief,
        prior_beats: List[NarrativeBeat],
        preceding_chapters: Tuple[GeneratedChapter, ...],
        corrective_note: Optional[str],
    ) -> Tuple[NarrativeBeat, float]:
        prose = self._text_generator.generate_beat_prose(brief, preceding_chapters, corrective_note)
        beat = NarrativeBeat(index=brief.index, title=brief.title, text=prose)
        beats_so_far = [*prior_beats, beat]
        arc = self._narrative_arc_analyzer.execute(beats_so_far)
        return beat, arc.coherence_series[-1]

    def _finalize(self, best: Tuple[NarrativeBeat, float], attempt: int) -> _BeatOutcome:
        beat, coherence = best
        return _BeatOutcome(
            beat=beat,
            coherence=coherence,
            retries=attempt,
            flagged=coherence > self._drift_threshold,
        )

    def _corrective_note(self, coherence: float) -> str:
        return (
            "The previous draft of this chapter drifted from the book's established tone and topic "
            f"(coherence {coherence:.2f} exceeded the threshold {self._drift_threshold:.2f}). "
            "Stay closer to the palette of the preceding chapters: keep the same overall mood, "
            "level of concreteness, and subject matter."
        )

    def _log_outline(self, correlation_id: str, outline_size: int) -> None:
        logger.info(
            "Planned book outline",
            extra={"correlation_id": correlation_id, "outline_size": outline_size},
        )

    def _log_retry_failure(self, correlation_id: str, beat_index: int, error: GenerationError) -> None:
        logger.warning(
            "Drift retry failed",
            extra={"correlation_id": correlation_id, "beat_index": beat_index, **_error_facts(error)},
        )

    def _log_failure(
        self, correlation_id: str, beat_index: Optional[int], error: GenerationError, chapters_accepted: int
    ) -> None:
        logger.error(
            "Book generation failed",
            extra={
                "correlation_id": correlation_id,
                "beat_index": beat_index,
                **_error_facts(error),
                "chapters_accepted": chapters_accepted,
                **_token_fields(self._text_generator.consumed_tokens()),
            },
        )

    def _log_beat(self, correlation_id: str, beat_index: int, tokens_before: TokenUsage, outcome: _BeatOutcome) -> None:
        used = self._text_generator.consumed_tokens() - tokens_before
        logger.info(
            "Generated book beat",
            extra={
                "correlation_id": correlation_id,
                "beat_index": beat_index,
                "tokens_in": used.input_tokens,
                "tokens_out": used.output_tokens,
                "cache_write_tokens": used.cache_creation_input_tokens,
                "cache_read_tokens": used.cache_read_input_tokens,
                "retries": outcome.retries,
                "coherence": outcome.coherence,
                "flagged": outcome.flagged,
            },
        )

    def _log_summary(self, correlation_id: str, book: GeneratedBook) -> None:
        tokens = book.metadata.total_tokens
        logger.info(
            "Completed book generation",
            extra={
                "correlation_id": correlation_id,
                "chapters": book.chapter_count,
                "is_complete": book.is_complete,
                "total_tokens": tokens.total_tokens,
                **_token_fields(tokens),
                "total_retries": book.metadata.total_retries,
                "flagged_beats": book.metadata.flagged_beat_indices,
            },
        )


def _error_facts(error: GenerationError) -> Dict[str, Optional[str]]:
    return {"reason": str(error), "stop_reason": error.stop_reason, "request_id": error.request_id}


def _token_fields(tokens: TokenUsage) -> Dict[str, int]:
    return {
        "input_tokens": tokens.input_tokens,
        "cache_creation_input_tokens": tokens.cache_creation_input_tokens,
        "cache_read_input_tokens": tokens.cache_read_input_tokens,
        "output_tokens": tokens.output_tokens,
    }


def _require_outline_matches(outline: List[BeatBrief], specification: BookSpecification) -> None:
    requested = specification.num_beats
    if len(outline) != requested:
        beats = "beat" if len(outline) == 1 else "beats"
        raise GenerationError(f"the outline has {len(outline)} {beats}; the specification asked for {requested}")
    if [brief.index for brief in outline] != list(range(requested)):
        raise GenerationError(f"the outline's beats are not numbered 1 to {requested} in order")


def _lower_coherence(best: _Draft, beat: NarrativeBeat, coherence: float) -> _Draft:
    if coherence < best[1]:
        return (beat, coherence)
    return best
