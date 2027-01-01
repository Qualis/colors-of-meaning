import operator
from dataclasses import dataclass, fields
from typing import Callable, List, Optional

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.narrative_arc import NarrativeArc


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def __post_init__(self) -> None:
        for count in fields(self):
            value = getattr(self, count.name)
            if value < 0:
                raise ValueError(f"{count.name} must be non-negative, got {value}")

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return self._combined(other, operator.add)

    def __sub__(self, other: "TokenUsage") -> "TokenUsage":
        return self._combined(other, operator.sub)

    def _combined(self, other: "TokenUsage", combine: Callable[[int, int], int]) -> "TokenUsage":
        return TokenUsage(*(combine(getattr(self, count.name), getattr(other, count.name)) for count in fields(self)))


@dataclass(frozen=True)
class GeneratedChapter:
    brief: BeatBrief
    prose: str

    def __post_init__(self) -> None:
        if not self.prose.strip():
            raise ValueError("prose must not be empty")


@dataclass(frozen=True)
class GenerationFailure:
    beat_index: int
    reason: str
    stop_reason: Optional[str]
    request_id: Optional[str]

    def __post_init__(self) -> None:
        if self.beat_index < 0:
            raise ValueError(f"beat_index must be non-negative, got {self.beat_index}")


@dataclass(frozen=True)
class GenerationMetadata:
    total_tokens: TokenUsage
    total_retries: int
    flagged_beat_indices: List[int]
    failure: Optional[GenerationFailure] = None

    def __post_init__(self) -> None:
        if self.total_retries < 0:
            raise ValueError(f"total_retries must be non-negative, got {self.total_retries}")


@dataclass(frozen=True)
class GeneratedBook:
    specification: BookSpecification
    chapters: List[GeneratedChapter]
    arc: NarrativeArc
    metadata: GenerationMetadata

    def __post_init__(self) -> None:
        if not self.chapters:
            raise ValueError("GeneratedBook requires at least one chapter")
        if len(self.chapters) != self.arc.beat_count:
            raise ValueError(f"chapters ({len(self.chapters)}) must match arc beats ({self.arc.beat_count})")

    @property
    def chapter_count(self) -> int:
        return len(self.chapters)

    @property
    def is_complete(self) -> bool:
        return self.metadata.failure is None
