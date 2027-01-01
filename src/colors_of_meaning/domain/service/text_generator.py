from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.generated_book import GeneratedChapter, TokenUsage


class GenerationError(Exception):
    def __init__(self, message: str, *, stop_reason: Optional[str] = None, request_id: Optional[str] = None) -> None:
        super().__init__(" ".join(message.split()))
        self.stop_reason = stop_reason
        self.request_id = request_id


class TextGenerator(ABC):
    @abstractmethod
    def generate_outline(self, specification: BookSpecification) -> List[BeatBrief]:
        raise NotImplementedError

    @abstractmethod
    def generate_beat_prose(
        self,
        brief: BeatBrief,
        preceding_chapters: Sequence[GeneratedChapter],
        corrective_note: Optional[str] = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def consumed_tokens(self) -> TokenUsage:
        raise NotImplementedError
