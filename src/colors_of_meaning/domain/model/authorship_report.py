from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class AuthorshipHeldOut:
    method: str
    representation_bits_per_document: Optional[float]
    accuracy: float
    macro_f1: float


@dataclass(frozen=True)
class AuthorshipScalingPoint:
    paragraphs_per_work: int
    train_paragraphs: int
    mean_accuracy: float
    std_accuracy: float

    def times_chance(self, chance: float) -> float:
        return self.mean_accuracy / chance


@dataclass(frozen=True)
class AuthorshipCorpus:
    authors_works: List[Tuple[str, int]]
    split_counts: List[Tuple[str, int]]
    test_works_per_author: List[Tuple[str, int]] = field(default_factory=list)

    def author_count(self) -> int:
        return len(self.authors_works)

    def holds_out_one_work_per_author(self) -> bool:
        return bool(self.test_works_per_author) and all(works == 1 for _author, works in self.test_works_per_author)

    def total_works(self) -> int:
        return sum(works for _author, works in self.authors_works)


@dataclass(frozen=True)
class AuthorshipReport:
    corpus: AuthorshipCorpus
    held_out: List[AuthorshipHeldOut]
    chance: float
    scaling: List[AuthorshipScalingPoint]
