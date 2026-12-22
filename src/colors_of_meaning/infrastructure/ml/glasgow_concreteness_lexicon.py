import csv
from typing import Dict, List, Optional, Tuple

from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon
from colors_of_meaning.infrastructure.ml.tsv_concreteness_lexicon import (
    mean_table_concreteness,
    parse_concreteness_value,
)

GLASGOW_HEADER_ROWS = 2
GLASGOW_WORD_COLUMN = 0
GLASGOW_CONCRETENESS_COLUMN = 11
GLASGOW_SCALE_BOTTOM = 1.0
GLASGOW_SCALE_TOP = 7.0
LEXICON_SCALE_BOTTOM = 1.0
LEXICON_SCALE_TOP = 5.0
SENSE_DISAMBIGUATION_MARKER = "("


def rescale_glasgow_concreteness(value: float) -> float:
    position = (value - GLASGOW_SCALE_BOTTOM) / (GLASGOW_SCALE_TOP - GLASGOW_SCALE_BOTTOM)
    return LEXICON_SCALE_BOTTOM + position * (LEXICON_SCALE_TOP - LEXICON_SCALE_BOTTOM)


class GlasgowConcretenessLexicon(ConcretenessLexicon):
    def __init__(self, norms_path: str) -> None:
        self._scores = self._load_scores(norms_path)

    def __len__(self) -> int:
        return len(self._scores)

    def score(self, text: str) -> float:
        return mean_table_concreteness(self._scores, text)

    @staticmethod
    def _load_scores(norms_path: str) -> Dict[str, float]:
        with open(norms_path, "r", encoding="utf-8", newline="") as norms_file:
            rows = list(csv.reader(norms_file))[GLASGOW_HEADER_ROWS:]
        entries = [GlasgowConcretenessLexicon._parse_row(row) for row in rows]
        return dict(entry for entry in entries if entry is not None)

    @staticmethod
    def _parse_row(row: List[str]) -> Optional[Tuple[str, float]]:
        if len(row) <= GLASGOW_CONCRETENESS_COLUMN:
            return None
        word = row[GLASGOW_WORD_COLUMN].strip().lower()
        if not word or SENSE_DISAMBIGUATION_MARKER in word:
            return None
        value = parse_concreteness_value(row[GLASGOW_CONCRETENESS_COLUMN])
        if value is None:
            return None
        return word, rescale_glasgow_concreteness(value)
