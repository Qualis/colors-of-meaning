import re
from typing import Dict, Mapping, Optional, Tuple

from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon
from colors_of_meaning.resources import get_resource_path

DEFAULT_CONCRETENESS_RESOURCE = "concreteness_placeholder.tsv"
NEUTRAL_CONCRETENESS = 3.0
_WORD_PATTERN = re.compile(r"[a-z]+")


def parse_concreteness_value(value: str) -> Optional[float]:
    try:
        return float(value)
    except ValueError:
        return None


def mean_table_concreteness(scores: Mapping[str, float], text: str) -> float:
    known = [scores[token] for token in _WORD_PATTERN.findall(text.lower()) if token in scores]
    if not known:
        return NEUTRAL_CONCRETENESS
    return sum(known) / len(known)


class TsvConcretenessLexicon(ConcretenessLexicon):
    def __init__(self, resource_name: str = DEFAULT_CONCRETENESS_RESOURCE) -> None:
        self._scores = self._load_scores(resource_name)

    def score(self, text: str) -> float:
        return mean_table_concreteness(self._scores, text)

    @staticmethod
    def _load_scores(resource_name: str) -> Dict[str, float]:
        path = get_resource_path(resource_name)
        scores: Dict[str, float] = {}
        with open(path, "r", encoding="utf-8") as norms_file:
            for line in norms_file:
                entry = TsvConcretenessLexicon._parse_entry(line)
                if entry is not None:
                    scores[entry[0]] = entry[1]
        return scores

    @staticmethod
    def _parse_entry(line: str) -> Optional[Tuple[str, float]]:
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 2:
            return None
        value = parse_concreteness_value(fields[1])
        if value is None:
            return None
        return fields[0].lower(), value
