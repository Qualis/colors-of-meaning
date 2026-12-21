from pathlib import Path

import pytest

from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon
from colors_of_meaning.infrastructure.ml.glasgow_concreteness_lexicon import GlasgowConcretenessLexicon
from colors_of_meaning.infrastructure.ml.tsv_concreteness_lexicon import NEUTRAL_CONCRETENESS

GLASGOW_HEADER = (
    "Words,Length,AROU,,,VAL,,,DOM,,,CNC,,,IMAG,,,FAM,,,AOA,,,SIZE,,,GEND,,\r\n"
    ",,M,SD,N,M,SD,N,M,SD,N,M,SD,N,M,SD,N,M,SD,N,M,SD,N,M,SD,N,M,SD,N\r\n"
)


def _glasgow_row(word: str, concreteness: str) -> str:
    leading = ["5", "4.0", "1.0", "30", "5.0", "1.0", "30", "5.0", "1.0", "30"]
    trailing = ["1.0", "30"] + ["4.0", "1.0", "30"] * 5
    return ",".join([word, *leading, concreteness, *trailing]) + "\r\n"


def _write_norms(tmp_path: Path, *rows: str) -> str:
    norms = tmp_path / "glasgow_norms.csv"
    norms.write_text(GLASGOW_HEADER + "".join(rows), encoding="utf-8", newline="")
    return str(norms)


def _lexicon(tmp_path: Path, *rows: str) -> GlasgowConcretenessLexicon:
    return GlasgowConcretenessLexicon(_write_norms(tmp_path, *rows))


class TestGlasgowConcretenessLexicon:
    def test_should_be_a_concreteness_lexicon_when_constructed(self, tmp_path: Path) -> None:
        assert isinstance(_lexicon(tmp_path, _glasgow_row("rock", "7.000")), ConcretenessLexicon)

    def test_should_rescale_the_top_of_the_seven_point_scale_to_five_when_scoring(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("rock", "7.000")).score("rock") == 5.0

    def test_should_rescale_the_bottom_of_the_seven_point_scale_to_one_when_scoring(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("hope", "1.000")).score("hope") == 1.0

    def test_should_rescale_the_midpoint_linearly_when_scoring(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("table", "4.000")).score("table") == pytest.approx(3.0)

    def test_should_skip_the_first_two_rows_when_they_would_parse_as_entries(self, tmp_path: Path) -> None:
        norms = tmp_path / "glasgow_norms.csv"
        rows = [_glasgow_row("first", "7.000"), _glasgow_row("second", "7.000"), _glasgow_row("rock", "7.000")]
        norms.write_text("".join(rows), encoding="utf-8", newline="")

        assert len(GlasgowConcretenessLexicon(str(norms))) == 1

    def test_should_skip_sense_disambiguated_entries_when_loading(self, tmp_path: Path) -> None:
        lexicon = _lexicon(tmp_path, _glasgow_row("bank (money)", "7.000"), _glasgow_row("bank", "1.000"))

        assert lexicon.score("bank") == 1.0

    def test_should_lowercase_published_words_when_loading(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("Paris", "7.000")).score("paris") == 5.0

    def test_should_lowercase_text_when_scoring(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("rock", "7.000")).score("ROCK") == 5.0

    def test_should_skip_rows_whose_concreteness_does_not_parse_when_loading(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("rock", "n/a")).score("rock") == NEUTRAL_CONCRETENESS

    def test_should_skip_rows_without_a_concreteness_column_when_loading(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, "rock,4\r\n").score("rock") == NEUTRAL_CONCRETENESS

    def test_should_skip_rows_without_a_word_when_loading(self, tmp_path: Path) -> None:
        assert len(_lexicon(tmp_path, _glasgow_row(" ", "7.000"))) == 0

    def test_should_average_matched_words_when_text_mixes_concrete_and_abstract_words(self, tmp_path: Path) -> None:
        lexicon = _lexicon(tmp_path, _glasgow_row("rock", "7.000"), _glasgow_row("hope", "1.000"))

        assert lexicon.score("a rock of hope") == 3.0

    def test_should_return_neutral_score_when_no_word_is_in_the_norms(self, tmp_path: Path) -> None:
        assert _lexicon(tmp_path, _glasgow_row("rock", "7.000")).score("absent words") == NEUTRAL_CONCRETENESS

    def test_should_count_loaded_words_when_measuring_its_size(self, tmp_path: Path) -> None:
        lexicon = _lexicon(tmp_path, _glasgow_row("rock", "7.000"), _glasgow_row("bank (money)", "7.000"))

        assert len(lexicon) == 1
