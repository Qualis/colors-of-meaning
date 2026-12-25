from pathlib import Path
from unittest.mock import patch

from colors_of_meaning.infrastructure.ml.tsv_concreteness_lexicon import (
    DEFAULT_CONCRETENESS_RESOURCE,
    TsvConcretenessLexicon,
    NEUTRAL_CONCRETENESS,
    mean_table_concreteness,
)

_RESOLVER = "colors_of_meaning.infrastructure.ml.tsv_concreteness_lexicon.get_resource_path"


def _write_fixture(tmp_path: Path) -> str:
    fixture = tmp_path / "norms.tsv"
    fixture.write_text("alpha\t5.0\nbeta\t1.0\ngamma\t3.0\n")
    return str(fixture)


class TestTsvConcretenessLexicon:
    def test_should_resolve_the_named_resource_when_a_resource_name_is_given(self, tmp_path: Path) -> None:
        fixture_path = _write_fixture(tmp_path)

        with patch(_RESOLVER, return_value=fixture_path) as mock_resolve:
            TsvConcretenessLexicon("glasgow_norms.tsv")

        mock_resolve.assert_called_once_with("glasgow_norms.tsv")

    def test_should_load_every_norm_of_the_resolved_file_when_constructed(self, tmp_path: Path) -> None:
        fixture = tmp_path / "norms.tsv"
        fixture.write_text("alpha\t5.0\nbeta\t1.0\ngamma\t4.25\n")

        with patch(_RESOLVER, return_value=str(fixture)):
            lexicon = TsvConcretenessLexicon()

        assert [lexicon.score(word) for word in ("alpha", "beta", "gamma")] == [5.0, 1.0, 4.25]

    def test_should_average_in_lexicon_token_scores_when_scoring_text(self, tmp_path: Path) -> None:
        fixture_path = _write_fixture(tmp_path)

        with patch(_RESOLVER, return_value=fixture_path):
            lexicon = TsvConcretenessLexicon()

        assert lexicon.score("alpha beta") == 3.0

    def test_should_lowercase_tokens_when_scoring_text(self, tmp_path: Path) -> None:
        fixture_path = _write_fixture(tmp_path)

        with patch(_RESOLVER, return_value=fixture_path):
            lexicon = TsvConcretenessLexicon()

        assert lexicon.score("ALPHA") == 5.0

    def test_should_return_neutral_score_when_all_tokens_are_unknown(self, tmp_path: Path) -> None:
        fixture_path = _write_fixture(tmp_path)

        with patch(_RESOLVER, return_value=fixture_path):
            lexicon = TsvConcretenessLexicon()

        assert lexicon.score("missingtoken otherword") == NEUTRAL_CONCRETENESS

    def test_should_skip_header_and_blank_lines_when_loading_norms(self, tmp_path: Path) -> None:
        fixture = tmp_path / "norms.tsv"
        fixture.write_text("Word\tConc.M\nalpha\t5.0\n\nbeta\t1.0\n")

        with patch(_RESOLVER, return_value=str(fixture)):
            lexicon = TsvConcretenessLexicon()

        assert lexicon.score("alpha") == 5.0

    def test_should_resolve_the_bundled_placeholder_when_no_resource_is_named(self, tmp_path: Path) -> None:
        fixture_path = _write_fixture(tmp_path)

        with patch(_RESOLVER, return_value=fixture_path) as mock_resolve:
            TsvConcretenessLexicon()

        mock_resolve.assert_called_once_with("concreteness_placeholder.tsv")

    def test_should_name_the_placeholder_when_no_resource_is_given(self) -> None:
        assert DEFAULT_CONCRETENESS_RESOURCE == "concreteness_placeholder.tsv"

    def test_should_score_the_bundled_placeholder_when_constructed_without_a_resource(self) -> None:
        assert TsvConcretenessLexicon().score("house idea") != NEUTRAL_CONCRETENESS


class TestMeanTableConcreteness:
    def test_should_average_matched_words_when_text_has_table_words(self) -> None:
        assert mean_table_concreteness({"rock": 5.0, "hope": 2.0}, "Rock and hope.") == 3.5

    def test_should_count_repeated_words_each_time_when_text_repeats_them(self) -> None:
        assert mean_table_concreteness({"rock": 5.0, "hope": 2.0}, "rock rock hope") == 4.0

    def test_should_return_neutral_score_when_no_word_matches(self) -> None:
        assert mean_table_concreteness({"rock": 5.0}, "nothing here") == NEUTRAL_CONCRETENESS

    def test_should_match_only_letter_runs_when_text_has_hyphens(self) -> None:
        assert mean_table_concreteness({"yo-yo": 5.0, "yo": 2.0}, "a yo-yo") == 2.0
