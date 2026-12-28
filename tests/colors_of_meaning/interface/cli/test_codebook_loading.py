import json
import os
import pickle  # nosec B403
import subprocess
import sys
from functools import partial
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import (
    FileColorCodebookRepository,
)
from colors_of_meaning.interface.cli.codebook_loading import (
    ArtifactCodebookSpec,
    GridCodebookSpec,
    LearnedCodebookSpec,
    build_codebook,
    codebook_artifact_exists,
    load_codebook,
    load_encoded_documents,
    load_text_lines,
    parse_codebook_spec,
    parse_codebook_specs,
)

MODULE = "colors_of_meaning.interface.cli.codebook_loading"


def _repository_rooted_at(base_path: Path) -> partial:
    return partial(FileColorCodebookRepository, base_path=str(base_path))


class TestLoadCodebook:
    def test_should_return_the_saved_codebook_when_the_artifact_exists(self, tmp_path: Path) -> None:
        codebook = ColorCodebook(colors=[LabColor(l=50.0, a=1.0, b=2.0)], num_bins=1)
        FileColorCodebookRepository(base_path=str(tmp_path)).save(codebook, "stored_codebook")

        with patch(f"{MODULE}.FileColorCodebookRepository", _repository_rooted_at(tmp_path)):
            loaded = load_codebook("stored_codebook")

        assert loaded.get_color(0) == LabColor(l=50.0, a=1.0, b=2.0)

    def test_should_raise_file_not_found_when_the_artifact_is_missing(self, tmp_path: Path) -> None:
        with patch(f"{MODULE}.FileColorCodebookRepository", _repository_rooted_at(tmp_path)):
            with pytest.raises(FileNotFoundError, match="Codebook not found: missing_codebook"):
                load_codebook("missing_codebook")


ENCODED_DOCUMENTS = [
    ColoredDocument.from_color_sequence([0, 1, 1], num_bins=4, document_id="first"),
    ColoredDocument(histogram=np.array([0.25, 0.25, 0.5, 0.0]), document_id="second"),
]


def _written_text(directory: Path, text: str) -> str:
    path = directory / "documents.txt"
    path.write_bytes(text.encode("utf-8"))
    return str(path)


LOAD_TEXT_LINES_PROBE = """
import codecs
import json
import locale
import sys

from colors_of_meaning.interface.cli.codebook_loading import load_text_lines

default_encoding = codecs.lookup(locale.getpreferredencoding(False)).name
print(json.dumps({"default_encoding_is_utf8": default_encoding == "utf-8", "lines": load_text_lines(sys.argv[1])}))
"""


def _ascii_locale_environment() -> dict:
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("LC_") and name not in {"LANG", "PYTHONWARNINGS", "PYTHONIOENCODING"}
    }
    return {**inherited, "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}


def _run_under_an_ascii_default_encoding(probe: str, path: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", probe, path],
        env=_ascii_locale_environment(),
        check=True,
        capture_output=True,
        text=True,
    )


class TestLoadTextLines:
    def test_should_return_each_non_blank_line_stripped_in_file_order_when_reading_a_text_file(
        self, tmp_path: Path
    ) -> None:
        path = _written_text(tmp_path, "  first document \n\n\t\nsecond document\n")

        assert load_text_lines(path) == ["first document", "second document"]

    def test_should_split_windows_and_old_mac_line_endings_when_reading_a_text_file(self, tmp_path: Path) -> None:
        path = _written_text(tmp_path, "first\r\nsecond\rthird")

        assert load_text_lines(path) == ["first", "second", "third"]

    def test_should_decode_utf8_when_the_default_text_encoding_is_not_utf8(self, tmp_path: Path) -> None:
        path = _written_text(tmp_path, "Caf\u00e9 cr\u00e8me \u2014 na\u00efve\n")

        completed = _run_under_an_ascii_default_encoding(LOAD_TEXT_LINES_PROBE, path)

        assert json.loads(completed.stdout) == {
            "default_encoding_is_utf8": False,
            "lines": ["Caf\u00e9 cr\u00e8me \u2014 na\u00efve"],
        }

    def test_should_raise_file_not_found_when_the_text_file_is_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_text_lines(str(tmp_path / "missing.txt"))


class TestLoadEncodedDocuments:
    def test_should_return_the_pickled_documents_in_order_when_reading_an_encoded_corpus(self, tmp_path: Path) -> None:
        path = tmp_path / "encoded.pkl"
        path.write_bytes(pickle.dumps(ENCODED_DOCUMENTS))  # nosemgrep

        assert load_encoded_documents(str(path)) == ENCODED_DOCUMENTS

    def test_should_raise_file_not_found_when_the_encoded_corpus_is_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_encoded_documents(str(tmp_path / "missing.pkl"))


def _saved_artifact(working_directory: Path, codebook_name: str) -> ColorCodebook:
    codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
    FileColorCodebookRepository(base_path=str(working_directory / "artifacts" / "codebooks")).save(
        codebook, codebook_name
    )
    return codebook


class TestParseCodebookSpec:
    @pytest.mark.parametrize(
        "text, spec",
        [
            ("grid1000=grid:10", GridCodebookSpec(label="grid1000", bins_per_dimension=10)),
            ("learned4096=learned:4096", LearnedCodebookSpec(label="learned4096", palette_size=4096)),
            ("shipped=codebook_4096", ArtifactCodebookSpec(label="shipped", codebook_name="codebook_4096")),
        ],
    )
    def test_should_read_the_label_and_the_source_when_parsing_each_spec_form(self, text: str, spec: object) -> None:
        assert parse_codebook_spec(text) == spec

    @pytest.mark.parametrize("text", ["grid:16", "=grid:16", "grid4096=", "grid4096"])
    def test_should_name_the_spec_forms_when_the_label_or_the_source_is_missing(self, text: str) -> None:
        with pytest.raises(ValueError, match="label=grid:<bins per axis>, label=learned:<palette size>"):
            parse_codebook_spec(text)

    def test_should_name_the_unknown_source_when_a_sized_spec_names_neither_grid_nor_learned(self) -> None:
        with pytest.raises(ValueError, match="Unknown codebook source 'uniform' in 'a=uniform:16'"):
            parse_codebook_spec("a=uniform:16")

    @pytest.mark.parametrize("text", ["a=grid:", "a=grid:ten", "a=learned:-4", "a=learned:1.5"])
    def test_should_ask_for_a_whole_number_when_the_size_is_not_one(self, text: str) -> None:
        with pytest.raises(ValueError, match="must be a whole number"):
            parse_codebook_spec(text)

    @pytest.mark.parametrize("text", ["coarse=grid:1", "coarse=grid:0"])
    def test_should_refuse_a_grid_below_two_bins_per_axis_when_parsing_a_grid_spec(self, text: str) -> None:
        with pytest.raises(ValueError, match="at least 2 bins per axis"):
            parse_codebook_spec(text)

    def test_should_accept_a_grid_of_two_bins_per_axis_when_parsing_a_grid_spec(self) -> None:
        assert parse_codebook_spec("coarse=grid:2") == GridCodebookSpec(label="coarse", bins_per_dimension=2)

    @pytest.mark.parametrize("text", ["tiny=learned:1", "tiny=learned:0"])
    def test_should_refuse_a_learned_palette_below_two_colours_when_parsing_a_learned_spec(self, text: str) -> None:
        with pytest.raises(ValueError, match="at least 2 colours"):
            parse_codebook_spec(text)


class TestParseCodebookSpecs:
    def test_should_keep_the_given_order_when_every_spec_is_valid(self) -> None:
        specs = parse_codebook_specs(["b=grid:16", "a=learned:1000"])

        assert specs == [
            GridCodebookSpec(label="b", bins_per_dimension=16),
            LearnedCodebookSpec(label="a", palette_size=1000),
        ]

    def test_should_name_each_repeated_label_when_two_specs_share_a_label(self) -> None:
        with pytest.raises(ValueError, match="Codebook labels must be unique; repeated: a, b"):
            parse_codebook_specs(["b=grid:16", "a=grid:10", "a=learned:64", "b=learned:8"])

    def test_should_name_the_missing_artifacts_when_no_codebook_is_saved_under_their_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        with pytest.raises(FileNotFoundError, match="Codebook not found: codebook_a, codebook_b"):
            parse_codebook_specs(["a=codebook_a", "grid=grid:16", "b=codebook_b"])

    def test_should_create_no_codebook_directory_when_checking_a_missing_artifact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        with pytest.raises(FileNotFoundError):
            parse_codebook_specs(["a=codebook_a"])

        assert list(tmp_path.iterdir()) == []

    def test_should_accept_an_artifact_spec_when_its_codebook_is_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _saved_artifact(tmp_path, "codebook_a")

        assert parse_codebook_specs(["a=codebook_a"]) == [ArtifactCodebookSpec(label="a", codebook_name="codebook_a")]


class TestCodebookArtifactExists:
    def test_should_find_a_codebook_saved_under_the_artifact_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _saved_artifact(tmp_path, "codebook_a")

        assert codebook_artifact_exists("codebook_a") is True

    def test_should_find_a_codebook_named_with_its_pickle_suffix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _saved_artifact(tmp_path, "codebook_a")

        assert codebook_artifact_exists("codebook_a.pkl") is True

    def test_should_report_a_missing_codebook_without_creating_the_artifact_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        assert (codebook_artifact_exists("codebook_a"), list(tmp_path.iterdir())) == (False, [])


class TestBuildCodebook:
    def test_should_build_the_uniform_grid_of_the_given_resolution_when_the_spec_is_a_grid(self) -> None:
        fit_learned_palette = Mock()

        codebook = build_codebook(GridCodebookSpec(label="grid", bins_per_dimension=10), fit_learned_palette)

        assert (codebook, fit_learned_palette.mock_calls) == (
            ColorCodebook.create_uniform_grid(bins_per_dimension=10),
            [],
        )

    def test_should_fit_a_palette_of_the_given_size_when_the_spec_is_learned(self) -> None:
        fitted = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        fit_learned_palette = Mock(return_value=fitted)

        codebook = build_codebook(LearnedCodebookSpec(label="learned", palette_size=8), fit_learned_palette)

        assert (codebook, fit_learned_palette.call_args_list) == (fitted, [call(8)])

    def test_should_load_the_saved_codebook_when_the_spec_names_an_artifact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        saved = _saved_artifact(tmp_path, "codebook_a")
        fit_learned_palette = Mock()

        codebook = build_codebook(ArtifactCodebookSpec(label="a", codebook_name="codebook_a"), fit_learned_palette)

        assert (codebook, fit_learned_palette.mock_calls) == (saved, [])
