import json
import os
import pickle  # nosec B403
import subprocess
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import (
    FileColorCodebookRepository,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook, load_encoded_documents, load_text_lines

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
