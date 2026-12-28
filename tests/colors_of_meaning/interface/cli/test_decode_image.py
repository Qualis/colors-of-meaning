import pickle
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import pytest

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.domain.service.document_image_renderer import DocumentImageRenderer
from colors_of_meaning.shared.synesthetic_config import DistanceConfig
from colors_of_meaning.interface.cli.decode_image import (
    DecodeImageArgs,
    _load_corpus,
    _print_summary,
    main,
)

MODULE = "colors_of_meaning.interface.cli.decode_image"


def _cosine_config(tmp_path: Path) -> str:
    config_path = tmp_path / "cosine.yaml"
    config_path.write_text("distance:\n  metric: cosine\n  smoothing_epsilon: 3.0e-7\n")
    return str(config_path)


def _run_decode_main(args: DecodeImageArgs) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            load_codebook=stack.enter_context(patch(f"{MODULE}.load_codebook")),
            load_corpus=stack.enter_context(patch(f"{MODULE}._load_corpus")),
            use_case_class=stack.enter_context(patch(f"{MODULE}.DecodeImageToDocumentUseCase", autospec=True)),
            create_distance_calculator=stack.enter_context(
                patch(
                    f"{MODULE}.create_distance_calculator",
                    return_value=create_autospec(DistanceCalculator, instance=True),
                )
            ),
        )
        stack.enter_context(
            patch(
                f"{MODULE}.PillowDocumentImageRenderer",
                return_value=create_autospec(DocumentImageRenderer, instance=True),
            )
        )
        stack.enter_context(patch(f"{MODULE}.CompareDocumentsUseCase"))
        stack.enter_context(patch("builtins.print"))
        document = ColoredDocument.from_color_sequence([0, 1], num_bins=8, document_id="decoded")
        patched.use_case_class.return_value.execute.return_value = (document, [("source_doc", 0.05)])
        main(args)
    return patched


class TestDecodeImageArgs:
    def test_should_default_k_to_5(self) -> None:
        assert DecodeImageArgs().k == 5

    def test_should_read_the_base_config_when_no_config_is_given(self) -> None:
        assert DecodeImageArgs().config == "configs/base.yaml"

    def test_should_default_codebook_name(self) -> None:
        assert DecodeImageArgs().codebook_name == "codebook_4096"


class TestLoadCorpus:
    def test_should_return_empty_when_no_path(self) -> None:
        assert _load_corpus("") == []

    def test_should_load_corpus_from_pickle(self, tmp_path: Path) -> None:
        corpus = [ColoredDocument.from_color_sequence([0, 1], num_bins=8, document_id="d0")]
        corpus_path = tmp_path / "corpus.pkl"
        corpus_path.write_bytes(pickle.dumps(corpus))  # nosemgrep

        assert _load_corpus(str(corpus_path)) == corpus


class TestPrintSummary:
    def test_should_print_recovered_cell_count(self, capsys: pytest.CaptureFixture[str]) -> None:
        document = ColoredDocument.from_color_sequence([0, 1, 2], num_bins=8, document_id="decoded")

        _print_summary(document, [])

        assert "Recovered 3 cells" in capsys.readouterr().out

    def test_should_print_nearest_neighbours(self, capsys: pytest.CaptureFixture[str]) -> None:
        document = ColoredDocument.from_color_sequence([0, 1, 2], num_bins=8, document_id="decoded")

        _print_summary(document, [("source_doc", 0.0512)])

        assert "source_doc" in capsys.readouterr().out


class TestDecodeImageMain:
    def test_should_decode_the_given_image_against_the_loaded_corpus_when_k_is_given(self) -> None:
        patched = _run_decode_main(DecodeImageArgs(image_path="page.png", encoded_documents="corpus.pkl", k=3))

        patched.load_corpus.assert_called_once_with("corpus.pkl")
        patched.use_case_class.return_value.execute.assert_called_once_with(
            "page.png", patched.load_codebook.return_value, patched.load_corpus.return_value, k=3
        )

    def test_should_load_the_named_codebook_when_a_codebook_name_is_given(self) -> None:
        patched = _run_decode_main(DecodeImageArgs(image_path="page.png", codebook_name="codebook_64"))

        patched.load_codebook.assert_called_once_with("codebook_64")

    def test_should_rank_with_the_distance_named_by_the_config_over_the_loaded_codebook(self, tmp_path: Path) -> None:
        patched = _run_decode_main(DecodeImageArgs(config=_cosine_config(tmp_path), image_path="page.png"))

        patched.create_distance_calculator.assert_called_once_with(
            "cosine", patched.load_codebook.return_value, DistanceConfig(metric="cosine", smoothing_epsilon=3e-7)
        )
