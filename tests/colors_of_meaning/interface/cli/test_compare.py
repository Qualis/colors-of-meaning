import pickle
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import numpy as np
import pytest

from colors_of_meaning.interface.cli.compare import main, CompareArgs
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.compare"
ENCODED_DOCUMENTS = [
    ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="doc1"),
    ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="doc2"),
]


def _encoded_corpus(tmp_path: Path, documents: List[ColoredDocument]) -> str:
    corpus_path = tmp_path / "encoded.pkl"
    corpus_path.write_bytes(pickle.dumps(documents))  # nosemgrep
    return str(corpus_path)


def _run_compare(tmp_path: Path, metric: str = "wasserstein", **overrides: object) -> SimpleNamespace:
    config = SynestheticConfig().with_overrides({"distance.metric": metric})
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig.from_yaml", return_value=config))
        patched = SimpleNamespace(
            config=config,
            load_codebook=stack.enter_context(patch(f"{MODULE}.load_codebook")),
            create_distance_calculator=stack.enter_context(patch(f"{MODULE}.create_distance_calculator")),
            CompareDocumentsUseCase=stack.enter_context(patch(f"{MODULE}.CompareDocumentsUseCase")),
            print=stack.enter_context(patch("builtins.print")),
        )
        patched.CompareDocumentsUseCase.return_value.find_nearest_neighbors.return_value = [("doc2", 0.5)]
        main(
            CompareArgs(
                config=str(tmp_path / "config.yaml"),
                encoded_documents=_encoded_corpus(tmp_path, ENCODED_DOCUMENTS),
                **overrides,
            )
        )
    return patched


class TestCompareCLI:
    @pytest.mark.parametrize("metric", ["wasserstein", "sinkhorn", "jensen_shannon", "cosine"])
    def test_should_rank_with_the_configured_distance_over_the_loaded_codebook(
        self, metric: str, tmp_path: Path
    ) -> None:
        compared = _run_compare(tmp_path, metric)

        compared.create_distance_calculator.assert_called_once_with(
            metric, compared.load_codebook.return_value, compared.config.distance
        )

    def test_should_load_the_default_codebook_when_no_codebook_is_named(self, tmp_path: Path) -> None:
        compared = _run_compare(tmp_path)

        compared.load_codebook.assert_called_once_with(DEFAULT_CODEBOOK_NAME)

    def test_should_load_the_named_codebook_when_a_codebook_is_named(self, tmp_path: Path) -> None:
        compared = _run_compare(tmp_path, codebook_name="codebook_documents_valsel")

        compared.load_codebook.assert_called_once_with("codebook_documents_valsel")

    def test_should_compare_the_query_with_the_built_distance(self, tmp_path: Path) -> None:
        compared = _run_compare(tmp_path)

        compared.CompareDocumentsUseCase.assert_called_once_with(compared.create_distance_calculator.return_value)

    def test_should_rank_the_indexed_query_against_every_encoded_document(self, tmp_path: Path) -> None:
        compared = _run_compare(tmp_path, query_index=1, k=3)

        compared.CompareDocumentsUseCase.return_value.find_nearest_neighbors.assert_called_once_with(
            ENCODED_DOCUMENTS[1], ENCODED_DOCUMENTS, k=3
        )

    def test_should_print_each_neighbour_with_its_distance(self, tmp_path: Path) -> None:
        compared = _run_compare(tmp_path)

        compared.print.assert_any_call("1. doc2: distance = 0.5000")

    def test_should_raise_error_when_query_index_out_of_range(self, tmp_path: Path) -> None:
        args = CompareArgs(
            config=str(tmp_path / "config.yaml"),
            encoded_documents=_encoded_corpus(tmp_path, ENCODED_DOCUMENTS[:1]),
            query_index=5,
        )

        with patch(f"{MODULE}.SynestheticConfig.from_yaml", return_value=SynestheticConfig()):
            with pytest.raises(ValueError, match="Query index 5 out of range"):
                main(args)
