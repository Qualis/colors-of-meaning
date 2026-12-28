from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch, mock_open

import numpy as np
import pytest

from colors_of_meaning.interface.cli.compare import main, CompareArgs
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.compare"


def _run_compare(metric: str, tmp_path: Path) -> SimpleNamespace:
    config = SynestheticConfig().with_overrides({"distance.metric": metric})
    documents = [
        ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64), document_id="doc1"),
        ColoredDocument(histogram=np.array([0.3, 0.7], dtype=np.float64), document_id="doc2"),
    ]
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig.from_yaml", return_value=config))
        stack.enter_context(patch("builtins.open", new_callable=mock_open))
        stack.enter_context(patch(f"{MODULE}.pickle.load", return_value=documents))
        patched = SimpleNamespace(
            config=config,
            load_codebook=stack.enter_context(patch(f"{MODULE}.load_codebook")),
            create_distance_calculator=stack.enter_context(patch(f"{MODULE}.create_distance_calculator")),
            CompareDocumentsUseCase=stack.enter_context(patch(f"{MODULE}.CompareDocumentsUseCase")),
            print=stack.enter_context(patch("builtins.print")),
        )
        patched.CompareDocumentsUseCase.return_value.find_nearest_neighbors.return_value = [("doc2", 0.5)]
        main(CompareArgs(config=str(tmp_path / "config.yaml"), encoded_documents=str(tmp_path / "encoded.pkl")))
    return patched


class TestCompareCLI:
    @pytest.mark.parametrize("metric", ["wasserstein", "sinkhorn", "jensen_shannon", "cosine"])
    def test_should_rank_with_the_configured_distance_over_the_default_codebook(
        self, metric: str, tmp_path: Path
    ) -> None:
        compared = _run_compare(metric, tmp_path)

        compared.create_distance_calculator.assert_called_once_with(
            metric, compared.load_codebook.return_value, compared.config.distance
        )

    def test_should_load_the_default_codebook_when_building_the_distance(self, tmp_path: Path) -> None:
        compared = _run_compare("jensen_shannon", tmp_path)

        compared.load_codebook.assert_called_once_with("codebook_4096")

    def test_should_compare_the_query_with_the_built_distance(self, tmp_path: Path) -> None:
        compared = _run_compare("wasserstein", tmp_path)

        compared.CompareDocumentsUseCase.assert_called_once_with(compared.create_distance_calculator.return_value)

    def test_should_print_each_neighbour_with_its_distance(self, tmp_path: Path) -> None:
        compared = _run_compare("wasserstein", tmp_path)

        compared.print.assert_any_call("1. doc2: distance = 0.5000")

    @patch("colors_of_meaning.interface.cli.compare.SynestheticConfig")
    @patch("builtins.open", new_callable=mock_open)
    @patch("colors_of_meaning.interface.cli.compare.pickle")
    def test_should_raise_error_when_query_index_out_of_range(
        self,
        mock_pickle: Mock,
        mock_file: Mock,
        mock_config_class: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config_class.from_yaml.return_value = SynestheticConfig()

        doc1 = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        mock_pickle.load.return_value = [doc1]

        args = CompareArgs(
            config=str(tmp_path / "config.yaml"),
            encoded_documents=str(tmp_path / "encoded.pkl"),
            query_index=5,
        )

        try:
            main(args)
            raise AssertionError("Should have raised ValueError")
        except ValueError as e:
            assert "out of range" in str(e)
