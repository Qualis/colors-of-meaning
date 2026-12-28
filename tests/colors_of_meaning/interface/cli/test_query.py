import pickle
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from colors_of_meaning.interface.cli.query import main, QueryArgs, _parse_palette
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.shared.synesthetic_config import DistanceConfig

MODULE = "colors_of_meaning.interface.cli.query"


def _cosine_config(tmp_path: Path) -> str:
    config_path = tmp_path / "cosine.yaml"
    config_path.write_text("distance:\n  metric: cosine\n  smoothing_epsilon: 3.0e-7\n")
    return str(config_path)


def _run_query(tmp_path: Path) -> SimpleNamespace:
    corpus_path = tmp_path / "corpus.pkl"
    corpus_path.write_bytes(pickle.dumps([]))  # nosemgrep
    with ExitStack() as stack:
        stack.enter_context(patch("builtins.print"))
        patched = SimpleNamespace(
            load_codebook=stack.enter_context(patch(f"{MODULE}.load_codebook", return_value=Mock(num_bins=8))),
            create_distance_calculator=stack.enter_context(patch(f"{MODULE}.create_distance_calculator")),
            CompareDocumentsUseCase=stack.enter_context(patch(f"{MODULE}.CompareDocumentsUseCase")),
            QueryByPaletteUseCase=stack.enter_context(patch(f"{MODULE}.QueryByPaletteUseCase")),
        )
        patched.QueryByPaletteUseCase.return_value.execute.return_value = [("doc_1", 0.5)]
        main(QueryArgs(config=_cosine_config(tmp_path), encoded_documents=str(corpus_path)))
    return patched


class TestParsePalette:
    def test_should_parse_single_color(self) -> None:
        json_str = '[{"l": 50, "a": 10, "b": -20, "weight": 1.0}]'

        palette = _parse_palette(json_str)

        assert len(palette) == 1

    def test_should_parse_color_values(self) -> None:
        json_str = '[{"l": 50, "a": 10, "b": -20, "weight": 1.0}]'

        palette = _parse_palette(json_str)
        color, weight = palette[0]

        assert isinstance(color, LabColor)
        assert color.l == 50.0

    def test_should_parse_weight(self) -> None:
        json_str = '[{"l": 50, "a": 10, "b": -20, "weight": 2.5}]'

        palette = _parse_palette(json_str)
        _, weight = palette[0]

        assert weight == 2.5

    def test_should_default_weight_to_one(self) -> None:
        json_str = '[{"l": 50, "a": 10, "b": -20}]'

        palette = _parse_palette(json_str)
        _, weight = palette[0]

        assert weight == 1.0

    def test_should_parse_multiple_colors(self) -> None:
        json_str = '[{"l": 50, "a": 0, "b": 0, "weight": 1.0}, {"l": 75, "a": 10, "b": -10, "weight": 0.5}]'

        palette = _parse_palette(json_str)

        assert len(palette) == 2


class TestQueryCLI:
    def test_should_rank_with_the_distance_named_by_the_config_over_the_loaded_codebook(self, tmp_path: Path) -> None:
        patched = _run_query(tmp_path)

        patched.create_distance_calculator.assert_called_once_with(
            "cosine", patched.load_codebook.return_value, DistanceConfig(metric="cosine", smoothing_epsilon=3e-7)
        )

    def test_should_compare_the_palette_with_the_built_distance(self, tmp_path: Path) -> None:
        patched = _run_query(tmp_path)

        patched.CompareDocumentsUseCase.assert_called_once_with(
            distance_calculator=patched.create_distance_calculator.return_value
        )

    def test_should_read_the_base_config_when_no_config_is_given(self) -> None:
        assert QueryArgs().config == "configs/base.yaml"
