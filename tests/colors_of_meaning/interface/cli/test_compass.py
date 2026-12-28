import shlex
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import List, Optional
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tyro

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.narrative_arc import ArcPoint, NarrativeArc, NarrativeBeat
from colors_of_meaning.interface.cli.compass import (
    CompassArgs,
    _beat_rows,
    _build_mapper,
    _build_use_case,
    _drift_cell,
    _log_startup,
    _provenance_line,
    _print_table,
    _read_outline,
    _report_lines,
    _reproduce_command,
    _title_or_placeholder,
    _write_report,
    main,
)

from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.compass"
_LONG_BLOCK = "The travellers cross the river at first light and the mountains close in behind them. " * 3


def _config(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


def _arc(coherence: List[float]) -> NarrativeArc:
    points = [
        ArcPoint(
            beat=NarrativeBeat(index=index, title="" if index == 0 else f"Chapter {index}", text="prose"),
            colour=LabColor(l=50.0, a=10.0, b=5.0),
            histogram=ColoredDocument(histogram=np.full(4, 0.25, dtype=np.float64)),
        )
        for index in range(len(coherence))
    ]
    return NarrativeArc(points=points, drift_series=[0.5] * (len(points) - 1), coherence_series=coherence)


def _printed_lines(print_mock: Mock) -> List[str]:
    return [str(call.args[0]) for call in print_mock.call_args_list if call.args]


class TestCompassArgs:
    def test_should_exit_with_a_usage_error_when_the_retired_metric_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(CompassArgs, args=["--metric", "exact"])

        assert exited.value.code == 2


class TestReadOutline:
    def test_should_parse_beats_from_an_outline_file(self, tmp_path: Path) -> None:
        outline = tmp_path / "story.md"
        outline.write_text(f"## One\n\n{_LONG_BLOCK}\n\n## Two\n\n{_LONG_BLOCK}\n")

        beats = _read_outline(str(outline), min_beat_chars=50)

        assert len(beats) == 2


class TestBuildMapper:
    def test_should_load_weights_from_the_model_path(self) -> None:
        with patch(f"{MODULE}.create_color_mapper"):
            mapper = _build_mapper(CompassArgs(model_path="m.pth"), _config())

        mapper.load_weights.assert_called_once_with("m.pth")

    def test_should_select_the_unconstrained_mapper_for_plain(self) -> None:
        with patch(f"{MODULE}.create_color_mapper") as factory:
            _build_mapper(CompassArgs(mapper="plain"), _config())

        assert factory.call_args.args[0] == "unconstrained"

    def test_should_select_the_structured_mapper_for_structured(self) -> None:
        with patch(f"{MODULE}.create_color_mapper") as factory:
            _build_mapper(CompassArgs(mapper="structured"), _config())

        assert factory.call_args.args[0] == "structured"


class TestBuildUseCase:
    def test_should_measure_drift_with_the_requested_distance_over_the_loaded_codebook_when_building_the_use_case(
        self,
    ) -> None:
        config = _config(**{"distance.metric": "jensen_shannon"})
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter"))
            stack.enter_context(patch(f"{MODULE}._build_mapper"))
            stack.enter_context(patch(f"{MODULE}.AnalyzeNarrativeArcUseCase"))
            load_codebook = stack.enter_context(patch(f"{MODULE}.load_codebook"))
            distance_factory = stack.enter_context(patch(f"{MODULE}.create_distance_calculator"))
            _build_use_case(CompassArgs(), config)

        distance_factory.assert_called_once_with("jensen_shannon", load_codebook.return_value, config.distance)

    def test_should_assemble_the_use_case_from_collaborators(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter"))
            stack.enter_context(patch(f"{MODULE}._build_mapper"))
            stack.enter_context(patch(f"{MODULE}.load_codebook"))
            stack.enter_context(patch(f"{MODULE}.create_distance_calculator"))
            use_case_class = stack.enter_context(patch(f"{MODULE}.AnalyzeNarrativeArcUseCase"))
            use_case = _build_use_case(CompassArgs(), _config())

        assert use_case is use_case_class.return_value


class TestReporting:
    def test_should_fall_back_to_a_placeholder_title_when_empty(self) -> None:
        assert _title_or_placeholder(NarrativeBeat(index=0, title="", text="x")) == "Beat 1"

    def test_should_use_the_beat_title_when_present(self) -> None:
        assert _title_or_placeholder(NarrativeBeat(index=1, title="Climax", text="x")) == "Climax"

    def test_should_render_a_drift_value_for_non_final_beats(self) -> None:
        assert _drift_cell(_arc([1.0, 2.0]), 0) == "0.5000"

    def test_should_render_not_available_for_the_final_beat_drift(self) -> None:
        assert _drift_cell(_arc([1.0, 2.0]), 1) == "n/a"

    def test_should_mark_a_beat_above_threshold_as_flagged(self) -> None:
        rows = _beat_rows(_arc([10.0, 40.0, 5.0]), threshold=25.0)

        assert rows[3].endswith("| yes |")

    def test_should_mark_a_beat_below_threshold_as_not_flagged(self) -> None:
        rows = _beat_rows(_arc([10.0, 40.0, 5.0]), threshold=25.0)

        assert rows[2].endswith("| no |")

    def test_should_record_numpy_in_provenance(self) -> None:
        assert "numpy" in _provenance_line()

    def test_should_emit_the_outline_in_the_reproduce_command(self) -> None:
        assert "--outline story.md" in _reproduce_command(CompassArgs(outline="story.md"))

    def test_should_parse_back_to_the_same_arguments_when_reading_the_reproduce_command(self) -> None:
        args = CompassArgs(distance="jensen_shannon")
        flags = shlex.split(_reproduce_command(args).split(" -- ", 1)[1])

        assert tyro.cli(CompassArgs, args=flags) == args

    def test_should_name_the_distance_beside_the_threshold_when_describing_the_flagged_beats(self) -> None:
        text = "\n".join(_report_lines(CompassArgs(distance="jensen_shannon"), _arc([1.0, 2.0])))

        assert "threshold (25, metric: jensen_shannon)" in text

    def test_should_log_the_distance_when_starting(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("INFO", logger=MODULE):
            _log_startup(CompassArgs(distance="cosine"), _config(), "correlation", 2)

        assert vars(caplog.records[0])["distance"] == "cosine"

    def test_should_write_the_report_with_the_compass_heading(self, tmp_path: Path) -> None:
        output_path = tmp_path / "story_compass.md"

        _write_report(CompassArgs(output_path=str(output_path)), _arc([1.0, 2.0]))

        assert "Narrative color compass" in output_path.read_text()

    def test_should_point_to_the_interpretability_report_when_describing_the_axes(self) -> None:
        text = "\n".join(_report_lines(CompassArgs(), _arc([1.0, 2.0])))

        assert "`reports/interpretability.md`" in text

    def test_should_not_assert_axis_meanings_when_describing_the_axes(self) -> None:
        text = " ".join(_report_lines(CompassArgs(), _arc([1.0, 2.0])))

        assert "tracks sentiment" not in text and "tracks topic" not in text

    def test_should_print_beat_rows(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_table(CompassArgs(), _arc([1.0, 2.0]))

        assert any(line.startswith("| beat | title") for line in _printed_lines(print_mock))


def _compass_args(tmp_path: Path, outline_text: str) -> CompassArgs:
    outline = tmp_path / "story.md"
    outline.write_text(outline_text)
    return CompassArgs(
        outline=str(outline),
        output_path=str(tmp_path / "story_compass.md"),
        figure_path=str(tmp_path / "story_compass.png"),
    )


def _use_case_builder_under_main(args: CompassArgs, arc: NarrativeArc, config: SynestheticConfig) -> Mock:
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = config
        build_use_case = stack.enter_context(patch(f"{MODULE}._build_use_case"))
        build_use_case.return_value.execute.return_value = arc
        stack.enter_context(patch(f"{MODULE}._render_figure"))
        stack.enter_context(patch("builtins.print"))
        main(args)
    return build_use_case


def _run_main(tmp_path: Path, arc: NarrativeArc, outline_text: str, config: Optional[SynestheticConfig] = None) -> Path:
    args = _compass_args(tmp_path, outline_text)
    _use_case_builder_under_main(args, arc, _config() if config is None else config)
    return Path(args.output_path)


class TestCompassMain:
    def test_should_write_the_report_file(self, tmp_path: Path) -> None:
        output_path = _run_main(tmp_path, _arc([1.0, 2.0]), f"## One\n\n{_LONG_BLOCK}\n\n## Two\n\n{_LONG_BLOCK}\n")

        assert output_path.exists()

    def test_should_measure_with_the_configured_distance_when_the_flag_is_omitted(self, tmp_path: Path) -> None:
        output_path = _run_main(
            tmp_path,
            _arc([1.0, 2.0]),
            f"## One\n\n{_LONG_BLOCK}\n\n## Two\n\n{_LONG_BLOCK}\n",
            _config(**{"distance.metric": "jensen_shannon"}),
        )

        assert "metric: jensen_shannon" in output_path.read_text()

    def test_should_measure_with_the_given_distance_over_the_configured_one_when_the_flag_is_given(
        self, tmp_path: Path
    ) -> None:
        args = replace(
            _compass_args(tmp_path, f"## One\n\n{_LONG_BLOCK}\n\n## Two\n\n{_LONG_BLOCK}\n"), distance="cosine"
        )

        build_use_case = _use_case_builder_under_main(
            args, _arc([1.0, 2.0]), _config(**{"distance.metric": "jensen_shannon"})
        )

        assert build_use_case.call_args.args[1] == _config(**{"distance.metric": "cosine"})

    def test_should_render_the_figure_to_the_figure_path(self, tmp_path: Path) -> None:
        outline = tmp_path / "story.md"
        outline.write_text(f"## One\n\n{_LONG_BLOCK}\n\n## Two\n\n{_LONG_BLOCK}\n")
        arc = _arc([1.0, 2.0])
        args = CompassArgs(
            outline=str(outline),
            output_path=str(tmp_path / "r.md"),
            figure_path=str(tmp_path / "r.png"),
        )
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
            use_case = Mock()
            use_case.execute.return_value = arc
            stack.enter_context(patch(f"{MODULE}._build_use_case")).return_value = use_case
            renderer = stack.enter_context(patch(f"{MODULE}.MatplotlibFigureRenderer"))
            stack.enter_context(patch("builtins.print"))
            main(args)

        renderer.return_value.render_narrative_arc.assert_called_once_with(arc, str(tmp_path / "r.png"))

    def test_should_raise_when_the_outline_has_no_qualifying_beats(self, tmp_path: Path) -> None:
        outline = tmp_path / "empty.md"
        outline.write_text("## Tiny\n\ntoo short\n")
        args = CompassArgs(outline=str(outline), min_beat_chars=200)
        with patch(f"{MODULE}.SynestheticConfig", **{"from_yaml.return_value": _config()}), patch("builtins.print"):
            with pytest.raises(ValueError, match="No beats parsed"):
                main(args)
