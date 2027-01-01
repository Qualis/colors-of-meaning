import configparser
import logging
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tyro
from assertpy import assert_that

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.generated_book import (
    GeneratedBook,
    GeneratedChapter,
    GenerationFailure,
    GenerationMetadata,
    TokenUsage,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.text_generator import GenerationError
from colors_of_meaning.domain.model.narrative_arc import ArcPoint, NarrativeArc, NarrativeBeat
from colors_of_meaning.interface.cli.generate import (
    GenerateArgs,
    _arc_report_lines,
    _arc_rows,
    _build_mapper,
    _build_narrative_arc_analyzer,
    _build_use_case,
    _print_summary,
    _read_summary,
    _slugify,
    _strip_leading_heading,
    _write_book,
    _write_chapter,
    main,
)
from colors_of_meaning.shared.correlation_id import correlation_id_scope
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.generate"
TOX_FILE = Path(__file__).resolve().parents[4] / "tox.ini"
SDK_CREDENTIAL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_WORKSPACE_ID",
    "ANTHROPIC_SCOPE",
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _config(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


def _arc(beat_count: int) -> NarrativeArc:
    points = [
        ArcPoint(
            beat=NarrativeBeat(index=index, title=f"Beat {index}", text="prose"),
            colour=LabColor(l=50.0, a=10.0, b=5.0),
            histogram=ColoredDocument(histogram=np.full(4, 0.25, dtype=np.float64)),
        )
        for index in range(beat_count)
    ]
    return NarrativeArc(points=points, drift_series=[0.5] * (beat_count - 1), coherence_series=[1.0] * beat_count)


_SMALL_USAGE = TokenUsage(10, 20)
_NO_CREDENTIALS_REASON = "no Anthropic credentials: run `ant auth login`, or set ANTHROPIC_API_KEY"


def _book(flagged: Optional[List[int]] = None, tokens: TokenUsage = _SMALL_USAGE) -> GeneratedBook:
    chapters = [
        GeneratedChapter(brief=BeatBrief(index=index, title=f"Beat {index}", synopsis="s"), prose=f"Prose {index}.")
        for index in range(2)
    ]
    metadata = GenerationMetadata(total_tokens=tokens, total_retries=1, flagged_beat_indices=flagged or [])
    specification = BookSpecification(summary="A town.", num_beats=2, words_per_beat=200)
    return GeneratedBook(specification=specification, chapters=chapters, arc=_arc(2), metadata=metadata)


class TestGenerateArgs:
    def test_should_exit_with_a_usage_error_when_the_retired_metric_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(GenerateArgs, args=["--metric", "exact"])

        assert exited.value.code == 2

    def test_should_parse_the_effort_when_a_known_effort_level_is_given(self) -> None:
        args = tyro.cli(GenerateArgs, args=["--effort", "max"])

        assert_that(args.effort).is_equal_to("max")

    def test_should_exit_with_a_usage_error_when_the_effort_level_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            tyro.cli(GenerateArgs, args=["--effort", "hihg"])

        assert_that(exit_info.value.code).is_equal_to(2)


class TestReadSummary:
    def test_should_read_the_summary_from_a_file(self, tmp_path: Path) -> None:
        summary_file = tmp_path / "summary.txt"
        summary_file.write_text("A lighthouse keeper.")

        assert _read_summary(GenerateArgs(summary_file=str(summary_file))) == "A lighthouse keeper."

    def test_should_use_the_inline_summary(self) -> None:
        assert _read_summary(GenerateArgs(summary="A quiet town.")) == "A quiet town."

    def test_should_raise_when_no_summary_is_provided(self) -> None:
        with pytest.raises(ValueError):
            _read_summary(GenerateArgs())


class TestBuildMapper:
    @pytest.mark.parametrize("mapper_type", ["unconstrained", "structured", "supervised"])
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path(self, mapper_type: str) -> None:
        config = _config()
        with patch(f"{MODULE}.load_color_mapper") as load_color_mapper:
            mapper = _build_mapper(GenerateArgs(model_path="m.pth", mapper_type=mapper_type), config)

        load_color_mapper.assert_called_once_with(mapper_type, config, "m.pth")
        assert mapper is load_color_mapper.return_value

    def test_should_default_to_the_structured_mapper_type_when_no_mapper_type_is_given(self) -> None:
        assert GenerateArgs().mapper_type == "structured"

    def test_should_exit_with_a_usage_error_when_the_retired_mapper_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(GenerateArgs, args=["--mapper", "structured"])

        assert exited.value.code == 2

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(GenerateArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2


class TestBuildUseCase:
    def test_should_audit_drift_with_the_requested_distance_over_the_loaded_codebook_when_building_the_analyzer(
        self,
    ) -> None:
        config = _config(**{"distance.metric": "jensen_shannon"})
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter"))
            stack.enter_context(patch(f"{MODULE}._build_mapper"))
            stack.enter_context(patch(f"{MODULE}.AnalyzeNarrativeArcUseCase"))
            load_codebook = stack.enter_context(patch(f"{MODULE}.load_codebook"))
            distance_factory = stack.enter_context(patch(f"{MODULE}.create_distance_calculator"))
            _build_narrative_arc_analyzer(GenerateArgs(), config)

        distance_factory.assert_called_once_with("jensen_shannon", load_codebook.return_value, config.distance)

    def test_should_assemble_the_narrative_arc_analyzer(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter"))
            stack.enter_context(patch(f"{MODULE}._build_mapper"))
            stack.enter_context(patch(f"{MODULE}.load_codebook"))
            stack.enter_context(patch(f"{MODULE}.create_distance_calculator"))
            analyzer_class = stack.enter_context(patch(f"{MODULE}.AnalyzeNarrativeArcUseCase"))
            analyzer = _build_narrative_arc_analyzer(GenerateArgs(), _config())

        assert analyzer is analyzer_class.return_value

    def test_should_assemble_the_generate_book_use_case(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator"))
            stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
            use_case_class = stack.enter_context(patch(f"{MODULE}.GenerateBookUseCase"))
            use_case = _build_use_case(GenerateArgs(), _config())

        assert use_case is use_case_class.return_value

    def test_should_check_the_credentials_before_loading_the_projector_when_building_the_use_case(self) -> None:
        build_order = Mock()
        with ExitStack() as stack:
            text_generator = stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator"))
            analyzer = stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
            build_order.attach_mock(text_generator, "text_generator")
            build_order.attach_mock(analyzer, "analyzer")
            stack.enter_context(patch(f"{MODULE}.GenerateBookUseCase"))
            _build_use_case(GenerateArgs(), _config())

        assert [name for name, _, _ in build_order.mock_calls] == ["text_generator", "analyzer"]

    def test_should_not_load_the_projector_when_the_credentials_are_missing(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator", side_effect=_no_credentials()))
            analyzer = stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
            with pytest.raises(GenerationError):
                _build_use_case(GenerateArgs(), _config())

        analyzer.assert_not_called()


class TestReporting:
    def test_should_slugify_a_title(self) -> None:
        assert _slugify("The Storm!") == "the_storm"

    def test_should_fall_back_to_chapter_for_an_empty_slug(self) -> None:
        assert _slugify("!!!") == "chapter"

    def test_should_keep_at_most_sixty_characters_of_the_title_in_the_slug(self) -> None:
        assert _slugify("a" * 300) == "a" * 60

    def test_should_not_end_a_shortened_slug_with_an_underscore(self) -> None:
        assert _slugify("a" * 59 + " b") == "a" * 59

    @pytest.mark.parametrize("title", ["T" * 300, "\U0001d538" * 300], ids=["ascii", "four_byte_characters"])
    def test_should_keep_a_chapter_file_name_within_the_file_system_limit(self, tmp_path: Path, title: str) -> None:
        chapter = GeneratedChapter(brief=BeatBrief(index=0, title=title, synopsis="s"), prose="Rain fell hard.")

        _write_chapter(tmp_path, chapter)

        assert len(next(tmp_path.iterdir()).name.encode("utf-8")) <= 255

    def test_should_escape_a_pipe_in_a_title_in_the_arc_rows(self) -> None:
        book = _book()
        chapters = [GeneratedChapter(brief=BeatBrief(index=0, title="Storm | Calm", synopsis="s"), prose="p")]
        chapters.append(book.chapters[1])
        titled = GeneratedBook(
            specification=book.specification, chapters=chapters, arc=book.arc, metadata=book.metadata
        )

        row = _arc_rows(titled, set())[0]

        assert ("Storm \\| Calm" in row, len(re.findall(r"(?<!\\)\|", row))) == (True, 8)

    def test_should_drop_a_leading_title_heading_from_prose(self) -> None:
        assert _strip_leading_heading("# The Storm\n\nRain fell hard.") == "Rain fell hard."

    def test_should_keep_prose_without_a_leading_heading(self) -> None:
        assert _strip_leading_heading("Rain fell hard.") == "Rain fell hard."

    def test_should_write_a_single_title_heading_when_prose_repeats_it(self, tmp_path: Path) -> None:
        chapter = GeneratedChapter(
            brief=BeatBrief(index=0, title="The Storm", synopsis="s"),
            prose="# The Storm\n\nRain fell hard.",
        )

        _write_chapter(tmp_path, chapter)

        assert (tmp_path / "01_the_storm.md").read_text().count("# ") == 1

    def test_should_mark_a_flagged_beat_in_the_arc_rows(self) -> None:
        rows = _arc_rows(_book(flagged=[1]), {1})

        assert rows[1].endswith("| yes |")

    def test_should_number_the_arc_rows_by_chapter_from_one(self) -> None:
        rows = _arc_rows(_book(), set())

        assert [row.split("|")[1].strip() for row in rows] == ["1", "2"]

    def test_should_head_the_arc_table_with_a_chapter_column(self) -> None:
        lines = _arc_report_lines(GenerateArgs(), _book())

        assert any(line.startswith("| chapter | title |") for line in lines)

    def test_should_print_the_flagged_chapters_numbered_from_one(self, capsys: pytest.CaptureFixture[str]) -> None:
        _print_summary(_book(flagged=[1]))

        assert "Flagged chapters: [2]." in capsys.readouterr().out

    def test_should_mark_an_unflagged_beat_in_the_arc_rows(self) -> None:
        rows = _arc_rows(_book(flagged=[1]), {1})

        assert rows[0].endswith("| no |")

    def test_should_title_the_arc_report(self) -> None:
        lines = _arc_report_lines(GenerateArgs(), _book())

        assert lines[0] == "# Generated book — colour compass audit"

    def test_should_split_the_arc_report_tokens_into_uncached_input_and_cache_traffic(self) -> None:
        tokens = TokenUsage(
            input_tokens=1200, output_tokens=7000, cache_creation_input_tokens=1500, cache_read_input_tokens=30000
        )

        lines = _arc_report_lines(GenerateArgs(), _book(tokens=tokens))

        assert (
            "Tokens: 1200 uncached input + 1500 cache writes + 30000 cache reads = 32700 input / 7000 output." in lines
        )

    def test_should_write_the_arc_report_file(self, tmp_path: Path) -> None:
        with patch("builtins.print"):
            _write_book(GenerateArgs(output_dir=str(tmp_path)), _book())

        assert (tmp_path / "arc.md").exists()

    def test_should_write_a_chapter_file(self, tmp_path: Path) -> None:
        with patch("builtins.print"):
            _write_book(GenerateArgs(output_dir=str(tmp_path)), _book())

        assert (tmp_path / "01_beat_0.md").exists()


def _distance_factory_under_main(args: GenerateArgs, config: SynestheticConfig) -> Mock:
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = config
        for collaborator in ("create_anthropic_text_generator", "SentenceEmbeddingAdapter", "_build_mapper"):
            stack.enter_context(patch(f"{MODULE}.{collaborator}"))
        stack.enter_context(patch(f"{MODULE}.load_codebook"))
        stack.enter_context(patch(f"{MODULE}.AnalyzeNarrativeArcUseCase"))
        stack.enter_context(patch(f"{MODULE}.GenerateBookUseCase")).return_value.execute.return_value = _book()
        distance_factory = stack.enter_context(patch(f"{MODULE}.create_distance_calculator"))
        stack.enter_context(patch(f"{MODULE}._render_figure"))
        stack.enter_context(patch("builtins.print"))
        main(args)
    return distance_factory


def _run_main(tmp_path: Path) -> Path:
    output_dir = tmp_path / "book"
    args = GenerateArgs(summary="A quiet town.", output_dir=str(output_dir), figure_path=str(tmp_path / "fig.png"))
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
        use_case = Mock()
        use_case.execute.return_value = _book()
        stack.enter_context(patch(f"{MODULE}._build_use_case")).return_value = use_case
        stack.enter_context(patch(f"{MODULE}._render_figure"))
        stack.enter_context(patch("builtins.print"))
        main(args)
    return output_dir


class TestGenerateMain:
    def test_should_write_the_arc_report(self, tmp_path: Path) -> None:
        output_dir = _run_main(tmp_path)

        assert (output_dir / "arc.md").exists()

    def test_should_render_the_arc_figure(self, tmp_path: Path) -> None:
        args = GenerateArgs(
            summary="A quiet town.",
            output_dir=str(tmp_path / "book"),
            figure_path=str(tmp_path / "fig.png"),
        )
        book = _book()
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
            use_case = Mock()
            use_case.execute.return_value = book
            stack.enter_context(patch(f"{MODULE}._build_use_case")).return_value = use_case
            renderer = stack.enter_context(patch(f"{MODULE}.MatplotlibFigureRenderer"))
            stack.enter_context(patch("builtins.print"))
            main(args)

        renderer.return_value.render_narrative_arc.assert_called_once_with(book.arc, str(tmp_path / "fig.png"))

    def test_should_audit_drift_with_the_configured_distance_when_the_flag_is_omitted(self, tmp_path: Path) -> None:
        args = GenerateArgs(summary="A quiet town.", output_dir=str(tmp_path / "book"))

        distance_factory = _distance_factory_under_main(args, _config(**{"distance.metric": "cosine"}))

        assert distance_factory.call_args.args[0] == "cosine"

    def test_should_audit_drift_with_the_given_distance_over_the_configured_one_when_the_flag_is_given(
        self, tmp_path: Path
    ) -> None:
        args = GenerateArgs(summary="A quiet town.", output_dir=str(tmp_path / "book"), distance="jensen_shannon")

        distance_factory = _distance_factory_under_main(args, _config(**{"distance.metric": "cosine"}))

        assert distance_factory.call_args.args[0] == "jensen_shannon"

    def test_should_audit_drift_with_wasserstein_when_the_default_config_is_read(self, tmp_path: Path) -> None:
        args = GenerateArgs(summary="A quiet town.", output_dir=str(tmp_path / "book"))

        distance_factory = _distance_factory_under_main(
            args, SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / args.config))
        )

        assert distance_factory.call_args.args[0] == "wasserstein"


class GenerateRun(NamedTuple):
    text_generator: Mock
    use_case_class: Mock
    renderer: Mock


def _generate_run(args: GenerateArgs, config: SynestheticConfig) -> GenerateRun:
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = config
        text_generator = stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator"))
        stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
        use_case_class = stack.enter_context(patch(f"{MODULE}.GenerateBookUseCase"))
        use_case_class.return_value.execute.return_value = _book()
        renderer = stack.enter_context(patch(f"{MODULE}.MatplotlibFigureRenderer"))
        stack.enter_context(patch("builtins.print"))
        main(args)
    return GenerateRun(text_generator, use_case_class, renderer)


def _summary_args(tmp_path: Path, **fields: Any) -> GenerateArgs:
    return GenerateArgs(
        summary="A quiet town.",
        output_dir=str(tmp_path / "book"),
        figure_path=str(tmp_path / "fig.png"),
        **fields,
    )


def _generator_model(run: GenerateRun) -> object:
    return run.text_generator.call_args.args[0].model


def _generator_effort(run: GenerateRun) -> object:
    return run.text_generator.call_args.args[0].effort


def _specified_beats(run: GenerateRun) -> object:
    return run.use_case_class.return_value.execute.call_args.args[0].num_beats


def _specified_words_per_beat(run: GenerateRun) -> object:
    return run.use_case_class.return_value.execute.call_args.args[0].words_per_beat


def _use_case_retry_budget(run: GenerateRun) -> object:
    return run.use_case_class.call_args.kwargs["retry_budget"]


def _use_case_drift_threshold(run: GenerateRun) -> object:
    return run.use_case_class.call_args.kwargs["drift_threshold"]


CONFIGURED_GENERATION_FIELDS = [
    ("generation.model", "claude-configured", _generator_model),
    ("generation.effort", "low", _generator_effort),
    ("generation.num_beats", 5, _specified_beats),
    ("generation.words_per_beat", 250, _specified_words_per_beat),
    ("generation.retry_budget", 4, _use_case_retry_budget),
    ("generation.drift_threshold", 31.5, _use_case_drift_threshold),
]

CONFIGURED_MODEL_AND_EFFORT = {"generation.model": "claude-configured", "generation.effort": "low"}


def _logged_generation_settings(caplog: pytest.LogCaptureFixture) -> Dict[str, object]:
    startup = next(vars(record) for record in caplog.records if record.name == MODULE)
    return {path: startup[path.removeprefix("generation.")] for path, _, _ in CONFIGURED_GENERATION_FIELDS}


class TestGenerationConfigSection:
    @pytest.mark.parametrize(
        ("path", "configured", "reached"),
        CONFIGURED_GENERATION_FIELDS,
        ids=[row[0] for row in CONFIGURED_GENERATION_FIELDS],
    )
    def test_should_reach_the_book_with_the_configured_value_when_its_generation_flag_is_omitted(
        self, tmp_path: Path, path: str, configured: object, reached: Callable[[GenerateRun], object]
    ) -> None:
        run = _generate_run(_summary_args(tmp_path), _config(**{path: configured}))

        assert reached(run) == configured

    def test_should_name_the_configured_model_and_effort_in_the_arc_report_when_their_flags_are_omitted(
        self, tmp_path: Path
    ) -> None:
        _generate_run(_summary_args(tmp_path), _config(**CONFIGURED_MODEL_AND_EFFORT))

        assert "Model: claude-configured (effort low)." in (tmp_path / "book" / "arc.md").read_text()

    def test_should_log_the_configured_generation_settings_when_their_flags_are_omitted(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        configured = {path: value for path, value, _ in CONFIGURED_GENERATION_FIELDS}
        with caplog.at_level("INFO", logger=MODULE):
            _generate_run(_summary_args(tmp_path), _config(**configured))

        assert _logged_generation_settings(caplog) == configured

    def test_should_hand_the_text_generator_the_configured_generation_section_when_no_generation_flag_is_given(
        self, tmp_path: Path
    ) -> None:
        config = _config(**{"generation.outline_max_tokens": 999, "generation.prose_max_tokens": 1234})

        run = _generate_run(_summary_args(tmp_path), config)

        assert run.text_generator.call_args.args[0] == config.generation

    def test_should_write_with_the_given_model_over_the_configured_one_when_the_flag_is_given(
        self, tmp_path: Path
    ) -> None:
        run = _generate_run(
            _summary_args(tmp_path, model="claude-given"), _config(**{"generation.model": "claude-configured"})
        )

        assert _generator_model(run) == "claude-given"

    def test_should_render_the_book_figure_not_the_configured_compass_figure_when_the_figure_path_flag_is_omitted(
        self, tmp_path: Path
    ) -> None:
        args = GenerateArgs(summary="A quiet town.", output_dir=str(tmp_path / "book"))

        run = _generate_run(args, _config(**{"compass.figure_path": str(tmp_path / "compass.png")}))

        assert run.renderer.return_value.render_narrative_arc.call_args.args[1] == "reports/figures/story_book.png"

    def test_should_keep_the_uncalibrated_generation_threshold_when_the_default_config_carries_the_compass_calibration(
        self, tmp_path: Path
    ) -> None:
        args = _summary_args(tmp_path)

        run = _generate_run(args, SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / args.config)))

        assert _use_case_drift_threshold(run) == 25.0


@contextmanager
def _failing_generation(failure: GenerationError, failing_collaborator: str) -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
        text_generator = stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator"))
        stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
        use_case_class = stack.enter_context(patch(f"{MODULE}.GenerateBookUseCase"))
        failing = {"text_generator": text_generator, "execute": use_case_class.return_value.execute}
        failing[failing_collaborator].side_effect = failure
        stack.enter_context(patch(f"{MODULE}.MatplotlibFigureRenderer"))
        stack.enter_context(patch("builtins.print"))
        yield


def _no_credentials() -> GenerationError:
    return GenerationError(_NO_CREDENTIALS_REASON)


class TestGenerationFailure:
    def test_should_exit_with_one_line_when_the_credentials_are_missing(self, tmp_path: Path) -> None:
        with _failing_generation(_no_credentials(), "text_generator"), pytest.raises(SystemExit) as raised:
            main(_summary_args(tmp_path))

        assert raised.value.code == (
            f"Book generation failed: {_NO_CREDENTIALS_REASON}. "
            f"Nothing was written; {tmp_path / 'book'} still holds any earlier book."
        )

    def test_should_exit_with_one_line_when_the_book_fails_before_any_chapter(self, tmp_path: Path) -> None:
        failure = GenerationError("the outline failed: HTTP 500 api_error: Internal server error (request req_x)")

        with _failing_generation(failure, "execute"), pytest.raises(SystemExit) as raised:
            main(_summary_args(tmp_path))

        assert raised.value.code == (
            "Book generation failed: the outline failed: HTTP 500 api_error: Internal server error (request req_x). "
            f"Nothing was written; {tmp_path / 'book'} still holds any earlier book."
        )

    def test_should_not_double_the_full_stop_when_the_reason_ends_with_one(self, tmp_path: Path) -> None:
        failure = GenerationError("the outline failed: APIConnectionError.")

        with _failing_generation(failure, "execute"), pytest.raises(SystemExit) as raised:
            main(_summary_args(tmp_path))

        assert raised.value.code == (
            "Book generation failed: the outline failed: APIConnectionError. "
            f"Nothing was written; {tmp_path / 'book'} still holds any earlier book."
        )

    @pytest.mark.parametrize("failing_collaborator", ["text_generator", "execute"])
    def test_should_write_nothing_when_the_book_fails_before_any_chapter(
        self, tmp_path: Path, failing_collaborator: str
    ) -> None:
        with _failing_generation(_no_credentials(), failing_collaborator), pytest.raises(SystemExit):
            main(_summary_args(tmp_path))

        assert not (tmp_path / "book").exists()

    @pytest.mark.parametrize("failing_collaborator", ["text_generator", "execute"])
    def test_should_log_no_warning_or_error_of_its_own_when_the_book_fails_before_any_chapter(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, failing_collaborator: str
    ) -> None:
        with caplog.at_level(logging.DEBUG), _failing_generation(_no_credentials(), failing_collaborator):
            with pytest.raises(SystemExit):
                main(_summary_args(tmp_path))

        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []

    def test_should_keep_the_traceback_of_an_error_that_is_not_a_generation_error(self, tmp_path: Path) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
            stack.enter_context(patch(f"{MODULE}.create_anthropic_text_generator", side_effect=KeyError("bug")))
            stack.enter_context(patch(f"{MODULE}._build_narrative_arc_analyzer"))
            with pytest.raises(KeyError):
                main(_summary_args(tmp_path))


_STOPPED_REASON = "chapter 3 failed: HTTP 529 overloaded_error: Overloaded (request req_x)"
_EARLIER_BOOK_FILES = (
    "01_a.md",
    "100_b.md",
    "12_caf\u00e9.md",
    "03_part_one__the_town.md",
    f"04_{'a' * 60}.md",
    "arc.md",
)
_OTHER_FILES = (
    "notes.md",
    "1_x.md",
    "\u0661\u0662_x.md",
    "00_readme.md",
    "007_x.md",
    "01_Notes.md",
    "01_notes.v2.md",
    "01_my notes.md",
    "01_draft.md.orig",
    "01_x.mdx",
    "01__x.md",
    f"01_{'a' * 61}.md",
)
_OTHER_DIRECTORY = "01_dir.md"


def _partial_book(chapters_written: int = 2) -> GeneratedBook:
    chapters = [
        GeneratedChapter(brief=BeatBrief(index=index, title=f"Beat {index}", synopsis="s"), prose=f"Prose {index}.")
        for index in range(chapters_written)
    ]
    failure = GenerationFailure(
        beat_index=chapters_written, reason=_STOPPED_REASON, stop_reason=None, request_id="req_x"
    )
    metadata = GenerationMetadata(total_tokens=_SMALL_USAGE, total_retries=0, flagged_beat_indices=[], failure=failure)
    specification = BookSpecification(summary="A town.", num_beats=3, words_per_beat=200)
    return GeneratedBook(specification=specification, chapters=chapters, arc=_arc(chapters_written), metadata=metadata)


class BookRun(NamedTuple):
    args: GenerateArgs
    render_figure: Mock


@contextmanager
def _book_run(tmp_path: Path, book: GeneratedBook) -> Iterator[BookRun]:
    args = _summary_args(tmp_path)
    with ExitStack() as stack:
        stack.enter_context(patch(f"{MODULE}.SynestheticConfig")).from_yaml.return_value = _config()
        stack.enter_context(patch(f"{MODULE}._build_use_case")).return_value.execute.return_value = book
        render_figure = stack.enter_context(patch(f"{MODULE}._render_figure"))
        stack.enter_context(patch("builtins.print"))
        stack.enter_context(correlation_id_scope("fixture-correlation-id"))
        yield BookRun(args, render_figure)


def _earlier_book(output_dir: Path) -> None:
    output_dir.mkdir(parents=True)
    for name in (*_EARLIER_BOOK_FILES, *_OTHER_FILES):
        (output_dir / name).write_text("earlier", encoding="utf-8")
    (output_dir / _OTHER_DIRECTORY).mkdir()


def _names(directory: Path) -> List[str]:
    return sorted(path.name for path in directory.iterdir())


def _removal_counts(caplog: pytest.LogCaptureFixture) -> List[int]:
    return [
        vars(record)["removed_files"]
        for record in caplog.records
        if record.getMessage() == "Removed earlier book files"
    ]


class TestPartialBook:
    def test_should_log_no_warning_or_error_of_its_own_when_the_book_stopped_early(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG), _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit):
            main(run.args)

        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []

    def test_should_write_the_accepted_chapters_when_the_book_stopped_early(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit):
            main(run.args)

        assert _names(tmp_path / "book") == ["01_beat_0.md", "02_beat_1.md", "arc.md"]

    def test_should_mark_the_arc_report_incomplete_when_the_book_stopped_early(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit):
            main(run.args)

        report = (tmp_path / "book" / "arc.md").read_text(encoding="utf-8")
        assert f"Status: incomplete — chapter 3 of 3 failed: {_STOPPED_REASON}" in report

    def test_should_name_the_correlation_id_in_the_arc_report(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit):
            main(run.args)

        assert "Correlation id: fixture-correlation-id" in (tmp_path / "book" / "arc.md").read_text(encoding="utf-8")

    def test_should_count_the_chapters_against_the_requested_beats_in_the_arc_report(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit):
            main(run.args)

        assert "Chapters: 2 of 3." in (tmp_path / "book" / "arc.md").read_text(encoding="utf-8")

    def test_should_render_the_figure_when_the_book_stopped_early(self, tmp_path: Path) -> None:
        book = _partial_book()

        with _book_run(tmp_path, book) as run, pytest.raises(SystemExit):
            main(run.args)

        run.render_figure.assert_called_once_with(book, run.args.figure_path)

    def test_should_exit_with_the_stop_line_when_the_book_stopped_early(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book()) as run, pytest.raises(SystemExit) as raised:
            main(run.args)

        assert raised.value.code == (
            f"Book generation stopped at chapter 3 of 3: {_STOPPED_REASON}. Saved 2 chapters to {tmp_path / 'book'}."
        )

    def test_should_name_a_single_saved_chapter_in_the_singular(self, tmp_path: Path) -> None:
        with _book_run(tmp_path, _partial_book(chapters_written=1)) as run, pytest.raises(SystemExit) as raised:
            main(run.args)

        assert str(raised.value.code).endswith(f"Saved 1 chapter to {tmp_path / 'book'}.")

    def test_should_return_normally_and_mark_the_report_complete_when_the_book_is_complete(
        self, tmp_path: Path
    ) -> None:
        with _book_run(tmp_path, _book()) as run:
            main(run.args)

        assert "Status: complete" in (tmp_path / "book" / "arc.md").read_text(encoding="utf-8")


class TestEarlierBook:
    def test_should_remove_only_the_earlier_books_own_files_when_writing_a_book(self, tmp_path: Path) -> None:
        _earlier_book(tmp_path / "book")

        with _book_run(tmp_path, _book()) as run:
            main(run.args)

        assert _names(tmp_path / "book") == sorted(
            ["01_beat_0.md", "02_beat_1.md", "arc.md", *_OTHER_FILES, _OTHER_DIRECTORY]
        )

    def test_should_replace_the_earlier_arc_report_when_writing_a_book(self, tmp_path: Path) -> None:
        _earlier_book(tmp_path / "book")

        with _book_run(tmp_path, _book()) as run:
            main(run.args)

        assert (tmp_path / "book" / "arc.md").read_text(encoding="utf-8") != "earlier"

    def test_should_remove_nothing_when_the_run_writes_nothing(self, tmp_path: Path) -> None:
        _earlier_book(tmp_path / "book")
        before = _names(tmp_path / "book")

        with _failing_generation(_no_credentials(), "execute"), pytest.raises(SystemExit):
            main(_summary_args(tmp_path))

        assert _names(tmp_path / "book") == before

    def test_should_log_how_many_earlier_files_it_removed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _earlier_book(tmp_path / "book")

        with caplog.at_level(logging.INFO, logger=MODULE), _book_run(tmp_path, _book()) as run:
            main(run.args)

        assert _removal_counts(caplog) == [len(_EARLIER_BOOK_FILES)]


def _generate_environment_passenv() -> List[str]:
    tox_configuration = configparser.ConfigParser(interpolation=None)
    tox_configuration.read_string(TOX_FILE.read_text(encoding="utf-8"))
    return tox_configuration["testenv:generate"]["passenv"].split()


class TestGenerateToxEnvironment:
    def test_should_pass_every_anthropic_credential_variable_the_sdk_reads(self) -> None:
        assert sorted(set(SDK_CREDENTIAL_VARIABLES) - set(_generate_environment_passenv())) == []
