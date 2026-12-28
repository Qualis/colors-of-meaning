import dataclasses
import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Annotated, Dict, List, Tuple, get_args, get_type_hints

import pytest
import tyro

import colors_of_meaning.interface.cli as cli_package
from colors_of_meaning.interface.cli.flag_resolution import (
    ALL_SAMPLES,
    ConfigPath,
    FromConfig,
    SampleCap,
    config_paths,
    filled,
    flag_name,
    resolve_flags,
)
from colors_of_meaning.shared.synesthetic_config import (
    CONFIG_SECTIONS,
    DatasetName,
    DistanceMetric,
    ExperimentConfigurationError,
    SynestheticConfig,
)

FROM_CONFIG_HELP = "(default: from --config)"
DATASET_NAME = ConfigPath("dataset.name")
DISTANCE_METRIC = ConfigPath("distance.metric")
MAX_SAMPLES = ConfigPath("dataset.max_samples")
PARAGRAPHS_PER_WORK = ConfigPath("dataset.paragraphs_per_work")
LITERAL_NONE = "None"
EXPECTED_CLI_CONFIG_PATHS = {
    ("AblateArgs", "dataset"): DATASET_NAME,
    ("AuthorshipArgs", "paragraphs_per_work"): PARAGRAPHS_PER_WORK,
    ("AuthorshipArgs", "distance"): DISTANCE_METRIC,
    ("CompareObjectivesArgs", "dataset"): DATASET_NAME,
    ("CompareObjectivesArgs", "distance"): DISTANCE_METRIC,
    ("CompareObjectivesArgs", "train_samples"): MAX_SAMPLES,
    ("CompassArgs", "distance"): DISTANCE_METRIC,
    ("CompassArgs", "drift_threshold"): ConfigPath("compass.drift_threshold"),
    ("CompassArgs", "figure_path"): ConfigPath("compass.figure_path"),
    ("CompassArgs", "min_beat_chars"): ConfigPath("compass.min_beat_chars"),
    ("CompassArgs", "output_path"): ConfigPath("compass.report_path"),
    ("EvalArgs", "dataset"): DATASET_NAME,
    ("EvalArgs", "distance"): DISTANCE_METRIC,
    ("EvalArgs", "max_samples"): MAX_SAMPLES,
    ("EvalArgs", "paragraphs_per_work"): PARAGRAPHS_PER_WORK,
    ("EvalSuiteArgs", "distance"): DISTANCE_METRIC,
    ("GenerateArgs", "distance"): DISTANCE_METRIC,
    ("GenerateArgs", "drift_threshold"): ConfigPath("generation.drift_threshold"),
    ("GenerateArgs", "effort"): ConfigPath("generation.effort"),
    ("GenerateArgs", "model"): ConfigPath("generation.model"),
    ("GenerateArgs", "num_beats"): ConfigPath("generation.num_beats"),
    ("GenerateArgs", "retry_budget"): ConfigPath("generation.retry_budget"),
    ("GenerateArgs", "words_per_beat"): ConfigPath("generation.words_per_beat"),
    ("GroundingArgs", "distance"): DISTANCE_METRIC,
    ("GroundingArgs", "output_path"): ConfigPath("grounding.report_path"),
    ("GroundingArgs", "sample"): ConfigPath("grounding.sample_path"),
    ("GroundingArgs", "threshold"): ConfigPath("grounding.threshold"),
    ("RateDistortionArgs", "dataset"): DATASET_NAME,
    ("RateDistortionArgs", "paragraphs_per_work"): PARAGRAPHS_PER_WORK,
    ("RateDistortionArgs", "distance"): ConfigPath("distance.metric", fill_only=True),
    ("RateDistortionArgs", "seeds"): ConfigPath("training.seed", fill_only=True),
    ("RateDistortionArgs", "max_samples"): MAX_SAMPLES,
    ("TrainArgs", "paragraphs_per_work"): PARAGRAPHS_PER_WORK,
    ("VisualizeArgs", "dataset"): DATASET_NAME,
    ("VisualizeDocumentsArgs", "paragraphs_per_work"): PARAGRAPHS_PER_WORK,
}

EXPECTED_CLI_TEXT_FLAGS = {
    "CompassArgs.figure_path",
    "CompassArgs.output_path",
    "GenerateArgs.model",
    "GroundingArgs.output_path",
    "GroundingArgs.sample",
}


@dataclass
class ProbeArgs:
    config: str = "configs/base.yaml"
    dataset: Annotated[FromConfig[DatasetName], ConfigPath("dataset.name")] = None
    max_samples: Annotated[SampleCap, ConfigPath("dataset.max_samples")] = None
    paragraphs_per_work: Annotated[FromConfig[int], ConfigPath("dataset.paragraphs_per_work")] = None
    distance: Annotated[FromConfig[List[DistanceMetric]], ConfigPath("distance.metric", fill_only=True)] = None
    seeds: Annotated[FromConfig[List[int]], ConfigPath("training.seed", fill_only=True)] = None
    k_neighbors: int = 5


@dataclass
class UnknownOverridePathArgs:
    window: Annotated[FromConfig[int], ConfigPath("dataset.window")] = None


@dataclass
class UnknownFillPathArgs:
    windows: Annotated[FromConfig[List[int]], ConfigPath("dataset.window", fill_only=True)] = None


def _configured(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


def _schema_paths() -> List[str]:
    return [
        f"{section_name}.{section_field.name}"
        for section_name, section_type in CONFIG_SECTIONS.items()
        for section_field in dataclasses.fields(section_type)
    ]


def _cli_modules() -> List[ModuleType]:
    names = sorted(module.name for module in pkgutil.iter_modules(cli_package.__path__))
    return [importlib.import_module(f"{cli_package.__name__}.{name}") for name in names]  # nosemgrep


def _args_types(module: ModuleType) -> List[type]:
    return [
        value
        for value in vars(module).values()
        if isinstance(value, type) and dataclasses.is_dataclass(value) and value.__module__ == module.__name__
    ]


def _cli_config_paths() -> List[Tuple[str, str, ConfigPath]]:
    return [
        (args_type.__qualname__, field_name, marker)
        for module in _cli_modules()
        for args_type in _args_types(module)
        for field_name, marker in config_paths(args_type).items()
    ]


CLI_CONFIG_PATHS = _cli_config_paths()


def _cli_config_path_id(entry: Tuple[str, str, ConfigPath]) -> str:
    return f"{entry[0]}.{entry[1]}"


def _config_backed_args_types() -> List[type]:
    return [args_type for module in _cli_modules() for args_type in _args_types(module) if config_paths(args_type)]


CONFIG_BACKED_ARGS_TYPES = _config_backed_args_types()


def _args_type_named(args_type_name: str) -> type:
    return next(args_type for args_type in CONFIG_BACKED_ARGS_TYPES if args_type.__qualname__ == args_type_name)


def _field_defaults(args_type_name: str) -> Dict[str, object]:
    return {field.name: field.default for field in dataclasses.fields(_args_type_named(args_type_name))}


def _takes_text(entry: Tuple[str, str, ConfigPath]) -> bool:
    hint = get_type_hints(_args_type_named(entry[0]), include_extras=True)[entry[1]]
    return str in get_args(get_args(hint)[0])


def _cli_config_paths_by_text(takes_text: bool) -> List[Tuple[str, str, ConfigPath]]:
    return [entry for entry in CLI_CONFIG_PATHS if _takes_text(entry) is takes_text]


CLI_TEXT_CONFIG_PATHS = _cli_config_paths_by_text(True)
CLI_NON_TEXT_CONFIG_PATHS = _cli_config_paths_by_text(False)


def _help_text(args_type: type, capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit):
        tyro.cli(args_type, args=["--help"])
    return capsys.readouterr().out


class TestConfigPaths:
    def test_should_read_the_path_each_config_backed_field_declares_when_listing_an_args_type(self) -> None:
        assert config_paths(ProbeArgs) == {
            "dataset": ConfigPath("dataset.name"),
            "max_samples": ConfigPath("dataset.max_samples"),
            "paragraphs_per_work": ConfigPath("dataset.paragraphs_per_work"),
            "distance": ConfigPath("distance.metric", fill_only=True),
            "seeds": ConfigPath("training.seed", fill_only=True),
        }

    @pytest.mark.parametrize("entry", CLI_CONFIG_PATHS, ids=_cli_config_path_id)
    def test_should_name_a_schema_field_when_a_cli_declares_a_config_path(
        self, entry: Tuple[str, str, ConfigPath]
    ) -> None:
        assert entry[2].path in _schema_paths()

    @pytest.mark.parametrize("entry", CLI_CONFIG_PATHS, ids=_cli_config_path_id)
    def test_should_default_to_not_given_when_a_cli_declares_a_config_path(
        self, entry: Tuple[str, str, ConfigPath]
    ) -> None:
        assert _field_defaults(entry[0])[entry[1]] is None

    @pytest.mark.parametrize("entry", CLI_NON_TEXT_CONFIG_PATHS, ids=_cli_config_path_id)
    def test_should_exit_with_a_usage_error_when_a_cli_config_backed_flag_is_given_none(
        self, entry: Tuple[str, str, ConfigPath]
    ) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(_args_type_named(entry[0]), args=[flag_name(entry[1]), LITERAL_NONE])

        assert exited.value.code == 2

    @pytest.mark.parametrize("entry", CLI_TEXT_CONFIG_PATHS, ids=_cli_config_path_id)
    def test_should_take_none_as_the_literal_text_not_as_omitted_when_a_cli_config_backed_text_flag_is_given_none(
        self, entry: Tuple[str, str, ConfigPath]
    ) -> None:
        parsed = tyro.cli(_args_type_named(entry[0]), args=[flag_name(entry[1]), LITERAL_NONE])

        assert getattr(parsed, entry[1]) == LITERAL_NONE

    def test_should_exempt_only_the_text_flags_from_the_usage_error_when_a_cli_flag_is_given_none(self) -> None:
        assert {_cli_config_path_id(entry) for entry in CLI_TEXT_CONFIG_PATHS} == EXPECTED_CLI_TEXT_FLAGS

    @pytest.mark.parametrize("args_type", CONFIG_BACKED_ARGS_TYPES, ids=lambda args_type: args_type.__qualname__)
    def test_should_say_each_config_backed_default_comes_from_the_config_when_printing_a_cli_help(
        self, args_type: type, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _help_text(args_type, capsys).count(FROM_CONFIG_HELP) == len(config_paths(args_type))

    def test_should_back_exactly_the_flags_that_duplicate_a_config_field_when_scanning_the_clis(self) -> None:
        declared = {(args_name, field_name): marker for args_name, field_name, marker in CLI_CONFIG_PATHS}

        assert declared == EXPECTED_CLI_CONFIG_PATHS


class TestOverrideFlags:
    def test_should_take_the_configured_value_when_the_flag_is_omitted(self) -> None:
        run = resolve_flags(ProbeArgs(), _configured(**{"dataset.name": "imdb"}))

        assert run.args.dataset == "imdb"

    def test_should_override_the_configured_value_when_the_flag_is_given(self) -> None:
        run = resolve_flags(ProbeArgs(dataset="newsgroups"), _configured(**{"dataset.name": "imdb"}))

        assert (run.config.dataset.name, run.args.dataset) == ("newsgroups", "newsgroups")

    def test_should_take_the_schema_default_when_the_yaml_omits_the_field(self, tmp_path: Path) -> None:
        config_path = tmp_path / "seed_only.yaml"
        config_path.write_text("training:\n  seed: 7\n", encoding="utf-8")

        run = resolve_flags(ProbeArgs(), SynestheticConfig.from_yaml(str(config_path)))

        assert run.args.paragraphs_per_work == 60

    def test_should_leave_the_given_config_unchanged_when_a_flag_overrides_it(self) -> None:
        config = _configured(**{"dataset.name": "imdb"})

        resolve_flags(ProbeArgs(dataset="newsgroups"), config)

        assert config.dataset.name == "imdb"

    def test_should_leave_the_parsed_args_unfilled_when_resolving_them(self) -> None:
        args = ProbeArgs()

        resolve_flags(args, SynestheticConfig())

        assert args.dataset is None

    def test_should_keep_fields_without_a_config_path_when_resolving(self) -> None:
        run = resolve_flags(ProbeArgs(k_neighbors=9), SynestheticConfig())

        assert run.args.k_neighbors == 9

    def test_should_name_the_flag_when_a_given_value_breaks_the_config_rules(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match=r"^--max-samples: must be positive \(got 0\)$"):
            resolve_flags(ProbeArgs(max_samples=0), SynestheticConfig())

    def test_should_name_the_flag_when_its_override_path_is_not_in_the_schema(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match=r"^--window: dataset\.window: unknown config path$"):
            resolve_flags(UnknownOverridePathArgs(window=3), SynestheticConfig())

    def test_should_name_the_path_when_an_omitted_flag_reads_a_path_not_in_the_schema(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match=r"^--window: dataset\.window: unknown config path$"):
            resolve_flags(UnknownOverridePathArgs(), SynestheticConfig())


class TestSampleCaps:
    def test_should_lift_the_configured_cap_when_the_flag_is_all(self) -> None:
        run = resolve_flags(ProbeArgs(max_samples=ALL_SAMPLES), _configured(**{"dataset.max_samples": 400}))

        assert (run.config.dataset.max_samples, run.args.max_samples) == (None, "all")

    def test_should_spell_a_yaml_null_cap_as_all_when_the_flag_is_omitted(self) -> None:
        run = resolve_flags(ProbeArgs(), _configured(**{"dataset.max_samples": None}))

        assert run.args.max_samples == "all"

    def test_should_take_the_configured_cap_when_the_flag_is_omitted(self) -> None:
        run = resolve_flags(ProbeArgs(), _configured(**{"dataset.max_samples": 400}))

        assert run.args.max_samples == 400

    def test_should_cap_the_draw_at_the_given_count_when_the_flag_names_one(self) -> None:
        run = resolve_flags(ProbeArgs(max_samples=1000), _configured(**{"dataset.max_samples": 400}))

        assert (run.config.dataset.max_samples, run.args.max_samples) == (1000, 1000)


class TestFillOnlyFlags:
    def test_should_hold_the_configured_value_alone_when_a_fill_only_list_is_omitted(self) -> None:
        run = resolve_flags(ProbeArgs(), _configured(**{"distance.metric": "jensen_shannon", "training.seed": 7}))

        assert (run.args.distance, run.args.seeds) == (["jensen_shannon"], [7])

    def test_should_keep_the_given_list_when_a_fill_only_list_is_given(self) -> None:
        run = resolve_flags(ProbeArgs(seeds=[42, 43]), _configured(**{"training.seed": 7}))

        assert run.args.seeds == [42, 43]

    def test_should_leave_the_config_untouched_when_a_fill_only_list_is_given(self) -> None:
        run = resolve_flags(ProbeArgs(seeds=[42, 43]), _configured(**{"training.seed": 7}))

        assert run.config.training.seed == 7

    def test_should_name_the_path_when_a_fill_only_flag_reads_a_path_not_in_the_schema(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match=r"^--windows: dataset\.window: unknown config path$"):
            resolve_flags(UnknownFillPathArgs(), SynestheticConfig())


class TestParsing:
    def test_should_parse_all_as_the_whole_split_when_reading_a_sample_cap(self) -> None:
        assert tyro.cli(ProbeArgs, args=["--max-samples", "all"]).max_samples == "all"

    def test_should_parse_a_count_when_reading_a_sample_cap(self) -> None:
        assert tyro.cli(ProbeArgs, args=["--max-samples", "300"]).max_samples == 300

    @pytest.mark.parametrize("flag", ["--max-samples", "--dataset", "--paragraphs-per-work"])
    def test_should_exit_with_a_usage_error_when_a_config_backed_flag_is_given_none(self, flag: str) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(ProbeArgs, args=[flag, "None"])

        assert exited.value.code == 2

    def test_should_say_the_default_comes_from_the_config_when_printing_help(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _help_text(ProbeArgs, capsys).count(FROM_CONFIG_HELP) == len(config_paths(ProbeArgs))


class TestFilled:
    def test_should_return_the_value_when_the_flag_was_filled(self) -> None:
        assert filled(["wasserstein"]) == ["wasserstein"]

    def test_should_raise_when_a_flag_is_read_before_it_was_filled(self) -> None:
        with pytest.raises(ValueError, match="read before resolve_flags filled it"):
            filled(None)
