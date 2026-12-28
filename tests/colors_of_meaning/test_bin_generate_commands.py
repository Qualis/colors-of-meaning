import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Set, Tuple, Type

import pytest
import tyro

from colors_of_meaning.infrastructure.persistence.json_authorship_scaling_repository import (
    JsonAuthorshipScalingRepository,
)
from colors_of_meaning.interface.cli.authorship import AuthorshipArgs
from colors_of_meaning.interface.cli.compare_objectives import CompareObjectivesArgs
from colors_of_meaning.interface.cli.compass import CompassArgs
from colors_of_meaning.interface.cli.decode_lossless import DecodeLosslessArgs
from colors_of_meaning.interface.cli.encode_lossless import EncodeLosslessArgs
from colors_of_meaning.interface.cli.eval_suite import EvalSuiteArgs
from colors_of_meaning.interface.cli.flag_resolution import ResolvedRun, resolve_flags
from colors_of_meaning.interface.cli.generate import GenerateArgs
from colors_of_meaning.interface.cli.grounding import GroundingArgs
from colors_of_meaning.interface.cli.interpretability import InterpretabilityArgs
from colors_of_meaning.interface.cli.rate_distortion import RateDistortionArgs
from colors_of_meaning.interface.cli.train import TrainArgs
from colors_of_meaning.interface.cli.visualize_documents import VisualizeDocumentsArgs
from colors_of_meaning.interface.cli.visualize_lossless import VisualizeLosslessArgs
from colors_of_meaning.shared.configuration import DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
AGNEWS_MODEL_PATH = DEFAULT_MODEL_PATH
GENERATE_SCRIPT_PATH = REPOSITORY_ROOT / "bin" / "generate"
TRACE_VARIABLE = "GENERATE_TRACE_FILE"
TRACE_PATH_FROM_SCRATCH = Path("caller-trace") / "calls"
ARGUMENT_TERMINATOR = "\0"
CALL_TERMINATOR = "\0\n"
PRINTED_COMMAND_PREFIX = "+ "
STUBBED_COMMANDS = ("tox", "mkdir", "curl", "cmp")
RECORDING_STUB = '#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "$STUB_CALLS"\n'
PLACEHOLDER_API_KEY = "dry-run-placeholder"
QUALIFYING_PARAGRAPH = "The keeper climbed the lighthouse stair at dusk, trimmed the wick and watched the fog. " * 3
PARAGRAPHS_PER_BOOK = 3
CORPUS_BOOKS = ("first_author/first_work.txt", "second_author/second_work.txt")

EVERY_STAGE_OPTIONS = ("--with-book", "--retrain")
REFRESHED_AUTHORSHIP_OPTIONS = ("--only", "authorship", "--refresh-scaling", "--scaling-workers", "2")
REFRESHED_SCALING = (True, 2)
ONLY_EVAL_SUITE_OPTIONS = ("--only", "eval-suite")

RETRAINED_PROJECTOR_CALLS = 5
SINGLE_CALL_REPORT_STAGES = 9
LOSSLESS_ROUND_TRIP_CALLS = 2
CORPUS_BOOK_ENCODING_CALLS = 2
LOSSLESS_FIGURE_CALLS = 1
BOOK_CALLS = 1
EVERY_STAGE_TOX_CALLS = (
    RETRAINED_PROJECTOR_CALLS
    + SINGLE_CALL_REPORT_STAGES
    + LOSSLESS_ROUND_TRIP_CALLS
    + CORPUS_BOOK_ENCODING_CALLS
    + LOSSLESS_FIGURE_CALLS
    + BOOK_CALLS
)
ONLY_AUTHORSHIP_ENVIRONMENTS = ["authorship"]
RATE_DISTORTION_RESOLUTIONS = [
    ("ag_news", 1000, 60, ["jensen_shannon", "wasserstein"], [42, 43, 44]),
    ("ag_news", 300, 60, ["jensen_shannon"], [42]),
]
ONLY_EVAL_SUITE_ENVIRONMENTS = ["eval_suite"]
COMPASS_RESOLUTIONS = [(48.2, 200, "reports/story_compass.md", "reports/figures/story_compass.png")]
GROUNDING_RESOLUTIONS = [("samples/rag_grounding.yaml", 25.0, "reports/grounding_audit.md")]
BOOK_RESOLUTIONS = [("claude-opus-4-8", "high", 6, 500, 2, 25.0)]
AGNEWS_PROJECTOR_TYPE = "supervised"
AGNEWS_PROJECTOR_READERS = ("eval_suite", "rate_distortion", "grounding")
AGNEWS_PROJECTOR_READER_TYPES = [AGNEWS_PROJECTOR_TYPE] * len(AGNEWS_PROJECTOR_READERS)

ARGS_BY_TOX_ENVIRONMENT: Mapping[str, Type[Any]] = {
    "train": TrainArgs,
    "eval_suite": EvalSuiteArgs,
    "interpretability": InterpretabilityArgs,
    "rate_distortion": RateDistortionArgs,
    "compare_objectives": CompareObjectivesArgs,
    "compass": CompassArgs,
    "grounding": GroundingArgs,
    "visualize_documents": VisualizeDocumentsArgs,
    "authorship": AuthorshipArgs,
    "encode_lossless": EncodeLosslessArgs,
    "decode_lossless": DecodeLosslessArgs,
    "visualize_lossless": VisualizeLosslessArgs,
    "generate": GenerateArgs,
}

ToxCall = Tuple[str, List[str]]


def _is_tox_call(call: List[str]) -> bool:
    return call[:2] == ["tox", "-e"] and call[3:4] == ["--"]


@dataclass(frozen=True)
class DryRun:
    recorded_calls: List[List[str]]
    printed_commands: List[str]
    checkout_before: str
    checkout_after: str
    ran_any_command: bool

    @property
    def tox_calls(self) -> List[ToxCall]:
        return [(call[2], call[4:]) for call in self.recorded_calls if _is_tox_call(call)]

    @property
    def recorded_commands(self) -> Set[str]:
        return {call[0] for call in self.recorded_calls}

    @property
    def recorded_calls_as_printed(self) -> List[str]:
        return [PRINTED_COMMAND_PREFIX + " ".join(call) for call in self.recorded_calls]


def _parsed_authorship_call(dry_run: DryRun) -> AuthorshipArgs:
    authorship_flags = [flags for environment, flags in dry_run.tox_calls if environment == "authorship"]
    return tyro.cli(AuthorshipArgs, args=authorship_flags[0])


def _resolved_calls(dry_run: DryRun, tox_environment: str) -> List[ResolvedRun[Any]]:
    args_type = ARGS_BY_TOX_ENVIRONMENT[tox_environment]
    flag_lists = [flags for environment, flags in dry_run.tox_calls if environment == tox_environment]
    parsed_calls = [tyro.cli(args_type, args=flags) for flags in flag_lists]
    return [
        resolve_flags(args, SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / args.config))) for args in parsed_calls
    ]


def _resolved_rate_distortion_calls(dry_run: DryRun) -> List[ResolvedRun[RateDistortionArgs]]:
    return _resolved_calls(dry_run, "rate_distortion")


def _agnews_projector_reader_types(dry_run: DryRun) -> List[str]:
    return [_resolved_calls(dry_run, environment)[0].args.mapper_type for environment in AGNEWS_PROJECTOR_READERS]


def _agnews_projector_training_type(dry_run: DryRun) -> str:
    trainings = [tyro.cli(TrainArgs, args=flags) for environment, flags in dry_run.tox_calls if environment == "train"]
    return next(training.mapper_type for training in trainings if training.output_model == AGNEWS_MODEL_PATH)


def _rate_distortion_resolution(run: ResolvedRun[RateDistortionArgs]) -> Tuple[object, ...]:
    dataset = run.config.dataset
    return (dataset.name, dataset.max_samples, dataset.paragraphs_per_work, run.args.distance, run.args.seeds)


def _compass_resolution(run: ResolvedRun[CompassArgs]) -> Tuple[object, ...]:
    return (run.args.drift_threshold, run.args.min_beat_chars, run.args.output_path, run.args.figure_path)


def _grounding_resolution(run: ResolvedRun[GroundingArgs]) -> Tuple[object, ...]:
    return (run.args.sample, run.args.threshold, run.args.output_path)


def _book_resolution(run: ResolvedRun[GenerateArgs]) -> Tuple[object, ...]:
    args = run.args
    return (args.model, args.effort, args.num_beats, args.words_per_beat, args.retry_budget, args.drift_threshold)


def _checkout_status() -> str:
    completed = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "--no-optional-locks", "status", "--porcelain", "--ignored=matching"],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    return completed.stdout


def _recorded_calls(trace_file: Path) -> List[List[str]]:
    if not trace_file.is_file():
        return []
    records = trace_file.read_text(encoding="utf-8").split(CALL_TERMINATOR)[:-1]
    return [record.split(ARGUMENT_TERMINATOR) for record in records]


def _printed_commands(stdout: str) -> List[str]:
    return [line for line in stdout.splitlines() if line.startswith(PRINTED_COMMAND_PREFIX)]


def _write_recording_stub(stub_path: Path) -> None:
    stub_path.write_text(RECORDING_STUB, encoding="utf-8")
    stub_path.chmod(0o755)


def _stub_directory(scratch_directory: Path) -> Path:
    stub_directory = scratch_directory / "stubs"
    stub_directory.mkdir()
    for command in STUBBED_COMMANDS:
        _write_recording_stub(stub_directory / command)
    return stub_directory


def _environment_without_trace() -> Dict[str, str]:
    return {name: value for name, value in os.environ.items() if name != TRACE_VARIABLE}


def _absolute_trace(scratch_directory: Path) -> Dict[str, str]:
    return {TRACE_VARIABLE: str(scratch_directory / TRACE_PATH_FROM_SCRATCH)}


def _dry_run(
    scratch_directory: Path, documents_dir: Path, options: Tuple[str, ...], trace_variables: Mapping[str, str]
) -> DryRun:
    stub_calls = scratch_directory / "stub-calls"
    (scratch_directory / TRACE_PATH_FROM_SCRATCH).parent.mkdir()
    environment = {
        **_environment_without_trace(),
        "PATH": f"{_stub_directory(scratch_directory)}{os.pathsep}{os.environ['PATH']}",
        "STUB_CALLS": str(stub_calls),
        "ANTHROPIC_API_KEY": PLACEHOLDER_API_KEY,
        **trace_variables,
    }
    checkout_before = _checkout_status()
    completed = subprocess.run(
        ["bash", str(GENERATE_SCRIPT_PATH), "--dry-run", "--documents-dir", str(documents_dir), *options],
        cwd=scratch_directory,
        env=environment,
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    return DryRun(
        _recorded_calls(scratch_directory / TRACE_PATH_FROM_SCRATCH),
        _printed_commands(completed.stdout),
        checkout_before,
        _checkout_status(),
        stub_calls.exists(),
    )


@pytest.fixture(scope="module")
def documents_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    corpus = tmp_path_factory.mktemp("documents")
    for book in CORPUS_BOOKS:
        book_path = corpus / book
        book_path.parent.mkdir()
        book_path.write_text("\n\n".join([QUALIFYING_PARAGRAPH] * PARAGRAPHS_PER_BOOK), encoding="utf-8")
    return corpus


@pytest.fixture(scope="module")
def every_stage_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    scratch_directory = tmp_path_factory.mktemp("every_stage")
    return _dry_run(scratch_directory, documents_corpus, EVERY_STAGE_OPTIONS, _absolute_trace(scratch_directory))


@pytest.fixture(scope="module")
def refreshed_authorship_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    scratch_directory = tmp_path_factory.mktemp("refreshed_authorship")
    options = EVERY_STAGE_OPTIONS + REFRESHED_AUTHORSHIP_OPTIONS
    return _dry_run(scratch_directory, documents_corpus, options, _absolute_trace(scratch_directory))


@pytest.fixture(scope="module")
def untraced_every_stage_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    return _dry_run(tmp_path_factory.mktemp("untraced_every_stage"), documents_corpus, EVERY_STAGE_OPTIONS, {})


@pytest.fixture(scope="module")
def caller_relative_trace_dry_run(tmp_path_factory: pytest.TempPathFactory, documents_corpus: Path) -> DryRun:
    trace_variables = {TRACE_VARIABLE: str(TRACE_PATH_FROM_SCRATCH)}
    scratch_directory = tmp_path_factory.mktemp("caller_relative_trace")
    return _dry_run(scratch_directory, documents_corpus, ONLY_EVAL_SUITE_OPTIONS, trace_variables)


class TestBinGenerateCommands:
    def test_should_train_the_agnews_projector_as_the_supervised_type_when_every_stage_retrains(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert _agnews_projector_training_type(every_stage_dry_run) == AGNEWS_PROJECTOR_TYPE

    def test_should_load_the_agnews_projector_as_its_trained_type_when_a_report_stage_reads_it(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert _agnews_projector_reader_types(every_stage_dry_run) == AGNEWS_PROJECTOR_READER_TYPES

    def test_should_record_one_call_per_retrained_projector_report_stage_lossless_step_and_book_when_every_stage_runs(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert len(every_stage_dry_run.tox_calls) == EVERY_STAGE_TOX_CALLS

    @pytest.mark.parametrize("call_index", range(EVERY_STAGE_TOX_CALLS))
    def test_should_parse_with_its_environments_args_when_reading_a_call_every_stage_records(
        self, every_stage_dry_run: DryRun, call_index: int
    ) -> None:
        environment, flags = every_stage_dry_run.tox_calls[call_index]
        args_type = ARGS_BY_TOX_ENVIRONMENT[environment]
        assert isinstance(tyro.cli(args_type, args=flags), args_type)

    def test_should_record_only_the_authorship_call_when_only_authorship_refreshes_its_scaling_sweep(
        self, refreshed_authorship_dry_run: DryRun
    ) -> None:
        environments = [environment for environment, _ in refreshed_authorship_dry_run.tox_calls]
        assert environments == ONLY_AUTHORSHIP_ENVIRONMENTS

    def test_should_parse_the_refresh_and_worker_count_when_reading_the_refreshed_authorship_call(
        self, refreshed_authorship_dry_run: DryRun
    ) -> None:
        _, flags = refreshed_authorship_dry_run.tox_calls[0]
        parsed = tyro.cli(AuthorshipArgs, args=flags)
        assert (parsed.refresh_scaling, parsed.scaling_workers) == REFRESHED_SCALING

    def test_should_pass_the_distance_the_committed_manifest_records_when_reusing_the_scaling_sweep(
        self, every_stage_dry_run: DryRun
    ) -> None:
        parsed = _parsed_authorship_call(every_stage_dry_run)
        manifest = JsonAuthorshipScalingRepository(str(REPOSITORY_ROOT / parsed.scaling_manifest), parsed.distance)
        assert parsed.distance == manifest.recorded_distance()

    def test_should_resolve_the_values_each_rate_distortion_call_ran_with_before_the_config_filled_its_flags(
        self, every_stage_dry_run: DryRun
    ) -> None:
        resolved_calls = _resolved_rate_distortion_calls(every_stage_dry_run)
        assert [_rate_distortion_resolution(run) for run in resolved_calls] == RATE_DISTORTION_RESOLUTIONS

    def test_should_resolve_the_calibrated_threshold_and_the_report_paths_from_the_config_when_reading_the_compass_call(
        self, every_stage_dry_run: DryRun
    ) -> None:
        resolved_calls = _resolved_calls(every_stage_dry_run, "compass")
        assert [_compass_resolution(run) for run in resolved_calls] == COMPASS_RESOLUTIONS

    def test_should_resolve_the_values_the_grounding_call_ran_with_before_the_config_filled_its_flags(
        self, every_stage_dry_run: DryRun
    ) -> None:
        resolved_calls = _resolved_calls(every_stage_dry_run, "grounding")
        assert [_grounding_resolution(run) for run in resolved_calls] == GROUNDING_RESOLUTIONS

    def test_should_resolve_the_values_the_book_call_ran_with_before_the_config_filled_its_flags(
        self, every_stage_dry_run: DryRun
    ) -> None:
        resolved_calls = _resolved_calls(every_stage_dry_run, "generate")
        assert [_book_resolution(run) for run in resolved_calls] == BOOK_RESOLUTIONS

    def test_should_leave_the_checkout_as_it_was_when_every_stage_dry_runs(self, every_stage_dry_run: DryRun) -> None:
        assert every_stage_dry_run.checkout_after == every_stage_dry_run.checkout_before

    def test_should_run_no_stubbed_command_when_every_stage_dry_runs(self, every_stage_dry_run: DryRun) -> None:
        assert not every_stage_dry_run.ran_any_command

    def test_should_stub_every_command_the_trace_records_when_every_stage_dry_runs(
        self, every_stage_dry_run: DryRun
    ) -> None:
        assert every_stage_dry_run.recorded_commands <= set(STUBBED_COMMANDS)

    def test_should_print_every_command_the_trace_records_when_no_trace_file_is_named(
        self, every_stage_dry_run: DryRun, untraced_every_stage_dry_run: DryRun
    ) -> None:
        assert untraced_every_stage_dry_run.printed_commands == every_stage_dry_run.recorded_calls_as_printed

    def test_should_record_under_the_callers_directory_when_the_trace_path_is_relative(
        self, caller_relative_trace_dry_run: DryRun
    ) -> None:
        environments = [environment for environment, _ in caller_relative_trace_dry_run.tox_calls]
        assert environments == ONLY_EVAL_SUITE_ENVIRONMENTS
